"""Anatomical sampling, local comparison and cross-platform spatial plots."""
from pathlib import Path
from functools import cache
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import to_rgb
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from numba import njit
from PIL import Image as PILImage
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.spatial.transform import Rotation
from scipy.stats import gaussian_kde
from .runtime import export,verify_inputs
from . import t3

STYLE={'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
       'font.size':6,'axes.labelsize':6,'xtick.labelsize':6,'ytick.labelsize':6,
       'text.color':'#21353F','axes.labelcolor':'#21353F','axes.linewidth':.5,
       'legend.fontsize':6,'legend.frameon':False,'figure.facecolor':'white',
       'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'}

def _read(data_dir):
    folder=Path(data_dir)/'manuscript_figures/t3_extended'
    verify_inputs(folder)
    return folder

def _namespace(data_dir):
    ns={name:value for name,value in globals().items() if not name.startswith('_')}
    atlas=Path(data_dir)/'manuscript_figures/atlas';records=verify_inputs(atlas)
    ns['_ALLEN_ATLAS_REGIONS']=[(r['region'],r['structure_id'],r['sha256']) for r in records]
    def load_surface(spec):
        name,structure_id,expected=spec
        binary=(atlas/f'{structure_id}.obj').read_bytes()
        assert sha256(binary).hexdigest()==expected
        vertices=[];faces=[]
        for line in binary.splitlines():
            if line.startswith(b'v '):vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith(b'f '):faces.append([int(v.split(b'/')[0])-1 for v in line.split()[1:]])
        return name,np.array([5.7,.05,5.2])-np.asarray(vertices)[:,::-1]/1000,np.asarray(faces,dtype=np.int64)
    ns['load_region_surface']=load_surface
    ns['load_pfc_surface']=lambda spec:load_surface(spec)[1:]
    return ns

def _source(ns,name):
    path=Path(__file__).parent/'_sources'/name
    exec(compile(path.read_text(encoding='utf8'),str(path),'exec'),ns)

def plot_anatomical_sampling(data_dir,output_dir):
    folder=_read(data_dir);maps,_,_=t3._read_inputs(data_dir)
    sections=pd.read_csv(folder/'sections.csv')
    maps=maps.merge(sections[['slice_id','ap_rank']],on='slice_id',validate='many_to_one')
    ns=_namespace(data_dir)
    ns.update(maps=maps,AP_SURFACE_COLORMAP='flare_r',INK=t3.INK,
              VIEW_AXIS=t3.VIEW_AXIS,VIEW_DEG=t3.VIEW_DEG,
              VIEW_FOV_DEG=t3.VIEW_FOV_DEG,VIEW_ZOOM=t3.VIEW_ZOOM,
              CASE='IT_slice_11',REPRESENTATIVES=('IT_slice_31','IT_slice_19','IT_slice_07'))
    _source(ns,'t3_anatomy.py')
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(180/25.4,68/25.4),facecolor='white')
        grid=fig.add_gridspec(3,2,height_ratios=[15.5,37,15.5],width_ratios=[89,89],
                              left=0,right=1,bottom=0,top=1,wspace=2/89,hspace=0)
        ns['draw_panel_a_surface'](fig.add_subfigure(grid[:,0]))
        ns['draw_panel_a_locator'](fig.add_subfigure(grid[1,1]))
        # Anatomy is a distinct view; the DV profiles and AP strip share section columns.
        return export(fig,output_dir,'T3_Fig4a_anatomical_sampling',groups={
            'axes':[fig.axes[3],fig.axes[4]],'panel_ids':['DV_profiles','AP_strip'],
            'column_groups':[['DV_profiles','AP_strip']]})

def plot_local_comparison(data_dir,output_dir):
    folder=_read(data_dir);maps,_,_=t3._read_inputs(data_dir)
    ns=_namespace(data_dir)
    regions=('MOs','ACAd','ACAv','PL','ILA','DP','ORBm')
    palette=sns.color_palette('deep')
    ns.update(regional_order=regions,region_colors=dict(zip(regions,(palette[i] for i in (0,3,8,2,4,1,9)))),
        MODELS=('Full','Gene-only','Spatial-only'),CASE_TARGET='CP-I',CASE_SLICE='IT_slice_11',
        INK=t3.INK,MUTED=t3.MUTED,AXIS='#7A909A',RULE='#DEE4E7',
        LABELS={'Full':'CoProjNet','Gene-only':'Gene only','Spatial-only':'Coordinates only'},
        TISSUE=t3.BACKGROUND,MEASURED=t3.MEASURED,SCORE_CMAP=t3.SCORE_MAP,SCORE_NORM=t3.SCORE_NORM,
        MAP_SCORE_THRESHOLD=.5,MAP_LOW_SCORE_COLOR='#C8CDD1',OUTPUT=Path(output_dir))
    source=pd.read_csv(folder/'local_ranking_on_example_section_source.csv',float_precision='round_trip')
    examples=pd.read_csv(folder/'local_examples_matched_cells.csv',float_precision='round_trip').set_index('cell_id')
    selection=json.loads((folder/'local_map_selection.json').read_text())
    case_keys=tuple((r['region'],r['hemisphere']) for r in selection['examples'])
    assert case_keys==(('MOs','Left'),('PL','Left')) and len(examples)==1317
    case_maps={};case_xyz={};limits={}
    for record,key in zip(selection['examples'],case_keys):
        view=examples.loc[examples.ABA_metaRegion.eq(key[0])&examples.ABA_hemisphere.eq(key[1])]
        assert len(view)==record['n_cells'] and view.label.sum()==record['n_positive']
        case_maps[key]=view;case_xyz[key]=view[['ML_new','DV_new','AP_new']].to_numpy()
        limits[key]=(tuple(record['native_X_bounds']),tuple(record['native_Y_bounds']))
    ns.update(source_e=source,means_e=source.groupby('model').auroc.mean(),case_keys=case_keys,
        case_maps=case_maps,case_xyz=case_xyz,native_limits=limits,
        xyz_case=maps.loc[maps.slice_id.eq('IT_slice_11'),['ml','dv','ap_source']].to_numpy(),
        map_metrics=pd.read_csv(folder/'local_map_displayed_auroc.csv').to_dict('records'))
    _source(ns,'t3_local_group.py')
    def heading(fig,letter,title):ns['label'](fig,4,3.5,title,weight='bold',fontsize=7,va='top')
    ns['heading']=heading
    exported=[]
    def save(fig,stem,groups=None):exported.append(export(fig,output_dir,'T3_Fig4e_local_comparison',groups=groups))
    ns['save_and_preview']=save
    Path(output_dir).mkdir(parents=True,exist_ok=True)
    with plt.rc_context(STYLE):ns['draw_local_group']()
    assert len(exported)==1
    return exported[0]

def _external(data_dir):
    folder=_read(data_dir);ns=_namespace(data_dir)
    measured=pd.read_parquet(folder/'external_reference.parquet')
    pred=pd.read_parquet(folder/'external_predictions.parquet')
    main=pd.read_csv(folder/'source_shares.csv');pooled=pd.read_csv(folder/'pooled_comparison.csv')
    spec=json.loads((folder/'external_manifest.json').read_text())
    assert len(measured)==2173 and pred.groupby('target').cell_id.nunique().eq(5507).all()
    assert set(pred.target)=={'CP-I','ACB-I','LHA-I'} and pred.model.eq('Full').all()
    assert pred.predicted_positive.eq(pred.ensemble_score.ge(pred.threshold)).all()
    pearson={(r.analysis,r.model):float(r.pooled_pearson_r) for r in pooled.itertuples()}
    full=main.loc[main.model.eq('Full')];obs='observed_positive_source_share';score='predicted_positive_source_share'
    np.testing.assert_allclose(np.corrcoef(full[obs],full[score])[0,1],pearson['main','Full'],atol=1e-12)
    xy=np.vstack([measured[['ML_new','DV_new']],pred[['aligned_ML','aligned_DV']]])
    pad=np.ptp(xy,axis=0)*.038;lo,hi=xy.min(axis=0)-pad,xy.max(axis=0)+pad
    ns.update(measured=measured,pred=pred,main=main,pearson=pearson,case='CP-I',show_targets=('CP-I','ACB-I','LHA-I'),
        source_obs=obs,source_pred=score,ML=tuple([lo[0],hi[0]]),DV=tuple([lo[1],hi[1]]),
        BG='#00204D',POSITIVE='#FFEA46',STRIP='#D5D5D5',DENSITY=plt.get_cmap('Spectral_r'))
    ns['subset']=lambda model,target:pred.loc[pred.model.eq(model)&pred.target.eq(target)].sort_values('cell_id').reset_index(drop=True)
    _source(ns,'t3_external.py')
    ns['heading']=lambda *args,**kwargs:None
    return ns

def plot_external_spatial_comparison(data_dir,output_dir):
    ns=_external(data_dir)
    with plt.rc_context(STYLE):
        fig=ns['figure'](110,80)
        ns['draw_h'](fig,w=108,h=78)
        ns['text_at'](fig,57,3,'Spatial projection patterns across platforms',ha='center',fontsize=7,weight='bold')
        return export(fig,output_dir,'T3_Fig4i_external_spatial_comparison',groups={
            'axes':list(fig.comparable),'panel_ids':fig.comparable,'row_groups':fig.rows,'column_groups':fig.cols})

def plot_source_share_agreement(data_dir,output_dir):
    ns=_external(data_dir)
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(65/25.4,65/25.4),facecolor='white')
        ax=fig.add_axes([.19,.18,.73,.73])
        ns['scatter_source'](ax,'Full')
        ax.set_xlabel('SPIDER-seq observed source share',fontsize=6,labelpad=3)
        ax.set_ylabel('MERFISH predicted source share',fontsize=6,labelpad=3)
        fig.text(.555,.955,'CoProjNet',ha='center',va='top',fontsize=7,weight='bold')
        return export(fig,output_dir,'T3_Fig4j_source_share_agreement')
