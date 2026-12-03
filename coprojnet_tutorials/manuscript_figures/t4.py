"""Screening gain, spatial candidates and regional support drawing adapters.

Only selected function definitions and audited rendering statements are vendored.
No notebook top level is executed. All analysis flags are frozen inputs; 3D
views are regenerated from atlas vertices and the original cameras on each run.
See release/figure_provenance/t4.json for original cell/function hashes and bindings.
"""
from __future__ import annotations
from pathlib import Path
from typing import Sequence
from types import SimpleNamespace
import io
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, ConnectionPatch
from matplotlib.colors import LightSource, to_rgb, TwoSlopeNorm
from matplotlib.ticker import FixedLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter, minimum_filter
from .runtime import export

REG = ['MOs', 'ACAd', 'ACAv', 'PL', 'ILA', 'DP', 'ORBm']
ANAT = dict(zip(REG, ['#315D86','#C9778C','#D9AB45','#38978F','#8874AA','#CD7851','#8A9D4B']))
SPATIAL_COLORS = {'Other cells':'#273745', 'Other pooled candidates':'#E5AD4F', 'Strict consensus':'#50D8B8'}
TARGET_COLORS = {'BLA-I':'#C00000', 'ACB-I':'#4472C4'}
CD_COLORS = dict(reference='#B86858',reference_pale='#F4E6E1',spatial='#287E79',spatial_pale='#E6F1EE',encoder='#233D57',head='#E7EDF1',neural='#879BAA',logistic='#B8864A',joint='#233D57',ink='#26343C',guide='#D9E0E4',hidden='#A88244')
COORDS = ['ML_new','DV_new','AP_new']
INK, BLACK = '#23323D', '#070A0D'
_AtlasMesh = tuple

_ALLEN_MESH_URL = (
    "https://download.alleninstitute.org/informatics-archive/current-release/"
    "mouse_ccf/annotation/ccf_2017/structure_meshes/"
)
_ALLEN_ATLAS_REGIONS = (
    ("MOs", 993, "fede68a456c4c93f945dd91ce7fd838bf7524821c92353959e4e82c9186e9aff"),
    ("PL", 972, "80bb1ff4ab869fcfa6ad3bcc7953cb7477201266050bde8697ae7a1a04261eb6"),
    ("ORBm", 731, "6866eaecd08bce269aa757fe32ce509a3c22de4a636a1a1f3ebcae0e3f687f37"),
    ("ACAd", 39, "62872f3a6f534655c6df6b8ee978f14a924d06dd79f96ed49f15bc332aa6b688"),
    ("ILA", 44, "c32296df23497f5f04e19d677049467d27ecd16975b0f9907712506658323f13"),
    ("DP", 814, "c0d4a15586c03846359aa8eced38e9496e539efc94430c7e2df4c96de58f12ae"),
    ("ACAv", 48, "abcecd0a68321a59752cd3399a164ab14fc127025f698dbd455afa9d001546a7"),
)
_SPHERE_RADIUS = 0.01

_E02_SOURCE = (Path(__file__).with_name('_sources')/'fig5c_d.py').read_text(encoding='utf-8')

_E04_SOURCE = (Path(__file__).with_name('_sources')/'fig5g_h_spatial.py').read_text(encoding='utf-8')


_LOCATOR_SOURCE = (Path(__file__).with_name('_sources')/'fig5d_locator.py').read_text(encoding='utf-8')

_RENDERER_SOURCE = (Path(__file__).with_name('_sources')/'ccf_rasterizer.py').read_text(encoding='utf-8')

_ILA_SOURCE = (Path(__file__).with_name('_sources')/'ila_surface.py').read_text(encoding='utf-8')

_ILA_PIPELINE = (Path(__file__).with_name('_sources')/'ila_pipeline.py').read_text(encoding='utf-8')


def _namespace(source, **bindings):
    """Compile only the explicitly copied, provenance-listed drawing code."""
    namespace = dict(globals())
    namespace.update(bindings)
    exec(compile(source, '<frozen-original-Figure5-functions>', 'exec'), namespace)
    return namespace


def _inputs(data_dir):
    data_dir = Path(data_dir)
    directory = data_dir/'manuscript_figures'/'t4'
    if not directory.is_dir():
        directory = data_dir if (data_dir/'input_manifest.json').is_file() else directory
    manifest = json.loads((directory/'input_manifest.json').read_text(encoding='utf-8'))
    records = manifest['files'] if isinstance(manifest,dict) else manifest
    for record in records:
        p = directory/record['file']
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != record['sha256']:
            raise ValueError(f'Frozen Tutorial 4 input changed: {p.name}')
    return directory


def _mesh(path):
    with np.load(path, allow_pickle=False) as saved:
        vertices = saved['vertices'].astype(float)
        faces = saved['faces'].astype(np.int64)
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert np.isfinite(vertices).all() and faces.min() >= 0 and faces.max() < len(vertices)
    # Source NPZ freezes native vertices/faces, but does not save the marching-cubes
    # normals. Reconstruct area-weighted normals without moving any vertex.
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals = np.zeros_like(vertices)
    for column in faces.T:
        np.add.at(normals,column,face_normals)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
    return dict(vertices=vertices, faces=faces, normals=normals)


def _locator_images(directory):
    brain_mesh = _mesh(directory/'brain_context_mesh_native_AP_DV_ML_um.npz')
    rotation = np.array([[1.,0,0],[0,0,1.],[0,-1.,0]])
    world = brain_mesh['vertices']@rotation.T/1000.
    lo,hi = world.min(0),world.max(0)
    ns = _namespace(_LOCATOR_SOURCE, brain_mesh=brain_mesh,
        DISPLAY_ROTATION=rotation,WORLD_MIN=lo,WORLD_MAX=hi,EXTENT=hi-lo,
        PAD=.025*(hi-lo),LIGHT=LightSource(azdeg=315,altdeg=40),
        MASTER_DPI=3048.,BRAIN_OPACITY=.28,
        CAMERA=dict(elev_deg=25.,azim_deg=-135.,roll_deg=0.,zoom=1.12),
        COLORS=dict(brain='#A6ADB3'),_BRAIN_CONTEXT=None,
        _VIEWPORT_CROP=None,_BRAIN_PROJECTION=None)
    context = ns['common_brain_context']()
    images = {}
    for target in ('BLA','ACB'):
        mesh = _mesh(directory/f'{target}_left_mesh_native_AP_DV_ML_um.npz')
        assert mesh['vertices'][:,2].max() < 5700
        layer, projection = ns['render_surface'](mesh,TARGET_COLORS[target+'-I'])
        np.testing.assert_array_equal(projection,ns['_BRAIN_PROJECTION'])
        images[target] = PILImage.alpha_composite(context,layer).crop(ns['_VIEWPORT_CROP'])
    return images


def _read_obj_surfaces(atlas_dir):
    regions = []
    for name,sid,expected in _ALLEN_ATLAS_REGIONS:
        p = atlas_dir/f'{sid}.obj'
        obj = p.read_bytes()
        assert hashlib.sha256(obj).hexdigest() == expected, p
        vertices = np.array([[float(v) for v in line.split()[1:4]]
                             for line in obj.splitlines() if line.startswith(b'v ')])
        faces = np.array([[int(v.split(b'/')[0])-1 for v in line.split()[1:]]
                          for line in obj.splitlines() if line.startswith(b'f ')],dtype=np.int64)
        assert faces.ndim == 2 and faces.shape[1] == 3
        # Exact registered coordinate transform from original E04 anatomy code.
        regions.append((name,np.array([5.7,.05,5.2])-vertices[:,::-1]/1000,faces))
    return regions


def _candidate_and_ila_images(d, atlas_dir):
    from numba import njit
    ns = _namespace(_RENDERER_SOURCE)
    meshes = ns['load_allen_atlas_meshes'](mesh_dir=atlas_dir)
    xyz = d[COORDS].to_numpy(dtype=float)
    centers,edges,inverse_depth,focal,ox,oy,size = ns['_prepare_spatial_view'](xyz,meshes)
    draw_spheres,draw_edges = ns['_spatial_rasterizers']()
    width,height = size
    rgba = np.zeros((2*height,2*width,4),np.uint8)
    depth = np.full(rgba.shape[:2],np.inf,np.float32)
    radii = {'Other cells':.0033,'Other pooled candidates':.0115,'Strict consensus':.016}
    for kind,color in SPATIAL_COLORS.items():
        rgb = np.rint(np.array(mpl.colors.to_rgb(color))*255).astype(np.uint8)
        draw_spheres(rgba,depth,centers[d['class'].eq(kind)],rgb,radii[kind],focal,ox,oy)
    draw_edges(rgba,depth,edges,inverse_depth,np.array([137,143,150],dtype=np.uint8),.42)
    layer = PILImage.fromarray(rgba)
    image = PILImage.new('RGBA',layer.size,BLACK)
    image.alpha_composite(layer)
    candidate = image.convert('RGB').resize(size,PILImage.Resampling.BOX)
    anatomy = _namespace(_ILA_SOURCE, njit=njit, xyz=xyz,
        regions=_read_obj_surfaces(atlas_dir),
        renderer=SimpleNamespace(_prepare_spatial_view=ns['_prepare_spatial_view'],_SPHERE_RADIUS=.01),
        RasterImage=PILImage,CAMERA={})
    anatomy['render_atlas_surface'] = njit(anatomy['render_atlas_surface'])
    exec(compile(_ILA_PIPELINE,'<original-E04-ILA-surface-pipeline>','exec'),anatomy)
    return candidate,anatomy['img']


def _spatial_namespace(d, directory):
    case = d.loc[d.section_id.eq('IT_slice_11')].copy()
    assert len(case)==5659 and case.selected_Adult2_Adult3.sum()==100
    assert case.strict_main_consensus.sum()==46
    ns = _namespace(_E04_SOURCE, d=d,case=case,COLORS=SPATIAL_COLORS)
    full = ns['bounds'](case,.04)
    left_ila = case.loc[case.subregion.eq('ILA') & case.hemisphere.eq('Left')]
    zoom = ns['bounds'](left_ila,.08)
    inside = case.ML_new.between(zoom[0,0],zoom[1,0]) & case.DV_new.between(zoom[0,1],zoom[1,1])
    priority = pd.read_csv(directory/'regional_support.csv')
    r = priority.loc[priority.method.eq('Joint CoProjNet')].set_index('subregion').loc[REG].copy()
    assert r.n_eligible.sum()==124829
    fields = ['pooled_relative_candidate_concentration','Adult2_relative_candidate_concentration',
              'Adult3_relative_candidate_concentration']
    for concentration,count in zip(fields,['n_pooled_main_candidates','n_Adult2_candidates','n_Adult3_candidates']):
        np.testing.assert_allclose(r[concentration],(r[count]/3600)/(r.n_eligible/len(d)),rtol=1e-12)
    for region in REG:
        cells = d.loc[d.subregion.eq(region)&d.strict_main_consensus]
        assert len(cells)==r.loc[region,'n_strict_consensus']
        assert cells.section_id.nunique()==r.loc[region,'n_strict_consensus_sections']
    assert r.loc['ILA','n_strict_consensus']==534 and r.loc['ILA','n_strict_consensus_sections']==30
    passed = set(r.index[r.meets_prespecified_descriptive_priority_screen])
    assert passed=={'ILA','ORBm','ACAv','DP'}
    vmax = float(np.ceil(r[fields].to_numpy().max()*2)/2)
    ns.update(FULL=full,ZOOM=zoom,inside=inside,r=r,fields=fields,passed=passed,
              vmax=vmax,norm=TwoSlopeNorm(vmin=0,vcenter=1,vmax=vmax),cmap=mpl.colormaps['RdBu_r'])
    return ns



STYLE={'font.family':['Arial','DejaVu Sans'],'font.size':6.2,'axes.labelsize':6,'axes.titlesize':7,
       'xtick.labelsize':6,'ytick.labelsize':6,'axes.linewidth':.45,'svg.fonttype':'none','pdf.fonttype':42,
       'figure.facecolor':'white','savefig.bbox':None}

def plot_screening_gains(data_dir,output_dir):
    directory=_inputs(data_dir);gain=pd.read_csv(directory/'screening_gain.csv')
    assert gain[['neural_hits','joint_hits','delta_hits']].to_numpy().tolist()==[[861,895,34],[1263,1303,40]]
    source=_E02_SOURCE.replace("fc=TARGET_COLORS[r.target],ec='none'","fc=TARGET_COLORS[r.target],ec='#000000',lw=.6")
    ns=_namespace(source,gain_plot=gain)
    ns['compact_heading']=lambda ax,letter,title:ax.text(8,3.8,title,fontsize=7,va='center')
    with mpl.rc_context(STYLE):
        locator=_locator_images(directory);fig=plt.figure(figsize=(89/25.4,42/25.4))
        ns['draw_panel_d_gain'](fig,origin=(0,3));axes=[]
        for y,target in [(1,'BLA'),(21,'ACB')]:
            ax=ns['place'](fig,66,y,22,20);ax.imshow(locator[target]);ax.set_axis_off();axes.append(ax)
        return export(fig,output_dir,'T4_Fig5d_screening_gain_and_3D_locators',groups={
            'axes':axes,'panel_ids':['BLA','ACB'],'column_groups':[['BLA','ACB']]})

def _landscape(data_dir):
    directory=_inputs(data_dir);d=pd.read_parquet(directory/'landscape_cells.parquet')
    assert len(d)==124829 and d.cell_id.is_unique and d.section_id.nunique()==36
    pooled=d.selected_Adult2_Adult3.to_numpy(bool);strict=d.strict_main_consensus.to_numpy(bool)
    assert pooled.sum()==3600 and strict.sum()==1593 and np.all(~strict|pooled)
    assert d.groupby('section_id').selected_Adult2_Adult3.sum().eq(100).all()
    d['class']=np.select([strict,pooled],['Strict consensus','Other pooled candidates'],default='Other cells')
    return directory,d,_spatial_namespace(d,directory)

def plot_spatial_candidates(data_dir,output_dir):
    directory,d,ns=_landscape(data_dir)
    with mpl.rc_context(STYLE):
        candidate,ila=_candidate_and_ila_images(d,directory.parent/'atlas')
        fig=ns['canvas'](183,63)
        ns['label'](fig,6,1.25,'Spatial prioritization of ENTl-I candidates',fontsize=7,weight='bold')
        for x,w,image,title in [(1,58,candidate,'36 PFC sections'),(153,29,ila,'ILA anatomy')]:
            ax=ns['place'](fig,x,15,w,39);ax.imshow(image,interpolation='hanning',aspect='equal');ax.set_axis_off()
            ns['label'](fig,x+w/2,10.6,title,ha='center',fontsize=6.2)
        axes=ns['draw_panel_f'](fig,(60,14),clean=True)
        ns['label'](fig,83,10.6,'IT_slice_11 · Whole section',ha='center',fontsize=6.2)
        ns['label'](fig,130,10.6,'Left ILA window',ha='center',fontsize=6.2)
        ns['dots_legend'](fig,list(SPATIAL_COLORS.items()),3,56)
        ns['label'](fig,3,60,'ENTl-I unmeasured in the spatial assay · IT_slice_11: 100 pooled candidates, 46 strict consensus',fontsize=6)
        return export(fig,output_dir,'T4_Fig5g_ENTl_I_spatial_candidates',groups={
            'axes':axes,'panel_ids':['whole','ILA_window'],'row_groups':[['whole','ILA_window']],
            'exemptions':[{'panels':['whole','ILA_window'],'checks':['panel-width'],
                'reason':'Whole-section and inset have different native coordinate spans; preserve true aspect ratio.'}]})

def plot_regional_support(data_dir,output_dir):
    _,_,ns=_landscape(data_dir)
    with mpl.rc_context(STYLE):
        fig=ns['canvas'](89,63);axes=ns['draw_panel_g'](fig,clean=True)
        return export(fig,output_dir,'T4_Fig5h_regional_support',groups={
            'axes':axes[:3],'panel_ids':['allocation','count','sections'],'row_groups':[['allocation','count','sections']],
            'exemptions':[{'panels':['allocation','count','sections'],'checks':['panel-width','horizontal-gutter'],
                'reason':'Original heatmap/count/section columns use30/20/15mm widths; compare shared row heights and centers.'}]})

def format_optional_training_summary(optional):
    """Format the fit_hidden_task audit dictionary as a clean reader-facing DataFrame."""
    labels={'reference':'Reference-only neural','joint':'Joint CoProjNet'}
    rows=[]
    for key,label in labels.items():
        rec=optional['models'][key]
        rows.append(dict(
            model=label,
            task=optional['kind'],
            hidden_target=optional['hidden_target'],
            reference=optional['reference'],
            seed=int(optional['seed']),
            auxiliary_targets=int(optional['auxiliary_targets']) if key=='joint' else 0,
            updates=int(rec['updates']),
            seconds=round(float(rec['seconds']),2),
            replay_verified=bool(rec['replay']),
        ))
    return pd.DataFrame(rows).set_index('model')


