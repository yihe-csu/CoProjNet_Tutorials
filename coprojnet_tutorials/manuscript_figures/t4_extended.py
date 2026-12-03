"""Reference transfer, candidate consensus and independent anatomical evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from .runtime import export,verify_inputs
from . import t4
from .._shared import percent_label

STYLE={'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
       'font.size':6,'axes.labelsize':6,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':6,
       'axes.linewidth':.45,'text.color':'black','axes.labelcolor':'black','figure.facecolor':'white',
       'savefig.bbox':None,'svg.fonttype':'none','pdf.fonttype':42}

def _inputs(data_dir):
    folder=Path(data_dir)/'manuscript_figures/t4_extended';verify_inputs(folder);return folder

def _source(name,replacements=None,**bindings):
    ns=dict(globals());ns.update(bindings)
    p=Path(__file__).parent/'_sources'/name
    src=p.read_text(encoding='utf8')
    for old,new in (replacements or ()):
        assert old in src,f'Expected snippet not found in {name}: {old!r}'
        src=src.replace(old,new,1)
    exec(compile(src,str(p),'exec'),ns)
    return ns

def plot_reference_transfer(data_dir,output_dir):
    folder=_inputs(data_dir)
    pred=pd.read_csv(folder/'transfer_prediction.csv');case=pd.read_csv(folder/'transfer_revealed.csv')
    summary=pd.read_csv(folder/'transfer_summary.csv');perm=pd.read_csv(folder/'transfer_shuffles.csv')
    observed=summary.query("variant_id == 'reference_only_logistic'").iloc[0]
    assert len(pred)==len(case)==5659 and pred.candidate_selected.sum()==100
    np.testing.assert_array_equal(pred.cell_id,case.cell_id)
    np.testing.assert_array_equal(pred[['ML_new','DV_new']],case[['ML_new','DV_new']])
    assert int((case.candidate_selected&case.detected).sum())==37
    assert observed.total_hits_at_K==864 and len(perm)==20
    np.testing.assert_allclose(perm.total_hits_at_K.mean(),509.7)
    lo=case[['ML_new','DV_new']].min().to_numpy();hi=case[['ML_new','DV_new']].max().to_numpy();pad=max(hi-lo)*.035
    ns=_source('t4_reference_transfer.py',replacements=[("'Mean section AP'","'Mean section AUPRC'")],
        bcase=case,b_prediction_view=pred,perm=perm,observed=observed,
        BG='#DDE3E7',CASE='IT_slice_11',LIMITS=np.array([lo-pad,hi+pad]),SCORE_MAX=.20,
        B_BLACK='#080C12',B_BG='#32445B',B_GOLD='#E3B755',B_GOLD_EDGE='#F6D994',B_TEAL='#46AFA5',B_OBS='#263A47',
        B_SCORE_CMAP=LinearSegmentedColormap.from_list('reference_logistic_dark_blue',['#26374B','#36536D','#5C839F','#9ABBC8']))
    ns['heading']=lambda fig,y,letter,title:ns['text_mm'](fig,7,y+.15,title,fontsize=7)
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(183/25.4,65/25.4))
        pair,_=ns['draw_panel_b'](fig)
        return export(fig,output_dir,'T4_Fig5b_reference_transfer',groups=[pair])

def plot_consensus_composition(data_dir,output_dir):
    folder=t4._inputs(data_dir);stats=pd.read_csv(folder/'consensus_counts.csv')
    assert stats[['pooled','strict','other_pooled']].to_numpy().tolist()==[[3600,1593,2007],[3600,1698,1902]]
    stats=stats.copy()
    display_percent=[percent_label(row.strict,row.pooled) for row in stats.itertuples()]
    np.testing.assert_array_equal(stats.display_percent,display_percent)
    stats['display_percent']=display_percent
    stats['display_name']=stats['display_name'].replace({'Joint':'Joint\nCoProjNet','Neural':'Reference-only\nneural'})
    ns=_source('t4_consensus_bars.py')
    colors={'Strict consensus':'#AED3E6','Other pooled candidates':'#C4A68C'}
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(54/25.4,50/25.4))
        fig.text(.54,.965,'Cross-reference candidate support',ha='center',va='top',fontsize=7,weight='bold')
        fig.text(.54,.88,'3,600 candidates per model',ha='center',va='top',fontsize=6)
        ax=fig.add_axes([.22,.30,.72,.51])
        ns['draw_consensus_bars'](ax,stats,colors,t4.INK)
        ax.tick_params(axis='x',colors=t4.INK);ax.tick_params(axis='y',colors=t4.INK)
        handles=[Line2D([],[],ls='',marker='s',ms=4,mfc=c,mec='none',label=k) for k,c in colors.items()]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.56,.02),frameon=False,
                   ncol=1,handlelength=.7,handletextpad=.4,labelspacing=.35,fontsize=6)
        return export(fig,output_dir,'T4_Fig5f_consensus_composition')

def _image_axis(fig,box,aspect):
    x,y,w,h=box;ww=min(w,h*aspect);hh=ww/aspect;x+=(w-ww)/2;y+=(h-hh)/2
    fw,fh=fig.get_size_inches()*25.4
    return fig.add_axes([x/fw,1-(y+hh)/fh,ww/fw,hh/fh])

def plot_reconstruction_evidence(data_dir,output_dir):
    folder=_inputs(data_dir)
    meta=json.loads((folder/'morphology_inputs.json').read_text());rows=json.loads((folder/'morphology_receipt.json').read_text())
    review=pd.read_csv(Path(data_dir)/'anatomy/external_morphology_endpoint_review.tsv',sep='\t')
    examples=review.query("source_region == 'ILA' and endpoint_evaluable").set_index('neuron_id').loc[['192311_101','200295_031']]
    np.testing.assert_array_equal(examples.n_ipsi_ENTl_leaves,[3,9]);assert examples.brain_id.nunique()==2
    ns=_source('t4_morphology.py',image_axis=_image_axis)
    colors=meta['colors'];axes=[]
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(183/25.4,154/25.4),facecolor='white')
        fig.text(.02,.992,'Single-neuron reconstruction of ILA-to-ENTl axons',va='top',fontsize=7.5,weight='bold')
        for y,nid,count in [(7,'192311_101',3),(78,'200295_031',9)]:
            assert len(meta['neurons'][nid]['ipsilateral_node_ids'])==count
            for x,w,h,view in [(0,96,65,'whole_brain_3D'),(97,86,54,'ENTl_local_3D')]:
                row=dict(next(r for r in rows if r['neuron']==nid and r['view']==view))
                row['image']=str(folder/f'{nid}_{view}.png')
                axes.append(ns['draw_morphology_plate'](fig,(x,y,w,h),row,colors))
            fig.text(102.2/183,1-(y+58)/154,f'{count} ipsilateral ENTl endpoints',fontsize=7,color='black',va='center')
            fig.add_artist(Line2D([99.2/183],[1-(y+58)/154],marker='o',ls='',ms=5,color=colors['endpoint'],transform=fig.transFigure))
        legend=fig.add_axes([1/183,1-153/154,181/183,7/154],facecolor=colors['background'])
        legend.set(xlim=(0,181),ylim=(0,7),xticks=[],yticks=[])
        for spine in legend.spines.values():spine.set_visible(False)
        for x,key,title,point in [(3,'axon','Axon',False),(43,'path','Path to ENTl',False),(97,'soma','ILA soma',True),(138,'endpoint','Axon endpoint',True)]:
            if point:legend.scatter(x+2,3.5,s=14,c=colors[key])
            else:legend.plot([x,x+6],[3.5,3.5],c=colors[key],lw=1.5)
            legend.text(x+8,3.5,title,color='white',fontsize=6.2,va='center')
        return export(fig,output_dir,'T4_Fig5i_single_neuron_reconstruction',groups={
            'axes':axes,'panel_ids':['whole_1','local_1','whole_2','local_2'],
            'column_groups':[['whole_1','whole_2'],['local_1','local_2']]})

def plot_allen_tracing(data_dir,output_dir):
    folder=_inputs(data_dir);metadata=json.loads((folder/'allen_views.json').read_text())
    locator=json.loads((folder/'allen_locator_receipt.json').read_text())[0]
    assert locator['alpha']==.25 and locator['atlas_hemisphere']==[2,2]
    views={}
    for role,row in metadata['views'].items():
        with Image.open(folder/row['overview_file']) as im:overview=np.asarray(im.convert('RGB'))
        with Image.open(folder/row['zoom_file']) as im:zoom=np.asarray(im.convert('RGB'))
        ox,oy,ox1,oy1=(np.asarray(row['overview_box'])//16).astype(int)
        x,y,x1,y1=row['crop_in_parent']
        views[role]=dict(overview=overview[oy:oy1,ox:ox1],overview_box=np.asarray(row['overview_box']),
            zoom=zoom[y:y1,x:x1],zoom_box=np.asarray(row['zoom_box']),point=np.asarray(row['point']),
            um_per_full_pixel=row['um_per_full_pixel'])
        assert list(views[role]['zoom'].shape[:2][::-1])==row['zoom_native_px']
    with np.load(folder/'allen_coronal.npz',allow_pickle=False) as saved:
        coronal=saved['atlas_coronal'];mask=saved['target_coronal']
    with Image.open(folder/'allen_locator.png') as im:atlas_rgb=np.asarray(im.convert('RGB'))
    ns=_source('t4_allen.py',replacements=[("'+  Injection centre'","'+  Injection center'")],
        WIDTH_MM=74.,HEIGHT_MM=90.,EXPERIMENT=294399325,hemisphere=2,
        case=pd.Series(metadata['case']),target=pd.Series(metadata['target']),views=views,locator=locator,
        atlas_rgb=atlas_rgb,atlas_coronal=coronal,target_coronal=mask,
        ILA=metadata['colors']['ila'],ENTL=metadata['colors']['entl'],ILA_TEXT='#68448C',ENTL_TEXT='#146778',
        NEUTRAL='#000000',TITLE={'injection':'ILA injection','target':'Ipsilateral ENTl signal'})
    with plt.rc_context(STYLE):
        fig=ns['main_plate'](letter=False)
        for ax in fig.axes:
            for image in ax.images:image.set_rasterized(True)
        return export(fig,output_dir,'T4_Fig5j_allen_tracing',groups={
            'axes':[fig.axes[1],fig.axes[5]],'panel_ids':['injection_frame','target_frame'],
            'row_groups':[['injection_frame','target_frame']]})
