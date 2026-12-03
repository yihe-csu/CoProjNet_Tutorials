"""Small user-workflow figures using the established CoProjNet palette."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from .figure_export import export

STYLE={'font.family':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':7,'axes.titlesize':7.5,'xtick.labelsize':6,'ytick.labelsize':6,
       'axes.linewidth':.5,'svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white'}
BLUE='#4C78A8';RED='#C00000';GOLD='#E3B755';TEAL='#46AFA5';BG='#273745'

def spatial_predictions(data,predictions,out,name,target='BLA-I',rows=None,vmax=None):
    rows=np.arange(len(data.cells)) if rows is None else np.asarray(rows)
    coords=data.coordinates[rows,:2];scores=predictions.set_index('cell_id').loc[data.cells.cell_id.iloc[rows],target].to_numpy()
    one_dim=coords.shape[1]==1
    sections=data.cells.section_id.iloc[rows].astype(str).unique()
    section_label=f'{sections[0]} (n = {len(rows):,} cells)' if len(sections)==1 else f'{len(sections)} sections (n = {len(rows):,} cells)'
    if vmax is None:
        p99=float(np.quantile(scores,0.99)) if len(scores) else 1.0
        vmax=float(np.clip(np.ceil(p99*20)/20,0.25,1.0))
    order=np.argsort(scores,kind='stable')
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(160/25.4,62/25.4))
        fig.subplots_adjust(left=.08,right=.97,bottom=.28,top=.80,wspace=.22)
        fig.text(.08,.94,f'Spatial predictions for {target} · {section_label}',ha='left',va='top',fontsize=8,weight='bold')
        cmap=LinearSegmentedColormap.from_list('coprojnet_score',[BG,TEAL,GOLD])
        for ax in axes:
            ax.set_facecolor('#080C12')
            if not one_dim:ax.set_aspect('equal',adjustable='box')
            ax.set_xlabel(data.coordinate_names[0]);ax.set_ylabel('Score' if one_dim else data.coordinate_names[1])
            ax.spines[['top','right']].set_visible(False)
        ordinate=scores if one_dim else coords[:,1]
        sparse_section=len(rows)<=1200
        s_bg=4.2 if sparse_section else 1.2
        s_score=4.8 if sparse_section else 1.4
        s_pos=5.5 if sparse_section else 1.8
        s_top=6.0 if sparse_section else 3.8
        points=axes[0].scatter(coords[order,0],ordinate[order],c=scores[order],cmap=cmap,s=s_score,rasterized=True,vmin=0,vmax=vmax,lw=0)
        axes[0].set_title(f'Predicted {target} score',pad=5)
        if data.labels is not None and target in data.targets:
            detected=data.labels[rows,data.targets.index(target)].astype(bool)
            axes[1].scatter(coords[~detected,0],np.zeros((~detected).sum()) if one_dim else coords[~detected,1],c=BG,s=s_bg,rasterized=True,lw=0)
            axes[1].scatter(coords[detected,0],np.ones(detected.sum()) if one_dim else coords[detected,1],c=TEAL,s=s_pos,rasterized=True,lw=0,zorder=3)
            if one_dim:axes[1].set_ylabel('Measured detection')
            axes[1].set_title(f'Measured {target} detections ({int(detected.sum()):,} positive)',pad=5)
            legend_handles=[
                Line2D([],[],marker='o',ls='',ms=3.5,mfc=BG,mec='none',label='Not detected'),
                Line2D([],[],marker='o',ls='',ms=3.5,mfc=TEAL,mec='none',label='Detected'),
            ]
        else:
            axes[1].scatter(coords[:,0],ordinate,c=BG,s=s_bg,rasterized=True,lw=0)
            chosen=np.lexsort((data.cells.cell_id.astype(str).iloc[rows].to_numpy(),-scores))[:min(100,len(scores))]
            axes[1].scatter(coords[chosen,0],ordinate[chosen],c=GOLD,edgecolors='#F6D994',linewidths=.15,s=s_top,rasterized=True,zorder=3)
            axes[1].set_title(f'Top {len(chosen)} {target} candidates',pad=5)
            legend_handles=[
                Line2D([],[],marker='o',ls='',ms=3.5,mfc=BG,mec='none',label='Other cells'),
                Line2D([],[],marker='o',ls='',ms=4.0,mfc=GOLD,mec='#F6D994',mew=.3,label=f'Top {len(chosen)} candidates'),
            ]
        if one_dim:
            for ax in axes:ax.set_ylim(-.05,1.05)
        limits=[axes[0].get_xlim(),axes[0].get_ylim()]
        axes[1].set_xlim(limits[0]);axes[1].set_ylim(limits[1])
        fig.canvas.draw()
        pos0=axes[0].get_position();pos1=axes[1].get_position()
        cb_w=max(.22,min(.28,pos0.width*.85));cb_x=pos0.x0+(pos0.width-cb_w)/2
        cax=fig.add_axes([cb_x,.11,cb_w,.026])
        ticks=[0,round(vmax/2,2),round(vmax,2)]
        cb=fig.colorbar(points,cax=cax,orientation='horizontal',ticks=ticks)
        cb.outline.set_linewidth(.4);cb.ax.tick_params(labelsize=6,length=2,pad=1.5,width=.4)
        cb.set_label(f'Predicted score (capped at {vmax:.2f})',fontsize=6.5,labelpad=2)
        fig.legend(handles=legend_handles,loc='upper center',bbox_to_anchor=(pos1.x0+pos1.width/2,.15),
                   frameon=False,ncol=2,fontsize=6.5,handlelength=.8,handletextpad=.35,columnspacing=1.2)
        return export(fig,out,name,groups=[list(axes)])

def training_curves(history,out):
    best_idx=int(history['validation_macro_auprc'].idxmax())
    best_ep=int(history.loc[best_idx,'epoch'])
    best_val=float(history.loc[best_idx,'validation_macro_auprc'])
    max_ep=float(history['epoch'].max())
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(152/25.4,60/25.4))
        fig.subplots_adjust(left=.09,right=.97,bottom=.21,top=.84,wspace=.34)
        axes[0].plot(history.epoch,history.train_loss,color=BLUE,lw=1.4,label='Training objective')
        axes[0].plot(history.epoch,history.validation_loss,color='#7C8995',lw=1.3,label='Validation BCE')
        axes[0].set(xlabel='Epoch',ylabel='Loss',title='Optimization loss')
        axes[0].legend(frameon=False,fontsize=6.2,loc='center right')
        axes[1].plot(history.epoch,history.validation_macro_auprc,color=BLUE,lw=1.4)
        axes[1].axvline(best_ep,color='#7C8995',ls='--',lw=.8,zorder=2)
        axes[1].scatter([best_ep],[best_val],color=RED,s=20,zorder=4)
        ha='right' if best_ep>0.55*max_ep else 'left'
        dx=-5 if ha=='right' else 5
        axes[1].annotate(f'Best: epoch {best_ep} ({best_val:.3f})',(best_ep,best_val),
                         xytext=(dx,-14),textcoords='offset points',ha=ha,va='top',
                         fontsize=6.2,color='#23323D',
                         arrowprops=dict(arrowstyle='-',color='#7C8995',lw=.6,shrinkA=2,shrinkB=2))
        axes[1].set(xlabel='Epoch',ylabel='Validation macro-AUPRC',title='Validation model selection')
        for ax in axes:ax.spines[['top','right']].set_visible(False)
        return export(fig,out,'T6_training_history',groups=[list(axes)])

def target_performance(metrics,out):
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(142/25.4,60/25.4))
        fig.subplots_adjust(left=.11,right=.96,bottom=.24,top=.83,wspace=.36)
        y=np.arange(len(metrics))
        for ax,key,color,title in zip(axes,['AUPRC','AUROC'],[BLUE,TEAL],['Held-out AUPRC','Held-out AUROC']):
            vals=metrics[key].to_numpy(dtype=float)
            ax.barh(y,vals,height=.52,color=color,zorder=2)
            for yi,v in zip(y,vals):
                if np.isfinite(v):
                    ax.text(min(v+0.02,1.02),yi,f'{v:.3f}',va='center',ha='left',fontsize=6.2,color='#23323D')
            if key=='AUPRC' and 'prevalence' in metrics.columns:
                prevs=metrics['prevalence'].to_numpy(dtype=float)
                for yi,p in zip(y,prevs):
                    if np.isfinite(p):
                        ax.plot([p,p],[yi-.30,yi+.30],color='#23323D',lw=1.1,zorder=4)
                ax.plot([],[],color='#23323D',lw=1.1,label='Random baseline (prevalence)')
                ax.legend(frameon=False,fontsize=6,loc='lower center',bbox_to_anchor=(.5,-.34))
            elif key=='AUROC':
                ax.axvline(0.5,color='#7C8995',ls='--',lw=.8,zorder=1,label='Random baseline (0.50)')
                ax.legend(frameon=False,fontsize=6,loc='lower center',bbox_to_anchor=(.5,-.34))
            ax.set(yticks=y,yticklabels=metrics.target,xlim=(0,1.08),xticks=[0,.2,.4,.6,.8,1.0],xlabel=key,title=title)
            ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
        return export(fig,out,'T6_heldout_target_performance',groups=[list(axes)])
