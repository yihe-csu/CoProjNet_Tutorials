def figure(w,h):
    fig=plt.figure(figsize=(w/25.4,h/25.4),facecolor="white")
    fig.mm=(w,h)
    fig.comparable={}
    fig.rows=[]
    fig.cols=[]
    return fig

def xy_fig(fig,x,y):
    return x/fig.mm[0],1-y/fig.mm[1]

def place(fig,x,y,w,h,panel=None,facecolor=None):
    left,bottom=xy_fig(fig,x,y+h)
    ax=fig.add_axes([left,bottom,w/fig.mm[0],h/fig.mm[1]],facecolor=facecolor)
    if panel:
        fig.comparable[ax]=panel
    return ax

def text_at(fig,x,y,message,**options):
    opts=dict(va="center",ha="left",fontsize=6,color="black")
    opts.update(options)
    return fig.text(*xy_fig(fig,x,y),message,**opts)

def rect(fig,x,y,w,h,**kwargs):
    left,bottom=xy_fig(fig,x,y+h)
    patch=Rectangle((left,bottom),w/fig.mm[0],h/fig.mm[1],
                    transform=fig.transFigure,clip_on=False,**kwargs)
    fig.add_artist(patch)
    return patch

def strip(fig,x,y,w,h,message,size=6):
    rect(fig,x,y,w,h,facecolor=STRIP,edgecolor="none",zorder=1)
    text_at(fig,x+w/2,y+h/2,message,rotation=90,ha="center",fontsize=size,zorder=3)

def map_axis(fig,x,y,w,h,panel=None,tile=True):
    ax=place(fig,x,y,w,h,panel=panel,facecolor="black")
    ax.set(xlim=ML,ylim=DV,aspect="equal",adjustable="box")
    ax.set_axis_off()
    # axis-off omits an axes patch in SVG. A fixed figure-level rectangle
    # supplies the original black tile while coordinates retain equal scale.
    if tile:
        rect(fig,x,y,w,h,facecolor="black",edgecolor="white",linewidth=.45,zorder=-2)
    return ax

def measured_map(ax,target,area=.6):
    positive=measured[target].astype(bool)
    for selection,color in ((~positive,BG),(positive,POSITIVE)):
        f=measured.loc[selection]
        ax.scatter(f.ML_new,f.DV_new,s=area,color=color,lw=0)

def prediction_map(ax,frame,binary=True,area=.6):
    if binary:
        positive=frame.predicted_positive
        for selection,color in ((~positive,BG),(positive,POSITIVE)):
            f=frame.loc[selection]
            ax.scatter(f.aligned_ML,f.aligned_DV,s=area,color=color,lw=0)
    else:
        frame=frame.sort_values("ensemble_score",kind="stable")
        ax.scatter(frame.aligned_ML,frame.aligned_DV,s=area,c=frame.ensemble_score,
                   cmap=SCORES,vmin=0,vmax=1,lw=0)
def scatter_source(ax,model,reference_line=True):
    d=main.loc[main.model.eq(model)&main.paired_valid].copy()
    values=d[[source_obs,source_pred]].to_numpy().T
    density=gaussian_kde(values)(values)
    order=np.argsort(density,kind="stable")
    ax.scatter(values[0,order],values[1,order],c=density[order],cmap=DENSITY,
               s=9,lw=0,clip_on=False,zorder=3)
    cp=d.target.eq(case)
    ax.scatter(d.loc[cp,source_obs],d.loc[cp,source_pred],s=16,facecolor="none",
               edgecolor="black",lw=.5,zorder=4,clip_on=False)
    slope,intercept=np.polyfit(values[0],values[1],1)
    xline=np.array([values[0].min(),values[0].max()])
    if reference_line:
        ax.plot([0,1],[0,1],color="#D5D5D5",ls=(0,(2,2)),lw=.4,zorder=0)
    assert slope>0
    line_y=np.clip(intercept+slope*xline,0,1)
    line_x=(line_y-intercept)/slope
    ax.plot(line_x,line_y,color="black",lw=.65,zorder=5)
    ax.set(xlim=(0,1),ylim=(0,1),aspect="equal")
    ax.set_xticks([0,.5,1],["0","0.5","1"])
    ax.set_yticks([0,.5,1],["0","0.5","1"])
    ax.tick_params(length=2,width=.5,pad=1.6,labelsize=6)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.5)
    ax.text(.95,.07,f"r = {pearson['main',model]:.3f}",transform=ax.transAxes,
            fontsize=7,ha="right",va="bottom")
    return slope,intercept

def draw_h(fig,x=0,y=0,w=108,h=78):
    heading(fig,x+1,y+1,"H")
    left=x+10
    top=y+7
    gap=.55
    tile_w=(w-12-2*gap)/3
    tile_h=(h-14-gap)/2
    ids=[[],[]]
    for row in range(2):
        ty=top+row*(tile_h+gap)
        strip(fig,x+5,ty,4.2,tile_h,
              "SPIDER-seq measured" if row==0 else "Predicted on MERFISH")
        for col,target in enumerate(show_targets):
            tx=left+col*(tile_w+gap)
            key=f"H{row}_{col}"
            ids[row].append(key)
            rect(fig,tx,ty,tile_w,tile_h,facecolor="black",edgecolor="white",linewidth=.45,zorder=-2)
            ax=map_axis(fig,tx,ty+4.7,tile_w,tile_h-5.3,panel=key,tile=False)
            if row==0:
                measured_map(ax,target,.58)
            else:
                prediction_map(ax,subset("Full",target),True,.58)
            text_at(fig,tx+tile_w/2,ty+2.6,target,ha="center",color="white",fontsize=7)
            if row==0:
                fig.cols.append([key,f"H1_{col}"])
    fig.rows.extend(ids)
    text_at(fig,x+10,y+h-2.2,"Yellow · measured / predicted positive    Dark blue · other cells",fontsize=6)
