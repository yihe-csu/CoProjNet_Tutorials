def axmm(fig,box):
    x,y,w,h=box
    fw,fh=fig.get_size_inches()*25.4
    ax=fig.add_axes((x/fw,1-(y+h)/fh,w/fw,h/fh))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax

def textmm(fig,x,y,label,**kw):
    w,h=fig.get_size_inches()*25.4
    return fig.text(x/w,1-y/h,label,va=kw.pop('va','top'),**kw)

def figure(mm):
    return plt.figure(figsize=np.asarray(mm)/25.4)

def add_backdrop(fig,box,color):
    ax=axmm(fig,box)
    ax.set_facecolor(color)
    return ax

def fit(box,aspect):
    x,y,w,h=box
    fitted_w=min(w,h*aspect)
    fitted_h=fitted_w/aspect
    return x+(w-fitted_w)/2,y+(h-fitted_h)/2,fitted_w,fitted_h

def atlas_view(fig,box):
    w,h=locator['pixels']
    ax=axmm(fig,fit(box,w/h))
    ax.imshow(atlas_rgb,extent=(0,1,0,1),aspect='auto',interpolation='none')
    for role,colour,offset in [('ila','#E2C3FF',(.09,.14)),('entl','#8FE4E7',(-.085,-.12))]:
        xy=np.array(locator['atlas_uv'][f'{role}_H{hemisphere}'])
        ax.annotate('ILA' if role=='ila' else 'ENTl',xy,xycoords='axes fraction',xytext=xy+offset,
            textcoords='axes fraction',ha='center',va='center',fontsize=6.7,color=colour,
            arrowprops=dict(arrowstyle='-',lw=.55,color=colour,shrinkA=3,shrinkB=2),annotation_clip=False)
    ax.text(.965,.095,'CCF2017 · H2',transform=ax.transAxes,color='white',fontsize=6.15,
            va='bottom',ha='right')
    return ax

def scale_bar(ax,bounds,um_per_pixel,length,anchor=(.06,.90)):
    x0,y0,x1,y1=bounds
    start=x0+anchor[0]*(x1-x0)
    y=y0+anchor[1]*(y1-y0)
    end=start+length/um_per_pixel
    assert x0<start<end<x1 and y0<y<y1
    ax.plot([start,end],[y,y],color='white',lw=.85,solid_capstyle='butt')
    ax.text((start+end)/2,y-.026*(y1-y0),'1 mm' if length==1000 else '500 μm',
            color='white',fontsize=6.0,ha='center',va='bottom')

def fluorescence(fig,box,role,view,roi=True,markers=True):
    data=views[role]
    im=data[view]
    x0,y0,x1,y1=data[view+'_box']
    ax=axmm(fig,fit(box,(x1-x0)/(y1-y0)))
    ax.imshow(im,extent=(x0,x1,y1,y0),interpolation='none')
    ax.set(xlim=(x0,x1),ylim=(y1,y0),aspect='equal')
    scale_bar(ax,(x0,y0,x1,y1),data['um_per_full_pixel'],1000 if view=='overview' else 500)
    if view=='overview' and roi:
        a,b,c,d=data['zoom_box']
        ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,edgecolor='white',lw=.51))
    if view=='zoom' and markers:
        px,py=data['point']
        ax.scatter([px],[py],s=8,marker='+',c='white',lw=.61,alpha=.95)
    return ax

def connect_roi(fig,overview,zoom,role):
    x0,y0,x1,y1=views[role]['zoom_box']
    x=(x0+x1)/2
    y=views[role]['overview_box'][3]
    overview.plot([x,x],[y1,y],lw=.48,color='white',alpha=.9,solid_capstyle='butt')
    p0=fig.transFigure.inverted().transform(overview.transData.transform((x,y)))
    bottom=zoom.get_position()
    # The inter-image line ends on the zoom frame. It is a layout connector.
    right=np.clip(p0[0],bottom.x0+.012,bottom.x1-.012)
    fig.add_artist(Line2D([p0[0],right],[p0[1],bottom.y1],transform=fig.transFigure,
                          color=NEUTRAL,lw=.48,solid_capstyle='butt'))

def coronal(fig,box,detail=False):
    ax=axmm(fig,box)
    ax.contour(atlas_coronal>0,levels=[.5],colors=['#000000'],linewidths=.47)
    ax.contourf(target_coronal,levels=[.5,1.5],colors=[ENTL])
    ax.scatter(float(target.max_voxel_z)/25,float(target.max_voxel_y)/25,s=8 if detail else 10,
               marker='+',c='#000000',linewidths=.61)
    ax.set(xlim=(222,456) if detail else (0,456),ylim=(290,95) if detail else (290,0),aspect='equal')
    return ax

def main_plate(letter=True):
    fig=figure((WIDTH_MM,HEIGHT_MM))
    if letter:
        textmm(fig,3.4,2.05,'j',fontsize=8.8,weight='bold')
    textmm(fig,8.0,2.50,'Independent anterograde tracing',fontsize=7.8,weight='bold')
    textmm(fig,8.0,6.75,f'Allen {EXPERIMENT} · {case.transgenic_line}',fontsize=6.4)
    atlas_view(fig,(3.4,10.65,67.2,23.52))
    over_axes=[]
    paired=[]
    for role,x in zip(('injection','target'),(3.4,38.1)):
        textmm(fig,x,35.4,TITLE[role],fontsize=7.0,weight='bold')
        over_box=(x,39.15,32.5,16.7)
        over_axes.append(add_backdrop(fig,over_box,'black'))
        overview=fluorescence(fig,over_box,role,'overview')
        if role=='injection':
            zoom_box=(x,57.35,32.5,20.85)
            add_backdrop(fig,zoom_box,'black')
        else:
            zoom_box=(x,57.35,22.15,20.85)
        enlarged=fluorescence(fig,zoom_box,role,'zoom')
        paired.append((overview,enlarged,role))
    coronal(fig,(61.05,58.55,9.55,12.5),detail=True)
    textmm(fig,65.83,72.15,'CCF2017\nanatomical\nreference',ha='center',fontsize=6.0,linespacing=1.2)
    textmm(fig,3.4,79.05,'+  Injection centre',fontsize=6.05)
    textmm(fig,38.1,79.05,'+  ENTl reference point',fontsize=6.05)
    fig.canvas.draw()
    for a,b,role in paired:
        connect_roi(fig,a,b,role)
    fw,fh=fig.get_size_inches()*25.4
    rule=1-82.22/fh
    fig.add_artist(Line2D([3.4/fw,70.6/fw],[rule,rule],transform=fig.transFigure,lw=.43,color='#000000'))
    textmm(fig,3.4,83.0,f'{100*case.ILA_fraction:.1f}%',fontsize=8.65,weight='bold',color=ILA_TEXT)
    textmm(fig,38.1,83.0,f'{target.projection_volume:.4f} mm³',fontsize=8.65,weight='bold',color=ENTL_TEXT)
    textmm(fig,3.4,87.05,'ILA injection fraction',fontsize=6.25)
    textmm(fig,38.1,87.05,'ENTl projection volume',fontsize=6.25)
    if letter:
        require_matplotlib_panel_alignment(fig,axes=over_axes,panel_ids=['io','to'],
            row_groups=[['io','to']],column_groups=[],
            json_out=SRC/'Fig5j_overviews_alignment.json')
        # The two enlargements fill different widths to reserve a real atlas inset.
        # Compare their upper edges directly in physical millimetres.
        edges=[row[1].get_position().y1*HEIGHT_MM for row in paired]
        assert abs(edges[0]-edges[1])<.55,edges
    return fig
