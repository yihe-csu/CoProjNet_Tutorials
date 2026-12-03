"""Original author drawing code. Loaded only by the explicit, audited t4 adapter.
See release/manuscript_panel_manifest.csv and figure_provenance/t4.json.
"""
def bounds(frame, pad):
    lo = frame[COORDS[:2]].min().to_numpy()
    hi = frame[COORDS[:2]].max().to_numpy()
    extra = (hi-lo).max()*pad
    return np.array([lo-extra,hi+extra])

def canvas(w,h):
    return plt.figure(figsize=(w/25.4,h/25.4))

def place(fig,x,y,w,h,o=(0,0)):
    fw,fh=fig.get_size_inches()*25.4
    return fig.add_axes([(x+o[0])/fw,1-(y+o[1]+h)/fh,w/fw,h/fh])

def label(fig,x,y,text,o=(0,0),**kwargs):
    fw,fh=fig.get_size_inches()*25.4
    return fig.text((x+o[0])/fw,1-(y+o[1])/fh,text,va='top',**kwargs)

def dots_legend(fig, spec, x, y, o=(0,0), *, columns=None, marker='o'):
    fw,fh=fig.get_size_inches()*25.4
    handles=[Line2D([],[],ls='',marker=marker,ms=3.1,mfc=c,mec='none',label=t)
             for t,c in spec]
    return fig.legend(handles=handles,loc='upper left',
                      bbox_to_anchor=((x+o[0])/fw,1-(y+o[1])/fh),frameon=False,
                      borderaxespad=0,ncol=columns or len(spec),fontsize=6,
                      handlelength=.75,handletextpad=.33,columnspacing=.86)

def map_axes(ax, frame, limits, size, *, dark=True):
    ax.set(xlim=limits[:,0],ylim=limits[:,1],aspect='equal')
    ax.set_axis_off()
    if dark:
        ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fc=BLACK,ec='none',zorder=-5))

def heading(fig,letter,title,o):
    label(fig,1,1.25,letter,o,fontsize=8,weight='bold')
    label(fig,6,1.25,title,o,fontsize=7,weight='bold')

def draw_candidates(ax,frame,limits,*,zoom=False):
    map_axes(ax,frame,limits,.6)
    sizes=[1.15,7,9] if zoom else [.66,4.2,5.9]
    for (kind,color), size in zip(COLORS.items(),sizes,strict=True):
        q=frame.loc[frame['class'].eq(kind)]
        ax.scatter(q.ML_new,q.DV_new,s=size,c=color,lw=0,
                   rasterized=kind=='Other cells',zorder=2 if kind=='Other cells' else 4)

def draw_panel_f(fig,o=(0,0),*,clean=False):
    if not clean:
        heading(fig,'g','Spatial prioritization of ENTl-I candidates',o)
        label(fig,3,6,'IT_slice_11 · 100 pooled candidates · 46 strict consensus',o,fontsize=6.2)
        label(fig,23,10.6,'Whole section',o,ha='center',fontsize=6.2)
        label(fig,70,10.6,'Left ILA window',o,ha='center',fontsize=6.2)
    top=1 if clean else 15
    ax=place(fig,2,top,42,39,o)
    zoom=place(fig,51,top,38,39,o)
    draw_candidates(ax,case,FULL)
    draw_candidates(zoom,case.loc[inside],ZOOM,zoom=True)
    ax.add_patch(Rectangle(ZOOM[0],*(ZOOM[1]-ZOOM[0]),fill=False,
                           ec='#CFD6DB',lw=.5,zorder=6))
    for y in ZOOM[:,1]:
        fig.add_artist(ConnectionPatch(
            xyA=(ZOOM[1,0],y),coordsA=ax.transData,xyB=(ZOOM[0,0],y),coordsB=zoom.transData,
            color='#95A4AE',lw=.43,zorder=5))
    if not clean:
        dots_legend(fig,list(COLORS.items()),3,56,o)
        label(fig,3,60,'ENTl-I unmeasured in the spatial assay',o,fontsize=6)
    return [ax,zoom]

def mark_priority(fig,x,y,o):
    fw,fh=fig.get_size_inches()*25.4
    fig.add_artist(Line2D([(x+o[0])/fw],[1-(y+o[1])/fh],transform=fig.transFigure,
                          ls='',marker='D',ms=2.7,mfc='white',mec=INK,mew=.55))

def draw_panel_g(fig,o=(0,0),*,clean=False):
    if not clean:
        heading(fig,'h','Cross-reference regional support',o)
    start=15
    heat=place(fig,13,start,30,34.3,o)
    counts=place(fig,47,start,20,34.3,o)
    sections=place(fig,72,start,15,34.3,o)
    for ax in [heat,counts,sections]:
        ax.set(ylim=(7,0),yticks=[])
    label(fig,28,6.3,'Relative candidate allocation',o,ha='center',fontsize=6.2)
    for i,title in enumerate(['Pooled','Adult2','Adult3']):
        label(fig,18+i*10,11.1,title,o,ha='center',fontsize=6)
    label(fig,57,7.3,'Strict consensus\ncandidates',o,ha='center',fontsize=6,linespacing=1.12)
    label(fig,79.5,7.3,'Sections with\nconsensus',o,ha='center',fontsize=6,linespacing=1.12)
    matrix=r[fields].to_numpy()
    heat.pcolormesh(np.arange(4),np.arange(8),matrix,cmap=cmap,norm=norm,
                    edgecolors='white',linewidth=.45)
    heat.set(xlim=(0,3))
    heat.axis('off')
    for i,region in enumerate(REG):
        center=start+(i+.5)*4.9
        if region in passed:
            mark_priority(fig,2.3,center,o)
        label(fig,4.5,center-1.12,region,o,fontsize=6.1,weight='bold' if region=='ILA' else 'normal')
        for j in range(3):
            rgb=np.array(cmap(norm(matrix[i,j]))[:3])
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            text_color='white' if linear@[.2126,.7152,.0722]<.179 else '#19252B'
            heat.text(j+.5,i+.5,f'{matrix[i,j]:.3f}',ha='center',va='center',fontsize=6,color=text_color)
    values=[r.n_strict_consensus,r.n_strict_consensus_sections]
    maximum=int(np.ceil((max(values[0])+35)/100)*100)
    for ax,series,cap,ticks in [(counts,values[0],maximum,[0,maximum//2,maximum]),
                                (sections,values[1],36,[0,18,36])]:
        ax.barh(np.arange(7)+.5,series.to_numpy(),height=.52,
                color=[ANAT['ILA'] if region=='ILA' else '#ABBAC2' for region in REG],lw=0)
        ax.set_xlim(0,cap)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        for side in ('top','right','left'):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis='x',length=1.5,pad=1,width=.4)
        for i,(region,value) in enumerate(series.items()):
            within=value>cap*.80
            ax.text(value-cap*.032 if within else value+cap*.032,i+.5,f'{int(value)}',
                    fontsize=6,ha='right' if within else 'left',va='center',
                    color='white' if within and region=='ILA' else '#18252E',
                    weight='bold' if region=='ILA' else 'normal')
    heat.add_patch(Rectangle((0,REG.index('ILA')),3,1,fill=False,ec=ANAT['ILA'],lw=.7))
    cb=place(fig,13,54.6,30,1.7,o)
    colorbar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cb,
                         orientation='horizontal',ticks=[0,1,vmax])
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor('face')
    colorbar.outline.set_linewidth(.35)
    cb.tick_params(length=1.2,width=.35,pad=1)
    mark_priority(fig,49,55.4,o)
    label(fig,51,54.3,'Descriptive priority screen met',o,fontsize=6)
    label(fig,13,60.2,'1 = proportional allocation',o,fontsize=6)
    fig.canvas.draw()
    bounds=np.array([ax.get_position().bounds for ax in (heat,counts,sections)])
    np.testing.assert_allclose(bounds[:,[1,3]],np.repeat(bounds[:1,[1,3]],3,axis=0),atol=1e-10)
    rows=np.array([ax.transData.transform(np.column_stack([np.zeros(7),np.arange(7)+.5]))[:,1]
                   for ax in (heat,counts,sections)])
    np.testing.assert_allclose(rows,np.repeat(rows[:1],3,axis=0),atol=1e-7)
    return [heat,counts,sections,cb]