"""Original author drawing code. Loaded only by the explicit, audited t4 adapter.
See release/manuscript_panel_manifest.csv and figure_provenance/t4.json.
"""
def canvas(w,h): return plt.figure(figsize=(w/25.4,h/25.4))

def place(fig,x,y,w,h):
    fw,fh=fig.get_size_inches()*25.4
    return fig.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])

def compact_axis(fig,origin,size):
    a=place(fig,*origin,*size);a.set(xlim=(0,size[0]),ylim=(size[1],0));a.axis('off');return a

def compact_heading(ax,letter,title):
    ax.text(2,3.8,letter,fontsize=8,weight='bold',va='center')
    ax.text(8,3.8,title,fontsize=7,va='center')


def draw_panel_d_gain(fig=None,origin=(0,0)):
    if fig is None:fig=canvas(65,35)
    ax=compact_axis(fig,origin,(65,35));compact_heading(ax,'d','Screening gains')
    C=CD_COLORS
    ax.text(8,8,'3,600 candidates · 36 sections',fontsize=5.8,va='center',color=C['ink'])
    scale=.76
    for y,r in zip([13.5,21],gain_plot.itertuples()):
        ax.text(2,y,r.target,fontsize=6.5,va='center',color=C['ink'])
        ax.add_patch(Rectangle((16,y-.85),r.delta_hits*scale,1.7,fc=TARGET_COLORS[r.target],ec='none'))
        ax.text(16+r.delta_hits*scale+1.8,y,f'+{r.delta_hits}',fontsize=7.5,weight='bold',va='center',color=TARGET_COLORS[r.target])
        ax.text(16,y+3.4,f'{r.neural_hits:,} → {r.joint_hits:,}',fontsize=5.8,va='center',color=C['ink'])
    ax.plot([16,54],[26.8,26.8],color='#7F8D96',lw=.4)
    for v in [0,25,50]:
        x=16+v*scale;ax.plot([x,x],[26.8,27.5],color='#7F8D96',lw=.4)
        ax.text(x,28.7,str(v),ha='center',va='center',fontsize=5.5,color=C['ink'])
    ax.text(35,31.5,'Additional detected hits',ha='center',va='center',fontsize=5.8,color=C['ink'])
    ax.text(35,33.9,'(Joint − Reference-only neural)',ha='center',va='center',fontsize=5.6,color=C['ink'])
    return fig,ax