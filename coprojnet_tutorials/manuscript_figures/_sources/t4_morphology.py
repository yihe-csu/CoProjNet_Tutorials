def image_from(path):
    with Image.open(path) as image:
        return image.convert('RGB')

def label(ax,name,uv,position,color):
    ax.annotate(name,xy=uv,xytext=position,xycoords='axes fraction',textcoords='axes fraction',
                color=color,fontsize=6.5,weight='medium',ha='center',va='center',
                arrowprops=dict(arrowstyle='-',color=color,lw=.75,shrinkA=3,shrinkB=5),
                annotation_clip=False)

def draw_morphology_plate(fig,box,render,colors,annotated=True):
    local=render['view']=='ENTl_local_3D'
    mm=(86.,54.) if local else (96.,65.)
    source=image_from(render['image'])
    px=tuple(render['pixels'])
    assert source.size==px

    ax=image_axis(fig,box,px[0]/px[1])
    ax.imshow(source,extent=(0,1,0,1),aspect='auto',interpolation='antialiased',rasterized=True)
    ax.set_axis_off()
    bar_um=200 if local else 2000
    physical_width=2*render['camera']['parallel_scale_um']*px[0]/px[1]
    span=bar_um/physical_width
    if annotated:
        ax.text(.048,.945,render['neuron'],transform=ax.transAxes,color='white',fontsize=7,
                ha='left',va='top',weight='medium')
        x,y=.048,.082
        ax.plot([x,x+span],[y,y],transform=ax.transAxes,color='white',lw=1.05,solid_capstyle='butt')
        ax.text(x+span/2,y+.024,'200 μm' if local else '2 mm',transform=ax.transAxes,
                color='white',fontsize=6,ha='center',va='bottom')
        if local:
            ax.text(.952,.945,'ENTl',transform=ax.transAxes,ha='right',va='top',fontsize=6.5,weight='medium',
                    color='#8AD3DD')
        else:
            uv=np.array(render['projected_marker_uv'])
            ends=uv[1:].mean(0)
            label(ax,'ILA',uv[0],uv[0]+[-.095,.09],colors['soma'])
            label(ax,'ENTl',ends,ends+[-.072,-.115],'#8AD3DD')
    return ax
