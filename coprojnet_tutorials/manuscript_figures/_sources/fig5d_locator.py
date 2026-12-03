"""Original author drawing code. Loaded only by the explicit, audited t4 adapter.
See release/manuscript_panel_manifest.csv and figure_provenance/t4.json.
"""
def world_vertices(mesh):return mesh['vertices']@DISPLAY_ROTATION.T/1000.

def make_collection(mesh,color,alpha,zorder):
    v=world_vertices(mesh);faces=mesh['faces'];tri=v[faces]
    normal=(mesh['normals']@DISPLAY_ROTATION.T)[faces].mean(axis=1)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-20)
    strength=.66+.34*LIGHT.shade_normals(normal,fraction=.9)
    rgb=np.asarray(to_rgb(color));fc=np.ones((len(tri),4));fc[:,:3]=rgb[None,:]*strength[:,None];fc[:,3]=alpha
    collection=Poly3DCollection(tri,facecolors=fc,edgecolors='none',linewidths=0,
        antialiased=False,zsort='average',zorder=zorder)
    return collection

def draw_surface(mesh,color):
    fig=plt.figure(figsize=(22/25.4,20/25.4),dpi=MASTER_DPI)
    fig.patch.set_alpha(0)
    ax=fig.add_axes([0,0,1,1],projection='3d',computed_zorder=False)
    ax.patch.set_alpha(0);ax.set_axis_off();ax.set_proj_type('ortho')
    ax.view_init(elev=CAMERA['elev_deg'],azim=CAMERA['azim_deg'],roll=CAMERA['roll_deg'])
    ax.set_box_aspect(EXTENT,zoom=CAMERA['zoom'])
    ax.set_xlim(WORLD_MIN[0]-PAD[0],WORLD_MAX[0]+PAD[0]);ax.set_ylim(WORLD_MIN[1]-PAD[1],WORLD_MAX[1]+PAD[1]);ax.set_zlim(WORLD_MIN[2]-PAD[2],WORLD_MAX[2]+PAD[2])
    ax.add_collection3d(make_collection(mesh,color,1.,1))
    return fig,ax

def render_surface(mesh,color):
    fig,ax=draw_surface(mesh,color)
    payload=io.BytesIO();fig.savefig(payload,format='png',dpi=MASTER_DPI,transparent=True,bbox_inches=None,pad_inches=0)
    projection=ax.get_proj().copy();plt.close(fig)
    return PILImage.open(io.BytesIO(payload.getvalue())).convert('RGBA'),projection

def common_brain_context():
    global _BRAIN_CONTEXT,_VIEWPORT_CROP,_BRAIN_PROJECTION
    if _BRAIN_CONTEXT is None:
        brain,_BRAIN_PROJECTION=render_surface(brain_mesh,COLORS['brain'])
        pix=np.array(brain);nz=np.argwhere(pix[:,:,3]>1)
        lo=nz.min(0);hi=nz.max(0)+1;center=(lo+hi)/2
        # One brain-derived viewport for both targets: remove blank margins only.
        # It is a common camera/viewport adjustment, never a target-specific crop or size change.
        w=max((hi[1]-lo[1])/.90,(hi[0]-lo[0])/.90*1.1);h=w/1.1
        _VIEWPORT_CROP=(int(np.floor(center[1]-w/2)),int(np.floor(center[0]-h/2)),int(np.ceil(center[1]+w/2)),int(np.ceil(center[0]+h/2)))
        assert _VIEWPORT_CROP[0]>=0 and _VIEWPORT_CROP[1]>=0 and _VIEWPORT_CROP[2]<=brain.width and _VIEWPORT_CROP[3]<=brain.height
        pix[:,:,3]=(pix[:,:,3].astype(float)*BRAIN_OPACITY).round().astype(np.uint8)
        _BRAIN_CONTEXT=PILImage.fromarray(pix)
    return _BRAIN_CONTEXT