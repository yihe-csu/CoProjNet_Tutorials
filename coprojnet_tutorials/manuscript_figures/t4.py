"""Consolidated Figure 5b/d/f/g/h/i/j plotting module (zero _sources/ exec, reuses src.plot 3D renderer)."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import hashlib
import io
import json
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image as PILImage
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation
from ..core import export, verify_inputs
from .t3 import _render_atlas_surface as render_atlas_surface

REG = ["MOs", "ACAd", "ACAv", "PL", "ILA", "DP", "ORBm"]
ANAT = dict(zip(REG, ["#315D86", "#C9778C", "#D9AB45", "#38978F", "#8874AA", "#CD7851", "#8A9D4B"]))
SPATIAL_COLORS = {"Other cells": "#273745", "Other pooled candidates": "#E5AD4F", "Strict consensus": "#50D8B8"}
TARGET_COLORS = {"BLA-I": "#C00000", "ACB-I": "#4472C4"}
CD_COLORS = dict(
    reference="#B86858", reference_pale="#F4E6E1", spatial="#287E79", spatial_pale="#E6F1EE",
    encoder="#233D57", head="#E7EDF1", neural="#879BAA", logistic="#B8864A",
    joint="#233D57", ink="#26343C", guide="#D9E0E4", hidden="#A88244",
)
COORDS = ["ML_new", "DV_new", "AP_new"]
INK, BLACK = "#23323D", "#070A0D"
_ALLEN_ATLAS_REGIONS = (
    ("MOs", 993, "fede68a456c4c93f945dd91ce7fd838bf7524821c92353959e4e82c9186e9aff"),
    ("PL", 972, "80bb1ff4ab869fcfa6ad3bcc7953cb7477201266050bde8697ae7a1a04261eb6"),
    ("ORBm", 731, "6866eaecd08bce269aa757fe32ce509a3c22de4a636a1a1f3ebcae0e3f687f37"),
    ("ACAd", 39, "62872f3a6f534655c6df6b8ee978f14a924d06dd79f96ed49f15bc332aa6b688"),
    ("ILA", 44, "c32296df23497f5f04e19d677049467d27ecd16975b0f9907712506658323f13"),
    ("DP", 814, "c0d4a15586c03846359aa8eced38e9496e539efc94430c7e2df4c96de58f12ae"),
    ("ACAv", 48, "abcecd0a68321a59752cd3399a164ab14fc127025f698dbd455afa9d001546a7"),
)

STYLE = {
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 6.2, "axes.labelsize": 6, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.45,
    "svg.fonttype": "none", "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.bbox": None,
}
EXTENDED_STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.45, "text.color": "black", "axes.labelcolor": "black",
    "figure.facecolor": "white", "savefig.bbox": None, "svg.fonttype": "none", "pdf.fonttype": 42,
}


def _inputs(data_dir):
    data_dir = Path(data_dir)
    directory = data_dir / "manuscript_figures" / "t4"
    if not directory.is_dir():
        directory = data_dir if (data_dir / "input_manifest.json").is_file() else directory
    manifest = json.loads((directory / "input_manifest.json").read_text(encoding="utf-8"))
    records = manifest["files"] if isinstance(manifest, dict) else manifest
    for record in records:
        p = directory / record["file"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Frozen Tutorial 4 input changed: {p.name}")
    return directory


def _extended_inputs(data_dir):
    folder = Path(data_dir) / "manuscript_figures/t4_extended"
    verify_inputs(folder)
    return folder


def _mesh(path):
    with np.load(path, allow_pickle=False) as saved:
        vertices = saved["vertices"].astype(float)
        faces = saved["faces"].astype(np.int64)
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert np.isfinite(vertices).all() and faces.min() >= 0 and faces.max() < len(vertices)
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(vertices)
    for column in faces.T:
        np.add.at(normals, column, face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    return dict(vertices=vertices, faces=faces, normals=normals)


def _locator_images(directory):
    brain_mesh = _mesh(directory / "brain_context_mesh_native_AP_DV_ML_um.npz")
    DISPLAY_ROTATION = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    world = brain_mesh["vertices"] @ DISPLAY_ROTATION.T / 1000.0
    WORLD_MIN, WORLD_MAX = world.min(0), world.max(0)
    EXTENT = WORLD_MAX - WORLD_MIN
    PAD = 0.025 * EXTENT
    LIGHT = LightSource(azdeg=315, altdeg=40)
    MASTER_DPI = 3048.0
    BRAIN_OPACITY = 0.28
    CAMERA = dict(elev_deg=25.0, azim_deg=-135.0, roll_deg=0.0, zoom=1.12)
    COLORS = dict(brain="#A6ADB3")
    _BRAIN_CONTEXT = None
    _VIEWPORT_CROP = None
    _BRAIN_PROJECTION = None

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
        nonlocal _BRAIN_CONTEXT, _VIEWPORT_CROP, _BRAIN_PROJECTION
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

    context = common_brain_context()
    images = {}
    for target in ("BLA", "ACB"):
        mesh = _mesh(directory / f"{target}_left_mesh_native_AP_DV_ML_um.npz")
        assert mesh["vertices"][:, 2].max() < 5700
        layer, projection = render_surface(mesh, TARGET_COLORS[target + "-I"])
        np.testing.assert_array_equal(projection, _BRAIN_PROJECTION)
        images[target] = PILImage.alpha_composite(context, layer).crop(_VIEWPORT_CROP)
    return images


def _read_obj_surfaces(atlas_dir):
    regions = []
    for name, sid, expected in _ALLEN_ATLAS_REGIONS:
        p = atlas_dir / f"{sid}.obj"
        obj = p.read_bytes()
        assert hashlib.sha256(obj).hexdigest() == expected, p
        vertices = np.array([
            [float(v) for v in line.split()[1:4]]
            for line in obj.splitlines() if line.startswith(b"v ")
        ])
        faces = np.array([
            [int(v.split(b"/")[0]) - 1 for v in line.split()[1:]]
            for line in obj.splitlines() if line.startswith(b"f ")
        ], dtype=np.int64)
        assert faces.ndim == 2 and faces.shape[1] == 3
        regions.append((name, np.array([5.7, 0.05, 5.2]) - vertices[:, ::-1] / 1000, faces))
    return regions


def _candidate_and_ila_images(d, atlas_dir):
    vendor = Path(__file__).resolve().parents[2] / "vendor" / "CoProjNet"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from src.plot import load_allen_atlas_meshes, _prepare_spatial_view, _spatial_rasterizers

    meshes_3d = load_allen_atlas_meshes(mesh_dir=atlas_dir)
    xyz = d[COORDS].to_numpy(dtype=float)
    centers, edges, inv_depth, focal, ox, oy, size = _prepare_spatial_view(xyz, meshes_3d)
    draw_spheres, draw_edges = _spatial_rasterizers()
    width, height = size
    rgba = np.zeros((2 * height, 2 * width, 4), np.uint8)
    depth = np.full(rgba.shape[:2], np.inf, np.float32)
    radii = {"Other cells": 0.0033, "Other pooled candidates": 0.0115, "Strict consensus": 0.016}
    for kind, color in SPATIAL_COLORS.items():
        rgb = np.rint(np.array(mpl.colors.to_rgb(color)) * 255).astype(np.uint8)
        draw_spheres(rgba, depth, centers[d["class"].eq(kind)], rgb, radii[kind], focal, ox, oy)
    draw_edges(rgba, depth, edges, inv_depth, np.array([137, 143, 150], dtype=np.uint8), 0.42)
    layer = PILImage.fromarray(rgba)
    image = PILImage.new("RGBA", layer.size, BLACK)
    image.alpha_composite(layer)
    candidate = image.convert("RGB").resize(size, PILImage.Resampling.BOX)

    regions = _read_obj_surfaces(atlas_dir)
    renderer = SimpleNamespace(_prepare_spatial_view=_prepare_spatial_view, _SPHERE_RADIUS=0.01)
    RasterImage = PILImage
    CAMERA = {}

    meshes=[]
    for name, vertices, faces in regions:
        edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
        edges=np.unique(np.sort(edges,axis=1),axis=0)
        meshes.append((name,vertices,edges,len(faces)))
    _, segments, inverse_depth, focal, ox, oy, size = renderer._prepare_spatial_view(xyz,meshes)
    CAMERA['raster_pixels'] = list(size)
    xyz_min=np.minimum(xyz.min(axis=0)-renderer._SPHERE_RADIUS,
                       np.min([v.min(axis=0) for _,v,_,_ in meshes],axis=0))
    xyz_max=np.maximum(xyz.max(axis=0)+renderer._SPHERE_RADIUS,
                       np.max([v.max(axis=0) for _,v,_,_ in meshes],axis=0))
    center=(xyz_min+xyz_max)/2
    distance=np.linalg.norm(xyz_max-xyz_min)/2/np.sin(np.deg2rad(15))
    axis=np.array([-1.,1.,0.])
    rotation=Rotation.from_rotvec(np.deg2rad(-30)*axis/np.linalg.norm(axis)).as_matrix()


    def project_vertices(vertices):
        view=(vertices-center)@rotation.T
        depth=distance-view[:,2]
        return np.column_stack([ox+focal*view[:,0]/depth,oy-focal*view[:,1]/depth]),depth


    offset=0
    for _,vertices,edges,_ in meshes:
        projected, z = project_vertices(vertices)
        np.testing.assert_allclose(projected[edges],segments[offset:offset+len(edges)],atol=1e-8)
        np.testing.assert_allclose(1/z[edges],inverse_depth[offset:offset+len(edges)],atol=1e-8)
        offset+=len(edges)
    assert offset==len(segments)

    vertices_parts, faces_parts, ids_parts = [], [], []
    offset=0
    for name,vertices,faces in regions:
        vertices_parts.append(vertices)
        faces_parts.append(faces+offset)
        ids_parts.append(np.full(len(faces),REG.index(name)+1,dtype=np.uint8))
        offset+=len(vertices)
    vertices, faces, ids = np.vstack(vertices_parts), np.vstack(faces_parts), np.concatenate(ids_parts)
    screen,z = project_vertices(vertices)
    a,b,c=vertices[faces[:,0]],vertices[faces[:,1]],vertices[faces[:,2]]
    face_normals=np.cross(b-a,c-a)
    normals=np.zeros_like(vertices)
    for column in faces.T:
        np.add.at(normals,column,face_normals)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    light=np.array([-.30,.45,-1.])
    light/=np.linalg.norm(light)
    lighting=np.clip(np.abs(((normals@rotation.T)*[1,1,-1])@light),0,1)
    region_fill=['#D9E0E3','#EDF0F1','#DDE3E6','#E5EAEC',ANAT['ILA'],'#D5DDE1','#E8ECEE']
    palette=255*np.array([mpl.colors.to_rgb(c) for c in ['#FFFFFF',*region_fill]])
    ila_face = ids == REG.index('ILA')+1


    def surface_layer(face_subset, opacity, outline_ink):
        rgb,visible=render_atlas_surface(
            screen,1/z,faces[face_subset],ids[face_subset],vertices[:,0],
            lighting,palette,palette[0],0,2*size[0],2*size[1])
        assert (visible>0).any()
        lo=minimum_filter(visible,size=5,mode='constant',cval=0)
        hi=maximum_filter(visible,size=5,mode='nearest')
        marked=(visible>0)&((lo!=visible)|(hi!=visible))
        rgb[marked]=np.rint(.59*rgb[marked]+.41*np.asarray(outline_ink)).astype(np.uint8)
        alpha=np.where(visible>0,opacity,0).astype(np.uint8)
        alpha[marked]=max(opacity,200)
        return RasterImage.fromarray(np.dstack([rgb,alpha]))


    # Apply a translucent context layer because the common atlas camera views
    # ILA through neighbouring regions. Each layer has its own depth pass.
    img=surface_layer(~ila_face,150,[57,70,83])
    img.alpha_composite(surface_layer(ila_face,255,[58,42,84]))
    img=img.resize(size,RasterImage.Resampling.BOX)

    return candidate, img


def _spatial_context(d, directory):
    case = d.loc[d.section_id.eq("IT_slice_11")].copy()
    assert len(case) == 5659 and case.selected_Adult2_Adult3.sum() == 100
    assert case.strict_main_consensus.sum() == 46
    COLORS = SPATIAL_COLORS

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

    FULL = bounds(case, 0.04)
    left_ila = case.loc[case.subregion.eq("ILA") & case.hemisphere.eq("Left")]
    ZOOM = bounds(left_ila, 0.08)
    inside = case.ML_new.between(ZOOM[0, 0], ZOOM[1, 0]) & case.DV_new.between(ZOOM[0, 1], ZOOM[1, 1])
    priority = pd.read_csv(directory / "regional_support.csv")
    r = priority.loc[priority.method.eq("Joint CoProjNet")].set_index("subregion").loc[REG].copy()
    assert r.n_eligible.sum() == 124829
    fields = [
        "pooled_relative_candidate_concentration",
        "Adult2_relative_candidate_concentration",
        "Adult3_relative_candidate_concentration",
    ]
    for concentration, count in zip(fields, ["n_pooled_main_candidates", "n_Adult2_candidates", "n_Adult3_candidates"]):
        np.testing.assert_allclose(r[concentration], (r[count] / 3600) / (r.n_eligible / len(d)), rtol=1e-12)
    for region in REG:
        cells = d.loc[d.subregion.eq(region) & d.strict_main_consensus]
        assert len(cells) == r.loc[region, "n_strict_consensus"]
        assert cells.section_id.nunique() == r.loc[region, "n_strict_consensus_sections"]
    assert r.loc["ILA", "n_strict_consensus"] == 534 and r.loc["ILA", "n_strict_consensus_sections"] == 30
    passed = set(r.index[r.meets_prespecified_descriptive_priority_screen])
    assert passed == {"ILA", "ORBm", "ACAv", "DP"}
    vmax = float(np.ceil(r[fields].to_numpy().max() * 2) / 2)
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=vmax)
    cmap = mpl.colormaps["RdBu_r"]
    return SimpleNamespace(
        canvas=canvas, label=label, place=place, dots_legend=dots_legend,
        draw_panel_f=draw_panel_f, draw_panel_g=draw_panel_g,
    )


def _landscape(data_dir):
    directory = _inputs(data_dir)
    d = pd.read_parquet(directory / "landscape_cells.parquet")
    assert len(d) == 124829 and d.cell_id.is_unique and d.section_id.nunique() == 36
    pooled = d.selected_Adult2_Adult3.to_numpy(bool)
    strict = d.strict_main_consensus.to_numpy(bool)
    assert pooled.sum() == 3600 and strict.sum() == 1593 and np.all(~strict | pooled)
    assert d.groupby("section_id").selected_Adult2_Adult3.sum().eq(100).all()
    d["class"] = np.select([strict, pooled], ["Strict consensus", "Other pooled candidates"], default="Other cells")
    return directory, d, _spatial_context(d, directory)


def plot_reference_transfer(data_dir, output_dir):
    folder = _extended_inputs(data_dir)
    b_prediction_view = pd.read_csv(folder / "transfer_prediction.csv")
    bcase = pd.read_csv(folder / "transfer_revealed.csv")
    summary = pd.read_csv(folder / "transfer_summary.csv")
    perm = pd.read_csv(folder / "transfer_shuffles.csv")
    observed = summary.query("variant_id == 'reference_only_logistic'").iloc[0]
    assert len(b_prediction_view) == len(bcase) == 5659 and b_prediction_view.candidate_selected.sum() == 100
    np.testing.assert_array_equal(b_prediction_view.cell_id, bcase.cell_id)
    np.testing.assert_array_equal(b_prediction_view[["ML_new", "DV_new"]], bcase[["ML_new", "DV_new"]])
    assert int((bcase.candidate_selected & bcase.detected).sum()) == 37
    assert observed.total_hits_at_K == 864 and len(perm) == 20
    np.testing.assert_allclose(perm.total_hits_at_K.mean(), 509.7)
    lo = bcase[["ML_new", "DV_new"]].min().to_numpy()
    hi = bcase[["ML_new", "DV_new"]].max().to_numpy()
    pad = max(hi - lo) * 0.035
    BG = "#DDE3E7"
    CASE = "IT_slice_11"
    LIMITS = np.array([lo - pad, hi + pad])
    SCORE_MAX = 0.20
    B_BLACK, B_BG, B_GOLD, B_GOLD_EDGE, B_TEAL, B_OBS = "#080C12", "#32445B", "#E3B755", "#F6D994", "#46AFA5", "#263A47"
    B_SCORE_CMAP = LinearSegmentedColormap.from_list("reference_logistic_dark_blue", ["#26374B", "#36536D", "#5C839F", "#9ABBC8"])

    def axis_mm(fig,r):
     W,H=fig.get_size_inches()*25.4;x,y,w,h=r
     return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])

    def text_mm(fig,x,y,text,**kw):
     W,H=fig.get_size_inches()*25.4
     return fig.text(x/W,1-y/H,text,va=kw.pop('va','top'),fontsize=kw.pop('fontsize',6),color=kw.pop('color','black'),**kw)

    def heading(fig,y,letter,title):
     text_mm(fig,2,y,letter,fontsize=8,weight='bold');text_mm(fig,7,y+.15,title,fontsize=7)

    def spatial_base(fig,rect,case=bcase):
     a=axis_mm(fig,rect);a.set(xlim=(LIMITS[0,0],LIMITS[1,0]),ylim=(LIMITS[0,1],LIMITS[1,1]))
     a.set_aspect('equal');a.set_axis_off();return a

    def draw_b_spatial(fig,y=0):
     heading(fig,y+2,'b','Reference-derived candidates recover spatially detected neurons')
     text_mm(fig,7,y+9,'Reference-derived BLA-I candidates')
     text_mm(fig,64,y+9,'Revealed spatial BLA-I detections')
     text_mm(fig,7,y+13,'Reference-only logistic · '+CASE)
     text_mm(fig,64,y+13,f'{int(bcase.detected.sum()):,} / {len(bcase):,} spatial detections')
     left=dark_b_axis(fig,[7,y+17,46,36.5]);right=dark_b_axis(fig,[64,y+17,46,36.5])
     # Prediction display uses a deliberately truth-free table and no label-dependent styling.
     d=b_prediction_view
     im=left.scatter(d.ML_new,d.DV_new,c=d.score,s=.72,cmap=B_SCORE_CMAP,norm=Normalize(0,SCORE_MAX),lw=0,rasterized=True,zorder=1)
     selected=d.loc[d.candidate_selected]
     candidates=left.scatter(selected.ML_new,selected.DV_new,s=3.2,c=B_GOLD,edgecolors=B_GOLD_EDGE,linewidths=.15,rasterized=True,zorder=4)
     assert len(im.get_offsets())==5659 and len(candidates.get_offsets())==100
     # Disjoint evaluation categories: every right-map cell is drawn exactly once.
     masks=[~bcase.candidate_selected & ~bcase.detected,~bcase.candidate_selected & bcase.detected,bcase.candidate_selected & bcase.detected,bcase.candidate_selected & ~bcase.detected]
     expected=[4787,772,37,63]
     assert np.stack(masks).sum(axis=0).tolist()==[1]*len(bcase)
     style=[dict(s=.72,c=B_BG,lw=0),dict(s=1.15,c=B_TEAL,lw=0),dict(s=3.2,c=B_GOLD,edgecolors=B_GOLD_EDGE,linewidths=.15),dict(s=5.2,facecolors='none',edgecolors=B_GOLD,linewidths=.50)]
     for z,(mask,n,kw) in enumerate(zip(masks,expected,style),1):
      sub=bcase.loc[mask];assert len(sub)==n
      artist=right.scatter(sub.ML_new,sub.DV_new,rasterized=True,zorder=z,**kw)
      assert len(artist.get_offsets())==n
     assert left.get_xlim()==right.get_xlim() and left.get_ylim()==right.get_ylim()
     cb=fig.colorbar(im,cax=axis_mm(fig,[7,y+55.6,18,1.3]),orientation='horizontal',ticks=[0,.1,.2])
     cb.outline.set_linewidth(.35);cb.ax.tick_params(length=1.3,pad=1,width=.35,labelsize=6)
     text_mm(fig,27,y+55.2,'Score')
     W,H=fig.get_size_inches()*25.4
     fig.add_artist(Line2D([41/W],[1-(y+56.3)/H],transform=fig.transFigure,marker='o',markersize=2.8,markerfacecolor=B_GOLD,markeredgecolor=B_GOLD_EDGE,markeredgewidth=.15,linestyle='none'))
     text_mm(fig,43,y+55.2,'Top 100')
     text_mm(fig,64,y+55.2,f'{int((bcase.candidate_selected & bcase.detected).sum())} / {int(bcase.candidate_selected.sum())} detected')
     b_legend(fig,y)
     return [left,right]

    def deterministic_offsets(values):
     # Display-only lanes; the horizontal data values are untouched.
     vals=np.asarray(values);offset=np.zeros(len(vals));placed=[]
     for i in np.argsort(vals,kind='stable'):
      for lane in [0,1,-1,2,-2,3,-3]:
       z=lane*.075
       if all(abs(vals[i]-vals[j])>14 or abs(z-offset[j])>.070 for j in placed):break
      offset[i]=z;placed.append(i)
     return offset

    def draw_b_statistics(fig,y=0):
     text_mm(fig,126,y+9,'Across-section permutation check')
     text_mm(fig,126,y+13,f'100 candidates × {int(observed.n_sections)} sections')
     text_mm(fig,127,y+18,f'{len(perm)} within-mouse label shuffles')
     ax=axis_mm(fig,[127,y+22,30,23])
     ax.set_facecolor('none')
     values=perm.total_hits_at_K.to_numpy();offset=deterministic_offsets(values)
     grey=ax.scatter(values,.90+offset,s=12,c='#AAB4BB',lw=0,zorder=3)
     assert len(grey.get_offsets())==20 and np.array_equal(grey.get_offsets()[:,0],values)
     mean=float(values.mean());real=float(observed.total_hits_at_K)
     ax.plot([mean,mean],[.63,1.17],color='#56636D',lw=.7,zorder=4)
     ax.scatter([real],[.05],s=21,c=B_OBS,marker='D',lw=0,zorder=4)
     ax.text(mean,1.32,f'Mean {mean:.1f}',ha='center',va='bottom',fontsize=6)
     ax.text(real,.40,'Observed labels',ha='center',va='bottom',fontsize=6)
     ax.text(real+40,.05,f'{real:.0f}',ha='left',va='center',fontsize=6)
     ax.set(xlim=(380,965),ylim=(-.20,1.65),yticks=[],xticks=[400,600,800])
     ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='x',length=2,pad=1.5,width=.4)
     text_mm(fig,127,y+50,'Detected BLA-I cells in shortlist')
     text_mm(fig,127,y+54,f'Observed − shuffle mean: +{real-mean:.1f}')
     text_mm(fig,127,y+58,'Mean section AUPRC')
     text_mm(fig,127,y+62,f'Observed {observed.mean_within_section_AP:.4f} · shuffle {perm.mean_within_section_AP.mean():.4f}')
     return ax

    def draw_panel_b(fig,y=0):
     pair=draw_b_spatial(fig,y);stats=draw_b_statistics(fig,y);return pair,stats

    def dark_b_axis(fig,rect):
     ax=spatial_base(fig,rect)
     ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,facecolor=B_BLACK,edgecolor='none',zorder=0))
     return ax

    def b_legend(fig,y):
     # Explicit marker identity is preserved in both the map and the legend.
     W,H=fig.get_size_inches()*25.4
     keys=[Line2D([],[],marker='o',linestyle='none',markerfacecolor=B_BG,markeredgecolor='none',markersize=2.5,label='Not detected'),
           Line2D([],[],marker='o',linestyle='none',markerfacecolor=B_TEAL,markeredgecolor='none',markersize=2.5,label='Detected'),
           Line2D([],[],marker='o',linestyle='none',markerfacecolor=B_GOLD,markeredgecolor=B_GOLD_EDGE,markeredgewidth=.25,markersize=3,label='Selected · detected'),
           Line2D([],[],marker='o',linestyle='none',markerfacecolor='none',markeredgecolor=B_GOLD,markeredgewidth=.55,markersize=3,label='Selected · not detected')]
     text_mm(fig,7,y+61.5,'Revealed map:')
     fig.legend(handles=keys,loc='upper left',bbox_to_anchor=(26/W,1-(y+61.5)/H),bbox_transform=fig.transFigure,ncol=4,frameon=False,handlelength=.8,handletextpad=.35,columnspacing=.9,borderaxespad=0)
    def heading(fig, y, letter, title):
        text_mm(fig, 7, y + 0.15, title, fontsize=7)


    with plt.rc_context(EXTENDED_STYLE):
        fig = plt.figure(figsize=(183 / 25.4, 65 / 25.4))
        pair, _ = draw_panel_b(fig)
        return export(fig, output_dir, "T4_Fig5b_reference_transfer", groups=[pair])


def plot_screening_gains(data_dir, output_dir):
    directory = _inputs(data_dir)
    gain_plot = pd.read_csv(directory / "screening_gain.csv")
    assert gain_plot[["neural_hits", "joint_hits", "delta_hits"]].to_numpy().tolist() == [[861, 895, 34], [1263, 1303, 40]]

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
            ax.add_patch(Rectangle((16,y-.85),r.delta_hits*scale,1.7,fc=TARGET_COLORS[r.target],ec='#000000',lw=.6))
            ax.text(16+r.delta_hits*scale+1.8,y,f'+{r.delta_hits}',fontsize=7.5,weight='bold',va='center',color=TARGET_COLORS[r.target])
            ax.text(16,y+3.4,f'{r.neural_hits:,} → {r.joint_hits:,}',fontsize=5.8,va='center',color=C['ink'])
        ax.plot([16,54],[26.8,26.8],color='#7F8D96',lw=.4)
        for v in [0,25,50]:
            x=16+v*scale;ax.plot([x,x],[26.8,27.5],color='#7F8D96',lw=.4)
            ax.text(x,28.7,str(v),ha='center',va='center',fontsize=5.5,color=C['ink'])
        ax.text(35,31.5,'Additional detected hits',ha='center',va='center',fontsize=5.8,color=C['ink'])
        ax.text(35,33.9,'(Joint − Reference-only neural)',ha='center',va='center',fontsize=5.6,color=C['ink'])
        return fig,ax
    def compact_heading(ax, letter, title):
        ax.text(8, 3.8, title, fontsize=7, va='center')


    with mpl.rc_context(STYLE):
        locator = _locator_images(directory)
        fig = plt.figure(figsize=(89 / 25.4, 42 / 25.4))
        draw_panel_d_gain(fig, origin=(0, 3))
        axes = []
        for y, target in [(1, "BLA"), (21, "ACB")]:
            ax = place(fig, 66, y, 22, 20)
            ax.imshow(locator[target])
            ax.set_axis_off()
            axes.append(ax)
        return export(
            fig, output_dir, "T4_Fig5d_screening_gain_and_3D_locators",
            groups={"axes": axes, "panel_ids": ["BLA", "ACB"], "column_groups": [["BLA", "ACB"]]},
        )


def plot_consensus_composition(data_dir, output_dir):
    folder = _inputs(data_dir)
    stats = pd.read_csv(folder / "consensus_counts.csv")
    assert stats[["pooled", "strict", "other_pooled"]].to_numpy().tolist() == [[3600, 1593, 2007], [3600, 1698, 1902]]
    stats = stats.copy()
    stats["display_name"] = stats["display_name"].replace({"Joint": "Joint\nCoProjNet", "Neural": "Reference-only\nneural"})

    def draw_consensus_bars(ax,stats,COLORS,INK):
        x=np.array([.5,1.5])
        lower=ax.bar(x,stats.strict,width=.66,color=COLORS['Strict consensus'],lw=0)
        upper=ax.bar(x,stats.other_pooled,bottom=stats.strict,width=.66,
                     color=COLORS['Other pooled candidates'],lw=0)
        for i,row in enumerate(stats.itertuples()):
            ax.annotate(f'{row.strict:,}',(x[i],row.strict/2),xytext=(0,3.7),textcoords='offset points',
                        ha='center',va='center',fontsize=7.1,weight='bold',color=INK)
            ax.annotate(row.display_percent,(x[i],row.strict/2),xytext=(0,-4.5),textcoords='offset points',
                        ha='center',va='center',fontsize=6.25,color=INK)
        ax.set(xlim=(-.04,2.04),ylim=(0,3600),xticks=x,xticklabels=stats.display_name,
               yticks=[0,1800,3600],yticklabels=['0','1,800','3,600'])
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x',length=0,pad=2,labelsize=6.3,colors=INK)
        ax.tick_params(axis='y',length=1.35,pad=1.6,labelsize=6,colors=INK)
        assert all(a.get_y()==0 for a in lower)
        assert [int(a.get_height()+a.get_y()) for a in upper]==[3600,3600]
        return ax

    colors = {"Strict consensus": "#AED3E6", "Other pooled candidates": "#C4A68C"}
    with plt.rc_context(EXTENDED_STYLE):
        fig = plt.figure(figsize=(54 / 25.4, 50 / 25.4))
        fig.text(0.54, 0.965, "Cross-reference candidate support", ha="center", va="top", fontsize=7, weight="bold")
        fig.text(0.54, 0.88, "3,600 candidates per model", ha="center", va="top", fontsize=6)
        ax = fig.add_axes([0.22, 0.30, 0.72, 0.51])
        draw_consensus_bars(ax, stats, colors, INK)
        ax.tick_params(axis="x", colors=INK)
        ax.tick_params(axis="y", colors=INK)
        handles = [Line2D([], [], ls="", marker="s", ms=4, mfc=c, mec="none", label=k) for k, c in colors.items()]
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.56, 0.02),
            frameon=False, ncol=1, handlelength=0.7, handletextpad=0.4, labelspacing=0.35, fontsize=6,
        )
        return export(fig, output_dir, "T4_Fig5f_consensus_composition")


def plot_spatial_candidates(data_dir, output_dir):
    directory, d, ctx = _landscape(data_dir)
    with mpl.rc_context(STYLE):
        candidate, ila = _candidate_and_ila_images(d, directory.parent / "atlas")
        fig = ctx.canvas(183, 63)
        ctx.label(fig, 6, 1.25, "Spatial prioritization of ENTl-I candidates", fontsize=7, weight="bold")
        for x, w, image, title in [(1, 58, candidate, "36 PFC sections"), (153, 29, ila, "ILA anatomy")]:
            ax = ctx.place(fig, x, 15, w, 39)
            ax.imshow(image, interpolation="hanning", aspect="equal")
            ax.set_axis_off()
            ctx.label(fig, x + w / 2, 10.6, title, ha="center", fontsize=6.2)
        axes = ctx.draw_panel_f(fig, (60, 14), clean=True)
        ctx.label(fig, 83, 10.6, "IT_slice_11 · Whole section", ha="center", fontsize=6.2)
        ctx.label(fig, 130, 10.6, "Left ILA window", ha="center", fontsize=6.2)
        ctx.dots_legend(fig, list(SPATIAL_COLORS.items()), 3, 56)
        ctx.label(fig, 3, 60, "ENTl-I unmeasured in the spatial assay · IT_slice_11: 100 pooled candidates, 46 strict consensus", fontsize=6)
        return export(
            fig, output_dir, "T4_Fig5g_ENTl_I_spatial_candidates",
            groups={
                "axes": axes, "panel_ids": ["whole", "ILA_window"], "row_groups": [["whole", "ILA_window"]],
                "exemptions": [{
                    "panels": ["whole", "ILA_window"], "checks": ["panel-width"],
                    "reason": "Whole-section and inset have different native coordinate spans; preserve true aspect ratio.",
                }],
            },
        )


def plot_regional_support(data_dir, output_dir):
    _, _, ctx = _landscape(data_dir)
    with mpl.rc_context(STYLE):
        fig = ctx.canvas(89, 63)
        axes = ctx.draw_panel_g(fig, clean=True)
        return export(
            fig, output_dir, "T4_Fig5h_regional_support",
            groups={
                "axes": axes[:3], "panel_ids": ["allocation", "count", "sections"],
                "row_groups": [["allocation", "count", "sections"]],
                "exemptions": [{
                    "panels": ["allocation", "count", "sections"], "checks": ["panel-width", "horizontal-gutter"],
                    "reason": "Original heatmap/count/section columns use 30/20/15mm widths; compare shared row heights and centers.",
                }],
            },
        )


def _image_axis(fig, box, aspect):
    x, y, w, h = box
    ww = min(w, h * aspect)
    hh = ww / aspect
    x += (w - ww) / 2
    y += (h - hh) / 2
    fw, fh = fig.get_size_inches() * 25.4
    return fig.add_axes([x / fw, 1 - (y + hh) / fh, ww / fw, hh / fh])


def plot_reconstruction_evidence(data_dir, output_dir):
    folder = _extended_inputs(data_dir)
    meta = json.loads((folder / "morphology_inputs.json").read_text(encoding="utf-8"))
    rows = json.loads((folder / "morphology_receipt.json").read_text(encoding="utf-8"))
    review = pd.read_csv(Path(data_dir) / "anatomy/external_morphology_endpoint_review.tsv", sep="\t")
    examples = review.query("source_region == 'ILA' and endpoint_evaluable").set_index("neuron_id").loc[["192311_101", "200295_031"]]
    np.testing.assert_array_equal(examples.n_ipsi_ENTl_leaves, [3, 9])
    assert examples.brain_id.nunique() == 2
    Image = PILImage
    image_axis = _image_axis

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

    colors = meta["colors"]
    axes = []
    with plt.rc_context(EXTENDED_STYLE):
        fig = plt.figure(figsize=(183 / 25.4, 154 / 25.4), facecolor="white")
        fig.text(0.02, 0.992, "Single-neuron reconstruction of ILA-to-ENTl axons", va="top", fontsize=7.5, weight="bold")
        for y, nid, count in [(7, "192311_101", 3), (78, "200295_031", 9)]:
            assert len(meta["neurons"][nid]["ipsilateral_node_ids"]) == count
            for x, w, h, view in [(0, 96, 65, "whole_brain_3D"), (97, 86, 54, "ENTl_local_3D")]:
                row = dict(next(r for r in rows if r["neuron"] == nid and r["view"] == view))
                row["image"] = str(folder / f"{nid}_{view}.png")
                axes.append(draw_morphology_plate(fig, (x, y, w, h), row, colors))
            fig.text(102.2 / 183, 1 - (y + 58) / 154, f"{count} ipsilateral ENTl endpoints", fontsize=7, color="black", va="center")
            fig.add_artist(Line2D([99.2 / 183], [1 - (y + 58) / 154], marker="o", ls="", ms=5, color=colors["endpoint"], transform=fig.transFigure))
        legend = fig.add_axes([1 / 183, 1 - 153 / 154, 181 / 183, 7 / 154], facecolor=colors["background"])
        legend.set(xlim=(0, 181), ylim=(0, 7), xticks=[], yticks=[])
        for spine in legend.spines.values():
            spine.set_visible(False)
        for x, key, title, point in [(3, "axon", "Axon", False), (43, "path", "Path to ENTl", False), (97, "soma", "ILA soma", True), (138, "endpoint", "Axon endpoint", True)]:
            if point:
                legend.scatter(x + 2, 3.5, s=14, c=colors[key])
            else:
                legend.plot([x, x + 6], [3.5, 3.5], c=colors[key], lw=1.5)
            legend.text(x + 8, 3.5, title, color="white", fontsize=6.2, va="center")
        return export(
            fig, output_dir, "T4_Fig5i_single_neuron_reconstruction",
            groups={
                "axes": axes, "panel_ids": ["whole_1", "local_1", "whole_2", "local_2"],
                "column_groups": [["whole_1", "whole_2"], ["local_1", "local_2"]],
            },
        )


def plot_allen_tracing(data_dir, output_dir):
    folder = _extended_inputs(data_dir)
    metadata = json.loads((folder / "allen_views.json").read_text(encoding="utf-8"))
    locator = json.loads((folder / "allen_locator_receipt.json").read_text(encoding="utf-8"))[0]
    assert locator["alpha"] == 0.25 and locator["atlas_hemisphere"] == [2, 2]
    views = {}
    for role, row in metadata["views"].items():
        with PILImage.open(folder / row["overview_file"]) as im:
            overview = np.asarray(im.convert("RGB"))
        with PILImage.open(folder / row["zoom_file"]) as im:
            zoom = np.asarray(im.convert("RGB"))
        ox, oy, ox1, oy1 = (np.asarray(row["overview_box"]) // 16).astype(int)
        x, y, x1, y1 = row["crop_in_parent"]
        views[role] = dict(
            overview=overview[oy:oy1, ox:ox1], overview_box=np.asarray(row["overview_box"]),
            zoom=zoom[y:y1, x:x1], zoom_box=np.asarray(row["zoom_box"]),
            point=np.asarray(row["point"]), um_per_full_pixel=row["um_per_full_pixel"],
        )
        assert list(views[role]["zoom"].shape[:2][::-1]) == row["zoom_native_px"]
    with np.load(folder / "allen_coronal.npz", allow_pickle=False) as saved:
        atlas_coronal = saved["atlas_coronal"]
        target_coronal = saved["target_coronal"]
    with PILImage.open(folder / "allen_locator.png") as im:
        atlas_rgb = np.asarray(im.convert("RGB"))

    WIDTH_MM, HEIGHT_MM, EXPERIMENT, hemisphere = 74.0, 90.0, 294399325, 2
    case = pd.Series(metadata["case"])
    target = pd.Series(metadata["target"])
    ILA = metadata["colors"]["ila"]
    ENTL = metadata["colors"]["entl"]
    ILA_TEXT, ENTL_TEXT, NEUTRAL = "#68448C", "#146778", "#000000"
    TITLE = {"injection": "ILA injection", "target": "Ipsilateral ENTl signal"}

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
        textmm(fig,3.4,79.05,'+  Injection center',fontsize=6.05)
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

    with plt.rc_context(EXTENDED_STYLE):
        fig = main_plate(letter=False)
        for ax in fig.axes:
            for image in ax.images:
                image.set_rasterized(True)
        return export(
            fig, output_dir, "T4_Fig5j_allen_tracing",
            groups={"axes": [fig.axes[1], fig.axes[5]], "panel_ids": ["injection_frame", "target_frame"], "row_groups": [["injection_frame", "target_frame"]]},
        )


def format_optional_training_summary(optional):
    """Format the fit_hidden_task audit dictionary as a clean reader-facing DataFrame."""
    labels = {"reference": "Reference-only neural", "joint": "Joint CoProjNet"}
    rows = []
    for key, label in labels.items():
        rec = optional["models"][key]
        rows.append(dict(
            model=label,
            task=optional["kind"],
            hidden_target=optional["hidden_target"],
            reference=optional["reference"],
            seed=int(optional["seed"]),
            auxiliary_targets=int(optional["auxiliary_targets"]) if key == "joint" else 0,
            updates=int(rec["updates"]),
            seconds=round(float(rec["seconds"]), 2),
            replay_verified=bool(rec["replay"]),
        ))
    return pd.DataFrame(rows).set_index("model")


def render_all(data_dir, output_dir):
    return [
        f(data_dir, output_dir)
        for f in (
            plot_reference_transfer,
            plot_screening_gains,
            plot_consensus_composition,
            plot_spatial_candidates,
            plot_regional_support,
            plot_reconstruction_evidence,
            plot_allen_tracing,
        )
    ]
