"""Original author drawing code. Loaded only by the explicit, audited t4 adapter.
See release/manuscript_panel_manifest.csv and figure_provenance/t4.json.
"""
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
