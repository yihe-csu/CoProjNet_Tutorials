def canvas(width_mm, height_mm):
    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))

def place(fig, x_mm, top_mm, width_mm, height_mm):
    width, height = fig.get_size_inches() * 25.4
    return fig.add_axes([x_mm / width, 1 - (top_mm + height_mm) / height,
                         width_mm / width, height_mm / height])

def label(fig, x_mm, y_mm, text, **kw):
    width, height = fig.get_size_inches() * 25.4
    return fig.text(x_mm / width, 1 - y_mm / height, text, **kw)
@cache
def atlas_geometry():
    with ThreadPoolExecutor(max_workers=4) as pool:
        regions = list(pool.map(load_region_surface,_ALLEN_ATLAS_REGIONS))
    vertex_parts,face_parts,region_parts = [],[],[]
    offset = 0
    for name,vertices,faces in regions:
        vertex_parts.append(vertices)
        face_parts.append(faces+offset)
        # Zero is the background. Keep the anatomical IDs independent of colour.
        region_parts.append(np.full(len(faces),1+regional_order.index(name),dtype=np.uint8))
        offset += len(vertices)
    vertices,faces = np.vstack(vertex_parts),np.vstack(face_parts)
    region_ids = np.concatenate(region_parts)
    axis = np.array([-1.,1.,0.])
    rotation = Rotation.from_rotvec(np.deg2rad(-30.)*axis/np.linalg.norm(axis)).as_matrix()
    lo,hi = vertices.min(axis=0),vertices.max(axis=0)
    center = (lo+hi)/2
    half_fov = np.deg2rad(15.)
    distance = np.linalg.norm(hi-lo)/(2*np.sin(half_fov))
    focal = 1/(np.tan(half_fov)*.6)
    a,b,c = vertices[faces[:,0]],vertices[faces[:,1]],vertices[faces[:,2]]
    face_normals = np.cross(b-a,c-a)
    normals = np.zeros_like(vertices)
    for position in faces.T:
        np.add.at(normals,position,face_normals)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    light = np.array([-.30,.45,-1.])
    light /= np.linalg.norm(light)
    lit = np.clip(np.abs(((normals@rotation.T)*[1,1,-1])@light),0,1)
    return vertices,faces,region_ids,rotation,center,distance,focal,lit

def atlas_project(points):
    _,_,_,rotation,center,distance,focal,_ = atlas_geometry()
    camera = (points-center)@rotation.T
    depth = distance-camera[...,2]
    return focal*camera[...,:2]/depth[...,None],depth

@njit
def render_atlas_surface(screen,inv_depth,faces,region_ids,ml,lighting,palette,muted,case_region,
                         width,height):
    rgb = np.full((height,width,3),255,dtype=np.uint8)
    visible = np.zeros((height,width),dtype=np.uint8)
    depths = np.zeros((height,width),dtype=np.float32)
    for face_index,(i,j,k) in enumerate(faces):
        x0,y0 = screen[i]
        x1,y1 = screen[j]
        x2,y2 = screen[k]
        det = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(det)<1e-10:
            continue
        left = max(0,int(np.floor(min(x0,x1,x2))))
        right = min(width,int(np.ceil(max(x0,x1,x2))))
        top = max(0,int(np.floor(min(y0,y1,y2))))
        bottom = min(height,int(np.ceil(max(y0,y1,y2))))
        region = region_ids[face_index]
        for row in range(top,bottom):
            y = row+.5
            for col in range(left,right):
                x = col+.5
                a = ((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/det
                b = ((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/det
                c = 1-a-b
                if min(a,b,c)<-1e-8:
                    continue
                wa,wb,wc = a*inv_depth[i],b*inv_depth[j],c*inv_depth[k]
                near = wa+wb+wc
                if near<=depths[row,col]:
                    continue
                light = (wa*lighting[i]+wb*lighting[j]+wc*lighting[k])/near
                accent = region==case_region and wa*ml[i]+wb*ml[j]+wc*ml[k]>0
                for channel in range(3):
                    if case_region==0:
                        value = palette[region,channel]*(.87+.13*light)
                    elif accent:
                        value = (255*.51+palette[region,channel]*.49)*(.94+.06*light)
                    else:
                        value = muted[channel]*(.958+.042*light)
                    rgb[row,col,channel] = int(value+.5)
                visible[row,col] = region
                depths[row,col] = near
    return rgb,visible

@cache
def atlas_scene(case_region=None):
    vertices,faces,region_ids,_,_,_,_,lighting = atlas_geometry()
    projected,depth = atlas_project(vertices)
    projected_cells,_ = atlas_project(xyz_case)
    lo = np.minimum(projected.min(axis=0),projected_cells.min(axis=0))
    hi = np.maximum(projected.max(axis=0),projected_cells.max(axis=0))
    padding = .045*(hi-lo).max()
    lo,hi = lo-padding,hi+padding
    width = 1600
    scale = width/(hi[0]-lo[0])
    height = int(np.ceil(scale*(hi[1]-lo[1])))
    screen = 2*scale*np.column_stack((projected[:,0]-lo[0],hi[1]-projected[:,1]))
    palette = np.asarray([(1.,1.,1.),*(region_colors[r] for r in regional_order)])*255
    case_id = 0 if case_region is None else 1+regional_order.index(case_region)
    rgb,visible = render_atlas_surface(screen,1/depth,faces,region_ids,vertices[:,0],lighting,
                                      palette,255*np.asarray(to_rgb("#EEF1F3")),case_id,2*width,2*height)

    # Use the frontmost region map, so a hidden boundary can never cross an opaque surface.
    # A small supersampled filter gives a fine outline without a triangle-edge pattern.
    lower = minimum_filter(visible,size=9,mode="constant",cval=0)
    upper = maximum_filter(visible,size=9,mode="nearest")
    occupied = visible>0
    rim = occupied & (lower==0)
    contact = occupied & (lower>0) & ((lower!=visible)|(upper!=visible))
    ink = 255*np.asarray(to_rgb("#293943"))
    opacities = (.50,.29) if case_id==0 else (.33,.18)
    for mask,opacity in zip((rim,contact),opacities,strict=True):
        rgb[mask] = np.rint((1-opacity)*rgb[mask]+opacity*ink).astype(np.uint8)

    image = PILImage.fromarray(rgb).resize((width,height),PILImage.Resampling.BOX)
    return image,(lo[0],hi[0],hi[1]-height/scale,hi[1])

def draw_atlas(ax,key=None):
    region = None if key is None else key[0]
    image,extent = atlas_scene(region)
    ax.imshow(image,extent=extent,interpolation="none")
    if key is not None:
        xy,_ = atlas_project(case_xyz[key])
        ax.scatter(*xy.T,s=.64,c=[region_colors[region]],alpha=.78,linewidths=0,
                   rasterized=True,zorder=2)
    ax.set(xlim=extent[:2],ylim=extent[2:],aspect="equal")
    ax.axis("off")

def atlas_legend(fig,x,y):
    handles = [Patch(facecolor=region_colors[region],edgecolor="none",label=region) for region in regional_order]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(x,y),
               frameon=False,fontsize=5.6,handlelength=.9,handletextpad=.48,
               borderaxespad=0,labelspacing=.3)

def draw_orientation(ax):
    rotation = atlas_geometry()[3]
    directions = rotation[:2].copy()
    directions /= np.linalg.norm(directions,axis=0)
    ax.set(xlim=(-1.03,1.15),ylim=(-1.02,1.08),aspect="equal")
    ax.axis("off")
    for index,name,shift,ha,va in [(0,"ML",(.11,0),"left","center"),
                                  (1,"DV",(0,.10),"center","bottom"),
                                  (2,"AP",(-.03,-.10),"center","top")]:
        tip = .68 * directions[:,index]
        ax.annotate("",xy=tip,xytext=(0,0),
                    arrowprops=dict(arrowstyle="-|>",lw=.53,color=INK,
                                    mutation_scale=4.5,shrinkA=0,shrinkB=0))
        ax.text(*(tip+shift),name,ha=ha,va=va,fontsize=5.3,color=INK)

def draw_local_group():
    # Panel e | Anatomical location, matched maps and all ten eligible strata
    fig_e = canvas(180,117)
    heading(fig_e,"e","Local projection ranking on IT_slice_11")
    label(fig_e,4,10.2,"PFC subregions",weight="bold",fontsize=6.3)
    atlas_axes = [place(fig_e,x,13,43,33) for x in (4,63,122)]
    for ax,key in zip(atlas_axes,(None,*case_keys),strict=True):
        draw_atlas(ax,key)
    atlas_legend(fig_e,46/180,1-15/117)
    draw_orientation(place(fig_e,45.7,36.5,14.5,10.5))
    for (region,side),x in zip(case_keys,(84.5,143.5),strict=True):
        label(fig_e,x,10.2,f"{region} · {side}",ha="center",fontsize=6.3,
              color=region_colors[region],weight="bold")
    label(fig_e,143.5,47.9,"Coloured cells mark the evaluated section",ha="center",fontsize=5.5,color=MUTED)
    label(fig_e,4,47.9,"Allen CCFv3 atlas",fontsize=5.5,color=MUTED)
    
    fig_e.add_artist(Line2D([4/180,176/180],[1-51/117]*2,transform=fig_e.transFigure,color=RULE,lw=.52))
    label(fig_e,4.2,54.6,"Matched CP-I maps",weight="bold",fontsize=6.35)
    label(fig_e,120.2,54.6,"All eligible strata",weight="bold",fontsize=6.35)
    label(fig_e,176.2,54.6,"10/10 higher vs both controls",ha="right",fontsize=5.5,color=MUTED)
    
    map_order=("Measured","Spatial-only","Gene-only","Full")
    metric_lookup = {(r["region"],r["hemisphere"],r["model"]): r["auroc_of_displayed_scores"] for r in map_metrics}
    map_x=(19.0,44.0,69.0,94.0)
    map_width=23.0
    for model,x in zip(map_order,map_x,strict=True):
        label(fig_e,x+map_width/2,60.0,LABELS.get(model,model),ha="center",fontsize=5.7)
    map_groups=[]
    for key,top in zip(case_keys,(62.1,84.4),strict=True):
        region, side = key
        frame=case_maps[key]
        xlim,ylim=native_limits[key]
        label(fig_e,4.3,top+8.0,f"{region} · L",fontsize=5.75,weight="bold",color=region_colors[region])
        label(fig_e,4.3,top+12.4,f"n = {len(frame):,}",fontsize=5.45,color=MUTED)
        map_axes=[]
        for model,x in zip(map_order,map_x,strict=True):
            ax=place(fig_e,x,top,map_width,17.7)
            if model=="Measured":
                for val,tone in ((0,TISSUE),(1,MEASURED)):
                    cells=frame.loc[frame["label"].eq(val)]
                    ax.scatter(cells["X"],cells["Y"],s=.60,c=tone,linewidths=0,rasterized=True)
            else:
                field=f"{model}::{CASE_TARGET}"
                cells=frame.sort_values(field,kind="stable")
                if MAP_SCORE_THRESHOLD is not None:
                    below = cells[field].lt(MAP_SCORE_THRESHOLD)
                    background = cells.loc[below]
                    ax.scatter(background["X"],background["Y"],s=.60,c=MAP_LOW_SCORE_COLOR,
                               linewidths=0,rasterized=True)
                    cells = cells.loc[~below]
                ax.scatter(cells["X"],cells["Y"],s=.60,c=cells[field],norm=SCORE_NORM,cmap=SCORE_CMAP,
                           linewidths=0,rasterized=True)
                label(fig_e,x+map_width/2,top+20.0,f'{metric_lookup[(*key,model)]:.3f}',
                      ha="center",fontsize=5.65,color=INK,weight="bold" if model=="Full" else "normal")
            ax.set(xlim=xlim,ylim=ylim,aspect="equal",adjustable="box")
            ax.axis("off")
            map_axes.append(ax)
        map_groups.append(map_axes)
        label(fig_e,42.7,top+20.0,"AUROC",ha="right",fontsize=5.3,color=MUTED)
    
    measured_handles=[
        Line2D([],[],ls="none",marker="o",ms=3.0,mfc=color,mec=edge,mew=.40,label=caption)
        for caption,color,edge in (("Detected CP-I projection",MEASURED,"#731414"),
                                   ("Not detected",TISSUE,"#83959E"))
    ]
    fig_e.legend(handles=measured_handles,loc="center left",bbox_to_anchor=(4/180,1-111/117),
                 ncol=2,frameon=False,fontsize=5.4,handletextpad=.32,handlelength=.74,
                 borderaxespad=0,columnspacing=.85)
    cax=place(fig_e,69.3,108.2,46.0,1.15)
    bar=fig_e.colorbar(ScalarMappable(norm=SCORE_NORM,cmap=SCORE_CMAP),cax=cax,
                       orientation="horizontal",ticks=(0,.5,1))
    ticks = [0.,.5,1.]
    if MAP_SCORE_THRESHOLD is not None and MAP_SCORE_THRESHOLD>0:
        cutoff = MAP_SCORE_THRESHOLD
        cax.add_patch(Rectangle((0,0),cutoff,1,transform=cax.transAxes,facecolor=MAP_LOW_SCORE_COLOR,
                                edgecolor="none",zorder=3))
        if 0<cutoff<1:
            cax.axvline(cutoff,color="white",linewidth=.50,zorder=4)
            ticks = [0.,cutoff,1.]
    bar.set_ticks(ticks,labels=[f"{x:g}" for x in ticks])
    bar.ax.tick_params(labelsize=5.25,length=1.55,pad=1.0,width=.4)
    bar.set_label("Predicted projection score",fontsize=5.4,labelpad=.85)
    bar.outline.set(linewidth=.4,edgecolor=AXIS)
    bar.solids.set_rasterized(False)
    if MAP_SCORE_THRESHOLD is None:
        score_note = "AUROC uses all cell scores."
    else:
        score_note = f"Grey below {MAP_SCORE_THRESHOLD:g}. AUROC uses all cell scores."
    label(fig_e,4.3,115.1,score_note,fontsize=5.25,color=MUTED)
    
    matrix_order=map_order[1:]
    entries=source_e.pivot(index=["plot_row","ABA_metaRegion","ABA_hemisphere"],columns="model",values="auroc")
    entries=entries.sort_index(level="plot_row")
    values=entries[list(matrix_order)].to_numpy()
    matrix=place(fig_e,137.1,62.0,39.0,40.0)
    heat_range=mcolors.Normalize(.64,.91)
    # A shared sequential Seaborn crest scale for all 30 formal AUROC values.
    matrix_cmap = sns.color_palette("crest",as_cmap=True)
    short_headings=("Coordinates","Gene","CoProjNet")
    for col,title in enumerate(short_headings):
        label(fig_e,137.1+(col+.5)*13.,60.0,title,ha="center",fontsize=5.45,
              weight="bold" if col==2 else "normal")
    for y,(_,region,side) in enumerate(entries.index):
        color=region_colors[region] if (region,side) in case_keys else INK
        label(fig_e,134.4,62+(y+.50)*4,f"{region} · {side[0]}",
              ha="right",va="center",fontsize=5.65,color=color,
              weight="bold" if (region,side) in case_keys else "normal")
        for x,value in enumerate(values[y]):
            shade=matrix_cmap(.06+.88*heat_range(value))
            rgb=np.asarray(shade[:3])
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            luminance=np.dot(linear,[.2126,.7152,.0722])
            matrix.add_patch(Rectangle((x,y),1,1,facecolor=shade,edgecolor="white",linewidth=.60))
            matrix.text(x+.5,y+.5,f"{value:.3f}",ha="center",va="center",fontsize=5.7,
                        color="white" if luminance<.20 else "#121B21")
    matrix.set(xlim=(0,3),ylim=(len(values),0))
    matrix.axis("off")
    label(fig_e,134.4,105.7,"Mean",ha="right",va="center",fontsize=5.65,weight="bold")
    for col,model in enumerate(matrix_order):
        label(fig_e,137.1+(col+.5)*13.,105.7,f"{means_e[model]:.3f}",ha="center",va="center",
              fontsize=5.7,weight="bold")
    label(fig_e,137.1,112.1,"AUROC · mean of three seeds",fontsize=5.35,color=MUTED)
    
    # Verify common coordinate bounds and map labels remain exact on the rendered figure.
    if entries.shape!=(10,3) or len(metric_lookup)!=6:
        raise ValueError("Panel e lost part of the locked comparison.")
    fig_e.canvas.draw()
    for group in (atlas_axes,*map_groups):
        reference=group[0].get_position().bounds[1:]
        for ax in group[1:]:
            np.testing.assert_allclose(ax.get_position().bounds[1:],reference,rtol=0,atol=1e-8)
            if ax.get_xlim()!=group[0].get_xlim() or ax.get_ylim()!=group[0].get_ylim():
                raise ValueError("Matched images must share the same coordinate bounds.")
    (OUTPUT/"panel_e_display_style.json").write_text(json.dumps({
        "map_score_threshold":MAP_SCORE_THRESHOLD,
        "map_low_score_color":MAP_LOW_SCORE_COLOR,
        "auroc_scoring":"All matched cells, before applying the visualization threshold.",
        "atlas_palette":"Seaborn deep",
        "atlas_style":"Shaded surface with visible silhouettes and subregion borders",
        "stratum_palette":"Seaborn crest",
    },indent=2)+"\n")
    save_and_preview(fig_e,"local_ranking_MOs_PL_and_all_strata",groups=[atlas_axes,*map_groups])
