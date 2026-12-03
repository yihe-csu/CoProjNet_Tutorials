"""Original author drawing code. Loaded only by the explicit, audited t4 adapter.
See release/manuscript_panel_manifest.csv and figure_provenance/t4.json.
"""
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