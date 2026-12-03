@njit
def rasterize_surface(screen, depth, triangles, ap_fraction, lighting, palette, width, height):
    """按像素保留最近的三角面，并在三维表面内插值 AP 颜色。"""
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    z_buffer = np.full((height, width), np.inf, dtype=np.float32)
    inv_depth = 1.0 / depth

    for i, j, k in triangles:
        x0, y0 = screen[i]
        x1, y1 = screen[j]
        x2, y2 = screen[k]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-10:
            continue

        left = max(0, int(np.floor(min(x0, x1, x2))))
        right = min(width, int(np.ceil(max(x0, x1, x2))))
        top = max(0, int(np.floor(min(y0, y1, y2))))
        bottom = min(height, int(np.ceil(max(y0, y1, y2))))

        for row in range(top, bottom):
            y = row + 0.5
            for col in range(left, right):
                x = col + 0.5
                a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / det
                b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / det
                c = 1.0 - a - b
                if min(a, b, c) < -1e-8:
                    continue

                wa, wb, wc = a * inv_depth[i], b * inv_depth[j], c * inv_depth[k]
                z = 1.0 / (wa + wb + wc)
                if z >= z_buffer[row, col]:
                    continue

                ap = z * (wa * ap_fraction[i] + wb * ap_fraction[j] + wc * ap_fraction[k])
                shade = z * (wa * lighting[i] + wb * lighting[j] + wc * lighting[k])
                color_index = int(min(1.0, max(0.0, ap)) * (len(palette) - 1) + 0.5)
                for channel in range(3):
                    rgb[row, col, channel] = int(palette[color_index, channel] * shade + 0.5)
                z_buffer[row, col] = z
    return rgb

@cache
def pfc_surface_geometry():
    with ThreadPoolExecutor(max_workers=4) as pool:
        surfaces = list(pool.map(load_pfc_surface, _ALLEN_ATLAS_REGIONS))

    vertex_arrays, face_arrays = [], []
    offset = 0
    for vertices, faces in surfaces:
        vertex_arrays.append(vertices)
        face_arrays.append(faces + offset)
        offset += len(vertices)
    return np.vstack(vertex_arrays), np.vstack(face_arrays)

def surface_ap_style():
    vertices, _ = pfc_surface_geometry()
    cmap = sns.color_palette(AP_SURFACE_COLORMAP, as_cmap=True)
    norm = mcolors.Normalize(vertices[:, 2].min(), vertices[:, 2].max())
    return cmap, norm
def draw_panel_a_surface(fig, *, panel_label=False):
    vertices, triangles = pfc_surface_geometry()
    ap_cmap, ap_norm = surface_ap_style()
    ap_fraction = np.asarray(ap_norm(vertices[:, 2]))
    palette = np.ascontiguousarray(ap_cmap(np.linspace(0, 1, ap_cmap.N), bytes=True)[:, :3])

    # 沿用 Figure 1b 的相机方向、视野和缩放。
    rotation_axis = np.asarray(VIEW_AXIS, dtype=float)
    rotation = Rotation.from_rotvec(
        np.deg2rad(VIEW_DEG) * rotation_axis / np.linalg.norm(rotation_axis)
    ).as_matrix()

    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center = (lo + hi) / 2
    half_fov = np.deg2rad(VIEW_FOV_DEG / 2)
    distance = np.linalg.norm(hi - lo) / (2 * np.sin(half_fov))
    camera = (vertices - center) @ rotation.T
    depth = distance - camera[:, 2]
    focal = 1.0 / (np.tan(half_fov) * VIEW_ZOOM)
    projected = focal * camera[:, :2] / depth[:, None]

    # 用轻微表面明暗显示曲率。颜色顺序始终由真实 AP 坐标决定。
    v0, v1, v2 = vertices[triangles[:, 0]], vertices[triangles[:, 1]], vertices[triangles[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face_normals)

    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    camera_normals = (normals @ rotation.T) * np.array([1, 1, -1])
    light = np.array([-0.30, 0.45, -1.0])
    light /= np.linalg.norm(light)
    lighting = 0.84 + 0.16 * np.clip(np.abs(camera_normals @ light), 0, 1)

    # 两倍采样后缩回，保留平滑的解剖外缘。
    low, high = projected.min(axis=0), projected.max(axis=0)
    pad = 0.035 * (high - low).max()
    low, high = low - pad, high + pad
    width_px = 1800
    scale = width_px / (high[0] - low[0])
    height_px = round((high[1] - low[1]) * scale)
    screen = 2 * scale * np.column_stack([
        projected[:, 0] - low[0],
        high[1] - projected[:, 1],
    ])
    surface_rgb = rasterize_surface(
        screen, depth, triangles, ap_fraction, lighting, palette,
        2 * width_px, 2 * height_px,
    )
    scene = PILImage.fromarray(surface_rgb).resize(
        (width_px, height_px), PILImage.Resampling.BOX,
    )

    if panel_label:
        fig.text(0.022, 0.962, "a", fontsize=9, weight="bold", va="top")
    fig.text(
        0.081 if panel_label else 0.045, 0.962, "PFC anatomy along the AP axis",
        va="top", fontsize=7.4, weight="bold", color=INK,
    )

    scene_ax = fig.add_axes([0.025, 0.223, 0.705, 0.665])
    scene_ax.imshow(scene, interpolation="none")
    scene_ax.axis("off")

    # 方向轴使用同一相机旋转，AP 箭头指向解剖前侧。
    triad = fig.add_axes([0.723, 0.285, 0.263, 0.390])
    triad.set(xlim=(-1.03, 1.13), ylim=(-1.16, 1.14), aspect="equal")
    triad.axis("off")

    directions = rotation[:2, :].copy()
    directions /= np.linalg.norm(directions, axis=0)
    triad.plot(0, 0, marker="o", color="#454545", markeredgewidth=0, markersize=1.6)

    for index, name, text_offset, ha, va in [
        (0, "ML", (0.12, 0.00), "left", "center"),
        (1, "DV", (0.00, 0.12), "center", "bottom"),
        (2, "AP", (0.00, -0.13), "center", "top"),
    ]:
        endpoint = 0.72 * directions[:, index]
        is_ap = name == "AP"
        color = "#222222" if is_ap else "#666666"
        triad.annotate(
            "", xy=endpoint, xytext=(0, 0), annotation_clip=False,
            arrowprops=dict(
                arrowstyle="-|>", lw=0.72 if is_ap else 0.51,
                mutation_scale=6 if is_ap else 5.3,
                color=color, shrinkA=0, shrinkB=0,
            ),
        )
        triad.text(
            *(endpoint + np.asarray(text_offset)), name,
            ha=ha, va=va, fontsize=6.1 if is_ap else 5.7,
            weight="bold" if is_ap else "normal", color=color,
        )
        if is_ap:
            triad.text(
                endpoint[0], endpoint[1] - 0.33, "Anterior",
                ha="center", va="top", fontsize=5.5, color=color,
            )

    # 色条表示图谱表面上的解剖方向。
    color_ax = fig.add_axes([0.125, 0.118, 0.535, 0.024])
    bar = fig.colorbar(
        ScalarMappable(norm=ap_norm, cmap=ap_cmap),
        cax=color_ax, orientation="horizontal",
        ticks=[ap_norm.vmin, ap_norm.vmax],
    )
    bar.set_ticklabels(["Posterior", "Anterior"])
    bar.ax.xaxis.set_label_position("top")
    bar.set_label("AP direction", fontsize=6.2, labelpad=3)
    bar.ax.tick_params(labelsize=5.5, length=2.0, width=0.45, pad=2)
    bar.outline.set_linewidth(0.45)
    bar.outline.set_edgecolor("#929292")
def draw_panel_a_locator(fig):
    ap_cmap, ap_norm = surface_ap_style()
    DV_BINS = 56
    examples = {*REPRESENTATIVES, CASE}

    # 只按冻结 AP 顺序排列。每张切片保留正式 DV 坐标和 AP 位置。
    sections = []
    for slice_id, frame in maps.groupby("slice_id", sort=False, observed=True):
        ranks = frame["ap_rank"].unique()
        ap_values = frame["ap_source"].to_numpy(dtype=float)
        dv_values = frame["dv"].to_numpy(dtype=float)

        if (
            len(ranks) != 1
            or not np.isfinite(ap_values).all()
            or not np.isfinite(dv_values).all()
            or not np.allclose(ap_values, ap_values[0], rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Invalid frozen AP/DV coordinates for {slice_id}")

        sections.append((int(ranks[0]), slice_id, ap_values[0], dv_values))

    sections.sort(key=lambda entry: entry[0])
    if (
        [rank for rank, *_ in sections] != list(range(36))
        or not examples.issubset({slice_id for _, slice_id, *_ in sections})
        or np.any(np.diff([ap for _, _, ap, _ in sections]) <= 0)
    ):
        raise ValueError("Expected all 36 sections in the frozen posterior-to-anterior order.")

    dv_min = min(dv.min() for _, _, _, dv in sections)
    dv_max = max(dv.max() for _, _, _, dv in sections)
    dv_span = dv_max - dv_min
    if dv_span <= 0:
        raise ValueError("Recorded DV coordinates have no spread.")

    edges = np.linspace(dv_min, dv_max, DV_BINS + 1)
    profiles = [
        np.histogram(dv, bins=edges)[0] / len(dv)
        for _, _, _, dv in sections
    ]
    peak = max(profile.max() for profile in profiles)

    fig.text(
        0.135, 0.942, "36 coronal sections · one mouse",
        va="top", fontsize=7.0, weight="bold", color="#222222",
    )

    # 灰蓝色深浅表示各片内的 DV 相对细胞密度。
    ax = fig.add_axes([0.135, 0.289, 0.831, 0.543])
    white = np.ones(3)
    profile_tone = np.array(mcolors.to_rgb("#62747E"))
    polygons, colors = [], []

    for (rank, _, _, _), profile in zip(sections, profiles):
        x = rank + 1
        for k in np.flatnonzero(profile):
            y0, y1 = edges[k:k + 2]
            polygons.append([
                (x - 0.40, y0), (x + 0.40, y0),
                (x + 0.40, y1), (x - 0.40, y1),
            ])
            weight = 0.10 + 0.75 * np.sqrt(profile[k] / peak)
            colors.append(white + weight * (profile_tone - white))

    ax.add_collection(PolyCollection(
        polygons, facecolors=colors, edgecolors="none",
        antialiaseds=False, zorder=1,
    ))

    for rank, slice_id, _, dv in sections:
        if slice_id not in examples:
            continue

        x = rank + 1
        is_case = slice_id == CASE
        y = dv_max + (0.23 if is_case else 0.12) * dv_span
        mark_color = "#222222" if is_case else "#485963"

        ax.plot(
            [x, x], [dv.max() + 0.01 * dv_span, y],
            color=mark_color, lw=0.45, zorder=2,
        )
        ax.scatter(
            x, y, s=10, marker="D" if is_case else "o",
            color=mark_color, linewidths=0, zorder=3,
        )
        ax.annotate(
            slice_id.replace("IT_slice_", "S", 1),
            (x, y), xytext=(0, 3.3), textcoords="offset points",
            ha="center", va="bottom", fontsize=6,
            fontweight="bold" if is_case else "normal",
            color="#222222",
        )

    x_limits = (0.35, 36.65)
    ax.set(xlim=x_limits, ylim=(dv_min - 0.025 * dv_span, dv_max + 0.47 * dv_span))
    ax.axis("off")
    ax.plot(
        [x_limits[0], x_limits[0]], [dv_min, dv_max],
        color="#222222", lw=0.48, clip_on=False,
    )
    fig.text(
        0.062, 0.486, "DV position",
        rotation=90, ha="center", va="center", fontsize=5.8, color="#222222",
    )

    # 色带与剖面逐片对齐，直接使用左侧 3D 实体图的 AP 映射。
    strip = fig.add_axes([0.135, 0.236, 0.831, 0.027])
    strip.bar(
        np.arange(1, 37), np.ones(36), width=0.80,
        color=[ap_cmap(ap_norm(ap)) for _, _, ap, _ in sections],
        linewidth=0,
    )
    strip.set(xlim=x_limits, ylim=(0, 1))
    strip.axis("off")

    arrow_ax = fig.add_axes([0.135, 0.183, 0.831, 0.015])
    arrow_ax.axis("off")
    arrow_ax.annotate(
        "", xy=(1, 0.5), xytext=(0, 0.5), xycoords="axes fraction",
        annotation_clip=False,
        arrowprops=dict(
            arrowstyle="-|>", color="#222222", lw=0.5,
            mutation_scale=5.5, shrinkA=0, shrinkB=0,
        ),
    )

    fig.text(0.135, 0.106, "Posterior", ha="left", fontsize=5.8, color="#222222")
    fig.text(0.966, 0.106, "Anterior", ha="right", fontsize=5.8, color="#222222")
    fig.text(0.550, 0.047, "AP section order", ha="center", fontsize=6.1, color="#222222")
