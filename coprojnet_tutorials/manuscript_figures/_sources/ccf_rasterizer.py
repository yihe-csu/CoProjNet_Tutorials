"""Original author drawing code. Loaded only by the explicit, audited t4 adapter.
See release/manuscript_panel_manifest.csv and figure_provenance/t4.json.
"""
def load_allen_atlas_meshes(mesh_dir: str | Path | None = None) -> tuple[_AtlasMesh, ...]:
    """Load the seven checksum-verified Allen CCFv3 OBJ meshes.

    Read structure-ID OBJ files from mesh_dir when provided. Otherwise fetch
    the same public meshes from the Allen archive into memory. Each result
    contains the region name, registered ML/DV/AP vertices, unique edges,
    and triangle count.
    """
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    from urllib.request import urlopen

    def load_region(specification: tuple[str, int, str]) -> _AtlasMesh:
        region, structure_id, checksum = specification
        filename = f"{structure_id}.obj"
        if mesh_dir is None:
            source = f"{_ALLEN_MESH_URL}{filename}"
            with urlopen(source, timeout=25) as response:
                obj = response.read(2_000_001)
        else:
            source = Path(mesh_dir) / filename
            with source.open("rb") as handle:
                obj = handle.read(2_000_001)
        if sha256(obj).hexdigest() != checksum:
            raise ValueError(f"Allen mesh checksum mismatch for {region} ({source}).")

        vertices, faces = [], []
        for line in obj.splitlines():
            if line.startswith(b"v "):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith(b"f "):
                faces.append([int(value.split(b"/", 1)[0]) - 1 for value in line.split()[1:]])
        xyz_um = np.asarray(vertices)
        triangles = np.asarray(faces, dtype=np.int64)
        if xyz_um.ndim != 2 or xyz_um.shape[1] != 3 or not np.isfinite(xyz_um).all():
            raise ValueError(f"Invalid Allen mesh vertices for {region}.")
        if (
            triangles.ndim != 2
            or triangles.shape[1] != 3
            or triangles.min() < 0
            or triangles.max() >= len(xyz_um)
        ):
            raise ValueError(f"Invalid Allen mesh triangles for {region}.")

        # Allen OBJ axes are AP, DV, ML in micrometers. The registered scene is in mm.
        registered = np.array([5.7, 0.05, 5.2]) - xyz_um[:, ::-1] / 1000
        edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        return region, registered, edges, len(triangles)

    if mesh_dir is not None:
        return tuple(map(load_region, _ALLEN_ATLAS_REGIONS))
    with ThreadPoolExecutor(max_workers=4) as executor:
        return tuple(executor.map(load_region, _ALLEN_ATLAS_REGIONS))

def _prepare_spatial_view(
    xyz: np.ndarray, atlas_meshes: Sequence[_AtlasMesh]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, tuple[int, int]]:
    """Use the Figure 1b camera and crop the full validation scene once."""
    from scipy.spatial.transform import Rotation

    lower = xyz.min(axis=0) - _SPHERE_RADIUS
    upper = xyz.max(axis=0) + _SPHERE_RADIUS
    for _, vertices, _, _ in atlas_meshes:
        lower = np.minimum(lower, vertices.min(axis=0))
        upper = np.maximum(upper, vertices.max(axis=0))
    center = (lower + upper) / 2
    radius = np.linalg.norm(upper - lower) / 2
    half_fov = np.deg2rad(30.0 / 2)
    distance = radius / np.sin(half_fov)
    axis = np.array([-1.0, 1.0, 0.0])
    rotation = Rotation.from_rotvec(np.deg2rad(-30.0) * axis / np.linalg.norm(axis))
    user_matrix = rotation.as_matrix()

    def transform(points):
        camera_xyz = (points - center) @ user_matrix.T
        camera_xyz[:, 2] = distance - camera_xyz[:, 2]
        return camera_xyz

    centers = transform(xyz)
    mesh_edges = (
        np.concatenate([transform(v)[e] for _, v, e, _ in atlas_meshes])
        if len(atlas_meshes)
        else np.empty((0, 2, 3))
    )
    if centers[:, 2].min() <= _SPHERE_RADIUS or (mesh_edges[:, :, 2] <= 0).any():
        raise ValueError("The spatial scene must be in front of the camera.")

    focal_scale = 1 / (np.tan(half_fov) * 0.6)
    mesh_xy = focal_scale * mesh_edges[:, :, :2] / mesh_edges[:, :, 2, None]
    cell_xy = focal_scale * centers[:, :2] / centers[:, 2, None]
    radius_pad = 2 * focal_scale * _SPHERE_RADIUS / centers[:, 2].min()
    low = cell_xy.min(axis=0) - radius_pad
    high = cell_xy.max(axis=0) + radius_pad
    if len(mesh_xy):
        low = np.minimum(low, mesh_xy.min(axis=(0, 1)))
        high = np.maximum(high, mesh_xy.max(axis=(0, 1)))
    pad = 0.028 * (high - low).max()
    low, high = low - pad, high + pad

    # Render at twice the final dimensions for antialiasing.
    span = high - low
    scale = 2 * 1800 / span.max()
    width, height = (max(1, round(extent * scale / 2)) for extent in span)
    ox, oy = -low[0] * scale, high[1] * scale
    segments = mesh_xy * np.array([scale, -scale]) + np.array([ox, oy])
    return centers, segments, 1 / mesh_edges[:, :, 2], focal_scale * scale, ox, oy, (width, height)

def _draw_spatial_spheres(rgba, z_buffer, centers, color, radius, focal, ox, oy):
    """Intersect pixel rays with spheres and keep the nearest visible surface."""
    height, width = z_buffer.shape
    for x, y, z in centers:
        screen_x = ox + focal * x / z
        screen_y = oy - focal * y / z
        reach_x = focal * radius * (1 + abs(x) / z) / (z - radius)
        reach_y = focal * radius * (1 + abs(y) / z) / (z - radius)
        sphere_term = x * x + y * y + z * z - radius * radius
        first_row = max(0, int(np.floor(screen_y - reach_y)))
        last_row = min(height, int(np.ceil(screen_y + reach_y)))
        first_col = max(0, int(np.floor(screen_x - reach_x)))
        last_col = min(width, int(np.ceil(screen_x + reach_x)))
        for row in range(first_row, last_row):
            ray_y = (oy - row - 0.5) / focal
            for col in range(first_col, last_col):
                ray_x = (col + 0.5 - ox) / focal
                ray_norm_sq = ray_x * ray_x + ray_y * ray_y + 1
                dot = ray_x * x + ray_y * y + z
                discriminant = dot * dot - ray_norm_sq * sphere_term
                if discriminant >= 0:
                    depth = (dot - np.sqrt(discriminant)) / ray_norm_sq
                    if depth < z_buffer[row, col]:
                        z_buffer[row, col] = depth
                        rgba[row, col, :3] = color
                        rgba[row, col, 3] = 255

def _draw_spatial_atlas_edges(rgba, sphere_depth, segments, inverse_depth, color, opacity):
    """Composite translucent wireframes where visible in front of the spheres."""
    height, width = sphere_depth.shape
    for i, ((x0, y0), (x1, y1)) in enumerate(segments):
        dx, dy = x1 - x0, y1 - y0
        steps = max(1, int(np.ceil(max(abs(dx), abs(dy)))))
        prev_row, prev_col = -1, -1
        for j in range(steps + 1):
            fraction = j / steps
            row = int(np.floor(y0 + fraction * dy))
            col = int(np.floor(x0 + fraction * dx))
            if row == prev_row and col == prev_col:
                continue
            prev_row, prev_col = row, col
            if 0 <= row < height and 0 <= col < width:
                depth = 1 / ((1 - fraction) * inverse_depth[i, 0] + fraction * inverse_depth[i, 1])
                if depth <= sphere_depth[row, col]:
                    dst_alpha = rgba[row, col, 3] / 255
                    out_alpha = opacity + dst_alpha * (1 - opacity)
                    for channel in range(3):
                        foreground = opacity * color[channel]
                        background = dst_alpha * (1 - opacity) * rgba[row, col, channel]
                        rgba[row, col, channel] = (foreground + background) / out_alpha + 0.5
                    rgba[row, col, 3] = int(out_alpha * 255 + 0.5)

def _spatial_rasterizers():
    from numba import njit

    return njit(_draw_spatial_spheres), njit(_draw_spatial_atlas_edges)