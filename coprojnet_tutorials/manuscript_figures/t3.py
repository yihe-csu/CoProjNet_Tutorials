"""Figure 4 b/d/f from the original manuscript plotting code and frozen products.

The 3D panel is ray traced anew on CPU on every call. No source PNG is read.
Preparation is separate; rendering accepts only a portable DATA directory.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from scipy.spatial.transform import Rotation
from numba import njit
from PIL import Image as PILImage
from ..core import export, verify_inputs

INK, MUTED = "#21353F", "#50656F"
BACKGROUND, MEASURED = "#DEE4E7", "#DC0000"
SCORE_MAP = mcolors.LinearSegmentedColormap.from_list(
    "projection_score", ["#E7EDF1", "#A3B9C9", "#648BAE", "#315E91", "#123763"])
SCORE_NORM = mcolors.Normalize(0, 1)
SPHERE_RADIUS = 0.01
VIEW_DEG = -30.0
VIEW_AXIS = (-1.0, 1.0, 0.0)
VIEW_FOV_DEG = 30.0
VIEW_ZOOM = 0.6
TARGETS = ("VIS-I", "SSp-I", "CP-I", "AUD-I", "RSP-I", "BLA-I", "ACB-I", "AId-I", "ECT-I", "ACB-C", "ECT-C", "CP-C", "AId-C", "RSP-C", "LHA-I")
MODELS = ("Spatial-only", "Gene-only", "Full")
BAR_COLORS = {"Spatial-only": "#D55E00", "Gene-only": "#E69F00", "Full": "#0072B2"}
LABELS = {"Spatial-only": "Coordinates only", "Gene-only": "Gene only", "Full": "CoProjNet"}

def view_limits(center, width_height):
    return tuple((point - span / 2, point + span / 2) for point, span in zip(center, width_height))


def bounds(frame, xy):
    low, high = frame[list(xy)].min().to_numpy(), frame[list(xy)].max().to_numpy()
    return (low + high) / 2, high - low


def draw_cells(ax, frame, xy, field, limits, point_area, *, positive_color=MEASURED, gray_below=None):
    x, y = xy
    if field == "label":
        detected = frame["label"].eq(1)
        for chosen, color in [(~detected, BACKGROUND), (detected, positive_color)]:
            layer = frame.loc[chosen]
            ax.scatter(layer[x], layer[y], s=point_area, c=color,
                       linewidths=0, rasterized=True)
    else:
        if gray_below is not None:
            low = frame.loc[frame[field].lt(gray_below)]
            ax.scatter(low[x], low[y], s=point_area, c=BACKGROUND,
                       linewidths=0, rasterized=True)
            frame = frame.loc[frame[field].ge(gray_below)]
        ordered = frame.sort_values(field, kind="stable")
        ax.scatter(ordered[x], ordered[y], c=ordered[field], s=point_area,
                   cmap=SCORE_MAP, norm=SCORE_NORM, linewidths=0, rasterized=True)
    ax.set(xlim=limits[0], ylim=limits[1], aspect="equal", adjustable="box")
    ax.axis("off")


def camera_space(xyz, atlas_meshes):
    atlas_vertices = np.concatenate([mesh[1] for mesh in atlas_meshes])
    lower = np.minimum(xyz.min(axis=0) - SPHERE_RADIUS, atlas_vertices.min(axis=0))
    upper = np.maximum(xyz.max(axis=0) + SPHERE_RADIUS, atlas_vertices.max(axis=0))
    center = (lower + upper) / 2
    radius = np.linalg.norm(upper - lower) / 2
    half_fov = np.deg2rad(VIEW_FOV_DEG / 2)
    distance = radius / np.sin(half_fov)

    axis = np.asarray(VIEW_AXIS)
    user_matrix = Rotation.from_rotvec(np.deg2rad(VIEW_DEG) * axis / np.linalg.norm(axis)).as_matrix()

    def transform(points):
        # rgl applies userMatrix on the left of column vectors.
        camera_xyz = (points - center) @ user_matrix.T
        camera_xyz[:, 2] = distance - camera_xyz[:, 2]
        return camera_xyz

    sphere_centers = transform(xyz)
    mesh_edges = np.concatenate([transform(v)[e] for _, v, e, _ in atlas_meshes])
    focal_scale = 1 / (np.tan(half_fov) * VIEW_ZOOM)
    return sphere_centers, mesh_edges, focal_scale


@njit
def draw_spheres(rgb, z_buffer, centers, colors, radius, focal, ox, oy):
    """Intersect pixel rays with spheres, retaining the nearest visible surface."""
    height, width = z_buffer.shape
    for i, (x, y, z) in enumerate(centers):
        screen_x = ox + focal * x / z
        screen_y = oy - focal * y / z
        reach_x = focal * radius * (1 + abs(x) / z) / (z - radius)
        reach_y = focal * radius * (1 + abs(y) / z) / (z - radius)
        sphere_term = x * x + y * y + z * z - radius * radius
        for row in range(max(0, int(np.floor(screen_y - reach_y))),
                         min(height, int(np.ceil(screen_y + reach_y)))):
            ray_y = (oy - row - 0.5) / focal
            for col in range(max(0, int(np.floor(screen_x - reach_x))),
                             min(width, int(np.ceil(screen_x + reach_x)))):
                ray_x = (col + 0.5 - ox) / focal
                ray_norm_sq = ray_x * ray_x + ray_y * ray_y + 1
                dot = ray_x * x + ray_y * y + z
                discriminant = dot * dot - ray_norm_sq * sphere_term
                if discriminant >= 0:
                    depth = (dot - np.sqrt(discriminant)) / ray_norm_sq
                    if depth < z_buffer[row, col]:
                        z_buffer[row, col] = depth
                        rgb[row, col] = colors[i]


@njit
def draw_atlas_edges(rgb, sphere_depth, segments, inv_z, color, opacity):
    """Composite translucent mesh edges except where a sphere occludes the edge."""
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
                depth = 1 / ((1 - fraction) * inv_z[i, 0] + fraction * inv_z[i, 1])
                if depth <= sphere_depth[row, col]:
                    for channel in range(3):
                        rgb[row, col, channel] = (
                            (1 - opacity) * rgb[row, col, channel] + opacity * color[channel] + 0.5
                        )


def render_scene(xyz, atlas_meshes, colors, width_px, *, sphere_radius=SPHERE_RADIUS, verbose=True):
    sphere_centers, mesh_edges, focal_scale = camera_space(xyz, atlas_meshes)
    if min(sphere_centers[:, 2].min(), mesh_edges[:, :, 2].min()) <= SPHERE_RADIUS:
        raise ValueError("The rgl camera must leave the full scene in front of the eye.")

    # Find a tight viewport while keeping rgl's view transform and perspective.
    # Oversampling and a box filter smooth sphere silhouettes and subpixel atlas lines.
    mesh_screen = focal_scale * mesh_edges[:, :, :2] / mesh_edges[:, :, 2, None]
    sphere_screen = focal_scale * sphere_centers[:, :2] / sphere_centers[:, 2, None]
    sphere_pad = 2 * focal_scale * SPHERE_RADIUS / sphere_centers[:, 2].min()
    low = np.minimum(mesh_screen.min(axis=(0, 1)), sphere_screen.min(axis=0) - sphere_pad)
    high = np.maximum(mesh_screen.max(axis=(0, 1)), sphere_screen.max(axis=0) + sphere_pad)
    pad = 0.028 * (high - low).max()
    low, high = low - pad, high + pad
    height_px = round(width_px * (high[1] - low[1]) / (high[0] - low[0]))

    sample = 2
    width, height = sample * width_px, sample * height_px
    scale = width / (high[0] - low[0])
    ox, oy = -low[0] * scale, high[1] * scale
    segments = mesh_screen * np.array([scale, -scale]) + np.array([ox, oy])
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    z_buffer = np.full((height, width), np.inf, dtype=np.float32)
    draw_spheres(rgb, z_buffer, sphere_centers, colors, sphere_radius, focal_scale * scale, ox, oy)
    # Adjust the grayscale mesh material for the manuscript's white background.
    draw_atlas_edges(rgb, z_buffer, segments, 1 / mesh_edges[:, :, 2],
                     np.array([128, 134, 136]), 0.30)
    result = PILImage.fromarray(rgb).resize((width_px, height_px), PILImage.Resampling.BOX)
    if verbose:
        print(f"Camera: rgl axis={VIEW_AXIS}, rotation={VIEW_DEG:g} deg, FOV={VIEW_FOV_DEG:g} deg, zoom={VIEW_ZOOM:g}")
        print(f"Rendered {len(xyz):,} spheres and {len(mesh_edges):,} Allen mesh edges.")
    return result


def _read_inputs(data_dir):
    data_dir = Path(data_dir)
    folder = data_dir / "manuscript_figures" / "t3"
    manifest = json.loads((folder / "manifest.json").read_text())
    for filename, entry in manifest["files"].items():
        path = folder / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Tutorial 3 prepared input checksum mismatch: {filename}")
    maps = pd.read_parquet(folder / "whole_section.parquet")
    case = pd.read_parquet(folder / "case_map_cells.parquet")
    absolute = pd.read_csv(folder / "local_target_summary.csv", float_precision="round_trip")
    targets = tuple(manifest["targets"])
    if targets != TARGETS or tuple(manifest["seeds"]) != (42, 43, 44):
        raise ValueError("Original target order or three-seed contract changed.")
    if (len(maps) != 124829 or maps.slice_id.nunique() != 36
            or not maps.cell_id.is_unique or len(case) != 5659
            or not case.cell_id.is_unique or not case.slice_id.eq("IT_slice_11").all()
            or not case.label.isin([0, 1]).all() or int(case.label.sum()) != 1205):
        raise ValueError("The original whole-section or matched case cell set changed.")
    digest = hashlib.sha256("\n".join(sorted(case.cell_id)).encode()).hexdigest()
    if digest != "9400afa69b4c9ad3eee09722011435ca91d43c270df76e5e6230a8a8828384cc":
        raise ValueError("Original case cell IDs changed.")
    expected = {(target, model) for target in TARGETS for model in MODELS}
    if (absolute.duplicated(["target", "model"]).any()
            or set(map(tuple, absolute[["target", "model"]].to_numpy())) != expected
            or not absolute.auroc.between(0, 1).all()):
        raise ValueError("Expected the original 45 finite archived local AUROC values.")
    for frame, fields in [(maps, ["ml", "dv", "ap_source", "X", "Y", "score"]),
                           (case, ["X", "Y", "gene_only", "coordinates_only", "full"])]:
        if not np.isfinite(frame[fields].to_numpy()).all():
            raise ValueError("Non-finite coordinates or scores in prepared original maps.")
    for frame, fields in [(maps, ["score"]), (case, ["gene_only", "coordinates_only", "full"])]:
        if not frame[fields].apply(lambda col: col.between(0, 1)).all().all():
            raise ValueError("Original projection scores must remain within [0, 1].")
    reference = maps.loc[maps.slice_id.eq("IT_slice_11")].set_index("cell_id").loc[case.cell_id]
    np.testing.assert_array_equal(reference[["X", "Y", "label"]], case[["X", "Y", "label"]])
    np.testing.assert_allclose(reference.score, case.full, rtol=0, atol=1e-7)
    return maps, case, absolute


def _atlas(data_dir):
    # The explicit mesh directory is mandatory: never fall back to a download.
    vendor = Path(__file__).resolve().parents[2] / "vendor" / "CoProjNet"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from src.plot import load_allen_atlas_meshes
    directory = Path(data_dir) / "manuscript_figures" / "atlas"
    return load_allen_atlas_meshes(mesh_dir=directory)


def _footer(fig, colorbar_box, legend_anchor, *, threshold=True):
    handles = [Line2D([], [], ls="none", marker="o", ms=3.1, mfc=color,
                      mec="none", label=label) for color, label in
               [(MEASURED, "Detected CP-I projection"), (BACKGROUND, "Not detected")]]
    fig.legend(handles=handles, frameon=False, loc="center left",
               bbox_to_anchor=legend_anchor, ncol=2, columnspacing=1.18,
               handletextpad=.48, handlelength=.72, borderaxespad=0, fontsize=6.3)
    cax = fig.add_axes(colorbar_box, label="<colorbar projection score>")
    bar = fig.colorbar(ScalarMappable(norm=SCORE_NORM, cmap=SCORE_MAP), cax=cax,
                       orientation="horizontal", ticks=[0, .5, 1])
    bar.set_label("Predicted projection score", size=6.5, labelpad=2)
    bar.ax.tick_params(labelsize=5.8, length=2.1, width=.45, pad=1.4)
    bar.outline.set_edgecolor("#A1B0B6")
    bar.outline.set_linewidth(.45)


def render_whole_section(maps, meshes, output_dir):
    """Original CPU spheres, atlas, camera and paired measured/predicted view."""
    fig = plt.figure(figsize=(180 / 25.4, 3.18), facecolor="white")
    fig.text(.052, .970, "CP-I across 36 held-out sections", weight="bold", fontsize=8.2, va="top")
    fig.text(.962, .943, "3D PFC projection", ha="right", va="top", color=MUTED, fontsize=6.3)
    fig.text(.267, .873, "Measured", ha="center", fontsize=7, weight="bold")
    fig.text(.733, .873, "CoProjNet", ha="center", fontsize=7, weight="bold")
    xyz = maps[["ml", "dv", "ap_source"]].to_numpy(dtype=float)
    palette = np.rint(255 * np.array([mcolors.to_rgb(BACKGROUND), mcolors.to_rgb(MEASURED)])).astype(np.uint8)
    score = maps.score.to_numpy(dtype=float)
    score_rgb = np.ascontiguousarray(SCORE_MAP(SCORE_NORM(score), bytes=True)[:, :3])
    score_rgb[score < .5] = palette[0]
    axes = []
    for x0, colors in [(.039, palette[maps.label.to_numpy(dtype=int)]), (.505, score_rgb)]:
        scene = render_scene(xyz, meshes, colors, width_px=1980, verbose=False)
        ax = fig.add_axes([x0, .190, .456, .643])
        ax.imshow(scene, interpolation="none")
        ax.axis("off")
        axes.append(ax)
    n_edges = sum(len(m[2]) for m in meshes)
    print(f"Rendered 3D PFC views (Measured & CoProjNet): {len(xyz):,} cells, {n_edges:,} Allen mesh edges.")
    _footer(fig, [.728, .124, .224, .014], (.057, .108))
    fig.text(.057, .037, "Allen PFC wireframe; registered cells; mean OOF scores from seeds 42, 43, 44.",
             fontsize=6, color=MUTED)
    return export(fig, output_dir, "T3_Fig4b_CP-I_3D_measured_and_prediction", groups=[axes])


def render_matched_section(case, output_dir):
    """Final four-column native X/Y plate, including original Gene-only scores."""
    fig = plt.figure(figsize=(180 / 25.4, 2.25), facecolor="white")
    fig.text(.052, .970, "CP-I cell-level comparison on IT_slice_11", weight="bold", fontsize=8.2, va="top")
    fig.text(.968, .936, "5,659 matched cells", ha="right", va="top", fontsize=6.3, color=MUTED)
    center, span = bounds(case, ("X", "Y"))
    limits = view_limits(center, span + span.max() * .045)
    axes = []
    for col, (title, field) in enumerate([("Measured", "label"), ("Gene only", "gene_only"),
                                         ("Coordinates only", "coordinates_only"), ("CoProjNet", "full")]):
        x = .024 + .243 * col
        fig.text(x + .113, .808, title, ha="center", va="bottom", fontsize=7.25, weight="bold")
        ax = fig.add_axes([x, .174, .226, .608])
        draw_cells(ax, case, ("X", "Y"), field, limits, point_area=1.21,
                   positive_color=MEASURED, gray_below=.5 if field != "label" else None)
        axes.append(ax)
    _footer(fig, [.728, .138, .224, .019], (.057, .094))
    return export(fig, output_dir, "T3_Fig4d_IT_slice_11_four_matched_maps", groups=[axes])


def render_local_auroc(absolute, output_dir):
    """Original E02 cell9: all15targets, all3models, archived local AUROC."""
    vals = absolute.pivot(index="target", columns="model", values="auroc").loc[list(TARGETS), list(MODELS)]
    mean_abs = vals.mean()
    base = np.floor(vals.to_numpy().min() * 20) / 20
    upper = min(1., np.ceil(vals.to_numpy().max() * 20) / 20)
    fig = plt.figure(figsize=(94 / 25.4, 101 / 25.4), facecolor="white")
    def label(x, y, text, **kw):
        return fig.text(x / 94, 1 - y / 101, text, **kw)
    label(10.4, 3.5, "Local AUROC across projection targets", weight="bold", fontsize=7, va="top")
    highest = vals.Full.gt(vals[["Spatial-only", "Gene-only"]].max(axis=1)).all()
    if not highest:
        raise ValueError("Archived all-target model ranking changed; do not emit the original claim.")
    label(4.2, 10.4, "CoProjNet ranked highest for all 15 targets", fontsize=5.7, color=MUTED)
    handles = [Patch(facecolor=BAR_COLORS[m], edgecolor="none", label=f"{LABELS[m]}\nMean {mean_abs[m]:.3f}") for m in MODELS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(4.2 / 94, 1 - 13.1 / 101),
               ncol=3, frameon=False, fontsize=5.6, borderaxespad=0, handlelength=.9,
               handletextpad=.5, columnspacing=1.35)
    ax = fig.add_axes([16.4 / 94, 1 - (24 + 63) / 101, 73 / 94, 63 / 101])
    positions = np.arange(len(vals))
    for model, offset in zip(MODELS, (-.23, 0, .23)):
        ax.barh(positions + offset, vals[model].to_numpy() - base, left=base,
                height=.19, color=BAR_COLORS[model], edgecolor="none", linewidth=0)
    ax.set(xlim=(base, upper), ylim=(len(vals) - .5, -.5),
           xticks=np.arange(base, upper + .001, .05), yticks=positions, yticklabels=TARGETS)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#7A909A")
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(.5)
    ax.tick_params(axis="y", labelsize=5.8, pad=2.5, length=0)
    ax.tick_params(axis="x", labelsize=5.5, pad=2, length=2.5, width=.48)
    ax.get_yticklabels()[TARGETS.index("CP-I")].set(weight="bold", color=INK)
    ax.set_xlabel("Within-stratum AUROC", fontsize=6.1, labelpad=2.5)
    label(16.4, 98.3, f"Displayed range {base:.2f}-{upper:.2f}", fontsize=5.3, color=MUTED)
    return export(fig, output_dir, "T3_Fig4f_local_AUROC_15_targets")




STYLE={"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
       "font.size":8,"text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,
       "axes.linewidth":.55,"figure.facecolor":"white","savefig.facecolor":"white",
       "pdf.fonttype":42,"svg.fonttype":"none"}

def plot_whole_section_maps(data_dir,output_dir):
    maps,_,_=_read_inputs(data_dir)
    with plt.rc_context(STYLE):return render_whole_section(maps,_atlas(data_dir),output_dir)

def plot_matched_section_maps(data_dir,output_dir):
    _,case,_=_read_inputs(data_dir)
    with plt.rc_context(STYLE):return render_matched_section(case,output_dir)

def plot_local_target_ranking(data_dir,output_dir):
    _,_,absolute=_read_inputs(data_dir)
    with plt.rc_context(STYLE):return render_local_auroc(absolute,output_dir)


def summarize_local_auroc(data_dir):
    """Return verified 15-target within-stratum AUROC table and model-level means."""
    _, _, absolute = _read_inputs(data_dir)
    table = (
        absolute.pivot(index="target", columns="model", values="auroc")
        .loc[list(TARGETS), ["Full", "Gene-only", "Spatial-only"]]
        .rename(columns=LABELS)
    )
    table.columns.name = None
    table["Delta vs Gene only (pp)"] = (table["CoProjNet"] - table["Gene only"]) * 100.0
    table["Delta vs Coordinates only (pp)"] = (table["CoProjNet"] - table["Coordinates only"]) * 100.0
    summary = pd.DataFrame(
        {
            "mean_local_auroc": table[["CoProjNet", "Gene only", "Coordinates only"]].mean(),
            "min_target_auroc": table[["CoProjNet", "Gene only", "Coordinates only"]].min(),
            "max_target_auroc": table[["CoProjNet", "Gene only", "Coordinates only"]].max(),
        }
    )
    summary.index.name = "model"
    return table, summary
# --- Extended Figure 4a / 4e / 4i / 4j plotting (consolidated from t3_extended and _sources) ---
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256 as _sha256
from types import SimpleNamespace
import matplotlib as mpl
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import seaborn as sns
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.stats import gaussian_kde

EXTENDED_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6,
    "axes.labelsize": 6,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.5,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


@njit
def _rasterize_surface_anatomy(screen, depth, triangles, ap_fraction, lighting, palette, width, height):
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


@njit
def _render_atlas_surface(screen,inv_depth,faces,region_ids,ml,lighting,palette,muted,case_region,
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


def _read_extended(data_dir):
    folder = Path(data_dir) / "manuscript_figures/t3_extended"
    verify_inputs(folder)
    return folder


def _atlas_surface_loaders(data_dir):
    atlas = Path(data_dir) / "manuscript_figures/atlas"
    records = verify_inputs(atlas)
    regions = [(r["region"], r["structure_id"], r["sha256"]) for r in records]

    def load_region_surface(spec):
        name, structure_id, expected = spec
        binary = (atlas / f"{structure_id}.obj").read_bytes()
        assert _sha256(binary).hexdigest() == expected
        vertices, faces = [], []
        for line in binary.splitlines():
            if line.startswith(b"v "):
                vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith(b"f "):
                faces.append([int(v.split(b"/")[0]) - 1 for v in line.split()[1:]])
        return name, np.array([5.7, 0.05, 5.2]) - np.asarray(vertices)[:, ::-1] / 1000, np.asarray(faces, dtype=np.int64)

    def load_pfc_surface(spec):
        return load_region_surface(spec)[1:]

    return regions, load_region_surface, load_pfc_surface


def plot_anatomical_sampling(data_dir, output_dir):
    folder = _read_extended(data_dir)
    maps, _, _ = _read_inputs(data_dir)
    sections = pd.read_csv(folder / "sections.csv")
    maps = maps.merge(sections[["slice_id", "ap_rank"]], on="slice_id", validate="many_to_one")
    _ALLEN_ATLAS_REGIONS, load_region_surface, load_pfc_surface = _atlas_surface_loaders(data_dir)
    AP_SURFACE_COLORMAP = "flare_r"
    CASE = "IT_slice_11"
    REPRESENTATIVES = ("IT_slice_31", "IT_slice_19", "IT_slice_07")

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
        surface_rgb = _rasterize_surface_anatomy(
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

    with plt.rc_context(EXTENDED_STYLE):
        fig = plt.figure(figsize=(180 / 25.4, 68 / 25.4), facecolor="white")
        grid = fig.add_gridspec(
            3, 2, height_ratios=[15.5, 37, 15.5], width_ratios=[89, 89],
            left=0, right=1, bottom=0, top=1, wspace=2 / 89, hspace=0,
        )
        draw_panel_a_surface(fig.add_subfigure(grid[:, 0]))
        draw_panel_a_locator(fig.add_subfigure(grid[1, 1]))
        return export(
            fig, output_dir, "T3_Fig4a_anatomical_sampling",
            groups={
                "axes": [fig.axes[3], fig.axes[4]],
                "panel_ids": ["DV_profiles", "AP_strip"],
                "column_groups": [["DV_profiles", "AP_strip"]],
            },
        )


def plot_local_comparison(data_dir, output_dir):
    folder = _read_extended(data_dir)
    maps, _, _ = _read_inputs(data_dir)
    _ALLEN_ATLAS_REGIONS, load_region_surface, _ = _atlas_surface_loaders(data_dir)
    regional_order = ("MOs", "ACAd", "ACAv", "PL", "ILA", "DP", "ORBm")
    palette = sns.color_palette("deep")
    region_colors = dict(zip(regional_order, (palette[i] for i in (0, 3, 8, 2, 4, 1, 9))))
    MODELS = ("Full", "Gene-only", "Spatial-only")
    CASE_TARGET = "CP-I"
    CASE_SLICE = "IT_slice_11"
    AXIS = "#7A909A"
    RULE = "#DEE4E7"
    LABELS = {"Full": "CoProjNet", "Gene-only": "Gene only", "Spatial-only": "Coordinates only"}
    TISSUE = BACKGROUND
    SCORE_CMAP = SCORE_MAP
    MAP_SCORE_THRESHOLD = 0.5
    MAP_LOW_SCORE_COLOR = "#C8CDD1"
    OUTPUT = Path(output_dir)

    source_e = pd.read_csv(folder / "local_ranking_on_example_section_source.csv", float_precision="round_trip")
    examples = pd.read_csv(folder / "local_examples_matched_cells.csv", float_precision="round_trip").set_index("cell_id")
    selection = json.loads((folder / "local_map_selection.json").read_text(encoding="utf-8"))
    case_keys = tuple((r["region"], r["hemisphere"]) for r in selection["examples"])
    assert case_keys == (("MOs", "Left"), ("PL", "Left")) and len(examples) == 1317
    case_maps, case_xyz, native_limits = {}, {}, {}
    for record, key in zip(selection["examples"], case_keys):
        view = examples.loc[examples.ABA_metaRegion.eq(key[0]) & examples.ABA_hemisphere.eq(key[1])]
        assert len(view) == record["n_cells"] and view.label.sum() == record["n_positive"]
        case_maps[key] = view
        case_xyz[key] = view[["ML_new", "DV_new", "AP_new"]].to_numpy()
        native_limits[key] = (tuple(record["native_X_bounds"]), tuple(record["native_Y_bounds"]))
    means_e = source_e.groupby("model").auroc.mean()
    xyz_case = maps.loc[maps.slice_id.eq("IT_slice_11"), ["ml", "dv", "ap_source"]].to_numpy()
    map_metrics = pd.read_csv(folder / "local_map_displayed_auroc.csv").to_dict("records")
    exported = []

    def save_and_preview(fig, stem, groups=None):
        exported.append(export(fig, output_dir, "T3_Fig4e_local_comparison", groups=groups))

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
        rgb,visible = _render_atlas_surface(screen,1/depth,faces,region_ids,vertices[:,0],lighting,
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
    def heading(fig, letter, title):
        label(fig, 4, 3.5, title, weight='bold', fontsize=7, va='top')

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with plt.rc_context(EXTENDED_STYLE):
        draw_local_group()
    assert len(exported) == 1
    return exported[0]


def _external_context(data_dir):
    folder = _read_extended(data_dir)
    measured = pd.read_parquet(folder / "external_reference.parquet")
    pred = pd.read_parquet(folder / "external_predictions.parquet")
    main = pd.read_csv(folder / "source_shares.csv")
    pooled = pd.read_csv(folder / "pooled_comparison.csv")
    json.loads((folder / "external_manifest.json").read_text(encoding="utf-8"))
    assert len(measured) == 2173 and pred.groupby("target").cell_id.nunique().eq(5507).all()
    assert set(pred.target) == {"CP-I", "ACB-I", "LHA-I"} and pred.model.eq("Full").all()
    assert pred.predicted_positive.eq(pred.ensemble_score.ge(pred.threshold)).all()
    pearson = {(r.analysis, r.model): float(r.pooled_pearson_r) for r in pooled.itertuples()}
    full = main.loc[main.model.eq("Full")]
    source_obs = "observed_positive_source_share"
    source_pred = "predicted_positive_source_share"
    np.testing.assert_allclose(np.corrcoef(full[source_obs], full[source_pred])[0, 1], pearson["main", "Full"], atol=1e-12)
    xy = np.vstack([measured[["ML_new", "DV_new"]], pred[["aligned_ML", "aligned_DV"]]])
    pad = np.ptp(xy, axis=0) * 0.038
    lo, hi = xy.min(axis=0) - pad, xy.max(axis=0) + pad
    case = "CP-I"
    show_targets = ("CP-I", "ACB-I", "LHA-I")
    ML = (lo[0], hi[0])
    DV = (lo[1], hi[1])
    BG = "#00204D"
    POSITIVE = "#FFEA46"
    STRIP = "#D5D5D5"
    DENSITY = plt.get_cmap("Spectral_r")

    def subset(model, target):
        return pred.loc[pred.model.eq(model) & pred.target.eq(target)].sort_values("cell_id").reset_index(drop=True)

    def figure(w,h):
        fig=plt.figure(figsize=(w/25.4,h/25.4),facecolor="white")
        fig.mm=(w,h)
        fig.comparable={}
        fig.rows=[]
        fig.cols=[]
        return fig

    def xy_fig(fig,x,y):
        return x/fig.mm[0],1-y/fig.mm[1]

    def place(fig,x,y,w,h,panel=None,facecolor=None):
        left,bottom=xy_fig(fig,x,y+h)
        ax=fig.add_axes([left,bottom,w/fig.mm[0],h/fig.mm[1]],facecolor=facecolor)
        if panel:
            fig.comparable[ax]=panel
        return ax

    def text_at(fig,x,y,message,**options):
        opts=dict(va="center",ha="left",fontsize=6,color="black")
        opts.update(options)
        return fig.text(*xy_fig(fig,x,y),message,**opts)

    def rect(fig,x,y,w,h,**kwargs):
        left,bottom=xy_fig(fig,x,y+h)
        patch=Rectangle((left,bottom),w/fig.mm[0],h/fig.mm[1],
                        transform=fig.transFigure,clip_on=False,**kwargs)
        fig.add_artist(patch)
        return patch

    def strip(fig,x,y,w,h,message,size=6):
        rect(fig,x,y,w,h,facecolor=STRIP,edgecolor="none",zorder=1)
        text_at(fig,x+w/2,y+h/2,message,rotation=90,ha="center",fontsize=size,zorder=3)

    def map_axis(fig,x,y,w,h,panel=None,tile=True):
        ax=place(fig,x,y,w,h,panel=panel,facecolor="black")
        ax.set(xlim=ML,ylim=DV,aspect="equal",adjustable="box")
        ax.set_axis_off()
        # axis-off omits an axes patch in SVG. A fixed figure-level rectangle
        # supplies the original black tile while coordinates retain equal scale.
        if tile:
            rect(fig,x,y,w,h,facecolor="black",edgecolor="white",linewidth=.45,zorder=-2)
        return ax

    def measured_map(ax,target,area=.6):
        positive=measured[target].astype(bool)
        for selection,color in ((~positive,BG),(positive,POSITIVE)):
            f=measured.loc[selection]
            ax.scatter(f.ML_new,f.DV_new,s=area,color=color,lw=0)

    def prediction_map(ax,frame,binary=True,area=.6):
        if binary:
            positive=frame.predicted_positive
            for selection,color in ((~positive,BG),(positive,POSITIVE)):
                f=frame.loc[selection]
                ax.scatter(f.aligned_ML,f.aligned_DV,s=area,color=color,lw=0)
        else:
            frame=frame.sort_values("ensemble_score",kind="stable")
            ax.scatter(frame.aligned_ML,frame.aligned_DV,s=area,c=frame.ensemble_score,
                       cmap=SCORES,vmin=0,vmax=1,lw=0)
    def scatter_source(ax,model,reference_line=True):
        d=main.loc[main.model.eq(model)&main.paired_valid].copy()
        values=d[[source_obs,source_pred]].to_numpy().T
        density=gaussian_kde(values)(values)
        order=np.argsort(density,kind="stable")
        ax.scatter(values[0,order],values[1,order],c=density[order],cmap=DENSITY,
                   s=9,lw=0,clip_on=False,zorder=3)
        cp=d.target.eq(case)
        ax.scatter(d.loc[cp,source_obs],d.loc[cp,source_pred],s=16,facecolor="none",
                   edgecolor="black",lw=.5,zorder=4,clip_on=False)
        slope,intercept=np.polyfit(values[0],values[1],1)
        xline=np.array([values[0].min(),values[0].max()])
        if reference_line:
            ax.plot([0,1],[0,1],color="#D5D5D5",ls=(0,(2,2)),lw=.4,zorder=0)
        assert slope>0
        line_y=np.clip(intercept+slope*xline,0,1)
        line_x=(line_y-intercept)/slope
        ax.plot(line_x,line_y,color="black",lw=.65,zorder=5)
        ax.set(xlim=(0,1),ylim=(0,1),aspect="equal")
        ax.set_xticks([0,.5,1],["0","0.5","1"])
        ax.set_yticks([0,.5,1],["0","0.5","1"])
        ax.tick_params(length=2,width=.5,pad=1.6,labelsize=6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.5)
        ax.text(.95,.07,f"r = {pearson['main',model]:.3f}",transform=ax.transAxes,
                fontsize=7,ha="right",va="bottom")
        return slope,intercept

    def draw_h(fig,x=0,y=0,w=108,h=78):
        heading(fig,x+1,y+1,"H")
        left=x+10
        top=y+7
        gap=.55
        tile_w=(w-12-2*gap)/3
        tile_h=(h-14-gap)/2
        ids=[[],[]]
        for row in range(2):
            ty=top+row*(tile_h+gap)
            strip(fig,x+5,ty,4.2,tile_h,
                  "SPIDER-seq measured" if row==0 else "Predicted on MERFISH")
            for col,target in enumerate(show_targets):
                tx=left+col*(tile_w+gap)
                key=f"H{row}_{col}"
                ids[row].append(key)
                rect(fig,tx,ty,tile_w,tile_h,facecolor="black",edgecolor="white",linewidth=.45,zorder=-2)
                ax=map_axis(fig,tx,ty+4.7,tile_w,tile_h-5.3,panel=key,tile=False)
                if row==0:
                    measured_map(ax,target,.58)
                else:
                    prediction_map(ax,subset("Full",target),True,.58)
                text_at(fig,tx+tile_w/2,ty+2.6,target,ha="center",color="white",fontsize=7)
                if row==0:
                    fig.cols.append([key,f"H1_{col}"])
        fig.rows.extend(ids)
        text_at(fig,x+10,y+h-2.2,"Yellow · measured / predicted positive    Dark blue · other cells",fontsize=6)
    def heading(*args, **kwargs):
        return None

    return SimpleNamespace(figure=figure, draw_h=draw_h, text_at=text_at, scatter_source=scatter_source)


def plot_external_spatial_comparison(data_dir, output_dir):
    ctx = _external_context(data_dir)
    with plt.rc_context(EXTENDED_STYLE):
        fig = ctx.figure(110, 80)
        ctx.draw_h(fig, w=108, h=78)
        ctx.text_at(fig, 57, 3, "Spatial projection patterns across platforms", ha="center", fontsize=7, weight="bold")
        return export(
            fig, output_dir, "T3_Fig4i_external_spatial_comparison",
            groups={"axes": list(fig.comparable), "panel_ids": fig.comparable, "row_groups": fig.rows, "column_groups": fig.cols},
        )


def plot_source_share_agreement(data_dir, output_dir):
    ctx = _external_context(data_dir)
    with plt.rc_context(EXTENDED_STYLE):
        fig = plt.figure(figsize=(65 / 25.4, 65 / 25.4), facecolor="white")
        ax = fig.add_axes([0.19, 0.18, 0.73, 0.73])
        ctx.scatter_source(ax, "Full")
        ax.set_xlabel("SPIDER-seq observed source share", fontsize=6, labelpad=3)
        ax.set_ylabel("MERFISH predicted source share", fontsize=6, labelpad=3)
        fig.text(0.555, 0.955, "CoProjNet", ha="center", va="top", fontsize=7, weight="bold")
        return export(fig, output_dir, "T3_Fig4j_source_share_agreement")
