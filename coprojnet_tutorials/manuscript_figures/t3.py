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
from .runtime import export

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
