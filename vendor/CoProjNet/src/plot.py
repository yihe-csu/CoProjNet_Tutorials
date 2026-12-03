"""Plot co-projection graphs, benchmark metrics, and spatial predictions."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .predictions import PredictionBundle, load_predictions

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .benchmark import BenchmarkResult
    from .graph import CoProjectionGraph


def plot_coprojection_graph(
    graph: CoProjectionGraph,
    target_names: Sequence[str],
    *,
    output_path: str | Path | None = None,
) -> Figure:
    """Show the retained conditional edges and the normalized GCN matrix."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    names = tuple(target_names)
    n_targets = len(names)
    counts = graph.statistics.positive_counts
    probabilities = graph.statistics.conditional_probability
    neighbors = graph.thresholded_neighbors
    adjacency = graph.gcn_adjacency
    if not n_targets or len(set(names)) != n_targets or counts.shape != (n_targets,):
        raise ValueError("Target names must uniquely identify the graph nodes.")
    if any(
        matrix.shape != (n_targets, n_targets) for matrix in (probabilities, neighbors, adjacency)
    ):
        raise ValueError("Graph matrices must align with the target names.")

    angles = np.linspace(np.pi / 2, 5 * np.pi / 2, n_targets, endpoint=False)
    positions = np.column_stack((np.cos(angles), np.sin(angles)))
    count_min = counts.min()
    count_span = max(float(np.ptp(counts)), 1.0)
    node_sizes = 350 + 850 * (counts - count_min) / count_span
    # Matplotlib marker sizes are in points squared, like the arrow shrink distances.
    node_radii = np.sqrt(node_sizes) / 2

    threshold = graph.config.threshold
    color_norm = Normalize(threshold, max(1.0, threshold + 1e-4))
    edge_colors = plt.get_cmap("Reds")
    sources, destinations = np.nonzero(neighbors)
    edges = sorted(
        ((i, j, float(probabilities[i, j])) for i, j in zip(sources, destinations) if i != j),
        key=lambda edge: (-edge[2], edge[0], edge[1]),
    )

    fig, (network_axis, matrix_axis) = plt.subplots(
        1, 2, figsize=(15, 7), layout="constrained", facecolor="white"
    )
    for source, destination, weight in edges:
        start, end = positions[source], positions[destination]
        curvature = 0.16 if neighbors[destination, source] else 0.08
        network_axis.add_patch(
            FancyArrowPatch(
                posA=start,
                posB=end,
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.75 + 3.25 * weight,
                color=edge_colors(color_norm(weight)),
                alpha=0.72,
                connectionstyle=f"arc3,rad={curvature}",
                shrinkA=node_radii[source] + 2,
                shrinkB=node_radii[destination] + 2,
                zorder=1,
            )
        )

    network_axis.scatter(
        positions[:, 0],
        positions[:, 1],
        s=node_sizes,
        color="#DCEAF1",
        edgecolors="#263F50",
        linewidths=1.2,
        zorder=3,
    )
    for (x, y), name in zip(positions, names, strict=True):
        alignment = "center" if abs(x) < 0.15 else ("left" if x > 0 else "right")
        network_axis.text(
            1.17 * x,
            1.17 * y,
            name,
            ha=alignment,
            va="center",
            fontsize=9,
            fontweight="semibold",
            color="#263F50",
            zorder=4,
        )
    legend_counts = sorted({int(count_min), int(np.median(counts)), int(counts.max())})
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markerfacecolor="#DCEAF1",
            markeredgecolor="#263F50",
            markersize=np.sqrt(350 + 850 * (count - count_min) / count_span) / 2,
            label=f"{count:,} cells",
        )
        for count in legend_counts
    ]
    network_axis.legend(
        handles=handles,
        title="Positive training cells",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=len(handles),
        frameon=False,
        fontsize=8,
    )
    network_axis.set_aspect("equal")
    network_axis.set_xlim(-1.45, 1.45)
    network_axis.set_ylim(-1.35, 1.35)
    network_axis.set_axis_off()
    network_axis.set_title(
        f"Directed co-projection network\n"
        f"P(B | A) ≥ {threshold:g} · {n_targets} targets · {len(edges)} retained edges"
    )
    fig.colorbar(
        ScalarMappable(norm=color_norm, cmap=edge_colors),
        ax=network_axis,
        shrink=0.68,
        label="Conditional probability P(B | A)",
    )

    heatmap = matrix_axis.imshow(adjacency, cmap="viridis", interpolation="nearest")
    matrix_axis.set_xticks(np.arange(n_targets), names, rotation=55, ha="right")
    matrix_axis.set_yticks(np.arange(n_targets), names)
    matrix_axis.set_xlabel("Sending target")
    matrix_axis.set_ylabel("Receiving target")
    matrix_axis.set_title("Normalized GCN adjacency")
    fig.colorbar(heatmap, ax=matrix_axis, shrink=0.68, label="Normalized weight")

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=600, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return fig


def _plot_validation_metrics(summary: pd.Series) -> Figure:
    """Draw the tutorial's ten validation metrics on a single canvas."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from .benchmark import _METRIC_LABELS, _PERCENT_METRICS, MAIN_METRICS, SUPPLEMENTARY_METRICS

    metrics = (*MAIN_METRICS, *SUPPLEMENTARY_METRICS)
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8), layout="constrained", facecolor="white")
    for axis, metric in zip(axes.ravel(), metrics, strict=True):
        as_percent = metric in _PERCENT_METRICS
        value = float(summary[metric]) * (100 if as_percent else 1)
        upper = float(summary["n_targets"]) if metric == "coverage" else (100 if as_percent else 1)
        ticks = (0, upper / 3, 2 * upper / 3, upper) if metric == "coverage" else (0, upper / 2, upper)
        axis.set(xlim=(-0.55, 0.55), ylim=(0, upper * 1.15), xticks=[], yticks=ticks)
        axis.grid(False)
        if as_percent:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axis.set_title(
            _METRIC_LABELS[metric].replace(" (%)", ""),
            fontsize=9, pad=6, weight="bold", color="#111111",
        )

        if np.isfinite(value):
            axis.bar(
                0, value, width=0.45, color="#C62828", edgecolor="#0D233A",
                linewidth=0.5, alpha=0.95,
            )
            annotation = f"{value:.2f}%" if as_percent else f"{value:.3f}"
        else:
            value, annotation = 0, "n/a"
        axis.annotate(
            annotation, xy=(0, value), xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.5, color="#222222", weight="semibold",
        )

        for edge in ("top", "right"):
            axis.spines[edge].set_visible(False)
        for edge in ("left", "bottom"):
            axis.spines[edge].set_color("#222222")
            axis.spines[edge].set_linewidth(0.8)
        axis.tick_params(
            axis="y", labelsize=8, length=3, width=0.8, pad=3, colors="#222222", direction="out",
        )
    return fig


def plot_benchmark_report(
    bundles: Mapping[str, PredictionBundle],
    overall: pd.DataFrame,
    per_target: pd.DataFrame,
    histories: Mapping[str, pd.DataFrame],
    directory: Path,
    *,
    include_score_distributions: bool = True,
) -> tuple[Path, ...]:
    """Render figures in the same model and target order as the report tables."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    from sklearn.metrics import precision_recall_curve, roc_curve

    from .benchmark import _METRIC_LABELS, _PERCENT_METRICS, MAIN_METRICS, SUPPLEMENTARY_METRICS

    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    labels = list(bundles)  # Preserve caller-defined model order.
    reference = next(iter(bundles.values()))
    targets = reference.target_names
    thresholds = per_target.loc[per_target["model"].eq(labels[0]), "threshold"].to_numpy(float)
    palette = ("#C62828", "#1565C0", "#C0C0C0", "#548B77", "#AA759A", "#C69148")
    colors = {name: palette[index % len(palette)] for index, name in enumerate(labels)}
    order = {name: len(labels) - index for index, name in enumerate(labels)}
    tick_format = FuncFormatter(lambda value, _: f"{value:g}")

    line_w = 1.0
    spine_w = 0.5

    def style_axis(axis, *, unit_ticks=False):
        axis.set_facecolor("white")
        axis.grid(False)
        axis.tick_params(axis="both", colors="black", width=spine_w, direction="out", length=3)

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        for spine in ("left", "bottom"):
            axis.spines[spine].set_visible(True)
            axis.spines[spine].set_color("black")
            axis.spines[spine].set_linewidth(spine_w)

        if unit_ticks:
            axis.set_xticks((0, 0.5, 1))
            axis.set_yticks((0, 0.5, 1))
            axis.xaxis.set_major_formatter(tick_format)
            axis.yaxis.set_major_formatter(tick_format)
            axis.set_xlim(-0.02, 1.02)
            axis.set_ylim(-0.02, 1.02)

    def add_title(axis, title):
        axis.set_title(str(title), fontsize=7, fontweight="bold", color="black", pad=4)

    model_handles = [
        Line2D([0], [0], color=colors[name], linewidth=1.5, label=name) for name in labels
    ]

    def legend(fig, *, extra_handles=(), columns=None):
        handles = model_handles + list(extra_handles)
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.05),
            ncol=columns or min(len(handles), 5),
            frameon=False,
            fontsize=6,
            handlelength=1.5,
        )

    def save(fig, stem, *, original_canvas=False):
        try:
            png = directory / f"{stem}.png"
            if original_canvas:
                png.write_bytes(figure_to_png(fig, dpi=600))
            else:
                fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
            paths.append(png)
        finally:
            plt.close(fig)

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": spine_w,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    ):
        if len(labels) == 1 and reference.split == "validation":
            save(_plot_validation_metrics(overall.iloc[0]), "model_metrics", original_canvas=True)
        else:
            # Draw core and supplementary metrics separately. Scale only display values.
            for metrics, stem, nrows, ncols in (
                (MAIN_METRICS, "model_metrics", 2, 3),
                (SUPPLEMENTARY_METRICS, "supplementary_metrics", 1, 4),
            ):
                fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.2 * nrows), squeeze=False)
                fig.subplots_adjust(
                    left=0.06, right=0.98, bottom=0.22 / nrows, top=0.86, wspace=0.4, hspace=0.85
                )
                for axis, metric in zip(axes.ravel(), metrics):
                    scale = 100 if metric in _PERCENT_METRICS else 1
                    values = overall[metric].to_numpy(float) * scale
                    limit = int(overall["n_targets"].max()) if metric == "coverage" else scale
                    axis.bar(
                        np.arange(len(labels)),
                        values,
                        color=[colors[name] for name in labels],
                        width=0.7,
                    )
                    axis.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
                    axis.set_ylim(0, limit * 1.12)
                    axis.set_yticks((0, limit / 2, limit))
                    axis.yaxis.set_major_formatter(tick_format)
                    style_axis(axis)
                    add_title(axis, _METRIC_LABELS[metric])
                    for index, value in enumerate(values):
                        offset = limit * 0.03
                        if np.isfinite(value):
                            height = value + offset
                            annotation = f"{value:.2f}" if scale == 100 else f"{value:.3f}"
                        else:
                            height = offset
                            annotation = "n/a"
                        axis.text(index, height, annotation, ha="center", fontsize=5, color="black")
                legend(fig)
                save(fig, stem)

        # Plot the per-target summary before the full curves.
        for metric in ("auroc", "auprc"):
            fig, axis = plt.subplots(figsize=(7.2, 2.2))
            fig.subplots_adjust(left=0.06, right=0.98, bottom=0.3, top=0.8)
            for label in labels:
                values = per_target.loc[per_target["model"].eq(label), metric].to_numpy(float) * 100
                axis.plot(
                    range(len(targets)),
                    values,
                    marker="o",
                    markersize=2.5,
                    linewidth=line_w,
                    label=label,
                    color=colors[label],
                    zorder=order[label],
                )
            axis.set_xticks(range(len(targets)), targets, rotation=45, ha="right")
            axis.set_ylim(0, 105)
            axis.set_yticks((0, 50, 100))
            axis.yaxis.set_major_formatter(tick_format)
            axis.set_ylabel("AUROC (%)" if metric == "auroc" else "AUPRC / AP (%)")
            style_axis(axis)
            add_title(axis, "Per-target " + ("AUROC" if metric == "auroc" else "AUPRC (AP)"))
            legend(fig)
            save(fig, f"per_target_{metric}")

        def panels():
            ncols = 4  # Fit the target panels in a double-column figure.
            nrows = math.ceil(len(targets) / ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 1.4 * nrows), squeeze=False)
            fig.subplots_adjust(left=0.06, right=0.98, bottom=0.1, top=0.9, wspace=0.3, hspace=0.5)
            flat = axes.ravel()
            for unused in flat[len(targets) :]:
                unused.set_visible(False)
            return fig, flat

        single_model_metrics = per_target.set_index("target_name") if len(labels) == 1 else None
        for curve in ("pr", "roc"):
            fig, axes = panels()
            for index, target in enumerate(targets):
                axis = axes[index]
                truth = reference.y_true[:, index]
                if np.unique(truth).size == 2:
                    for label, bundle in bundles.items():
                        if curve == "pr":
                            precision, recall, _ = precision_recall_curve(
                                truth, bundle.y_prob[:, index]
                            )
                            axis.plot(
                                recall,
                                precision,
                                color=colors[label],
                                linewidth=line_w,
                                label=label,
                                zorder=order[label],
                            )
                        else:
                            fpr, tpr, _ = roc_curve(truth, bundle.y_prob[:, index])
                            axis.plot(
                                fpr,
                                tpr,
                                color=colors[label],
                                linewidth=line_w,
                                label=label,
                                zorder=order[label],
                            )
                else:
                    axis.text(0.5, 0.5, "single class: n/a", ha="center", fontsize=6)
                # Chance baselines are target prevalence for PR and the diagonal for ROC.
                if curve == "pr":
                    axis.axhline(
                        float(truth.mean()), color="#999999", linestyle=":", linewidth=spine_w
                    )
                else:
                    axis.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=spine_w)
                style_axis(axis, unit_ticks=True)
                title = target
                if single_model_metrics is not None:
                    metric = "auprc" if curve == "pr" else "auroc"
                    value = single_model_metrics.loc[target, metric]
                    formatted = f"{value:.4f}" if np.isfinite(value) else "n/a"
                    title = f"{target} · {metric.upper()}={formatted}"
                add_title(axis, title)
            fig.supxlabel("Recall" if curve == "pr" else "False positive rate", fontsize=7, y=0.02)
            fig.supylabel("Precision" if curve == "pr" else "Sensitivity", fontsize=7, x=0.01)
            legend(fig)
            save(fig, f"{curve}_curves")

        if include_score_distributions:
            # Split score distributions by the true label and mark the supplied threshold.
            fig, axes = panels()
            bins = np.linspace(0, 1, 26)
            for index, target in enumerate(targets):
                axis = axes[index]
                for label, bundle in bundles.items():
                    for positive, style in ((True, "-"), (False, "--")):
                        mask = bundle.y_true[:, index].astype(bool) == positive
                        if mask.any():
                            axis.hist(
                                bundle.y_prob[mask, index],
                                bins=bins,
                                density=True,
                                histtype="step",
                                color=colors[label],
                                linestyle=style,
                                linewidth=line_w,
                                zorder=order[label],
                                label=label + (" positive" if positive else " negative"),
                            )
                axis.axvline(thresholds[index], color="#888888", linestyle=":", linewidth=spine_w)
                style_axis(axis)
                axis.set_xlim(0, 1)
                axis.set_xticks((0, 0.5, 1))
                axis.xaxis.set_major_formatter(tick_format)
                add_title(axis, target)
            fig.supxlabel("Predicted probability", fontsize=7, y=0.02)
            fig.supylabel("Density", fontsize=7, x=0.01)
            line_handles = (
                Line2D([0], [0], color="black", linestyle="-", linewidth=line_w, label="Positive"),
                Line2D([0], [0], color="black", linestyle="--", linewidth=line_w, label="Negative"),
            )
            legend(fig, extra_handles=line_handles)
            save(fig, "score_distributions")

        if histories:
            fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.8))
            fig.subplots_adjust(left=0.06, right=0.98, bottom=0.25, top=0.8, wspace=0.3)
            for label, history in histories.items():
                for axis, metric in zip(
                    axes, ("train_loss", "validation_loss", "validation_macro_auprc")
                ):
                    values = history[metric] * (100 if metric == "validation_macro_auprc" else 1)
                    axis.plot(
                        history["epoch"],
                        values,
                        color=colors[label],
                        linewidth=line_w,
                        label=label,
                        zorder=order[label],
                    )
            for axis, title in zip(
                axes, ("Training Loss", "Validation Loss", "Validation Macro-AUPRC (%)")
            ):
                style_axis(axis)
                axis.set_xlabel("Epoch")
                add_title(axis, title)
            legend(fig)
            save(fig, "training_curves")

    return tuple(paths)


def plot_validation_report(
    report: BenchmarkResult,
    prediction_file: str | Path,
    *,
    output_dir: str | Path | None = None,
) -> tuple[Path, ...]:
    """Draw tutorial figures for one completed validation run."""
    if len(report.overall) != 1 or report.overall["split"].iloc[0] != "validation":
        raise ValueError("Expected a single-model validation report.")

    bundle = load_predictions(prediction_file, expected_split="validation")
    summary = report.overall.iloc[0]
    if any(
        summary[field] != getattr(bundle, field) for field in ("model_name", "run_id", "dataset_id")
    ):
        raise ValueError("The prediction file does not belong to the supplied report.")
    if tuple(report.per_target["target_name"]) != bundle.target_names:
        raise ValueError("The report and prediction file have different target orders.")

    destination = report.output_dir / "figures" if output_dir is None else Path(output_dir)
    return plot_benchmark_report(
        {summary["model"]: bundle},
        report.overall,
        report.per_target,
        {},
        destination,
        include_score_distributions=False,
    )


_PROJECTION_TARGET_COLORS = {
    "VIS-I": "#536dfe",
    "ACB-I": "#ff6e40",
    "CP-C": "#00bfa5",
    "AId-I": "#ffff00",
    "CP-I": "#448aff",
    "ECT-C": "#69f0ae",
    "AId-C": "#b2ff59",
    "ECT-I": "#ffff8d",
    "BLA-I": "#ffab40",
    "AUD-I": "#18ffff",
    "RSP-C": "#64dd17",
    "SSp-I": "#40c4ff",
    "RSP-I": "#84ffff",
    "ACB-C": "#a7ffeb",
    "LHA-I": "#ff4081",
}
_PFC_SUBTYPE_COLORS = {
    "L2/3_IT_1": "#ffd600", "L2/3_IT_2": "#ffff8d",
    "L4/5_IT_1": "#ff6d00", "L4/5_IT_2": "#ffd180",
    "L5_IT_1": "#0091ea", "L5_IT_2": "#80d8ff",
    "L5_PT_1": "#304ffe", "L5_PT_2": "#8c9eff", "L5_NP": "#8976ff",
    "L6_IT_1": "#c51162", "L6_IT_2": "#ff80ab",
    "L6_CT_1": "#f05a9e", "L6_CT_2": "#d75ff6",
}
_ALLEN_MESH_URL = (
    "https://download.alleninstitute.org/informatics-archive/current-release/"
    "mouse_ccf/annotation/ccf_2017/structure_meshes/"
)
_ALLEN_ATLAS_REGIONS = (
    ("MOs", 993, "fede68a456c4c93f945dd91ce7fd838bf7524821c92353959e4e82c9186e9aff"),
    ("PL", 972, "80bb1ff4ab869fcfa6ad3bcc7953cb7477201266050bde8697ae7a1a04261eb6"),
    ("ORBm", 731, "6866eaecd08bce269aa757fe32ce509a3c22de4a636a1a1f3ebcae0e3f687f37"),
    ("ACAd", 39, "62872f3a6f534655c6df6b8ee978f14a924d06dd79f96ed49f15bc332aa6b688"),
    ("ILA", 44, "c32296df23497f5f04e19d677049467d27ecd16975b0f9907712506658323f13"),
    ("DP", 814, "c0d4a15586c03846359aa8eced38e9496e539efc94430c7e2df4c96de58f12ae"),
    ("ACAv", 48, "abcecd0a68321a59752cd3399a164ab14fc127025f698dbd455afa9d001546a7"),
)
_SPATIAL_COORDINATES = ("ML_new", "DV_new", "AP_new")
_SPHERE_RADIUS = 0.01
_AtlasMesh = tuple[str, np.ndarray, np.ndarray, int]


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


@cache
def _spatial_rasterizers():
    from numba import njit

    return njit(_draw_spatial_spheres), njit(_draw_spatial_atlas_edges)


def _align_spatial_rows(spatial: pd.DataFrame, row_index: np.ndarray) -> pd.DataFrame:
    required = {"row_index", "slice", "X", "Y", *_SPATIAL_COORDINATES}
    missing = required.difference(spatial.columns)
    if missing:
        raise ValueError(f"Spatial data is missing columns: {', '.join(sorted(missing))}.")
    spatial_rows = pd.Index(spatial["row_index"])
    if (
        not pd.api.types.is_integer_dtype(spatial_rows.dtype)
        or spatial_rows.hasnans
        or not spatial_rows.is_unique
    ):
        raise ValueError("Spatial row_index must contain unique integer cell identifiers.")
    positions = spatial_rows.get_indexer(row_index)
    if (positions < 0).any():
        raise ValueError("Spatial data does not include every validation row_index.")
    return spatial.iloc[positions]


def plot_spatial_projection_comparison(
    spatial: pd.DataFrame,
    predictions: PredictionBundle,
    target: str,
    *,
    slice_id: str,
    threshold: float = 0.5,
    atlas_meshes: Sequence[_AtlasMesh] = (),
    wireframe_opacity: float = 0.8,
    output_path: str | Path | None = None,
) -> Figure:
    """Compare measured and predicted positives for a target among validation cells.

    The top panels share a perspective camera in registered atlas coordinates.
    The bottom panels show the same validation cells within the selected slice
    in its X/Y coordinates. Gray dots indicate the remaining cells in that slice.
    Use load_allen_atlas_meshes to add optional CCFv3 wireframes and
    wireframe_opacity to control their opacity.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from PIL import Image

    from .predictions import _normalise

    if predictions.split != "validation":
        raise ValueError("The spatial comparison requires validation predictions.")
    predictions = _normalise(predictions)
    if not 0 <= threshold <= 1:
        raise ValueError("The probability threshold must be in [0, 1].")
    if not 0 <= wireframe_opacity <= 1:
        raise ValueError("Wireframe opacity must be in [0, 1].")
    if target not in predictions.target_names:
        raise ValueError(f"Unknown prediction target: {target}.")
    if target not in _PROJECTION_TARGET_COLORS:
        raise ValueError(f"The Figure 1b palette has no color for {target}.")

    target_index = predictions.target_names.index(target)
    cells = _align_spatial_rows(spatial, predictions.row_index)
    xyz = cells.loc[:, list(_SPATIAL_COORDINATES)].to_numpy(dtype=float)
    in_slice = cells["slice"].eq(slice_id).fillna(False).to_numpy(dtype=bool)
    if not in_slice.any():
        raise ValueError(f"No validation cells belong to slice {slice_id}.")
    xy = cells.loc[in_slice, ["X", "Y"]].to_numpy(dtype=float)
    if not np.isfinite(xyz).all() or not np.isfinite(xy).all():
        raise ValueError(
            "Validation atlas coordinates and selected slice coordinates must be finite."
        )

    measured = predictions.y_true[:, target_index] == 1
    predicted = predictions.y_prob[:, target_index] >= threshold
    color = _PROJECTION_TARGET_COLORS[target]
    rgb = np.rint(np.asarray(mcolors.to_rgb(color)) * 255).astype(np.uint8)
    centers, segments, inverse_depth, focal, ox, oy, size = _prepare_spatial_view(xyz, atlas_meshes)
    draw_spheres, draw_edges = _spatial_rasterizers()
    width, height = size
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained", facecolor="black")
    fig.suptitle(target, color="white", fontsize=16)
    low, high = xy.min(axis=0), xy.max(axis=0)
    pad = max(1.0, 0.0276 * (high - low).max())

    titles = ("Measured positive", f"Predicted positive (p ≥ {threshold:g})")
    for column, (mask, title) in enumerate(zip((measured, predicted), titles, strict=True)):
        atlas_ax, slice_ax = axes[:, column]
        rgba = np.zeros((2 * height, 2 * width, 4), dtype=np.uint8)
        depth = np.full(rgba.shape[:2], np.inf, dtype=np.float32)
        context_color = np.array([56, 56, 56], dtype=np.uint8)
        if (~mask).any():
            draw_spheres(
                rgba, depth, centers[~mask], context_color, _SPHERE_RADIUS / 2, focal, ox, oy
            )
        if mask.any():
            draw_spheres(rgba, depth, centers[mask], rgb, _SPHERE_RADIUS, focal, ox, oy)
        if len(segments):
            wireframe = np.array([128, 134, 136], dtype=np.uint8)
            draw_edges(rgba, depth, segments, inverse_depth, wireframe, wireframe_opacity)
        image = Image.fromarray(rgba).resize(size, Image.Resampling.BOX)
        atlas_ax.imshow(image, interpolation="hanning")
        atlas_ax.set_title(
            f"{title}\n3D · {mask.sum():,} / {len(mask):,} validation cells", color="white"
        )

        positive = mask[in_slice]
        slice_ax.scatter(*xy[~positive].T, s=4, c="#383838", linewidths=0)
        slice_ax.scatter(*xy[positive].T, s=4, c=color, linewidths=0)
        slice_ax.set_xlim(low[0] - pad, high[0] + pad)
        slice_ax.set_ylim(low[1] - pad, high[1] + pad)
        slice_ax.set_aspect("equal")
        slice_ax.set_title(
            f"{slice_id} · {positive.sum():,} / {len(positive):,} validation cells", color="white"
        )
        for ax in (atlas_ax, slice_ax):
            ax.set_facecolor("black")
            ax.set_axis_off()

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=600, facecolor=fig.get_facecolor())
    plt.close(fig)
    return fig


def plot_spatial_projection_overview(
    comparisons: Iterable[tuple[str, Figure, bytes]],
    *,
    slice_id: str,
    threshold: float = 0.5,
) -> Figure:
    """Arrange rendered validation comparisons in the Figure 1J target order.

    Each entry contains a target, its comparison figure and the PNG saved
    from that figure with its original canvas bounds. Reuse the four panels
    without rerendering their cells or repeating their per-target captions.
    """
    from io import BytesIO

    import matplotlib.pyplot as plt
    from PIL import Image

    tiles = {}
    for target, comparison, png in comparisons:
        if target in tiles or target not in _PROJECTION_TARGET_COLORS:
            raise ValueError(f"Expected a unique SPIDER-Seq target, got {target!r}.")
        if len(comparison.axes) != 4:
            raise ValueError(f"Expected four comparison panels for {target}.")
        with Image.open(BytesIO(png)) as image:
            width, height = image.size
            panels = []
            for ax in comparison.axes:
                left, bottom, right, top = ax.get_position().extents
                bounds = (
                    round(left * width),
                    round((1 - top) * height),
                    round(right * width),
                    round((1 - bottom) * height),
                )
                panels.append(np.asarray(image.crop(bounds).convert("RGB")))
            tiles[target] = panels

    if not tiles:
        raise ValueError("At least one target is required for the overview.")

    groups = (
        ("Dorsal enriched", "#173b53", ("CP-I", "SSp-I", "AUD-I", "RSP-I", "VIS-I")),
        ("Ventral enriched", "#733e22", ("ACB-I", "BLA-I", "AId-I", "ECT-I", "LHA-I")),
        ("Contralateral", "#434353", ("CP-C", "RSP-C", "ACB-C", "AId-C", "ECT-C")),
    )
    rows = [
        (label, color, tuple(target for target in order if target in tiles))
        for label, color, order in groups
    ]
    rows = [(label, color, order) for label, color, order in rows if order]
    ncols = max(len(order) for _, _, order in rows)
    height = 3.1 * len(rows) + 0.7
    fig = plt.figure(figsize=(0.6 + 3.25 * ncols, height), facecolor="black")
    grid = fig.add_gridspec(
        len(rows), ncols + 1,
        width_ratios=[0.45, *([3.25] * ncols)],
        left=0.018, right=0.989, bottom=0.025, top=1 - 0.78 / height,
        wspace=0.10, hspace=0.14,
    )
    fig.text(
        0.5, 1 - 0.20 / height, "Spatial projection comparison", color="white",
        ha="center", va="top", fontsize=17, weight="bold",
    )
    fig.text(
        0.5, 1 - 0.48 / height,
        f"Left: measured · Right: predicted (p ≥ {threshold:g})  |  Top: 3D · Bottom: {slice_id}",
        color="#dddddd", ha="center", va="top", fontsize=10,
    )

    for row, (label, color, order) in enumerate(rows):
        band = fig.add_subplot(grid[row, 0], facecolor=color)
        band.set(xticks=[], yticks=[])
        for spine in band.spines.values():
            spine.set_visible(False)
        band.text(
            0.5, 0.5, label, color="white", ha="center", va="center",
            rotation=90, fontsize=9, weight="bold",
        )
        for column, target in enumerate(order, start=1):
            tile = grid[row, column].subgridspec(
                3, 2, height_ratios=(0.20, 1.15, 1), wspace=0.035, hspace=0.025,
            )
            heading = fig.add_subplot(tile[0, :])
            heading.text(
                0.5, 0.6, target, color="white", ha="center", va="center",
                fontsize=12, weight="bold",
            )
            heading.set_axis_off()
            for index, panel in enumerate(tiles[target]):
                panel_row, panel_column = divmod(index, 2)
                ax = fig.add_subplot(tile[panel_row + 1, panel_column])
                ax.imshow(panel, interpolation="hanning")
                ax.set_axis_off()

    plt.close(fig)
    return fig


def figure_to_png(figure: Figure, *, dpi: int = 120) -> bytes:
    """Render a figure to a PNG with its original canvas bounds."""
    from io import BytesIO

    from matplotlib import rc_context

    with BytesIO() as buffer, rc_context({"savefig.bbox": None}):
        figure.savefig(buffer, format="png", dpi=dpi, facecolor=figure.get_facecolor())
        return buffer.getvalue()


def plot_pfc_atlas_overview(
    observations: pd.DataFrame,
    *,
    atlas_meshes: Sequence[_AtlasMesh] = (),
    wireframe_opacity: float = 0.8,
) -> Figure:
    """Plot all PFC cells by subtype and barcoded cells by dominant measured target."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from PIL import Image

    if not 0 <= wireframe_opacity <= 1:
        raise ValueError("Wireframe opacity must be in [0, 1].")
    target_colors = _PROJECTION_TARGET_COLORS
    target_order = tuple(target_colors)
    required = {"ABA_PFC", "SubType", "BC_num", *_SPATIAL_COORDINATES, *target_order}
    if missing := required.difference(observations.columns):
        raise ValueError(f"PFC observations are missing columns: {', '.join(sorted(missing))}.")
    cells = observations.loc[observations["ABA_PFC"].eq("PFC")]
    if cells.empty:
        raise ValueError("Expected cells annotated as PFC in ABA_PFC.")
    xyz = cells.loc[:, list(_SPATIAL_COORDINATES)].to_numpy(dtype=float)
    subtypes = cells["SubType"].astype("string").to_numpy(dtype=str, na_value="")
    if missing_colors := set(subtypes).difference(_PFC_SUBTYPE_COLORS):
        raise ValueError(f"Unexpected PFC subtype labels: {sorted(missing_colors)}.")
    barcodes = cells.loc[:, list(target_order)].to_numpy(dtype=float)
    if not np.isfinite(xyz).all() or not np.isfinite(barcodes).all() or (barcodes < 0).any():
        raise ValueError("PFC coordinates and measured barcodes must be finite and barcodes nonnegative.")
    barcoded = (barcodes > 0).any(axis=1)
    if not np.array_equal(barcoded, cells["BC_num"].gt(0).to_numpy(dtype=bool)):
        raise ValueError("BC_num and measured barcode detections disagree.")
    dominant = np.full(len(cells), "", dtype=object)
    # NumPy selects the first maximum in the reference barcode order.
    dominant[barcoded] = np.asarray(target_order)[barcodes[barcoded].argmax(axis=1)]

    centers, edges, inverse_depth, focal, ox, oy, size = _prepare_spatial_view(xyz, atlas_meshes)
    draw_spheres, draw_edges = _spatial_rasterizers()
    width, height = size
    fig, (views, legends) = plt.subplots(
        2, 2, figsize=(12, 7.25), height_ratios=(5.7, 1.3),
        facecolor="black", layout="constrained",
    )
    target_legend_order = sorted(
        target_colors, key=lambda target: (target.rsplit("-", 1)[0], target.endswith("-C"))
    )
    panels = (
        ("Transcriptome", subtypes, _PFC_SUBTYPE_COLORS, tuple(_PFC_SUBTYPE_COLORS),
         "Cortical layer and cell subtype"),
        ("Projectome", dominant, target_colors, target_legend_order,
         "Projection target (I = ipsilateral, C = contralateral)"),
    )
    wireframe = np.full(3, 185, dtype=np.uint8)
    for ax, legend_ax, panel in zip(views, legends, panels, strict=True):
        title, labels, palette, legend_order, legend_title = panel
        rgba = np.zeros((2 * height, 2 * width, 4), dtype=np.uint8)
        depth = np.full(rgba.shape[:2], np.inf, dtype=np.float32)
        for label, color in palette.items():
            mask = labels == label
            if mask.any():
                rgb = np.rint(np.asarray(to_rgb(color)) * 255).astype(np.uint8)
                draw_spheres(rgba, depth, centers[mask], rgb, _SPHERE_RADIUS, focal, ox, oy)
        if len(edges):
            draw_edges(rgba, depth, edges, inverse_depth, wireframe, wireframe_opacity)
        scene = Image.fromarray(rgba).resize(size, Image.Resampling.BOX)
        ax.imshow(scene, interpolation="hanning")
        ax.set_title(title, color="white", fontsize=15)
        ax.set_axis_off()

        handles = [
            Line2D([], [], label=label, color=palette[label], marker="s", linestyle="none", markersize=5)
            for label in legend_order
        ]
        legend_ax.set_axis_off()
        legend = legend_ax.legend(
            handles=handles, title=legend_title, loc="upper center", ncols=4,
            frameon=False, fontsize=14, title_fontsize=14, labelcolor="white",
            handlelength=0.75, handletextpad=0.55, columnspacing=1.6,
        )
        legend.get_title().set_color("white")

    plt.close(fig)
    return fig


def plot_validation_spatial_overview(
    spatial: pd.DataFrame,
    predictions: PredictionBundle,
    *,
    slice_id: str,
    threshold: float = 0.5,
    atlas_meshes: Sequence[_AtlasMesh] = (),
    wireframe_opacity: float = 0.8,
    targets: Sequence[str] | None = None,
    plot_individual: bool = False,
) -> tuple[Figure, dict[str, bytes]]:
    """Return a grouped validation figure and optionally the standalone target PNGs.

    By default all prediction targets appear in the overview and the mapping
    of standalone PNGs is empty. Each target is rendered once.
    """
    selected_targets = predictions.target_names if targets is None else tuple(targets)
    individual = {}

    def comparisons():
        for target in selected_targets:
            comparison = plot_spatial_projection_comparison(
                spatial,
                predictions,
                target,
                slice_id=slice_id,
                threshold=threshold,
                atlas_meshes=atlas_meshes,
                wireframe_opacity=wireframe_opacity,
            )
            png = figure_to_png(comparison)
            if plot_individual:
                individual[target] = png
            yield target, comparison, png

    overview = plot_spatial_projection_overview(
        comparisons(), slice_id=slice_id, threshold=threshold
    )
    return overview, individual
