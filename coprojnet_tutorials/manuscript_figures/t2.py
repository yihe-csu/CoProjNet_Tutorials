"""Molecular, spatial and target-query comparison plots for Tutorial 2."""
from pathlib import Path
import hashlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .runtime import export

INPUT_SHA256 = {'e01_fold_seed_average.csv': 'a74ab4c9140561b73b2de214e99618c6a51dc4936eb2af80e1218cf70f57d325', 'e01_overall_summary.csv': '1f23c7c1f2a893c57aeda08e470c27e738e975b6fdf8ac0c4a489437256b189d', 'e01_paired_summary.csv': '6d2d0bd4bce8af27d333922b853b7c12819cc978cc936b6db303f928d38b848c', 'e03_target_seed_metrics.csv': 'b1b3109d1e39191a327b0bbf226fe294182c55e36e73ac0df9d40f7ed69e272e', 'e03_slice_seed_metrics.csv': 'c493a787994dcf0babff79b14ffcc656182bd9983ffb754a76fc4cd2f67cac8e', 'slice_roles.csv': '173b3883f1fa742d5b04d12d6ddb59bf3e1148332976f55a80f52b31b76575dc', 'target_schema.csv': '8cf7de25ae14ead7b97be1cfb010153ebc338f1ec7cfd44ddec25c13086ddc88'}

mm = 25.4
ink = "#202830"

STYLE = {
    "font.family": "Arial",
    "font.size": 6,
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.edgecolor": ink,
    "axes.labelsize": 6,
    "axes.labelpad": 3,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "xtick.color": ink,
    "ytick.color": ink,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.2,
    "ytick.major.pad": 2.2,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": None,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def add_axis(fig, box, rect):
    """Convert a panel-relative axis rectangle to figure coordinates."""
    left, bottom, width, height = box
    x, y, w, h = rect
    return fig.add_axes((left + x * width, bottom + y * height, w * width, h * height))


def panel_text(fig, box, x, y, label, **kwargs):
    left, bottom, width, height = box
    return fig.text(left + x * width, bottom + y * height, label, **kwargs)


def heading(fig, box, title):
    w = box[2] * fig.get_figwidth() * mm
    h = box[3] * fig.get_figheight() * mm
    panel_text(fig, box, 5 / w, 1 - 2.2 / h, title, va="top", size=7, weight="bold")


def signed(value):
    return f"{value:+.2f}".replace("-", "−")



def draw_inputs(fig, box, scores):
    """Input-modality ablation: Nature-style high-contrast palette."""

    # ---------- palette ----------
    blue_main   = "#2F5D8A"   # Full
    green_gene  = "#2E7D5B"   # Gene-only
    red_spatial = "#B2473E"   # Spatial-only
    gold_accent = "#C6922B"   # Delta / accent

    ink_local   = "#202830"
    muted_local = "#5F6F7F"
    connector_local = "#B7C1CB"
    rule_local  = "#D8E0E8"

    heading(fig, box, "Input modality ablation")

    ax = add_axis(fig, box, (0.345, 0.25, 0.445, 0.59))

    values = scores["E01"][["Full", "Gene-only", "Spatial-only"]].sort_index()

    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("E01 includes non-finite fold scores")

    means = values.mean(axis=0)
    stds = values.std(axis=0, ddof=1)
    full_mean = means["Full"]

    specs = [
        ("Full",         2.0, blue_main),
        ("Gene-only",    1.0, green_gene),
        ("Spatial-only", 0.0, red_spatial),
    ]

    # automatic limits
    left = min((means - stds).min(), values.min().min())
    right = max((means + stds).max(), values.max().max())
    margin = max((right - left) * 0.08, 0.9)

    ax.set_xlim(left - margin, right + margin)
    ax.set_ylim(-0.42, 2.46)

    # light vertical grid
    ax.grid(axis="x", color=rule_local, lw=0.45, alpha=0.55)
    ax.set_axisbelow(True)

    # shared Full-model reference line
    ax.axvline(
        full_mean,
        color=blue_main,
        linewidth=0.95,
        linestyle=(0, (3, 2)),
        alpha=0.45,
        zorder=0
    )

    # deterministic y offsets for the 5 folds
    offsets = np.array([-0.11, -0.055, 0.0, 0.055, 0.11])

    for label, y, color in specs:
        vals = values[label].to_numpy()
        mu = vals.mean()
        sd = vals.std(ddof=1)

        # fold-level dots
        ax.scatter(
            vals,
            y - 0.08 + offsets,
            s=11,
            facecolor="white",
            edgecolor=color,
            linewidth=0.7,
            alpha=0.95,
            zorder=2
        )

        # mean ± SD
        ax.errorbar(
            mu,
            y + 0.17,
            xerr=sd,
            fmt="D",
            markersize=5.1,
            color=color,
            ecolor=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.65,
            elinewidth=1.2,
            capsize=2.6,
            capthick=1.0,
            zorder=4
        )

        # left-side model label
        ax.text(
            -0.07, y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right", va="center",
            fontsize=5.9,
            color=ink_local,
            clip_on=False
        )

        # mean label near diamond
        ax.annotate(
            f"{mu:.2f}",
            (mu, y + 0.17),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.1,
            color=color
        )

        # right-side gain vs full
        if label == "Full":
            gain_text = "reference"
            gain_color = muted_local
            gain_weight = "normal"
        else:
            delta = values["Full"] - values[label]
            gain_text = f"{signed(delta.mean())} pp"
            gain_color = gold_accent
            gain_weight = "bold"

        ax.text(
            1.01, y,
            gain_text,
            transform=ax.get_yaxis_transform(),
            ha="left", va="center",
            fontsize=5.8,
            color=gain_color,
            fontweight=gain_weight,
            clip_on=False
        )

    ax.text(
        1.01, 2.38,
        "Full − arm",
        transform=ax.get_yaxis_transform(),
        ha="left", va="center",
        fontsize=5.0,
        color=muted_local,
        clip_on=False
    )

    # axes styling
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    ax.set_xlabel("Macro-AUPRC (%)", fontsize=5.8, labelpad=3)
    ax.set_yticks([])

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    ax.spines["bottom"].set_color(rule_local)
    ax.spines["bottom"].set_linewidth(0.6)

    ax.tick_params(
        axis="x",
        labelsize=5.2,
        length=2.1,
        width=0.6,
        pad=2,
        colors=ink_local
    )

    panel_text(
        fig, box, 0.05, 0.075,
        "Dots: 5 folds (seed-averaged); diamonds: mean ± SD.",
        size=5.0,
        color=muted_local
    )

    return ax


def draw_targets(fig, box, target_pairs, target_delta):
    """
    Target-wise query conditioning gains.

    Bar:
        Mean paired Δ pooled OOF AP across 3 seeds.

    Open circles:
        Individual paired seed-level ΔAP values.

    Blue = positive mean gain.
    Red  = negative mean gain.
    """

    # ── 1. Nature-style palette ─────────────────────────
    blue = "#2F5D8A"
    red = "#B2473E"
    ink = "#202830"
    muted = "#637386"
    rule = "#D8E0E8"

    heading(fig, box, "Query gains by target")

    # ── 2. Read the paired seed-level effects ───────────
    # Each entry is already in percentage points.
    # Rows: 15 targets
    # Columns: training seeds 42, 43, 44

    seeds = [42, 43, 44]
    pairs = target_pairs.loc[:, seeds].copy()

    if (
        pairs.shape != (15, 3)
        or not np.isfinite(
            pairs.to_numpy(dtype=float)
        ).all()
    ):
        raise ValueError(
            "Expected 15 targets × 3 finite seed deltas"
        )

    # Compute target-wise means and verify the
    # previously published E03 summary.
    mean = pairs.mean(axis=1)

    np.testing.assert_allclose(
        mean.loc[target_delta.index],
        target_delta,
        atol=1e-10,
        rtol=1e-10
    )

    # Descending signed effects.
    ranked = mean.sort_values(
        ascending=False,
        kind="stable"
    )
    pairs = pairs.loc[ranked.index]

    n_targets = len(ranked)
    n_positive = int((ranked > 0).sum())

    # ── 3. Summary annotation ────────────────────────────
    panel_text(
        fig, box,
        0.085, 0.855,
        f"{n_positive}/{n_targets} targets improved",
        ha="left",
        va="center",
        fontsize=5.9,
        fontweight="bold",
        color=blue
    )

    # ── 4. Main axis ─────────────────────────────────────
    ax = add_axis(
        fig, box,
        (0.260, 0.195, 0.715, 0.600)
    )

    y = np.arange(n_targets)
    seed_values = pairs.to_numpy(dtype=float)

    # Use all seed values and means to determine
    # a safe x-axis range.
    data_min = min(
        float(np.min(seed_values)),
        float(ranked.min()),
        0.0
    )
    data_max = max(
        float(np.max(seed_values)),
        float(ranked.max()),
        0.0
    )

    data_span = max(data_max - data_min, 0.6)
    margin = max(0.19 * data_span, 0.32)

    ax.set_xlim(
        data_min - margin,
        data_max + margin
    )
    ax.set_ylim(
        n_targets - 0.57,
        -0.57
    )

    # Zero-effect reference.
    ax.axvline(
        0,
        color="#4A5560",
        lw=0.9,
        zorder=1
    )

    # ── 5. Bars and individual training seeds ───────────
    seed_y_offsets = [-0.15, 0.0, 0.15]

    for i, (target, delta_mean) in enumerate(
        ranked.items()
    ):
        color = blue if delta_mean >= 0 else red

        # Main bar: mean ΔAP across three seeds.
        ax.barh(
            i,
            delta_mean,
            height=0.57,
            align="center",
            color=color,
            edgecolor="none",
            zorder=2
        )

        # Three open circles: individual seeds.
        for offset, seed in zip(
            seed_y_offsets, seeds
        ):
            value = float(pairs.loc[target, seed])

            ax.scatter(
                value,
                i + offset,
                s=5,
                marker="o",
                facecolor="white",
                edgecolor=ink,
                linewidths=0.4,
                zorder=4
            )

        # Exact numerical labels for:
        # 1. The largest positive effect
        # 2. Every negative mean effect
        if i == 0 or delta_mean < 0:
            label = f"{delta_mean:+.2f}".replace(
                "-", "−"
            )

            ax.annotate(
                label,
                xy=(delta_mean, i),
                xytext=(
                    4 if delta_mean >= 0 else -2,
                    5.5 if delta_mean >= 0 else 0
                ),
                textcoords="offset points",
                ha=(
                    "left"
                    if delta_mean >= 0
                    else "right"
                ),
                va="center",
                fontsize=5.4,
                fontweight="bold",
                color=color,
                annotation_clip=False,
                zorder=5
            )

    # ── 6. Target labels ─────────────────────────────────
    ax.set_yticks(
        y,
        labels=ranked.index
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=2.6,
        labelsize=5.7
    )

    # Highlight targets with negative mean effects.
    for label, target in zip(
        ax.get_yticklabels(),
        ranked.index
    ):
        if ranked[target] < 0:
            label.set_color(red)
            label.set_fontweight("bold")

    # ── 7. X-axis ────────────────────────────────────────
    ax.xaxis.set_major_locator(
        mpl.ticker.MaxNLocator(
            nbins=4,
            steps=[1, 2, 2.5, 5, 10]
        )
    )

    ax.xaxis.set_major_formatter(
        mpl.ticker.FuncFormatter(
            lambda value, pos: f"{value:g}"
        )
    )

    ax.set_xlabel(
        "Δ pooled OOF AUPRC (pp)",
        fontsize=5.9,
        labelpad=3
    )

    ax.tick_params(
        axis="x",
        labelsize=5.2,
        length=2,
        width=0.6,
        pad=2,
        colors=ink
    )

    # ── 8. Minimal scientific styling ───────────────────
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    ax.spines["bottom"].set_linewidth(0.65)
    ax.spines["bottom"].set_color(rule)

    ax.set_facecolor("white")

    return ax


def draw_sections(fig, box, sections):
    """
    Section-wise query gains along the ordered PFC axis.

    Each point:
        Mean paired Macro-AUPRC gain across 3 seeds
        for one held-out section.

    X:
        One-based rank in increasing AP_new order.

    Blue circles:
        Positive gains.

    Red downward triangles:
        Negative gains.
    """

    # ── 1. Nature-style high-contrast palette ───────────
    blue = "#2F5D8A"
    red = "#B2473E"
    ink = "#202830"
    muted = "#637386"
    grid = "#DFE5EA"

    heading(fig, box, "Query gains across PFC sections")

    # ── 2. Validate the frozen section metadata ─────────
    data = sections[
        ["ap_rank", "slice", "delta"]
    ].copy()

    data["ap_rank"] = pd.to_numeric(
        data["ap_rank"], errors="raise"
    )
    data["delta"] = pd.to_numeric(
        data["delta"], errors="raise"
    )

    data = (
        data.sort_values("ap_rank", kind="stable")
        .reset_index(drop=True)
    )

    if (
        len(data) != 36
        or not np.array_equal(
            data["ap_rank"].to_numpy(),
            np.arange(36)
        )
        or data["slice"].nunique() != 36
        or not np.isfinite(data["delta"]).all()
    ):
        raise ValueError(
            "Expected 36 uniquely ranked sections "
            "with finite paired gains."
        )

    # Protect the established AP ordering.
    if (
        data.loc[0, "slice"] != "IT_slice_36"
        or data.loc[35, "slice"] != "IT_slice_01"
    ):
        raise ValueError(
            "Section endpoints differ from frozen "
            "AP_new-based metadata."
        )

    x = data["ap_rank"].to_numpy(dtype=float) + 1
    y = data["delta"].to_numpy(dtype=float)

    positive = y > 0
    negative = y < 0
    unchanged = y == 0

    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    n_zero = int(unchanged.sum())

    # ── 3. Summary annotations ───────────────────────────
    panel_text(
        fig, box,
        0.17, 0.865,
        f"{n_positive}/36 improved",
        ha="left",
        va="center",
        size=5.9,
        weight="bold",
        color=blue
    )

    if n_zero == 0:
        decline_text = f"{n_negative} decreased"
    else:
        decline_text = (
            f"{n_negative} decreased · "
            f"{n_zero} unchanged"
        )

    panel_text(
        fig, box,
        0.96, 0.865,
        decline_text,
        ha="right",
        va="center",
        size=5.7,
        weight="bold",
        color=red if n_negative else muted
    )

    # ── 4. Main axis ─────────────────────────────────────
    ax = add_axis(
        fig, box,
        (0.17, 0.265, 0.79, 0.535)
    )

    # Dynamic Y limits, with zero always included.
    data_min = min(float(y.min()), 0.0)
    data_max = max(float(y.max()), 0.0)

    span = max(data_max - data_min, 0.2)
    pad = max(span * 0.12, 0.09)

    ax.set_xlim(0.45, 36.55)
    ax.set_ylim(
        data_min - pad,
        data_max + pad
    )

    # Subtle horizontal guides.
    ax.set_axisbelow(True)
    ax.yaxis.grid(
        True,
        color=grid,
        linewidth=0.45,
        alpha=0.75
    )

    # Zero-effect reference.
    ax.axhline(
        0,
        color=muted,
        linewidth=0.90,
        zorder=2
    )

    # ── 5. Signed stems ──────────────────────────────────
    colors = np.where(
        positive,
        blue,
        np.where(negative, red, muted)
    )

    ax.vlines(
        x,
        0,
        y,
        colors=colors,
        linewidth=0.70,
        alpha=0.67,
        zorder=3
    )

    # Positive sections: blue filled circles.
    if positive.any():
        ax.scatter(
            x[positive],
            y[positive],
            s=16,
            marker="o",
            color=blue,
            edgecolors="white",
            linewidths=0.35,
            zorder=4
        )

    # Negative sections: red downward triangles.
    if negative.any():
        ax.scatter(
            x[negative],
            y[negative],
            s=23,
            marker="v",
            color=red,
            edgecolors="white",
            linewidths=0.35,
            zorder=5
        )

    # Exactly zero: neutral open circles.
    if unchanged.any():
        ax.scatter(
            x[unchanged],
            y[unchanged],
            s=16,
            marker="o",
            facecolors="white",
            edgecolors=muted,
            linewidths=0.7,
            zorder=5
        )

    # ── 6. Axes and labels ───────────────────────────────
    ax.set_xticks(
        [1, 6, 12, 18, 24, 30, 36]
    )

    ax.set_xlabel(
        "PFC section rank (increasing AP_new)",
        fontsize=5.7,
        labelpad=3
    )

    ax.set_ylabel(
        "Δ Macro-AUPRC (pp)",
        fontsize=5.8,
        labelpad=3
    )

    ax.yaxis.set_major_locator(
        mpl.ticker.MaxNLocator(nbins=5)
    )

    ax.tick_params(
        axis="both",
        labelsize=5.2,
        length=2.1,
        width=0.6,
        pad=2,
        colors=ink
    )

    # ── 7. Minimal journal-style spines ─────────────────
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    ax.spines["bottom"].set_color(grid)
    ax.spines["bottom"].set_linewidth(0.65)

    # ── 8. Explicit section-order endpoints ─────────────
    panel_text(
        fig, box,
        0.17, 0.070,
        "Rank 1: IT_slice_36",
        ha="left",
        size=5.0,
        color=muted
    )

    panel_text(
        fig, box,
        0.96, 0.070,
        "Rank 36: IT_slice_01",
        ha="right",
        size=5.0,
        color=muted
    )

    return ax

def _load(data_dir):
    """Reconstruct the original plotting globals from small, pinned CSV files."""
    folder = Path(data_dir) / "manuscript_figures" / "t2"
    tables = {}
    for name, expected in INPUT_SHA256.items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen Figure 3 input hash mismatch: {name}")
        tables[name] = pd.read_csv(path)

    folds = tables["e01_fold_seed_average.csv"]
    values = 100 * folds.pivot(index="fold_id", columns="model", values="macro_auprc")
    if list(values.index) != list(range(5)) or set(values.columns) != {"Full", "Gene-only", "Spatial-only"}:
        raise ValueError("Expected all five E01 folds and all three input arms")
    if not np.isfinite(values).all().all():
        raise ValueError("Non-finite E01 scores")
    published = tables["e01_overall_summary.csv"].set_index("model")
    np.testing.assert_allclose(values.mean(), 100 * published.loc[values.columns, "macro_auprc_mean"])
    gains = values[["Gene-only", "Spatial-only"]].rsub(values["Full"], axis=0)
    paired = tables["e01_paired_summary.csv"].query("model == 'Full'").set_index("reference_model")
    np.testing.assert_allclose(gains.mean(), 100 * paired.loc[gains.columns, "delta_macro_auprc_mean"])

    dynamic, static = "Cell-conditioned Target Query", "Static Target Query"
    seed_ap = tables["e03_target_seed_metrics.csv"].pivot(
        index=["target_name", "seed"], columns="model", values="auprc"
    )
    target_pairs = (100 * (seed_ap[dynamic] - seed_ap[static])).unstack("seed")
    expected_targets = set(tables["target_schema.csv"]["target_name"])
    if set(target_pairs.index) != expected_targets or set(target_pairs.columns) != {42, 43, 44}:
        raise ValueError("Target names or training seeds differ from the frozen schema")
    target_delta = target_pairs.mean(axis=1, skipna=False)
    if len(target_delta) != 15 or not np.isfinite(target_pairs).all().all():
        raise ValueError("Expected 15 targets and all three finite seed effects")
    if target_delta.gt(0).sum() != 13 or set(target_delta[target_delta.lt(0)].index) != {"AUD-I", "ECT-C"}:
        raise ValueError("Frozen target effect signs differ")

    roles = tables["slice_roles.csv"].query("split == 'test'")
    seed_section = tables["e03_slice_seed_metrics.csv"].pivot(
        index=["slice", "fold_id", "seed"], columns="model", values="macro_auprc"
    )
    section_pairs = (100 * (seed_section[dynamic] - seed_section[static])).unstack("seed")
    if set(section_pairs.columns) != {42, 43, 44} or section_pairs.shape != (36, 3):
        raise ValueError("Expected 36 sections with all three paired seeds")
    sections = roles.merge(section_pairs.mean(axis=1, skipna=False).rename("delta"),
                           on=["slice", "fold_id"], how="left", validate="one_to_one").sort_values("ap")
    if (len(sections) != 36 or sections["ap"].nunique() != 36
            or not np.isfinite(sections[["ap", "delta"]]).all().all()
            or sections["delta"].gt(0).sum() != 32
            or sections["ap_rank"].tolist() != list(range(36))):
        raise ValueError("Section metadata or paired effect signs differ from the manuscript")
    return {"E01": values}, target_pairs, target_delta, sections


def _plot(data_dir,output_dir,kind):
    scores,target_pairs,target_delta,sections=_load(data_dir)
    settings={
        'inputs':('t2_fig3a_input_modality',draw_inputs,64,45,(scores,)),
        'targets':('t2_fig3d_target_query_gains',draw_targets,56,58,(target_pairs,target_delta)),
        'sections':('t2_fig3e_section_query_gains',draw_sections,78,58,(sections,)),
    }
    name,draw,width,height,args=settings[kind]
    with mpl.rc_context(STYLE):
        fig=plt.figure(figsize=(width/mm,height/mm))
        try:
            draw(fig,(0,0,1,1),*args)
            return Path(export(fig,Path(output_dir),name))
        finally:
            plt.close(fig)

def plot_input_contributions(data_dir,output_dir):
    """Compare molecular and spatial input contributions."""
    return _plot(data_dir,output_dir,'inputs')

def plot_target_query_gains(data_dir,output_dir):
    """Show paired query-conditioning effects across projection targets."""
    return _plot(data_dir,output_dir,'targets')

def plot_section_query_gains(data_dir,output_dir):
    """Show paired query-conditioning effects across PFC sections."""
    return _plot(data_dir,output_dir,'sections')



def summarize_paired_gains(fold_seed, reference="Full", comparators=("Gene-only", "Spatial-only", "Static")):
    """Summarize paired Macro-AUPRC gains (pp) using seed-averaged folds as the primary unit."""
    paired_fs = fold_seed.pivot(index=["fold", "seed"], columns="method", values="macro_ap") * 100.0
    paired_fold = paired_fs.groupby("fold").mean()
    rows = []
    for arm in comparators:
        fold_diff = paired_fold[reference] - paired_fold[arm]
        fs_diff = paired_fs[reference] - paired_fs[arm]
        rows.append(
            {
                "comparison": f"{reference} - {arm}",
                "mean_delta_pp": round(float(fold_diff.mean()), 2),
                "fold_sd_pp": round(float(fold_diff.std(ddof=1)), 2),
                "min_fold_pp": round(float(fold_diff.min()), 2),
                "max_fold_pp": round(float(fold_diff.max()), 2),
                "positive_folds": f"{int((fold_diff > 0).sum())}/{len(fold_diff)}",
                "positive_fold_seeds": f"{int((fs_diff > 0).sum())}/{len(fs_diff)}",
            }
        )
    return pd.DataFrame(rows).set_index("comparison")


def format_optional_training_summary(fit_record, arm, fold, seed):
    """Return a concise, reader-facing summary of an optional Tutorial 2 training run."""
    return pd.DataFrame(
        [
            {
                "model": str(arm),
                "fold": int(fold),
                "seed": int(seed),
                "best_epoch": int(fit_record["best_epoch"]),
                "validation_macro_auprc": round(float(fit_record["validation_macro_ap"]), 4),
                "trainable_parameters": int(fit_record["parameter_count"]),
                "device": str(fit_record["device"]),
                "elapsed_min": round(float(fit_record["elapsed_seconds"]) / 60.0, 1),
            }
        ]
    ).set_index("model")
