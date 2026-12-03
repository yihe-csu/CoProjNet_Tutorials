"""Compare saved predictions on an explicit split and write tables and figures."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import evaluate_multilabel
from .predictions import PredictionBundle, load_predictions

MAIN_METRICS = (
    "macro_auroc",
    "macro_auprc",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "ranking_loss",
)
SUPPLEMENTARY_METRICS = ("sample_jaccard", "hamming_loss", "coverage", "one_error")
_PERCENT_METRICS = frozenset(MAIN_METRICS[:-1] + ("sample_jaccard",))
_METRIC_LABELS = {
    "macro_auroc": "Macro-AUROC (%) ↑",
    "macro_auprc": "Macro-AUPRC (%) ↑",
    "micro_precision": "Micro-Precision (%) ↑",
    "micro_recall": "Micro-Recall (%) ↑",
    "micro_f1": "Micro-F1 (%) ↑",
    "ranking_loss": "Ranking Loss ↓",
    "sample_jaccard": "Sample Jaccard (%) ↑",
    "hamming_loss": "Hamming Loss ↓",
    "coverage": "Coverage ↓",
    "one_error": "One Error ↓",
}


def _report_table(overall: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Convert only presentation units; raw metric output stays unchanged."""
    table = overall.loc[:, ["model", *metrics]].copy()
    for metric in metrics:
        if metric in _PERCENT_METRICS:
            table[metric] = table[metric] * 100
    return table.rename(columns={"model": "Method", **_METRIC_LABELS})


@dataclass(frozen=True)
class BenchmarkResult:
    """Raw metric tables and the paths of the generated report files."""

    overall: pd.DataFrame
    per_target: pd.DataFrame
    output_dir: Path
    figure_paths: tuple[Path, ...]

    @property
    def main_table(self) -> pd.DataFrame:
        """Return the six core metrics in manuscript display units."""
        return _report_table(self.overall, MAIN_METRICS)

    @property
    def supplementary_table(self) -> pd.DataFrame:
        """Four supplementary metrics in display units."""
        return _report_table(self.overall, SUPPLEMENTARY_METRICS)


def _align(reference: PredictionBundle, other: PredictionBundle) -> PredictionBundle:
    """Reorder the other bundle to the reference's cell and target identities."""
    if reference.dataset_id != other.dataset_id:
        raise ValueError("models refer to different dataset_id values")
    if set(reference.target_names) != set(other.target_names):
        raise ValueError("models have different Target sets")
    if set(reference.row_index.tolist()) != set(other.row_index.tolist()):
        raise ValueError("models have different evaluation samples")
    row_lookup = {int(value): index for index, value in enumerate(other.row_index)}
    rows = [row_lookup[int(value)] for value in reference.row_index]
    columns = [other.target_names.index(name) for name in reference.target_names]
    indices = np.ix_(rows, columns)
    truth = other.y_true[indices]
    probabilities = other.y_prob[indices]
    if not np.array_equal(reference.y_true, truth):
        raise ValueError("models have different true labels after alignment")
    return replace(
        other,
        y_true=truth,
        y_prob=probabilities,
        row_index=reference.row_index.copy(),
        target_names=reference.target_names,
    )


def _json_ready(value):
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(_json_ready(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def run_benchmark(
    prediction_files: Mapping[str, str | Path],
    output_dir: str | Path,
    *,
    threshold: float | Sequence[float] = 0.5,
    history_files: Mapping[str, str | Path] | None = None,
    make_plots: bool = True,
    expected_split: str = "validation",
) -> BenchmarkResult:
    """Evaluate saved predictions for the requested split; default validation.

    Mapping keys are caller-chosen case labels, so two runs of the same model
    can be compared without name collisions. Threshold vectors follow the
    first prediction file's target_names. No threshold optimization occurs.
    Existing report/figure directories are reused. Figures are 600 dpi PNGs;
    unrelated files (including historical PDFs) are not deleted.
    """
    if expected_split not in {"validation", "test"}:
        raise ValueError("expected_split must be validation or test")
    if not prediction_files:
        raise ValueError("provide at least one prediction file")
    labels = [str(label) for label in prediction_files]
    if not all(labels) or len(set(labels)) != len(labels):
        raise ValueError("case labels must be nonempty and unique")
    bundles = {}
    evaluations = {}
    reference = None
    for label, path in zip(labels, prediction_files.values()):
        bundle = load_predictions(path, expected_split=expected_split)
        if reference is None:
            reference = bundle
        bundle = _align(reference, bundle)
        bundles[label] = bundle
        evaluations[label] = evaluate_multilabel(
            bundle.y_true, bundle.y_prob, bundle.target_names, threshold
        )

    histories = {}
    for label, path in (history_files or {}).items():
        if label not in bundles:
            raise ValueError(f"history case is not in prediction_files: {label}")
        history = pd.read_csv(path)
        required = {"epoch", "train_loss", "validation_loss", "validation_macro_auprc"}
        if not required.issubset(history.columns):
            raise ValueError("history file is missing training-curve columns")
        histories[label] = history

    overall_rows = []
    target_tables = []
    for label, bundle in bundles.items():
        metadata = dict(
            model=label,
            model_name=bundle.model_name,
            run_id=bundle.run_id,
            dataset_id=bundle.dataset_id,
            split=bundle.split,
        )
        overall_rows.append({**metadata, **evaluations[label].overall})
        table = evaluations[label].per_target.copy()
        for column, value in reversed(list(metadata.items())):
            table.insert(0, column, value)
        table["prevalence"] = table["n_positive"] / table["n_samples"]
        target_tables.append(table)
    overall = pd.DataFrame(overall_rows)
    per_target = pd.concat(target_tables, ignore_index=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(output_dir / "model_summary.csv", index=False)
    _report_table(overall, MAIN_METRICS).to_csv(output_dir / "main_metrics.csv", index=False)
    _report_table(overall, SUPPLEMENTARY_METRICS).to_csv(
        output_dir / "supplementary_metrics.csv", index=False
    )
    per_target.to_csv(output_dir / "per_target_metrics.csv", index=False)
    _write_json(
        output_dir / "overall_metrics.json",
        {name: evaluation.overall for name, evaluation in evaluations.items()},
    )
    _write_json(
        output_dir / "benchmark_config.json",
        {
            "scope": expected_split + "_only",
            "prediction_schema_version": 1,
            "metric_schema_version": 2,
            "main_metrics": list(MAIN_METRICS),
            "supplementary_metrics": list(SUPPLEMENTARY_METRICS),
            "raw_units": "proportions except coverage (ranking depth)",
            "presentation_percent_metrics": sorted(_PERCENT_METRICS),
            "classification_average": "micro (pooled positive cell-Target TP/FP/FN)",
            "binary_prediction_rule": "probability >= supplied Target threshold; zero_division=0",
            "ranking_policy": {
                "ranking_loss_eligible": "cells with both positive and negative true Targets",
                "ranking_loss_ties": "positive score <= negative score counts as error",
                "coverage_one_error_eligible": "cells with at least one positive true Target",
                "coverage_index_base": 1,
                "coverage_ties": "maximal tied rank; all scores >= lowest positive score included",
                "one_error_ties": "fraction of negative Targets among exact tied highest scores",
                "all_positive": "excluded from RL; coverage=n_targets; one_error=0",
                "no_eligible_samples": "NaN in raw CSV / null in JSON",
                "denominators": "per-model valid/excluded sample counts in overall metrics",
            },
            "prediction_files": {str(label): str(path) for label, path in prediction_files.items()},
            "history_files": {
                str(label): str(path) for label, path in (history_files or {}).items()
            },
            "dataset_id": reference.dataset_id,
            "n_samples": len(reference.row_index),
            "target_order": list(reference.target_names),
            "thresholds": next(iter(evaluations.values())).per_target["threshold"].tolist(),
            "auprc_definition": "sklearn average_precision_score (AP)",
            "single_class_policy": "AUROC/AP are NaN and excluded from macro averages",
            "jaccard_empty_union_policy": "empty union contributes 0",
            "alignment": (
                "same dataset, sample identities, targets and truth; aligned to first file"
            ),
            "threshold_selection": "none; supplied thresholds only",
        },
    )
    figures = ()
    if make_plots:
        from .plot import plot_benchmark_report

        figures = plot_benchmark_report(
            bundles, overall, per_target, histories, output_dir / "figures"
        )
    return BenchmarkResult(overall, per_target, output_dir, figures)


__all__ = ["BenchmarkResult", "run_benchmark"]
