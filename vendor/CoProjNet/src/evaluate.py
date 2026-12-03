"""Compute multilabel metrics in the units stored in benchmark output.

Classification metrics share the supplied thresholds. Ranking metrics use the
continuous probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    average_precision_score,
    hamming_loss,
    label_ranking_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate and per-target metrics for the supplied samples."""

    overall: dict[str, float | int]
    per_target: pd.DataFrame


def _validated_inputs(
    y_true: ArrayLike,
    y_score: ArrayLike,
    target_names: Sequence[str],
) -> tuple[NDArray[np.uint8], NDArray[np.float64], tuple[str, ...]]:
    truth = np.asarray(y_true)
    score = np.asarray(y_score, dtype=np.float64)
    if truth.ndim != 2 or score.ndim != 2 or truth.shape != score.shape:
        raise ValueError("y_true and y_score must be rank-two arrays with equal shape")
    if truth.shape[0] == 0 or truth.shape[1] == 0:
        raise ValueError("metric arrays must be nonempty")
    if not np.issubdtype(truth.dtype, np.number) or not np.isfinite(truth).all():
        raise ValueError("y_true must be finite numeric binary values")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if not np.isfinite(score).all() or np.any((score < 0.0) | (score > 1.0)):
        raise ValueError("y_score must contain finite probabilities in [0, 1]")
    names = tuple(str(name) for name in target_names)
    if len(names) != truth.shape[1] or len(set(names)) != len(names):
        raise ValueError("target_names must be unique and match the target columns")
    return truth.astype(np.uint8, copy=False), score, names


def _resolve_thresholds(
    threshold: float | ArrayLike,
    num_targets: int,
) -> NDArray[np.float64]:
    if isinstance(threshold, Real) and not isinstance(threshold, bool):
        thresholds = np.full(num_targets, float(threshold), dtype=np.float64)
    else:
        try:
            thresholds = np.asarray(threshold, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold must be a scalar or target-length vector") from exc
        if thresholds.ndim != 1 or thresholds.shape[0] != num_targets:
            raise ValueError("threshold vector length must equal the number of targets")
    if not np.isfinite(thresholds).all() or np.any((thresholds < 0.0) | (thresholds > 1.0)):
        raise ValueError("threshold values must be finite and lie in [0, 1]")
    return thresholds


def _ranking_metrics_for_target(
    truth: NDArray[np.uint8],
    score: NDArray[np.float64],
) -> tuple[float, float, str]:
    if np.unique(truth).size < 2:
        return float("nan"), float("nan"), "single_class"
    return (
        float(roc_auc_score(truth, score)),
        float(average_precision_score(truth, score)),
        "ok",
    )


def _mean_valid_scores(scores: NDArray[np.float64]) -> float:
    return float(np.nanmean(scores)) if np.isfinite(scores).any() else float("nan")


def macro_auprc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Mean per-target AUPRC, excluding targets with one true class."""

    truth = np.asarray(y_true)
    score = np.asarray(y_score, dtype=np.float64)
    width = truth.shape[1] if truth.ndim == 2 else 0
    synthetic_names = tuple(str(index) for index in range(width))
    truth, score, _ = _validated_inputs(truth, score, synthetic_names)
    values = [
        (
            float(average_precision_score(truth[:, index], score[:, index]))
            if np.unique(truth[:, index]).size >= 2
            else float("nan")
        )
        for index in range(truth.shape[1])
    ]
    # Checkpoint selection needs AP alone. Full evaluation also computes AUROC.
    return _mean_valid_scores(np.asarray(values, dtype=np.float64))


def _cell_ranking_metrics(
    truth: NDArray[np.uint8],
    score: NDArray[np.float64],
) -> dict[str, float | int]:
    """Cell-wise ranking with explicit eligible subsets and tie conventions.

    Ranking loss uses cells with both classes and counts positive-negative ties
    as errors. Coverage and one-error use cells with at least one positive
    label. Coverage uses the largest rank among tied scores. One-error is the
    fraction of negative labels among the highest-scoring targets.
    """
    positive = truth.astype(bool)
    counts = positive.sum(axis=1)
    has_positive = counts > 0
    has_both_classes = has_positive & (counts < truth.shape[1])
    valid_ranking = int(has_both_classes.sum())
    valid_positive = int(has_positive.sum())
    ranking_loss = (
        float(label_ranking_loss(truth[has_both_classes], score[has_both_classes]))
        if valid_ranking
        else float("nan")
    )
    coverage = one_error = float("nan")
    if valid_positive:
        labels = positive[has_positive]
        probabilities = score[has_positive]
        # Include all targets tied with the lowest-scoring positive target.
        last_positive_score = np.where(labels, probabilities, np.inf).min(axis=1)
        coverage = float((probabilities >= last_positive_score[:, None]).sum(axis=1).mean())
        # Count the fraction of negative targets tied for first, regardless of column order.
        top = probabilities == probabilities.max(axis=1, keepdims=True)
        one_error = float(((top & ~labels).sum(axis=1) / top.sum(axis=1)).mean())
    n_samples = truth.shape[0]
    return {
        "ranking_loss": ranking_loss,
        "coverage": coverage,
        "one_error": one_error,
        "valid_ranking_samples": valid_ranking,
        "excluded_ranking_samples": n_samples - valid_ranking,
        "valid_coverage_samples": valid_positive,
        "excluded_coverage_samples": n_samples - valid_positive,
        "valid_one_error_samples": valid_positive,
        "excluded_one_error_samples": n_samples - valid_positive,
        "no_positive_samples": int((counts == 0).sum()),
        "all_positive_samples": int((counts == truth.shape[1]).sum()),
    }


def evaluate_multilabel(
    y_true: ArrayLike,
    y_score: ArrayLike,
    target_names: Sequence[str],
    threshold: float | ArrayLike = 0.5,
) -> EvaluationResult:
    """Calculate all ten metrics without selecting a threshold.

    Macro-AUROC/AP exclude single-class Targets. Micro P/R/F1 aggregate all
    cell-Target positive relationships; undefined P/R/F1 contribute zero.
    Sample Jaccard averages all cells, with empty/empty sets contributing zero.
    Ranking metrics and eligible sample counts follow _cell_ranking_metrics.
    """

    truth, score, names = _validated_inputs(y_true, y_score, target_names)
    thresholds = _resolve_thresholds(threshold, truth.shape[1])
    predictions = (score >= thresholds[None, :]).astype(np.uint8)

    target_rows: list[dict[str, float | int | str]] = []
    auroc_values: list[float] = []
    auprc_values: list[float] = []
    for index, name in enumerate(names):
        target_truth = truth[:, index]
        target_prediction = predictions[:, index]
        auroc, auprc, status = _ranking_metrics_for_target(
            target_truth,
            score[:, index],
        )
        precision, recall, f1, _ = precision_recall_fscore_support(
            target_truth,
            target_prediction,
            average="binary",
            zero_division=0,
        )
        positive = int(target_truth.sum())
        auroc_values.append(auroc)
        auprc_values.append(auprc)
        target_rows.append(
            {
                "target_index": index,
                "target_name": name,
                "n_samples": int(truth.shape[0]),
                "n_positive": positive,
                "n_negative": int(truth.shape[0] - positive),
                "auroc": auroc,
                "auprc": auprc,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "threshold": float(thresholds[index]),
                "metric_status": status,
            }
        )

    truth_bool = truth.astype(bool)
    prediction_bool = predictions.astype(bool)
    intersection = np.logical_and(truth_bool, prediction_bool).sum(axis=1)
    union = np.logical_or(truth_bool, prediction_bool).sum(axis=1)
    per_sample_jaccard = np.divide(
        intersection,
        union,
        out=np.zeros(truth.shape[0], dtype=np.float64),
        where=union > 0,
    )
    auroc_array = np.asarray(auroc_values, dtype=np.float64)
    auprc_array = np.asarray(auprc_values, dtype=np.float64)
    # Flatten cell-target pairs to compute the micro-averaged classification metrics.
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        truth.ravel(),
        predictions.ravel(),
        average="binary",
        zero_division=0,
    )
    overall: dict[str, float | int] = {
        "macro_auprc": _mean_valid_scores(auprc_array),
        "macro_auroc": _mean_valid_scores(auroc_array),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "sample_jaccard": float(per_sample_jaccard.mean()),
        "hamming_loss": float(hamming_loss(truth, predictions)),
        "empty_union_count": int((union == 0).sum()),
        "n_samples": int(truth.shape[0]),
        "n_targets": int(truth.shape[1]),
        "valid_auprc_targets": int(np.isfinite(auprc_array).sum()),
        "valid_auroc_targets": int(np.isfinite(auroc_array).sum()),
        **_cell_ranking_metrics(truth, score),
    }
    return EvaluationResult(overall=overall, per_target=pd.DataFrame(target_rows))


__all__ = ["EvaluationResult", "evaluate_multilabel", "macro_auprc"]
