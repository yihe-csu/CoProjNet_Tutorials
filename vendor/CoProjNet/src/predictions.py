"""Read and write prediction files using NumPy alone."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PredictionBundle:
    """Labels and probabilities in cell-by-target order, with row and run identities."""

    y_true: np.ndarray
    y_prob: np.ndarray
    row_index: np.ndarray
    target_names: tuple[str, ...]
    split: str
    model_name: str
    run_id: str
    dataset_id: str
    schema_version: int = 1


def _normalise(bundle: PredictionBundle) -> PredictionBundle:
    """Check only the array interface needed for meaningful evaluation."""
    truth = np.asarray(bundle.y_true)
    probabilities = np.asarray(bundle.y_prob)
    rows = np.asarray(bundle.row_index)
    names = tuple(str(name) for name in bundle.target_names)
    if truth.ndim != 2 or probabilities.shape != truth.shape or min(truth.shape) == 0:
        raise ValueError("y_true and y_prob must have the same nonempty [N,T] shape")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("y_true must be binary; nonbinary values are not silently cast")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("y_prob must contain finite probabilities in [0,1]")
    if rows.shape != (truth.shape[0],) or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("row_index must contain one integer per sample")
    if (rows < 0).any() or np.unique(rows).size != rows.size:
        raise ValueError("row_index must contain unique nonnegative sample identifiers")
    if len(names) != truth.shape[1] or len(set(names)) != len(names) or not all(names):
        raise ValueError("target_names must be unique and match the columns")
    if bundle.schema_version != 1:
        raise ValueError("unsupported prediction schema_version")
    if bundle.split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    for field in ("model_name", "run_id", "dataset_id"):
        value = getattr(bundle, field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a nonempty string")
    # Keep the original float precision to preserve rankings and threshold decisions.
    if not np.issubdtype(probabilities.dtype, np.floating):
        probabilities = probabilities.astype(np.float64)
    return replace(
        bundle,
        y_true=truth.astype(np.uint8, copy=False),
        y_prob=probabilities,
        row_index=rows.astype(np.int64, copy=False),
        target_names=names,
    )


def save_predictions(path: str | Path, bundle: PredictionBundle) -> Path:
    """Save one self-contained prediction file; never replace an existing file."""
    bundle = _normalise(bundle)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(
            handle,
            y_true=bundle.y_true,
            y_prob=bundle.y_prob,
            row_index=bundle.row_index,
            target_names=np.asarray(bundle.target_names, dtype=np.str_),
            split=np.asarray(bundle.split),
            model_name=np.asarray(bundle.model_name),
            run_id=np.asarray(bundle.run_id),
            dataset_id=np.asarray(bundle.dataset_id),
            schema_version=np.asarray(bundle.schema_version, dtype=np.int64),
        )
    return path


def load_predictions(path: str | Path, *, expected_split: str = "validation") -> PredictionBundle:
    """Validate the split and schema before reading the label and score arrays."""
    with np.load(Path(path), allow_pickle=False) as raw:
        split = str(raw["split"].item())
        if split != expected_split:
            raise ValueError(f"this evaluation requires {expected_split} predictions, got {split}")
        version = int(raw["schema_version"].item())
        if version != 1:
            raise ValueError("unsupported prediction schema_version")
        bundle = PredictionBundle(
            y_true=raw["y_true"],
            y_prob=raw["y_prob"],
            row_index=raw["row_index"],
            target_names=tuple(raw["target_names"].tolist()),
            split=split,
            model_name=str(raw["model_name"].item()),
            run_id=str(raw["run_id"].item()),
            dataset_id=str(raw["dataset_id"].item()),
            schema_version=version,
        )
    return _normalise(bundle)


__all__ = ["PredictionBundle", "save_predictions", "load_predictions"]
