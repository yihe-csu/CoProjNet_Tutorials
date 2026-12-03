"""Load aligned expression, coordinates, and labels for the fixed data split."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class StandardizationStats:
    """Training-set mean and scale for each column in feature order."""

    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class TrainingData:
    """Aligned train and validation arrays, with absolute bundle row indices."""

    x_train: np.ndarray
    coordinates_train: np.ndarray
    y_train: np.ndarray
    train_row_indices: np.ndarray
    x_validation: np.ndarray
    coordinates_validation: np.ndarray
    y_validation: np.ndarray
    validation_row_indices: np.ndarray
    test_row_indices: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    coordinate_names: tuple[str, ...]
    expression_standardization: StandardizationStats
    coordinate_standardization: StandardizationStats
    provenance: dict


def _fit_standardization(values, names):
    mean = np.mean(values, axis=0, dtype=np.float64)
    std = np.std(values, axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    return StandardizationStats(mean, std, tuple(names))


def _standardize(values, stats):
    scaled = (values.astype(np.float64) - stats.mean) / stats.std
    output = np.ascontiguousarray(scaled, dtype=np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Standardization produced NaN or infinite values.")
    return output


def _names(schema, index, name, width):
    """Read column names in array order from a zero-based column schema."""
    ordered = schema.sort_values(index)
    names = tuple(ordered[name].astype(str))
    if (
        len(names) != width
        or len(set(names)) != width
        or not all(names)
        or not np.array_equal(ordered[index], np.arange(width))
    ):
        raise ValueError(f"Names or column order in {name} do not match the array.")
    return names


def load_training_data(bundle_dir, *, coordinate_names=("ML_new", "DV_new", "AP_new")):
    """Load train and validation values and retain test row indices for evaluation.

    The expression, coordinate, and label files share the same cell row order.
    This loader uses the fixed split table to select rows. Bundle auditing runs
    separately in the data audit notebook.
    """
    root = Path(bundle_dir).expanduser().resolve()
    expression = sparse.load_npz(root / "X_expression_csr.npz")
    labels = np.load(root / "target_labels.npy", mmap_mode="r", allow_pickle=False)
    coordinates = np.load(root / "X_spatial.npy", mmap_mode="r", allow_pickle=False)
    coordinate_names = tuple(coordinate_names)
    if (
        labels.ndim != 2
        or coordinates.shape != (expression.shape[0], len(coordinate_names))
        or labels.shape[0] != expression.shape[0]
        or not coordinate_names
        or len(set(coordinate_names)) != len(coordinate_names)
    ):
        raise ValueError("Expression, coordinate, and label dimensions do not match.")

    genes = _names(
        pd.read_csv(root / "expression_features.csv"),
        "feature_index",
        "feature_name",
        expression.shape[1],
    )
    targets = _names(
        pd.read_csv(root / "target_schema.csv"),
        "target_index",
        "target_name",
        labels.shape[1],
    )
    split = pd.read_parquet(
        root / "fixed_split_assignments.parquet", columns=["row_index", "split"]
    )
    if (
        split.row_index.dtype.kind not in "iu"
        or split.row_index.duplicated().any()
        or (split.row_index < 0).any()
        or (split.row_index >= expression.shape[0]).any()
    ):
        raise ValueError("Fixed split row indices must be unique integers within the array.")
    kinds = split["split"].astype(str)
    if not set(kinds).issubset({"train", "validation", "test"}):
        raise ValueError("Fixed split assignments contain an unknown split name.")
    rows = {
        split_name: split.loc[kinds.eq(split_name), "row_index"].to_numpy(np.int64)
        for split_name in ("train", "validation", "test")
    }
    if not len(rows["train"]) or not len(rows["validation"]):
        raise ValueError("Train and validation splits must each contain at least one row.")

    expression_by_split = {}
    coordinates_by_split = {}
    labels_by_split = {}
    for split_name in ("train", "validation"):
        row_indices = rows[split_name]
        # Densify expression as float32 before accumulating statistics in float64.
        split_expression = np.ascontiguousarray(expression[row_indices].toarray(), dtype=np.float32)
        split_coordinates = np.asarray(coordinates[row_indices])
        split_labels = np.ascontiguousarray(labels[row_indices], dtype=np.float32)
        if (
            not np.isfinite(split_expression).all()
            or not np.isfinite(split_coordinates).all()
            or not np.isin(split_labels, [0, 1]).all()
        ):
            raise ValueError(f"The {split_name} split requires finite features and binary labels.")
        expression_by_split[split_name] = split_expression
        coordinates_by_split[split_name] = split_coordinates
        labels_by_split[split_name] = split_labels

    # Fit on the training split and apply the same statistics to validation.
    expression_stats = _fit_standardization(expression_by_split["train"], genes)
    coordinate_stats = _fit_standardization(
        coordinates_by_split["train"].astype(np.float64), coordinate_names
    )
    return TrainingData(
        x_train=_standardize(expression_by_split["train"], expression_stats),
        coordinates_train=_standardize(coordinates_by_split["train"], coordinate_stats),
        y_train=labels_by_split["train"],
        train_row_indices=rows["train"],
        x_validation=_standardize(expression_by_split["validation"], expression_stats),
        coordinates_validation=_standardize(coordinates_by_split["validation"], coordinate_stats),
        y_validation=labels_by_split["validation"],
        validation_row_indices=rows["validation"],
        test_row_indices=rows["test"],
        feature_names=genes,
        target_names=targets,
        coordinate_names=coordinate_names,
        expression_standardization=expression_stats,
        coordinate_standardization=coordinate_stats,
        provenance=dict(
            bundle_dir=str(root),
            split_counts={split_name: int(len(indices)) for split_name, indices in rows.items()},
        ),
    )


class TrainingDataset(Dataset):
    """Return expression, coordinates, labels, and the absolute row index.

    Each item contains three one-dimensional feature vectors and one scalar
    index. Batching adds a leading cell dimension to each tensor.
    """

    def __init__(self, expression, coordinates, labels, row_indices):
        expression, coordinates, labels, row_indices = map(
            np.asarray, (expression, coordinates, labels, row_indices)
        )
        matrices = (expression, coordinates, labels)
        if (
            any(matrix.ndim != 2 for matrix in matrices)
            or row_indices.ndim != 1
            or len({len(expression), len(coordinates), len(labels), len(row_indices)}) != 1
        ):
            raise ValueError("Dataset matrices and row indices must share a row count.")
        self.expression = torch.from_numpy(np.ascontiguousarray(expression, dtype=np.float32))
        self.coordinates = torch.from_numpy(np.ascontiguousarray(coordinates, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32))
        self.row_indices = torch.from_numpy(np.ascontiguousarray(row_indices, dtype=np.int64))

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, index):
        return (
            self.expression[index],
            self.coordinates[index],
            self.labels[index],
            self.row_indices[index],
        )


def make_dataloaders(data, batch_size, seed, num_workers=0, pin_memory=False):
    """Create a seeded, shuffled training loader and an ordered validation loader."""
    for name, value, minimum in [("batch_size", batch_size, 1), ("num_workers", num_workers, 0)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer.")
    train = TrainingDataset(
        data.x_train, data.coordinates_train, data.y_train, data.train_row_indices
    )
    validation = TrainingDataset(
        data.x_validation,
        data.coordinates_validation,
        data.y_validation,
        data.validation_row_indices,
    )
    common = dict(
        batch_size=int(batch_size), num_workers=int(num_workers), pin_memory=bool(pin_memory)
    )
    generator = torch.Generator().manual_seed(int(seed))
    return (
        DataLoader(train, shuffle=True, generator=generator, **common),
        DataLoader(validation, shuffle=False, **common),
    )
