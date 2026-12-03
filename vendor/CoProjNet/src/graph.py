"""Co-projection graph construction compatible with MLGL-MP label graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class GraphBuildConfig:
    """Numerical parameters for thresholding and normalizing the label graph."""

    threshold: float = 0.2
    neighbor_weight: float = 0.3
    self_loop_weight: float = 1.0
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must lie in [0, 1]")
        if self.neighbor_weight < 0.0:
            raise ValueError("neighbor_weight must be nonnegative")
        if self.self_loop_weight <= 0.0:
            raise ValueError("self_loop_weight must be positive")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")


@dataclass(frozen=True)
class CoProjectionStatistics:
    """Training-only target frequencies and directed conditional probabilities."""

    positive_counts: NDArray[np.int64]
    coprojection_counts: NDArray[np.int64]
    conditional_probability: NDArray[np.float64]


@dataclass(frozen=True)
class CoProjectionGraph:
    """All matrices needed to audit and consume a co-projection graph."""

    statistics: CoProjectionStatistics
    thresholded_neighbors: NDArray[np.uint8]
    weighted_adjacency_with_self_loops: NDArray[np.float64]
    gcn_adjacency: NDArray[np.float64]
    config: GraphBuildConfig


def _validated_binary_labels(labels: ArrayLike) -> NDArray[np.int64]:
    array = np.asarray(labels)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError("labels must be a nonempty two-dimensional matrix")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("labels must be numeric")
    if not np.isfinite(array).all():
        raise ValueError("labels must be finite")
    if not np.isin(array, [0, 1]).all():
        raise ValueError("labels must contain only 0 and 1")
    return array.astype(np.int64, copy=False)


def compute_coprojection_statistics(
    labels: ArrayLike,
) -> CoProjectionStatistics:
    """Compute positive counts, joint counts, and P(B|A) from binary labels."""

    binary_labels = _validated_binary_labels(labels)
    positive_counts = binary_labels.sum(axis=0, dtype=np.int64)
    if np.any(positive_counts == 0):
        raise ValueError("at least one target has zero positive training cells")
    joint_counts = binary_labels.T @ binary_labels
    # Row A conditions on target A, so its denominator is the count for A.
    conditional = np.divide(
        joint_counts,
        positive_counts[:, None],
        out=np.zeros_like(joint_counts, dtype=np.float64),
        where=positive_counts[:, None] > 0,
    )
    return CoProjectionStatistics(positive_counts, joint_counts, conditional)


def threshold_reweight_adjacency(
    conditional_probability: ArrayLike,
    config: GraphBuildConfig = GraphBuildConfig(),
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Threshold P(B|A), reweight neighbor columns, and add self-loops."""

    probability = np.asarray(conditional_probability, dtype=np.float64)
    if probability.ndim != 2 or probability.shape[0] != probability.shape[1]:
        raise ValueError("conditional probability must be a square matrix")
    if not np.isfinite(probability).all():
        raise ValueError("conditional probability must be finite")
    if np.any((probability < 0.0) | (probability > 1.0)):
        raise ValueError("conditional probability must lie in [0, 1]")
    off_diagonal = probability.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    neighbors = (off_diagonal >= config.threshold).astype(np.uint8)
    # A zero threshold also selects the diagonal. Self-loops are added separately.
    np.fill_diagonal(neighbors, 0)
    column_degree = neighbors.sum(axis=0, keepdims=True, dtype=np.int64)
    weighted_neighbors = (
        neighbors.astype(np.float64) * config.neighbor_weight / (column_degree + config.epsilon)
    )
    weighted = weighted_neighbors + (
        config.self_loop_weight * np.eye(probability.shape[0], dtype=np.float64)
    )
    return neighbors, weighted


def normalize_mlgl_adjacency(adjacency: ArrayLike) -> NDArray[np.float64]:
    """Apply the reference MLGL normalization: D^-1/2 @ A.T @ D^-1/2."""

    matrix = np.asarray(adjacency, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if not np.isfinite(matrix).all() or np.any(matrix < 0.0):
        raise ValueError("adjacency must be finite and nonnegative")
    degree = matrix.sum(axis=1)
    if np.any(degree <= 0.0):
        raise ValueError("adjacency row degrees must be positive")
    inverse_sqrt_degree = np.diag(np.power(degree, -0.5))
    # The transpose gives the GCN its [receiver, sender] indexing.
    return inverse_sqrt_degree @ matrix.T @ inverse_sqrt_degree


def build_coprojection_graph(
    labels: ArrayLike,
    config: GraphBuildConfig = GraphBuildConfig(),
) -> CoProjectionGraph:
    """Build the graph matrices from a cell-by-target matrix of training labels."""

    statistics = compute_coprojection_statistics(labels)
    neighbors, weighted = threshold_reweight_adjacency(
        statistics.conditional_probability,
        config,
    )
    gcn = normalize_mlgl_adjacency(weighted)
    return CoProjectionGraph(statistics, neighbors, weighted, gcn, config)
