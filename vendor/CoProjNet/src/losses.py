"""Asymmetric focusing and within-cell ranking losses for CoProjNet."""

from __future__ import annotations

import math
from copy import deepcopy
from numbers import Integral, Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AsymmetricLoss(nn.Module):
    """Compute asymmetric focusing loss on binary targets.

    Logits and labels have shape [batch, targets]. For logit z and label y,
    the loss averages y * softplus(-z) + (1 - y) * sigmoid(z)**gamma_neg *
    softplus(z) over all entries. The positive focusing exponent and
    probability margin are both zero. Gradients flow through the negative
    focusing weights.
    """

    def __init__(self, gamma_neg: float = 2.0) -> None:
        super().__init__()
        if (
            isinstance(gamma_neg, bool)
            or not isinstance(gamma_neg, Real)
            or not math.isfinite(float(gamma_neg))
            or gamma_neg < 0
        ):
            raise ValueError("gamma_neg must be finite and nonnegative")
        self.gamma_neg = float(gamma_neg)

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        if logits.ndim != 2 or labels.shape != logits.shape or logits.numel() == 0:
            raise ValueError("logits and labels must be nonempty matching [B,T] matrices")
        if not torch.is_floating_point(logits) or not torch.isfinite(logits).all().item():
            raise ValueError("logits must be finite floating-point values")
        if not ((labels == 0) | (labels == 1)).all().item():
            raise ValueError("labels must contain only 0 and 1")
        labels = labels.to(device=logits.device, dtype=logits.dtype)
        positive = labels * F.softplus(-logits)
        negative = (1 - labels) * F.softplus(logits)
        negative = negative * torch.sigmoid(logits).pow(self.gamma_neg)
        return (positive + negative).mean()

    def get_config(self) -> dict:
        """Return the loss settings stored in checkpoints."""
        return dict(
            name="asymmetric_focusing",
            gamma_pos=0.0,
            gamma_neg=self.gamma_neg,
            probability_margin=0.0,
            focal_weight_gradient=True,
            reduction="mean",
        )


def _ranking_terms(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Return the batch mean ranking loss and a mask of cells with valid pairs."""
    positive = labels.to(device=logits.device).bool()
    pairs = positive[:, :, None] & ~positive[:, None, :]
    pair_counts = pairs.sum(dim=(1, 2))

    # The second and third axes index positive and negative targets within each cell.
    differences = logits[:, None, :] - logits[:, :, None]
    per_cell = F.softplus(differences).masked_fill(~pairs, 0.0).sum(dim=(1, 2))
    per_cell = per_cell / pair_counts.clamp_min(1)
    # Cells with no valid pairs contribute zero and count toward the batch mean.
    return per_cell.mean(), pair_counts.gt(0)


class CoProjNetLoss(AsymmetricLoss):
    """Add a weighted within-cell target ranking penalty to asymmetric loss.

    The ranking penalty favors higher logits for positive targets than for
    negative targets. When batches_per_epoch is set, the loss tracks
    sample-weighted component means and probes gradients with respect to logits
    on the first batch of epoch 1 and every tenth epoch. Model fitting uses
    binary cross-entropy on validation batches.
    """

    def __init__(self, ranking_weight=0.05, *, gamma_neg=2.0, batches_per_epoch=None):
        super().__init__(gamma_neg=gamma_neg)
        if (
            isinstance(ranking_weight, bool)
            or not isinstance(ranking_weight, Real)
            or not math.isfinite(float(ranking_weight))
            or ranking_weight < 0
        ):
            raise ValueError("ranking_weight must be finite and nonnegative")
        if batches_per_epoch is not None and (
            isinstance(batches_per_epoch, bool)
            or not isinstance(batches_per_epoch, Integral)
            or batches_per_epoch <= 0
        ):
            raise ValueError("batches_per_epoch must be a positive integer or None")
        self.ranking_weight = float(ranking_weight)
        self.batches_per_epoch = batches_per_epoch
        self._batches = 0
        self._epochs = []
        self._probes = []

    def forward(self, logits, labels):
        asl = super().forward(logits, labels)
        ranking, eligible = _ranking_terms(logits, labels)
        total = asl + self.ranking_weight * ranking
        if self.batches_per_epoch is not None and torch.is_grad_enabled():
            epoch, batch = divmod(self._batches, self.batches_per_epoch)
            epoch += 1
            if batch == 0:
                self._epochs.append(
                    dict(
                        epoch=epoch,
                        n_samples=0,
                        eligible_samples=0,
                        train_asl=0.0,
                        train_cell_ranking=0.0,
                        train_total=0.0,
                    )
                )
                if logits.requires_grad and (epoch == 1 or epoch % 10 == 0):
                    asl_gradient = torch.autograd.grad(asl, logits, retain_graph=True)[0].detach()
                    ranking_gradient = torch.autograd.grad(ranking, logits, retain_graph=True)[
                        0
                    ].detach()
                    asl_norm = asl_gradient.norm().item()
                    ranking_norm = ranking_gradient.norm().item()
                    self._probes.append(
                        dict(
                            epoch=epoch,
                            gradient_space="logits",
                            asl_gradient_norm=asl_norm,
                            ranking_gradient_norm=ranking_norm,
                            weighted_ranking_to_asl_ratio=(
                                self.ranking_weight * ranking_norm / asl_norm if asl_norm else None
                            ),
                            gradient_cosine=(
                                (asl_gradient * ranking_gradient).sum().item()
                                / (asl_norm * ranking_norm)
                                if asl_norm and ranking_norm
                                else None
                            ),
                        )
                    )
            row = self._epochs[-1]
            batch_size = len(logits)
            row["n_samples"] += batch_size
            row["eligible_samples"] += int(eligible.sum().item())
            for key, value in [
                ("train_asl", asl),
                ("train_cell_ranking", ranking),
                ("train_total", total),
            ]:
                row[key] += value.detach().item() * batch_size
            self._batches += 1
        return total

    def diagnostics(self):
        """Return copies of the per-epoch averages and gradient probes."""
        rows = deepcopy(self._epochs)
        for row in rows:
            for key in ("train_asl", "train_cell_ranking", "train_total"):
                row[key] /= row["n_samples"]
            row["eligible_fraction"] = row["eligible_samples"] / row["n_samples"]
            row["train_weighted_ranking"] = self.ranking_weight * row["train_cell_ranking"]
        return rows, deepcopy(self._probes)

    def get_config(self):
        return dict(
            super().get_config(),
            name="asymmetric_plus_cell_ranking",
            ranking_weight=self.ranking_weight,
            ranking_axis="within_cell_across_targets",
            ranking_surrogate="mean_softplus(z_negative-z_positive)",
            ranking_reduction="pair_mean_per_cell_then_full_batch_mean",
            no_pair_policy="zero_ranking_keep_asl",
            gradient_probe_space="logits",
            validation_loss="BCEWithLogitsLoss",
        )


__all__ = ["AsymmetricLoss", "CoProjNetLoss"]
