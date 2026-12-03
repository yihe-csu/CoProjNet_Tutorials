"""Train CoProjNet and publish artifacts after verifying the saved checkpoint."""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .evaluate import macro_auprc
from .model import load_coprojnet_checkpoint
from .predictions import PredictionBundle, load_predictions, save_predictions


@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer, early stopping, and reproducibility settings."""

    batch_size: int = 256
    learning_rate: float = 5e-4
    max_epochs: int = 200
    patience: int = 20
    min_delta: float = 1e-4
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("batch_size", "max_epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValueError("seed must be an integer")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not math.isfinite(float(self.learning_rate))
            or float(self.learning_rate) <= 0.0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if (
            isinstance(self.min_delta, bool)
            or not isinstance(self.min_delta, Real)
            or not math.isfinite(float(self.min_delta))
            or float(self.min_delta) < 0.0
        ):
            raise ValueError("min_delta must be finite and nonnegative")


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    validation_loss: float
    validation_macro_auprc: float
    learning_rate: float
    elapsed_seconds: float


@dataclass(frozen=True)
class ValidationOutput:
    loss: float
    row_indices: np.ndarray
    labels: np.ndarray
    probabilities: np.ndarray


@dataclass(frozen=True)
class TrainingResult:
    best_epoch: int
    best_validation_macro_auprc: float
    best_state_dict: dict[str, Tensor]
    history: tuple[EpochRecord, ...]
    validation: ValidationOutput
    elapsed_seconds: float
    parameter_count: int
    loss_config: dict[str, Any] | None = None


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch and require deterministic torch kernels."""

    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    value = int(seed)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _require_finite_loss_logits(loss: Tensor, logits: Tensor) -> None:
    if loss.ndim != 0 or not torch.isfinite(loss).item():
        raise FloatingPointError("loss is not finite")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("model logits are not finite")


def _require_finite_gradients(model: nn.Module) -> None:
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not gradients:
        raise FloatingPointError("no trainable parameter received a gradient")
    if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
        raise FloatingPointError("model gradients are not finite")


def _cpu_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for expression, coordinates, labels, _ in loader:
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            expression.to(device, non_blocking=True),
            coordinates.to(device, non_blocking=True),
        )
        if logits.shape != labels.shape:
            raise ValueError("model logits and labels must have the same shape")
        loss = criterion(logits, labels)
        _require_finite_loss_logits(loss, logits)
        loss.backward()
        _require_finite_gradients(model)
        optimizer.step()
        batch_size = int(labels.shape[0])
        loss_sum += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
    if not sample_count:
        raise ValueError("training loader must provide at least one sample")
    return loss_sum / sample_count


def validate_epoch(model, loader, device):
    """Compute validation BCE and probabilities in inference mode."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    loss_sum = 0.0
    sample_count = 0
    rows = []
    truths = []
    probabilities = []
    with torch.inference_mode():
        for expression, coordinates, labels, row_indices in loader:
            labels = labels.to(device, non_blocking=True)
            logits = model(
                expression.to(device, non_blocking=True),
                coordinates.to(device, non_blocking=True),
            )
            if logits.shape != labels.shape:
                raise ValueError("model logits and labels must have the same shape")
            loss = criterion(logits, labels)
            _require_finite_loss_logits(loss, logits)
            batch_probabilities = torch.sigmoid(logits)
            if not torch.isfinite(batch_probabilities).all().item():
                raise FloatingPointError("validation probabilities must be finite")
            batch_size = len(labels)
            loss_sum += float(loss.detach().cpu()) * batch_size
            sample_count += batch_size
            rows.append(row_indices.detach().cpu().numpy())
            truths.append(labels.detach().cpu().numpy())
            probabilities.append(batch_probabilities.detach().cpu().numpy())
    if not sample_count:
        raise ValueError("validation loader must provide at least one sample")
    return ValidationOutput(
        loss_sum / sample_count,
        np.ascontiguousarray(np.concatenate(rows), dtype=np.int64),
        np.ascontiguousarray(np.concatenate(truths), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(probabilities), dtype=np.float32),
    )


def fit_model(
    model,
    train_loader,
    validation_loader,
    *,
    target_names,
    config,
    device,
    criterion,
    epoch_callback: Callable[[EpochRecord, int], None] | None = None,
):
    """Select a checkpoint when validation macro-AP improves by more than min_delta.

    The optional callback receives each completed epoch's record and the current best epoch.
    """
    set_global_seed(config.seed)
    model.to(device)
    criterion = criterion.to(device)
    loss_config = criterion.get_config()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    start = time.perf_counter()
    best_score = -math.inf
    best_epoch = 0
    best_state = None
    without_improvement = 0
    history = []
    for epoch in range(1, config.max_epochs + 1):
        tick = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation = validate_epoch(model, validation_loader, device)
        if validation.labels.shape[1] != len(target_names):
            raise ValueError("the number of target names must match the number of label columns")
        score = macro_auprc(validation.labels, validation.probabilities)
        if not math.isfinite(score):
            raise FloatingPointError("validation macro average precision must be finite")
        record = EpochRecord(
            epoch,
            float(train_loss),
            float(validation.loss),
            float(score),
            float(optimizer.param_groups[0]["lr"]),
            float(time.perf_counter() - tick),
        )
        history.append(record)
        if score > best_score + config.min_delta:
            best_score = float(score)
            best_epoch = epoch
            best_state = _cpu_state_dict(model)
            without_improvement = 0
        else:
            without_improvement += 1
        if epoch_callback is not None:
            epoch_callback(record, best_epoch)
        if without_improvement >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("training did not produce a best model state")
    # Return predictions from the same weights that will be checkpointed.
    model.load_state_dict(best_state, strict=True)
    validation = validate_epoch(model, validation_loader, device)
    return TrainingResult(
        best_epoch,
        best_score,
        best_state,
        tuple(history),
        validation,
        time.perf_counter() - start,
        count_trainable_parameters(model),
        loss_config,
    )


def _write_json(path, value):
    with Path(path).open("x", encoding="utf8") as handle:
        json.dump(_json_safe(value), handle, ensure_ascii=False, indent=2, allow_nan=False)


def _publish_directory(staging, final):
    """Publish the staged directory atomically and reject an occupied destination."""
    if staging.parent != final.parent:
        raise ValueError("staging and final directories must share a parent")
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    if sys.platform.startswith("linux"):
        # The no-replace flag closes the race after the destination check.
        at_fdcwd = -100
        rename_noreplace = 1
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, "renameat2", None)
        if rename is not None:
            rename.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            rename.restype = ctypes.c_int
            status = rename(
                at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(final), rename_noreplace
            )
        else:
            # Use the x86-64 syscall number when libc has no renameat2 wrapper.
            if platform.machine() != "x86_64":
                raise RuntimeError("renameat2 syscall fallback requires x86-64")
            renameat2_syscall = 316
            syscall = libc.syscall
            syscall.restype = ctypes.c_long
            status = syscall(
                ctypes.c_long(renameat2_syscall),
                ctypes.c_int(at_fdcwd),
                ctypes.c_char_p(os.fsencode(staging)),
                ctypes.c_int(at_fdcwd),
                ctypes.c_char_p(os.fsencode(final)),
                ctypes.c_uint(rename_noreplace),
            )
        if status != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(final))
    else:
        # On Windows, rename fails if the destination already exists.
        staging.rename(final)


@contextmanager
def _staged_output_directory(output_dir):
    final = Path(output_dir).expanduser().absolute()
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{final.name}.staging-", dir=final.parent) as temp:
        stage = Path(temp)
        # A failed write or replay skips publication and cleans up the staging directory.
        yield stage
        _publish_directory(stage, final)


def save_training_artifacts(
    result,
    output_dir,
    *,
    model_config,
    training_config,
    data,
    run_id,
    device="cpu",
    run_config=None,
    loss_diagnostics=None,
):
    """Save training artifacts and replay validation from the checkpoint before publishing."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a nonempty string")
    np.testing.assert_array_equal(result.validation.row_indices, data.validation_row_indices)
    np.testing.assert_array_equal(result.validation.labels, data.y_validation)
    stats = data.expression_standardization
    coord = data.coordinate_standardization
    preprocessing = dict(
        coordinate_columns=list(data.coordinate_names),
        coordinate_mean=coord.mean.tolist(),
        coordinate_std=coord.std.tolist(),
        fit_split="train",
    )
    dataset_id = Path(data.provenance["bundle_dir"]).name
    checkpoint = dict(
        format_version=2,
        model_name="CoProjNet",
        model_config=deepcopy(model_config),
        model_state_dict=result.best_state_dict,
        best_epoch=result.best_epoch,
        best_validation_macro_auprc=result.best_validation_macro_auprc,
        training_config=asdict(training_config),
        target_names=data.target_names,
        feature_names=data.feature_names,
        coordinate_names=data.coordinate_names,
        standardization_mean=stats.mean.copy(),
        standardization_std=stats.std.copy(),
        input_preprocessing=preprocessing,
        provenance=deepcopy(data.provenance),
        loss_config=deepcopy(result.loss_config),
        validation_loss="BCEWithLogitsLoss",
        run_id=run_id,
        dataset_id=dataset_id,
        parameter_count=result.parameter_count,
    )
    with _staged_output_directory(output_dir) as stage:
        checkpoint_path = stage / "best_checkpoint.pt"
        torch.save(checkpoint, checkpoint_path)
        # Replay from the saved file to validate the artifact that will be published.
        restored, _ = load_coprojnet_checkpoint(checkpoint_path, device=device)
        batches = []
        with torch.inference_mode():
            for start in range(0, len(data.x_validation), training_config.batch_size):
                stop = start + training_config.batch_size
                expression = torch.from_numpy(data.x_validation[start:stop]).to(device)
                coordinates = torch.from_numpy(data.coordinates_validation[start:stop]).to(device)
                batches.append(restored(expression, coordinates).sigmoid().cpu().numpy())
        replay = np.concatenate(batches)
        np.testing.assert_allclose(replay, result.validation.probabilities, rtol=1e-5, atol=1e-6)
        configuration = dict(
            model_name="CoProjNet",
            model_config=deepcopy(model_config),
            format_version=2,
            training_config=asdict(training_config),
            parameter_count=checkpoint["parameter_count"],
            best_epoch=result.best_epoch,
            best_validation_macro_auprc=result.best_validation_macro_auprc,
            elapsed_seconds=result.elapsed_seconds,
            target_names=data.target_names,
            feature_names=data.feature_names,
            standardization=dict(fit_split="train", mean=stats.mean, std=stats.std),
            input_preprocessing=preprocessing,
            provenance=data.provenance,
            loss_config=result.loss_config,
            validation_loss="BCEWithLogitsLoss",
        )
        _write_json(stage / "training_config.json", configuration)
        run = deepcopy(run_config) if run_config is not None else {}
        for key, value in dict(
            run_id=run_id,
            model_name="CoProjNet",
            dataset_id=dataset_id,
            selection_metric="validation_macro_auprc",
            test_evaluated=False,
        ).items():
            if key in run and run[key] != value:
                raise ValueError(f"run_config disagrees with the published run metadata for {key}")
            run[key] = value
        _write_json(stage / "run_config.json", run)
        pd.DataFrame([asdict(row) for row in result.history]).to_csv(
            stage / "history.csv", index=False
        )
        save_predictions(
            stage / "validation_predictions.npz",
            PredictionBundle(
                result.validation.labels,
                result.validation.probabilities,
                result.validation.row_indices,
                data.target_names,
                "validation",
                "CoProjNet",
                run_id,
                dataset_id,
            ),
        )
        saved = load_predictions(stage / "validation_predictions.npz")
        np.testing.assert_array_equal(saved.y_prob, result.validation.probabilities)
        if loss_diagnostics is not None:
            loss_rows, probes = loss_diagnostics
            pd.DataFrame(loss_rows).to_csv(stage / "loss_components.csv", index=False)
            pd.DataFrame(probes).to_csv(stage / "gradient_probes.csv", index=False)
        _write_json(
            stage / "checkpoint_replay.json",
            dict(
                passed=True,
                run_id=run_id,
                max_probability_error=float(np.max(np.abs(replay - saved.y_prob))),
                real_checkpoint_reload=True,
            ),
        )
        _write_json(
            stage / "run_complete.json",
            dict(
                passed=True,
                run_id=run_id,
                checkpoint_format_version=2,
                prediction_schema_version=1,
                test_evaluated=False,
            ),
        )
    return configuration
