"""CoProjNet combines value tokens, spatially conditioned queries, and a fixed target graph."""

from __future__ import annotations

import math
from copy import deepcopy
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import Parameter
from torch.nn import functional as F


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _validated_dropout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("dropout must be a real number in [0, 1)")
    dropout = float(value)
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must lie in [0, 1)")
    return dropout


def _validated_adjacency(adjacency: Any, num_targets: int) -> Tensor:
    try:
        matrix = torch.as_tensor(adjacency)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("adjacency must be numeric and tensor-convertible") from exc
    if matrix.is_complex():
        raise ValueError("adjacency must be real-valued")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square rank-two matrix")
    expected_shape = (num_targets, num_targets)
    if tuple(matrix.shape) != expected_shape:
        raise ValueError(f"adjacency shape must be {expected_shape}, got {tuple(matrix.shape)}")
    # Store an owned, contiguous copy of the fixed target graph.
    matrix = matrix.detach().clone().to(dtype=torch.float32).contiguous()
    if not torch.isfinite(matrix).all().item():
        raise ValueError("adjacency must contain only finite values")
    if (matrix < 0).any().item():
        raise ValueError("adjacency must be nonnegative")
    return matrix


class GraphConvolution(nn.Module):
    """Dense graph-convolution layer matching the MLGL-MP operation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = _positive_int(in_features, "in_features")
        self.out_features = _positive_int(out_features, "out_features")
        self.weight = Parameter(torch.empty(self.in_features, self.out_features))
        if bias:
            self.bias = Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.out_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: Tensor, adjacency: Tensor) -> Tensor:
        if features.ndim != 2:
            raise ValueError("graph features must be a rank-two tensor")
        if features.shape[1] != self.in_features:
            raise ValueError(
                f"graph feature width must be {self.in_features}, got {features.shape[1]}"
            )
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("graph adjacency must be square")
        if adjacency.shape[0] != features.shape[0]:
            raise ValueError("graph adjacency and feature row counts must match")
        support = torch.matmul(features, self.weight)
        output = torch.matmul(adjacency, support)
        return output if self.bias is None else output + self.bias

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class TargetEncoder(nn.Module):
    """Encode one-hot targets with two dense graph-convolution layers."""

    def __init__(self, num_targets: int = 15, hidden_dim: int = 64) -> None:
        super().__init__()
        self.num_targets = _positive_int(num_targets, "num_targets")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.gc1 = GraphConvolution(self.num_targets, self.hidden_dim, bias=False)
        self.activation = nn.LeakyReLU(negative_slope=0.2)
        self.gc2 = GraphConvolution(self.hidden_dim, self.hidden_dim, bias=False)

    def forward(self, target_features: Tensor, adjacency: Tensor) -> Tensor:
        encoded = self.gc1(target_features, adjacency)
        encoded = self.activation(encoded)
        return self.gc2(encoded, adjacency)


class GeneValueTokenizer(nn.Module):
    """Map training-standardized expression values to one token per gene."""

    def __init__(self, num_genes: int, token_dim: int = 64) -> None:
        super().__init__()
        self.num_genes = _positive_int(num_genes, "num_genes")
        self.token_dim = _positive_int(token_dim, "token_dim")
        self.weight = nn.Parameter(torch.empty(self.num_genes, self.token_dim))
        self.bias = nn.Parameter(torch.empty(self.num_genes, self.token_dim))
        nn.init.normal_(self.weight, std=0.02)
        nn.init.normal_(self.bias, std=0.02)

    def forward(self, expression: Tensor) -> Tensor:
        if not isinstance(expression, Tensor) or expression.ndim != 2:
            raise ValueError("expression must be a [batch, genes] tensor")
        if expression.shape[1] != self.num_genes or expression.shape[0] == 0:
            raise ValueError("expression must have the expected gene count and a nonempty batch")
        if not expression.is_floating_point() or not torch.isfinite(expression).all():
            raise ValueError("expression must contain only finite floating-point values")
        # Keep zero values as valid inputs. The bias encodes gene identity.
        return nn.functional.gelu(expression.unsqueeze(-1) * self.weight + self.bias)


class TargetGeneAttention(nn.Module):
    """Update target queries through one cross-attention block."""

    def __init__(
        self, d_model: int = 64, num_heads: int = 2, ffn_dim: int = 128, dropout: float = 0.4
    ) -> None:
        super().__init__()
        self.d_model = _positive_int(d_model, "d_model")
        num_heads = _positive_int(num_heads, "num_heads")
        ffn_dim = _positive_int(ffn_dim, "ffn_dim")
        if self.d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        dropout = _validated_dropout(dropout)
        self.attention = nn.MultiheadAttention(
            self.d_model, num_heads, dropout=0.0, batch_first=True
        )
        self.norm1 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, self.d_model),
        )
        self.norm2 = nn.LayerNorm(self.d_model)

    def _attend(
        self, queries: Tensor, key_tokens: Tensor, value_tokens: Tensor
    ) -> tuple[Tensor, Tensor]:
        tensors = (queries, key_tokens, value_tokens)
        if any(t.ndim != 3 or t.shape[-1] != self.d_model for t in tensors):
            raise ValueError("queries, keys, and values must have shape [batch, sequence, d_model]")
        if (
            queries.shape[0] != key_tokens.shape[0]
            or key_tokens.shape != value_tokens.shape
            or min(queries.shape[:2]) == 0
            or key_tokens.shape[1] == 0
        ):
            raise ValueError(
                "queries, keys, and values must have matching batch sizes and nonempty sequences"
                " and keys and values must have identical shapes"
            )
        # Target queries and input tokens are distinct tensors.
        # Request weights in both paths to keep the same attention computation.
        return self.attention(
            queries, key_tokens, value_tokens, need_weights=True, average_attn_weights=True
        )

    def forward(self, queries: Tensor, key_tokens: Tensor, value_tokens: Tensor) -> Tensor:
        context, _ = self._attend(queries, key_tokens, value_tokens)
        mixed = self.norm1(queries + context)
        return self.norm2(mixed + self.ffn(mixed))

    def attention_weights(
        self, queries: Tensor, key_tokens: Tensor, value_tokens: Tensor
    ) -> Tensor:
        """Return attention averaged over heads with shape [batch, query, key]."""
        return self._attend(queries, key_tokens, value_tokens)[1]


class _SpatialFeatureInput(nn.Module):
    """Validate coordinates standardized with training-set statistics."""

    def __init__(self, coordinate_dim=3):
        super().__init__()
        self.coordinate_dim = _positive_int(coordinate_dim, "coordinate_dim")
        self.output_dim = self.coordinate_dim
        # Track dtype and device through module transfers without a checkpoint key.
        self.register_buffer("_anchor", torch.empty(0), persistent=False)

    def _check(self, z):
        if (
            not isinstance(z, torch.Tensor)
            or z.ndim != 2
            or z.shape[0] == 0
            or z.shape[1] != self.coordinate_dim
            or not z.is_floating_point()
            or z.dtype != self._anchor.dtype
            or z.device != self._anchor.device
            or not torch.isfinite(z).all().item()
        ):
            raise ValueError(
                "coordinates must be a finite, nonempty [batch, coordinate_dim] tensor"
                " with the module's floating-point dtype and device"
            )


class FixedFourierFeatures(_SpatialFeatureInput):
    """Append fixed sine and cosine features per axis in standardized coordinate units."""

    def __init__(self, coordinate_dim=3, *, wavelength=4.0):
        super().__init__(coordinate_dim)
        if (
            isinstance(wavelength, bool)
            or not isinstance(wavelength, Real)
            or not math.isfinite(float(wavelength))
            or wavelength <= 0
        ):
            raise ValueError("wavelength must be a finite positive real number")
        buffer = torch.tensor([wavelength], dtype=torch.float32)
        if not torch.isfinite(buffer).all() or (buffer <= 0).any():
            raise ValueError("wavelength must remain finite and positive in float32")
        self.register_buffer("wavelengths", buffer)
        self.output_dim = self.coordinate_dim * 3

    def forward(self, z):
        self._check(z)
        if not torch.isfinite(self.wavelengths).all() or (self.wavelengths <= 0).any():
            raise ValueError("wavelengths buffer must contain finite positive values")
        # Flatten [batch, wavelength, sine/cosine, axis] in that order.
        phase = (z[:, None, :] / self.wavelengths[None, :, None]) * (2 * math.pi)
        if not torch.isfinite(phase).all():
            raise ValueError("Fourier phase is not finite")
        periodic = torch.stack((phase.sin(), phase.cos()), dim=2).flatten(1)
        return torch.cat((z, periodic), dim=1)


class ResidualSpatialLinear(nn.Linear):
    """Add a Fourier residual while retaining the base linear layer parameters."""

    def __init__(self, in_features, out_features, *, features, hidden_dim, dropout=0.4):
        in_features = _positive_int(in_features, "in_features")
        out_features = _positive_int(out_features, "out_features")
        hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        dropout = _validated_dropout(dropout)
        if not isinstance(features, FixedFourierFeatures) or features.coordinate_dim != in_features:
            raise ValueError(
                "features must be FixedFourierFeatures with coordinate_dim equal to in_features"
            )
        super().__init__(in_features, out_features, bias=True)
        self.features = features
        self.residual = nn.Sequential(
            nn.Linear(features.output_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_features),
        )
        # Start with exactly the base linear transform.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, z):
        encoded = self.features(z)
        return F.linear(z, self.weight, self.bias) + self.residual(encoded)


class CoordinateValueTokenizer(GeneValueTokenizer):
    """Tokenize each coordinate axis independently, including zero values."""

    def __init__(self, coordinate_dim=3, token_dim=64):
        super().__init__(coordinate_dim, token_dim)


class CoProjNet(nn.Module):
    """Predict target logits from expression and standardized coordinates."""

    def __init__(
        self,
        adjacency,
        *,
        input_dim=32,
        coordinate_dim=3,
        num_targets=15,
        hidden_dim=64,
        num_heads=2,
        ffn_dim=128,
        dropout=0.4,
        query_hidden_dim=32,
        interaction_rank=8,
        gate_hidden_dim=16,
        spatial_wavelength=4.0,
        spatial_hidden_dim=41,
        spatial_dropout=0.4,
    ):
        super().__init__()
        self.input_dim = _positive_int(input_dim, "input_dim")
        self.coordinate_dim = _positive_int(coordinate_dim, "coordinate_dim")
        self.num_targets = _positive_int(num_targets, "num_targets")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.query_hidden_dim = _positive_int(query_hidden_dim, "query_hidden_dim")
        self.interaction_rank = _positive_int(interaction_rank, "interaction_rank")
        self.gate_hidden_dim = _positive_int(gate_hidden_dim, "gate_hidden_dim")
        self.gene_encoder = GeneValueTokenizer(self.input_dim, self.hidden_dim)
        self.target_encoder = TargetEncoder(self.num_targets, self.hidden_dim)
        self.cross_attention = TargetGeneAttention(self.hidden_dim, num_heads, ffn_dim, dropout)
        self.readout = nn.Linear(self.hidden_dim, 1, bias=False)
        self.target_bias = nn.Parameter(torch.zeros(self.num_targets))
        self.register_buffer("adjacency", _validated_adjacency(adjacency, self.num_targets))
        self.register_buffer("target_features", torch.eye(self.num_targets, dtype=torch.float32))
        self.coordinate_encoder = CoordinateValueTokenizer(self.coordinate_dim, self.hidden_dim)
        # Start with zero query shifts and a unit interaction gate.
        self.query_conditioner = nn.Sequential(
            nn.Linear(self.coordinate_dim, self.query_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.query_hidden_dim, self.hidden_dim),
        )
        nn.init.zeros_(self.query_conditioner[2].weight)
        nn.init.zeros_(self.query_conditioner[2].bias)
        self.target_projection = nn.Linear(self.hidden_dim, self.interaction_rank, bias=False)
        self.spatial_projection = nn.Linear(
            self.query_hidden_dim, self.interaction_rank, bias=False
        )
        self.interaction_output = nn.Linear(self.interaction_rank, self.hidden_dim, bias=False)
        nn.init.zeros_(self.interaction_output.weight)
        self.gate_network = nn.Sequential(
            nn.Linear(self.hidden_dim + self.coordinate_dim, self.gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.gate_hidden_dim, 1),
        )
        nn.init.zeros_(self.gate_network[2].weight)
        nn.init.zeros_(self.gate_network[2].bias)
        # Construct the replacement last to preserve the earlier random draws.
        # Copy the original linear weights and bias into the residual layer.
        original = self.query_conditioner[0]
        replacement = ResidualSpatialLinear(
            self.coordinate_dim,
            self.query_hidden_dim,
            features=FixedFourierFeatures(self.coordinate_dim, wavelength=spatial_wavelength),
            hidden_dim=spatial_hidden_dim,
            dropout=spatial_dropout,
        )
        with torch.no_grad():
            replacement.weight.copy_(original.weight)
            replacement.bias.copy_(original.bias)
        self.query_conditioner[0] = replacement
        self._model_configuration = dict(
            model_class="src.model.CoProjNet",
            input_dim=self.input_dim,
            coordinate_dim=self.coordinate_dim,
            num_targets=self.num_targets,
            hidden_dim=self.hidden_dim,
            num_heads=self.cross_attention.attention.num_heads,
            ffn_dim=self.cross_attention.ffn[0].out_features,
            dropout=self.cross_attention.ffn[2].p,
            query_hidden_dim=self.query_hidden_dim,
            interaction_rank=self.interaction_rank,
            gate_hidden_dim=self.gate_hidden_dim,
            spatial_wavelength=float(spatial_wavelength),
            spatial_hidden_dim=replacement.residual[0].out_features,
            spatial_dropout=replacement.residual[2].p,
        )

    def get_config(self):
        return deepcopy(self._model_configuration)

    def _check_inputs(self, expression, coordinates):
        for name, values, width in (
            ("expression", expression, self.input_dim),
            ("coordinates", coordinates, self.coordinate_dim),
        ):
            if not isinstance(values, Tensor) or values.ndim != 2 or values.shape[1] != width:
                raise ValueError(f"{name} must be a [batch, {width}] tensor")
            if (
                values.shape[0] == 0
                or not values.is_floating_point()
                or not torch.isfinite(values).all()
            ):
                raise ValueError(
                    f"{name} must be a nonempty floating-point matrix with finite values"
                )
            if (
                values.device != self.readout.weight.device
                or values.dtype != self.readout.weight.dtype
            ):
                raise ValueError(f"{name} must have the same device and dtype as the model")
        if len(expression) != len(coordinates):
            raise ValueError("expression and coordinates must have the same batch size")

    def query_components(self, coordinates):
        """Return graph embeddings, a shared spatial shift, and per-target shifts."""
        if (
            not isinstance(coordinates, Tensor)
            or coordinates.ndim != 2
            or coordinates.shape[1] != self.coordinate_dim
            or not len(coordinates)
            or not coordinates.is_floating_point()
            or not torch.isfinite(coordinates).all()
            or coordinates.dtype != self.readout.weight.dtype
            or coordinates.device != self.readout.weight.device
        ):
            raise ValueError(
                "coordinates must be a finite, nonempty [batch, coordinate_dim] tensor"
                " with the model's floating-point dtype and device"
            )
        targets = self.target_encoder(self.target_features, self.adjacency)
        hidden = self.query_conditioner[1](self.query_conditioner[0](coordinates))
        shared = self.query_conditioner[2](hidden)
        # Broadcast the low-rank projections across the batch and target axes.
        interaction = (
            self.target_projection(targets)[None] * self.spatial_projection(hidden)[:, None]
        )
        return dict(
            static_targets=targets,
            shared_shift=shared,
            target_shift=self.interaction_output(interaction),
        )

    def _gated_state(self, expression, coordinates):
        self._check_inputs(expression, coordinates)
        genes = self.gene_encoder(expression)
        parts = self.query_components(coordinates)
        features = torch.cat((genes.mean(dim=1), coordinates), dim=-1)[:, None]
        gates = (2 * torch.sigmoid(self.gate_network(features))).squeeze(-1)
        gates = gates.expand(len(expression), self.num_targets)
        parts["gate_weights"] = gates
        parts["gated_shift"] = parts["target_shift"] * gates[:, :, None]
        return parts, genes

    def _attention_inputs(self, expression, coordinates):
        parts, genes = self._gated_state(expression, coordinates)
        queries = (
            parts["static_targets"][None] + parts["shared_shift"][:, None] + parts["gated_shift"]
        )
        tokens = torch.cat((genes, self.coordinate_encoder(coordinates)), dim=1)
        return queries, tokens, tokens

    def forward(self, expression, coordinates):
        representation = self.cross_attention(*self._attention_inputs(expression, coordinates))
        return self.readout(representation).squeeze(-1) + self.target_bias

    def attention_weights(self, expression, coordinates):
        """Return head-averaged weights over gene tokens followed by coordinate tokens."""
        return self.cross_attention.attention_weights(
            *self._attention_inputs(expression, coordinates)
        )

    def gate_weights(self, expression, coordinates):
        return self._gated_state(expression, coordinates)[0]["gate_weights"]

    def gated_components(self, expression, coordinates):
        return self._gated_state(expression, coordinates)[0]


def _query_initialization_parts(model, *, spatial=False):
    """Draw the base component parameters in the established initialization order."""
    gene = GeneValueTokenizer(model.input_dim, model.hidden_dim)
    target = TargetEncoder(model.num_targets, model.hidden_dim)
    attention = TargetGeneAttention(
        model.hidden_dim,
        model.cross_attention.attention.num_heads,
        model.cross_attention.ffn[0].out_features,
        model.cross_attention.ffn[2].p,
    )
    readout = nn.Linear(model.hidden_dim, 1, bias=False)
    if not spatial:
        return gene, target, attention, readout
    coord = CoordinateValueTokenizer(model.coordinate_dim, model.hidden_dim)
    condition = nn.Sequential(
        nn.Linear(model.coordinate_dim, model.query_hidden_dim),
        nn.ReLU(),
        nn.Linear(model.query_hidden_dim, model.hidden_dim),
    )
    nn.init.zeros_(condition[2].weight)
    nn.init.zeros_(condition[2].bias)
    return gene, target, attention, readout, coord, condition


def _interaction_initialization_parts(model):
    target_projection = nn.Linear(model.hidden_dim, model.interaction_rank, bias=False)
    spatial_projection = nn.Linear(model.query_hidden_dim, model.interaction_rank, bias=False)
    interaction_output = nn.Linear(model.interaction_rank, model.hidden_dim, bias=False)
    nn.init.zeros_(interaction_output.weight)
    return target_projection, spatial_projection, interaction_output


def _initialize_selected_parameters(model, seed):
    """Initialize selected components using their established seed offsets."""
    with torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        # Consume the legacy expression MLP draws before initializing the target encoder.
        nn.Linear(model.input_dim, 128)
        nn.Linear(128, model.hidden_dim)
        target = TargetEncoder(model.num_targets, model.hidden_dim)
        model.target_encoder.load_state_dict(target.state_dict())
        torch.random.default_generator.manual_seed(seed + 1)
        gene, _, attention, readout = _query_initialization_parts(model)
        for dest, source in [
            (model.gene_encoder, gene),
            (model.cross_attention, attention),
            (model.readout, readout),
        ]:
            dest.load_state_dict(source.state_dict())
        torch.random.default_generator.manual_seed(seed + 2)
        model.coordinate_encoder.load_state_dict(
            CoordinateValueTokenizer(model.coordinate_dim, model.hidden_dim).state_dict()
        )
        torch.random.default_generator.manual_seed(seed + 105)
        *_, condition = _query_initialization_parts(model, spatial=True)
        model.query_conditioner[0].weight.copy_(condition[0].weight)
        model.query_conditioner[0].bias.copy_(condition[0].bias)
        model.query_conditioner[2].load_state_dict(condition[2].state_dict())
        # These temporary components advance the RNG to the interaction and gate draws.
        torch.random.default_generator.manual_seed(seed + 202)
        _query_initialization_parts(model, spatial=True)
        sources = _interaction_initialization_parts(model)
        for dest, source in zip(
            (model.target_projection, model.spatial_projection, model.interaction_output), sources
        ):
            dest.load_state_dict(source.state_dict())
        torch.random.default_generator.manual_seed(seed + 502)
        _query_initialization_parts(model, spatial=True)
        _interaction_initialization_parts(model)
        gate = nn.Sequential(
            nn.Linear(model.hidden_dim + model.coordinate_dim, model.gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(model.gate_hidden_dim, 1),
        )
        nn.init.zeros_(gate[2].weight)
        nn.init.zeros_(gate[2].bias)
        model.gate_network.load_state_dict(gate.state_dict())


def build_coprojnet(
    adjacency,
    *,
    seed=42,
    input_dim=32,
    coordinate_dim=3,
    num_targets=15,
    hidden_dim=64,
    num_heads=2,
    ffn_dim=128,
    dropout=0.4,
    query_hidden_dim=32,
    interaction_rank=8,
    gate_hidden_dim=16,
    spatial_wavelength=4.0,
    spatial_hidden_dim=41,
    spatial_dropout=0.4,
):
    """Initialize a CPU model from scratch and restore the caller's CPU RNG state."""
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed) + 801)
        model = CoProjNet(
            adjacency,
            input_dim=input_dim,
            coordinate_dim=coordinate_dim,
            num_targets=num_targets,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            query_hidden_dim=query_hidden_dim,
            interaction_rank=interaction_rank,
            gate_hidden_dim=gate_hidden_dim,
            spatial_wavelength=spatial_wavelength,
            spatial_hidden_dim=spatial_hidden_dim,
            spatial_dropout=spatial_dropout,
        ).cpu()
        _initialize_selected_parameters(model, int(seed))
    return model


_MODEL_KEYS = {
    "input_dim",
    "coordinate_dim",
    "num_targets",
    "hidden_dim",
    "num_heads",
    "ffn_dim",
    "dropout",
    "query_hidden_dim",
    "interaction_rank",
    "gate_hidden_dim",
    "spatial_wavelength",
    "spatial_hidden_dim",
    "spatial_dropout",
}


def load_coprojnet_checkpoint(path, *, device="cpu"):
    """Load a trusted CoProjNet checkpoint in format version 2."""
    # The payload includes NumPy preprocessing statistics alongside the model state.
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format_version") != 2
        or payload.get("model_name") != "CoProjNet"
    ):
        raise ValueError("expected a CoProjNet checkpoint with format_version=2")
    config = payload.get("model_config")
    if (
        not isinstance(config, dict)
        or set(config) != _MODEL_KEYS | {"model_class"}
        or config["model_class"] != "src.model.CoProjNet"
    ):
        raise ValueError("checkpoint model_config must match the CoProjNet configuration schema")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or "adjacency" not in state:
        raise ValueError("checkpoint must include a model_state_dict with an adjacency buffer")
    if any(
        v.is_floating_point() and v.dtype != torch.float32
        for v in state.values()
        if isinstance(v, Tensor)
    ):
        raise ValueError("checkpoint floating-point tensors must use float32")
    try:
        model = CoProjNet(state["adjacency"], **{k: config[k] for k in _MODEL_KEYS})
        # These buffers are fixed by the configuration and must match before loading.
        for key in ("query_conditioner.0.features.wavelengths", "target_features"):
            value = state.get(key)
            expected = model.state_dict()[key]
            if (
                not isinstance(value, Tensor)
                or value.shape != expected.shape
                or not torch.equal(value, expected)
            ):
                raise ValueError(
                    f"checkpoint fixed buffer does not match the model configuration: {key}"
                )
        model.load_state_dict(state, strict=True)
    except (TypeError, RuntimeError) as error:
        raise ValueError("checkpoint is incompatible with the CoProjNet configuration") from error
    return model.to(device).eval(), payload
