from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any


def spec_fingerprint(spec: Any) -> str:
    """Return a deterministic SHA-256 fingerprint for a dataclass spec."""

    if not is_dataclass(spec) or isinstance(spec, type):
        raise ValueError(f"Factory spec must be a dataclass instance, got {spec!r}")
    spec_type = type(spec)
    payload = {
        "class": f"{spec_type.__module__}.{spec_type.__qualname__}",
        "fields": asdict(spec),
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelFactorySpec:
    """Configuration needed by core network factories."""

    vocab_size: int = 32
    d_model: int = 8
    num_heads: int = 2
    d_ff: int = 16
    num_encoder_layers: int = 1
    max_seq_len: int = 8
    image_size: tuple[int, int] = (8, 8)
    patch_size: int = 4
    in_channels: int = 3
    num_classes: int = 4
    rl_obs_dim: int = 4
    rl_num_actions: int = 2
    mtp_head_offsets: tuple[int, ...] = (1, 2)
    mtp_adapter_type: str = "residual_linear"
    mtp_adapter_hidden_dim: int = 8


@dataclass(frozen=True, slots=True)
class MoeFactorySpec:
    """Configuration for the sparse Top-2 MoE network architecture.

    Wraps a :class:`ModelFactorySpec` for the shared transformer/vision/rl knobs and
    adds MoE-specific settings. Each pathway is split into ``input``/``core``/``output``
    encoder sections; ``core`` sections wrap one globally shared MoE FFN pool. Section
    depths default to :attr:`num_input_layers` / :attr:`num_shared_encoder_layers` /
    :attr:`num_output_layers`, with optional per-processing-name overrides.
    """

    base: ModelFactorySpec = field(default_factory=ModelFactorySpec)
    num_experts: int = 4
    capacity_factor: float = 1.25
    ffn_dropout_p: float = 0.0
    attention_dropout_p: float = 0.0
    activation: str = "gelu"
    router_dtype: str | None = "fp32"
    use_noisy_gating: bool = False
    input_jitter_eps: float | None = None
    num_input_layers: int = 1
    num_shared_encoder_layers: int = 1
    num_output_layers: int = 1
    input_layers: dict[str, int] = field(default_factory=dict)
    output_layers: dict[str, int] = field(default_factory=dict)

    def input_layers_for(self, processing_name: str) -> int:
        """Return the input-section layer count for a processing name."""

        return int(self.input_layers.get(processing_name, self.num_input_layers))

    def output_layers_for(self, processing_name: str) -> int:
        """Return the output-section layer count for a processing name."""

        return int(self.output_layers.get(processing_name, self.num_output_layers))


@dataclass(frozen=True, slots=True)
class PopulationFactorySpec:
    """Configuration for the sparse Top-K population network architecture.

    Wraps a :class:`ModelFactorySpec` for the shared transformer/vision/rl knobs and
    adds population-specific settings. Each pathway is one fixed-template body whose
    layers route over a shared pool of full encoder-layer experts.
    """

    base: ModelFactorySpec = field(default_factory=ModelFactorySpec)
    num_experts: int = 4
    top_k: int = 2
    ffn_dropout_p: float = 0.0
    attention_dropout_p: float = 0.0
    activation: str = "gelu"
    router_dtype: str | None = "fp32"
    use_noisy_gating: bool = False

    def effective_top_k(self) -> int:
        """Return the sequence-level top-k expert count, clamped to the pool size."""

        return min(int(self.top_k), int(self.num_experts))


@dataclass(slots=True)
class FactoryState:
    """Mutable shared state for node-sharing factories.

    A state is bound to the first spec it is used with. Reusing it with a
    differing spec raises, since cached nodes carry spec-specific shapes
    (``d_model``, vocabulary size, layer counts) that would otherwise be
    silently reused with incompatible configurations.
    """

    shared_nodes: dict[str, Any] = field(default_factory=dict)
    bound_spec: Any = None

    def bind_spec(self, spec: Any) -> None:
        """Bind this state to a spec, raising on later mismatches."""

        if self.bound_spec is None:
            self.bound_spec = spec
            return
        if self.bound_spec != spec:
            raise ValueError(
                "FactoryState was already bound to a different spec; reuse across "
                f"differing specs is not supported. Bound: {self.bound_spec!r}, got: {spec!r}"
            )

    def cache_key(self, namespace: str, *qualifiers: str) -> str:
        """Return a spec-scoped cache key for a namespace and role qualifiers."""

        if self.bound_spec is None:
            raise ValueError("FactoryState must be bound to a spec before creating cache keys")
        parts = [namespace, spec_fingerprint(self.bound_spec), *qualifiers]
        return ":".join(parts)
