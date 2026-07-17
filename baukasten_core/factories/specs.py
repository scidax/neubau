from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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
    mtp_num_predictions: int = 2
    mtp_head_offsets: tuple[int, ...] = (1, 2)
    mtp_adapter_type: str = "residual_linear"
    mtp_adapter_hidden_dim: int = 8


@dataclass(slots=True)
class FactoryState:
    """Mutable shared state for node-sharing factories."""

    shared_nodes: dict[str, Any] = field(default_factory=dict)
