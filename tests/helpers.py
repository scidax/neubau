from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

import neubau.sequence_attention as sequence_attention
from neubau import Network
from neubau.node_types import (
    FullyConnectedNode,
    InputNode,
    OutputNode,
    ReLUNode,
)


def dense_network(name: str = "dense", *, in_features: int = 4, hidden: int = 8, out_features: int = 2) -> Network:
    """Build a small dense classification network for reuse across tests."""

    nodes = {
        "features": InputNode(name="features", schema=[in_features]),
        "hidden": FullyConnectedNode(name="hidden", in_features=in_features, out_features=hidden),
        "relu": ReLUNode(name="relu"),
        "head": FullyConnectedNode(name="head", in_features=hidden, out_features=out_features),
        "output": OutputNode(name="output"),
    }
    network = Network(name=name, nodes=nodes)
    network.link("features", "hidden")
    network.link("hidden", "relu")
    network.link("relu", "head")
    network.link("head", "output")
    return network


def causal_mask(seq_len: int) -> torch.Tensor:
    """Return a boolean upper-triangular causal mask `(seq_len, seq_len)`."""

    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)


def pad_mask(batch: int, seq_len: int) -> torch.Tensor:
    """Return an all-valid boolean pad mask `(batch, seq_len)`."""

    return torch.zeros(batch, seq_len, dtype=torch.bool)


def assert_networks_behave_identically(
    left: Network,
    right: Network,
    inputs: dict[str, Any],
    *,
    output_key: str,
) -> None:
    """Assert two networks produce close outputs for the same inputs in eval mode."""

    left.eval()
    right.eval()
    left_out = left(**inputs)[output_key]
    right_out = right(**inputs)[output_key]
    assert torch.allclose(
        left_out, right_out, atol=1e-6
    ), f"networks diverge: max abs diff {(left_out - right_out).abs().max().item()}"


def train_until_loss_drops(
    network: Network,
    *,
    inputs: dict[str, Any],
    target: torch.Tensor,
    output_key: str,
    steps: int = 20,
    lr: float = 0.1,
) -> tuple[float, float]:
    """Run a short MSE training loop and return `(initial_loss, final_loss)`."""

    network.train()
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    initial_loss: float | None = None
    final_loss = 0.0
    for _ in range(steps):
        optimizer.zero_grad()
        prediction = network(**inputs)[output_key]
        loss = torch.nn.functional.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()
        if initial_loss is None:
            initial_loss = float(loss.detach())
        final_loss = float(loss.detach())
    assert initial_loss is not None
    return initial_loss, final_loss


# ---------------------------------------------------------------------------
# A stand-in for PyTorch's variable-length attention kernel, which has no CPU kernel
# ---------------------------------------------------------------------------


# The calls of the stand-in since a test last cleared the list: the documents, the bound and the window of each
VARLEN_CALLS: list[dict[str, int]] = []


def _document_weights(query: Tensor, key: Tensor, window: int) -> Tensor:
    """Return the causal attention weights ``(heads, L, L)`` of one document's ``query`` and ``key``, ``(heads, L, head_dim)``.

    With ``window`` of 0 or more, a query sees itself and the ``window`` keys before it, as
    ``varlen_attn`` reads the left side of its ``window_size``.
    """

    positions = torch.arange(query.shape[1], device=query.device)
    distance = positions[:, None] - positions
    visible = distance >= 0 if window < 0 else (distance >= 0) & (distance <= window)
    scores = query @ key.transpose(1, 2) / query.shape[-1] ** 0.5
    return scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)


def _attend_within_documents(
    query: Tensor, key: Tensor, value: Tensor, boundaries: Tensor, window: int, gradient: Tensor | None = None
) -> tuple[Tensor, ...]:
    """Attend causally within each run of tokens between two ``boundaries``, or return that attention's gradients.

    ``query`` is ``(tokens, heads, head_dim)``, ``key`` and ``value`` ``(tokens, kv_heads,
    head_dim)``. Returns the attended states, or with ``gradient``, that of the attended states,
    the gradients of ``query``, ``key`` and ``value``, by hand: an operator's kernel records
    nothing for autograd.
    """

    groups = query.shape[1] // key.shape[1]
    bounds = [int(bound) for bound in boundaries.tolist()]
    results: list[list[Tensor]] = []
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        # (heads, L, head_dim), each key and value head serving `groups` consecutive query heads
        queries = query[start:end].transpose(0, 1)
        keys = key[start:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        values = value[start:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        weights = _document_weights(queries, keys, window)
        if gradient is None:
            results.append([(weights @ values).transpose(0, 1)])
            continue
        attended_gradient = gradient[start:end].transpose(0, 1)
        weight_gradient = attended_gradient @ values.transpose(1, 2)
        score_gradient = weights * (weight_gradient - (weight_gradient * weights).sum(dim=-1, keepdim=True))
        score_gradient = score_gradient / query.shape[-1] ** 0.5
        grouped = [
            states.unflatten(0, (key.shape[1], groups)).sum(dim=1)
            for states in (score_gradient.transpose(1, 2) @ queries, weights.transpose(1, 2) @ attended_gradient)
        ]
        results.append([states.transpose(0, 1) for states in (score_gradient @ keys, *grouped)])
    return tuple(torch.cat(parts) for parts in zip(*results, strict=True))


@torch.library.custom_op("neubau_tests::varlen_attention", mutates_args={})
def _varlen_attention(
    query: Tensor, key: Tensor, value: Tensor, boundaries: Tensor, longest: int, window: int
) -> Tensor:
    """Compute what ``varlen_attn`` computes, on any device, as an operator that compilers do not look into."""

    bounds = boundaries.tolist()
    lengths = [end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    if boundaries.dtype != torch.int32 or bounds[0] != 0 or bounds[-1] != query.shape[0] or min(lengths) < 1:
        raise ValueError(f"boundaries must be int32 offsets from 0 to {query.shape[0]}, got {boundaries}")
    if max(lengths) > longest:
        raise ValueError(f"the longest document has {max(lengths)} tokens, above the bound {longest}")
    if not (query.is_contiguous() and key.is_contiguous() and value.is_contiguous()):
        raise ValueError("the queries, keys and values must each lie in one block of memory")
    VARLEN_CALLS.append({"documents": len(lengths), "longest": int(longest), "window": int(window)})
    return _attend_within_documents(query, key, value, boundaries, window)[0]


@_varlen_attention.register_fake
def _varlen_attention_fake(
    query: Tensor, key: Tensor, value: Tensor, boundaries: Tensor, longest: int, window: int
) -> Tensor:
    return torch.empty_like(query)


@torch.library.custom_op("neubau_tests::varlen_attention_backward", mutates_args={})
def _varlen_attention_backward(
    gradient: Tensor, query: Tensor, key: Tensor, value: Tensor, boundaries: Tensor, window: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the gradients of the stand-in's queries, keys and values, as an operator of its own like ``varlen_attn``'s."""

    gradients = _attend_within_documents(query, key, value, boundaries, window, gradient)
    return gradients[0], gradients[1], gradients[2]


@_varlen_attention_backward.register_fake
def _varlen_attention_backward_fake(
    gradient: Tensor, query: Tensor, key: Tensor, value: Tensor, boundaries: Tensor, window: int
) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)


def _varlen_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    query, key, value, boundaries, _, window = inputs
    ctx.save_for_backward(query, key, value, boundaries)
    ctx.window = window


def _varlen_backward(ctx: Any, gradient: Tensor) -> tuple[Any, ...]:
    query, key, value, boundaries = ctx.saved_tensors
    return (*_varlen_attention_backward(gradient, query, key, value, boundaries, ctx.window), None, None, None)


_varlen_attention.register_autograd(_varlen_backward, setup_context=_varlen_setup_context)


def reference_varlen_attn(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seq_q: Tensor,
    cu_seq_k: Tensor,
    max_q: int,
    max_k: int,
    *,
    is_causal: bool | None = None,
    window_size: tuple[int, int] | None = None,
    enable_gqa: bool = False,
) -> Tensor:
    """Stand in for ``torch.nn.attention.varlen.varlen_attn`` on a CPU, with the arguments of every PyTorch release.

    Causal self-attention only, as neubau calls it: ``is_causal=True`` (PyTorch 2.10) or a
    ``window_size`` whose right side is 0 (later releases).
    """

    if cu_seq_q is not cu_seq_k or max_q != max_k:
        raise ValueError("the stand-in computes self-attention: the queries' and the keys' boundaries must be the same")
    if (is_causal is None) == (window_size is None) or is_causal is False or (window_size or (0, 0))[1] != 0:
        raise ValueError(
            f"the stand-in computes causal attention, got is_causal={is_causal}, window_size={window_size}"
        )
    if query.shape[1] != key.shape[1] and not enable_gqa:
        raise ValueError(f"{key.shape[1]} key heads for {query.shape[1]} query heads need enable_gqa=True")
    return _varlen_attention(query, key, value, cu_seq_q, max_q, -1 if window_size is None else window_size[0])


# The arguments of PyTorch 2.10's varlen_attn, which takes no window and no grouped heads, and
# those of the releases since that neubau reads
OLD_VARLEN_ARGUMENTS = frozenset({"query", "key", "value", "cu_seq_q", "cu_seq_k", "max_q", "max_k", "is_causal"})
NEW_VARLEN_ARGUMENTS = (OLD_VARLEN_ARGUMENTS - {"is_causal"}) | {"window_size", "enable_gqa"}


def run_varlen_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the layers run the stand-in for the variable-length kernel on the CPU in float32, until the test ends.

    The stand-in takes the arguments of the newer releases, whichever PyTorch is installed.
    """

    monkeypatch.setattr(sequence_attention, "varlen_attn", reference_varlen_attn)
    monkeypatch.setattr(sequence_attention, "VARLEN_ATTENTION_ARGUMENTS", NEW_VARLEN_ARGUMENTS)
    monkeypatch.setattr(sequence_attention, "VARLEN_ATTENTION_DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setattr(sequence_attention, "VARLEN_ATTENTION_DTYPES", (torch.float16, torch.bfloat16, torch.float32))
