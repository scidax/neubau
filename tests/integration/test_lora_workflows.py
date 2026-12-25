from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from neubau import (
    Network,
    adapter_parameter_count,
    adapters_disabled,
    add_lora_adapters,
    attach_lora_adapters,
    export_network,
    generate,
    lora_nodes,
    merge_lora_adapters,
    remove_lora_adapters,
)
from neubau.factories import (
    ModelFactorySpec,
    build_default_lm,
    build_gpt2_lm,
    build_llama_lm,
    gpt2_state_dict,
    llama_state_dict,
)
from neubau.utils import make_causal_mask

VOCAB = 41
SEQ_LEN = 12
LLAMA: dict[str, Any] = {
    "vocab_size": VOCAB,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": SEQ_LEN,
}
GPT2: dict[str, Any] = {
    "n_layer": 2,
    "n_head": 4,
    "n_embd": 32,
    "n_positions": SEQ_LEN,
    "vocab_size": VOCAB,
    "embd_pdrop": 0.0,
    "attn_pdrop": 0.0,
    "resid_pdrop": 0.0,
}
# The default builder's model in GPT-2's layout, so that it has a state dict of another format
DEFAULT = ModelFactorySpec(
    vocab_size=VOCAB,
    d_model=GPT2["n_embd"],
    num_heads=GPT2["n_head"],
    d_ff=4 * GPT2["n_embd"],
    num_encoder_layers=GPT2["n_layer"],
    max_seq_len=SEQ_LEN,
    norm_first=True,
    activation="gelu_tanh",
    positional_encoding="learned",
    embedding_scale=False,
    embedding_dropout_p=0.0,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
    residual_dropout_p=0.0,
)
# For each model: how it is built, how its weights are written in another format, and how a
# model is built from weights in that format
MODELS: dict[str, tuple[Callable[[], Network], Callable[[Network], dict[str, Tensor]], Callable[..., Network]]] = {
    "llama": (lambda: build_llama_lm(**LLAMA), llama_state_dict, lambda weights: build_llama_lm(weights, **LLAMA)),
    "default": (lambda: build_default_lm(DEFAULT), gpt2_state_dict, lambda weights: build_gpt2_lm(weights, **GPT2)),
}


def _batch(seed: int, batch: int = 8) -> Tensor:
    """Return sequences that count upwards from a random token, which a model learns to continue."""

    start = torch.randint(0, VOCAB, (batch, 1), generator=torch.Generator().manual_seed(seed))
    return (start + torch.arange(SEQ_LEN)) % VOCAB


def _inputs(input_ids: Tensor) -> dict[str, Tensor]:
    return {
        "input_ids": input_ids,
        "pad_mask": torch.zeros_like(input_ids, dtype=torch.bool),
        "causal_mask": make_causal_mask(input_ids.shape[1]),
    }


def _logits(network: Network, input_ids: Tensor) -> Tensor:
    with torch.no_grad():
        return network(**_inputs(input_ids))["logits"]


def _loss(network: Network, input_ids: Tensor) -> Tensor:
    logits = network(**_inputs(input_ids))["logits"]
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), input_ids[:, 1:].reshape(-1))


@pytest.mark.parametrize("kind", list(MODELS))
def test_a_model_is_fine_tuned_with_adapters_that_are_saved_loaded_switched_off_folded_and_exported(
    kind: str, tmp_path: Path
) -> None:
    build, state_dict, build_from_weights = MODELS[kind]
    models_dir, checkpoints_dir = tmp_path / "models", tmp_path / "checkpoints"
    held_out = _batch(100)

    # The model as it was published: saved once
    torch.manual_seed(0)
    model_id = build().save(parts_dir=models_dir)
    model_files = sorted(path.relative_to(models_dir) for path in models_dir.rglob("*") if path.is_file())

    # Add adapters to a loaded copy and train them alone
    model = Network.load(model_id, parts_dir=models_dir)
    model.requires_grad_(False)
    stored = {name: weight.clone() for name, weight in model.state_dict().items()}
    base_logits = _logits(model.eval(), held_out)
    adapters = add_lora_adapters(model, rank=4, alpha=8.0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(_logits(model, held_out), base_logits)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert sum(parameter.numel() for parameter in trainable) == adapter_parameter_count(model)
    assert adapter_parameter_count(model) < 0.2 * sum(parameter.numel() for parameter in model.parameters())
    optimiser = torch.optim.AdamW(trainable, lr=2e-2)
    model.train()
    losses = []
    for step in range(12):
        loss = _loss(model, _batch(step))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    model.eval()
    assert losses[-1] < 0.9 * losses[0]
    assert all(torch.equal(weight, stored[name]) for name, weight in model.state_dict().items() if name in stored)
    tuned_logits = _logits(model, held_out)
    assert not torch.allclose(tuned_logits, base_logits, atol=1e-3)
    tuned_tokens, _ = generate(model, held_out[:2, :4], max_new_tokens=5)

    # Save the adapters beside the model, as a network of their nodes, and a checkpoint of the whole network
    adapter_set = Network("counting", nodes={node.name: node for node in adapters})
    adapters_id = adapter_set.save(parts_dir=models_dir)
    assert all((models_dir / path).is_file() for path in model_files)
    model.save(parts_dir=checkpoints_dir)

    # The checkpoint loads with the adapters attached
    checkpoint = Network.load(model.object_id, parts_dir=checkpoints_dir).eval()
    assert [node.name for node in lora_nodes(checkpoint)] == [node.name for node in adapters]
    assert torch.equal(_logits(checkpoint, held_out), tuned_logits)
    # They are frozen as they were saved, and the adapters train on
    assert [parameter.requires_grad for parameter in checkpoint.parameters()] == [
        parameter.requires_grad for parameter in model.parameters()
    ]

    # The published model takes the adapter set, and gives it back
    served = Network.load(model_id, parts_dir=models_dir).eval()
    assert torch.equal(_logits(served, held_out), base_logits)
    attach_lora_adapters(served, Network.load(adapters_id, parts_dir=models_dir).nodes.values())
    assert torch.equal(_logits(served, held_out), tuned_logits)
    assert torch.equal(generate(served, held_out[:2, :4], max_new_tokens=5)[0], tuned_tokens)

    # Switched off, it is the published model
    with adapters_disabled(served):
        assert torch.equal(_logits(served, held_out), base_logits)
    assert torch.equal(_logits(served, held_out), tuned_logits)

    # An exported program computes with the adapters; a state dict of another format needs them folded in
    program = export_network(served, _inputs(held_out))
    assert torch.allclose(program.module()(**_inputs(held_out))["logits"], tuned_logits, atol=1e-5)
    with pytest.raises(ValueError, match="computes with low-rank adapters"):
        state_dict(served)

    # Folded in and taken out, the model computes the same from its own weights
    assert merge_lora_adapters(served) == len(adapters)
    assert torch.allclose(_logits(served, held_out), tuned_logits, atol=1e-5)
    remove_lora_adapters(served)
    assert lora_nodes(served) == []
    assert torch.allclose(_logits(served, held_out), tuned_logits, atol=1e-5)
    assert torch.equal(generate(served, held_out[:2, :4], max_new_tokens=5)[0], tuned_tokens)

    # Its weights in the other format build the fine-tuned model
    weights = {name: weight.clone() for name, weight in state_dict(served).items()}
    rebuilt = build_from_weights(weights).eval()
    assert torch.allclose(_logits(rebuilt, held_out), tuned_logits, atol=1e-5)
    # Saved, the folded model is a model of its own; the published one is still there
    served.save(parts_dir=checkpoints_dir)
    assert torch.allclose(
        _logits(Network.load(served.object_id, parts_dir=checkpoints_dir).eval(), held_out), tuned_logits, atol=1e-5
    )
    assert torch.equal(_logits(Network.load(model_id, parts_dir=models_dir).eval(), held_out), base_logits)
