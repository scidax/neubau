from __future__ import annotations

from typing import Any

import pytest
import torch

from neubau import CausalEncoderLayer, Network, PositionalEncodingNode
from neubau.factories import build_gpt2_lm, gpt2_state_dict
from neubau.utils import make_causal_mask

# Hugging Face Transformers is no dependency of NEUBAU; CI installs it in a job of its own
transformers = pytest.importorskip("transformers")

# A small GPT-2 with GPT-2's vocabulary, built from a config with random weights (no download)
CONFIG: dict[str, Any] = {"n_layer": 2, "n_head": 4, "n_embd": 32, "n_positions": 16, "vocab_size": 50257}
SEQ_LEN = 10


def _transformers_gpt2(attn_implementation: str = "eager", **options: Any) -> Any:
    """A randomly initialised ``GPT2LMHeadModel`` for ``CONFIG`` and ``options``."""

    torch.manual_seed(0)
    config = transformers.GPT2Config(**CONFIG, **options)
    config._attn_implementation = attn_implementation
    return transformers.GPT2LMHeadModel(config)


def _attention_mask(padding: str) -> torch.Tensor:
    """Transformers' attention mask (1 at tokens) for three sequences of ``SEQ_LEN``."""

    mask = torch.ones(3, SEQ_LEN, dtype=torch.long)
    if padding == "right":
        mask[1, 7:] = 0
        mask[2, 3:] = 0
    elif padding == "left":
        mask[1, :3] = 0
        mask[2, :7] = 0
    return mask


def _logits(network: Network, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """NEUBAU's logits for Transformers' inputs: the pad mask is True where the attention mask is 0."""

    causal_mask = make_causal_mask(input_ids.shape[1])
    return network(input_ids=input_ids, pad_mask=attention_mask == 0, causal_mask=causal_mask)["logits"]


@pytest.mark.parametrize("padding", ["none", "right", "left"])
@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_gpt2_loaded_from_transformers_gives_its_logits(attn_implementation: str, padding: str) -> None:
    reference = _transformers_gpt2(attn_implementation).eval()
    lm = build_gpt2_lm(reference.state_dict(), **CONFIG).eval()

    input_ids = torch.randint(0, CONFIG["vocab_size"], (3, SEQ_LEN))
    attention_mask = _attention_mask(padding)
    with torch.no_grad():
        expected = reference(input_ids=input_ids, attention_mask=attention_mask).logits
        logits = _logits(lm, input_ids, attention_mask)
    # Only token positions are compared: each library gives padded positions values of its own
    tokens = attention_mask.bool()
    assert logits.shape == expected.shape
    assert torch.allclose(logits[tokens], expected[tokens], atol=1e-5, rtol=1e-5)
    assert torch.isfinite(logits).all()


def test_gpt2_loads_transformers_weights_saved_without_the_prefix_and_head() -> None:
    reference = _transformers_gpt2().eval()
    # GPT-2's published model.safetensors holds the GPT2Model weights: no prefix, no lm_head
    lm = build_gpt2_lm(reference.transformer.state_dict(), **CONFIG).eval()
    input_ids = torch.randint(0, CONFIG["vocab_size"], (2, SEQ_LEN))
    attention_mask = _attention_mask("none")[:2]
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits
        assert torch.allclose(_logits(lm, input_ids, attention_mask), expected, atol=1e-5, rtol=1e-5)


def test_gpt2_state_dict_loads_into_transformers_and_gives_neubaus_logits() -> None:
    torch.manual_seed(1)
    lm = build_gpt2_lm(**CONFIG).eval()
    reference = _transformers_gpt2().eval()
    reference.load_state_dict(gpt2_state_dict(lm), strict=True)

    input_ids = torch.randint(0, CONFIG["vocab_size"], (2, SEQ_LEN))
    attention_mask = _attention_mask("none")[:2]
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits
        assert torch.allclose(_logits(lm, input_ids, attention_mask), expected, atol=1e-5, rtol=1e-5)


def test_gpt2_dropout_rates_sit_where_transformers_puts_them() -> None:
    rates = {"embd_pdrop": 0.1, "attn_pdrop": 0.2, "resid_pdrop": 0.3}
    reference = _transformers_gpt2(**rates)
    lm = build_gpt2_lm(reference.state_dict(), **CONFIG, **rates)

    positions = lm.nodes["text_pos"]
    assert isinstance(positions, PositionalEncodingNode)
    assert positions.dropout_p == reference.transformer.drop.p
    for index, block in enumerate(reference.transformer.h):
        layer = lm.nodes[f"text_encoder_{index}"]
        assert isinstance(layer, CausalEncoderLayer)
        assert layer.self_attn.dropout == block.attn.attn_dropout.p
        assert layer.dropout.p == block.attn.resid_dropout.p == block.mlp.dropout.p
        # GPT-2's MLP has one dropout, on its output; NEUBAU's has none between its two layers
        mlp_dropouts = [module for module in block.mlp.modules() if isinstance(module, torch.nn.Dropout)]
        assert mlp_dropouts == [block.mlp.dropout]
        assert layer.ffn[2].p == 0.0


@pytest.mark.parametrize("site", ["embd_pdrop", "attn_pdrop", "resid_pdrop"])
def test_gpt2_dropout_acts_where_transformers_puts_it(site: str) -> None:
    # A rate of 1 drops every value, so training mode is deterministic and both models must agree
    rates = {"embd_pdrop": 0.0, "attn_pdrop": 0.0, "resid_pdrop": 0.0, site: 1.0}
    reference = _transformers_gpt2(**rates)
    lm = build_gpt2_lm(reference.state_dict(), **CONFIG, **rates)

    input_ids = torch.randint(0, CONFIG["vocab_size"], (2, SEQ_LEN))
    attention_mask = _attention_mask("none")[:2]
    with torch.no_grad():
        reference.train()
        lm.train()
        dropped = _logits(lm, input_ids, attention_mask)
        assert torch.allclose(dropped, reference(input_ids=input_ids).logits, atol=1e-5, rtol=1e-5)
        lm.eval()
        assert not torch.allclose(dropped, _logits(lm, input_ids, attention_mask), atol=1e-3)
