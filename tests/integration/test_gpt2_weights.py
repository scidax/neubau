from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import pytest
import torch

from neubau import CausalEncoderLayer, EmbeddingNode, Network, PositionalEncodingNode, TiedTokenProjectionNode
from neubau.factories import ModelFactorySpec, build_default_lm, build_gpt2_lm, gpt2_state_dict
from neubau.growing import deepen_network
from neubau.persistence.networks import load_network, save_network
from neubau.utils import make_causal_mask

# A tiny GPT-2; build_gpt2_lm takes GPT2Config's names
CONFIG: dict[str, Any] = {"n_layer": 2, "n_head": 2, "n_embd": 16, "n_positions": 12, "vocab_size": 101}
LAYER_NAMES = [
    "ln_1.weight",
    "ln_1.bias",
    "attn.c_attn.weight",
    "attn.c_attn.bias",
    "attn.c_proj.weight",
    "attn.c_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
]


def _gpt2_weights(config: dict[str, Any], *, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights in the names and shapes of GPT-2's state dict, without the ``transformer.`` prefix."""

    generator = torch.Generator().manual_seed(seed)

    def normal(*shape: int, mean: float = 0.0) -> torch.Tensor:
        return mean + 0.2 * torch.randn(*shape, generator=generator)

    d_model, d_ff = config["n_embd"], config.get("n_inner") or 4 * config["n_embd"]
    weights = {
        "wte.weight": normal(config["vocab_size"], d_model),
        "wpe.weight": normal(config["n_positions"], d_model),
    }
    for index in range(config["n_layer"]):
        # GPT-2's Conv1D layers keep their weights as (in_features, out_features)
        shapes = {
            "ln_1.weight": (d_model,),
            "ln_1.bias": (d_model,),
            "attn.c_attn.weight": (d_model, 3 * d_model),
            "attn.c_attn.bias": (3 * d_model,),
            "attn.c_proj.weight": (d_model, d_model),
            "attn.c_proj.bias": (d_model,),
            "ln_2.weight": (d_model,),
            "ln_2.bias": (d_model,),
            "mlp.c_fc.weight": (d_model, d_ff),
            "mlp.c_fc.bias": (d_ff,),
            "mlp.c_proj.weight": (d_ff, d_model),
            "mlp.c_proj.bias": (d_model,),
        }
        for name, shape in shapes.items():
            weights[f"h.{index}.{name}"] = normal(*shape, mean=1.0 if name in ("ln_1.weight", "ln_2.weight") else 0.0)
    weights["ln_f.weight"] = normal(d_model, mean=1.0)
    weights["ln_f.bias"] = normal(d_model)
    return weights


def _state_dict(weights: dict[str, torch.Tensor], *, prefix: bool, head: bool, buffers: bool) -> dict[str, Any]:
    """Lay out GPT-2 weights as a Transformers model state dict or as GPT-2's published file."""

    state = {("transformer." if prefix else "") + name: tensor for name, tensor in weights.items()}
    if buffers:
        # Older Transformers versions save each layer's causal mask and masked score as buffers
        n_positions = weights["wpe.weight"].shape[0]
        for index in range(sum(1 for name in weights if name.endswith("ln_1.weight"))):
            layer = f"{'transformer.' if prefix else ''}h.{index}.attn."
            state[layer + "bias"] = (
                torch.ones(n_positions, n_positions, dtype=torch.bool).tril().view(1, 1, n_positions, n_positions)
            )
            state[layer + "masked_bias"] = torch.tensor(-1e4)
    if head:
        state["lm_head.weight"] = weights["wte.weight"]
    return state


def _reference_logits(weights: dict[str, torch.Tensor], input_ids: torch.Tensor, *, n_head: int) -> torch.Tensor:
    """GPT-2's forward pass written out in plain PyTorch, on weights named as in GPT-2."""

    batch_size, seq_len = input_ids.shape
    hidden = weights["wte.weight"][input_ids] + weights["wpe.weight"][:seq_len]
    d_model = hidden.shape[-1]
    future = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)

    def heads(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view(batch_size, seq_len, n_head, d_model // n_head).transpose(1, 2)

    def norm(tensor: torch.Tensor, name: str) -> torch.Tensor:
        return torch.nn.functional.layer_norm(tensor, (d_model,), weights[f"{name}.weight"], weights[f"{name}.bias"])

    index = 0
    while f"h.{index}.ln_1.weight" in weights:
        layer = {name: weights[f"h.{index}.{name}"] for name in LAYER_NAMES}
        x = norm(hidden, f"h.{index}.ln_1")
        query, key, value = (x @ layer["attn.c_attn.weight"] + layer["attn.c_attn.bias"]).split(d_model, dim=-1)
        scores = heads(query) @ heads(key).transpose(-1, -2) / math.sqrt(d_model // n_head)
        attended = scores.masked_fill(future, float("-inf")).softmax(dim=-1) @ heads(value)
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        hidden = hidden + attended @ layer["attn.c_proj.weight"] + layer["attn.c_proj.bias"]
        x = norm(hidden, f"h.{index}.ln_2")
        x = torch.nn.functional.gelu(x @ layer["mlp.c_fc.weight"] + layer["mlp.c_fc.bias"], approximate="tanh")
        hidden = hidden + x @ layer["mlp.c_proj.weight"] + layer["mlp.c_proj.bias"]
        index += 1
    return norm(hidden, "ln_f") @ weights["wte.weight"].T


def _logits(network: Network, input_ids: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
    seq_len = input_ids.shape[1]
    if pad_mask is None:
        pad_mask = torch.zeros(input_ids.shape, dtype=torch.bool)
    with torch.no_grad():
        return network(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(seq_len))["logits"]


@pytest.mark.parametrize(
    ("prefix", "head", "buffers"),
    [(True, True, False), (False, False, True), (True, False, False), (False, True, True)],
    ids=["model-state-dict", "published-file", "prefix-without-head", "head-without-prefix"],
)
def test_gpt2_weights_load_with_their_shapes_and_give_gpt2_logits(prefix: bool, head: bool, buffers: bool) -> None:
    weights = _gpt2_weights(CONFIG)
    lm = build_gpt2_lm(_state_dict(weights, prefix=prefix, head=head, buffers=buffers), **CONFIG)

    # GPT-2's Conv1D weights arrive transposed, the query, key and value projections fused
    layer = lm.nodes["text_encoder_1"]
    assert isinstance(layer, CausalEncoderLayer)
    assert torch.equal(layer.self_attn.in_proj_weight, weights["h.1.attn.c_attn.weight"].T)
    assert torch.equal(layer.self_attn.out_proj.weight, weights["h.1.attn.c_proj.weight"].T)
    assert torch.equal(layer.ffn[0].weight, weights["h.1.mlp.c_fc.weight"].T)
    assert torch.equal(layer.ffn[3].bias, weights["h.1.mlp.c_proj.bias"])
    # One embedding matrix for the tokens and the tied output head
    embedding, lm_head = lm.nodes["text_embed"], lm.nodes["lm_head"]
    assert isinstance(embedding, EmbeddingNode) and isinstance(lm_head, TiedTokenProjectionNode)
    assert lm_head.embedding_node is embedding
    assert torch.equal(embedding.model.weight, weights["wte.weight"])
    gpt2_parameter_count = sum(weights[name].numel() for name in weights)
    assert sum(parameter.numel() for parameter in lm.parameters()) == gpt2_parameter_count

    lm.eval()
    input_ids = torch.randint(0, CONFIG["vocab_size"], (3, 9), generator=torch.Generator().manual_seed(1))
    expected = _reference_logits(weights, input_ids, n_head=CONFIG["n_head"])
    assert torch.allclose(_logits(lm, input_ids), expected, atol=1e-5)


def test_gpt2_state_dict_gives_back_the_loaded_weights_under_gpt2_names() -> None:
    weights = _gpt2_weights({**CONFIG, "n_inner": 24})
    state_dict = _state_dict(weights, prefix=True, head=True, buffers=False)
    exported = gpt2_state_dict(build_gpt2_lm(state_dict, **CONFIG, n_inner=24))

    assert list(exported) == list(state_dict)
    for name, tensor in state_dict.items():
        assert torch.equal(exported[name], tensor), name
        assert exported[name].is_contiguous(), name
    assert exported["lm_head.weight"] is exported["transformer.wte.weight"]


def test_gpt2_lm_takes_any_length_up_to_n_positions_and_right_padding() -> None:
    weights = _gpt2_weights(CONFIG)
    lm = build_gpt2_lm(weights, **CONFIG).eval()
    input_ids = torch.randint(0, CONFIG["vocab_size"], (2, CONFIG["n_positions"]))
    full = _logits(lm, input_ids)
    for seq_len in (1, 5, CONFIG["n_positions"]):
        # Causal attention: a prefix gives the logits of the first positions of the whole sequence
        assert torch.allclose(_logits(lm, input_ids[:, :seq_len]), full[:, :seq_len], atol=1e-5)

    pad_mask = torch.zeros(2, CONFIG["n_positions"], dtype=torch.bool)
    pad_mask[1, 7:] = True
    padded = _logits(lm, input_ids.masked_fill(pad_mask, 0), pad_mask)
    assert torch.allclose(padded[~pad_mask], full[~pad_mask], atol=1e-5)

    too_long = torch.zeros(1, CONFIG["n_positions"] + 1, dtype=torch.long)
    with pytest.raises(ValueError, match=f"max_len={CONFIG['n_positions']}"):
        _logits(lm, too_long)


def test_gpt2_lm_has_gpt2_dropout() -> None:
    lm = build_gpt2_lm(**CONFIG, embd_pdrop=0.1, attn_pdrop=0.2, resid_pdrop=0.3)
    positions = lm.nodes["text_pos"]
    assert isinstance(positions, PositionalEncodingNode)
    assert positions.dropout_p == 0.1  # on the sum of token and position embeddings
    for index in range(CONFIG["n_layer"]):
        layer = lm.nodes[f"text_encoder_{index}"]
        assert isinstance(layer, CausalEncoderLayer)
        assert layer.self_attn.dropout == 0.2  # on the attention weights
        assert layer.dropout.p == 0.3  # on the attention and MLP outputs before the residual addition
        assert layer.ffn[2].p == 0.0  # none between the two MLP layers


def test_gpt2_lm_is_the_default_lm_in_gpt2_layout() -> None:
    weights = _gpt2_weights(CONFIG)
    gpt2 = build_gpt2_lm(weights, **CONFIG)
    spec = ModelFactorySpec(
        vocab_size=CONFIG["vocab_size"],
        d_model=CONFIG["n_embd"],
        num_heads=CONFIG["n_head"],
        d_ff=4 * CONFIG["n_embd"],
        num_encoder_layers=CONFIG["n_layer"],
        max_seq_len=CONFIG["n_positions"],
        norm_first=True,
        activation="gelu_tanh",
        positional_encoding="learned",
        embedding_scale=False,
        embedding_dropout_p=0.1,
        ffn_dropout_p=0.0,
        residual_dropout_p=0.1,
    )
    default = build_default_lm(spec)
    default.load_state_dict(gpt2.state_dict())
    assert gpt2_state_dict(default).keys() == gpt2_state_dict(gpt2).keys()

    input_ids = torch.randint(0, CONFIG["vocab_size"], (2, CONFIG["n_positions"]))
    default.eval()
    gpt2.eval()
    assert torch.equal(_logits(default, input_ids), _logits(gpt2, input_ids))
    # The same dropout too: in training mode both draw the same masks from the same seed
    default.train()
    gpt2.train()
    torch.manual_seed(3)
    default_logits = _logits(default, input_ids)
    torch.manual_seed(3)
    assert torch.equal(_logits(gpt2, input_ids), default_logits)


def test_loaded_gpt2_survives_save_and_load(tmp_path) -> None:
    lm = build_gpt2_lm(_gpt2_weights(CONFIG), **CONFIG).eval()
    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path).eval()
    for seq_len in (4, CONFIG["n_positions"]):
        input_ids = torch.randint(0, CONFIG["vocab_size"], (2, seq_len))
        assert torch.equal(_logits(loaded, input_ids), _logits(lm, input_ids))


def _drop(name: str) -> Callable[[dict[str, Any]], None]:
    return lambda state: state.pop(name)


def _replace(name: str, value: Any) -> Callable[[dict[str, Any]], None]:
    return lambda state: state.__setitem__(name, value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_drop("transformer.h.1.mlp.c_proj.bias"), r"missing h\.1\.mlp\.c_proj\.bias"),
        (_drop("transformer.wpe.weight"), r"missing wpe\.weight"),
        (_replace("transformer.h.2.ln_1.weight", torch.ones(16)), r"unexpected transformer\.h\.2\.ln_1\.weight"),
        (_replace("score.weight", torch.ones(2, 16)), r"unexpected score\.weight"),
        (
            _replace("transformer.h.0.attn.c_attn.weight", torch.ones(48, 16)),
            r"transformer\.h\.0\.attn\.c_attn\.weight \(48, 16\), expected \(16, 48\)",
        ),
        (_replace("transformer.wte.weight", torch.ones(50257, 16)), r"\(50257, 16\), expected \(101, 16\)"),
        (_replace("lm_head.weight", torch.ones(101, 16)), r"'lm_head\.weight' differs from 'transformer\.wte\.weight'"),
        (_replace("h.0.ln_2.bias", torch.ones(16)), r"holds 'h\.0\.ln_2\.bias' twice"),
        (_replace("transformer.ln_f.bias", [0.0] * 16), r"'transformer\.ln_f\.bias' must be a tensor"),
        (
            _replace("transformer.ln_f.bias", torch.ones(16, dtype=torch.long)),
            r"'transformer\.ln_f\.bias' must be floating point",
        ),
    ],
    ids=[
        "missing",
        "missing-positions",
        "extra-layer",
        "other-head",
        "untransposed",
        "other-vocabulary",
        "untied-head",
        "duplicate",
        "not-a-tensor",
        "integer",
    ],
)
def test_gpt2_lm_refuses_state_dicts_that_do_not_fit(change: Callable[[dict[str, Any]], None], message: str) -> None:
    state_dict = _state_dict(_gpt2_weights(CONFIG), prefix=True, head=True, buffers=False)
    change(state_dict)
    with pytest.raises(ValueError, match=message):
        build_gpt2_lm(state_dict, **CONFIG)


def test_gpt2_lm_names_the_configuration_a_state_dict_does_not_fit() -> None:
    state_dict = _gpt2_weights(CONFIG)
    with pytest.raises(ValueError, match=r"n_layer=3, .*missing h\.2\.ln_1\.weight.*Pass the configuration values"):
        build_gpt2_lm(state_dict, **{**CONFIG, "n_layer": 3})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"layer_norm_epsilon": 1e-6}, "layer_norm_epsilon must be 1e-05"),
        ({"activation_function": "silu"}, "activation_function must be one of"),
        ({"n_embd": 15}, "d_model must be divisible by num_heads"),
        ({"resid_pdrop": 1.5}, "residual_dropout_p"),
    ],
)
def test_gpt2_lm_refuses_configurations_it_cannot_build(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_gpt2_lm(**{**CONFIG, **options})


@pytest.mark.parametrize("activation_function", ["gelu_new", "gelu_pytorch_tanh", "gelu", "relu"])
def test_gpt2_lm_takes_gpt2_activations(activation_function: str) -> None:
    lm = build_gpt2_lm(**CONFIG, activation_function=activation_function)
    layer = lm.nodes["text_encoder_0"]
    assert isinstance(layer, CausalEncoderLayer)
    assert layer.activation == {"gelu_new": "gelu_tanh", "gelu_pytorch_tanh": "gelu_tanh"}.get(
        activation_function, activation_function
    )


def test_gpt2_state_dict_refuses_networks_in_another_layout() -> None:
    with pytest.raises(ValueError, match="is not in GPT-2's layout: 'text_embed' must be an EmbeddingNode"):
        gpt2_state_dict(build_default_lm(ModelFactorySpec()))
    post_norm = ModelFactorySpec(positional_encoding="learned", embedding_scale=False)
    with pytest.raises(ValueError, match="'text_encoder_0' must be a pre-norm CausalEncoderLayer"):
        gpt2_state_dict(build_default_lm(post_norm))


def test_gpt2_state_dict_holds_the_layers_growing_inserted_in_the_order_they_run() -> None:
    torch.manual_seed(0)
    config = {"n_layer": 2, "n_head": 2, "n_embd": 8, "n_positions": 16, "vocab_size": 20}
    gpt2 = build_gpt2_lm(**config).eval()
    # A copy of the first layer runs second, under the key 'text_encoder_0_grown'
    deepen_network(gpt2, after="text_encoder_0", init="copy")

    deeper = build_gpt2_lm(gpt2_state_dict(gpt2), **{**config, "n_layer": 3}).eval()

    input_ids = torch.randint(0, 20, (2, 8))
    assert torch.equal(_logits(deeper, input_ids), _logits(gpt2, input_ids))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"sliding_window": 4}, "'text_encoder_0' must be a pre-norm CausalEncoderLayer"),
        ({"norm_eps": 1e-3}, "'text_encoder_ln' must be a LayerNormNode with eps=1e-05"),
    ],
)
def test_gpt2_state_dict_refuses_layer_options_gpt2_does_not_compute(options: dict[str, Any], message: str) -> None:
    spec = ModelFactorySpec(
        vocab_size=11,
        d_model=8,
        num_heads=2,
        d_ff=32,
        num_encoder_layers=2,
        max_seq_len=16,
        norm_first=True,
        positional_encoding="learned",
        embedding_scale=False,
        **options,
    )
    with pytest.raises(ValueError, match=message):
        gpt2_state_dict(build_default_lm(spec))
