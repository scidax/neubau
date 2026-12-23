"""Scales fitted to calibration inputs: ranges clipped where that lowers the error of a layer's outputs."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from torch import Tensor

from neubau import Network, QuantizedLinear, quantize
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau import quantization
from neubau.quantization import FIT_CLIP_RATIOS, fit_clip, saved_quantization
from neubau.utils import make_causal_mask

SPEC = ModelFactorySpec(vocab_size=40, d_model=32, num_heads=4, d_ff=64, max_seq_len=12, num_encoder_layers=2)


LOUD = [3, 40]


def _heavy_tailed(out_features: int, in_features: int, seed: int = 0) -> Tensor:
    """Return a weight of mostly small values and a few large ones, which stretch the ranges."""

    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, generator=generator) / in_features**0.5
    large = torch.rand(out_features, in_features, generator=generator) < 0.02
    return torch.where(large, weight * 12, weight)


def _loud_columns(out_features: int, in_features: int) -> tuple[Tensor, Tensor]:
    """Return a weight whose columns LOUD are 30 times the others, and inputs whose features LOUD are quiet.

    The large weights set the scales of their rows and groups, and their quiet inputs make
    clipping them cost little, so clipped ranges round the other weights more finely.
    """

    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(out_features, in_features, generator=generator) / in_features**0.5
    weight[:, LOUD] *= 30
    inputs = torch.randn(200, in_features, generator=generator)
    inputs[:, LOUD] *= 0.02
    return weight, inputs


def _shares(layer: QuantizedLinear, weight: Tensor, inputs: Tensor) -> Tensor:
    """Return each scale's share of the error of the layer's outputs on ``inputs``."""

    error = layer.dequantized_weight(torch.float32) - weight
    width = layer.group_size or layer.in_features
    products = torch.einsum(
        "ogk,ngk->ogn", error.reshape(layer.out_features, -1, width), inputs.reshape(len(inputs), -1, width)
    )
    shares = products.square().sum(dim=-1)
    return shares[:, 0] if layer.group_size is None else shares


@pytest.mark.parametrize(("bits", "group_size"), [(8, None), (4, 16)])
def test_fitted_clips_give_each_scale_its_least_error_among_the_ratios(bits: int, group_size: int | None) -> None:
    weight, inputs = _loud_columns(24, 64)
    nearest = QuantizedLinear.from_weight(weight, bits=bits, group_size=group_size)  # type: ignore[arg-type]

    clip = fit_clip(weight, inputs, bits=bits, group_size=group_size)  # type: ignore[arg-type]
    fitted = QuantizedLinear.from_weight(weight, bits=bits, group_size=group_size, clip=clip)  # type: ignore[arg-type]

    assert tuple(clip.shape) == tuple(nearest.scales.shape) and clip.dtype == torch.float32
    assert set(clip.unique().tolist()) <= set(torch.tensor(FIT_CLIP_RATIOS).tolist())
    if group_size is None:
        assert bool((clip < 1).all())
    else:
        # Mostly the groups of the loud columns gain from clipping
        loud = torch.zeros(clip.shape[1], dtype=torch.bool)
        loud[[column // group_size for column in LOUD]] = True
        assert float((clip[:, loud] < 1).float().mean()) > 0.75
        assert float(clip[:, loud].mean()) < float(clip[:, ~loud].mean())
    shares = _shares(fitted, weight, inputs)
    # No ratio gives any scale a smaller share, the whole range included
    for ratio in FIT_CLIP_RATIOS:
        tried = QuantizedLinear.from_weight(
            weight,
            bits=bits,  # type: ignore[arg-type]
            group_size=group_size,
            clip=torch.full_like(clip, ratio),
        )
        assert bool((shares <= _shares(tried, weight, inputs) * (1 + 1e-5) + 1e-12).all()), ratio
    # The clipped ranges shrink the scales, and the outputs come closer to the original layer's
    assert bool((fitted.scales <= nearest.scales).all()) and bool((fitted.scales < nearest.scales).any())
    exact = inputs @ weight.T
    assert float((fitted(inputs) - exact).square().sum()) < 0.75 * float((nearest(inputs) - exact).square().sum())


@pytest.mark.parametrize(("bits", "group_size"), [(8, None), (4, 16)])
def test_a_whole_range_rounds_to_nearest_and_a_clipped_one_saturates(bits: int, group_size: int | None) -> None:
    weight = _heavy_tailed(8, 32)
    nearest = QuantizedLinear.from_weight(weight, bits=bits, group_size=group_size)  # type: ignore[arg-type]

    whole = QuantizedLinear.from_weight(
        weight,
        bits=bits,
        group_size=group_size,
        clip=torch.ones_like(nearest.scales),  # type: ignore[arg-type]
    )
    half = QuantizedLinear.from_weight(
        weight,
        bits=bits,
        group_size=group_size,
        clip=torch.full_like(nearest.scales, 0.5),  # type: ignore[arg-type]
    )

    for name in ("weight", "scales", "zeros"):
        assert torch.equal(getattr(whole, name), getattr(nearest, name)) if getattr(nearest, name) is not None else True
    dequantized = half.dequantized_weight(torch.float32)
    if group_size is None:
        # Half the largest magnitude of each row is its largest value, which the larger weights take
        torch.testing.assert_close(half.scales, nearest.scales / 2)
        bound = weight.abs().amax(dim=1, keepdim=True) / 2
    else:
        bound = weight.reshape(8, -1, group_size).abs().amax(dim=-1, keepdim=True).repeat_interleave(group_size, -1)
        bound = bound.reshape(8, 32) / 2
    clamped = torch.maximum(torch.minimum(weight, bound), -bound)
    scales = half.scales[:, None] if group_size is None else half.scales.repeat_interleave(group_size, dim=1)
    assert bool(((dequantized - clamped).abs() <= scales / 2 * (1 + 1e-5)).all())


def test_ties_keep_the_whole_range_and_large_layers_fit_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    weight, inputs = _loud_columns(24, 64)
    # Inputs of zeros leave every ratio without error
    assert torch.equal(fit_clip(weight, torch.zeros(5, 64), bits=4, group_size=16), torch.ones(24, 4))
    assert torch.equal(fit_clip(weight, torch.zeros(5, 64)), torch.ones(24))
    whole = {bits: fit_clip(weight, inputs, bits=bits, group_size=16 if bits == 4 else None) for bits in (8, 4)}

    # One row of the weight at a time
    monkeypatch.setattr(quantization, "_FIT_CHUNK", 1)

    for bits in (8, 4):
        torch.testing.assert_close(
            fit_clip(weight, inputs, bits=bits, group_size=16 if bits == 4 else None), whole[bits]
        )  # type: ignore[arg-type]


def test_clip_shapes_and_values_are_checked() -> None:
    weight = _heavy_tailed(8, 32)
    with pytest.raises(
        ValueError, match=r"clip must hold one fraction above 0 and at most 1 per scale, of shape \(8,\)"
    ):
        QuantizedLinear.from_weight(weight, clip=torch.ones(8, 1))
    with pytest.raises(ValueError, match=r"of shape \(8, 2\), got shape \(8, 2\)"):
        QuantizedLinear.from_weight(weight, bits=4, group_size=16, clip=torch.full((8, 2), 1.5))
    with pytest.raises(ValueError, match="clip must hold"):
        QuantizedLinear.from_weight(weight, clip=torch.zeros(8))
    with pytest.raises(ValueError, match=r"fit_clip needs inputs of shape \(rows, 32\), got \(4, 16\)"):
        fit_clip(weight, torch.ones(4, 16))


def test_fit_clip_checks_the_weight_and_the_outlier_indices_as_quantised_layers_do() -> None:
    weight, inputs = _heavy_tailed(4, 12), torch.ones(5, 12)
    with pytest.raises(
        ValueError,
        match="fit_clip cannot fit the scales of a 4-bit weight: in_features=12 is not a multiple of group_size=8",
    ):
        fit_clip(weight, inputs, bits=4, group_size=8)
    with pytest.raises(ValueError, match="in_features=11 is odd"):
        fit_clip(_heavy_tailed(4, 11), torch.ones(5, 11), bits=4, group_size=1)
    with pytest.raises(
        ValueError, match=r"fit_clip needs a weight of shape \(out_features, in_features\), got \(12,\)"
    ):
        fit_clip(weight[0], inputs)
    for indices in ([], [3, 3], [20], [-1], list(range(12))):
        with pytest.raises(ValueError, match="outlier_indices must name between 1 and 11 distinct input features"):
            fit_clip(weight, inputs, outlier_indices=torch.tensor(indices, dtype=torch.long))


def test_outlier_features_take_no_part_in_the_fit_and_keep_their_columns() -> None:
    weight, inputs = _heavy_tailed(16, 32), torch.randn(100, 32, generator=torch.Generator().manual_seed(1))
    outliers = torch.tensor([3, 17])
    # Huge inputs on the outlier features would decide the fit if they took part
    loud = inputs.clone()
    loud[:, outliers] *= 1000

    clip = fit_clip(weight, loud, bits=4, group_size=16, outlier_indices=outliers)

    assert torch.equal(clip, fit_clip(weight, inputs, bits=4, group_size=16, outlier_indices=outliers))
    layer = QuantizedLinear.from_weight(weight, bits=4, group_size=16, outlier_indices=outliers, clip=clip)
    torch.testing.assert_close(layer.dequantized_weight(torch.float32)[:, outliers], weight[:, outliers])


def _lm_and_inputs() -> tuple[Network, dict[str, Tensor]]:
    torch.manual_seed(0)
    lm = build_default_lm(SPEC).eval()
    with torch.no_grad():
        for parameter in lm.parameters():
            if parameter.ndim == 2:
                parameter.copy_(_heavy_tailed(*parameter.shape, seed=parameter.numel()) * parameter.shape[1] ** 0.5 / 4)
    generator = torch.Generator().manual_seed(2)
    inputs = {
        "input_ids": torch.randint(0, SPEC.vocab_size, (6, SPEC.max_seq_len), generator=generator),
        "pad_mask": torch.zeros(6, SPEC.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    return lm, inputs


@pytest.mark.parametrize(("bits", "group_size"), [(8, None), (4, 16)])
def test_quantize_fits_every_layer_to_the_inputs_it_gets_in_calibration(bits: int, group_size: int | None) -> None:
    lm, inputs = _lm_and_inputs()
    nearest = quantize(lm, bits=bits, group_size=group_size, copy=True)  # type: ignore[arg-type]
    recorded: dict[str, Tensor] = {}
    hooks = [
        module.register_forward_pre_hook(lambda module, args, name=name: recorded.setdefault(name, args[0]))
        for name, module in nearest.named_modules()
        if isinstance(module, QuantizedLinear)
    ]
    with torch.no_grad():
        nearest(**inputs)
    for hook in hooks:
        hook.remove()

    fitted = quantize(lm, bits=bits, group_size=group_size, copy=True, fit_scales=True, calibration=[inputs])  # type: ignore[arg-type]

    originals = dict(lm.named_parameters())
    layers = {name: module for name, module in fitted.named_modules() if isinstance(module, QuantizedLinear)}
    assert set(layers) == set(recorded)
    clipped = 0
    for name, layer in layers.items():
        original = originals[f"{name}.weight"] if f"{name}.weight" in originals else None
        if original is None:  # the attention projections, fused in one module
            continue
        rows = recorded[name].reshape(-1, layer.in_features)
        clip = fit_clip(original, rows, bits=bits, group_size=group_size)  # type: ignore[arg-type]
        reference = QuantizedLinear.from_weight(original, bits=bits, group_size=group_size, clip=clip)  # type: ignore[arg-type]
        assert torch.equal(layer.scales, reference.scales), name
        clipped += int((clip < 1).sum())
    assert clipped


def test_quantize_fits_to_rows_spread_over_the_batches_and_their_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    lm, inputs = _lm_and_inputs()
    batches = [{**inputs, "input_ids": inputs["input_ids"][:3]}, {**inputs, "input_ids": inputs["input_ids"][3:]}]
    for batch in batches:
        batch["pad_mask"] = batch["pad_mask"][:3]
    monkeypatch.setattr(quantization, "_FIT_ROWS", 7)
    nearest = quantize(lm, bits=4, group_size=16, copy=True)
    calls: dict[str, list[Tensor]] = {}
    hooks = [
        module.register_forward_pre_hook(
            lambda module, args, name=name: calls.setdefault(name, []).append(args[0].reshape(-1, args[0].shape[-1]))
        )
        for name, module in nearest.named_modules()
        if isinstance(module, QuantizedLinear)
    ]
    with torch.no_grad():
        for batch in batches:
            nearest(**batch)
    for hook in hooks:
        hook.remove()

    fitted = quantize(lm, bits=4, group_size=16, copy=True, fit_scales=True, calibration=batches)

    originals = dict(lm.named_parameters())
    checked = 0
    for name, layer in fitted.named_modules():
        if not isinstance(layer, QuantizedLinear) or f"{name}.weight" not in originals:
            continue
        # 4 of each call's 36 rows, rows 0, 12, 23 and 35, then 7 of the 8, spread evenly
        rows = torch.cat([call[torch.tensor([0, 12, 23, 35])] for call in calls[name]])[
            torch.tensor([0, 1, 2, 4, 5, 6, 7])
        ]
        clip = fit_clip(originals[f"{name}.weight"], rows, bits=4, group_size=16)
        reference = QuantizedLinear.from_weight(originals[f"{name}.weight"], bits=4, group_size=16, clip=clip)
        assert torch.equal(layer.scales, reference.scales), name
        checked += 1
    assert checked


def test_fitted_scales_save_as_any_others_and_need_calibration(tmp_path: Path) -> None:
    lm, inputs = _lm_and_inputs()
    quantize(lm, bits=4, group_size=16, outlier_features=2, fit_scales=True, calibration=inputs)
    assert saved_quantization(lm.nodes["text_encoder_0"]) is not None
    assert all("fit" not in str(scheme) for scheme in saved_quantization(lm.nodes["text_encoder_0"]).values())
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    lm.save(parts_dir=tmp_path)
    loaded = Network.load(lm.object_id, parts_dir=tmp_path).eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs)["logits"], expected, rtol=0.0, atol=0.0)
    assert all(
        cast(QuantizedLinear, module).outliers == 2
        for module in loaded.modules()
        if isinstance(module, QuantizedLinear)
    )

    fresh, _ = _lm_and_inputs()
    with pytest.raises(ValueError, match="fit_scales needs calibration: inputs of the network to fit the scales to"):
        quantize(fresh, fit_scales=True)
    with pytest.raises(ValueError, match="calibration applies to outlier_features > 0 and fit_scales=True only"):
        quantize(fresh, calibration=inputs)
    with pytest.raises(ValueError, match="fit_scales must be True or False, got 1"):
        quantize(fresh, fit_scales=1, calibration=inputs)  # type: ignore[arg-type]
    assert not [module for module in fresh.modules() if isinstance(module, QuantizedLinear)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_scales_fitted_on_cuda_give_what_those_fitted_on_the_cpu_give() -> None:
    lm, inputs = _lm_and_inputs()
    with torch.no_grad():
        exact = lm(**inputs)["logits"]
    options = {"bits": 4, "group_size": 16, "copy": True, "outlier_features": 2, "fit_scales": True}
    on_cpu = quantize(lm, **options, calibration=inputs)  # type: ignore[arg-type]
    cuda_inputs = {key: value.cuda() for key, value in inputs.items()}

    on_cuda = quantize(lm.cuda(), **options, calibration=cuda_inputs)  # type: ignore[arg-type]

    assert {tensor.device.type for tensor in [*on_cuda.parameters(), *on_cuda.buffers()]} == {"cuda"}
    with torch.no_grad():
        cpu_logits = on_cpu(**inputs)["logits"]
        cuda_logits = on_cuda(**cuda_inputs)["logits"].cpu()
    # A row may choose another clip ratio where two are nearly as good, so the programs differ by far
    # less than either differs from the unquantised network, not by nothing
    assert float((cuda_logits - cpu_logits).norm()) < 0.1 * float((cpu_logits - exact).norm())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_scales_fitted_under_a_low_precision_default_dtype_are_those_of_float32(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    lm, inputs = _lm_and_inputs()
    # 300 rows per call: bfloat16 rounds the last index, 299, up past the end, and both pick other rows than float32
    inputs = {
        **inputs,
        "input_ids": inputs["input_ids"].repeat(5, 1)[:25],
        "pad_mask": inputs["pad_mask"].repeat(5, 1)[:25],
    }
    monkeypatch.setattr(quantization, "_FIT_ROWS", 7)
    expected = quantize(lm, bits=4, group_size=16, copy=True, fit_scales=True, calibration=[inputs])
    weight = torch.randn(64, 32, generator=torch.Generator().manual_seed(4))
    rows = torch.randn(40, 32, generator=torch.Generator().manual_seed(5))
    clip = fit_clip(weight, rows, bits=8)

    torch.set_default_dtype(dtype)
    try:
        fitted = quantize(lm, bits=4, group_size=16, copy=True, fit_scales=True, calibration=[inputs])
        low_precision_clip = fit_clip(weight, rows, bits=8)
    finally:
        torch.set_default_dtype(torch.float32)

    assert torch.equal(low_precision_clip, clip) and low_precision_clip.dtype == torch.float32
    layers = {name: module for name, module in expected.named_modules() if isinstance(module, QuantizedLinear)}
    for name, module in fitted.named_modules():
        if isinstance(module, QuantizedLinear):
            assert torch.equal(module.scales, layers[name].scales), name
