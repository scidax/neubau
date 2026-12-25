from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch

from neubau.persistence.validation import (
    _element_bytes,
    serialized_state_dict_digest,
    state_dict_digest,
    validate_state_dict_digest,
)


def _state() -> dict[str, torch.Tensor]:
    return {
        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 4,
        "bias": torch.tensor([1.5, -2.25], dtype=torch.bfloat16),
        "codes": torch.tensor([[1, -2], [3, -4]], dtype=torch.int8),
        "steps": torch.tensor(7, dtype=torch.int64),
        "mask": torch.tensor([True, False, True]),
    }


def test_the_digest_of_a_state_is_the_same_everywhere() -> None:
    # Computed on macOS (arm64, PyTorch 2.13.0) and on Linux (x86-64, PyTorch 2.15.0): a digest
    # that came to depend on the platform or on PyTorch's version would fail here on one of them
    assert state_dict_digest(_state()) == "38acac5999ca27a1921d138dbeeff6d04ed294111da8307d6dfaa494e896393b"
    assert state_dict_digest({}) is None


def test_the_digest_goes_by_the_values_whatever_storage_holds_them(tmp_path: Path) -> None:
    state = _state()
    digest = state_dict_digest(state)

    # A view into a larger storage, a transposed view and a tensor read from a file
    larger = torch.zeros(4, 3)
    larger[1:3] = state["weight"]
    transposed = state["weight"].t().contiguous().t()
    assert not transposed.is_contiguous()
    torch.save(state, tmp_path / "state.pt")
    loaded = torch.load(tmp_path / "state.pt", weights_only=True)

    for weight in (larger[1:3], transposed, loaded["weight"], state["weight"].clone().requires_grad_()):
        assert state_dict_digest({**state, "weight": weight}) == digest
    assert state_dict_digest(loaded) == digest
    assert state_dict_digest(dict(reversed(state.items()))) == digest


@pytest.mark.parametrize(
    "change",
    [
        lambda state: state["weight"].__setitem__((1, 2), 9.0),
        lambda state: state.__setitem__("weight", state["weight"].double()),
        lambda state: state.__setitem__("weight", state["weight"].reshape(3, 2)),
        lambda state: state.__setitem__("weights", state.pop("weight")),
        lambda state: state.__setitem__("mask", torch.tensor([True, False, False])),
        lambda state: state.pop("steps"),
    ],
    ids=["a value", "the dtype", "the shape", "a name", "a flag", "a tensor less"],
)
def test_the_digest_changes_with_a_value_dtype_shape_or_name(change) -> None:
    state = _state()
    digest = state_dict_digest(state)

    change(state)

    assert state_dict_digest(state) != digest


def test_the_digest_covers_complex_and_sparse_tensors() -> None:
    values = torch.tensor([[0.0, 2.0], [3.0, 0.0]])
    dense = state_dict_digest({"weight": values})

    # A sparse tensor has the digest of its values under its own layout, however it was built
    sparse = values.to_sparse()
    uncoalesced = torch.sparse_coo_tensor(
        torch.tensor([[0, 1, 0], [1, 0, 1]]), torch.tensor([0.5, 3.0, 1.5]), (2, 2), check_invariants=True
    )
    assert state_dict_digest({"weight": sparse}) == state_dict_digest({"weight": uncoalesced}) != dense

    complex_values = torch.complex(values, values.flip(0))
    assert state_dict_digest({"weight": complex_values}) == state_dict_digest({"weight": complex_values.conj().conj()})
    assert state_dict_digest({"weight": complex_values}) != state_dict_digest({"weight": complex_values.conj()})


def test_elements_are_hashed_little_endian_on_any_host() -> None:
    tensor = torch.tensor([[1.0, -2.5], [3.25, 0.0]], dtype=torch.float32)
    as_stored = bytes(_element_bytes(tensor, byteorder="little"))
    assert as_stored == tensor.numpy().astype("<f4").tobytes()

    # What a big-endian host would hash of its own memory: every element with its bytes reversed
    swapped = bytes(_element_bytes(tensor, byteorder="big"))
    assert swapped == b"".join(as_stored[start : start + 4][::-1] for start in range(0, len(as_stored), 4))
    single_bytes = torch.tensor([1, 2, 3], dtype=torch.uint8)
    assert bytes(_element_bytes(single_bytes, byteorder="big")) == b"\x01\x02\x03"


def test_the_digest_does_not_serialise_the_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_save(*args: object, **kwargs: object) -> None:
        raise AssertionError("the digest serialised a tensor")

    monkeypatch.setattr(torch, "save", no_save)

    assert state_dict_digest(_state()) is not None


def test_the_digest_of_the_serialised_tensors_follows_what_torch_save_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state()
    digest = serialized_state_dict_digest(state)
    assert digest is not None and digest != state_dict_digest(state)
    validate_state_dict_digest(state, expected_digest=digest, context="a state", weight_format="torch.state_dict.v1")

    # Another build of PyTorch writes another serialization_id for the same tensor
    save = torch.save

    def other_build(tensor: torch.Tensor, buffer: io.BytesIO) -> None:
        save(tensor, buffer)
        buffer.write(b"another serialization_id")

    monkeypatch.setattr(torch, "save", other_build)

    assert serialized_state_dict_digest(state) != digest
    assert state_dict_digest(state) == state_dict_digest(_state())
    with pytest.raises(ValueError, match="depends on the build of PyTorch.*save it again"):
        validate_state_dict_digest(
            state, expected_digest=digest, context="a state", weight_format="torch.state_dict.v1"
        )


def test_a_digest_is_checked_as_its_format_computes_it() -> None:
    state = _state()
    contents, serialised = state_dict_digest(state), serialized_state_dict_digest(state)
    assert contents is not None and serialised is not None

    validate_state_dict_digest(state, expected_digest=contents, context="a state")
    with pytest.raises(ValueError, match="a state weight digest mismatch: expected"):
        validate_state_dict_digest(state, expected_digest=serialised, context="a state")
    with pytest.raises(ValueError, match="weight digest mismatch"):
        validate_state_dict_digest(
            state, expected_digest=contents, context="a state", weight_format="torch.state_dict.v1"
        )
