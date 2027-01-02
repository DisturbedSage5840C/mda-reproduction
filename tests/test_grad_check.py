import pytest
import torch

from mdarepro.grad_check import compare_gradients


def test_identical_gradients_have_no_difference():
    grads = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0])}

    result = compare_gradients(grads, grads)

    assert result["relative_difference"] == 0.0
    assert result["cosine"] == pytest.approx(1.0)


def test_the_worst_parameter_is_named():
    reference = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([0.0, 1.0])}
    other = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([0.0, 2.0])}

    result = compare_gradients(reference, other)

    assert result["worst_parameter"] == "b"
    assert result["worst_relative_difference"] == pytest.approx(1.0)
    assert result["relative_difference"] == pytest.approx(1.0 / 2.0 ** 0.5)


def test_parameter_names_must_match():
    with pytest.raises(ValueError):
        compare_gradients({"a": torch.ones(1)}, {"b": torch.ones(1)})
