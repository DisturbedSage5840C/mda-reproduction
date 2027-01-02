import pytest
import torch

from mdarepro.grad_check import compare_gradients, loss_and_gradients


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, 8)

    def forward(self, input_ids, use_cache=False):
        return type("Out", (), {"logits": self.head(self.embed(input_ids))})


def test_loss_scaling_is_removed_from_the_returned_gradient():
    torch.manual_seed(0)
    model, tokens = _Tiny(), torch.tensor([[1, 2, 3], [4, 5, 6]])

    loss_a, plain = loss_and_gradients(model, tokens, None, loss_scale=1.0, batch_size=2)
    loss_b, scaled = loss_and_gradients(model, tokens, None, loss_scale=4096.0, batch_size=2)

    assert loss_a == pytest.approx(loss_b)
    assert compare_gradients(plain, scaled)["relative_difference"] < 1e-6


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
