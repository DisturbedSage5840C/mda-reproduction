"""Comparing our weights and loss with the public checkpoints."""

import pytest
import torch

from mdarepro.compare import compare_weights, mean_next_token_loss
from tests.test_training import run_step, tiny_batch, tiny_model


def states(own: list[float], public: list[float], initial: list[float]) -> tuple:
    return tuple({"w": torch.tensor(values)} for values in (own, public, initial))


def test_identical_weights_show_no_difference() -> None:
    result = compare_weights(*states([1.0, 2.0], [1.0, 2.0], [0.0, 0.0]))

    assert (result.max_abs, result.rms, result.changed_fraction) == (0.0, 0.0, 0.0)
    assert result.relative_to_movement == 0.0


def test_difference_is_measured_against_how_far_the_public_run_moved() -> None:
    result = compare_weights(*states([3.0, 4.5], [3.0, 4.0], [0.0, 0.0]))

    assert result.max_abs == pytest.approx(0.5)
    assert result.rms == pytest.approx(0.5 / 2**0.5)
    assert result.changed_fraction == 0.5
    assert result.relative_to_movement == pytest.approx(0.1)
    assert result.worst_tensor == "w"


def test_movement_ratio_is_undefined_while_public_weights_have_not_moved() -> None:
    result = compare_weights(*states([1.0], [2.0], [2.0]))

    assert result.relative_to_movement is None


def test_our_weights_are_rounded_to_fp16_like_the_public_files() -> None:
    own = {"w": torch.tensor([1.0001], dtype=torch.float32)}
    public = {"w": torch.tensor([1.0], dtype=torch.float16)}

    assert compare_weights(own, public, public).max_abs == 0.0


def test_mismatched_tensor_names_are_an_error() -> None:
    with pytest.raises(ValueError, match="names"):
        compare_weights({"a": torch.ones(1)}, {"b": torch.ones(1)}, {"b": torch.ones(1)})


def test_evaluation_loss_equals_the_training_loss_and_changes_nothing() -> None:
    model = tiny_model()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result, _ = run_step(tiny_model(), lr=0.0)
    expected = result.loss

    loss = mean_next_token_loss(model, tiny_batch(), batch_size=3)

    assert loss == pytest.approx(expected, rel=1e-6)
    assert all(torch.equal(before[n], v) for n, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
