"""Optimizer groups and one accumulated training step, on a tiny GPT-NeoX."""

import copy

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from mdarepro.training import decay_param_groups, train_step


def tiny_model() -> GPTNeoXForCausalLM:
    torch.manual_seed(0)
    config = GPTNeoXConfig(vocab_size=64, hidden_size=16, num_hidden_layers=2,
                           num_attention_heads=2, intermediate_size=32,
                           max_position_embeddings=32, hidden_dropout=0.0,
                           attention_dropout=0.0, tie_word_embeddings=False)
    return GPTNeoXForCausalLM(config).train()


def names_of(model: torch.nn.Module, group: dict) -> set:
    ids = {id(p) for p in group["params"]}
    return {name for name, p in model.named_parameters() if id(p) in ids}


def test_biases_and_layernorms_are_not_decayed() -> None:
    model = tiny_model()

    decayed, plain = decay_param_groups(model, weight_decay=0.1)

    assert (decayed["weight_decay"], plain["weight_decay"]) == (0.1, 0.0)
    plain_names = names_of(model, plain)
    assert all(n.endswith(".bias") or "norm" in n for n in plain_names)
    assert "gpt_neox.final_layer_norm.weight" in plain_names
    decayed_names = names_of(model, decayed)
    assert {"gpt_neox.embed_in.weight", "embed_out.weight"} <= decayed_names


def test_every_parameter_is_in_exactly_one_group() -> None:
    model = tiny_model()

    decayed, plain = decay_param_groups(model, weight_decay=0.1)

    ids = [id(p) for p in decayed["params"] + plain["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters())


def tiny_batch() -> torch.Tensor:
    return torch.randint(0, 64, (4, 9), generator=torch.Generator().manual_seed(1))


def run_step(model: torch.nn.Module, **overrides) -> tuple:
    optimizer = torch.optim.AdamW(decay_param_groups(model, 0.1), lr=1e-3)
    settings = {"lr": 1e-2, "loss_scale": 1.0, "clip_norm": 1.0, "micro_batch_size": 4}
    result = train_step(model, optimizer, tiny_batch(), **{**settings, **overrides})
    return result, optimizer


def assert_same_weights(left: torch.nn.Module, right: torch.nn.Module) -> None:
    for name, param in left.state_dict().items():
        torch.testing.assert_close(param, right.state_dict()[name], msg=name)


def test_loss_is_the_mean_next_token_cross_entropy() -> None:
    model, batch = tiny_model(), tiny_batch()
    with torch.no_grad():
        logits = model(input_ids=batch[:, :-1], use_cache=False).logits
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())

    result, _ = run_step(model, micro_batch_size=1)

    assert result.loss == pytest.approx(expected.item(), rel=1e-5)


def test_accumulated_microbatches_match_one_full_batch() -> None:
    accumulated, full = tiny_model(), tiny_model()

    # Gradients, not weights: AdamW's first step magnifies rounding noise where the
    # true gradient is zero. Clipping is off so it cannot hide a scaling error.
    run_step(accumulated, micro_batch_size=1, clip_norm=1e9)
    run_step(full, micro_batch_size=4, clip_norm=1e9)

    for left, right in zip(accumulated.parameters(), full.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-4, atol=1e-6)


def test_loss_scale_does_not_change_the_update() -> None:
    scaled, plain = tiny_model(), tiny_model()

    run_step(scaled, loss_scale=1024.0)
    run_step(plain, loss_scale=1.0)

    assert_same_weights(scaled, plain)


def test_zero_learning_rate_leaves_weights_unchanged() -> None:
    model = tiny_model()
    before = copy.deepcopy(model)

    run_step(model, lr=0.0)

    assert_same_weights(model, before)


def test_gradients_are_clipped_and_the_norm_before_clipping_is_reported() -> None:
    model = tiny_model()

    result, _ = run_step(model, clip_norm=0.01)

    after = torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in model.parameters()]))
    assert result.grad_norm > 0.01
    assert after.item() == pytest.approx(0.01, rel=1e-3)


def test_overflow_skips_the_whole_optimizer_step() -> None:
    model = tiny_model()
    before = copy.deepcopy(model)

    result, optimizer = run_step(model, loss_scale=1e39)

    assert result.overflow
    assert not optimizer.state
    assert_same_weights(model, before)
