"""Optimizer groups and one accumulated training step, on a tiny GPT-NeoX."""

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from mdarepro.training import decay_param_groups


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
