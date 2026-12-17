"""Induction and previous-token scores for every attention head of a model."""

from dataclasses import dataclass

import torch

from mdarepro.metrics import induction_scores, previous_token_scores


@dataclass(frozen=True)
class HeadScore:
    layer: int
    head: int
    induction: float
    prev_token: float


@torch.no_grad()
def score_heads(model, batches):
    """Return one HeadScore per head, averaging over sequences with equal weight."""
    sequence_scores = score_head_sequences(model, batches)
    means = sequence_scores.mean(dim=1)
    return [HeadScore(layer, head, means[0, layer, head].item(), means[1, layer, head].item())
            for layer in range(model.cfg.n_layers) for head in range(model.cfg.n_heads)]


@torch.no_grad()
def score_head_sequences(model, batches):
    """Return induction/previous-token scores with shape [2, sequence, layer, head]."""
    names = [f"blocks.{i}.attn.hook_pattern" for i in range(model.cfg.n_layers)]
    scores = []
    for batch in batches:
        _, cache = model.run_with_cache(batch.tokens.to(model.cfg.device),
                                        names_filter=names, return_type=None)
        batch_scores = torch.empty(
            2, batch.tokens.shape[0], model.cfg.n_layers, model.cfg.n_heads,
            dtype=torch.float64)
        for layer, name in enumerate(names):
            pattern = cache[name]  # [batch, head, dest, source]
            batch_scores[0, :, layer] = induction_scores(
                pattern, batch.base_len, batch.offset).double().cpu()
            batch_scores[1, :, layer] = previous_token_scores(pattern).double().cpu()
        scores.append(batch_scores)
    if not scores:
        raise ValueError("no sequences to score")
    return torch.cat(scores, dim=1)
