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
    names = [f"blocks.{i}.attn.hook_pattern" for i in range(model.cfg.n_layers)]
    totals = torch.zeros(2, model.cfg.n_layers, model.cfg.n_heads, dtype=torch.float64)
    count = 0
    for batch in batches:
        _, cache = model.run_with_cache(batch.tokens.to(model.cfg.device),
                                        names_filter=names, return_type=None)
        for layer, name in enumerate(names):
            pattern = cache[name]  # [batch, head, dest, source]
            totals[0, layer] += induction_scores(
                pattern, batch.base_len, batch.offset).sum(dim=0).double().cpu()
            totals[1, layer] += previous_token_scores(pattern).sum(dim=0).double().cpu()
        count += batch.tokens.shape[0]
    if count == 0:
        raise ValueError("no sequences to score")
    means = totals / count
    return [HeadScore(layer, head, means[0, layer, head].item(), means[1, layer, head].item())
            for layer in range(model.cfg.n_layers) for head in range(model.cfg.n_heads)]
