"""Compare our weights and loss with the public Pythia checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from mdarepro.training import next_token_loss


@dataclass(frozen=True)
class WeightComparison:
    max_abs: float
    rms: float
    changed_fraction: float  # elements that differ after rounding to fp16
    relative_to_movement: float | None  # |own - public| / |public - initial|
    worst_tensor: str


def compare_weights(own: Mapping[str, torch.Tensor], public: Mapping[str, torch.Tensor],
                    initial: Mapping[str, torch.Tensor]) -> WeightComparison:
    """Differences after rounding ours to fp16, the precision the public files use."""
    names = [n for n, t in public.items() if t.is_floating_point()]
    if set(names) != {n for n, t in own.items() if t.is_floating_point()}:
        raise ValueError("tensor names differ between our and the public weights")
    diffs, moves = {}, []
    for name in names:
        target = public[name].cpu().float()
        diffs[name] = own[name].detach().cpu().half().float() - target
        moves.append((target - initial[name].cpu().float()).flatten())
    flat = torch.cat([d.flatten() for d in diffs.values()]).double()
    movement = torch.cat(moves).double().norm().item()
    return WeightComparison(
        max_abs=flat.abs().max().item(),
        rms=flat.square().mean().sqrt().item(),
        changed_fraction=(flat != 0).double().mean().item(),
        relative_to_movement=flat.norm().item() / movement if movement else None,
        worst_tensor=max(diffs, key=lambda n: diffs[n].abs().max().item()))


@torch.no_grad()
def mean_next_token_loss(model: nn.Module, tokens: torch.Tensor, *, batch_size: int,
                         autocast_dtype: torch.dtype | None = None) -> float:
    """Mean next-token cross-entropy over all of `tokens`, without touching the model."""
    was_training = model.training
    model.eval()
    total = sum(next_token_loss(model, batch, autocast_dtype).item() * len(batch)
                for batch in tokens.split(batch_size))
    model.train(was_training)
    return total / len(tokens)
