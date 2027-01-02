"""Does one backend compute the same training gradient as another?"""

import torch
from torch import nn

from mdarepro.training import next_token_loss


def loss_and_gradients(model: nn.Module, tokens: torch.Tensor,
                       autocast_dtype: torch.dtype | None
                       ) -> tuple[float, dict[str, torch.Tensor]]:
    """Loss and per-parameter gradient of one batch, returned on the CPU."""
    model.zero_grad(set_to_none=True)
    loss = next_token_loss(model, tokens, autocast_dtype)
    loss.backward()
    grads = {name: p.grad.detach().cpu().double()
             for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return loss.item(), grads


def _relative(reference: torch.Tensor, other: torch.Tensor) -> float:
    return ((other - reference).norm() / reference.norm()).item()


def compare_gradients(reference: dict[str, torch.Tensor],
                      other: dict[str, torch.Tensor]) -> dict:
    if reference.keys() != other.keys():
        raise ValueError("the two gradients cover different parameters")
    flat_a = torch.cat([reference[n].flatten() for n in reference])
    flat_b = torch.cat([other[n].flatten() for n in reference])
    each = {n: _relative(reference[n], other[n]) for n in reference}
    worst = max(each, key=each.get)
    return {"relative_difference": _relative(flat_a, flat_b),
            "cosine": torch.nn.functional.cosine_similarity(flat_a, flat_b, dim=0).item(),
            "worst_parameter": worst,
            "worst_relative_difference": each[worst]}
