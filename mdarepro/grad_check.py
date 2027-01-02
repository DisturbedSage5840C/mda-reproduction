"""Does one backend compute the same training gradient as another?"""

import torch
from torch import nn

from mdarepro.training import accumulate_gradients


def loss_and_gradients(model: nn.Module, tokens: torch.Tensor,
                       autocast_dtype: torch.dtype | None, *, loss_scale: float,
                       batch_size: int) -> tuple[float, dict[str, torch.Tensor]]:
    """Loss and gradient of some records, scaled as they are inside a training step.

    Training backpropagates one record at a time, each weighted 1 / `batch_size`
    and multiplied by the loss scale. The gradient is returned unscaled, on the CPU.
    """
    model.zero_grad(set_to_none=True)
    scale = loss_scale * len(tokens) / batch_size
    loss = accumulate_gradients(model, tokens, loss_scale=scale, micro_batch_size=1,
                                autocast_dtype=autocast_dtype)
    grads = {name: p.grad.detach().cpu().double() / scale
             for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return loss, grads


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
