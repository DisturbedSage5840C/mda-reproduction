"""Optimizer setup and one training step of the Pythia-14M retrain (GPT-NeoX v1.0)."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float  # unscaled, before clipping
    overflow: bool  # True: no optimizer step was taken


def next_token_loss(model: nn.Module, tokens: torch.Tensor,
                    autocast_dtype: torch.dtype | None,
                    keep: torch.Tensor | None = None) -> torch.Tensor:
    """Mean next-token cross-entropy of token records, on the model's device.

    `keep` weights each record's loss; the mean is still over all records.
    """
    device = next(model.parameters()).device
    tokens = tokens.long().to(device)
    with torch.autocast(device.type, dtype=autocast_dtype,
                        enabled=autocast_dtype is not None):
        logits = model(input_ids=tokens[:, :-1], use_cache=False).logits
    logits, targets = logits.float().flatten(0, 1), tokens[:, 1:].flatten()
    if keep is None:
        return functional.cross_entropy(logits, targets)
    losses = functional.cross_entropy(logits, targets, reduction="none")
    return (losses.view(len(tokens), -1).mean(1) * keep.to(device)).mean()


def accumulate_gradients(model: nn.Module, batch: torch.Tensor, *, loss_scale: float,
                         micro_batch_size: int, autocast_dtype: torch.dtype | None,
                         keep: torch.Tensor | None = None) -> float:
    """Backpropagate the scaled mean next-token loss of `batch`, a microbatch at a time."""
    device = next(model.parameters()).device
    total = torch.zeros((), device=device)
    weights = None if keep is None else keep.split(micro_batch_size)
    for i, micro in enumerate(batch.split(micro_batch_size)):
        loss = next_token_loss(model, micro, autocast_dtype,
                               None if weights is None else weights[i])
        share = loss * (len(micro) / len(batch))
        (share * loss_scale).backward()
        total += share.detach()
    return total.item()


def train_step(model: nn.Module, optimizer: torch.optim.Optimizer, batch: torch.Tensor,
               *, lr: float, loss_scale: float, clip_norm: float, micro_batch_size: int,
               autocast_dtype: torch.dtype | None = None,
               keep: torch.Tensor | None = None,
               scaled_loss_records: int | None = None) -> StepResult:
    """One global-batch step. A non-finite gradient skips the whole optimizer step.

    The official run applies the loss scale to each device's mean over
    `scaled_loss_records` records, not to the global-batch mean. fp16 rounding
    depends on this; the update in exact arithmetic does not.
    """
    devices = len(batch) / (scaled_loss_records or len(batch))
    backward_scale = loss_scale * devices
    optimizer.zero_grad(set_to_none=True)
    loss = accumulate_gradients(model, batch, loss_scale=backward_scale,
                                micro_batch_size=micro_batch_size,
                                autocast_dtype=autocast_dtype, keep=keep)
    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(backward_scale)
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip_norm).item()
    overflow = not math.isfinite(grad_norm)
    if not overflow:
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
    return StepResult(loss, grad_norm, overflow)


def decay_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Two AdamW groups: decayed, then LayerNorm parameters and biases.

    Same rule as GPT-NeoX `get_params_for_weight_decay_optimization`.
    """
    named = [(isinstance(module, nn.LayerNorm) or name == "bias", param)
             for module in model.modules()
             for name, param in module.named_parameters(recurse=False)]
    return [{"params": [p for skip, p in named if not skip], "weight_decay": weight_decay},
            {"params": [p for skip, p in named if skip], "weight_decay": 0.0}]
