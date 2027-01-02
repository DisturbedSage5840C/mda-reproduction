"""The E1b retrain loop. The loss scaler is supplied by the caller (see Q16)."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import nn

from mdarepro.e1b_plan import SavePlan
from mdarepro.lr_schedule import LrSchedule
from mdarepro.resume import Progress, save_resume
from mdarepro.training import train_step


class LossScaler(Protocol):
    @property
    def scale(self) -> float: ...

    def updated(self, overflow: bool) -> "LossScaler": ...

    def state(self) -> dict: ...


@dataclass(frozen=True)
class StepSettings:
    clip_norm: float
    micro_batch_size: int
    autocast_dtype: torch.dtype | None
    scaled_loss_records: int | None = None


@dataclass(frozen=True)
class StepRecord:
    data_step: int  # batches consumed, this one included
    successful_steps: int
    lr: float
    loss: float
    grad_norm: float
    overflow: bool
    loss_scale: float  # the scale used for this step
    seconds: float


def run_steps(model: nn.Module, optimizer: torch.optim.Optimizer, progress: Progress,
              scaler: LossScaler, *, end_step: int, schedule: LrSchedule,
              settings: StepSettings, batch_at: Callable[[int], torch.Tensor],
              on_step: Callable[[StepRecord, Progress], None],
              keep_at: Callable[[int], torch.Tensor | None] = lambda _step: None
              ) -> tuple[Progress, LossScaler]:
    """Train from `progress.data_step` until `end_step` batches have been consumed."""
    for data_step in range(progress.data_step, end_step):
        lr = schedule.lr(progress.successful_steps)
        started = time.perf_counter()
        result = train_step(model, optimizer, batch_at(data_step), lr=lr,
                            loss_scale=scaler.scale, clip_norm=settings.clip_norm,
                            micro_batch_size=settings.micro_batch_size,
                            autocast_dtype=settings.autocast_dtype,
                            scaled_loss_records=settings.scaled_loss_records,
                            keep=keep_at(data_step))
        seconds = time.perf_counter() - started
        used_scale = scaler.scale
        scaler = scaler.updated(result.overflow)
        progress = Progress(data_step + 1,
                            progress.successful_steps + (not result.overflow),
                            scaler.state())
        on_step(StepRecord(progress.data_step, progress.successful_steps, lr, result.loss,
                           result.grad_norm, result.overflow, used_scale, seconds),
                progress)
    return progress, scaler


def save_due(run_dir: Path, progress: Progress, end_step: int, plan: SavePlan,
             model: nn.Module, optimizer: torch.optim.Optimizer, metadata: dict) -> None:
    """Write what the plan asks for after `progress.data_step`. Nothing is replaced."""
    step = progress.data_step
    if plan.saves_model(step):
        target = run_dir / "model" / f"step{step}"
        if target.exists():
            raise FileExistsError(f"model checkpoint already exists: {target}")
        model.save_pretrained(target)
    # The last step is always resumable, whatever the grid says.
    if plan.saves_full(step) or step == end_step:
        save_resume(run_dir / "full" / f"step{step}.pt", model, optimizer, progress,
                    metadata)
