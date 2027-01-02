"""One E1b run: build or resume the model, train to `end_step`, save and record."""

import json
import logging
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mdarepro.e1b_config import E1bConfig, load_e1b_config
from mdarepro.e1b_loop import (LossScaler, StepRecord, StepSettings, run_steps,
                               save_due)
from mdarepro.e1b_plan import SavePlan, batch_at
from mdarepro.intervention import Deletion
from mdarepro.lr_schedule import LrSchedule
from mdarepro.pile_index import file_source
from mdarepro.resume import Progress, load_resume
from mdarepro.runlog import append_run
from mdarepro.training import decay_param_groups

LOG = logging.getLogger(__name__)
DTYPES = {"fp16": torch.float16, "none": None}
# Settings a resumed run may change: how far to go, and housekeeping.
# (checkpoint_dir too: a branch resumes a copy of a baseline checkpoint.)
MAY_CHANGE_ON_RESUME = ("end_step", "min_free_gb", "log_dir", "checkpoint_dir")


def _check_room(ssd_root: Path, min_free_gb: int) -> None:
    free = shutil.disk_usage(ssd_root).free / 1e9
    if free < min_free_gb:
        raise RuntimeError(f"{ssd_root}: {free:.0f} GB free, the run needs {min_free_gb}")


def _batch_reader(cfg: E1bConfig, ssd_root: Path) -> Callable[[int], torch.Tensor]:
    data = ssd_root / cfg.data_dir
    idx, binary = file_source(data / cfg.idx_file), file_source(data / cfg.shard_file)
    return lambda step: batch_at(idx, binary, step, cfg.batch_size, cfg.record_len)


def _build(cfg: E1bConfig, load_model: Callable[[E1bConfig], nn.Module]
           ) -> tuple[nn.Module, torch.optim.Optimizer]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = load_model(cfg).to(cfg.device).train()
    optimizer = torch.optim.AdamW(decay_param_groups(model, cfg.weight_decay),
                                  lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2),
                                  eps=cfg.eps)
    return model, optimizer


def _step_of(path: Path) -> int:
    return int(path.stem.removeprefix("step"))


def _resume(saved: Path | None, cfg: E1bConfig, model: nn.Module,
            optimizer: torch.optim.Optimizer, deletion: Deletion | None) -> Progress:
    """Load `saved` into the model and optimizer, or start from nothing."""
    if saved is None:
        return Progress(0, 0, {})
    progress, metadata = load_resume(saved, model, optimizer)
    changed = sorted(name for name, value in asdict(cfg).items()
                     if name not in MAY_CHANGE_ON_RESUME
                     and metadata["config"].get(name) != value)
    if changed:
        raise ValueError(f"{saved} was made with a different {', '.join(changed)}")
    _check_intervention(saved, cfg, metadata.get("intervention"), progress, deletion)
    if progress.data_step >= cfg.end_step:
        raise ValueError(f"{saved} is already at step {progress.data_step}")
    return progress


def _check_intervention(saved: Path, cfg: E1bConfig, made_with: str | None,
                        progress: Progress, deletion: Deletion | None) -> None:
    """A run keeps its intervention; a baseline may start one if it is not too late."""
    wanted = None if deletion is None else deletion.digest
    if made_with == wanted:
        return
    trained = progress.data_step * cfg.batch_size
    if made_with is None and deletion.dropped[0] >= trained:
        return
    raise ValueError(f"{saved}: intervention is {made_with}, the run asks for {wanted}")


def _set_aside(run_dir: Path, after: int, run_id: str) -> None:
    """Rename model checkpoints newer than step `after`. Nothing is deleted."""
    for folder in list(run_dir.glob("model/step*")):
        if ".superseded-" not in folder.name and _step_of(folder) > after:
            folder.rename(folder.with_name(f"{folder.name}.superseded-{run_id}"))


def _train(cfg: E1bConfig, model: nn.Module, optimizer: torch.optim.Optimizer,
           progress: Progress, scaler: LossScaler, *, batch: Callable[[int], torch.Tensor],
           log_path: Path, metadata: dict, measure: Callable[[], dict],
           run_dir: Path, deletion: Deletion | None) -> None:
    plan = SavePlan(cfg.model_every, cfg.early_model_steps, cfg.full_every)

    def on_step(record: StepRecord, after: Progress) -> None:
        with log_path.open("a") as handle:
            handle.write(json.dumps({**asdict(record), **measure()}) + "\n")
        LOG.info("step %d loss %.4f overflow %s %.1f s", record.data_step, record.loss,
                 record.overflow, record.seconds)
        save_due(run_dir, after, cfg.end_step, plan, model, optimizer, metadata)

    if progress.data_step == 0:
        save_due(run_dir, progress, cfg.end_step, plan, model, optimizer, metadata)
    run_steps(model, optimizer, progress, scaler, end_step=cfg.end_step,
              schedule=LrSchedule(cfg.learning_rate, cfg.min_learning_rate,
                                  cfg.warmup_steps, cfg.total_steps),
              settings=StepSettings(cfg.clip_norm, cfg.micro_batch_size,
                                    DTYPES[cfg.autocast], cfg.scaled_loss_records),
              batch_at=batch, on_step=on_step,
              keep_at=lambda step: deletion and deletion.keep(step, cfg.batch_size))


def run_e1b(config_path: Path, *, ssd_root: Path, root: Path, commit: str,
            load_model: Callable[[E1bConfig], nn.Module],
            scaler_from: Callable[[dict], LossScaler],
            measure: Callable[[], dict], deletion: Deletion | None = None) -> None:
    """Run the config to its end step, resuming from the newest full checkpoint."""
    cfg = load_e1b_config(config_path)
    ssd_root = Path(ssd_root)
    _check_room(ssd_root, cfg.min_free_gb)
    batch = _batch_reader(cfg, ssd_root)
    batch(cfg.end_step - 1)  # fail now, not days in, if the data ends early
    model, optimizer = _build(cfg, load_model)
    run_dir = ssd_root / cfg.checkpoint_dir
    saved = max(run_dir.glob("full/step*.pt"), key=_step_of, default=None)
    progress = _resume(saved, cfg, model, optimizer, deletion)
    scaler = scaler_from(progress.scaler)  # everything above this writes nothing

    run_id = f"e1b-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    _set_aside(run_dir, progress.data_step if saved else -1, run_id)
    log_dir = ssd_root / cfg.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    # Only a run with an intervention records one, so baseline files stay as they were.
    changes = {} if deletion is None else {"intervention": deletion.digest}
    outcome, started = "failed", time.monotonic()
    try:
        _train(cfg, model, optimizer, progress, scaler, batch=batch, run_dir=run_dir,
               deletion=deletion, log_path=log_dir / f"{run_id}.jsonl", measure=measure,
               metadata={"config": asdict(cfg), "commit": commit,
                         "torch": str(torch.__version__), "run_id": run_id, **changes})
        outcome = "ok"
    except KeyboardInterrupt:
        outcome = "interrupted"
        raise
    finally:
        append_run(Path(root) / "runs" / "run_table.csv", run_id=run_id, commit=commit,
                   config=f"configs/{Path(config_path).name}", seed=cfg.seed,
                   outcome=outcome if deletion is None
                   else f"{outcome}, deletion {deletion.digest}", wall_seconds=round(time.monotonic() - started, 1))
