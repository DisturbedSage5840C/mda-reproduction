"""Redo a few steps from a full checkpoint and compare their losses with the original log.

Saves no checkpoint. Exits non-zero if any loss differs by more than TOLERANCE.
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from run_e1b import ROOT, current_commit, load_model, scaler_from

from mdarepro import e1b_run
from mdarepro.e1b_config import load_e1b_config
from mdarepro.runlog import append_run

TOLERANCE = 1e-5
LOG = logging.getLogger(__name__)


def logged_losses(log_dir: Path) -> dict[int, float]:
    rows = [json.loads(line) for path in sorted(log_dir.glob("e1b-*.jsonl"))
            for line in path.read_text().splitlines()]
    return {row["data_step"]: row["loss"] for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    parser.add_argument("--from-step", required=True, type=int)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_e1b_config(args.config)
    original = logged_losses(args.ssd_root / cfg.log_dir)
    model, optimizer = e1b_run._build(cfg, load_model)
    saved = args.ssd_root / cfg.checkpoint_dir / "full" / f"step{args.from_step}.pt"
    progress = e1b_run._resume(saved, cfg, model, optimizer)
    redone, started = {}, time.monotonic()
    e1b_run.run_steps(
        model, optimizer, progress, scaler_from(cfg, progress.scaler),
        end_step=args.from_step + args.steps,
        schedule=e1b_run.LrSchedule(cfg.learning_rate, cfg.min_learning_rate,
                                    cfg.warmup_steps, cfg.total_steps),
        settings=e1b_run.StepSettings(cfg.clip_norm, cfg.micro_batch_size,
                                      e1b_run.DTYPES[cfg.autocast],
                                      cfg.scaled_loss_records),
        batch_at=e1b_run._batch_reader(cfg, args.ssd_root),
        on_step=lambda record, _: redone.update({record.data_step: record.loss}))
    differences = {step: loss - original[step] for step, loss in redone.items()}
    passed = len(differences) == args.steps and all(
        abs(d) <= TOLERANCE for d in differences.values())
    commit = current_commit(ROOT)
    append_run(ROOT / "runs" / "run_table.csv",
               run_id=f"resume-check-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
               commit=commit, config=f"configs/{args.config.name}", seed=cfg.seed,
               outcome="ok" if passed else "failed",
               wall_seconds=round(time.monotonic() - started, 1))
    LOG.info("from step %d, loss differences: %s, passed: %s",
             args.from_step, differences, passed)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
