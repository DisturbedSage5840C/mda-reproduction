"""E0: head scores of public checkpoints across training (roadmap Phase 0)."""

import csv
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from mdarepro.head_scores import score_heads
from mdarepro.plots import plot_head_scores
from mdarepro.runlog import append_run
from mdarepro.sequences import repeated_random_batches


def run_e0(cfg, *, config_path, root, load_model, commit, bos_token_id):
    """Score every head at every configured step; always record the run."""
    root = Path(root)
    started = time.monotonic()
    run_id = f"e0-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    outcome = "failed: interrupted"
    try:
        _score_steps(cfg, root / cfg.output_dir, load_model, bos_token_id)
        outcome = "ok"
    except Exception as error:
        outcome = f"failed: {type(error).__name__}: {error}"
        raise
    finally:
        append_run(root / "runs" / "run_table.csv", run_id=run_id, commit=commit,
                   config=str(config_path), seed=cfg.seed, outcome=outcome,
                   wall_seconds=round(time.monotonic() - started, 1))


def _score_steps(cfg, out_dir, load_model, bos_token_id):
    batches = repeated_random_batches(
        n_sequences=cfg.n_sequences, min_len=cfg.min_len, max_len=cfg.max_len,
        vocab_low=cfg.vocab_low, vocab_high=cfg.vocab_high,
        bos_token_id=bos_token_id if cfg.prepend_bos else None, seed=cfg.seed)
    rows = []
    for step in cfg.steps:
        model = load_model(cfg.model_name, step, cfg.device)
        rows += [{"step": step, **asdict(score)} for score in score_heads(model, batches)]
        print(f"scored step {step}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "head_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_head_scores(rows, out_dir / "head_scores.png")
