"""E0: head scores of public checkpoints across training (roadmap Phase 0)."""

import csv
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from mdarepro.head_scores import HeadScore, score_head_sequences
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
    sequence_scores_by_step = []
    for step in cfg.steps:
        model = load_model(cfg.model_name, step, cfg.device)
        sequence_scores = score_head_sequences(model, batches)
        sequence_scores_by_step.append(sequence_scores.numpy())
        means = sequence_scores.mean(dim=1)
        intervals = bootstrap_mean_intervals(
            sequence_scores, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed)
        scores = [HeadScore(layer, head, means[0, layer, head].item(), means[1, layer, head].item())
                  for layer in range(model.cfg.n_layers) for head in range(model.cfg.n_heads)]
        for score in scores:
            row = {"step": step, **asdict(score)}
            row.update({
                "induction_ci_low": intervals[0, 0, score.layer, score.head].item(),
                "induction_ci_high": intervals[0, 1, score.layer, score.head].item(),
                "prev_token_ci_low": intervals[1, 0, score.layer, score.head].item(),
                "prev_token_ci_high": intervals[1, 1, score.layer, score.head].item(),
            })
            rows.append(row)
        print(f"scored step {step}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "per_sequence_scores.npz", steps=np.asarray(cfg.steps),
                        induction=np.stack([s[0] for s in sequence_scores_by_step]),
                        prev_token=np.stack([s[1] for s in sequence_scores_by_step]))
    with (out_dir / "head_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_head_scores(rows, out_dir / "head_scores.png")


def bootstrap_mean_intervals(sequence_scores, *, n_resamples, seed, confidence=0.95):
    """Percentile intervals for per-head means, resampling sequences with replacement.

    `sequence_scores` is `[metric, sequence, layer, head]`; the result is
    `[metric, bound(low/high), layer, head]`.  Resampling is chunked so the
    1,000-sequence robustness run does not allocate a large bootstrap tensor.
    """
    if sequence_scores.ndim != 4 or sequence_scores.shape[1] == 0:
        raise ValueError("expected nonempty [metric, sequence, layer, head] scores")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    n_sequences = sequence_scores.shape[1]
    generator = torch.Generator().manual_seed(seed)
    means = []
    for start in range(0, n_resamples, 100):
        indices = torch.randint(0, n_sequences, (min(100, n_resamples - start), n_sequences),
                                generator=generator)
        means.append(sequence_scores[:, indices].mean(dim=2))
    bootstrap_means = torch.cat(means, dim=1)
    alpha = (1 - confidence) / 2
    quantiles = torch.tensor([alpha, 1 - alpha], dtype=bootstrap_means.dtype)
    return torch.quantile(bootstrap_means, quantiles, dim=1).movedim(0, 1)
