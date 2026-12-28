"""Gate A: head scores and held-out loss of our own saved checkpoints."""

import csv
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from mdarepro.compare import mean_next_token_loss
from mdarepro.e0 import bootstrap_mean_intervals
from mdarepro.head_scores import score_head_sequences
from mdarepro.runlog import append_run
from mdarepro.sequences import random_token_batches, repeated_random_batches

LOG = logging.getLogger(__name__)
# checkpoint folder -> (model for attention patterns, model for the loss)
ModelLoader = Callable[[Path], tuple]
METRICS = ("induction", "prev_token", "prev_token_duplicated")


@dataclass(frozen=True)
class OwnScoringConfig:
    reference_model: str
    checkpoint_dir: str  # relative to the SSD root
    device: str
    seed: int
    n_sequences: list[int]
    min_len: int
    max_len: int
    vocab_low: int
    vocab_high: int
    bos_token_id: int
    bootstrap_resamples: int
    paper_induction: list[int]  # [layer, head]
    paper_prev_token: list[int]
    loss_batch_size: int
    slice_record: str
    slice_data: str
    output_dir: str


def load_own_scoring_config(path: Path) -> OwnScoringConfig:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(OwnScoringConfig)}
    if set(data) != names:
        raise ValueError(f"{path}: missing {sorted(names - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    return OwnScoringConfig(**data)


def saved_steps(run_dir: Path) -> list[int]:
    steps = sorted(int(p.name.removeprefix("step"))
                   for p in Path(run_dir).glob("model/step*") if p.is_dir())
    if not steps:
        raise FileNotFoundError(f"{run_dir}: no model checkpoints")
    return steps


def _probes(cfg: OwnScoringConfig, n: int, bos: bool) -> tuple[list, list]:
    """The repeated and the i.i.d. random probe sets, the same draws as E1a."""
    kwargs = {"n_sequences": n, "min_len": cfg.min_len, "max_len": cfg.max_len,
              "vocab_low": cfg.vocab_low, "vocab_high": cfg.vocab_high,
              "bos_token_id": cfg.bos_token_id if bos else None, "seed": cfg.seed}
    return repeated_random_batches(**kwargs), random_token_batches(**kwargs)


def _score_heads(cfg: OwnScoringConfig, model, n: int, bos: bool) -> tuple[list, dict]:
    """Rows for every head, and the summary row for the best and the paper's heads."""
    repeated, random = _probes(cfg, n, bos)
    on_repeated = score_head_sequences(model, repeated)
    on_random = score_head_sequences(model, random)
    scores = torch.stack((on_repeated[0], on_random[1], on_repeated[1]))
    means = scores.mean(dim=1).numpy()
    bounds = bootstrap_mean_intervals(scores, n_resamples=cfg.bootstrap_resamples,
                                      seed=cfg.seed).numpy()
    heads = []
    for layer, head in np.ndindex(means.shape[1:]):
        row = {"layer": layer, "head": head}
        for i, metric in enumerate(METRICS):
            row |= {metric: means[i, layer, head],
                    f"{metric}_ci_low": bounds[i, 0, layer, head],
                    f"{metric}_ci_high": bounds[i, 1, layer, head]}
        heads.append(row)
    summary = {}
    for i, metric in enumerate(METRICS):
        # argmax takes the first maximum: lower layer, then lower head (Q15)
        layer, head = np.unravel_index(np.argmax(means[i]), means[i].shape)
        summary |= {f"best_{metric}_layer": layer, f"best_{metric}_head": head,
                    f"best_{metric}": means[i, layer, head]}
    summary["paper_induction"] = means[0][tuple(cfg.paper_induction)]
    summary["paper_prev_token"] = means[1][tuple(cfg.paper_prev_token)]
    return heads, summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_own_scoring(config_path: Path, *, ssd_root: Path, root: Path, commit: str,
                    load_model: ModelLoader, tokens: torch.Tensor) -> None:
    """Score every saved checkpoint, write three tables and log the run."""
    started = time.monotonic()
    cfg = load_own_scoring_config(config_path)
    out_dir = Path(root) / cfg.output_dir
    if out_dir.exists() and any(out_dir.glob("*.csv")):  # before the long scoring
        raise FileExistsError(f"{out_dir} has results; not replacing them")
    run_dir = Path(ssd_root) / cfg.checkpoint_dir
    heads, summaries, losses = [], [], []
    for step in saved_steps(run_dir):
        model, loss_model = load_model(run_dir / "model" / f"step{step}")
        loss = mean_next_token_loss(loss_model.to(cfg.device), tokens,
                                    batch_size=cfg.loss_batch_size)
        losses.append({"step": step, "loss": loss})
        for n in cfg.n_sequences:
            for bos in (True, False):
                key = {"step": step, "bos": bos, "n_sequences": n}
                head_rows, summary = _score_heads(cfg, model, n, bos)
                heads.extend(key | row for row in head_rows)
                summaries.append(key | summary)
        LOG.info("step %d: loss %.4f", step, loss)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "head_scores.csv", heads)
    _write_csv(out_dir / "summary.csv", summaries)
    _write_csv(out_dir / "losses.csv", losses)
    append_run(Path(root) / "runs" / "run_table.csv",
               run_id=f"ownscores-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
               commit=commit, config=f"configs/{Path(config_path).name}", seed=cfg.seed,
               outcome="ok", wall_seconds=round(time.monotonic() - started, 1))
