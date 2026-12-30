"""One influence run: read the config, fit EK-FAC on the window, score every window sample."""

import csv
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import yaml

from mdarepro.influence import (FitPlan, Reader, fit_ekfac, precondition, probe_gradient,
                                score_samples)
from mdarepro.runlog import append_run

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class InfluenceConfig:
    reference_model: str
    checkpoint_dir: str  # relative to the SSD root
    device: str
    mode: str
    metric: str  # which of our head scores picks the target (Q15)
    paper_head: list[int]  # [layer, head]
    head_scores: str  # summary.csv of scripts/score_own.py
    head_scores_sequences: int
    window_start_step: int
    window_end_step: int  # exclusive; also the checkpoint influence is computed at (Q11)
    batch_size_data: int  # the training batch size, which turns steps into records
    seq_length: int
    ekfac_batch_size: int
    micro_batch_size: int
    chunk_batches: int
    score_chunk: int
    seed: int
    damping: float
    damping_alpha: float
    output_dir: str  # relative to the SSD root
    probes: dict[str, dict]


def load_influence_config(path: Path) -> InfluenceConfig:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(InfluenceConfig)}
    if set(data) != names:
        raise ValueError(f"{path}: missing {sorted(names - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    return InfluenceConfig(**data)


def target_head(cfg: InfluenceConfig, choice: str, root: Path) -> tuple[int, int]:
    """The paper's head, or the one scoring highest in our run at the window's end."""
    if choice == "paper":
        return cfg.paper_head[0], cfg.paper_head[1]
    if choice != "own":
        raise ValueError(f"head choice must be 'own' or 'paper', got {choice!r}")
    wanted = (str(cfg.window_end_step), "True", str(cfg.head_scores_sequences))
    with (Path(root) / cfg.head_scores).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["step"], row["bos"], row["n_sequences"]) == wanted:
                return (int(row[f"best_{cfg.metric}_layer"]),
                        int(row[f"best_{cfg.metric}_head"]))
    raise ValueError(f"{cfg.head_scores}: no head scores for step {cfg.window_end_step}")


def pin_probes(out_dir: Path, probes: dict[str, dict]) -> None:
    """Saved scores are only reusable for the probes that produced them."""
    path = Path(out_dir) / "probes.json"
    if path.exists():
        if json.loads(path.read_text()) != probes:
            raise ValueError(f"{path}: the probes changed since these scores were started")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(probes, indent=2, sort_keys=True))
    partial.replace(path)


def run_influence(config_path: Path, *, ssd_root: Path, root: Path, commit: str,
                  head_choice: str, limit: int | None, read: Reader,
                  load_model: Callable[[Path], object]) -> Path:
    """Fit, precondition each probe, score the window. Returns the score folder.

    `limit` scores only the first records of the window, into its own folder, for timing.
    """
    started = time.monotonic()
    cfg = load_influence_config(config_path)
    layer, head = target_head(cfg, head_choice, root)
    n_window = (cfg.window_end_step - cfg.window_start_step) * cfg.batch_size_data
    n_records = n_window if limit is None else min(limit, n_window)
    name = f"L{layer}H{head}" + ("" if limit is None else f"-first{n_records}")
    out_dir = Path(ssd_root) / cfg.output_dir / name
    plan = FitPlan(mode=cfg.mode, layer=layer, head=head, seq_length=cfg.seq_length,
                   first_record=cfg.window_start_step * cfg.batch_size_data,
                   n_records=n_records, batch_size=cfg.ekfac_batch_size,
                   micro_batch_size=cfg.micro_batch_size,
                   chunk_batches=cfg.chunk_batches, seed=cfg.seed, damping=cfg.damping,
                   damping_alpha=cfg.damping_alpha)
    pin_probes(out_dir, cfg.probes)
    checkpoint = Path(ssd_root) / cfg.checkpoint_dir / "model" / f"step{cfg.window_end_step}"
    model = load_model(checkpoint)
    ekfac = fit_ekfac(model, read, plan, out_dir / "ekfac")
    fitted = time.monotonic()
    LOG.info("EK-FAC fitted on %d records in %.1f s", n_records, fitted - started)
    vectors = {probe_name: precondition(ekfac, probe_gradient(model, plan, probe))
               for probe_name, probe in cfg.probes.items()}
    score_samples(model, read, plan, vectors, out_dir / "scores", cfg.score_chunk)
    LOG.info("scored %d records in %.1f s", n_records, time.monotonic() - fitted)
    append_run(Path(root) / "runs" / "run_table.csv",
               run_id=f"influence-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
               commit=commit, config=f"configs/{Path(config_path).name}", seed=cfg.seed,
               outcome="ok" if limit is None else f"ok, first {n_records} only",
               wall_seconds=round(time.monotonic() - started, 1))
    return out_dir / "scores"
