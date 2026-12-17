"""Gate A1: the pinned held-out slice and the public-run loss band."""

import csv
import hashlib
import io
import json
import logging
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from mdarepro.compare import mean_next_token_loss
from mdarepro.runlog import append_run

LOG = logging.getLogger(__name__)
ModelLoader = Callable[[str, int], tuple[nn.Module, str]]  # (id, step) -> (model, revision)


@dataclass(frozen=True)
class ScoringConfig:
    models: list[str]
    steps: list[int]
    device: str
    batch_size: int
    seed: int
    slice_record: str
    slice_data: str
    output_dir: str


def load_scoring_config(path: Path) -> ScoringConfig:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(ScoringConfig)}
    if set(data) != names:
        raise ValueError(f"{path}: missing {sorted(names - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    return ScoringConfig(**data)


def loss_band(values: list[float]) -> dict:
    """[min - SD, max + SD] over the public runs (SPEC Gate A), with sample SD."""
    sd = statistics.stdev(values)
    low, high = min(values), max(values)
    return {"n": len(values), "mean": statistics.fmean(values), "sd": sd,
            "min": low, "max": high, "low": low - sd, "high": high + sd}


def load_slice(path: Path, record: dict) -> torch.Tensor:
    """The saved slice as (records, tokens), only if it is byte-for-byte the recorded one."""
    payload = Path(path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != record["sha256"]:
        raise ValueError(f"{path}: SHA-256 {digest} is not the recorded {record['sha256']}")
    tokens = np.frombuffer(payload, dtype=record["dtype"]).astype(np.int64)
    return torch.from_numpy(tokens.reshape(-1, record["record_len"]))


def score_checkpoints(cfg: ScoringConfig, tokens: torch.Tensor,
                      load_model: ModelLoader) -> list[dict]:
    """Held-out loss of every configured checkpoint, in fp32 without autocast."""
    rows = []
    for model_id in cfg.models:
        for step in cfg.steps:
            model, revision = load_model(model_id, step)
            loss = mean_next_token_loss(model.to(cfg.device), tokens,
                                        batch_size=cfg.batch_size)
            LOG.info("%s step %d: loss %.6f", model_id, step, loss)
            rows.append({"model": model_id, "step": step, "loss": loss,
                         "revision": revision})
    return rows


def _as_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def run_scoring(config_path: Path, *, root: Path, commit: str,
                load_model: ModelLoader) -> dict:
    """Score the public runs, write the losses and bands, and log the run."""
    started = time.monotonic()
    cfg = load_scoring_config(config_path)
    losses_path = root / cfg.output_dir / "losses.csv"
    if losses_path.exists():  # checked before the long scoring, never overwritten
        raise FileExistsError(f"{losses_path} exists; not replacing earlier results")
    record = json.loads((root / cfg.slice_record).read_text())
    tokens = load_slice(root / cfg.slice_data, record)
    rows = score_checkpoints(cfg, tokens, load_model)
    bands = {
        "slice_sha256": record["sha256"], "device": cfg.device, "precision": "fp32",
        "torch": torch.__version__, "commit": commit,
        "bands": {str(step): loss_band([r["loss"] for r in rows if r["step"] == step])
                  for step in cfg.steps},
    }
    losses_path.parent.mkdir(parents=True, exist_ok=True)
    losses_path.write_text(_as_csv(rows))
    (losses_path.parent / "bands.json").write_text(json.dumps(bands, indent=2) + "\n")
    append_run(root / "runs/run_table.csv",
               run_id=f"lossbands-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
               commit=commit, config=f"configs/{Path(config_path).name}",
               seed=cfg.seed, outcome="ok",
               wall_seconds=round(time.monotonic() - started, 1))
    return bands
