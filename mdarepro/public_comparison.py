"""Compare our early checkpoints with the public checkpoints of the same step."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch import nn

from mdarepro.compare import compare_weights, mean_next_token_loss
from mdarepro.loss_bands import load_slice
from mdarepro.runlog import append_run

LOG = logging.getLogger(__name__)
PublicLoader = Callable[[str, int], tuple[nn.Module, str]]  # (id, step) -> (model, revision)
OwnLoader = Callable[[Path], nn.Module]


@dataclass(frozen=True)
class ComparisonConfig:
    model: str
    steps: list[int]
    device: str
    batch_size: int
    seed: int
    checkpoint_dir: str  # relative to the SSD root
    slice_record: str
    slice_data: str
    output: str


def load_comparison_config(path: Path) -> ComparisonConfig:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(ComparisonConfig)}
    if set(data) != names:
        raise ValueError(f"{path}: missing {sorted(names - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    return ComparisonConfig(**data)


def _own_checkpoints(cfg: ComparisonConfig, ssd_root: Path) -> dict[int, Path]:
    paths = {s: Path(ssd_root) / cfg.checkpoint_dir / "model" / f"step{s}" for s in cfg.steps}
    missing = [p.name for p in paths.values() if not p.is_dir()]
    if missing:
        raise FileNotFoundError(f"own checkpoints not saved: {', '.join(missing)}")
    return paths


def _compare_step(cfg: ComparisonConfig, step: int, tokens: torch.Tensor,
                  initial: dict, own: nn.Module, public: nn.Module) -> dict:
    weights = compare_weights(own.state_dict(), public.state_dict(), initial)
    own_loss, public_loss = (
        mean_next_token_loss(m.to(cfg.device), tokens, batch_size=cfg.batch_size)
        for m in (own, public))
    LOG.info("step %d: own %.6f, public %.6f, max |dw| %.3g",
             step, own_loss, public_loss, weights.max_abs)
    return {"step": step, "own_loss": own_loss, "public_loss": public_loss,
            "loss_difference": own_loss - public_loss, **asdict(weights)}


def run_comparison(config_path: Path, *, ssd_root: Path, root: Path, commit: str,
                   load_public: PublicLoader, load_own: OwnLoader) -> dict:
    """Weights and held-out loss, ours against public, at each configured step."""
    started = time.monotonic()
    cfg = load_comparison_config(config_path)
    output = root / cfg.output
    if output.exists():  # checked before the long scoring, never overwritten
        raise FileExistsError(f"{output} exists; not replacing earlier results")
    own_paths = _own_checkpoints(cfg, ssd_root)
    record = json.loads((root / cfg.slice_record).read_text())
    tokens = load_slice(root / cfg.slice_data, record)
    initial_model, initial_revision = load_public(cfg.model, 0)
    initial = initial_model.state_dict()
    rows = []
    for step in cfg.steps:
        public, revision = load_public(cfg.model, step)
        row = _compare_step(cfg, step, tokens, initial, load_own(own_paths[step]), public)
        rows.append({**row, "public_revision": revision})
    result = {"model": cfg.model, "initial_revision": initial_revision,
              "slice_sha256": record["sha256"], "device": cfg.device, "precision": "fp32",
              "torch": torch.__version__, "commit": commit, "steps": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    append_run(root / "runs/run_table.csv",
               run_id=f"compare-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
               commit=commit, config=f"configs/{Path(config_path).name}",
               seed=cfg.seed, outcome="ok",
               wall_seconds=round(time.monotonic() - started, 1))
    return result
