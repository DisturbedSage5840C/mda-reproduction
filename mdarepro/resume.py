"""Full resumable checkpoints of the Pythia-14M retrain."""

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Progress:
    data_step: int  # global batches consumed, including skipped (overflow) ones
    successful_steps: int  # optimizer steps taken; drives the LR schedule
    scaler: dict  # loss-scaler state as plain numbers


def _capture_rng() -> dict:
    name, keys, position, has_gauss, cached = np.random.get_state()
    state = {"python": random.getstate(),
             "numpy": (name, keys.tolist(), position, has_gauss, cached),
             "torch": torch.get_rng_state()}
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict) -> None:
    name, keys, position, has_gauss, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def save_resume(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                progress: Progress, metadata: dict) -> None:
    """Write a new checkpoint file. An existing one is never replaced."""
    if path.exists():
        raise FileExistsError(f"checkpoint already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "progress": asdict(progress), "rng": _capture_rng(),
                "metadata": metadata}, partial)
    # Renaming last means a crash mid-write never leaves a truncated checkpoint.
    partial.rename(path)


def load_resume(path: Path, model: nn.Module,
                optimizer: torch.optim.Optimizer) -> tuple[Progress, dict]:
    """Load a checkpoint into `model` and `optimizer` and restore the RNG states."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    _restore_rng(saved["rng"])
    return Progress(**saved["progress"]), saved["metadata"]
