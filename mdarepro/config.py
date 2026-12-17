"""Typed, validated experiment configs. Every experiment is script + config + seed."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class E0Config:
    model_name: str
    steps: tuple
    seed: int
    device: str
    prepend_bos: bool
    n_sequences: int
    min_len: int
    max_len: int
    vocab_low: int
    vocab_high: int
    output_dir: str
    bootstrap_resamples: int = 10_000


def load_e0_config(path):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(E0Config)}
    required = names - {"bootstrap_resamples"}
    if not required <= set(data) or not set(data) <= names:
        raise ValueError(f"{path}: missing {sorted(required - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    steps = data["steps"]
    if not steps or len(set(steps)) != len(steps) or min(steps) < 0:
        raise ValueError(f"{path}: steps must be unique non-negative integers, got {steps}")
    if data.get("bootstrap_resamples", 10_000) < 1:
        raise ValueError(f"{path}: bootstrap_resamples must be positive")
    return E0Config(**{**data, "steps": tuple(sorted(steps))})
