"""Settings of one E1b run, read from a YAML file."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PRECISIONS = ("fp16", "none")
POSITIVE = ("batch_size", "micro_batch_size", "record_len", "end_step", "model_every",
            "full_every", "initial_loss_scale", "scaled_loss_records", "loss_scale_window", "min_loss_scale",
            "loss_scale_hysteresis")


@dataclass(frozen=True)
class E1bConfig:
    model_name: str
    model_revision: str
    seed: int
    device: str
    autocast: str
    batch_size: int
    micro_batch_size: int
    record_len: int
    learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    total_steps: int
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    clip_norm: float
    initial_loss_scale: int
    scaled_loss_records: int  # records averaged on one device before scaling
    loss_scale_window: int
    min_loss_scale: int
    loss_scale_hysteresis: int
    end_step: int
    model_every: int
    early_model_steps: tuple[int, ...]
    full_every: int
    min_free_gb: int
    data_dir: str  # this and the other paths are relative to the SSD root
    idx_file: str
    shard_file: str
    checkpoint_dir: str
    log_dir: str


def _check_kinds(path: Path, data: dict) -> None:
    accepted = {int: (int,), float: (int, float), str: (str,)}
    for field in fields(E1bConfig):
        kinds = accepted.get(field.type, (list,))
        if not isinstance(data[field.name], kinds):
            raise ValueError(f"{path}: {field.name} has the wrong kind of value: "
                             f"{data[field.name]!r}")


def load_e1b_config(path: Path) -> E1bConfig:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(E1bConfig)}
    if set(data) != names:
        raise ValueError(f"{path}: missing {sorted(names - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    _check_kinds(path, data)
    for name in POSITIVE:
        if data[name] < 1:
            raise ValueError(f"{path}: {name} must be at least 1")
    if data["autocast"] not in PRECISIONS:
        raise ValueError(f"{path}: autocast must be one of {PRECISIONS}")
    return E1bConfig(**{**data, "early_model_steps": tuple(data["early_model_steps"])})
