"""The fixed held-out slice of the official training stream (Gate A1)."""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from mdarepro.pile_index import ByteSource, read_extent, read_records
from mdarepro.runlog import append_run


@dataclass(frozen=True)
class SliceConfig:
    dataset_url: str
    idx_file: str
    shard_file: str
    shard_bytes: int
    first_record: int
    n_records: int
    record_len: int
    seed: int
    data_path: str
    record_path: str


def load_slice_config(path: Path) -> SliceConfig:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    names = {f.name for f in fields(SliceConfig)}
    if set(data) != names:
        raise ValueError(f"{path}: missing {sorted(names - set(data))}, "
                         f"unknown {sorted(set(data) - names)}")
    return SliceConfig(**data)


def pin_slice(idx: ByteSource, binary: ByteSource, *, first_record: int, n_records: int,
              record_len: int, shard_bytes: int) -> tuple[np.ndarray, dict]:
    """Read the slice and describe exactly which data it is."""
    extent = read_extent(idx, first_record, n_records, record_len)
    if extent.end_byte > shard_bytes:
        raise ValueError(f"slice ends at byte {extent.end_byte}, past the first shard "
                         f"({shard_bytes} bytes)")
    records = read_records(idx, binary, first_record, n_records, record_len)
    info = {
        "first_record": first_record,
        "last_record": first_record + n_records - 1,
        "record_len": record_len,
        "first_byte": extent.first_byte,
        "end_byte": extent.end_byte,
        "dtype": str(extent.dtype),
        "sha256": hashlib.sha256(records.tobytes()).hexdigest(),
        "max_token_id": int(records.max()),
    }
    return records, info


def _save_once(path: Path, payload: bytes) -> None:
    """Write new data, or accept an identical file; never replace different data."""
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"{path} holds different data; not replacing it")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def run_pin(config_path: Path, *, root: Path, commit: str,
            source_for: Callable[[str], ByteSource]) -> dict:
    """Fetch the configured slice, store it, record what it is and log the run."""
    started = time.monotonic()
    cfg = load_slice_config(config_path)
    records, info = pin_slice(
        source_for(f"{cfg.dataset_url}/{cfg.idx_file}"),
        source_for(f"{cfg.dataset_url}/{cfg.shard_file}"),
        first_record=cfg.first_record, n_records=cfg.n_records,
        record_len=cfg.record_len, shard_bytes=cfg.shard_bytes,
    )
    _save_once(root / cfg.data_path, records.tobytes())
    record = {**info, "dataset_url": cfg.dataset_url, "idx_file": cfg.idx_file,
              "shard_file": cfg.shard_file, "commit": commit}
    record_path = root / cfg.record_path
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    append_run(root / "runs/run_table.csv",
               run_id=f"heldout-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
               commit=commit, config=f"configs/{Path(config_path).name}",
               seed=cfg.seed, outcome="ok",
               wall_seconds=round(time.monotonic() - started, 1))
    return record
