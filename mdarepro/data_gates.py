"""Pre-training data gates: the shard bound and parity with the official reader."""

import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import numpy as np
import yaml

from mdarepro.pile_index import ByteSource, file_source, read_extent, read_records
from mdarepro.runlog import append_run


def check_shard_bound(idx: ByteSource, *, n_records: int, record_len: int,
                      shard_bytes: int) -> dict:
    """The first `n_records` must lie inside the first shard."""
    extent = read_extent(idx, 0, n_records, record_len)  # also proves contiguity
    if extent.end_byte > shard_bytes:
        raise ValueError(f"records end at byte {extent.end_byte}, past the first shard")
    return {"n_records": n_records, "first_byte": extent.first_byte,
            "end_byte": extent.end_byte, "shard_bytes": shard_bytes}


def check_batches(idx: ByteSource, binary: ByteSource, official, *, steps: list[int],
                  batch_size: int, record_len: int) -> dict[str, str]:
    """Each batch must be byte-identical to the official slice; returns SHA-256."""
    hashes = {}
    for step in steps:
        ours = read_records(idx, binary, step * batch_size, batch_size, record_len)
        theirs = np.asarray(official[step * batch_size:(step + 1) * batch_size])
        if (ours.shape, ours.dtype) != (theirs.shape, theirs.dtype) or (
                ours.tobytes() != theirs.tobytes()):
            raise ValueError(f"step {step}: batch differs from the official reader")
        hashes[str(step)] = hashlib.sha256(ours.tobytes()).hexdigest()
    return hashes


def load_official(path: Path, *, sha256: str) -> ModuleType:
    """Import the official reader only if it is byte-for-byte the reviewed file."""
    source = Path(path).read_bytes()  # hash and run these same bytes
    actual = hashlib.sha256(source).hexdigest()
    if actual != sha256:
        raise ValueError(f"{path}: sha256 {actual}, expected {sha256}")
    module = ModuleType("official_mmap_dataset")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)  # no .pyc lookup
    return module


def run_gates(config_path: Path, *, ssd_root: Path, official_dir: Path, root: Path,
              commit: str) -> dict:
    """Run both gates on the staged files and record the result."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    folder = Path(ssd_root) / cfg["data_dir"]
    idx_path, bin_path = folder / cfg["idx_file"], folder / cfg["shard_file"]
    run_id = f"gates-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    outcome, started = "failed", time.monotonic()
    try:
        module = load_official(Path(official_dir) / "mmap_dataset.py",
                               sha256=cfg["official_reader_sha256"])
        idx = file_source(idx_path)
        bound = check_shard_bound(
            idx, n_records=cfg["train_records"], record_len=cfg["record_len"],
            shard_bytes=bin_path.stat().st_size)
        with tempfile.TemporaryDirectory() as alias:  # official names, no copy
            (Path(alias) / "document.idx").symlink_to(idx_path.resolve())
            (Path(alias) / "document.bin").symlink_to(bin_path.resolve())
            official = module.MMapIndexedDataset(str(Path(alias) / "document"),
                                                 skip_warmup=True)
            batches = check_batches(
                idx, file_source(bin_path), official, steps=cfg["steps"],
                batch_size=cfg["batch_size"], record_len=cfg["record_len"])
        result = {"run_id": run_id, "commit": commit, "shard_bound": bound,
                  "official_reader_commit": cfg["official_reader_commit"],
                  "batch_sha256": batches}
        out = Path(root) / cfg["output"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        outcome = "ok"
    finally:
        append_run(Path(root) / "runs" / "run_table.csv", run_id=run_id, commit=commit,
                   config=f"configs/{Path(config_path).name}", seed=cfg["seed"],
                   outcome=outcome, wall_seconds=round(time.monotonic() - started, 1))
    return result
