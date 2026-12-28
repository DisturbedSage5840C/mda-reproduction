"""Download the official data files to the SSD and check them against the Hub."""

import hashlib
import json
import logging
import shutil
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path

import yaml

from mdarepro.runlog import append_run

LOG = logging.getLogger(__name__)
Stream = Callable[[str, int], Iterator[bytes]]
URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
HASH_CHUNK = 8 * 1024 * 1024
MAX_STALLS = 10
RETRY_SECONDS = 10
SPARE_BYTES = 10**9


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _fetch(url: str, part: Path, size: int, stream: Stream, pause: float) -> None:
    """Append to `part` until it holds `size` bytes, reconnecting as needed."""
    stalls = 0
    while (have := _size(part)) < size:
        try:
            with part.open("ab") as handle:
                for chunk in stream(url, have):
                    handle.write(chunk)
        except OSError as error:
            LOG.warning("%s: %s at byte %d", part.name, error, _size(part))
        stalls = 0 if _size(part) > have else stalls + 1
        if stalls >= MAX_STALLS:
            raise OSError(f"{url}: no progress after {stalls} attempts at byte {have}")
        if _size(part) < size:
            time.sleep(pause)


def _verify(path: Path, size: int, sha256: str) -> None:
    if _size(path) != size:
        raise ValueError(f"{path}: {_size(path)} bytes, expected {size}")
    actual = sha256_of(path)
    if actual != sha256:
        raise ValueError(f"{path}: sha256 {actual}, expected {sha256}")


def download(url: str, dest: Path, *, size: int, sha256: str, stream: Stream,
             pause: float = RETRY_SECONDS) -> None:
    """Fetch `url` into `dest`, resuming a partial file. Nothing is deleted."""
    if dest.exists():
        _verify(dest, size, sha256)
        return
    part = dest.with_name(f"{dest.name}.part")
    _fetch(url, part, size, stream, pause)
    _verify(part, size, sha256)
    part.rename(dest)


def _check_room(folder: Path, files: list[dict]) -> None:
    missing = sum(item["size"] - _size(folder / item["name"])
                  - _size(folder / f"{item['name']}.part")
                  for item in files if not (folder / item["name"]).exists())
    free = shutil.disk_usage(folder).free
    if free < missing + SPARE_BYTES:
        raise RuntimeError(f"{folder}: {free} bytes free, {missing} still to fetch")


def run_stage(config_path: Path, *, ssd_root: Path, root: Path, commit: str,
              stream: Stream) -> dict:
    """Fetch every file the config pins, then write the manifest."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    folder = Path(ssd_root) / cfg["data_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    _check_room(folder, cfg["files"])
    run_id = f"stage-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    outcome, started = "failed", time.monotonic()
    try:
        for item in cfg["files"]:
            url = URL.format(repo=cfg["repo"], revision=cfg["revision"],
                             name=item["name"])
            download(url, folder / item["name"], size=item["size"],
                     sha256=item["sha256"], stream=stream)
            LOG.info("verified %s", item["name"])
        manifest = {"repo": cfg["repo"], "revision": cfg["revision"],
                    "files": cfg["files"], "run_id": run_id, "commit": commit}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        outcome = "ok"
    finally:
        append_run(Path(root) / "runs" / "run_table.csv", run_id=run_id, commit=commit,
                   config=f"configs/{Path(config_path).name}", seed=cfg["seed"],
                   outcome=outcome, wall_seconds=round(time.monotonic() - started, 1))
    return manifest
