"""Pinning the held-out slice through HTTP byte ranges."""

import hashlib
import json
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

from mdarepro.heldout import load_slice_config, pin_slice, run_pin
from mdarepro.http_source import http_source
from tests.test_pile_index import RECORD_LEN, _write_pair

PAYLOAD = bytes(range(100))
ROOT = Path(__file__).resolve().parents[1]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if match and self.path == "/ranged":
            first, last = int(match[1]), int(match[2])
            self.send_response(206)
            body = PAYLOAD[first : last + 1]
        else:
            self.send_response(200)
            body = PAYLOAD
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_only_the_requested_bytes_are_returned(server: str) -> None:
    assert http_source(f"{server}/ranged")(10, 5) == PAYLOAD[10:15]


def test_a_server_that_ignores_the_range_is_refused(server: str) -> None:
    with pytest.raises(OSError, match="range"):
        http_source(f"{server}/whole")(10, 5)


def test_the_slice_is_recorded_with_its_position_and_hash(tmp_path) -> None:
    idx, binary, tokens = _write_pair(tmp_path)
    expected = tokens[2 * RECORD_LEN : 5 * RECORD_LEN]

    records, info = pin_slice(idx, binary, first_record=2, n_records=3,
                              record_len=RECORD_LEN, shard_bytes=1000)

    assert np.array_equal(records, expected.reshape(3, RECORD_LEN))
    assert (info["first_record"], info["last_record"]) == (2, 4)
    assert (info["first_byte"], info["end_byte"]) == (20, 50)
    assert info["sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert info["max_token_id"] == int(expected.max())


def test_a_slice_reaching_past_the_first_shard_is_refused(tmp_path) -> None:
    idx, binary, _ = _write_pair(tmp_path)

    with pytest.raises(ValueError, match="shard"):
        pin_slice(idx, binary, first_record=2, n_records=3,
                  record_len=RECORD_LEN, shard_bytes=40)


def _config(tmp_path, **overrides) -> Path:
    values = {
        "dataset_url": "http://example.invalid/data",
        "idx_file": "tiny.idx",
        "shard_file": "tiny.bin",
        "shard_bytes": 1000,
        "first_record": 2,
        "n_records": 3,
        "record_len": RECORD_LEN,
        "seed": 1234,
        "data_path": "data/heldout/slice.bin",
        "record_path": "results/heldout/slice.json",
        **overrides,
    }
    path = tmp_path / "slice.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


def test_an_unknown_config_key_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="surprise"):
        load_slice_config(_config(tmp_path, surprise=1))


def test_the_project_config_points_at_the_batch_of_step_7000() -> None:
    cfg = load_slice_config(ROOT / "configs/heldout_slice.yaml")

    assert (cfg.first_record, cfg.n_records, cfg.record_len) == (7000 * 1024, 1024, 2049)


def test_pinning_writes_the_data_the_record_and_a_run_row(tmp_path) -> None:
    idx, binary, tokens = _write_pair(tmp_path)
    sources = {"tiny.idx": idx, "tiny.bin": binary}
    config_path = _config(tmp_path)

    run_pin(config_path, root=tmp_path, commit="abc123",
            source_for=lambda url: sources[url.rsplit("/", 1)[1]])

    record = json.loads((tmp_path / "results/heldout/slice.json").read_text())
    saved = (tmp_path / "data/heldout/slice.bin").read_bytes()
    assert hashlib.sha256(saved).hexdigest() == record["sha256"]
    assert (record["first_record"], record["commit"]) == (2, "abc123")
    assert ",abc123," in (tmp_path / "runs/run_table.csv").read_text()


def test_different_data_never_replaces_a_saved_slice(tmp_path) -> None:
    idx, binary, _ = _write_pair(tmp_path)
    sources = {"tiny.idx": idx, "tiny.bin": binary}
    saved = tmp_path / "data/heldout/slice.bin"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"earlier data")

    with pytest.raises(FileExistsError):
        run_pin(_config(tmp_path), root=tmp_path, commit="abc123",
                source_for=lambda url: sources[url.rsplit("/", 1)[1]])

    assert saved.read_bytes() == b"earlier data"
