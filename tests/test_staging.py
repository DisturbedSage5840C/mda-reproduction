import hashlib
import json

import pytest
import yaml

from mdarepro.staging import download, run_stage

DATA = bytes(range(256)) * 40
SHA = hashlib.sha256(DATA).hexdigest()


def server(payload, *, drop_after=None, calls=None):
    """A fake byte-range server, optionally cutting the first connection short."""
    state = {"drop": drop_after}

    def stream(url, offset):
        if calls is not None:
            calls.append(offset)
        limit, state["drop"] = state["drop"], None
        yield payload[offset:offset + limit if limit else None]
        if limit:
            raise OSError("connection reset")

    return stream


def test_download_writes_the_file_when_size_and_checksum_match(tmp_path):
    dest = tmp_path / "a.bin"

    download("u", dest, size=len(DATA), sha256=SHA, stream=server(DATA))

    assert dest.read_bytes() == DATA


def test_dropped_connection_resumes_from_the_bytes_already_saved(tmp_path):
    calls = []

    download("u", tmp_path / "a.bin", size=len(DATA), sha256=SHA,
             stream=server(DATA, drop_after=100, calls=calls))

    assert calls == [0, 100]


def test_wrong_checksum_is_an_error_and_the_bytes_are_kept(tmp_path):
    dest = tmp_path / "a.bin"

    with pytest.raises(ValueError, match="sha256"):
        download("u", dest, size=len(DATA), sha256="0" * 64, stream=server(DATA))

    assert not dest.exists()
    assert (tmp_path / "a.bin.part").read_bytes() == DATA


def test_existing_verified_file_is_not_downloaded_again(tmp_path):
    dest, calls = tmp_path / "a.bin", []
    dest.write_bytes(DATA)

    download("u", dest, size=len(DATA), sha256=SHA, stream=server(DATA, calls=calls))

    assert calls == []


def test_gives_up_when_the_server_stops_sending(tmp_path):
    with pytest.raises(OSError, match="no progress"):
        download("u", tmp_path / "a.bin", size=len(DATA), sha256=SHA,
                 stream=server(b""), pause=0)


def test_stage_run_writes_manifest_and_run_row(tmp_path):
    config = tmp_path / "stage.yaml"
    config.write_text(yaml.safe_dump({
        "seed": 1234, "repo": "org/data", "revision": "abc", "data_dir": "data/p",
        "files": [{"name": "a.bin", "size": len(DATA), "sha256": SHA}]}))

    run_stage(config, ssd_root=tmp_path / "ssd", root=tmp_path, commit="c0ffee",
              stream=server(DATA))

    manifest = json.loads((tmp_path / "ssd/data/p/manifest.json").read_text())
    assert manifest["files"][0]["sha256"] == SHA
    assert manifest["revision"] == "abc"
    assert "c0ffee" in (tmp_path / "runs/run_table.csv").read_text()
