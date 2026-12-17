import csv
import hashlib
import json

import numpy as np
import pytest
import torch
import yaml
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from mdarepro.loss_bands import load_slice, loss_band, run_scoring


def _saved_slice(tmp_path) -> tuple:
    tokens = np.arange(12, dtype=np.uint16).reshape(3, 4)
    path = tmp_path / "slice.bin"
    path.write_bytes(tokens.tobytes())
    record = {"record_len": 4, "dtype": "uint16",
              "sha256": hashlib.sha256(tokens.tobytes()).hexdigest()}
    return path, record, tokens


def test_band_is_min_and_max_widened_by_the_sample_sd() -> None:
    band = loss_band([1.0, 2.0, 3.0])

    assert (band["mean"], band["sd"], band["min"], band["max"]) == (2.0, 1.0, 1.0, 3.0)
    assert (band["low"], band["high"], band["n"]) == (0.0, 4.0, 3)


def test_a_saved_slice_loads_as_records_of_tokens(tmp_path) -> None:
    path, record, tokens = _saved_slice(tmp_path)

    loaded = load_slice(path, record)

    assert loaded.tolist() == tokens.tolist()


def test_data_that_is_not_the_recorded_slice_is_refused(tmp_path) -> None:
    path, record, _ = _saved_slice(tmp_path)
    path.write_bytes(bytes(path.stat().st_size))

    with pytest.raises(ValueError, match="SHA-256"):
        load_slice(path, record)


def _tiny_model(model_id: str, step: int) -> tuple:
    torch.manual_seed(len(model_id) * 100 + step)
    config = GPTNeoXConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=16,
                           max_position_embeddings=8)
    return GPTNeoXForCausalLM(config), f"rev-{model_id}-{step}"


def _scoring_config(tmp_path):
    path, record, _ = _saved_slice(tmp_path)
    (tmp_path / "slice.json").write_text(json.dumps(record))
    config = tmp_path / "heldout_scoring.yaml"
    config.write_text(yaml.safe_dump({
        "models": ["a", "bb", "ccc"], "steps": [1, 2], "device": "cpu",
        "batch_size": 2, "seed": 7, "slice_record": "slice.json",
        "slice_data": path.name, "output_dir": "out"}))
    return config


def test_every_run_is_scored_and_banded_at_each_step(tmp_path) -> None:
    config = _scoring_config(tmp_path)

    bands = run_scoring(config, root=tmp_path, commit="abc", load_model=_tiny_model)

    rows = list(csv.DictReader((tmp_path / "out/losses.csv").open()))
    at_step_2 = [float(r["loss"]) for r in rows if r["step"] == "2"]
    assert len(rows) == 6 and rows[0]["revision"] == "rev-a-1"
    assert bands["bands"]["2"] == loss_band(at_step_2)
    assert json.loads((tmp_path / "out/bands.json").read_text()) == bands
    assert "abc" in (tmp_path / "runs/run_table.csv").read_text()


def test_existing_scores_are_kept_and_nothing_is_rescored(tmp_path) -> None:
    config = _scoring_config(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out/losses.csv").write_text("earlier results\n")

    def must_not_load(model_id: str, step: int) -> tuple:
        raise AssertionError("scored although results already exist")

    with pytest.raises(FileExistsError):
        run_scoring(config, root=tmp_path, commit="abc", load_model=must_not_load)

    assert (tmp_path / "out/losses.csv").read_text() == "earlier results\n"
