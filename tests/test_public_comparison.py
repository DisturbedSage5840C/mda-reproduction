import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from mdarepro.public_comparison import run_comparison


class TinyModel(nn.Module):
    """Logits from one embedding table; enough to have weights and a loss."""

    def __init__(self, shift: float):
        super().__init__()
        table = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64 + shift
        self.table = nn.Parameter(table)

    def forward(self, input_ids, use_cache):
        return SimpleNamespace(logits=self.table[input_ids])


def make_setup(tmp_path, *, own_steps=(1, 2)):
    tokens = np.array([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=np.uint16)
    (tmp_path / "slice.bin").write_bytes(tokens.tobytes())
    (tmp_path / "slice.json").write_text(json.dumps({
        "sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
        "dtype": "uint16", "record_len": 4}))
    for step in own_steps:
        (tmp_path / "ssd/ck/model" / f"step{step}").mkdir(parents=True)
    config = tmp_path / "compare.yaml"
    config.write_text(yaml.safe_dump({
        "model": "public/tiny", "steps": [1, 2], "device": "cpu", "batch_size": 1,
        "seed": 7, "checkpoint_dir": "ck", "slice_record": "slice.json",
        "slice_data": "slice.bin", "output": "results/compare/public.json"}))
    return config


def load_public(model_id, step):
    return TinyModel(shift=step * 0.5), f"rev{step}"


def load_own(path):
    step = int(path.name.removeprefix("step"))
    return TinyModel(shift=step * 0.5 + (0.25 if step == 2 else 0.0))


def run(tmp_path, config):
    return run_comparison(config, ssd_root=tmp_path / "ssd", root=tmp_path, commit="abc",
                          load_public=load_public, load_own=load_own)


def test_reports_weight_and_loss_differences_per_step(tmp_path):
    result = run(tmp_path, make_setup(tmp_path))

    first, second = result["steps"]
    assert first["step"] == 1 and first["max_abs"] == 0
    assert first["own_loss"] == first["public_loss"]
    assert second["max_abs"] == pytest.approx(0.25, abs=1e-3)
    assert second["changed_fraction"] == 1.0
    assert second["relative_to_movement"] == pytest.approx(0.25, abs=1e-3)
    assert second["loss_difference"] == second["own_loss"] - second["public_loss"]
    assert second["public_revision"] == "rev2"


def test_writes_the_result_and_one_run_table_row(tmp_path):
    result = run(tmp_path, make_setup(tmp_path))

    assert json.loads((tmp_path / "results/compare/public.json").read_text()) == result
    with (tmp_path / "runs/run_table.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["commit"], r["seed"], r["outcome"]) for r in rows] == [("abc", "7", "ok")]


def test_missing_own_checkpoint_fails_before_any_scoring(tmp_path):
    config = make_setup(tmp_path, own_steps=(1,))

    with pytest.raises(FileNotFoundError, match="step2"):
        run(tmp_path, config)


def test_does_not_replace_an_earlier_result(tmp_path):
    config = make_setup(tmp_path)
    run(tmp_path, config)

    with pytest.raises(FileExistsError):
        run(tmp_path, config)
