"""The E1b run end to end, on a tiny GPT-NeoX and a tiny indexed dataset."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from mdarepro.e1b_config import load_e1b_config
from mdarepro.e1b_run import run_e1b
from mdarepro.readings import read_machine
from test_e1b_loop import FixedScaler
from test_pile_index import _write_pair
from test_training import tiny_model

REPO = Path(__file__).resolve().parents[1]
SETTINGS = {
    "model_name": "tiny", "model_revision": "step0", "seed": 1234, "device": "cpu",
    "autocast": "none", "batch_size": 2, "micro_batch_size": 1, "record_len": 5,
    "learning_rate": 0.01, "min_learning_rate": 0.001, "warmup_steps": 2,
    "total_steps": 20, "beta1": 0.9, "beta2": 0.95, "eps": 1.0e-8, "weight_decay": 0.1,
    "clip_norm": 1.0, "initial_loss_scale": 4096, "loss_scale_window": 1000,
    "min_loss_scale": 1, "scaled_loss_records": 2, "loss_scale_hysteresis": 2, "end_step": 4, "model_every": 1, "early_model_steps": [],
    "full_every": 2, "min_free_gb": 0, "data_dir": "data", "idx_file": "tiny.idx",
    "shard_file": "tiny.bin", "checkpoint_dir": "checkpoints", "log_dir": "logs",
}


@pytest.fixture
def ssd(tmp_path) -> Path:
    data = tmp_path / "ssd" / "data"
    data.mkdir(parents=True)
    _, _, tokens = _write_pair(data, sizes=[5] * 16)
    (data / "tiny.bin").write_bytes((tokens % 64).astype(np.uint16).tobytes())
    return tmp_path / "ssd"


class Interrupted(FixedScaler):
    """Stops the run, as Ctrl-C would, while finishing batch `at`."""

    def __init__(self, at: int) -> None:
        super().__init__()
        object.__setattr__(self, "at", at)

    def updated(self, overflow: bool) -> FixedScaler:
        if self.at == 1:
            raise KeyboardInterrupt
        return Interrupted(self.at - 1)


def launch(root: Path, ssd: Path, *, scaler=None, scaler_from=None, deletion=None,
           **changes) -> None:
    config = root / "configs" / "e1b_test.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump({**SETTINGS, **changes}))
    run_e1b(config, ssd_root=ssd, root=root, commit="abc",
            load_model=lambda _cfg: tiny_model(),
            scaler_from=scaler_from or (lambda _state: scaler or FixedScaler()),
            measure=lambda: {"thermal_state": 0}, deletion=deletion)


def rows(root: Path) -> list[dict]:
    with (root / "runs" / "run_table.csv").open() as handle:
        return list(csv.DictReader(handle))


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def final_weights(ssd: Path, step: int) -> dict:
    saved = torch.load(ssd / "checkpoints" / "full" / f"step{step}.pt", weights_only=True)
    return saved["model"]


def test_a_new_run_saves_checkpoints_logs_each_step_and_records_itself(tmp_path, ssd) -> None:
    launch(tmp_path, ssd)

    [log] = (ssd / "logs").iterdir()
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert names(ssd / "checkpoints" / "model") == [f"step{n}" for n in range(5)]
    assert names(ssd / "checkpoints" / "full") == ["step2.pt", "step4.pt"]
    assert [line["data_step"] for line in lines] == [1, 2, 3, 4]
    assert all(line["thermal_state"] == 0 and line["loss"] > 0 for line in lines)
    [row] = rows(tmp_path)
    assert (row["outcome"], row["commit"], row["config"]) == ("ok", "abc",
                                                             "configs/e1b_test.yaml")


@pytest.mark.parametrize("stopped_in_batch", [2, 4])  # before and after a full checkpoint
def test_an_interrupted_run_resumes_to_the_unbroken_result(tmp_path, ssd,
                                                           stopped_in_batch) -> None:
    launch(tmp_path, ssd)
    unbroken = final_weights(ssd, 4)
    ssd.joinpath("checkpoints").rename(ssd / "unbroken")

    with pytest.raises(KeyboardInterrupt):
        launch(tmp_path, ssd, scaler=Interrupted(stopped_in_batch))
    orphan = f"step{stopped_in_batch - 1}"
    launch(tmp_path, ssd)

    resumed = final_weights(ssd, 4)
    assert all(torch.equal(resumed[name], unbroken[name]) for name in unbroken)
    assert [row["outcome"] for row in rows(tmp_path)] == ["ok", "interrupted", "ok"]
    if stopped_in_batch == 4:  # step3 was newer than the step2 state resumed from
        kept = names(ssd / "checkpoints" / "model")
        assert any(name.startswith(f"{orphan}.superseded-") for name in kept)


def test_a_finished_timing_run_can_be_extended(tmp_path, ssd) -> None:
    launch(tmp_path, ssd, end_step=2)

    launch(tmp_path, ssd, end_step=4)

    assert names(ssd / "checkpoints" / "full") == ["step2.pt", "step4.pt"]


def test_resume_refuses_a_checkpoint_made_with_other_settings(tmp_path, ssd) -> None:
    launch(tmp_path, ssd, end_step=2)

    with pytest.raises(ValueError, match="learning_rate"):
        launch(tmp_path, ssd, learning_rate=0.02)


def test_a_run_already_at_its_end_step_is_refused(tmp_path, ssd) -> None:
    launch(tmp_path, ssd)

    with pytest.raises(ValueError, match="already"):
        launch(tmp_path, ssd)


def test_too_little_free_space_stops_before_anything_is_written(tmp_path, ssd) -> None:
    with pytest.raises(RuntimeError, match="free"):
        launch(tmp_path, ssd, min_free_gb=10**9)

    assert not (ssd / "checkpoints").exists()
    assert not (tmp_path / "runs").exists()


def test_data_that_ends_before_the_last_step_stops_the_run_at_once(tmp_path, ssd) -> None:
    with pytest.raises(ValueError):
        launch(tmp_path, ssd, end_step=9)  # 9 batches of 2 need 18 of the 16 records

    assert not (ssd / "checkpoints").exists()


def test_without_a_loss_scaler_nothing_is_written(tmp_path, ssd) -> None:
    def undecided(_state: dict):
        raise NotImplementedError("no rule chosen")

    with pytest.raises(NotImplementedError):
        launch(tmp_path, ssd, scaler_from=undecided)

    assert not (ssd / "checkpoints").exists()
    assert not (tmp_path / "runs").exists()


def test_an_unknown_precision_is_rejected(tmp_path, ssd) -> None:
    with pytest.raises(ValueError, match="autocast"):
        launch(tmp_path, ssd, autocast="bf16")


def test_machine_readings_report_the_thermal_state() -> None:
    readings = read_machine("cpu")

    assert readings["thermal_state"] in (0, 1, 2, 3, None)


def test_the_two_committed_configs_follow_the_laptop_plan() -> None:
    timing = load_e1b_config(REPO / "configs" / "e1b_timing.yaml")
    train = load_e1b_config(REPO / "configs" / "e1b_train.yaml")

    assert (timing.end_step, train.end_step) == (50, 2100)
    assert (timing.min_free_gb, train.min_free_gb) == (100, 200)
    assert replace(timing, end_step=2100, min_free_gb=200) == train
    plan = {"seed": 1234, "batch_size": 1024, "micro_batch_size": 1, "record_len": 2049,
            "learning_rate": 0.001, "min_learning_rate": 0.0001, "warmup_steps": 1430,
            "total_steps": 143000, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
            "weight_decay": 0.1, "clip_norm": 1.0, "autocast": "fp16", "device": "mps",
            "model_revision": "step0", "scaled_loss_records": 32, "model_every": 50, "full_every": 25,
            "early_model_steps": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)}
    assert plan.items() <= asdict(train).items()


@pytest.mark.parametrize("name, value", [("eps", "1e-8"), ("batch_size", 0), ("seed", 1.5)])
def test_a_setting_of_the_wrong_kind_is_rejected(tmp_path, name, value) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump({**SETTINGS, name: value}))

    with pytest.raises(ValueError, match=name):
        load_e1b_config(config)


def test_a_missing_setting_is_named(tmp_path) -> None:
    config = tmp_path / "short.yaml"
    config.write_text(yaml.safe_dump({k: v for k, v in SETTINGS.items() if k != "seed"}))

    with pytest.raises(ValueError, match="seed"):
        load_e1b_config(config)
