"""The influence run: config, head choice and the whole path on a tiny model."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from mdarepro.influence import FitPlan, probe_gradient, ranked
from mdarepro.influence_run import load_influence_config, run_influence, target_head
from tests.test_influence import COPY_PROBE, RECORDS, tiny_model

CONFIGS = Path(__file__).parents[1] / "configs"
VALUES = {"reference_model": "tiny", "checkpoint_dir": "run", "device": "cpu", "mode": "qkvo",
          "metric": "induction", "paper_head": [1, 2], "head_scores": "summary.csv",
          "head_scores_sequences": 1000, "window_start_step": 1, "window_end_step": 3,
          "batch_size_data": 4, "seq_length": 8, "ekfac_batch_size": 4,
          "micro_batch_size": 2, "chunk_batches": 1, "score_chunk": 3, "seed": 7,
          "damping": 1e-5, "damping_alpha": 0.1, "output_dir": "out",
          "probes": {"previous": COPY_PROBE,
                     "current": COPY_PROBE | {"induction_match": "current"}}}


def write_config(tmp_path: Path, **changes) -> Path:
    path = tmp_path / "influence.yaml"
    path.write_text(yaml.safe_dump(VALUES | changes))
    return path


def write_summary(tmp_path: Path) -> None:
    rows = [{"step": step, "bos": bos, "n_sequences": 1000, "best_induction_layer": 1,
             "best_induction_head": head}
            for step, bos, head in ((2, True, 0), (3, False, 1), (3, True, 3))]
    with (tmp_path / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_our_head_is_the_best_one_at_the_end_of_the_window(tmp_path):
    write_summary(tmp_path)
    cfg = load_influence_config(write_config(tmp_path))

    assert target_head(cfg, "own", tmp_path) == (1, 3)
    assert target_head(cfg, "paper", tmp_path) == (1, 2)


def test_our_head_is_not_guessed_when_the_scores_lack_that_step(tmp_path):
    write_summary(tmp_path)
    cfg = load_influence_config(write_config(tmp_path, window_end_step=9))

    with pytest.raises(ValueError, match="step 9"):
        target_head(cfg, "own", tmp_path)


def test_an_unknown_config_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        load_influence_config(write_config(tmp_path, top_k=5))


@pytest.mark.parametrize("name", ["influence_prevtoken_14m", "influence_induction_14m"])
def test_the_committed_configs_cover_their_whole_window(name):
    cfg = load_influence_config(CONFIGS / f"{name}.yaml")

    samples = (cfg.window_end_step - cfg.window_start_step) * cfg.batch_size_data

    assert samples == {"influence_prevtoken_14m": 1_228_800,
                       "influence_induction_14m": 1_024_000}[name]


@pytest.mark.parametrize("limit, expected", [(None, range(4, 12)), (5, range(4, 9))])
def test_a_run_scores_the_window_and_logs_a_row(tmp_path, limit, expected):
    write_summary(tmp_path)
    records = torch.cat([RECORDS, RECORDS])
    loaded = []

    out = run_influence(write_config(tmp_path), ssd_root=tmp_path / "ssd", root=tmp_path,
                        commit="abc", head_choice="paper", limit=limit,
                        read=lambda start, count: records[start:start + count],
                        load_model=lambda folder: loaded.append(folder) or tiny_model())

    assert loaded == [tmp_path / "ssd" / "run" / "model" / "step3"]
    for probe in ("previous", "current"):
        top, _ = ranked(out / probe, k=100)
        assert sorted(top["index"]) == list(expected)
        assert np.isfinite(top["score"]).all()
    assert "abc" in (tmp_path / "runs" / "run_table.csv").read_text()


def test_resuming_with_other_probes_is_refused(tmp_path):
    records = torch.cat([RECORDS, RECORDS])
    arguments = {"ssd_root": tmp_path / "ssd", "root": tmp_path, "commit": "abc",
                 "head_choice": "paper", "limit": None,
                 "read": lambda start, count: records[start:start + count],
                 "load_model": lambda folder: tiny_model()}
    run_influence(write_config(tmp_path), **arguments)

    with pytest.raises(ValueError, match="probes changed"):
        run_influence(write_config(tmp_path, probes={"previous": COPY_PROBE}), **arguments)


@pytest.mark.parametrize("name", ["influence_prevtoken_14m", "influence_induction_14m"])
def test_the_committed_probes_run_in_the_released_code(name):
    cfg = load_influence_config(CONFIGS / f"{name}.yaml")
    plan = FitPlan(mode=cfg.mode, layer=1, head=2, seq_length=8, first_record=0, n_records=4,
                   batch_size=4, micro_batch_size=2, chunk_batches=1, seed=7,
                   damping=cfg.damping, damping_alpha=cfg.damping_alpha)

    for probe in cfg.probes.values():
        # seq_len is shortened only because the tiny model holds 16 tokens
        gradient = probe_gradient(tiny_model(), plan, probe | {"seq_len": 8})

        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradient)
