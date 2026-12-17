import csv

import pytest
from transformer_lens import HookedTransformer, HookedTransformerConfig

from mdarepro.config import E0Config
from mdarepro.e0 import run_e0

CFG = E0Config(model_name="tiny", steps=(0, 4), seed=1, device="cpu", prepend_bos=True,
               n_sequences=4, min_len=4, max_len=5, vocab_low=1, vocab_high=50,
               output_dir="results/e0/tiny")


def tiny(model_name, step, device):
    cfg = HookedTransformerConfig(n_layers=2, d_model=16, n_ctx=16, d_head=8, n_heads=2,
                                  d_vocab=50, attn_only=True, seed=step, device=device)
    return HookedTransformer(cfg)


def run(tmp_path, loader):
    run_e0(CFG, config_path="configs/tiny.yaml", root=tmp_path,
           load_model=loader, commit="abc", bos_token_id=0)


def test_writes_scores_for_every_step_and_head_plus_plot_and_run_row(tmp_path):
    run(tmp_path, tiny)

    out = tmp_path / CFG.output_dir
    rows = list(csv.DictReader((out / "head_scores.csv").open()))
    assert len(rows) == 2 * 2 * 2
    assert {r["step"] for r in rows} == {"0", "4"}
    assert all(float(r["induction_ci_low"]) <= float(r["induction"]) <=
               float(r["induction_ci_high"]) for r in rows)
    with __import__("numpy").load(out / "per_sequence_scores.npz") as saved:
        assert saved["steps"].tolist() == [0, 4]
        assert saved["induction"].shape == (2, 4, 2, 2)
        assert saved["prev_token"].shape == (2, 4, 2, 2)
    assert (out / "head_scores.png").stat().st_size > 0
    table = list(csv.DictReader((tmp_path / "runs" / "run_table.csv").open()))
    assert table[0]["outcome"] == "ok" and table[0]["commit"] == "abc"


def test_a_failing_run_is_still_recorded_and_the_error_propagates(tmp_path):
    def broken(*_):
        raise OSError("no network")

    with pytest.raises(OSError):
        run(tmp_path, broken)

    table = list(csv.DictReader((tmp_path / "runs" / "run_table.csv").open()))
    assert table[0]["outcome"] == "failed: OSError: no network"
