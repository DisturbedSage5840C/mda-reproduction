import csv

import pytest
import torch
import yaml
from transformer_lens import HookedTransformer, HookedTransformerConfig
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from mdarepro import checkpoints
from mdarepro.own_scoring import saved_steps, run_own_scoring


def _models(_path):
    hooked = HookedTransformer(HookedTransformerConfig(
        n_layers=2, d_model=16, n_ctx=32, d_head=4, n_heads=4, d_vocab=50,
        attn_only=True, seed=0, device="cpu"))
    loss_model = GPTNeoXForCausalLM(GPTNeoXConfig(
        vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=32))
    return hooked, loss_model


def _setup(tmp_path, steps=(0, 50)):
    for step in steps:
        (tmp_path / "ssd" / "ckpt" / "model" / f"step{step}").mkdir(parents=True)
    config = tmp_path / "score.yaml"
    config.write_text(yaml.safe_dump({
        "reference_model": "tiny", "checkpoint_dir": "ckpt", "device": "cpu",
        "seed": 1234, "n_sequences": [6], "min_len": 4, "max_len": 6,
        "vocab_low": 1, "vocab_high": 50, "bos_token_id": 0,
        "bootstrap_resamples": 20, "paper_induction": [1, 2], "paper_prev_token": [0, 1],
        "loss_batch_size": 2, "slice_record": "slice.json", "slice_data": "slice.bin",
        "output_dir": "out"}))
    return config


def _run(tmp_path, config):
    run_own_scoring(config, ssd_root=tmp_path / "ssd", root=tmp_path, commit="abc",
                    load_model=_models, tokens=torch.randint(1, 50, (2, 8)))


def _read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_saved_steps_are_listed_in_numeric_order(tmp_path):
    _setup(tmp_path, steps=(100, 2, 50))

    assert saved_steps(tmp_path / "ssd" / "ckpt") == [2, 50, 100]


def test_no_checkpoints_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no model checkpoints"):
        saved_steps(tmp_path)


def test_every_head_is_scored_with_and_without_bos(tmp_path):
    _run(tmp_path, _setup(tmp_path))

    heads = _read(tmp_path / "out" / "head_scores.csv")

    assert len(heads) == 2 * 2 * 8  # steps x BOS settings x heads
    assert {(r["step"], r["bos"]) for r in heads} == {
        ("0", "True"), ("0", "False"), ("50", "True"), ("50", "False")}


def test_summary_names_the_best_head_and_the_paper_heads(tmp_path):
    _run(tmp_path, _setup(tmp_path))

    heads = _read(tmp_path / "out" / "head_scores.csv")
    summary = _read(tmp_path / "out" / "summary.csv")
    first = summary[0]
    same = [r for r in heads if r["step"] == first["step"] and r["bos"] == first["bos"]]
    best = max(same, key=lambda r: float(r["induction"]))

    assert (first["best_induction_layer"], first["best_induction_head"]) == (
        best["layer"], best["head"])
    paper = next(r for r in same if (r["layer"], r["head"]) == ("1", "2"))
    assert first["paper_induction"] == paper["induction"]


def test_one_heldout_loss_per_step_and_a_run_table_row(tmp_path):
    _run(tmp_path, _setup(tmp_path))

    losses = _read(tmp_path / "out" / "losses.csv")

    assert [r["step"] for r in losses] == ["0", "50"]
    assert _read(tmp_path / "runs" / "run_table.csv")[0]["commit"] == "abc"


def test_earlier_results_are_not_replaced(tmp_path):
    config = _setup(tmp_path)
    _run(tmp_path, config)

    with pytest.raises(FileExistsError):
        _run(tmp_path, config)


def test_a_conversion_that_changes_the_model_is_refused(monkeypatch):
    hooked, hf_model = _models(None)
    monkeypatch.setattr(checkpoints.HookedTransformer, "from_pretrained_no_processing",
                        lambda *args, **kwargs: hooked)

    with pytest.raises(ValueError, match="conversion changed the model"):
        checkpoints.hooked_from_hf("tiny", hf_model, "cpu")
