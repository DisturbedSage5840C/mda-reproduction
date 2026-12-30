"""Influence scoring: the released EK-FAC run on this Mac, resumably."""

import numpy as np
import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from mdarepro import influence
from mdarepro.influence import (FitPlan, fit_ekfac, precondition, prepare_model,
                                probe_gradient, ranked, sample_gradients,
                                score_samples)

LAYER, HEAD, SEQ = 1, 2, 8
RECORDS = torch.randint(0, 40, (12, SEQ + 1), generator=torch.Generator().manual_seed(3))
COPY_PROBE = {"type": "copy_target_synthetic", "num_samples": 3, "seq_len": 8, "seed": 5,
              "induction_match": "previous", "match_choice": "last"}
PREV_PROBE = {"type": "prev_attn", "num_samples": 3, "seq_len": 8, "seed": 5}


def read(start: int, count: int) -> torch.Tensor:
    return RECORDS[start:start + count]


def tiny_model(device: str = "cpu") -> HookedTransformer:
    cfg = HookedTransformerConfig(n_layers=2, d_model=16, n_ctx=16, d_head=4, n_heads=4,
                                  d_vocab=40, act_fn="gelu", normalization_type="LN",
                                  seed=0, device=device)
    return prepare_model(HookedTransformer(cfg), LAYER, HEAD)


def plan(mode: str, **changes) -> FitPlan:
    values = {"mode": mode, "layer": LAYER, "head": HEAD, "seq_length": SEQ,
              "first_record": 0, "n_records": 12, "batch_size": 4, "micro_batch_size": 4,
              "chunk_batches": 3, "seed": 7, "damping": 1e-5, "damping_alpha": 0.1}
    return FitPlan(**(values | changes))


@pytest.fixture
def greedy_labels(monkeypatch):
    """Deterministic pseudo-labels, so two different loops can be compared."""
    monkeypatch.setattr(influence.ekfac_fit, "compute_pseudo_labels",
                        lambda logits: logits.argmax(-1).reshape(-1))


def lambdas(ekfac) -> list[torch.Tensor]:
    return ekfac.Lambda if isinstance(ekfac.Lambda, list) else [ekfac.Lambda]


def released_fit(model, mode: str):
    """The released two passes, unchunked."""
    cls = influence.EKFAC_QK_Head if mode == "qk" else influence.EKFAC_QKVO_Head
    ekfac = cls(16, 4, 1e-5, 0.1)
    loader = [(read(i, 4), None) for i in range(0, 12, 4)]
    args = (model, loader, ekfac, LAYER, HEAD, SEQ, 16, 4, torch.float32, torch.device("cpu"))
    influence.ekfac_fit.stage1A_accumulate_AS(*args)
    influence.ekfac_fit.stage1B_fit_lambda(*args)
    return ekfac


@pytest.mark.parametrize("mode", ["qk", "qkvo"])
@pytest.mark.parametrize("micro, chunk", [(4, 3), (1, 1)])
def test_our_fit_matches_the_released_one(tmp_path, greedy_labels, mode, micro, chunk):
    model = tiny_model()
    ours = fit_ekfac(model, read, plan(mode, micro_batch_size=micro, chunk_batches=chunk),
                     tmp_path)
    theirs = released_fit(model, mode)

    for a, b in zip(lambdas(ours), lambdas(theirs), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-8)


def test_an_interrupted_fit_resumes_to_the_same_factors(tmp_path):
    model = tiny_model()
    calls = []

    def failing(start: int, count: int) -> torch.Tensor:
        calls.append(start)
        if len(calls) > 4:
            raise KeyboardInterrupt
        return read(start, count)

    with pytest.raises(KeyboardInterrupt):
        fit_ekfac(model, failing, plan("qk", chunk_batches=1), tmp_path / "a")
    resumed = fit_ekfac(model, read, plan("qk", chunk_batches=1), tmp_path / "a")
    whole = fit_ekfac(model, read, plan("qk", chunk_batches=1), tmp_path / "b")

    torch.testing.assert_close(resumed.Lambda, whole.Lambda)


def test_a_fit_is_not_resumed_under_a_different_plan(tmp_path):
    fit_ekfac(tiny_model(), read, plan("qk"), tmp_path)

    with pytest.raises(ValueError, match="different plan"):
        fit_ekfac(tiny_model(), read, plan("qk", batch_size=2), tmp_path)


@pytest.mark.parametrize("mode, probe", [("qk", PREV_PROBE), ("qkvo", COPY_PROBE)])
def test_scores_are_minus_gradient_dot_preconditioned_probe(tmp_path, mode, probe):
    model, fit = tiny_model(), plan(mode)
    ekfac = fit_ekfac(model, read, fit, tmp_path / "fit")
    p = precondition(ekfac, probe_gradient(model, fit, probe))

    score_samples(model, read, fit, {"a": p, "double": [2 * q for q in p]},
                  tmp_path / "scores", chunk=5)
    top, bottom = ranked(tmp_path / "scores" / "a", k=2)
    doubled, _ = ranked(tmp_path / "scores" / "double", k=2)
    np.testing.assert_allclose(doubled["score"], 2 * top["score"], rtol=1e-6)

    expected = [-sum((g * q).sum().item() for g, q in zip(
        sample_gradients(model, read(i, 1), fit)[0], p, strict=True)) for i in range(12)]
    order = np.argsort(expected)
    assert top["index"].tolist() == order[::-1][:2].tolist()
    assert bottom["index"].tolist() == order[:2].tolist()
    np.testing.assert_allclose(top["score"], np.sort(expected)[::-1][:2], rtol=1e-5)


def test_the_probe_gradient_ignores_earlier_random_draws():
    model = tiny_model()
    first = probe_gradient(model, plan("qkvo"), COPY_PROBE)
    torch.rand(100)
    second = probe_gradient(model, plan("qkvo"), COPY_PROBE)

    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b)


def test_scoring_skips_the_chunks_already_written(tmp_path):
    model, fit = tiny_model(), plan("qk")
    p = [torch.ones(16, 8)]
    score_samples(model, read, fit, {"a": p}, tmp_path, chunk=4)
    read_again = []

    score_samples(model, lambda s, c: read_again.append(s) or read(s, c), fit, {"a": p}, tmp_path,
                  chunk=4)

    assert read_again == []


def test_ranking_refuses_scores_with_a_gap(tmp_path):
    score_samples(tiny_model(), read, plan("qk"), {"a": [torch.ones(16, 8)]}, tmp_path, chunk=4)
    sorted(tmp_path.glob("a/scores_*.npz"))[1].rename(tmp_path / "set-aside")

    with pytest.raises(ValueError, match="missing"):
        ranked(tmp_path / "a", k=2)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_the_whole_path_runs_on_mps(tmp_path):
    model, fit = tiny_model("mps"), plan("qkvo")
    ekfac = fit_ekfac(model, read, fit, tmp_path / "fit")
    p = precondition(ekfac, probe_gradient(model, fit, COPY_PROBE))
    score_samples(model, read, fit, {"a": p}, tmp_path / "scores", chunk=6)

    top, _ = ranked(tmp_path / "scores" / "a", k=3)

    assert np.isfinite(top["score"]).all()
