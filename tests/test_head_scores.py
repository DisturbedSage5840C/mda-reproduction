import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from mdarepro.head_scores import score_heads
from mdarepro.sequences import repeated_random_batches


def tiny_model():
    cfg = HookedTransformerConfig(n_layers=2, d_model=16, n_ctx=32, d_head=4, n_heads=4,
                                  d_vocab=50, attn_only=True, seed=0, device="cpu")
    return HookedTransformer(cfg)


def batches():
    return repeated_random_batches(n_sequences=6, min_len=4, max_len=6, vocab_low=1,
                                   vocab_high=50, bos_token_id=0, seed=3)


def test_returns_one_row_per_head_with_probability_valued_scores():
    rows = score_heads(tiny_model(), batches())

    assert [(r.layer, r.head) for r in rows] == [(l, h) for l in range(2) for h in range(4)]
    assert all(0.0 <= r.induction <= 1.0 and 0.0 <= r.prev_token <= 1.0 for r in rows)


def test_every_sequence_counts_equally_regardless_of_its_length():
    model, all_batches = tiny_model(), batches()
    whole = score_heads(model, all_batches)
    parts = [(b.tokens.shape[0], score_heads(model, [b])) for b in all_batches]

    expected = sum(n * p[0].prev_token for n, p in parts) / sum(n for n, _ in parts)

    assert abs(whole[0].prev_token - expected) < 1e-6


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_scores_a_model_on_the_apple_gpu():
    """MPS has no float64, so the scores must leave the GPU before they are widened."""
    rows = score_heads(tiny_model().to("mps"), batches())

    assert len(rows) == 8
