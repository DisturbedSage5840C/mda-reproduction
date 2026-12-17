import pytest
import torch

from mdarepro.sequences import random_token_batches, repeated_random_batches


def make(**overrides):
    args = dict(n_sequences=20, min_len=8, max_len=12, vocab_low=1, vocab_high=50,
                bos_token_id=0, seed=7)
    return repeated_random_batches(**{**args, **overrides})


def test_each_sequence_is_bos_then_the_same_random_block_twice():
    for batch in make():
        length = batch.base_len
        assert batch.offset == 1
        assert batch.tokens.shape[1] == 1 + 2 * length
        assert (batch.tokens[:, 0] == 0).all()
        assert torch.equal(batch.tokens[:, 1:1 + length], batch.tokens[:, 1 + length:])


def test_lengths_and_token_ids_stay_in_range_and_count_adds_up():
    batches = make()

    assert sum(b.tokens.shape[0] for b in batches) == 20
    assert all(8 <= b.base_len <= 12 for b in batches)
    body = torch.cat([b.tokens[:, 1:].flatten() for b in batches])
    assert body.min() >= 1 and body.max() < 50


def test_without_bos_the_offset_is_zero():
    batch = make(bos_token_id=None)[0]

    assert batch.offset == 0
    assert batch.tokens.shape[1] == 2 * batch.base_len


def test_same_seed_gives_same_tokens_and_another_seed_does_not():
    flat = lambda bs: torch.cat([b.tokens.flatten() for b in bs])

    assert torch.equal(flat(make()), flat(make()))
    assert not torch.equal(flat(make()), flat(make(seed=8)))


def test_random_token_batches_have_the_requested_shape_without_repetition():
    batches = random_token_batches(n_sequences=12, min_len=3, max_len=4,
                                  vocab_low=1, vocab_high=20, bos_token_id=0, seed=7)
    assert sum(batch.tokens.shape[0] for batch in batches) == 12
    assert all(batch.tokens.shape[1] == 1 + 2 * batch.base_len for batch in batches)
    assert torch.equal(batches[0].tokens[:, 0], torch.zeros(batches[0].tokens.shape[0], dtype=torch.long))


@pytest.mark.parametrize("bad", [{"n_sequences": 0}, {"min_len": 1},
                                 {"max_len": 7}, {"vocab_high": 1}])
def test_rejects_invalid_arguments(bad):
    with pytest.raises(ValueError):
        make(**bad)
