import pytest
import torch

from mdarepro.metrics import induction_scores, previous_token_scores

BASE, OFFSET = 4, 1
SEQ = OFFSET + 2 * BASE


def pattern_attending_to(source_of):
    """One-batch, one-head pattern: position t puts all attention on source_of(t)."""
    pattern = torch.zeros(1, 1, SEQ, SEQ)
    for t in range(SEQ):
        pattern[0, 0, t, source_of(t)] = 1.0
    return pattern


def test_perfect_induction_head_scores_one():
    pattern = pattern_attending_to(
        lambda t: t - BASE + 1 if t >= OFFSET + BASE else 0)

    assert induction_scores(pattern, BASE, OFFSET).item() == pytest.approx(1.0)


def test_last_position_of_the_second_block_is_not_scored():
    # Appendix C averages over I = {1..L-1}: the last query's target lies in
    # its own block, outside the cross-repeat stripe.
    pattern = pattern_attending_to(
        lambda t: t - BASE + 1 if OFFSET + BASE <= t < SEQ - 1 else 0)

    assert induction_scores(pattern, BASE, OFFSET).item() == pytest.approx(1.0)


def test_attending_to_the_same_token_is_not_induction():
    pattern = pattern_attending_to(lambda t: t - BASE if t >= OFFSET + BASE else 0)

    assert induction_scores(pattern, BASE, OFFSET).item() == pytest.approx(0.0)


def test_perfect_previous_token_head_scores_one_and_has_no_induction():
    pattern = pattern_attending_to(lambda t: max(t - 1, 0))

    assert previous_token_scores(pattern).item() == pytest.approx(1.0)
    assert induction_scores(pattern, BASE, OFFSET).item() == pytest.approx(0.0)


def test_scores_keep_batch_and_head_axes():
    pattern = torch.full((3, 2, SEQ, SEQ), 1.0 / SEQ)

    assert induction_scores(pattern, BASE, OFFSET).shape == (3, 2)
    assert previous_token_scores(pattern).shape == (3, 2)


def test_rejects_pattern_whose_length_does_not_match_the_sequence_layout():
    with pytest.raises(ValueError):
        induction_scores(torch.zeros(1, 1, SEQ, SEQ), BASE + 1, OFFSET)
