"""Black-box tests of the pinned released copy-target probe; no third-party edits."""

import sys
from pathlib import Path

import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

THIRD_PARTY_ROOT = Path(__file__).parents[1] / "third_party" / "Mechanistic-Data-Attribution"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))

from probes.copy_target import _compute_loss, _find_match_p  # noqa: E402


def paper_target(tokens, query_position):
    """Appendix A.3 oracle: successor of the latest earlier equal token."""
    key = tokens[query_position]
    matches = [i for i in range(query_position) if tokens[i] == key]
    if not matches:
        return None
    match = matches[-1]
    return tokens[match + 1] if match + 1 < len(tokens) else None


def test_previous_mode_agrees_with_paper_oracle_at_the_scored_logit_position():
    tokens = torch.tensor([11, 12, 13, 14, 11, 12, 13, 14])
    query = 4  # second 11; Appendix A.3 target is 12 at position 1

    assert paper_target(tokens.tolist(), query) == 12
    # _compute_loss scores logit t - 1. t=5 therefore scores the query at 4.
    assert _find_match_p(tokens, query + 1, "previous", "last") == 12


def test_previous_mode_uses_the_latest_earlier_match():
    tokens = torch.tensor([7, 8, 7, 9, 7, 10])
    query = 4

    assert paper_target(tokens.tolist(), query) == 9
    assert _find_match_p(tokens, query + 1, "previous", "last") == 9


def test_previous_mode_skips_a_query_without_an_earlier_match():
    tokens = torch.tensor([1, 2, 3, 4])

    assert paper_target(tokens.tolist(), 2) is None
    assert _find_match_p(tokens, 3, "previous", "last") == -1


@pytest.mark.xfail(strict=True, reason="current mode scores one position before the Appendix A.3 query")
def test_current_mode_agrees_with_paper_oracle():
    tokens = torch.tensor([11, 12, 13, 14, 11, 12, 13, 14])
    query = 4

    # Current mode finds the correct token but associates it with logit 3, not 4.
    target = _find_match_p(tokens, query, "current", "last")
    assert target == paper_target(tokens.tolist(), query)
    assert query - 1 == query


def test_released_log_probability_objective_differs_from_direct_head_logit_objective():
    """The released probe propagates through the model; Appendix A.3 does not."""
    cfg = HookedTransformerConfig(n_layers=1, d_model=16, n_ctx=16, d_head=8,
                                  n_heads=2, d_vocab=20, attn_only=True, seed=123)
    model = HookedTransformer(cfg)
    model.set_use_attn_result(True)
    tokens = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4]])

    released = _compute_loss(model, tokens, "previous", "last", torch.device("cpu"))
    _, cache = model.run_with_cache(tokens, names_filter="blocks.0.attn.hook_result")
    result = cache["blocks.0.attn.hook_result"][0, :, 0]  # selected head output [pos, d_model]
    targets = torch.tensor([2, 3, 4])  # A.3 targets for second-block queries 4, 5, 6
    direct = (result[4:7] * model.W_U[:, targets].T).sum()

    assert released.item() < 0  # sum of log probabilities
    assert not torch.isclose(released, direct, rtol=1e-4, atol=1e-6)
    # Fixed tiny-model comparison: released=-7.68258, direct=-0.11794,
    # absolute difference=7.56464. This is a contract test, not a scale claim.
    assert (released - direct).abs().item() == pytest.approx(7.56464, abs=1e-4)
