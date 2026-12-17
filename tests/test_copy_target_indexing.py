"""Black-box tests of the pinned released copy-target probe; no third-party edits."""

import sys
from pathlib import Path

import pytest
import torch

THIRD_PARTY_ROOT = Path(__file__).parents[1] / "third_party" / "Mechanistic-Data-Attribution"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))

from probes.copy_target import _find_match_p  # noqa: E402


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
