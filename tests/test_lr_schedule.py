"""The official schedule, indexed by the number of successful optimizer steps."""

import math

import pytest

from mdarepro.lr_schedule import LrSchedule

PYTHIA = LrSchedule(base_lr=1e-3, min_lr=1e-4, warmup_steps=1430, total_steps=143_000)


@pytest.mark.parametrize(
    "successful_steps,expected",
    [(0, 0.0), (1, 1e-3 / 1430), (715, 5e-4), (1430, 1e-3)],
)
def test_warmup_is_linear_and_the_first_update_has_rate_zero(successful_steps, expected):
    assert PYTHIA.lr(successful_steps) == pytest.approx(expected)


def test_cosine_divides_by_the_full_horizon():
    half_way = 1430 + 71_500

    assert PYTHIA.lr(half_way) == pytest.approx(5e-4)


def test_first_step_after_warmup_stays_next_to_the_peak():
    expected = 5e-4 * (math.cos(math.pi / 143_000) + 1)

    assert PYTHIA.lr(1431) == pytest.approx(expected, rel=1e-12)


def test_rate_is_floored_at_the_minimum():
    assert PYTHIA.lr(143_000) == 1e-4


def test_negative_step_count_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        PYTHIA.lr(-1)
