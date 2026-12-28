import pytest

from mdarepro.loss_scaler import DynamicLossScaler


def start(**changes) -> DynamicLossScaler:
    settings = dict(initial_scale=4096, window=4, min_scale=1, hysteresis=2)
    return DynamicLossScaler.restore({}, **{**settings, **changes})


def run(scaler: DynamicLossScaler, pattern: str) -> list[float]:
    """Scale after each step; "x" is an overflow, "." a clean step."""
    scales = []
    for mark in pattern:
        scaler = scaler.updated(mark == "x")
        scales.append(scaler.scale)
    return scales


def test_the_second_overflow_halves_the_scale_and_so_does_every_later_one() -> None:
    assert run(start(), "xxx") == [4096, 2048, 1024]


def test_the_scale_doubles_after_a_full_window_of_clean_steps() -> None:
    assert run(start(), "....") == [4096, 4096, 4096, 8192]


def test_clean_steps_alone_do_not_restore_the_hysteresis_credit() -> None:
    assert run(start(), "x.x") == [4096, 4096, 2048]


def test_a_full_window_restores_the_hysteresis_credit() -> None:
    assert run(start(), "xx....x")[-1] == 4096


def test_updating_leaves_the_old_scaler_unchanged() -> None:
    scaler = start()

    scaler.updated(True)

    assert scaler == start()


def test_saved_state_continues_exactly_where_it_stopped() -> None:
    settings = dict(initial_scale=4096, window=4, min_scale=1, hysteresis=2)
    whole = run(start(), "x..x....x.")
    half = start()
    for mark in "x..x.":
        half = half.updated(mark == "x")

    rest = run(DynamicLossScaler.restore(half.state(), **settings), "...x.")

    assert rest == whole[5:]


def test_an_overflow_that_would_go_below_the_minimum_stops_the_run() -> None:
    with pytest.raises(RuntimeError, match="minimum"):
        run(start(initial_scale=1), "xx")
