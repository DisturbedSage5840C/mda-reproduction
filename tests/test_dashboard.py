from datetime import datetime

from mdarepro.dashboard import Status, parse_steps, render, summarise

LINES = [
    "2026-12-28 19:00:00,000 step 1 loss 10.9 overflow False 260.0 s",
    "something else in the log",
    "2026-12-28 19:04:00,000 step 2 loss 10.8 overflow False 240.0 s",
    "2026-12-28 19:08:00,000 step 3 loss 10.7 overflow True 250.0 s",
    "2026-12-28 19:12:00,000 step 2 loss 10.6 overflow False 250.0 s",  # after a resume
]


def test_only_step_lines_are_read_and_a_resume_replaces_later_steps():
    steps = parse_steps(LINES)

    assert [(s.step, s.loss) for s in steps] == [(1, 10.9), (2, 10.6)]


def test_time_left_uses_the_median_step_time():
    status = summarise(parse_steps(LINES[:4]), end_step=13, running=True,
                       now=datetime(2026, 12, 28, 19, 9))

    assert status.seconds_left == 10 * 250.0
    assert status.state == "running"


def test_a_silent_log_is_reported_as_stalled():
    status = summarise(parse_steps(LINES[:1]), end_step=13, running=True,
                       now=datetime(2026, 12, 28, 20, 0))

    assert status.state == "stalled"


def test_no_process_is_stopped_unless_the_last_step_was_reached():
    steps = parse_steps(LINES[:1])
    now = datetime(2026, 12, 28, 19, 1)

    assert summarise(steps, end_step=13, running=False, now=now).state == "stopped"
    assert summarise(steps, end_step=1, running=False, now=now).state == "finished"


def test_the_page_refreshes_itself_and_shows_progress():
    page = render(Status("running", 2, 13, 10.6, 2500.0, datetime(2026, 12, 28, 19, 8)),
                  parse_steps(LINES), rows=[("Internal disk free", "12 GB")],
                  now=datetime(2026, 12, 28, 19, 9))

    assert 'http-equiv="refresh"' in page
    assert "2 of 13" in page
    assert "Internal disk free" in page


def test_an_empty_log_still_renders():
    status = summarise([], end_step=13, running=True, now=datetime(2026, 12, 28))

    assert "0 of 13" in render(status, [], rows=[], now=datetime(2026, 12, 28))
