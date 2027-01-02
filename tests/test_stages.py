from datetime import datetime

from mdarepro.dashboard import parse_steps
from mdarepro.stages import (Stage, comparison_stage, influence_stage, noop_stage,
                             retrain_stage, scoring_stage)

NOW = datetime(2027, 1, 2, 23, 20)
SCORE_LOG = [
    "2027-01-02 23:05:00,000 step 0: loss 11.0067",
    "a warning",
    "2027-01-02 23:07:00,000 step 32: loss 10.7000",
    "2027-01-02 23:09:00,000 step 50: loss 10.1000",
]


def test_running_scoring_shows_count_and_finish_time():
    stage = scoring_stage(SCORE_LOG, total=53, running=True, written=False, now=NOW)

    assert (stage.state, stage.done, stage.total) == ("running", 3, 53)
    assert "3 of 53" in stage.detail
    assert "01:00" in stage.detail  # 23:20 + 50 checkpoints of 2 minutes


def test_scoring_states_without_a_process():
    assert scoring_stage([], total=53, running=False, written=False, now=NOW).state == "not started"
    assert scoring_stage(SCORE_LOG, total=53, running=False, written=False, now=NOW).state == "stopped"
    assert scoring_stage(SCORE_LOG, total=53, running=False, written=True, now=NOW).state == "done"


def test_comparison_lists_what_is_missing():
    stage = comparison_stage({32, 512, 1000}, wanted=(128, 512, 1000), running=False)

    assert stage.state == "part done"
    assert "128" in stage.detail
    assert comparison_stage({128}, wanted=(128,), running=False).state == "done"


def test_noop_progress_counts_from_the_branch_step():
    steps = parse_steps(["2027-01-02 23:19:00,000 step 900 loss 5.1 overflow False 200.0 s"])

    stage = noop_stage(steps, start=800, end=2000, running=True, now=NOW)

    assert (stage.state, stage.done, stage.total) == ("running", 100, 1200)
    assert "step 900 of 2000" in stage.detail
    assert noop_stage([], start=800, end=2000, running=False, now=NOW).state == "not started"


def test_influence_is_done_only_when_both_runs_are_recorded():
    rows = [{"run_id": "influence-1", "config": "configs/a.yaml", "outcome": "ok"},
            {"run_id": "influence-2", "config": "configs/b.yaml", "outcome": "ok, first 10 only"}]
    wanted = ("configs/a.yaml", "configs/b.yaml")

    assert influence_stage(rows, wanted, running=False).state == "part done"
    assert influence_stage(rows, wanted, running=True).state == "running"
    assert influence_stage([], wanted, running=False).state == "not started"


def test_a_retraining_run_is_recognised_by_its_config_name():
    commands = "python scripts/branch_e1b.py --config configs/e1b_deletion.yaml"

    assert retrain_stage("Deletion", commands, "delet").state == "running"
    assert retrain_stage("Insertion", commands, "insert") == Stage("Insertion", "not started", "")
