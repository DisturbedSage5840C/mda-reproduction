"""A branch: the baseline run restarted from one of its full checkpoints."""

import pytest
import torch

from mdarepro.branch import loss_gaps, seed_branch, weight_gaps
from test_e1b_run import final_weights, launch, names, ssd  # noqa: F401


def test_a_branch_without_intervention_matches_the_baseline(tmp_path, ssd) -> None:
    launch(tmp_path, ssd)
    baseline, branch = ssd / "checkpoints", ssd / "noop"

    seed_branch(baseline, branch, step=2)
    launch(tmp_path, ssd, checkpoint_dir="noop", log_dir="noop-logs")

    assert names(branch / "model") == ["step3", "step4"]
    assert names(branch / "full") == ["step2.pt", "step4.pt"]
    assert weight_gaps(baseline, branch) == {3: 0.0, 4: 0.0}
    ours = torch.load(branch / "full" / "step4.pt", weights_only=True)["model"]
    assert all(value.equal(final_weights(ssd, 4)[name]) for name, value in ours.items())


def test_seeding_twice_keeps_the_branch_that_exists(tmp_path, ssd) -> None:
    launch(tmp_path, ssd)
    baseline, branch = ssd / "checkpoints", ssd / "noop"
    seed_branch(baseline, branch, step=2)

    seed_branch(baseline, branch, step=4)

    assert names(branch / "full") == ["step2.pt"]


def test_seeding_from_a_step_that_was_not_saved_fails(tmp_path, ssd) -> None:
    launch(tmp_path, ssd)

    with pytest.raises(FileNotFoundError, match="step3"):
        seed_branch(ssd / "checkpoints", ssd / "noop", step=3)


def test_a_branch_reproduces_the_baseline_loss_at_every_step_it_ran(tmp_path, ssd) -> None:
    launch(tmp_path, ssd)
    seed_branch(ssd / "checkpoints", ssd / "noop", step=2)
    launch(tmp_path, ssd, checkpoint_dir="noop", log_dir="noop-logs")

    assert loss_gaps(ssd / "logs", ssd / "noop-logs") == {3: 0.0, 4: 0.0}
