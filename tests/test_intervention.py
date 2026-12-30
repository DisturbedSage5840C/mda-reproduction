"""Deletion: which records are dropped, and what dropping them does to training."""

import numpy as np
import pytest
import torch

from mdarepro.branch import seed_branch
from mdarepro.intervention import Deletion, load_deletion, write_drop_list
from mdarepro.training import accumulate_gradients, next_token_loss
from test_e1b_run import final_weights, launch, ssd  # noqa: F401
from test_training import tiny_batch, tiny_model


def write_scores(folder):
    folder.mkdir()
    np.savez(folder / "scores_0000000000_4.npz", index=np.arange(4),
             score=np.array([0.5, -2.0, 3.0, 1.0]), loss=np.zeros(4))
    np.savez(folder / "scores_0000000004_2.npz", index=np.arange(4, 6),
             score=np.array([9.0, -1.0]), loss=np.zeros(2))
    return folder


@pytest.mark.parametrize("side, expected", [("top", [2, 4]), ("bottom", [1, 5])])
def test_the_drop_list_holds_the_ends_of_the_ranking(tmp_path, side, expected):
    scores = write_scores(tmp_path / "scores")

    write_drop_list(scores, tmp_path / "drop.npz", k=2, side=side, seed=1)

    assert load_deletion(tmp_path / "drop.npz").dropped.tolist() == expected


def test_a_random_control_is_set_by_its_seed(tmp_path):
    scores = write_scores(tmp_path / "scores")
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        write_drop_list(scores, tmp_path / f"{name}.npz", k=3, side="random", seed=seed)

    a, b, c = (load_deletion(tmp_path / f"{name}.npz") for name in "abc")

    assert a.digest == b.digest != c.digest
    assert len(set(a.dropped.tolist())) == 3


@pytest.mark.parametrize("k, side", [(7, "top"), (0, "top"), (2, "middle")])
def test_a_drop_list_that_cannot_be_made_is_refused(tmp_path, k, side):
    scores = write_scores(tmp_path / "scores")

    with pytest.raises(ValueError):
        write_drop_list(scores, tmp_path / "drop.npz", k=k, side=side, seed=1)


def test_a_drop_list_is_never_overwritten(tmp_path):
    scores = write_scores(tmp_path / "scores")
    write_drop_list(scores, tmp_path / "drop.npz", k=2, side="top", seed=1)

    with pytest.raises(FileExistsError):
        write_drop_list(scores, tmp_path / "drop.npz", k=3, side="top", seed=1)


def test_only_batches_with_dropped_records_are_masked():
    deletion = Deletion(np.array([5]), "x")

    assert deletion.keep(0, 4) is None
    assert deletion.keep(1, 4).tolist() == [1.0, 0.0, 1.0, 1.0]


def test_a_dropped_sample_adds_no_loss_and_the_denominator_stays():
    model, batch = tiny_model(), tiny_batch()
    keep = torch.ones(len(batch))
    keep[0] = 0

    masked = next_token_loss(model, batch, None, keep=keep)

    others = next_token_loss(model, batch[1:], None)
    torch.testing.assert_close(masked, others * (len(batch) - 1) / len(batch))


@pytest.mark.parametrize("micro", [1, 2])
def test_masked_gradients_do_not_depend_on_the_microbatch(micro):
    batch = tiny_batch()
    keep = (torch.arange(len(batch)) != 1).float()
    gradients = []
    for size in (len(batch), micro):
        model = tiny_model()
        accumulate_gradients(model, batch, loss_scale=1.0, micro_batch_size=size,
                             autocast_dtype=None, keep=keep)
        gradients.append([p.grad for p in model.parameters()])

    for whole, split in zip(*gradients):
        torch.testing.assert_close(whole, split)


def branch_run(tmp_path, ssd, deletion, name, **changes):
    launch(tmp_path, ssd, checkpoint_dir=name, log_dir=f"{name}-logs", deletion=deletion,
           **changes)


def test_deleting_from_a_branch_point_changes_only_the_branch(tmp_path, ssd):
    launch(tmp_path, ssd)
    seed_branch(ssd / "checkpoints", ssd / "cut", step=2)

    branch_run(tmp_path, ssd, Deletion(np.array([4, 5]), "cut"), "cut")

    cut = torch.load(ssd / "cut" / "full" / "step4.pt", weights_only=True)
    assert cut["metadata"]["intervention"] == "cut"
    assert "ok, deletion cut" in (tmp_path / "runs" / "run_table.csv").read_text()
    assert any(not value.equal(final_weights(ssd, 4)[name])
               for name, value in cut["model"].items())


def test_a_branch_taken_after_a_dropped_record_is_refused(tmp_path, ssd):
    launch(tmp_path, ssd)
    seed_branch(ssd / "checkpoints", ssd / "cut", step=2)

    with pytest.raises(ValueError, match="intervention"):
        branch_run(tmp_path, ssd, Deletion(np.array([3]), "cut"), "cut")


@pytest.mark.parametrize("resumed_with", [None, Deletion(np.array([1]), "other")])
def test_a_deletion_run_resumes_only_with_the_same_list(tmp_path, ssd, resumed_with):
    branch_run(tmp_path, ssd, Deletion(np.array([1]), "cut"), "cut", end_step=2)

    with pytest.raises(ValueError, match="intervention"):
        branch_run(tmp_path, ssd, resumed_with, "cut")
