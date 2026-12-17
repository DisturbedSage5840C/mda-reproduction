"""Resumable checkpoints: a reloaded run must continue exactly where it stopped."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from mdarepro.resume import Progress, load_resume, save_resume
from mdarepro.training import decay_param_groups, train_step
from tests.test_training import tiny_batch, tiny_model

PROGRESS = Progress(data_step=3, successful_steps=2,
                    scaler={"scale": 2048.0, "iteration": 3, "last_overflow": 1})


def new_run() -> tuple:
    model = tiny_model()
    return model, torch.optim.AdamW(decay_param_groups(model, 0.1), lr=1e-3)


def step(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    train_step(model, optimizer, tiny_batch(), lr=1e-2, loss_scale=1.0,
               clip_norm=1.0, micro_batch_size=2)


def draws() -> tuple:
    return random.random(), float(np.random.random()), torch.rand(1).item()


def test_resumed_run_continues_exactly(tmp_path: Path) -> None:
    model, optimizer = new_run()
    step(model, optimizer)
    save_resume(tmp_path / "s1.pt", model, optimizer, PROGRESS, {"device": "cpu"})
    step(model, optimizer)

    restored, restored_optimizer = new_run()
    with torch.no_grad():
        for param in restored.parameters():
            param.zero_()
    load_resume(tmp_path / "s1.pt", restored, restored_optimizer)
    step(restored, restored_optimizer)

    for left, right in zip(restored.parameters(), model.parameters(), strict=True):
        assert torch.equal(left, right)


def test_counters_metadata_and_random_state_come_back(tmp_path: Path) -> None:
    model, optimizer = new_run()
    random.seed(5)
    np.random.seed(5)
    torch.manual_seed(5)
    save_resume(tmp_path / "s.pt", model, optimizer, PROGRESS, {"device": "cpu"})
    expected = draws()

    progress, metadata = load_resume(tmp_path / "s.pt", model, optimizer)

    assert progress == PROGRESS
    assert metadata == {"device": "cpu"}
    assert draws() == expected


def test_an_existing_checkpoint_is_never_overwritten(tmp_path: Path) -> None:
    model, optimizer = new_run()
    path = tmp_path / "s.pt"
    path.write_bytes(b"keep me")

    with pytest.raises(FileExistsError):
        save_resume(path, model, optimizer, PROGRESS, {})

    assert path.read_bytes() == b"keep me"
