"""The retrain loop on a tiny GPT-NeoX, with a stand-in loss scaler."""

from dataclasses import dataclass

import pytest
import torch

from mdarepro.e1b_loop import StepSettings, run_steps, save_due
from mdarepro.e1b_plan import SavePlan
from mdarepro.lr_schedule import LrSchedule
from mdarepro.resume import Progress, load_resume
from mdarepro.training import decay_param_groups
from test_training import tiny_model

SCHEDULE = LrSchedule(base_lr=1e-2, min_lr=1e-3, warmup_steps=2, total_steps=20)
SETTINGS = StepSettings(clip_norm=1.0, micro_batch_size=1, autocast_dtype=None)
PLAN = SavePlan(model_every=2, early_model_steps=(1,), full_every=2)
START = Progress(data_step=0, successful_steps=0, scaler={})


@dataclass(frozen=True)
class FixedScaler:
    scale: float = 1.0
    overflows: int = 0

    def updated(self, overflow: bool) -> "FixedScaler":
        return FixedScaler(self.scale, self.overflows + overflow)

    def state(self) -> dict:
        return {"scale": self.scale, "overflows": self.overflows}


def batch_at(step: int) -> torch.Tensor:
    return torch.randint(0, 64, (2, 9), generator=torch.Generator().manual_seed(step))


def new_run() -> tuple:
    model = tiny_model()
    return model, torch.optim.AdamW(decay_param_groups(model, 0.1), lr=1e-2)


def run(model, optimizer, progress=START, *, end_step, scaler=FixedScaler(), records=None):
    records = [] if records is None else records
    after, _ = run_steps(model, optimizer, progress, scaler, end_step=end_step,
                         schedule=SCHEDULE, settings=SETTINGS, batch_at=batch_at,
                         on_step=lambda record, _progress: records.append(record))
    return after


def weights(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_first_step_has_rate_zero_and_the_second_moves_the_weights() -> None:
    model, optimizer = new_run()
    before = weights(model).clone()
    records: list = []

    progress = run(model, optimizer, end_step=1, records=records)
    unchanged = torch.equal(weights(model), before)
    run(model, optimizer, progress, end_step=2, records=records)

    assert unchanged
    assert [r.lr for r in records] == [0.0, SCHEDULE.lr(1)]
    assert not torch.equal(weights(model), before)


def test_overflow_consumes_the_batch_but_not_a_schedule_step() -> None:
    model, optimizer = new_run()

    progress = run(model, optimizer, end_step=2, scaler=FixedScaler(scale=1e39))

    assert (progress.data_step, progress.successful_steps) == (2, 0)
    assert progress.scaler == {"scale": 1e39, "overflows": 2}


def test_a_resumed_run_ends_with_the_same_weights_as_an_unbroken_one(tmp_path) -> None:
    straight, straight_opt = new_run()
    run(straight, straight_opt, end_step=4)

    first, first_opt = new_run()
    halfway = run(first, first_opt, end_step=2)
    save_due(tmp_path, halfway, 2, PLAN, first, first_opt, {})
    second, second_opt = new_run()
    loaded, _ = load_resume(tmp_path / "full" / "step2.pt", second, second_opt)
    run(second, second_opt, loaded, end_step=4)

    assert torch.equal(weights(second), weights(straight))


def test_save_due_writes_the_planned_files_and_the_last_step(tmp_path) -> None:
    model, optimizer = new_run()

    for step in range(0, 4):
        save_due(tmp_path, Progress(step, step, {}), 3, PLAN, model, optimizer, {})

    assert sorted(p.name for p in (tmp_path / "model").iterdir()) == ["step0", "step1", "step2"]
    assert sorted(p.name for p in (tmp_path / "full").iterdir()) == ["step2.pt", "step3.pt"]
    assert (tmp_path / "model" / "step2" / "model.safetensors").exists()


def test_a_saved_model_is_never_replaced(tmp_path) -> None:
    model, optimizer = new_run()
    save_due(tmp_path, START, 3, PLAN, model, optimizer, {})

    with pytest.raises(FileExistsError):
        save_due(tmp_path, START, 3, PLAN, model, optimizer, {})
