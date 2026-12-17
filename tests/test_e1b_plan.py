"""Which records each E1b step reads, and when the run saves."""

import torch

from mdarepro.e1b_plan import SavePlan, batch_at
from test_pile_index import RECORD_LEN, _write_pair

PLAN = SavePlan(model_every=50, early_model_steps=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                full_every=25)


def test_step_n_reads_the_nth_global_batch_of_the_stream(tmp_path) -> None:
    idx, binary, tokens = _write_pair(tmp_path)

    batch = batch_at(idx, binary, data_step=2, batch_size=2, record_len=RECORD_LEN)

    assert batch.dtype == torch.int64
    assert batch.tolist() == tokens[4 * RECORD_LEN:].reshape(2, RECORD_LEN).tolist()


def test_model_only_saves_are_the_spec_grid_plus_powers_of_two() -> None:
    saved = [step for step in range(0, 151) if PLAN.saves_model(step)]

    assert saved == [0, 1, 2, 4, 8, 16, 32, 50, 64, 100, 128, 150]


def test_full_state_is_saved_every_25_steps_including_the_insertion_steps() -> None:
    saved = [step for step in range(0, 2101) if PLAN.saves_full(step)]

    assert saved == list(range(25, 2101, 25))
    assert {500, 600, 700, 800, 900} <= set(saved)
