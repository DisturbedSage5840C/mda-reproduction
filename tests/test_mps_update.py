"""Gate before the 50-step run: finite fp16 updates of the real step0 model on MPS.

Random tokens, so no dataset is needed. Skipped without MPS or cached step0 weights.
"""

import logging
import math

import pytest
import torch
from transformers import GPTNeoXForCausalLM

from mdarepro.e1b_loop import StepSettings, run_steps
from mdarepro.lr_schedule import LrSchedule
from mdarepro.readings import read_machine
from mdarepro.resume import Progress
from mdarepro.training import decay_param_groups
from test_e1b_loop import FixedScaler

LOG = logging.getLogger(__name__)


def _step0_model() -> torch.nn.Module:
    try:
        model = GPTNeoXForCausalLM.from_pretrained(
            "EleutherAI/pythia-14m", revision="step0", local_files_only=True,
            torch_dtype=torch.float32)
    except OSError:
        pytest.skip("pythia-14m step0 is not in the local cache")
    model.config.use_cache = False
    return model


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_step0_model_takes_finite_fp16_updates_on_mps() -> None:
    torch.manual_seed(1234)
    model = _step0_model().to("mps").train()
    optimizer = torch.optim.AdamW(decay_param_groups(model, 0.1), lr=1e-3,
                                  betas=(0.9, 0.95), eps=1e-8)
    tokens = torch.randint(0, model.config.vocab_size, (2, 2049))
    before = model.gpt_neox.embed_in.weight.detach().cpu().clone()
    records, weights = [], []

    def on_step(record, _progress) -> None:
        records.append(record)
        weights.append(model.gpt_neox.embed_in.weight.detach().cpu().clone())
        LOG.info("lr %.2e loss %.4f grad %.3f overflow %s %.2f s %s", record.lr,
                 record.loss, record.grad_norm, record.overflow, record.seconds,
                 read_machine("mps"))

    run_steps(model, optimizer, Progress(0, 0, {}), FixedScaler(scale=2.0**12),
              end_step=3, schedule=LrSchedule(1e-3, 1e-4, 1430, 143000),
              settings=StepSettings(1.0, 1, torch.float16),
              batch_at=lambda _step: tokens, on_step=on_step)

    assert [r.overflow for r in records] == [False, False, False]
    assert all(math.isfinite(r.loss) and math.isfinite(r.grad_norm) for r in records)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert records[0].lr == 0 and torch.equal(weights[0], before)
    assert not torch.equal(weights[1], before)
