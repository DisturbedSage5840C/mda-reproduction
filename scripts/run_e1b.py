#!/usr/bin/env python
"""Train E1b on the laptop from the public step0 weights, resuming if it can.

Usage: python scripts/run_e1b.py --config configs/e1b_timing.yaml --ssd-root <ssd>/mda-reproduction
"""

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import GPTNeoXForCausalLM  # noqa: E402

from mdarepro.e1b_config import E1bConfig, load_e1b_config  # noqa: E402
from mdarepro.e1b_loop import LossScaler  # noqa: E402
from mdarepro.e1b_run import run_e1b  # noqa: E402
from mdarepro.loss_scaler import DynamicLossScaler  # noqa: E402
from mdarepro.readings import read_machine  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def load_model(cfg: E1bConfig) -> torch.nn.Module:
    model = GPTNeoXForCausalLM.from_pretrained(
        cfg.model_name, revision=cfg.model_revision, local_files_only=True,
        torch_dtype=torch.float32)
    model.config.use_cache = False
    return model


def scaler_from(cfg: E1bConfig, state: dict) -> LossScaler:
    return DynamicLossScaler.restore(
        state, initial_scale=cfg.initial_loss_scale, window=cfg.loss_scale_window,
        min_scale=cfg.min_loss_scale, hysteresis=cfg.loss_scale_hysteresis)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not args.ssd_root.is_dir():
        parser.error(f"--ssd-root is not a folder: {args.ssd_root}")
    run_e1b(args.config, ssd_root=args.ssd_root, root=ROOT, commit=current_commit(ROOT),
            load_model=load_model,
            scaler_from=partial(scaler_from, load_e1b_config(args.config)),
            measure=lambda: read_machine("mps"))


if __name__ == "__main__":
    main()
