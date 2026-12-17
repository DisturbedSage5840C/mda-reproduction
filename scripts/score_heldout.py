#!/usr/bin/env python
"""Score the public PolyPythia checkpoints on the held-out slice and build the loss bands.

Usage: scripts/score_heldout.py --config configs/heldout_scoring.yaml
Reads cached weights only; nothing is downloaded.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import GPTNeoXForCausalLM  # noqa: E402

from mdarepro.loss_bands import run_scoring  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def load_public(model_id: str, step: int) -> tuple[torch.nn.Module, str]:
    """The cached public checkpoint in fp32, and the Hub commit it came from."""
    model = GPTNeoXForCausalLM.from_pretrained(
        model_id, revision=f"step{step}", local_files_only=True, torch_dtype=torch.float32)
    return model, str(model.config._commit_hash)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bands = run_scoring(args.config, root=ROOT, commit=current_commit(ROOT),
                        load_model=load_public)
    for step, band in bands["bands"].items():
        logging.info("step %s: band [%.4f, %.4f], mean %.4f, SD %.4f",
                     step, band["low"], band["high"], band["mean"], band["sd"])


if __name__ == "__main__":
    main()
