#!/usr/bin/env python
"""Score our own E1b checkpoints: every head, and the held-out loss (Gate A).

Usage: scripts/score_own.py --config configs/score_own.yaml --ssd-root <ssd>/mda-reproduction
Reads cached weights and local checkpoints only.
"""

import argparse
import json
import logging
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import GPTNeoXForCausalLM  # noqa: E402

from mdarepro.checkpoints import hooked_from_hf  # noqa: E402
from mdarepro.loss_bands import load_slice  # noqa: E402
from mdarepro.own_scoring import load_own_scoring_config, run_own_scoring  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def load_own(reference_model: str, device: str, folder: Path):
    """Our checkpoint in fp32, as the hooked model for patterns and as saved for the loss."""
    model = GPTNeoXForCausalLM.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.float32).eval()
    return hooked_from_hf(reference_model, model, device), model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_own_scoring_config(args.config)
    tokens = load_slice(ROOT / cfg.slice_data,
                        json.loads((ROOT / cfg.slice_record).read_text()))
    run_own_scoring(args.config, ssd_root=args.ssd_root, root=ROOT,
                    commit=current_commit(ROOT), tokens=tokens,
                    load_model=partial(load_own, cfg.reference_model, cfg.device))


if __name__ == "__main__":
    main()
