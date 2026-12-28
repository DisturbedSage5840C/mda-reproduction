#!/usr/bin/env python
"""Compare our early checkpoints with the public ones (weights and held-out loss).

Usage: scripts/compare_public.py --config configs/compare_public.yaml --ssd-root PATH
Reads our checkpoints and cached public weights only; nothing is downloaded.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import GPTNeoXForCausalLM  # noqa: E402

from mdarepro.public_comparison import run_comparison  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def load_public(model_id: str, step: int) -> tuple[torch.nn.Module, str]:
    model = GPTNeoXForCausalLM.from_pretrained(
        model_id, revision=f"step{step}", local_files_only=True, torch_dtype=torch.float32)
    return model, str(model.config._commit_hash)


def load_own(path: Path) -> torch.nn.Module:
    return GPTNeoXForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_comparison(args.config, ssd_root=args.ssd_root, root=ROOT,
                   commit=current_commit(ROOT), load_public=load_public, load_own=load_own)


if __name__ == "__main__":
    main()
