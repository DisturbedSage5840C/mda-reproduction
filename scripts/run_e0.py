#!/usr/bin/env python
"""Usage: .venv/bin/python scripts/run_e0.py --config configs/e0_pythia14m.yaml"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.checkpoints import load_checkpoint  # noqa: E402
from mdarepro.config import load_e0_config  # noqa: E402
from mdarepro.e0 import run_e0  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402

PYTHIA_EOS_ID = 0  # <|endoftext|>, Pythia's document separator, used as BOS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_e0_config(args.config)
    run_e0(cfg, config_path=args.config, root=ROOT, load_model=load_checkpoint,
           commit=current_commit(ROOT), bos_token_id=PYTHIA_EOS_ID)


if __name__ == "__main__":
    main()
