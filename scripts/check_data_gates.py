#!/usr/bin/env python
"""Usage: .venv/bin/python scripts/check_data_gates.py --config configs/data_gates.yaml \\
          --ssd-root <ssd>/mda-reproduction --official-dir <dir with mmap_dataset.py>

mmap_dataset.py comes from EleutherAI/pythia, utils/, at the commit in the config.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.data_gates import run_gates  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    parser.add_argument("--official-dir", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = run_gates(args.config, ssd_root=args.ssd_root,
                       official_dir=args.official_dir, root=ROOT,
                       commit=current_commit(ROOT))
    logging.info("gates passed: %s", result)


if __name__ == "__main__":
    main()
