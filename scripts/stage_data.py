#!/usr/bin/env python
"""Usage: .venv/bin/python scripts/stage_data.py --config configs/stage_e1b.yaml \\
          --ssd-root <ssd>/mda-reproduction

Downloads about 32 GB to the SSD. Safe to rerun: partial files resume.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.http_source import http_stream  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402
from mdarepro.staging import run_stage  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_stage(args.config, ssd_root=args.ssd_root, root=ROOT,
              commit=current_commit(ROOT), stream=http_stream)


if __name__ == "__main__":
    main()
