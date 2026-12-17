#!/usr/bin/env python
"""Usage: .venv/bin/python scripts/pin_heldout.py --config configs/heldout_slice.yaml

Downloads about 4 MB (byte ranges only) from the official dataset.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.heldout import run_pin  # noqa: E402
from mdarepro.http_source import http_source  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    record = run_pin(args.config, root=ROOT, commit=current_commit(ROOT),
                     source_for=http_source)
    logging.info("records %d-%d, bytes %d-%d, sha256 %s", record["first_record"],
                 record["last_record"], record["first_byte"], record["end_byte"],
                 record["sha256"])


if __name__ == "__main__":
    main()
