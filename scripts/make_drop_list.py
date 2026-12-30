#!/usr/bin/env python
"""Save the records a deletion run drops, chosen from a folder of influence scores.

Usage: python scripts/make_drop_list.py --scores <out>/scores/<probe> --k 100000 \
           --side top --seed 1234 --out <ssd>/mda-reproduction/drop_lists/<name>.npz
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.intervention import SIDES, write_drop_list  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--k", required=True, type=int)
    parser.add_argument("--side", required=True, choices=SIDES)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_drop_list(args.scores, args.out, k=args.k, side=args.side, seed=args.seed)


if __name__ == "__main__":
    main()
