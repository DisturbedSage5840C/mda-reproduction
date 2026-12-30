#!/usr/bin/env python
"""Run a branch of E1b from a baseline checkpoint and compare it with the baseline.

Usage: python scripts/branch_e1b.py --config configs/e1b_noop.yaml --from-step 800 \
           --ssd-root <ssd>/mda-reproduction
A deletion run adds --drop-list <file from make_drop_list.py>; --from-step 0 starts from
the public step0 weights. Running it again resumes the branch.
"""

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from mdarepro.branch import loss_gaps, seed_branch, weight_gaps  # noqa: E402
from mdarepro.e1b_config import load_e1b_config  # noqa: E402
from mdarepro.e1b_run import run_e1b  # noqa: E402
from mdarepro.intervention import load_deletion  # noqa: E402
from mdarepro.readings import read_machine  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402
from run_e1b import load_model, scaler_from  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=ROOT / "configs" / "e1b_train.yaml")
    parser.add_argument("--from-step", required=True, type=int)
    parser.add_argument("--ssd-root", required=True, type=Path)
    parser.add_argument("--drop-list", type=Path)
    parser.add_argument("--renormalise", action="store_true",
                        help="Q10 sensitivity run: average over the kept samples only")
    args = parser.parse_args()
    if args.renormalise and not args.drop_list:
        parser.error("--renormalise needs --drop-list")
    deletion = (load_deletion(args.drop_list, renormalise=args.renormalise)
                if args.drop_list else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_e1b_config(args.config)
    baseline = args.ssd_root / load_e1b_config(args.baseline).checkpoint_dir
    branch = args.ssd_root / cfg.checkpoint_dir
    if baseline == branch:
        parser.error("the branch must not write into the baseline's checkpoint folder")
    if args.from_step:
        seed_branch(baseline, branch, step=args.from_step)
    run_e1b(args.config, ssd_root=args.ssd_root, root=ROOT, commit=current_commit(ROOT),
            load_model=load_model, scaler_from=partial(scaler_from, cfg),
            measure=lambda: read_machine("mps"), deletion=deletion)
    for step, gap in weight_gaps(baseline, branch).items():
        logging.info("step %d: largest weight difference from the baseline %.3g", step, gap)
    base_logs = load_e1b_config(args.baseline).log_dir
    gaps = loss_gaps(args.ssd_root / base_logs, args.ssd_root / cfg.log_dir)
    if gaps:
        logging.info("loss against the baseline over %d steps: largest difference %.3g",
                     len(gaps), max(map(abs, gaps.values())))


if __name__ == "__main__":
    main()
