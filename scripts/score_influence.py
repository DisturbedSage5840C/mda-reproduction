#!/usr/bin/env python
"""EK-FAC influence of every window sample on one head, at the window's last checkpoint.

Usage: scripts/score_influence.py --config configs/influence_prevtoken_14m.yaml \
           --ssd-root <ssd>/mda-reproduction [--head own|paper] [--limit N]
Stop it whenever needed and start the same command again: it carries on from saved progress.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from transformers import GPTNeoXForCausalLM  # noqa: E402

from mdarepro.checkpoints import hooked_from_hf  # noqa: E402
from mdarepro.influence import prepare_model  # noqa: E402
from mdarepro.influence_run import (load_influence_config, run_influence,  # noqa: E402
                                    target_head)
from mdarepro.pile_index import file_source, read_records  # noqa: E402
from mdarepro.runlog import current_commit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    parser.add_argument("--head", choices=("own", "paper"), default="own")
    parser.add_argument("--limit", type=int, help="only the first N records, for timing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_influence_config(args.config)
    train = yaml.safe_load((ROOT / "configs" / "e1b_train.yaml").read_text())
    data = args.ssd_root / train["data_dir"]
    idx, binary = file_source(data / train["idx_file"]), file_source(data / train["shard_file"])

    def read(start: int, count: int) -> torch.Tensor:
        records = read_records(idx, binary, start, count, train["record_len"])
        return torch.from_numpy(records.astype(np.int64))

    def load_model(folder: Path):
        layer, head = target_head(cfg, args.head, ROOT)
        saved = GPTNeoXForCausalLM.from_pretrained(
            folder, local_files_only=True, torch_dtype=torch.float32).eval()
        return prepare_model(hooked_from_hf(cfg.reference_model, saved, cfg.device),
                             layer, head)

    run_influence(args.config, ssd_root=args.ssd_root, root=ROOT,
                  commit=current_commit(ROOT), head_choice=args.head, limit=args.limit,
                  read=read, load_model=load_model)


if __name__ == "__main__":
    main()
