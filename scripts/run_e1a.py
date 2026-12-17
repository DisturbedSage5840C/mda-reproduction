#!/usr/bin/env python
"""Run E1a head metrics for one PolyPythia size before advancing to the next."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.checkpoints import load_checkpoint  # noqa: E402
from mdarepro.e0 import bootstrap_mean_intervals  # noqa: E402
from mdarepro.head_scores import score_head_sequences  # noqa: E402
from mdarepro.sequences import random_token_batches, repeated_random_batches  # noqa: E402

PAPER_HEADS = {"14m": ((3, 3), (2, 2)), "31m": ((4, 3), (3, 0)),
               "70m": ((4, 3), (3, 3)), "160m": ((5, 10), (4, 10))}


def model_id(size, seed):
    return f"EleutherAI/pythia-{size}" + ("" if seed == 0 else f"-seed{seed}")


def _rank(values, index):
    return int((values.reshape(-1) > values[index]).sum()) + 1


def run_size(size, *, output_dir, device, n_sequences, bootstrap_resamples):
    """Score seeds 0--9 at steps 1000/2000; do not substitute another loss set."""
    induction_batches = repeated_random_batches(n_sequences=n_sequences, min_len=8, max_len=20,
        vocab_low=1, vocab_high=50277, bos_token_id=0, seed=1234)
    prev_batches = random_token_batches(n_sequences=n_sequences, min_len=8, max_len=20,
        vocab_low=1, vocab_high=50277, bos_token_id=0, seed=1234)
    rows, summaries = [], []
    paper_induction, paper_prev = PAPER_HEADS[size]
    for seed in range(10):
        for step in (1000, 2000):
            model = load_checkpoint(model_id(size, seed), step, device)
            sequence_scores = torch.stack((score_head_sequences(model, induction_batches)[0],
                                           score_head_sequences(model, prev_batches)[1]))
            means = sequence_scores.mean(dim=1).numpy()
            intervals = bootstrap_mean_intervals(sequence_scores, n_resamples=bootstrap_resamples,
                                                 seed=1234).numpy()
            best_induction = tuple(int(x) for x in np.unravel_index(np.argmax(means[0]), means[0].shape))
            best_prev = tuple(int(x) for x in np.unravel_index(np.argmax(means[1]), means[1].shape))
            summaries.append({
                "model": model_id(size, seed), "seed": seed, "step": step,
                "held_out_loss": "", "held_out_loss_status": "unavailable: fixed Pile validation slice not present",
                "best_induction_layer": best_induction[0], "best_induction_head": best_induction[1],
                "best_induction": means[0][best_induction],
                "best_prev_token_layer": best_prev[0], "best_prev_token_head": best_prev[1],
                "best_prev_token": means[1][best_prev],
                "paper_induction": means[0][paper_induction],
                "paper_induction_rank": _rank(means[0], paper_induction),
                "paper_prev_token": means[1][paper_prev],
                "paper_prev_token_rank": _rank(means[1], paper_prev),
            })
            for layer in range(model.cfg.n_layers):
                for head in range(model.cfg.n_heads):
                    rows.append({"model": model_id(size, seed), "seed": seed, "step": step,
                        "layer": layer, "head": head, "induction": means[0, layer, head],
                        "induction_ci_low": intervals[0, 0, layer, head],
                        "induction_ci_high": intervals[0, 1, layer, head],
                        "prev_token": means[1, layer, head],
                        "prev_token_ci_low": intervals[1, 0, layer, head],
                        "prev_token_ci_high": intervals[1, 1, layer, head]})
            print(f"scored {size} seed {seed} step {step}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in (("head_scores.csv", rows), ("summary.csv", summaries)):
        with (output_dir / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=PAPER_HEADS, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-sequences", type=int, default=1000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()
    run_size(args.size, output_dir=ROOT / "results" / "e1a" / f"pythia-{args.size}",
             device=args.device, n_sequences=args.n_sequences,
             bootstrap_resamples=args.bootstrap_resamples)


if __name__ == "__main__":
    main()
