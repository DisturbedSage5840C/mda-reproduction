"""Where a named head stands among all heads at one checkpoint."""

import csv
from pathlib import Path

INT_FIELDS = ("step", "layer", "head")


def read_scores(path):
    """Rows of a head_scores.csv with step/layer/head as int and scores as float."""
    with Path(path).open(newline="") as handle:
        return [{key: int(value) if key in INT_FIELDS else float(value)
                 for key, value in row.items()}
                for row in csv.DictReader(handle)]


def standing(rows, step, layer, head, metric):
    """Rank and score of (layer, head) at `step`, next to the top head.

    Rank is 1 plus the number of heads scoring strictly higher, so ties share one.
    """
    at_step = [r for r in rows if r["step"] == step]
    named = [r for r in at_step if r["layer"] == layer and r["head"] == head]
    if not named:
        raise ValueError(f"no row for L{layer}H{head} at step {step}")
    score = named[0][metric]
    top = max(at_step, key=lambda r: r[metric])
    return {"rank": 1 + sum(r[metric] > score for r in at_step), "score": score,
            "heads": len(at_step), "top_layer": top["layer"], "top_head": top["head"],
            "top_score": top[metric]}
