#!/usr/bin/env python
"""Usage: .venv/bin/python scripts/summarize_e0.py

Markdown table of where the paper's heads stand in the E0 results.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.ranking import read_scores, standing  # noqa: E402

# Paper Tables 4 and 5, (layer, head), 0-based.
PAPER_HEADS = {
    "14m": {"induction": (3, 3), "prev_token": (2, 2)},
    "31m": {"induction": (4, 3), "prev_token": (3, 0)},
    "70m": {"induction": (4, 3), "prev_token": (3, 3)},
    "160m": {"induction": (5, 10), "prev_token": (4, 10)},
}
FIRST_STEP = 1000


def table(results_root=ROOT / "results" / "e0"):
    lines = ["| Run | Metric | Step | Paper head | Score | Rank | Top head | Top score |",
             "|---|---|---|---|---|---|---|---|"]
    for path in sorted(Path(results_root).glob("*/head_scores.csv")):
        rows = read_scores(path)
        run = path.parent.name
        heads = PAPER_HEADS[run.split("-")[1]]
        for metric, (layer, head) in heads.items():
            for step in sorted({r["step"] for r in rows if r["step"] >= FIRST_STEP}):
                s = standing(rows, step, layer, head, metric)
                lines.append(
                    f"| {run} | {metric} | {step} | L{layer}H{head} | {s['score']:.2f} "
                    f"| {s['rank']} of {s['heads']} | L{s['top_layer']}H{s['top_head']} "
                    f"| {s['top_score']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
