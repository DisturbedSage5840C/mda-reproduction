"""One line per head: score against training step."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = (("induction", "Induction score"), ("prev_token", "Previous-token score"))
LABELLED_HEADS = 3


def plot_head_scores(rows, path):
    """rows: dicts with step, layer, head, induction, prev_token."""
    heads = sorted({(r["layer"], r["head"]) for r in rows})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12, 4.5), sharey=True)
    for axis, (key, title) in zip(axes, PANELS):
        series = {h: sorted((r["step"], r[key]) for r in rows
                            if (r["layer"], r["head"]) == h) for h in heads}
        top = sorted(heads, key=lambda h: series[h][-1][1], reverse=True)[:LABELLED_HEADS]
        for head in heads:
            steps, values = zip(*series[head])
            named = head in top
            axis.plot(steps, values, marker="o", markersize=3,
                      label=f"L{head[0]}H{head[1]}" if named else None,
                      color=None if named else "0.75", zorder=3 if named else 1)
        axis.set_xscale("symlog", linthresh=1)
        axis.set_title(title)
        axis.set_xlabel("training step")
        axis.legend(title="highest at last step")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
