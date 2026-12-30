"""Deletion: train as the baseline did, with the loss of chosen records zeroed."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mdarepro.influence import ranked

SIDES = ("top", "bottom", "random")


@dataclass(frozen=True)
class Deletion:
    dropped: np.ndarray  # sorted, unique record indices
    digest: str  # identifies the list and the normalisation in checkpoints
    renormalise: bool = False  # Q10: False keeps the original batch denominator

    def keep(self, data_step: int, batch_size: int) -> torch.Tensor | None:
        """Loss weight of each sample of batch `data_step`; None if all are kept."""
        first = data_step * batch_size
        low, high = np.searchsorted(self.dropped, (first, first + batch_size))
        if low == high:
            return None
        weights = torch.ones(batch_size)
        weights[torch.from_numpy(self.dropped[low:high] - first)] = 0
        if self.renormalise:
            if high - low == batch_size:
                raise ValueError(f"batch {data_step} is dropped whole")
            weights *= batch_size / (batch_size - (high - low))
        return weights


def write_drop_list(scores_dir: Path, path: Path, *, k: int, side: str, seed: int) -> None:
    """Save `k` records to delete: an end of the ranking, or a random control."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, not {side!r}")
    everything = np.sort(ranked(scores_dir, None)[0]["index"])
    if not 1 <= k <= len(everything):
        raise ValueError(f"k is {k}, {len(everything)} records are scored")
    top, bottom = ranked(scores_dir, k)
    if side == "random":
        chosen = np.random.default_rng(seed).choice(everything, k, replace=False)
    else:
        chosen = {"top": top, "bottom": bottom}[side]["index"]
    with Path(path).open("xb") as handle:  # a list in use must never change
        np.savez(handle, dropped=np.sort(chosen), side=side, k=k, seed=seed,
                 scores_dir=str(scores_dir))


def load_deletion(path: Path, *, renormalise: bool = False) -> Deletion:
    with np.load(path) as saved:
        dropped = np.unique(saved["dropped"].astype(np.int64))
    digest = hashlib.sha256(dropped.tobytes()).hexdigest()[:16]
    return Deletion(dropped, digest + ("-renormalised" if renormalise else ""),
                    renormalise)
