"""Branches of the baseline run, and how far their weights drift from it."""

import shutil
from pathlib import Path

from safetensors.torch import load_file


def seed_branch(baseline: Path, branch: Path, *, step: int) -> None:
    """Copy the baseline's full checkpoint at `step` into an unstarted branch.

    A branch that already has a full checkpoint is left alone, so that running
    the same command again resumes it.
    """
    if any((branch / "full").glob("step*.pt")):
        return
    source = baseline / "full" / f"step{step}.pt"
    if not source.is_file():
        raise FileNotFoundError(f"no full checkpoint to branch from: {source}")
    target = branch / "full" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(source, partial)
    partial.rename(target)


def weight_gaps(baseline: Path, branch: Path) -> dict[int, float]:
    """Largest absolute weight difference at each step both runs saved a model."""
    gaps = {}
    for folder in branch.glob("model/step*"):
        other = baseline / "model" / folder.name
        if ".superseded-" in folder.name or not other.is_dir():
            continue
        ours = load_file(folder / "model.safetensors")
        theirs = load_file(other / "model.safetensors")
        gaps[int(folder.name.removeprefix("step"))] = max(
            (ours[name].float() - theirs[name].float()).abs().max().item()
            for name in ours)
    return dict(sorted(gaps.items()))
