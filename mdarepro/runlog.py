"""The run table: one row per run, traceable to a git commit."""

import csv
import subprocess
from pathlib import Path

COLUMNS = ("run_id", "commit", "config", "seed", "outcome", "wall_seconds")


def current_commit(repo_root):
    """HEAD hash, with '-dirty' appended if tracked or new files differ from it."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo_root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    dirty = git("status", "--porcelain", "--", ".", ":!runs", ":!results")
    return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")


def append_run(table_path, **row):
    if set(row) != set(COLUMNS):
        raise ValueError(f"run row needs exactly {COLUMNS}, got {tuple(row)}")
    path = Path(table_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
