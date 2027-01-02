"""Where each stage of the reproduction stands. Pure functions, standard library only."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median

SCORE_LINE = re.compile(r"^(\S+ \S+?),\d+ step (\d+): loss ")
RECENT_STEPS = 20


@dataclass(frozen=True)
class Stage:
    name: str
    state: str  # done, running, part done, stopped or not started
    detail: str
    done: int = 0
    total: int = 0


def _finish(now: datetime, seconds: float) -> str:
    return f"finishes about {now + timedelta(seconds=seconds):%a %H:%M}"


def scoring_stage(lines, *, total: int, running: bool, written: bool,
                  now: datetime) -> Stage:
    name = "Score our model"
    times = [datetime.fromisoformat(m[1]) for m in map(SCORE_LINE.match, lines) if m]
    done = len(times)
    if written:
        return Stage(name, "done", "results written", total, total)
    if not running:
        state = "stopped" if done else "not started"
        return Stage(name, state, f"{done} of {total} saved points" if done else "",
                     done, total)
    detail = f"{done} of {total} saved points"
    if done >= 2:
        each = (times[-1] - times[0]).total_seconds() / (done - 1)
        detail += f", {_finish(now, (total - done) * each)}"
    return Stage(name, "running", detail, done, total)


def comparison_stage(saved: set[int], *, wanted: tuple[int, ...], running: bool) -> Stage:
    have = [s for s in wanted if s in saved]
    missing = [s for s in wanted if s not in saved]
    state = ("running" if running else "done" if not missing
             else "part done" if have else "not started")
    detail = f"steps still to save: {', '.join(map(str, missing))}" if missing else "all saved"
    return Stage("Loss comparison with the public model", state, detail,
                 len(have), len(wanted))


def noop_stage(steps, *, start: int, end: int, running: bool, now: datetime) -> Stage:
    name = "No-op check"
    total = end - start
    if not steps:
        return Stage(name, "running" if running else "not started",
                     "starting" if running else "", 0, total)
    last = steps[-1]
    done = last.step - start
    detail = f"step {last.step} of {end}, loss {last.loss:.4f}"
    if last.step >= end:
        return Stage(name, "done", detail, total, total)
    if running:
        each = median(s.seconds for s in steps[-RECENT_STEPS:])
        detail += f", {_finish(now, (end - last.step) * each)}"
    return Stage(name, "running" if running else "stopped", detail, done, total)


def influence_stage(run_rows: list[dict], wanted: tuple[str, ...], *,
                    running: bool) -> Stage:
    finished = {r["config"] for r in run_rows
                if r["run_id"].startswith("influence-") and r["outcome"] == "ok"}
    done = len(finished & set(wanted))
    state = ("running" if running else "done" if done == len(wanted)
             else "part done" if done else "not started")
    return Stage("Influence scoring", state, f"{done} of {len(wanted)} behaviours scored",
                 done, len(wanted))


def retrain_stage(name: str, commands: str, keyword: str) -> Stage:
    """A retraining run of this kind is one whose config name holds the keyword."""
    running = any("branch_e1b.py" in line and keyword in line
                  for line in commands.splitlines())
    return Stage(name, "running" if running else "not started", "")
