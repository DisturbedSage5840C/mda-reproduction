"""Turn the training log into a status page. Standard library only."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from statistics import median

STEP_LINE = re.compile(
    r"^(\S+ \S+?),\d+ step (\d+) loss ([\d.]+) overflow (True|False) ([\d.]+) s")
STALL_AFTER = timedelta(minutes=20)  # a step takes about 4-5 minutes
RECENT_STEPS = 20
REFRESH_SECONDS = 30


@dataclass(frozen=True)
class Step:
    when: datetime
    step: int
    loss: float
    seconds: float


@dataclass(frozen=True)
class Status:
    state: str  # running, stalled, stopped or finished
    step: int
    end_step: int
    loss: float | None
    seconds_left: float | None
    last_seen: datetime | None


def parse_steps(lines) -> list[Step]:
    """One entry per step; a resumed run replaces everything after its restart."""
    steps: dict[int, Step] = {}
    for line in lines:
        match = STEP_LINE.match(line)
        if not match:
            continue
        number = int(match[2])
        steps = {n: s for n, s in steps.items() if n < number}
        steps[number] = Step(datetime.fromisoformat(match[1]), number,
                             float(match[3]), float(match[5]))
    return list(steps.values())


def summarise(steps: list[Step], *, end_step: int, running: bool, now: datetime) -> Status:
    last = steps[-1] if steps else None
    done = last.step if last else 0
    if done >= end_step:
        state = "finished"
    elif not running:
        state = "stopped"
    elif last and now - last.when > STALL_AFTER:
        state = "stalled"
    else:
        state = "running"
    typical = median(s.seconds for s in steps[-RECENT_STEPS:]) if steps else None
    return Status(state, done, end_step, last.loss if last else None,
                  (end_step - done) * typical if typical else None,
                  last.when if last else None)


def _loss_chart(steps: list[Step]) -> str:
    if len(steps) < 2:
        return "<p>Not enough steps for a chart yet.</p>"
    low, high = min(s.loss for s in steps), max(s.loss for s in steps)
    first, last = steps[0].step, steps[-1].step
    points = " ".join(
        f"{600 * (s.step - first) / (last - first):.1f},"
        f"{150 - 150 * (s.loss - low) / ((high - low) or 1):.1f}" for s in steps)
    return (f'<svg viewBox="0 -4 600 158" width="100%"><polyline points="{points}" '
            f'fill="none" stroke="currentColor" stroke-width="2"/></svg>'
            f"<p>Loss {high:.2f} to {low:.2f}, steps {first} to {last}</p>")


def _headline(status: Status, stages: list) -> str:
    running = [s.name for s in stages if s.state == "running"]
    if running:
        return running[0]
    if status.state == "running":
        return "Training"
    return "Nothing running"


def _stage_section(stages: list) -> str:
    if not stages:
        return ""
    now_running = "".join(
        f'<h2 class="running">Now: {escape(s.name)}</h2><p>{escape(s.detail)}</p>'
        + (f'<progress value="{s.done}" max="{s.total}"></progress>' if s.total else "")
        for s in stages if s.state == "running") or '<h2 class="stopped">Nothing is running</h2>'
    body = "".join(
        f"<tr><th>{i}. {escape(s.name)}</th><td>{escape(s.state)}</td>"
        f"<td>{escape(s.detail)}</td></tr>" for i, s in enumerate(stages, 1))
    return f"{now_running}<h3>All stages</h3><table>{body}</table>"


def render(status: Status, steps: list[Step], *, rows: list[tuple[str, str]],
           now: datetime, stages: list = ()) -> str:
    percent = 100 * status.step / status.end_step
    if status.seconds_left is None or status.state != "running":
        finish = "unknown while not running"
    else:
        done_at = now + timedelta(seconds=status.seconds_left)
        finish = (f"{done_at:%a %d %b, %H:%M} "
                  f"({status.seconds_left / 86400:.1f} days of running left)")
    training = [("Loss", "-" if status.loss is None else f"{status.loss:.4f}"),
                ("Expected finish", finish),
                ("Last step logged", f"{status.last_seen:%d %b %H:%M}"
                 if status.last_seen else "-")]
    facts = [*(() if stages and status.state == "finished" else training), *rows]
    table = "".join(f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in facts)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{REFRESH_SECONDS}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(_headline(status, stages))} - reproduction</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 16px system-ui; max-width: 640px; margin: 32px auto; padding: 0 16px; }}
progress {{ width: 100%; height: 24px; }}
th {{ text-align: left; padding: 4px 24px 4px 0; vertical-align: top; }}
.running, .finished {{ color: green; }} .stalled, .stopped {{ color: #c0392b; }}
</style></head><body>
<h1>Pythia-14M reproduction</h1>
<h2 class="{status.state}">Training {status.state.upper()}</h2>
{_stage_section(stages)}<p>Training: step {status.step} of {status.end_step} ({percent:.1f}%)</p>
<progress value="{status.step}" max="{status.end_step}"></progress>
<table>{table}</table>
{_loss_chart(steps)}
<p>Updated {now:%H:%M:%S}; refreshes every {REFRESH_SECONDS} s.</p>
</body></html>"""
