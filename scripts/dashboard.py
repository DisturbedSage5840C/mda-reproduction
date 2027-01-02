#!/usr/bin/env python
"""Serve a live status page on this Mac only. Reads files; never touches the run.

Usage: scripts/dashboard.py --log <log> --ssd-root <ssd>/mda-reproduction
then open http://127.0.0.1:8765
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from mdarepro.dashboard import parse_steps, render, summarise  # noqa: E402
from mdarepro.stages import (Stage, comparison_stage, influence_stage,  # noqa: E402
                             noop_stage, retrain_stage, scoring_stage)

COMPARED_STEPS = (128, 256, 512, 1000, 2000)
NOOP_FROM = 800  # the step the no-op branch resumes from (SPEC E1b)
INFLUENCE_CONFIGS = ("configs/influence_induction_14m.yaml",
                     "configs/influence_prevtoken_14m.yaml")


def _output(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def _free(path: Path) -> str:
    try:
        return f"{shutil.disk_usage(path).free / 1e9:.0f} GB"
    except OSError:
        return "NOT REACHABLE (is it plugged in?)"


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text().splitlines()
    except OSError:
        return []


def _saved_comparisons() -> set[int]:
    saved = set()
    for path in (ROOT / "results/compare-v2").glob("*.json"):
        try:
            saved |= {row["step"] for row in json.loads(path.read_text())["steps"]}
        except (OSError, ValueError, KeyError):
            continue  # half-written or not a comparison: not counted as saved
    return saved


def _stages(log: Path, ssd_root: Path, training_done: bool, now: datetime) -> list[Stage]:
    commands = _output("pgrep", "-fl", r"scripts/.*\.py")
    noop = yaml.safe_load((ROOT / "configs/e1b_noop.yaml").read_text())
    saved_models = len(list((ssd_root / "checkpoints/e1b-14m-mps-v2/model").glob("step*")))
    try:
        with (ROOT / "runs/run_table.csv").open(newline="") as handle:
            run_rows = list(csv.DictReader(handle))
    except OSError:
        run_rows = []
    return [
        Stage("Training to step 2,100", "done" if training_done else
              "running" if "scripts/run_e1b.py" in commands else "stopped", ""),
        scoring_stage(_lines(log.with_name("score_own.log")), total=saved_models,
                      running="score_own.py" in commands,
                      written=(ROOT / "results/e1b-v2/summary.csv").exists(), now=now),
        comparison_stage(_saved_comparisons(), wanted=COMPARED_STEPS,
                         running="compare_public.py" in commands),
        noop_stage(parse_steps(_lines(log.with_name("e1b_noop.log"))), start=NOOP_FROM,
                   end=noop["end_step"], running="e1b_noop.yaml" in commands, now=now),
        influence_stage(run_rows, INFLUENCE_CONFIGS,
                        running="score_influence.py" in commands),
        retrain_stage("Deletion test", commands, "delet"),
        retrain_stage("Insertion test", commands, "insert"),
        Stage("Write-up", "not started", "at the end"),
    ]


def _rows(ssd_root: Path) -> list[tuple[str, str]]:
    saves = [int(p.stem.removeprefix("step"))
             for p in (ssd_root / "checkpoints/e1b-14m-mps-v2/full").glob("step*.pt")]
    return [
        ("Newest training save", f"step {max(saves)}" if saves else "none found"),
        ("Internal disk free", _free(Path.home())),
        ("SSD free", _free(ssd_root)),
        ("Swap", _output("sysctl", "-n", "vm.swapusage") or "-"),
        ("Power", "on battery: PLUG IN" if "Battery Power" in _output("pmset", "-g", "ps")
         else "plugged in"),
    ]


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, log: Path, ssd_root: Path, end_step: int, **kwargs):
        self.log, self.ssd_root, self.end_step = log, ssd_root, end_step
        super().__init__(*args, **kwargs)

    def do_GET(self):  # noqa: N802
        now = datetime.now()
        steps = parse_steps(_lines(self.log))
        running = bool(_output("pgrep", "-f", "scripts/run_e1b.py"))
        status = summarise(steps, end_step=self.end_step, running=running, now=now)
        stages = _stages(self.log, self.ssd_root, status.state == "finished", now)
        page = render(status, steps, rows=_rows(self.ssd_root), now=now, stages=stages)
        body = page.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    end_step = yaml.safe_load((ROOT / "configs/e1b_train.yaml").read_text())["end_step"]
    handler = partial(Handler, log=args.log, ssd_root=args.ssd_root, end_step=end_step)
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
