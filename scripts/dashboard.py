#!/usr/bin/env python
"""Serve a live status page on this Mac only. Reads files; never touches the run.

Usage: scripts/dashboard.py --log <log> --ssd-root <ssd>/mda-reproduction
then open http://127.0.0.1:8765
"""

import argparse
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


def _output(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def _free(path: Path) -> str:
    try:
        return f"{shutil.disk_usage(path).free / 1e9:.0f} GB"
    except OSError:
        return "NOT REACHABLE (is it plugged in?)"


def _rows(ssd_root: Path, end_step: int) -> list[tuple[str, str]]:
    saves = [int(p.stem.removeprefix("step"))
             for p in (ssd_root / "checkpoints/e1b-14m-mps/full").glob("step*.pt")]
    scored = (ROOT / "results/e1b/summary.csv").exists()
    return [
        ("Newest resumable save", f"step {max(saves)}" if saves else "none found"),
        ("Internal disk free", _free(Path.home())),
        ("SSD free", _free(ssd_root)),
        ("Swap", _output("sysctl", "-n", "vm.swapusage") or "-"),
        ("Power", "on battery: PLUG IN" if "Battery Power" in _output("pmset", "-g", "ps")
         else "plugged in"),
        ("Gate A scoring", "results written" if scored
         else f"waiting for step {end_step}"),
        ("Later stages", "not started (no-op, influence, deletion, insertion)"),
    ]


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, log: Path, ssd_root: Path, end_step: int, **kwargs):
        self.log, self.ssd_root, self.end_step = log, ssd_root, end_step
        super().__init__(*args, **kwargs)

    def do_GET(self):  # noqa: N802
        try:
            lines = self.log.read_text().splitlines()
        except OSError:
            lines = []
        now = datetime.now()
        steps = parse_steps(lines)
        running = bool(_output("pgrep", "-f", "scripts/run_e1b.py"))
        status = summarise(steps, end_step=self.end_step, running=running, now=now)
        page = render(status, steps, rows=_rows(self.ssd_root, self.end_step), now=now)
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
