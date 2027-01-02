#!/bin/sh
# Wait for the training run to save step 2,100, then start the no-intervention branch.
# Usage: scripts/queue_noop.sh <ssd>/mda-reproduction <log file>
# Safe to run again after a reboot: the branch resumes where it stopped.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
final="$1/checkpoints/e1b-14m-mps-v2/full/step2100.pt"
while [ ! -f "$final" ] || pgrep -f "scripts/run_e1b.py" >/dev/null; do sleep 300; done
exec caffeinate -is "$root/.venv/bin/python" "$root/scripts/branch_e1b.py" \
    --config "$root/configs/e1b_noop.yaml" --from-step 800 --ssd-root "$1" >>"$2" 2>&1
