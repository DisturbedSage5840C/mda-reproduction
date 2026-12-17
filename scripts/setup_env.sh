#!/usr/bin/env bash
# Build the project environment. Run from anywhere: scripts/setup_env.sh
# third_party/ is never written to: the patched TransformerLens is copied first (PATCHES.md P1).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
libs="$root/third_party/Mechanistic-Data-Attribution/libs"
[ -f "$libs/setup.py" ] || { echo "missing $libs: run 'git submodule update --init'" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }

build="$(mktemp -d)"
cp -R "$libs/." "$build"
touch "$build/transformer_lens/factories/__init__.py" \
      "$build/transformer_lens/components/mlps/__init__.py"

uv venv --allow-existing --python 3.10 "$root/.venv"
VIRTUAL_ENV="$root/.venv" uv pip install -r "$root/requirements.txt"
VIRTUAL_ENV="$root/.venv" uv pip install --reinstall-package transformer-lens "$build"
