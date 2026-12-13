#!/bin/bash
# Usage: bash scripts/qwen-mac.sh [tune|ask|serve|check] [options]
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "Run from a native Apple silicon macOS terminal (arm64)." >&2
  exit 1
fi
export QWEN_HOME="${QWEN_HOME:-$HOME/Library/Application Support/low-memory-llm-guide}"
venv="$QWEN_HOME/mlx-lm-0.32.2"
if [ ! -x "$venv/bin/python" ]; then
  for candidate in python3.12 python3.13 python3.11 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import platform,sys; sys.exit(not (platform.machine()=="arm64" and (3,11)<=sys.version_info[:2]<=(3,13)))'; then
      "$candidate" -m venv "$venv"
      break
    fi
  done
fi
if [ ! -x "$venv/bin/python" ]; then
  echo "Install native Python 3.12 for macOS and retry." >&2
  exit 1
fi
if ! "$venv/bin/python" -c 'import importlib.metadata as m; assert m.version("mlx-lm")=="0.32.2"; import mlx_lm' 2>/dev/null; then
  "$venv/bin/python" -m pip install 'mlx-lm==0.32.2'
  "$venv/bin/python" -m pip check
fi
exec "$venv/bin/python" "$root/qwen_mac.py" "$@"
