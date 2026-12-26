#!/usr/bin/env bash
# Run a command inside the project environment. Usage: run.sh <cmd> [args...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SYNPLAN_REPO="${SYNPLAN_REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$SYNPLAN_REPO${PYTHONPATH:+:$PYTHONPATH}"
VENV_DIR="${SYNPLAN_VENV:-$SYNPLAN_REPO/.venv}"
if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi
cd "$SYNPLAN_REPO"
exec "$@"
