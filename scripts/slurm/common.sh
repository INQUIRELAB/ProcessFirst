#!/usr/bin/env bash
# Shared environment for all Slurm jobs. Sourced, not submitted.
# Site-specific values come from environment variables (never hard-coded credentials):
#   SYNPLAN_REPO   repository checkout (default: SLURM_SUBMIT_DIR or $PWD)
#   SYNPLAN_VENV   Python virtual environment (default: $SYNPLAN_REPO/.venv)
#   HF_HOME        Hugging Face cache directory (default: $HOME/.cache/huggingface)
#   MP_API_KEY     Materials Project key (optional; needed only for MP queries)
set -euo pipefail
export SYNPLAN_REPO="${SYNPLAN_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export SYNPLAN_VENV="${SYNPLAN_VENV:-$SYNPLAN_REPO/.venv}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$SYNPLAN_REPO${PYTHONPATH:+:$PYTHONPATH}"
# shellcheck disable=SC1091
source "$SYNPLAN_VENV/bin/activate"
cd "$SYNPLAN_REPO"
mkdir -p logs
python - <<'EOF'
from synthesis_planner.hardware import require_cuda
require_cuda()
EOF
