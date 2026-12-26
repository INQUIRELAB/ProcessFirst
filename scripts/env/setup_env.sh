#!/usr/bin/env bash
# Create a reproducible Python environment for the synthesis planner.
set -euo pipefail

REPO_DIR="${SYNPLAN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV_DIR="${SYNPLAN_VENV:-$REPO_DIR/.venv}"
PY_VERSION="${SYNPLAN_PY:-3.12}"
TORCH_INDEX="${SYNPLAN_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install "$PY_VERSION"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --python "$PY_VERSION" "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

uv pip install --index-url "$TORCH_INDEX" torch
uv pip install -r "$REPO_DIR/requirements.txt"
uv pip install -e "$REPO_DIR" --no-deps

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU not available to PyTorch; check your PyTorch CUDA installation.")
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
PY

echo "Environment ready at $VENV_DIR"
