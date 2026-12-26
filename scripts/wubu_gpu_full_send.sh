#!/usr/bin/env bash
# WuBu GPU Full Send CLI wrapper.
#
# Activates the isolated AetherHub virtualenv when it exists, then dispatches to
# the Python orchestrator: python3 -m tools.gpu_full_send.orchestrator "$@".
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${WUBU_GPU_VENV:-/workspace/.venvs/wubu-gpu}"

if [ -x "$VENV_DIR/bin/python" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  export VIRTUAL_ENV="$VENV_DIR"
  export PATH="$VENV_DIR/bin:$PATH"
fi

if [ -x "$VENV_DIR/bin/aetherhub" ] && [ -z "${AETHERHUB_BIN:-}" ]; then
  export AETHERHUB_BIN="$VENV_DIR/bin/aetherhub"
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT_DIR"
exec "${PYTHON:-python3}" -m tools.gpu_full_send.orchestrator "$@"
