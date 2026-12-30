#!/usr/bin/env bash
# Serialize heavy CPU/RAM gates (make san, full wubu_regression_eval.sh) across worktrees
# so 5 parallel Agentastic workers never thrash 4 CPU cores or collide on /tmp.
set -euo pipefail
mkdir -p /tmp/wubu_swarm
LOCK_FILE="${WUBU_HEAVY_GATE_LOCK:-/tmp/wubu_swarm/heavy_gate.lock}"
exec flock "$LOCK_FILE" "$@"
