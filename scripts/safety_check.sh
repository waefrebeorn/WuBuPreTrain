#!/usr/bin/env bash
# W2500-2500: WuBu Safety Checklist Self-Check Script
# Runs unit tests, ASan/UBSan/LSan sanitizers, strict timeless regression eval,
# and Python data/eval/checkpoint self-tests, printing a checklist summary table.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

NPROC="$(nproc 2>/dev/null || echo 2)"
PASS=0
FAIL=0
RESULTS=()

run_gate() {
  local name="$1"
  shift
  if "$@" >/tmp/wubu_safety_gate.out 2>&1; then
    RESULTS+=("PASS | $name")
    PASS=$((PASS + 1))
  else
    RESULTS+=("FAIL | $name")
    FAIL=$((FAIL + 1))
    echo "--- FAILED GATE: $name ---" >&2
    tail -n 30 /tmp/wubu_safety_gate.out >&2 || true
  fi
}

run_gate "C11 Unit Tests (make test)" make -j"$NPROC" test
run_gate "ASan + UBSan + LSan (make san)" make -j"$NPROC" san
run_gate "Strict Timeless Regression Gate" env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
run_gate "Parquet Streamer Self-Test" python3 scripts/stream_parquet.py --self-test
run_gate "Eval Scorecard Self-Test" python3 scripts/eval_scorecard.py --self-test
run_gate "Checkpoint Tool Self-Test" python3 scripts/wubu_ckpt_tool.py --self-test
rm -f /tmp/wubu_safety_gate.out

echo ""
echo "=== WuBu Safety Checklist Summary ==="
for row in "${RESULTS[@]}"; do
  echo "  $row"
done
echo "Total: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
