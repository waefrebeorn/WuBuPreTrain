#!/usr/bin/env bash
# Phase 8 live CLI wiring gate.
#
# Exercises every Phase 8 flag wired into wubu/wubu_fast and wubuos/wubuos_fast:
#   --nemo-gym, --nemo-guard, --nemo-speech, --nemo-curator, --teacher-pool
# Covers end-to-end execution, cross-binary parity, and planted failures.
#
# Usage: wubu_phase8_live_wiring_test.sh <wubu_bin> [wubuos_bin]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

WUBU_BIN="${1:-./wubu_fast}"
WUBUOS_BIN="${2:-}"

if [ ! -x "$WUBU_BIN" ]; then
  echo "ERROR: wubu binary '$WUBU_BIN' not found" >&2
  exit 1
fi
if [ -n "$WUBUOS_BIN" ] && [ ! -x "$WUBUOS_BIN" ]; then
  echo "ERROR: wubuos binary '$WUBUOS_BIN' not found" >&2
  exit 1
fi

if [ "${WUBU_LIVE_SAN:-0}" = "1" ]; then
  export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1:halt_on_error=1:abort_on_error=1}"
  export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubu_live_wiring.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

FAILURES=0
PASSES=0

fail() {
  echo "FAIL: $*" >&2
  FAILURES=$((FAILURES + 1))
}

pass() {
  PASSES=$((PASSES + 1))
}

# Run a command, capture stdout/stderr/rc without tripping set -e.
run_cmd() {
  local out_file="$1"; shift
  local err_file="$1"; shift
  local rc_file="$1"; shift
  set +e
  "$@" >"$out_file" 2>"$err_file"
  local rc=$?
  set -e
  echo "$rc" >"$rc_file"
  return 0
}

expect_rc() {
  local tag="$1" want="$2" got
  got="$(cat "$WORK/rc")"
  if [ "$got" = "$want" ]; then
    pass
  else
    fail "$tag: expected rc=$want got rc=$got"
    [ -s "$WORK/err" ] && head -20 "$WORK/err" >&2
    [ -s "$WORK/out" ] && head -20 "$WORK/out" >&2
  fi
}

expect_grep() {
  local tag="$1" pattern="$2" file="$3"
  if grep -Eq -- "$pattern" "$file"; then
    pass
  else
    fail "$tag: pattern '$pattern' missing from $file"
    head -20 "$file" >&2 || true
  fi
}

expect_not_grep() {
  local tag="$1" pattern="$2" file="$3"
  if grep -Eq -- "$pattern" "$file"; then
    fail "$tag: unexpected pattern '$pattern' in $file"
    head -20 "$file" >&2 || true
  else
    pass
  fi
}

strip_rtf() {
  sed -E 's/rtf=[0-9.]+/rtf=<T>/g' "$1"
}

# Parity compare of two stdout captures (text already normalised by caller).
parity() {
  local tag="$1" a="$2" b="$3"
  if diff -q "$a" "$b" >/dev/null 2>&1; then
    pass
  else
    fail "$tag: cross-binary output differs"
    diff -u "$a" "$b" | head -30 >&2 || true
  fi
}

# ---------------------------------------------------------------------------
# 1. --nemo-gym (eval / experiment / harden) + knobs
# ---------------------------------------------------------------------------
for mode in eval experiment harden; do
  run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
    "$WUBU_BIN" --nemo-gym --gym-mode "$mode" --gym-seed 12345
  expect_rc "nemo-gym $mode" 0
  expect_grep "nemo-gym $mode schema" "\"schema\"" "$WORK/out"
  expect_grep "nemo-gym $mode telemetry" "mode=$mode" "$WORK/err"
  expect_grep "nemo-gym $mode ok" "ok=1" "$WORK/err"
done

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-gym --gym-mode eval --gym-seed 999 \
  --gym-train-tasks 8 --gym-heldout-tasks 4 --gym-curvature 1.5 \
  --gym-max-bn2 0.7 --gym-potential-scale 0.4 --gym-adv-temperature 0.6 \
  --gym-rollout-turns 8
expect_rc "nemo-gym knobs" 0
expect_grep "nemo-gym squad" "tasks=4" "$WORK/err"
expect_grep "nemo-gym max_bn2 knob" "\"max_bn2\": 0.7" "$WORK/out"

# Planted failures for gym.
run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-gym --gym-mode bogus
expect_rc "nemo-gym bad-mode planted failure" 2
run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-gym --gym-mode experiment --gym-min-gain 99
expect_rc "nemo-gym min-gain planted failure" 1
expect_grep "nemo-gym min-gain verified=0" "verified=0" "$WORK/err"

# ---------------------------------------------------------------------------
# 2. --nemo-guard (allow / rewrite / block) + knobs
# ---------------------------------------------------------------------------
run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-guard --guard-text "hello world"
expect_rc "nemo-guard allow" 0
expect_grep "nemo-guard allow action" '"action":"allow"' "$WORK/out"
expect_grep "nemo-guard allow telemetry" "action=allow" "$WORK/err"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-guard --guard-curvature 1.2 --guard-max-radius 0.9 \
  --guard-block-pattern "forbidden" --guard-text "this is forbidden text"
expect_rc "nemo-guard block planted failure" 2
expect_grep "nemo-guard block action" '"action":"block"' "$WORK/out"
expect_grep "nemo-guard block telemetry" "action=block" "$WORK/err"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-guard --guard-rewrite-from "secret" \
  --guard-rewrite-to "REDACTED" --guard-text "my secret value"
expect_rc "nemo-guard rewrite" 0
expect_grep "nemo-guard rewrite action" '"action":"rewrite"' "$WORK/out"
expect_grep "nemo-guard rewrite text" "my REDACTED value" "$WORK/out"

# ---------------------------------------------------------------------------
# 3. --nemo-speech
# ---------------------------------------------------------------------------
run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-speech --speech-frames 8 --speech-seed 7 \
  --speech-snr-min 5 --speech-max-rtf 1000 --speech-max-bn2 0.95 \
  --speech-vad-attack 2 --speech-vad-hangover 3 \
  --speech-barge-confirm 2 --speech-barge-timeout 6 \
  --speech-sample-rate 16000 --speech-frame-len 256 --speech-hop-len 128
expect_rc "nemo-speech explicit" 0
expect_grep "nemo-speech frames" "frames=8 " "$WORK/out"
expect_grep "nemo-speech samples" "samples=1024 " "$WORK/out"
expect_grep "nemo-speech ok" "ok=1" "$WORK/out"
expect_grep "nemo-speech tool accepted" "tool_accepted=1" "$WORK/out"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-speech --speech-max-rtf 1000
expect_rc "nemo-speech default" 0
expect_grep "nemo-speech default ok" "ok=1" "$WORK/out"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-speech --speech-frames 0
expect_rc "nemo-speech bad-frames planted failure" 2
run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-speech --speech-frames 8 --speech-snr-min 500
expect_rc "nemo-speech snr planted failure" 1
expect_grep "nemo-speech snr failure ok=0" "ok=0" "$WORK/out"

# ---------------------------------------------------------------------------
# 4. --nemo-curator
# ---------------------------------------------------------------------------
CUR_IN="$WORK/cur_in.txt"
cat >"$CUR_IN" <<'EOF'
hello world
hello world
contact me at bob@example.com
EOF

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-curator --curator-in "$CUR_IN" \
  --curator-out "$WORK/cur_out.txt" --nemo-curate-quality-min 0 \
  --nemo-curate-curvature 1.5 --nemo-curate-threshold 0.1 \
  --nemo-curate-dim 32 --nemo-curate-max-bn2 0.85
expect_rc "nemo-curator filtered" 0
expect_grep "nemo-curator stats" "lines_in=3 lines_out=2 duplicates=1" "$WORK/err"
expect_grep "nemo-curator pii" "pii_emails=1" "$WORK/err"
expect_grep "nemo-curator redaction" "\[EMAIL\]" "$WORK/cur_out.txt"
expect_grep "nemo-curator clean" "leaks=0 ok=1" "$WORK/err"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-curator
expect_rc "nemo-curator missing in/out planted failure" 2
run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --nemo-curator --curator-in "$WORK/does-not-exist.txt"
expect_rc "nemo-curator bad input planted failure" 1

# ---------------------------------------------------------------------------
# 5. --teacher-pool (status / doctor / ecosystem)
# ---------------------------------------------------------------------------
for wf in status doctor; do
  run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
    "$WUBU_BIN" --teacher-pool "$wf" --teacher-pool-no-secrets-file
  expect_rc "teacher-pool $wf" 0
  expect_grep "teacher-pool $wf schema" '"schema":"wubu.teacher_pool.doctor/1"' "$WORK/out"
  expect_grep "teacher-pool $wf telemetry" "workflow=$wf" "$WORK/err"
done

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --teacher-pool ecosystem --teacher-pool-no-secrets-file
expect_rc "teacher-pool ecosystem" 0
expect_grep "teacher-pool ecosystem schema" '"schema":"wubu.ecosystem_task/1"' "$WORK/out"
expect_grep "teacher-pool ecosystem telemetry" "schema=wubu.ecosystem_task/1" "$WORK/err"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --teacher-pool status --teacher-pool-no-secrets-file \
  --teacher-pool-json "$WORK/tp.json"
expect_rc "teacher-pool json-out" 0
if [ -s "$WORK/tp.json" ] && [ ! -s "$WORK/out" ]; then
  pass
else
  fail "teacher-pool json-out: expected report file and empty stdout"
fi
expect_grep "teacher-pool json-out schema" 'wubu.teacher_pool.doctor/1' "$WORK/tp.json"

run_cmd "$WORK/out" "$WORK/err" "$WORK/rc" \
  "$WUBU_BIN" --teacher-pool bogus --teacher-pool-no-secrets-file
expect_rc "teacher-pool bad-workflow planted failure" 2

# ---------------------------------------------------------------------------
# 6. Cross-binary parity (wubu_fast vs wubuos_fast)
# ---------------------------------------------------------------------------
if [ -n "$WUBUOS_BIN" ]; then
  # gym eval
  run_cmd "$WORK/out_a" "$WORK/err_a" "$WORK/rc_a" \
    "$WUBU_BIN" --nemo-gym --gym-mode eval --gym-seed 4242
  run_cmd "$WORK/out_b" "$WORK/err_b" "$WORK/rc_b" \
    "$WUBUOS_BIN" --nemo-gym --gym-seed 4242
  parity "parity nemo-gym" "$WORK/out_a" "$WORK/out_b"

  # guard
  run_cmd "$WORK/out_a" "$WORK/err_a" "$WORK/rc_a" \
    "$WUBU_BIN" --nemo-guard --guard-text "parity check"
  run_cmd "$WORK/out_b" "$WORK/err_b" "$WORK/rc_b" \
    "$WUBUOS_BIN" --nemo-guard --guard-text "parity check"
  parity "parity nemo-guard" "$WORK/out_a" "$WORK/out_b"

  # speech (rtf depends on wall clock)
  run_cmd "$WORK/out_a" "$WORK/err_a" "$WORK/rc_a" \
    "$WUBU_BIN" --nemo-speech --speech-frames 8 --speech-seed 5 --speech-max-rtf 1000
  run_cmd "$WORK/out_b" "$WORK/err_b" "$WORK/rc_b" \
    "$WUBUOS_BIN" --nemo-speech --speech-frames 8 --speech-seed 5 --speech-max-rtf 1000
  strip_rtf "$WORK/out_a" >"$WORK/sp_a"
  strip_rtf "$WORK/out_b" >"$WORK/sp_b"
  parity "parity nemo-speech" "$WORK/sp_a" "$WORK/sp_b"

  # curator
  run_cmd "$WORK/out_a" "$WORK/err_a" "$WORK/rc_a" \
    "$WUBU_BIN" --nemo-curator --curator-in "$CUR_IN" \
    --curator-out "$WORK/ca.txt" --nemo-curate-quality-min 0
  run_cmd "$WORK/out_b" "$WORK/err_b" "$WORK/rc_b" \
    "$WUBUOS_BIN" --nemo-curator --curator-in "$CUR_IN" \
    --curator-out "$WORK/cb.txt" --nemo-curate-quality-min 0
  parity "parity nemo-curator output" "$WORK/ca.txt" "$WORK/cb.txt"

  # teacher-pool status
  run_cmd "$WORK/out_a" "$WORK/err_a" "$WORK/rc_a" \
    "$WUBU_BIN" --teacher-pool status --teacher-pool-no-secrets-file
  run_cmd "$WORK/out_b" "$WORK/err_b" "$WORK/rc_b" \
    "$WUBUOS_BIN" --teacher-pool status --teacher-pool-no-secrets-file
  parity "parity teacher-pool status" "$WORK/out_a" "$WORK/out_b"
fi

echo "phase8 live wiring: $PASSES passed, $FAILURES failed"
if [ "$FAILURES" -ne 0 ]; then
  exit 1
fi
exit 0
