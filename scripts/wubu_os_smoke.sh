#!/usr/bin/env bash
# WuBuOS smoke gate: deterministic scheduling, bounded KV memory, trapped tools.
#
# Every threshold comes from WUBU_OS_* environment variables (driven by the
# regression runner's gate_y_* config). Any violation exits non-zero loudly.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${1:-${WUBU_OS_BIN:-./wubuos}}"
MIN_SYSCALLS="${WUBU_OS_MIN_SYSCALLS:-1024}"
SYSCALLS="${WUBU_OS_SYSCALLS:-$MIN_SYSCALLS}"
SCHED_OVERHEAD_MAX_US="${WUBU_OS_SCHED_OVERHEAD_MAX_US:-50}"
FAIRNESS_MAX_SKEW="${WUBU_OS_FAIRNESS_MAX_SKEW:-0.05}"
KV_BUDGET_KB="${WUBU_OS_KV_BUDGET_KB:-4096}"
TOOL_REJECT_RATE="${WUBU_OS_TOOL_REJECT_RATE:-1.0}"
QUEUE_DEPTH="${WUBU_OS_QUEUE_DEPTH:-64}"
WORKERS="${WUBU_OS_WORKERS:-4}"
POLICY="${WUBU_OS_POLICY:-round_robin}"

if [ ! -x "$BIN" ]; then
  echo "ERROR: wubuos binary '$BIN' not found; run 'make wubuos' first" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubuos_smoke.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

run_smoke() {
  local tag="$1"
  rm -rf "$WORK/kv_${tag}"
  "$BIN" --smoke \
    --kv-dir "$WORK/kv_${tag}" \
    --queue-depth "$QUEUE_DEPTH" \
    --workers "$WORKERS" \
    --policy "$POLICY" \
    --kv-budget-kb "$KV_BUDGET_KB" \
    --syscalls "$SYSCALLS" \
    --max-sched-overhead-us "$SCHED_OVERHEAD_MAX_US" \
    --max-fairness-skew "$FAIRNESS_MAX_SKEW" \
    --min-tool-reject-rate "$TOOL_REJECT_RATE"
}

OUT1="$WORK/smoke1.json"
OUT2="$WORK/smoke2.json"
if ! run_smoke one >"$OUT1" 2>"$WORK/smoke1.err"; then
  cat "$OUT1" >&2 2>/dev/null || true
  cat "$WORK/smoke1.err" >&2 2>/dev/null || true
  echo "ERROR: wubuos smoke run failed" >&2
  exit 1
fi
if ! run_smoke two >"$OUT2" 2>"$WORK/smoke2.err"; then
  cat "$OUT2" >&2 2>/dev/null || true
  cat "$WORK/smoke2.err" >&2 2>/dev/null || true
  echo "ERROR: wubuos determinism smoke run failed" >&2
  exit 1
fi

if ! python3 - "$OUT1" "$OUT2" "$MIN_SYSCALLS" "$SCHED_OVERHEAD_MAX_US" \
     "$FAIRNESS_MAX_SKEW" "$KV_BUDGET_KB" "$TOOL_REJECT_RATE" <<'PYEOF'
import json
import math
import sys

r1 = json.load(open(sys.argv[1], encoding="utf-8"))
r2 = json.load(open(sys.argv[2], encoding="utf-8"))
min_syscalls = int(sys.argv[3])
max_us = float(sys.argv[4])
max_skew = float(sys.argv[5])
budget_kb = int(sys.argv[6])
min_reject = float(sys.argv[7])
budget_bytes = budget_kb * 1024

problems = []
for key in ("avg_dispatch_us", "fairness_skew", "tool_reject_rate", "elapsed_sec"):
    if not isinstance(r1.get(key), (int, float)) or not math.isfinite(float(r1[key])):
        problems.append("non-finite " + key)
if r1.get("ok") is not True:
    problems.append("smoke ok flag is false (failures=%s)" % r1.get("failures"))
if int(r1.get("syscalls", 0)) < min_syscalls:
    problems.append("syscalls %s < %d" % (r1.get("syscalls"), min_syscalls))
if int(r1.get("dispatched", -1)) != int(r1.get("syscalls", -2)):
    problems.append("dispatched %s != syscalls %s" % (r1.get("dispatched"), r1.get("syscalls")))
if float(r1.get("avg_dispatch_us", 1e9)) > max_us:
    problems.append("avg_dispatch_us %.6f > %.6f" %
                    (float(r1.get("avg_dispatch_us", 1e9)), max_us))
if int(r1.get("queue_max_depth", 0)) > int(r1.get("queue_depth", 0)):
    problems.append("queue_max_depth %s > queue_depth %s" %
                    (r1.get("queue_max_depth"), r1.get("queue_depth")))
if int(r1.get("queue_violations", 1)) != 0:
    problems.append("queue_violations %s != 0" % r1.get("queue_violations"))
if int(r1.get("queue_overflows", 1)) != 0:
    problems.append("queue_overflows %s != 0" % r1.get("queue_overflows"))
if float(r1.get("fairness_skew", 1e9)) > max_skew:
    problems.append("fairness_skew %.6f > %.6f" %
                    (float(r1.get("fairness_skew", 1e9)), max_skew))
if int(r1.get("retained_kv_bytes", budget_bytes + 1)) > budget_bytes:
    problems.append("retained_kv_bytes %s > %d" %
                    (r1.get("retained_kv_bytes"), budget_bytes))
if int(r1.get("peak_kv_bytes", budget_bytes + 1)) > budget_bytes:
    problems.append("peak_kv_bytes %s > %d" %
                    (r1.get("peak_kv_bytes"), budget_bytes))
if int(r1.get("kv_budget_violations", 1)) != 0:
    problems.append("kv_budget_violations %s != 0" % r1.get("kv_budget_violations"))
if int(r1.get("kv_crc_errors", 1)) != 0:
    problems.append("kv_crc_errors %s != 0" % r1.get("kv_crc_errors"))
if int(r1.get("tool_malformed_total", 0)) <= 0:
    problems.append("no malformed tool expressions exercised")
if float(r1.get("tool_reject_rate", -1.0)) < min_reject:
    problems.append("tool_reject_rate %.6f < %.6f" %
                    (float(r1.get("tool_reject_rate", -1.0)), min_reject))
if int(r1.get("tool_malformed_rejected", -1)) != int(r1.get("tool_malformed_total", -2)):
    problems.append("malformed tool accepted: %s/%s rejected" %
                    (r1.get("tool_malformed_rejected"), r1.get("tool_malformed_total")))
if r1.get("result_digest") != r2.get("result_digest"):
    problems.append("non-deterministic result digest %s vs %s" %
                    (r1.get("result_digest"), r2.get("result_digest")))

if problems:
    for p in problems:
        print("FAIL: " + p, file=sys.stderr)
    sys.exit(1)

print("wubuos smoke OK: syscalls=%s dispatched=%s avg_dispatch_us=%.6f "
      "queue_max=%s/%s skew=%.6f retained_kv=%s/%d tool_reject=%.3f "
      "digest=%s" %
      (r1["syscalls"], r1["dispatched"], float(r1["avg_dispatch_us"]),
       r1["queue_max_depth"], r1["queue_depth"], float(r1["fairness_skew"]),
       r1["retained_kv_bytes"], budget_bytes, float(r1["tool_reject_rate"]),
       r1["result_digest"]))
PYEOF
then
  echo "ERROR: wubuos smoke gate failed" >&2
  exit 1
fi

# Independent CLI-level malformed tool rejection checks.
DEEP="$(python3 -c 'print("(" * 120 + "1" + ")" * 120)')"
MALFORMED=(
  "1/0"
  "1%0"
  "9223372036854775807+1"
  "9223372036854775807*2"
  "2^63"
  "1; rm -rf /"
  '$(id)'
  '`id`'
  "1 && echo pwn"
  "1 | cat /etc/passwd"
  "1 > /tmp/x"
  "echo hello"
  "1 2"
  "1+"
  "1\\2"
  "$DEEP"
)
for expr in "${MALFORMED[@]}"; do
  if "$BIN" --tool-eval "$expr" --json >"$WORK/tool.json" 2>/dev/null; then
    echo "ERROR: malformed tool expression accepted: $expr" >&2
    cat "$WORK/tool.json" >&2 || true
    exit 1
  fi
  if ! python3 - "$WORK/tool.json" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print("FAIL: malformed tool emitted invalid JSON: %s" % exc, file=sys.stderr)
    sys.exit(1)
if d.get("valid") is not False:
    print("FAIL: malformed tool reported valid=true", file=sys.stderr)
    sys.exit(1)
PYEOF
  then
    exit 1
  fi
done

if ! "$BIN" --tool-eval "6*7" --json >"$WORK/tool_ok.json" 2>"$WORK/tool_ok.err"; then
  cat "$WORK/tool_ok.err" >&2 || true
  echo "ERROR: valid tool expression rejected" >&2
  exit 1
fi
if ! python3 - "$WORK/tool_ok.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if d.get("valid") is not True or int(d.get("value", 0)) != 42:
    print("FAIL: valid tool expression expected 42, got %r" % (d,), file=sys.stderr)
    sys.exit(1)
PYEOF
then
  exit 1
fi

echo "wubuos tool rejection OK: ${#MALFORMED[@]} malformed expressions rejected, valid accepted"

# Integrated core policy boundary: permission, taint, egress, provenance, shell.
if ! "$BIN" --core-safety >"$WORK/core_safety.json" 2>"$WORK/core_safety.err"; then
  cat "$WORK/core_safety.json" >&2 2>/dev/null || true
  cat "$WORK/core_safety.err" >&2 2>/dev/null || true
  echo "ERROR: wubuos core safety boundary failed" >&2
  exit 1
fi
if ! python3 - "$WORK/core_safety.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if d.get("mode") != "core-safety" or d.get("ok") is not True:
    print("FAIL: core safety boundary report invalid: %r" % (d,), file=sys.stderr)
    sys.exit(1)
PYEOF
then
  exit 1
fi
echo "wubuos core safety boundary OK: permission/taint/egress/provenance/shell"
