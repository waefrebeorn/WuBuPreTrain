#!/usr/bin/env bash
# Gate AL one-command external harness runner for a .wubu checkpoint.
#
# Pinned-seed reproduction for third-party benchmarks. Every benchmark is run
# directly against the WuBu checkpoint through the unmodified harness adapter;
# no custom quiz wrappers are involved. Unavailable harnesses are reported as
# "absent" (never silently skipped).
#
# Usage:
#   ./scripts/wubu_external_bench.sh --checkpoint checkpoints/wubu.wubu \
#       --bench lm-eval --tasks hellaswag,arc_easy --seed 42
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${WUBU_BIN:-./wubu_fast}"
CKPT=""
BENCH="lm-eval"
TASKS="${WUBU_EVAL_TASKS:-hellaswag}"
SEED="${WUBU_EVAL_SEED:-42}"
LIMIT="${WUBU_EVAL_LIMIT:-0}"
JSON_OUT=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --binary) BIN="$2"; shift 2 ;;
    --checkpoint) CKPT="$2"; shift 2 ;;
    --bench) BENCH="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --json-out) JSON_OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$CKPT" ] || [ ! -s "$CKPT" ]; then
  echo "ERROR: --checkpoint <ckpt.wubu> is required" >&2
  exit 2
fi
if [ ! -x "$BIN" ]; then
  echo "ERROR: wubu binary '$BIN' not found (run 'make fast')" >&2
  exit 1
fi

case "$BENCH" in
  lm-eval)
    if python3 -c "import lm_eval" >/dev/null 2>&1; then
      python3 scripts/wubu_external_harness_adapter.py --binary "$BIN" \
        --checkpoint "$CKPT" --seed "$SEED" --run-lm-eval --tasks "$TASKS" \
        --limit "$LIMIT" ${JSON_OUT:+--json-out "$JSON_OUT"}
    else
      echo "{\"benchmark\":\"lm-evaluation-harness\",\"status\":\"absent\",\"seed\":$SEED}" \
        ${JSON_OUT:+> "$JSON_OUT"}
      echo "lm_eval is not installed (pip install lm-eval); harness is absent" >&2
      exit 3
    fi
    ;;
  evalplus|ruler|swebench)
    tool="$BENCH"
    if command -v "$tool" >/dev/null 2>&1; then
      echo "ERROR: $tool is present but the WuBu adapter for it must be driven" >&2
      echo "through scripts/wubu_external_harness_adapter.py --serve-jsonl" >&2
      exit 4
    fi
    echo "{\"benchmark\":\"$tool\",\"status\":\"absent\",\"seed\":$SEED}"
    echo "$tool is not installed; harness is absent" >&2
    exit 3
    ;;
  *)
    echo "unknown benchmark: $BENCH (lm-eval|evalplus|ruler|swebench)" >&2
    exit 2
    ;;
esac
