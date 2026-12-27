#!/usr/bin/env bash
# End-to-end CLI wiring test for the fastpath, KV recall and wizard-distill
# switches in src/wubu_main.c.
#
# Usage: ./scripts/wubu_live_wiring_test.sh [wubu_binary]
#   WUBU_BIN          binary under test (default: ./wubu_fast)
#   WUBU_LIVE_SAN=1   also run the sanitized binary (built via make wubu_fast_san)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${1:-${WUBU_BIN:-./wubu_fast}}"
if [ ! -x "$BIN" ]; then
  echo "ERROR: CLI binary '$BIN' not found; run 'make fast' first" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubu_live_wiring.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0
pass() { echo "  [PASS] $1"; PASS=$((PASS + 1)); }
fail() { echo "  [FAIL] $1" >&2; FAIL=$((FAIL + 1)); }
die() { echo "ERROR: $1" >&2; exit 1; }

echo "=== WuBu Live CLI Wiring Tests (bin=$BIN) ==="

CORPUS="$WORK/corpus.txt"
python3 - "$CORPUS" <<'PYEOF'
import sys
s = ("WuBu nested Poincare ball hyperbolic geometry recursive self improvement C11 pretraining "
     "long context paged KV recall needle needle haystack tangent geodesic plato key. ") * 800
open(sys.argv[1], "w").write(s)
PYEOF

CKPT="$WORK/model.wubu"
TRAIN_LOG="$WORK/train.log"
if "$BIN" --train "$CORPUS" --val "$CORPUS" --scale tiny --steps 2 --batch 4 \
     --workers 2 --seed 42 --fastpath --save "$CKPT" >"$TRAIN_LOG" 2>&1 && [ -s "$CKPT" ]; then
  pass "trained real .wubu checkpoint with --fastpath ($(stat -c%s "$CKPT") bytes)"
else
  cat "$TRAIN_LOG" >&2
  die "training with --fastpath failed"
fi

# 1. Live fastpath parity against --no-fastpath on real text.
PARITY_LOG="$WORK/parity.log"
if "$BIN" --eval "$CKPT" --val "$CORPUS" --fastpath --fastpath-parity >"$PARITY_LOG" 2>&1; then
  if PMETRIC="$(python3 - "$PARITY_LOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(
    r"\[WuBu FASTPATH-PARITY\] isa=(\S+) windows=(\d+) bpc_fast=([0-9.]+) "
    r"bpc_scalar=([0-9.]+) bpc_delta=([0-9.eE+-]+) logit_max_abs=([0-9.eE+-]+) "
    r"logit_max_rel=([0-9.eE+-]+) tol=([0-9.eE+-]+) ok=(\d+)", log)
if not m:
    print("missing FASTPATH-PARITY line", file=sys.stderr)
    sys.exit(1)
windows = int(m.group(2))
bpc_delta = float(m.group(5))
logit_rel = float(m.group(7))
tol = float(m.group(8))
ok = int(m.group(9))
if windows <= 0:
    print("no parity windows evaluated", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(bpc_delta) and bpc_delta <= tol):
    print(f"BPC parity violation delta={bpc_delta}", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(logit_rel) and logit_rel <= tol):
    print(f"logit parity violation rel={logit_rel}", file=sys.stderr)
    sys.exit(1)
if ok != 1:
    print("FASTPATH-PARITY ok=0", file=sys.stderr)
    sys.exit(1)
print(f"isa={m.group(1)} windows={windows} bpc_delta={bpc_delta:.3e} "
      f"logit_max_rel={logit_rel:.3e}")
PYEOF
  )"; then
    pass "fastpath live parity ($PMETRIC)"
  else
    cat "$PARITY_LOG" >&2
    die "fastpath parity thresholds failed"
  fi
else
  cat "$PARITY_LOG" >&2
  die "fastpath parity exited non-zero"
fi

# 1b. --fastpath vs --no-fastpath BPC must agree on the same checkpoint/text.
EVAL_F="$WORK/eval_fast.log"
EVAL_S="$WORK/eval_scalar.log"
"$BIN" --eval "$CKPT" --val "$CORPUS" --fastpath >"$EVAL_F" 2>&1 || die "--eval --fastpath failed"
"$BIN" --eval "$CKPT" --val "$CORPUS" --no-fastpath >"$EVAL_S" 2>&1 || die "--eval --no-fastpath failed"
BF="$(grep -o 'BPC=[0-9.]*' "$EVAL_F" | head -1 | cut -d= -f2)"
BS="$(grep -o 'BPC=[0-9.]*' "$EVAL_S" | head -1 | cut -d= -f2)"
if python3 - "$BF" "$BS" <<'PYEOF'
import math, sys
a, b = float(sys.argv[1]), float(sys.argv[2])
if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > 1e-6:
    sys.exit(1)
PYEOF
then
  pass "eval BPC parity fast=$BF scalar=$BS"
else
  die "eval BPC parity mismatch fast=$BF scalar=$BS"
fi

# 2. Standalone two-regime KV recall with real bytes/token reporting.
KV_LOG="$WORK/kv_recall.log"
KV_JSON="$WORK/kv_recall.json"
if "$BIN" --kv-recall --scale tiny --kv-recall-dir "$WORK/kv_pages" \
     --kv-recall-tokens 8192 --kv-recall-json "$KV_JSON" >"$KV_LOG" 2>&1; then
  if KMETRIC="$(python3 - "$KV_LOG" "$KV_JSON" <<'PYEOF'
import json, math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(r"\[WuBu KV-RECALL\].*?evicted_paged_recall=([0-9.]+) "
              r"resident_recall=([0-9.]+) depth_gap_pp=([-0-9.]+) "
              r".*?disk_reads=(\d+) page_read_bytes=(\d+) full_kv_bytes=(\d+) "
              r"kv_bytes_ratio=([0-9.]+) full_bytes_per_token=([0-9.]+) "
              r"paged_bytes_per_token=([0-9.]+) model_kv_bytes_per_token=([0-9.]+) "
              r".*?nan_inf=(\d+) head_split_ok=(\d+) .*?ok=(\d+)", log)
if not m:
    print("missing KV-RECALL metrics", file=sys.stderr)
    sys.exit(1)
evicted, resident, gap = float(m.group(1)), float(m.group(2)), float(m.group(3))
disk, page_bytes, full_bytes = int(m.group(4)), int(m.group(5)), int(m.group(6))
ratio = float(m.group(7))
full_bpt, paged_bpt, model_bpt = float(m.group(8)), float(m.group(9)), float(m.group(10))
nan_inf, head_split, ok = int(m.group(11)), int(m.group(12)), int(m.group(13))
if evicted < 0.90 or resident < 0.90 or gap > 10.0:
    print(f"recall gate failed evicted={evicted} resident={resident} gap={gap}", file=sys.stderr)
    sys.exit(1)
if disk < 1 or page_bytes <= 0 or full_bytes <= 0 or not (0.0 < ratio <= 0.5):
    print(f"KV byte accounting failed disk={disk} ratio={ratio}", file=sys.stderr)
    sys.exit(1)
if not (full_bpt > 0.0 and paged_bpt > 0.0 and model_bpt > 0.0):
    print(f"bytes/token invalid full={full_bpt} paged={paged_bpt} model={model_bpt}", file=sys.stderr)
    sys.exit(1)
if nan_inf != 0 or head_split != 1 or ok != 1:
    print(f"KV recall invariants failed nan_inf={nan_inf} head_split={head_split} ok={ok}", file=sys.stderr)
    sys.exit(1)
doc = json.load(open(sys.argv[2]))
if doc.get("schema") != "wubu.kv_recall.cli/1" or not doc.get("ok"):
    print("KV recall JSON schema/ok invalid", file=sys.stderr)
    sys.exit(1)
print(f"recall={evicted:.2f}/{resident:.2f} ratio={ratio:.3f} "
      f"full_bpt={full_bpt:.1f} paged_bpt={paged_bpt:.1f}")
PYEOF
  )"; then
    pass "kv-recall standalone ($KMETRIC)"
  else
    cat "$KV_LOG" >&2
    die "kv-recall standalone thresholds failed"
  fi
else
  cat "$KV_LOG" >&2
  die "kv-recall standalone exited non-zero"
fi

# 2b. --kv-recall wired into a live checkpoint load + generation.
KV_LIVE="$WORK/kv_live.log"
if "$BIN" --load "$CKPT" --kv-recall --kv-recall-dir "$WORK/kv_live_pages" \
     --kv-recall-tokens 8192 --prompt "WuBu" --tokens 4 --fastpath >"$KV_LIVE" 2>&1; then
  if grep -q "\[WuBu KV-RECALL\] d_model=64 .*ok=1" "$KV_LIVE"; then
    pass "kv-recall with live checkpoint geometry + generation"
  else
    cat "$KV_LIVE" >&2
    die "kv-recall live checkpoint report invalid"
  fi
else
  cat "$KV_LIVE" >&2
  die "kv-recall live checkpoint exited non-zero"
fi

# 3. Wizard distillation from a real checkpoint, real corpus and real donor shard.
WIZ_CKPT="$WORK/wizard.wubu"
WIZ_JSON="$WORK/wizard.json"
WIZ_LOG="$WORK/wizard.log"
if "$BIN" --wizard-distill --load "$CKPT" --train "$CORPUS" --val "$CORPUS" \
     --save "$WIZ_CKPT" --wizard-report "$WIZ_JSON" \
     --wizard-export-donors 1 --wizard-export-dir "$WORK" \
     --wizard-steps 2 --wizard-teacher-steps 1 --wizard-eval-tokens 256 \
     --wizard-probe-count 2 --wizard-sniff-items 2 \
     --wizard-min-bpc-gain -100 --wizard-max-bpc-gap 100 \
     --wizard-min-teacher-agreement 0 --wizard-min-cont-accuracy 0 \
     --wizard-bn2-max 1.5 --wizard-max-merge-bpc-delta 100 \
     --wizard-max-sniff-regress-pp 100 >"$WIZ_LOG" 2>&1 && [ -s "$WIZ_CKPT" ]; then
  if python3 - "$WIZ_LOG" "$WIZ_JSON" <<'PYEOF'
import json, sys
log = open(sys.argv[1], errors="ignore").read()
if "[WuBu WIZARD-DISTILL]" not in log or "ok=1" not in log:
    print("missing WIZARD-DISTILL success line", file=sys.stderr)
    sys.exit(1)
doc = json.load(open(sys.argv[2]))
if doc.get("schema") != "wubu.wizard_distill.report/1" or not doc.get("passed"):
    print("wizard report schema/passed invalid", file=sys.stderr)
    sys.exit(1)
PYEOF
  then
    pass "wizard-distill warm-started from real checkpoint ($(stat -c%s "$WIZ_CKPT") bytes)"
  else
    cat "$WIZ_LOG" >&2
    die "wizard-distill report validation failed"
  fi
else
  cat "$WIZ_LOG" >&2
  die "wizard-distill exited non-zero"
fi

# 3b. The distilled checkpoint must load and evaluate.
WIZ_EVAL="$WORK/wizard_eval.log"
if "$BIN" --eval "$WIZ_CKPT" --val "$CORPUS" --fastpath >"$WIZ_EVAL" 2>&1; then
  pass "distilled checkpoint loads and evaluates"
else
  cat "$WIZ_EVAL" >&2
  die "distilled checkpoint failed to evaluate"
fi

# 4. Verifiable tool-use RL (Gate AI) and hyperbolic speech codec (Gate AQ).
TOOL_LOG="$WORK/tool_rl.log"
if "$BIN" --os-tool-rl --os-tool-rl-steps 20 --os-tool-rl-tasks 16 \
     --os-tool-rl-episodes 32 >"$TOOL_LOG" 2>&1 && \
   grep -q '\[WuBu OS-TOOL-RL\].*finite=1 ok=1' "$TOOL_LOG"; then
  pass "os-tool-rl live CLI path ($(grep -o 'success=[0-9.]*%' "$TOOL_LOG" | head -1))"
else
  cat "$TOOL_LOG" >&2
  die "os-tool-rl CLI failed"
fi

SPEECH_LOG="$WORK/speech.log"
if "$BIN" --speech --speech-frames 32 >"$SPEECH_LOG" 2>&1 && \
   grep -q '\[WuBu SPEECH\].*ok=1' "$SPEECH_LOG"; then
  pass "speech codec live CLI path ($(grep -o 'snr_db=[0-9.]*' "$SPEECH_LOG" | head -1))"
else
  cat "$SPEECH_LOG" >&2
  die "speech CLI failed"
fi

if [ "${WUBU_LIVE_SAN:-0}" = "1" ]; then
  echo "--- sanitized CLI pass ---"
  SAN_BIN="$ROOT_DIR/wubu_fast_san"
  if [ ! -x "$SAN_BIN" ]; then
    make -j4 wubu_fast_san >/dev/null
  fi
  if WUBU_LIVE_SAN=0 ./scripts/wubu_live_wiring_test.sh "$SAN_BIN"; then
    pass "sanitized binary live wiring suite"
  else
    die "sanitized binary live wiring suite failed"
  fi
fi

echo "=== Live CLI wiring tests: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
