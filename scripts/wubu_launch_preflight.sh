#!/usr/bin/env bash
# WuBu launch preflight — deterministic one-command gate before a GPU launch.
#
# Validates, without touching any live service or mutating the source checkpoint:
#   1. wubu_fast builds cleanly (`make -j4 fast`).
#   2. The warm-start checkpoint loads with zero newly initialized tensors,
#      zero NaNs, and exact step/tokens/BPC continuity.
#   3. A 10-step CPU smoke train resumes from a /tmp copy and drops val BPC.
#   4. The four-dataset HF Parquet stream emits bytes from every source.
#   5. The isolated AetherHub CLI (/workspace/.venvs/wubu-gpu) is runnable.
#
# Exit codes: 0 all checks pass, 1 a check failed, 2 usage error.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CKPT="${WUBU_LAUNCH_CKPT:-}"
VENV_DIR="${WUBU_GPU_VENV:-/workspace/.venvs/wubu-gpu}"
SKIP_BUILD=0
SKIP_SMOKE=0
SKIP_STREAM=0
JSON_MODE=0
OUT_PATH=""
STEPS=10
SEED=42
STREAM_BYTES=262144

usage() {
  cat <<'USAGE'
Usage: scripts/wubu_launch_preflight.sh [options]

Options:
  --checkpoint PATH   Warm-start checkpoint (default: WUBU_LAUNCH_CKPT,
                      checkpoints/wubu.wubu, then ../WuBuPreTrain/checkpoints/wubu.wubu)
  --venv DIR          AetherHub virtualenv (default: /workspace/.venvs/wubu-gpu)
  --steps N           CPU smoke-train steps (default: 10)
  --seed N            Deterministic stream/train seed (default: 42)
  --stream-bytes N    Bytes requested from the Parquet mix (default: 262144)
  --skip-build        Do not invoke `make -j4 fast`
  --skip-smoke        Skip the CPU smoke train
  --skip-stream       Skip the live HF Parquet connectivity check
  --json              Emit a single JSON report on stdout
  --out PATH          Also write the JSON report atomically to PATH
  -h, --help          Show this help
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint) CKPT="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --stream-bytes) STREAM_BYTES="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    --skip-stream) SKIP_STREAM=1; shift ;;
    --json) JSON_MODE=1; shift ;;
    --out) OUT_PATH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "wubu_launch_preflight: unknown argument: $1" >&2; exit 2 ;;
  esac
done

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubu_launch_preflight.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
RESULTS="$WORK/results.tsv"
: > "$RESULTS"

record() {
  local name="$1" ok="$2" detail="$3"
  detail="$(printf '%s' "$detail" | tr '\t\r\n' '   ')"
  printf '%s\t%s\t%s\n' "$name" "$ok" "$detail" >> "$RESULTS"
}

if [ -z "$CKPT" ]; then
  for cand in \
    "$ROOT_DIR/checkpoints/wubu.wubu" \
    "$ROOT_DIR/../WuBuPreTrain/checkpoints/wubu.wubu"; do
    if [ -f "$cand" ]; then
      CKPT="$cand"
      break
    fi
  done
fi

# --- 1. wubu_fast build ------------------------------------------------------
if [ "$SKIP_BUILD" -eq 0 ]; then
  if make -j4 fast >"$WORK/build.log" 2>&1 && [ -x "$ROOT_DIR/wubu_fast" ]; then
    record wubu_fast_build pass "make -j4 fast ok ($ROOT_DIR/wubu_fast)"
  else
    record wubu_fast_build fail "make -j4 fast failed: $(tail -n 2 "$WORK/build.log" | tr '\n' ' ')"
  fi
else
  if [ -x "$ROOT_DIR/wubu_fast" ]; then
    record wubu_fast_build pass "skipped build; existing executable present"
  else
    record wubu_fast_build fail "skipped build and wubu_fast is missing"
  fi
fi

# --- Deterministic corpora ---------------------------------------------------
python3 - "$WORK/train.txt" "$WORK/val.txt" <<'PYEOF'
import sys
train_path, val_path = sys.argv[1], sys.argv[2]
train_lines = []
for i in range(600):
    train_lines.append(
        "WuBu hyperbolic curriculum sample %04d: nested Poincare ball geometry "
        "trains stable next-token prediction for language modelling.\n" % i
    )
val_lines = []
for i in range(200):
    val_lines.append(
        "WuBu validation passage %04d: geodesic attention mixes tangent features "
        "across heads while keeping the ball norm bounded.\n" % i
    )
with open(train_path, "w", encoding="utf-8") as fh:
    fh.write("".join(train_lines))
with open(val_path, "w", encoding="utf-8") as fh:
    fh.write("".join(val_lines))
PYEOF

# --- 2. Warm-start load ------------------------------------------------------
if [ ! -f "$CKPT" ]; then
  record warm_start_load fail "checkpoint not found (set WUBU_LAUNCH_CKPT or --checkpoint)"
elif [ ! -x "$ROOT_DIR/wubu_fast" ]; then
  record warm_start_load fail "wubu_fast binary missing"
else
  cp "$CKPT" "$WORK/warm.wubu"   # never mutate the source checkpoint in place
  rc=0
  "$ROOT_DIR/wubu_fast" --eval "$WORK/warm.wubu" --val "$WORK/val.txt" \
    >"$WORK/eval.log" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    record warm_start_load fail "wubu_fast --eval exited $rc: $(tail -c 300 "$WORK/eval.log" | tr '\n' ' ')"
  else
    detail="$(python3 - "$CKPT" "$WORK/eval.log" <<'PYEOF'
import math, re, struct, sys
ckpt_path, log_path = sys.argv[1], sys.argv[2]
log = open(log_path, encoding="utf-8", errors="replace").read()
with open(ckpt_path, "rb") as fh:
    magic = fh.read(8)
    n_kv, n_tensors = struct.unpack("<II", fh.read(8))
    step, tokens = struct.unpack("<QQ", fh.read(16))
    best_bpc, last_loss = struct.unpack("<dd", fh.read(16))
if magic != b"WUBUWUBU":
    print("FAIL bad checkpoint magic %r" % (magic,))
    sys.exit(1)
if not (math.isfinite(best_bpc) and math.isfinite(last_loss)):
    print("FAIL non-finite header metrics best_bpc=%r last_loss=%r" % (best_bpc, last_loss))
    sys.exit(1)
if re.search(r"\b(?:nan|inf)\b", log, re.I):
    print("FAIL NaN/Inf token in eval log")
    sys.exit(1)
m = re.search(r"\[WuBu Eval\].*?step=(\d+)\s+tokens=(\d+)", log)
if not m:
    print("FAIL eval line missing step/tokens")
    sys.exit(1)
got_step, got_tokens = int(m.group(1)), int(m.group(2))
if got_step != step or got_tokens != tokens:
    print("FAIL continuity mismatch: ckpt step=%d tokens=%d vs eval step=%d tokens=%d"
          % (step, tokens, got_step, got_tokens))
    sys.exit(1)
m2 = re.search(r"max_bn2=([0-9eE.+-]+)", log)
if not m2 or not math.isfinite(float(m2.group(1))):
    print("FAIL max_bn2 missing or non-finite")
    sys.exit(1)
m3 = re.search(r"loaded (\d+)/(\d+) tensors, (\d+) newly initialized", log)
if m3 and int(m3.group(3)) != 0:
    print("FAIL %s newly initialized tensors on warm-start" % m3.group(3))
    sys.exit(1)
print("OK step=%d tokens=%d best_bpc=%.4f max_bn2=%s loaded=%s/%s"
      % (step, tokens, best_bpc, m2.group(1),
         m3.group(1) if m3 else "?", m3.group(2) if m3 else "?"))
PYEOF
)" || true
    if [ "${detail#OK}" != "$detail" ]; then
      record warm_start_load pass "${detail#OK }"
    else
      record warm_start_load fail "${detail#FAIL }"
    fi
  fi
fi

# --- 3. 10-step CPU smoke train with BPC drop --------------------------------
if [ "$SKIP_SMOKE" -ne 0 ]; then
  record smoke_train pass "skipped (--skip-smoke)"
elif [ ! -f "$WORK/warm.wubu" ]; then
  record smoke_train fail "no warm-start checkpoint copy available"
else
  cp "$WORK/warm.wubu" "$WORK/smoke.wubu"
  rc=0
  timeout 300 "$ROOT_DIR/wubu_fast" \
    --train "$WORK/train.txt" --val "$WORK/val.txt" \
    --resume "$WORK/smoke.wubu" --save "$WORK/smoke.wubu" \
    --steps "$STEPS" --batch 4 --workers 2 --lr 0.0008 --seed "$SEED" \
    >"$WORK/smoke.log" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    record smoke_train fail "10-step smoke train exited $rc: $(tail -c 300 "$WORK/smoke.log" | tr '\n' ' ')"
  else
    detail="$(python3 - "$CKPT" "$WORK/smoke.log" "$WORK/smoke.wubu" "$STEPS" <<'PYEOF'
import math, re, struct, sys
src_ckpt, log_path, saved_ckpt, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
log = open(log_path, encoding="utf-8", errors="replace").read()

def read_header(path):
    with open(path, "rb") as fh:
        magic = fh.read(8)
        fh.read(8)
        step, tokens = struct.unpack("<QQ", fh.read(16))
        bpc, loss = struct.unpack("<dd", fh.read(16))
    return magic, step, tokens, bpc, loss

magic, src_step, src_tokens, src_bpc, _ = read_header(src_ckpt)
m = re.search(r"Resumed\s+\S+ at step=(\d+) tokens=(\d+) best_bpc=([0-9.]+)", log)
if not m:
    print("FAIL resume line missing")
    sys.exit(1)
resumed_step, resumed_tokens, resumed_bpc = int(m.group(1)), int(m.group(2)), float(m.group(3))
if resumed_step != src_step or resumed_tokens != src_tokens:
    print("FAIL resume continuity: ckpt %d/%d vs resumed %d/%d"
          % (src_step, src_tokens, resumed_step, resumed_tokens))
    sys.exit(1)
if abs(resumed_bpc - src_bpc) > 5e-4:
    print("FAIL best_bpc continuity: ckpt %.4f vs resumed %.4f" % (src_bpc, resumed_bpc))
    sys.exit(1)
if re.search(r"\b(?:nan|inf)\b", log, re.I):
    print("FAIL NaN/Inf in smoke train log")
    sys.exit(1)
vals = re.findall(r"val\s+([0-9.]+)\s+\(([0-9.]+)\s+BPC", log)
if len(vals) < 2:
    print("FAIL expected at least 2 step BPC samples, got %d" % len(vals))
    sys.exit(1)
first_bpc, last_bpc = float(vals[0][1]), float(vals[-1][1])
if not (math.isfinite(first_bpc) and math.isfinite(last_bpc)):
    print("FAIL non-finite BPC samples")
    sys.exit(1)
if not (last_bpc < first_bpc):
    print("FAIL BPC did not drop: %.4f -> %.4f" % (first_bpc, last_bpc))
    sys.exit(1)
done = re.search(r"Done! steps=(\d+) tokens=(\d+)", log)
if not done or int(done.group(1)) != steps:
    print("FAIL Done! line missing or wrong step count")
    sys.exit(1)
s_magic, s_step, s_tokens, s_bpc, _ = read_header(saved_ckpt)
if s_magic != b"WUBUWUBU":
    print("FAIL saved checkpoint bad magic")
    sys.exit(1)
if s_step != src_step + steps:
    print("FAIL saved step %d != %d" % (s_step, src_step + steps))
    sys.exit(1)
if s_tokens != src_tokens + int(done.group(2)):
    print("FAIL saved tokens %d != %d" % (s_tokens, src_tokens + int(done.group(2))))
    sys.exit(1)
if not math.isfinite(s_bpc) or s_bpc > src_bpc + 1e-6:
    print("FAIL saved best_val_bpc regression: %.4f (> %.4f)" % (s_bpc, src_bpc))
    sys.exit(1)
print("OK resumed_step=%d final_step=%d final_tokens=%d bpc=%.4f->%.4f saved_best_bpc=%.4f"
      % (resumed_step, s_step, s_tokens, first_bpc, last_bpc, s_bpc))
PYEOF
)" || true
    if [ "${detail#OK}" != "$detail" ]; then
      record smoke_train pass "${detail#OK }"
    else
      record smoke_train fail "${detail#FAIL }"
    fi
  fi
fi

# --- 4. Multi-dataset HF Parquet stream connectivity -------------------------
if [ "$SKIP_STREAM" -ne 0 ]; then
  record parquet_stream pass "skipped (--skip-stream)"
else
  cat > "$WORK/mix.json" <<'JSONEOF'
[
  {"dataset": "HuggingFaceFW/fineweb-edu", "config": "default", "split": "train", "field": "text", "weight": 0.40},
  {"dataset": "PleIAs/SYNTH", "config": "default", "split": "train", "field": "query", "weight": 0.25},
  {"dataset": "codeparrot/codeparrot-clean", "config": "default", "split": "train", "field": "content", "weight": 0.20},
  {"dataset": "open-r1/OpenR1-Math-220k", "config": "default", "split": "train", "field": "problem", "weight": 0.15}
]
JSONEOF
  rc=0
  timeout 180 python3 "$ROOT_DIR/scripts/stream_parquet.py" \
    --mix-spec "$WORK/mix.json" --max-bytes "$STREAM_BYTES" --seed "$SEED" \
    --shard-stats-file "$WORK/stream_stats.json" \
    >"$WORK/stream.bin" 2>"$WORK/stream.err" || rc=$?
  if [ "$rc" -ne 0 ]; then
    record parquet_stream fail "stream_parquet exited $rc: $(tail -c 300 "$WORK/stream.err" | tr '\n' ' ')"
  else
    detail="$(python3 - "$WORK/stream_stats.json" <<'PYEOF'
import json, sys
stats = json.load(open(sys.argv[1], encoding="utf-8"))
rows = stats.get("rows", {})
errors = stats.get("error_messages", {})
expected = {
    "HuggingFaceFW/fineweb-edu|default|train": "fineweb-edu",
    "PleIAs/SYNTH|default|train": "SYNTH",
    "codeparrot/codeparrot-clean|default|train": "codeparrot-clean",
    "open-r1/OpenR1-Math-220k|default|train": "OpenR1-Math",
}
missing = [label for key, label in expected.items() if int(rows.get(key, 0) or 0) <= 0]
if missing:
    print("FAIL zero rows from: %s (errors=%s)" % (", ".join(missing), errors or "none"))
    sys.exit(1)
print("OK rows=" + ",".join("%s:%d" % (label, int(rows[key])) for key, label in expected.items()))
PYEOF
)" || true
    if [ "${detail#OK}" != "$detail" ]; then
      record parquet_stream pass "${detail#OK }"
    else
      record parquet_stream fail "${detail#FAIL }"
    fi
  fi
fi

# --- 5. AetherHub CLI readiness ---------------------------------------------
CLI="$VENV_DIR/bin/aetherhub"
if [ ! -x "$CLI" ]; then
  record aetherhub_cli fail "missing executable $CLI"
else
  ver_out=""
  if ! timeout 30 "$CLI" --version >"$WORK/aether_version.txt" 2>&1; then
    record aetherhub_cli fail "aetherhub --version failed: $(tail -c 200 "$WORK/aether_version.txt" | tr '\n' ' ')"
  else
    ver_out="$(head -n 1 "$WORK/aether_version.txt")"
    rc=0
    timeout 60 "$CLI" doctor --json >"$WORK/aether_doctor.json" 2>"$WORK/aether_doctor.err" || rc=$?
    if [ "$rc" -ne 0 ]; then
      record aetherhub_cli fail "aetherhub doctor --json exited $rc: $(tail -c 200 "$WORK/aether_doctor.err" | tr '\n' ' ')"
    else
      detail="$(python3 - "$WORK/aether_doctor.json" "$ver_out" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
if not doc.get("ok"):
    print("FAIL doctor ok=false")
    sys.exit(1)
auth = doc.get("auth", {})
print("OK %s doctor_ok=true python=%s auth=%s"
      % (sys.argv[2], doc.get("python", "?"),
         ",".join("%s:%s" % (k, auth[k]) for k in sorted(auth)) or "n/a"))
PYEOF
)" || true
      if [ "${detail#OK}" != "$detail" ]; then
        record aetherhub_cli pass "${detail#OK }"
      else
        record aetherhub_cli fail "${detail#FAIL }"
      fi
    fi
  fi
fi

# --- Report ------------------------------------------------------------------
python3 - "$RESULTS" "$JSON_MODE" "$OUT_PATH" "$CKPT" "$ROOT_DIR" <<'PYEOF'
import json, os, sys, tempfile
results_path, json_mode, out_path, ckpt, root = sys.argv[1:6]
checks = []
with open(results_path, encoding="utf-8") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        checks.append({"name": parts[0], "ok": parts[1].strip() == "pass", "detail": parts[2]})
payload = {
    "schema": "wubu.launch_preflight",
    "ok": all(c["ok"] for c in checks) and bool(checks),
    "repo_root": os.path.abspath(root),
    "checkpoint": os.path.abspath(ckpt) if ckpt else None,
    "checks": checks,
    "failed": [c["name"] for c in checks if not c["ok"]],
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if json_mode == "1":
    sys.stdout.write(text)
else:
    print("wubu launch preflight: %s" % ("PASS" if payload["ok"] else "FAIL"))
    print("checkpoint: %s" % (payload["checkpoint"] or "(none)"))
    for c in checks:
        print("  [%s] %s: %s" % ("PASS" if c["ok"] else "FAIL", c["name"], c["detail"]))
if out_path:
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".wubu_preflight.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, out_path)
sys.exit(0 if payload["ok"] else 1)
PYEOF
