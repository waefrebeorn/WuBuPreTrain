#!/usr/bin/env bash
# WuBu public show-and-tell benchmark and demo suite.
#
# One command that anyone can run:
#   * builds wubu_fast, wubuos_fast and the KV recall test binary
#   * trains matched Poincare and Euclidean arms on real text
#   * evaluates held-out BPC with the live eval path
#   * reports exact model KV bytes/token plus two-regime and KVFS recall
#   * runs live wubuos tool turns and the wubuos runtime smoke
#   * emits a sealed JSON report and a Markdown report
#
# Every knob is configurable via CLI (no hidden manifold constants). Output
# files are written to a scratch directory first and atomically renamed into
# --out so a run never writes directly to the destination path.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

MODE="full"
OUT_DIR="showcase"
DEVICE="auto"
DO_BUILD="1"
NETWORK="1"
CORPUS_ARG=""
STEPS=""
BATCH="8"
WORKERS="$(nproc 2>/dev/null || echo 2)"
if [ "$WORKERS" -gt 16 ]; then WORKERS=16; fi
JOBS=""
SEED="42"
SCALE="tiny"
TRAIN_BYTES=""
VAL_BYTES=""
KV_TOKENS=""
KV_NEEDLES=""
KV_TOPK=""
JSON_STDOUT="0"

usage() {
  cat <<'EOF'
WuBu public show-and-tell runner (CPU or GPU)

Usage:
  ./scripts/wubu_public_showcase.sh [options]

Options:
  --quick              fast verification profile (small slices, few steps)
  --full               full profile (default)
  --out DIR, -o DIR    report directory (default: showcase)
  --device MODE        wubu_fast GPU backend: auto|cpu|cuda|rocm (default: auto)
  --corpus PATH        use an existing real-text corpus instead of the default
  --no-build           skip `make fast` / `make test_kv_recall`
  --no-network         never download TinyShakespeare; fall back to repo docs
  --steps N            training steps per arm
  --batch N            sequences per step
  --workers N          training worker threads
  --jobs N             parallel build jobs (default: --workers)
  --seed N             deterministic seed (default: 42)
  --scale NAME         model preset: tiny|base|cluster|thin16 (default: tiny)
  --train-bytes N      training slice bytes
  --val-bytes N        held-out validation slice bytes
  --kv-tokens N        KVFS exact-needle haystack tokens
  --kv-needles N       KVFS exact-needle count
  --kv-topk N          KVFS top-k pages
  --json               also emit the report JSON to stdout
  -h, --help           show this help

Examples:
  ./scripts/wubu_public_showcase.sh --quick
  ./scripts/wubu_public_showcase.sh --quick --out /tmp/wubu-showcase --no-network
  ./scripts/wubu_public_showcase.sh --device cuda --out showcase
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

is_uint() {
  case "${1:-}" in
    ''|*[!0-9]*) return 1 ;;
  esac
  return 0
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --quick) MODE="quick"; shift ;;
    --full) MODE="full"; shift ;;
    --out|-o)
      [ "$#" -ge 2 ] || die "$1 requires a directory"
      OUT_DIR="$2"; shift 2 ;;
    --device)
      [ "$#" -ge 2 ] || die "--device requires auto|cpu|cuda|rocm"
      DEVICE="$2"; shift 2 ;;
    --corpus)
      [ "$#" -ge 2 ] || die "--corpus requires a path"
      CORPUS_ARG="$2"; shift 2 ;;
    --no-build) DO_BUILD="0"; shift ;;
    --no-network) NETWORK="0"; shift ;;
    --steps)
      [ "$#" -ge 2 ] || die "--steps requires a value"
      STEPS="$2"; shift 2 ;;
    --batch)
      [ "$#" -ge 2 ] || die "--batch requires a value"
      BATCH="$2"; shift 2 ;;
    --workers)
      [ "$#" -ge 2 ] || die "--workers requires a value"
      WORKERS="$2"; shift 2 ;;
    --jobs)
      [ "$#" -ge 2 ] || die "--jobs requires a value"
      JOBS="$2"; shift 2 ;;
    --seed)
      [ "$#" -ge 2 ] || die "--seed requires a value"
      SEED="$2"; shift 2 ;;
    --scale)
      [ "$#" -ge 2 ] || die "--scale requires a value"
      SCALE="$2"; shift 2 ;;
    --train-bytes)
      [ "$#" -ge 2 ] || die "--train-bytes requires a value"
      TRAIN_BYTES="$2"; shift 2 ;;
    --val-bytes)
      [ "$#" -ge 2 ] || die "--val-bytes requires a value"
      VAL_BYTES="$2"; shift 2 ;;
    --kv-tokens)
      [ "$#" -ge 2 ] || die "--kv-tokens requires a value"
      KV_TOKENS="$2"; shift 2 ;;
    --kv-needles)
      [ "$#" -ge 2 ] || die "--kv-needles requires a value"
      KV_NEEDLES="$2"; shift 2 ;;
    --kv-topk)
      [ "$#" -ge 2 ] || die "--kv-topk requires a value"
      KV_TOPK="$2"; shift 2 ;;
    --json) JSON_STDOUT="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (try --help)" ;;
  esac
done

case "$DEVICE" in
  auto|cpu|cuda|rocm) ;;
  *) die "--device must be auto|cpu|cuda|rocm (got '$DEVICE')" ;;
esac

if [ "$MODE" = "quick" ]; then
  : "${STEPS:=120}"
  : "${TRAIN_BYTES:=200000}"
  : "${VAL_BYTES:=50000}"
  : "${KV_TOKENS:=4096}"
  : "${KV_NEEDLES:=3}"
  : "${KV_TOPK:=4}"
else
  : "${STEPS:=400}"
  : "${TRAIN_BYTES:=1000000}"
  : "${VAL_BYTES:=100000}"
  : "${KV_TOKENS:=8192}"
  : "${KV_NEEDLES:=5}"
  : "${KV_TOPK:=4}"
fi

: "${JOBS:=$WORKERS}"
for pair in "steps:$STEPS" "batch:$BATCH" "workers:$WORKERS" "jobs:$JOBS" \
            "seed:$SEED" "train-bytes:$TRAIN_BYTES" "val-bytes:$VAL_BYTES" \
            "kv-tokens:$KV_TOKENS" "kv-needles:$KV_NEEDLES" "kv-topk:$KV_TOPK"; do
  name="${pair%%:*}"
  value="${pair#*:}"
  is_uint "$value" || die "--${name} must be a non-negative integer (got '$value')"
done
[ "$STEPS" -gt 0 ] || die "--steps must be > 0"
[ "$BATCH" -gt 0 ] || die "--batch must be > 0"
[ "$WORKERS" -gt 0 ] || die "--workers must be > 0"
[ "$JOBS" -gt 0 ] || die "--jobs must be > 0"
[ "$TRAIN_BYTES" -gt 0 ] || die "--train-bytes must be > 0"
[ "$VAL_BYTES" -gt 0 ] || die "--val-bytes must be > 0"
[ "$KV_TOKENS" -ge 64 ] || die "--kv-tokens must be >= 64"
[ "$KV_NEEDLES" -gt 0 ] || die "--kv-needles must be > 0"
[ "$KV_TOPK" -gt 0 ] || die "--kv-topk must be > 0"

case "$OUT_DIR" in
  /*) ;;
  *) OUT_DIR="$ROOT_DIR/$OUT_DIR" ;;
esac

mkdir -p "$ROOT_DIR/obj"
WORK="$(mktemp -d "$ROOT_DIR/obj/showcase_run.XXXXXX")"
cleanup() {
  if [ "${WUBU_SHOWCASE_KEEP_WORK:-0}" = "1" ]; then
    echo "[showcase] work artifacts kept in $WORK"
  else
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT

START_EPOCH="$(date +%s.%N)"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
if [ "$DO_BUILD" = "1" ]; then
  echo "[showcase] building wubu_fast, wubuos_fast and test_kv_recall (make -j$JOBS) ..."
  if ! { make -j"$JOBS" fast && make -j"$JOBS" test_kv_recall; } \
       >"$WORK/build.log" 2>&1; then
    tail -n 40 "$WORK/build.log" >&2 || true
    die "build failed"
  fi
fi

BIN="$ROOT_DIR/wubu_fast"
WUBUOS_BIN="$ROOT_DIR/wubuos_fast"
[ -x "$WUBUOS_BIN" ] || WUBUOS_BIN="$ROOT_DIR/wubuos"
KV_BIN="$ROOT_DIR/test_kv_recall"

[ -x "$BIN" ] || die "missing $BIN; run 'make fast' first"
[ -x "$WUBUOS_BIN" ] || die "missing wubuos/wubuos_fast; run 'make fast' first"
[ -x "$KV_BIN" ] || die "missing $KV_BIN; run 'make test_kv_recall' first"

# ---------------------------------------------------------------------------
# Real-text corpus: TinyShakespeare when available, repo Markdown otherwise.
# ---------------------------------------------------------------------------
CORPUS_FILE=""
CORPUS_SOURCE=""
if [ -n "$CORPUS_ARG" ]; then
  [ -f "$CORPUS_ARG" ] || die "--corpus file not found: $CORPUS_ARG"
  CORPUS_FILE="$CORPUS_ARG"
  CORPUS_SOURCE="file"
elif [ -f "$ROOT_DIR/data/tinyshakespeare.txt" ] && [ -s "$ROOT_DIR/data/tinyshakespeare.txt" ]; then
  CORPUS_FILE="$ROOT_DIR/data/tinyshakespeare.txt"
  CORPUS_SOURCE="tinyshakespeare-cached"
elif [ "$NETWORK" = "1" ]; then
  echo "[showcase] fetching canonical TinyShakespeare ..."
  if curl -fsSL --max-time 30 \
      "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" \
      -o "$WORK/tinyshakespeare.txt" 2>"$WORK/curl.err"; then
    CORPUS_FILE="$WORK/tinyshakespeare.txt"
    CORPUS_SOURCE="tinyshakespeare-fetched"
    mkdir -p "$ROOT_DIR/data" 2>/dev/null || true
    cp "$CORPUS_FILE" "$ROOT_DIR/data/tinyshakespeare.txt" 2>/dev/null || true
  fi
fi

if [ -z "$CORPUS_FILE" ]; then
  echo "[showcase] network unavailable; building offline real-text corpus from repo docs ..."
  python3 - "$WORK/repo_text.txt" <<'PYCORPUS'
import glob
import os
import sys

root = os.getcwd()
files = [os.path.join(root, name) for name in
         ("README.md", "BENCHMARKS.md", "MODEL_CARD.md", "WUBU_SPEC.md")]
files += sorted(glob.glob(os.path.join(root, "docs", "*.md")))
with open(sys.argv[1], "w", encoding="utf-8") as out:
    for path in files:
        if not os.path.isfile(path):
            continue
        out.write("\n\n===== %s =====\n\n" % os.path.relpath(path, root))
        with open(path, encoding="utf-8", errors="replace") as src:
            out.write(src.read())
PYCORPUS
  CORPUS_FILE="$WORK/repo_text.txt"
  CORPUS_SOURCE="repo-markdown-fallback"
fi

[ -s "$CORPUS_FILE" ] || die "corpus file is empty: $CORPUS_FILE"

TRAIN_TXT="$WORK/train.txt"
VAL_TXT="$WORK/val.txt"
if ! python3 - "$CORPUS_FILE" "$TRAIN_TXT" "$VAL_TXT" "$TRAIN_BYTES" "$VAL_BYTES" \
     >"$WORK/corpus_meta.json" 2>"$WORK/corpus_split.err" <<'PYSPLIT'
import hashlib
import json
import sys

src_path, train_path, val_path = sys.argv[1], sys.argv[2], sys.argv[3]
want_train = int(sys.argv[4])
want_val = int(sys.argv[5])

with open(src_path, "rb") as handle:
    data = handle.read()

if len(data) < 64:
    print("ERROR: corpus too small (%d bytes)" % len(data), file=sys.stderr)
    sys.exit(2)

if want_train + want_val > len(data):
    want_val = max(1, min(want_val, len(data) // 10))
    want_train = min(want_train, len(data) - want_val)
    print("[showcase] corpus is %d bytes; clamped split to train=%d val=%d"
          % (len(data), want_train, want_val), file=sys.stderr)

train = data[:want_train]
val = data[-want_val:]
disjoint = len(train) + len(val) <= len(data)

with open(train_path, "wb") as handle:
    handle.write(train)
with open(val_path, "wb") as handle:
    handle.write(val)

meta = {
    "corpus_bytes": len(data),
    "corpus_sha256": hashlib.sha256(data).hexdigest(),
    "train_bytes": len(train),
    "val_bytes": len(val),
    "disjoint": disjoint,
}
print(json.dumps(meta))
PYSPLIT
then
  cat "$WORK/corpus_split.err" >&2 || true
  die "failed to prepare corpus split"
fi
cat "$WORK/corpus_split.err" >&2 || true

# ---------------------------------------------------------------------------
# Two compute-matched arms: Poincare (default) vs Euclidean (--euclid).
# ---------------------------------------------------------------------------
run_arm() {
  local arm="$1"
  shift
  local ckpt="$WORK/${arm}.wubu"
  local tlog="$WORK/train_${arm}.log"
  local elog="$WORK/eval_${arm}.log"

  echo "[showcase] training ${arm} arm (steps=${STEPS}, batch=${BATCH}, workers=${WORKERS}) ..."
  if ! "$BIN" --gpu-backend "$DEVICE" \
        --train "$TRAIN_TXT" --val "$VAL_TXT" --scale "$SCALE" \
        --steps "$STEPS" --batch "$BATCH" --workers "$WORKERS" --seed "$SEED" \
        --save "$ckpt" "$@" >"$tlog" 2>&1; then
    tail -n 30 "$tlog" >&2 || true
    die "${arm} training failed"
  fi
  if ! "$BIN" --eval "$ckpt" --val "$VAL_TXT" \
        --scorecard-json "$WORK/score_${arm}.json" >"$elog" 2>&1; then
    tail -n 30 "$elog" >&2 || true
    die "${arm} held-out eval failed"
  fi
  if ! python3 scripts/wubu_ckpt_tool.py inspect "$ckpt" --json \
        >"$WORK/ckpt_${arm}.json" 2>"$WORK/ckpt_${arm}.err"; then
    cat "$WORK/ckpt_${arm}.err" >&2 || true
    die "${arm} checkpoint inspect failed"
  fi
}

# Calibrated hyperbolic geometry (config-driven, CLI-overridable):
#   --curv-init-frac 0.55  initialises curvature inside the hyperbolic regime
#                          (c0 ~ 0.55, c1 ~ 0.89) instead of the near-Euclidean
#                          default floor (c ~ 0.10)
#   --tangent-beta 4.0     bounds the tangent lift to sqrt(c)||w|| <= 0.5 so the
#                          exp map stays in its linear regime (no boundary saturation)
# The Euclidean arm ignores these geometric parameters (it has no ball geometry).
POINCARE_GEOM_ARGS="--tangent-beta 4.0 --curv-init-frac 0.55"
run_arm poincare $POINCARE_GEOM_ARGS
run_arm euclid --euclid

# ---------------------------------------------------------------------------
# KV footprint + recall: exact model KV bytes/token and two live KV benches.
# ---------------------------------------------------------------------------
echo "[showcase] running KV bytes/token + recall bench ..."
rm -rf "$WORK/kvfs"
if ! "$BIN" --gpu-backend "$DEVICE" --kv-fs-dir "$WORK/kvfs" \
      --kv-fs-tokens "$KV_TOKENS" --kv-fs-needles "$KV_NEEDLES" \
      --kv-fs-topk "$KV_TOPK" >"$WORK/kvfs.log" 2>&1; then
  tail -n 30 "$WORK/kvfs.log" >&2 || true
  die "KVFS exact-needle bench failed"
fi

if ! "$KV_BIN" --gate >"$WORK/kv_recall.log" 2>&1; then
  tail -n 30 "$WORK/kv_recall.log" >&2 || true
  die "two-regime KV recall gate bench failed"
fi

# ---------------------------------------------------------------------------
# Live wubuos runtime smoke + tool turns.
# ---------------------------------------------------------------------------
echo "[showcase] running wubuos live tool turns ..."
rm -rf "$WORK/wubuos_kv"
if ! "$WUBUOS_BIN" --smoke --json --kv-dir "$WORK/wubuos_kv" \
      --workers "$WORKERS" --syscalls 1024 \
      >"$WORK/wubuos_smoke.json" 2>"$WORK/wubuos_smoke.err"; then
  cat "$WORK/wubuos_smoke.json" >&2 2>/dev/null || true
  cat "$WORK/wubuos_smoke.err" >&2 || true
  die "wubuos smoke failed"
fi

TOOL_TURNS=(
  '2 + 3 * 4'
  '(10 - 2) * 3 + 1'
  '100 / 4 - 5'
  '7 * (8 - 3)'
  'rm -rf /'
  '1 +'
  '$(id)'
)
printf '%s\n' "${TOOL_TURNS[@]}" >"$WORK/tool_exprs.txt"
tool_idx=0
while IFS= read -r expr; do
  tool_idx=$((tool_idx + 1))
  tool_rc=0
  "$WUBUOS_BIN" --tool-eval "$expr" --json \
    >"$WORK/tool_${tool_idx}.json" 2>"$WORK/tool_${tool_idx}.err" || tool_rc=$?
  printf '%s' "$tool_rc" >"$WORK/tool_${tool_idx}.rc"
done <"$WORK/tool_exprs.txt"

END_EPOCH="$(date +%s.%N)"
ELAPSED_TOTAL_S="$(python3 -c "print('%.3f' % (float('$END_EPOCH') - float('$START_EPOCH')))")"

# ---------------------------------------------------------------------------
# Assemble + seal the JSON and Markdown reports.
# ---------------------------------------------------------------------------
export SHOWCASE_MODE="$MODE"
export SHOWCASE_DEVICE="$DEVICE"
export SHOWCASE_STEPS="$STEPS"
export SHOWCASE_BATCH="$BATCH"
export SHOWCASE_WORKERS="$WORKERS"
export SHOWCASE_JOBS="$JOBS"
export SHOWCASE_SEED="$SEED"
export SHOWCASE_SCALE="$SCALE"
export SHOWCASE_CORPUS_SOURCE="$CORPUS_SOURCE"
export SHOWCASE_CORPUS_PATH="$CORPUS_FILE"
export SHOWCASE_ELAPSED_S="$ELAPSED_TOTAL_S"
export SHOWCASE_KV_TOKENS="$KV_TOKENS"
export SHOWCASE_KV_NEEDLES="$KV_NEEDLES"
export SHOWCASE_KV_TOPK="$KV_TOPK"
export SHOWCASE_BUILD="$DO_BUILD"
export SHOWCASE_WUBUOS_BIN="$(basename "$WUBUOS_BIN")"

REPORT_RC=0
python3 - "$WORK" "$OUT_DIR" <<'PYREPORT' || REPORT_RC=$?
import glob
import hashlib
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import time

work = sys.argv[1]
out_dir = sys.argv[2]

env = os.environ


def read_text(name):
    path = os.path.join(work, name)
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def load_json_file(name):
    text = read_text(name)
    if not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def embedded_json(text, marker):
    idx = text.find(marker)
    if idx < 0:
        return None
    payload = text[idx + len(marker):].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(payload)
        return obj
    except ValueError:
        return None


TRAIN_DONE_RE = re.compile(
    r"\[WuBu\] Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)")
TRAIN_BEST_RE = re.compile(
    r"best_val=([0-9.]+) \(([0-9.]+) BPC, PPL ([0-9.]+)\)")
TRAIN_HEAD_RE = re.compile(
    r"Training (\d+) params \((\d+)L, d=(\d+), H=(\d+).*?ff=(\d+), ctx=(\d+)")
EVAL_HEAD_RE = re.compile(
    r"\[WuBu Eval\] \S+ \| mode=(\w+) \| params=(\d+) "
    r"\((\d+)L, d=(\d+), H=(\d+), ff=(\d+), ctx=(\d+)(?: win=\d+)?\) \| "
    r"step=(\d+) tokens=(\d+)")
EVAL_OVERALL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+"
    r"PPL=([0-9.]+)\s+max_bn2=([0-9.]+)")
EVAL_CURV_RE = re.compile(r"Learned curvatures c_l: \[([^\]]*)\]")
GPU_RE = re.compile(
    r"\[WuBu GPU\] requested=(\S+) backend=(\S+) kind=(\d+) "
    r"device=(\d+)/(\d+) available=(\w+) runtime=(\w+) dlopen=(\w+) "
    r"name=(\S+) vendor=(\S+) mem=([0-9.]+)GiB")
KVFS_RE = re.compile(
    r"\[WuBu KVFS-EXACT\] haystack=(\d+) pages=(\d+) needles=(\d+) "
    r"top1_hits=(\d+) topk_hits=(\d+) needle_recall=([0-9.]+) "
    r"\((\d+)/(\d+)\) payload_exact=(\d+) evict=(\d+) disk_reads=(\d+) "
    r"crc_ok=(\d+) mmap=(\d+) ([0-9.]+)s")


def parse_arm(arm):
    out = {"problems": []}
    train_log = read_text("train_%s.log" % arm)
    eval_log = read_text("eval_%s.log" % arm)

    done = TRAIN_DONE_RE.search(train_log)
    best = TRAIN_BEST_RE.search(train_log)
    head = TRAIN_HEAD_RE.search(train_log)
    ehead = EVAL_HEAD_RE.search(eval_log)
    eoverall = EVAL_OVERALL_RE.search(eval_log)
    ecurv = EVAL_CURV_RE.search(eval_log)

    out["train_done"] = bool(done)
    if done:
        out["train_steps"] = int(done.group(1))
        out["train_tokens"] = int(done.group(2))
        out["train_seconds"] = float(done.group(3))
        out["train_tok_per_sec"] = float(done.group(4))
    if best:
        out["train_best_val_loss"] = float(best.group(1))
        out["train_best_val_bpc"] = float(best.group(2))
        out["train_best_val_ppl"] = float(best.group(3))
    if head:
        out["header_params"] = int(head.group(1))
        out["n_layers"] = int(head.group(2))
        out["d_model"] = int(head.group(3))
        out["n_heads"] = int(head.group(4))
        out["d_ff"] = int(head.group(5))
        out["ctx_len"] = int(head.group(6))

    out["eval_mode"] = ehead.group(1) if ehead else ""
    if ehead:
        out["eval_params"] = int(ehead.group(2))
        out["eval_step"] = int(ehead.group(8))
        out["eval_tokens_seen"] = int(ehead.group(9))
    if eoverall:
        out["eval_tokens"] = int(eoverall.group(1))
        out["eval_loss"] = float(eoverall.group(2))
        out["eval_bpc"] = float(eoverall.group(3))
        out["eval_ppl"] = float(eoverall.group(4))
        out["eval_max_bn2"] = float(eoverall.group(5))
    if ecurv:
        raw = ecurv.group(1).strip()
        out["curvatures"] = [float(x) for x in raw.split(",") if x.strip()]

    score = load_json_file("score_%s.json" % arm) or {}
    out["scorecard"] = score

    ckpt = load_json_file("ckpt_%s.json" % arm) or {}
    out["checkpoint_sha256"] = ckpt.get("sha256")
    out["checkpoint_file_size"] = ckpt.get("file_size")
    out["checkpoint_total_elems"] = ckpt.get("total_elems")
    out["checkpoint_healthy"] = ckpt.get("healthy")
    kv = ckpt.get("kv") or {}
    out["checkpoint_kv"] = {
        "n_layers": kv.get("n_layers"),
        "d_model": kv.get("d_model"),
        "n_heads": kv.get("n_heads"),
        "attn_kv_groups": kv.get("attn_kv_groups"),
        "mla_rank": kv.get("mla_rank"),
        "mla_rope_dim": kv.get("mla_rope_dim"),
        "ctx_len": kv.get("ctx_len"),
        "euclidean_mode": kv.get("euclidean_mode"),
        "quantization": kv.get("quantization"),
        "curvatures": kv.get("curvatures"),
    }

    if not done:
        out["problems"].append("%s: no training completion line" % arm)
    if not eoverall:
        out["problems"].append("%s: no held-out eval line" % arm)
    if not ckpt:
        out["problems"].append("%s: checkpoint inspect JSON missing" % arm)
    elif ckpt.get("healthy") is not True:
        out["problems"].append("%s: checkpoint is not healthy" % arm)
    if out.get("eval_bpc") is not None and not finite(out["eval_bpc"]):
        out["problems"].append("%s: non-finite eval BPC" % arm)
    if out.get("eval_max_bn2") is not None and not finite(out["eval_max_bn2"]):
        out["problems"].append("%s: non-finite max_bn2" % arm)
    return out


def exact_kv_bytes_per_token(kv):
    nl = int(kv.get("n_layers") or 0)
    d = int(kv.get("d_model") or 0)
    h = int(kv.get("n_heads") or 0)
    mla_rank = int(kv.get("mla_rank") or 0)
    rope = int(kv.get("mla_rope_dim") or 0)
    groups = int(kv.get("attn_kv_groups") or 0)
    if mla_rank > 0:
        if rope == 0:
            head_dim = (d // h) if h else d
            rope = max((mla_rank // 2) & ~1, 2)
            rope = min(rope, head_dim)
        per_layer = mla_rank + rope
        formula = "n_layers * (mla_rank + mla_rope_dim) * 4 (MLA, f32)"
        return nl * per_layer * 4, formula
    if 0 < groups < h and h % groups == 0:
        per_layer = 2 * groups * (d // h)
        formula = "n_layers * 2 * attn_kv_groups * (d_model / n_heads) * 4 (GQA, f32)"
        return nl * per_layer * 4, formula
    formula = "n_layers * 2 * d_model * 4 (MHA, f32)"
    return nl * 2 * d * 4, formula


def host_info():
    mem_gib = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    mem_gib = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                    break
    except OSError:
        pass
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    compiler = (run(["gcc", "--version"]).splitlines() or ["unknown"])[0]
    git_commit = run(["git", "rev-parse", "HEAD"]) or "unknown"
    git_branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    git_dirty = bool(run(["git", "status", "--porcelain"]))
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "memory_gib": mem_gib,
        "compiler": compiler,
        "git_branch": git_branch,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


problems = []

poincare = parse_arm("poincare")
euclid = parse_arm("euclid")
problems.extend(poincare["problems"])
problems.extend(euclid["problems"])

if poincare.get("eval_mode") != "POINCARE":
    problems.append("poincare arm did not report mode=POINCARE")
if euclid.get("eval_mode") != "EUCLID":
    problems.append("euclid arm did not report mode=EUCLID")
p_params = poincare.get("checkpoint_total_elems")
e_params = euclid.get("checkpoint_total_elems")
if p_params is None or e_params is None or int(p_params) != int(e_params):
    problems.append("compute mismatch: params %r vs %r" % (p_params, e_params))
p_mode = poincare.get("checkpoint_kv", {}).get("euclidean_mode")
e_mode = euclid.get("checkpoint_kv", {}).get("euclidean_mode")
if p_mode not in (0, None) or e_mode not in (1, None):
    problems.append("checkpoint euclidean_mode mismatch: %r vs %r" % (p_mode, e_mode))
for arm_name, arm in (("poincare", poincare), ("euclid", euclid)):
    bn2 = arm.get("eval_max_bn2")
    if bn2 is not None and not (bn2 < 1.0):
        problems.append("%s: max_bn2 %.6g is not inside the ball" % (arm_name, bn2))

# ---- KV metadata ----------------------------------------------------------
kv_config = poincare.get("checkpoint_kv", {})
kv_bytes_per_token, kv_formula = exact_kv_bytes_per_token(kv_config)
if kv_bytes_per_token <= 0:
    problems.append("could not compute exact KV bytes/token")

kvfs_match = KVFS_RE.search(read_text("kvfs.log"))
kvfs = None
if kvfs_match:
    kvfs = {
        "haystack_tokens": int(kvfs_match.group(1)),
        "pages": int(kvfs_match.group(2)),
        "needles": int(kvfs_match.group(3)),
        "top1_hits": int(kvfs_match.group(4)),
        "topk_hits": int(kvfs_match.group(5)),
        "needle_recall": float(kvfs_match.group(6)),
        "needle_tokens_recalled": int(kvfs_match.group(7)),
        "needle_tokens_total": int(kvfs_match.group(8)),
        "payload_exact": kvfs_match.group(9) == "1",
        "evictions": int(kvfs_match.group(10)),
        "disk_reads": int(kvfs_match.group(11)),
        "crc_ok": kvfs_match.group(12) == "1",
        "mmap": kvfs_match.group(13) == "1",
        "elapsed_sec": float(kvfs_match.group(14)),
    }
else:
    problems.append("no KVFS exact-needle bench line found")

gate = embedded_json(read_text("kv_recall.log"), "KV_RECALL_GATE_JSON")
if gate is None:
    problems.append("no KV_RECALL_GATE_JSON payload found")
else:
    metrics = gate.get("metrics") or {}
    fixtures = gate.get("fixtures") or {}
    if gate.get("passed") is not True:
        problems.append("two-regime KV recall gate reported passed=false")
    if not all(fixtures.values()):
        problems.append("two-regime KV recall fixtures not all true")
    for key in ("evicted_paged_recall", "resident_recall", "kv_bytes_ratio",
                "heldout_bpc_delta", "max_bn2", "nan_inf"):
        if key not in metrics or not finite(metrics[key]):
            problems.append("KV recall metric missing/non-finite: %s" % key)
    if finite(metrics.get("nan_inf")) and float(metrics["nan_inf"]) != 0:
        problems.append("KV recall reported nan_inf=%s" % metrics["nan_inf"])

# ---- wubuos smoke + tool turns -------------------------------------------
smoke = load_json_file("wubuos_smoke.json")
if smoke is None:
    problems.append("wubuos smoke JSON missing")
elif smoke.get("ok") is not True:
    problems.append("wubuos smoke ok=false (failures=%s)" % smoke.get("failures"))

expected_turns = [
    ("2 + 3 * 4", True, 14),
    ("(10 - 2) * 3 + 1", True, 25),
    ("100 / 4 - 5", True, 20),
    ("7 * (8 - 3)", True, 35),
    ("rm -rf /", False, None),
    ("1 +", False, None),
    ("$(id)", False, None),
]
exprs = [line for line in read_text("tool_exprs.txt").splitlines() if line != ""]
tool_turns = []
for idx, expr in enumerate(exprs, start=1):
    payload = load_json_file("tool_%d.json" % idx)
    rc_text = read_text("tool_%d.rc" % idx).strip()
    rc = int(rc_text) if rc_text.lstrip("-").isdigit() else -1
    if payload is None:
        problems.append("tool turn %d produced no JSON" % idx)
        payload = {"valid": None, "value": None, "error": "no-json"}
    tool_turns.append({
        "index": idx,
        "expr": expr,
        "valid": payload.get("valid"),
        "value": payload.get("value"),
        "error": payload.get("error"),
        "rc": rc,
    })

if len(tool_turns) != len(expected_turns):
    problems.append("expected %d tool turns, ran %d" % (len(expected_turns), len(tool_turns)))
for (expr, want_valid, want_value), got in zip(expected_turns, tool_turns):
    if got["expr"] != expr:
        problems.append("tool turn order mismatch: %r != %r" % (got["expr"], expr))
    if got["valid"] is not want_valid:
        problems.append("tool turn %r valid=%r, expected %r" %
                        (expr, got["valid"], want_valid))
    if want_valid and want_value is not None and got["value"] != want_value:
        problems.append("tool turn %r value=%r, expected %r" %
                        (expr, got["value"], want_value))
    if want_valid and got["rc"] != 0:
        problems.append("valid tool turn %r exited rc=%d" % (expr, got["rc"]))
    if not want_valid and got["rc"] == 0:
        problems.append("invalid tool turn %r exited rc=0" % expr)

# ---- corpus hashes --------------------------------------------------------
corpus_meta = load_json_file("corpus_meta.json") or {}
train_path = os.path.join(work, "train.txt")
val_path = os.path.join(work, "val.txt")
corpus = {
    "source": env.get("SHOWCASE_CORPUS_SOURCE", "unknown"),
    "corpus_bytes": corpus_meta.get("corpus_bytes"),
    "corpus_sha256": corpus_meta.get("corpus_sha256"),
    "train_bytes": corpus_meta.get("train_bytes"),
    "train_sha256": sha256_file(train_path) if os.path.isfile(train_path) else None,
    "val_bytes": corpus_meta.get("val_bytes"),
    "val_sha256": sha256_file(val_path) if os.path.isfile(val_path) else None,
    "disjoint": corpus_meta.get("disjoint", False),
    "split": "head train / tail held-out val",
}

# ---- GPU backend line -----------------------------------------------------
gpu_line = GPU_RE.search(read_text("train_poincare.log"))
gpu = None
if gpu_line:
    gpu = {
        "requested": gpu_line.group(1),
        "backend": gpu_line.group(2),
        "kind": int(gpu_line.group(3)),
        "device": int(gpu_line.group(4)),
        "device_count": int(gpu_line.group(5)),
        "available": gpu_line.group(6) == "yes",
        "runtime": gpu_line.group(7) == "yes",
        "name": gpu_line.group(9),
        "vendor": gpu_line.group(10),
        "memory_gib": float(gpu_line.group(11)),
    }

# ---- compare block --------------------------------------------------------
p_bpc = poincare.get("eval_bpc")
e_bpc = euclid.get("eval_bpc")
delta = (e_bpc - p_bpc) if (finite(p_bpc) and finite(e_bpc)) else None
if delta is not None:
    if delta > 0:
        winner = "poincare"
    elif delta < 0:
        winner = "euclid"
    else:
        winner = "tie"
else:
    winner = "unknown"


def arm_public(arm):
    return {
        "mode": arm.get("eval_mode"),
        "params": arm.get("checkpoint_total_elems"),
        "steps": arm.get("train_steps"),
        "tokens_seen": arm.get("train_tokens"),
        "train_seconds": arm.get("train_seconds"),
        "train_tok_per_sec": arm.get("train_tok_per_sec"),
        "train_best_val_bpc": arm.get("train_best_val_bpc"),
        "val_tokens_evaluated": arm.get("eval_tokens"),
        "val_bpc": arm.get("eval_bpc"),
        "val_ppl": arm.get("eval_ppl"),
        "val_loss": arm.get("eval_loss"),
        "max_bn2": arm.get("eval_max_bn2"),
        "eval_tok_per_sec": (arm.get("scorecard") or {}).get("tok_per_sec"),
        "curvatures": arm.get("curvatures") or [],
        "checkpoint_sha256": arm.get("checkpoint_sha256"),
        "checkpoint_healthy": arm.get("checkpoint_healthy"),
        "kv_metadata": arm.get("checkpoint_kv"),
    }


kv_block = {
    "model_exact_bytes_per_token": kv_bytes_per_token,
    "model_exact_bytes_per_token_formula": kv_formula,
    "model_exact_bytes_per_token_inputs": {
        "n_layers": kv_config.get("n_layers"),
        "d_model": kv_config.get("d_model"),
        "n_heads": kv_config.get("n_heads"),
        "attn_kv_groups": kv_config.get("attn_kv_groups"),
        "mla_rank": kv_config.get("mla_rank"),
        "mla_rope_dim": kv_config.get("mla_rope_dim"),
        "bytes_per_elem": 4,
    },
    "kvfs_exact_needles": kvfs,
    "two_regime_recall": gate,
}

if gate is not None:
    m = gate.get("metrics") or {}
    c = gate.get("config") or {}
    ht = m.get("haystack_tokens")
    fb = m.get("full_kv_bytes")
    if finite(ht) and float(ht) > 0 and finite(fb):
        kv_block["probe_kv_bytes_per_token"] = float(fb) / float(ht)
    if finite(m.get("page_read_bytes")) and finite(ht) and float(ht) > 0:
        kv_block["probe_page_read_bytes_per_token"] = float(m["page_read_bytes"]) / float(ht)
    kv_block["two_regime_recall_config"] = c

report = {
    "schema": "wubu.public_showcase/1",
    "mode": env.get("SHOWCASE_MODE", "full"),
    "status": "pass" if not problems else "fail",
    "generated_unix": time.time(),
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "elapsed_total_s": float(env.get("SHOWCASE_ELAPSED_S", "0") or 0),
    "host": host_info(),
    "gpu_backend": gpu,
    "config": {
        "device_requested": env.get("SHOWCASE_DEVICE", "auto"),
        "scale": env.get("SHOWCASE_SCALE", "tiny"),
        "steps": int(env.get("SHOWCASE_STEPS", "0")),
        "batch": int(env.get("SHOWCASE_BATCH", "0")),
        "workers": int(env.get("SHOWCASE_WORKERS", "0")),
        "build_jobs": int(env.get("SHOWCASE_JOBS", "0")),
        "seed": int(env.get("SHOWCASE_SEED", "0")),
        "kv_tokens": int(env.get("SHOWCASE_KV_TOKENS", "0")),
        "kv_needles": int(env.get("SHOWCASE_KV_NEEDLES", "0")),
        "kv_topk": int(env.get("SHOWCASE_KV_TOPK", "0")),
        "build": env.get("SHOWCASE_BUILD", "1") == "1",
        "corpus_path": env.get("SHOWCASE_CORPUS_PATH", ""),
        "wubuos_binary": env.get("SHOWCASE_WUBUOS_BIN", "wubuos"),
    },
    "corpus": corpus,
    "compare": {
        "compute_matched": bool(p_params is not None and e_params is not None
                                and int(p_params) == int(e_params)),
        "params_poincare": p_params,
        "params_euclid": e_params,
        "poincare": arm_public(poincare),
        "euclid": arm_public(euclid),
        "bpc_delta_euclid_minus_poincare": delta,
        "winner": winner,
    },
    "kv": kv_block,
    "wubuos": {
        "smoke": smoke,
        "tool_turns": tool_turns,
    },
    "caveats": [
        "Small byte-level model trained for a short budget; the BPC gap between arms is small and can flip at low step counts.",
        "All numbers were produced on the host shown above; GPU throughput was not measured unless gpu_backend.backend reports a non-cpu device.",
        "KV bytes/token is an exact analytical footprint for the trained model config; the recall numbers come from deterministic high-entropy KV probe fixtures, not from a trained long-context checkpoint.",
        "wubuos tool turns exercise the standalone verify-and-evaluate tool path, not the language-model generation loop.",
        "Corpus slices are a deterministic head/tail split; no deduplication or train/val overlap scrub beyond the disjoint byte split is performed.",
    ],
    "checks": {
        "problems": problems,
    },
}

payload = json.loads(json.dumps(report))
payload.pop("seal", None)
canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
payload_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
report["seal"] = {
    "algorithm": "sha256",
    "scope": "canonical-json-without-seal",
    "payload_sha256": payload_sha,
}

# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
fmt = lambda v, p=6: ("%.*f" % (p, v)) if finite(v) else "n/a"


def markdown():
    lines = []
    add = lines.append
    add("# WuBu Public Show-and-Tell Report")
    add("")
    add("**Mode:** `%s` | **Status:** `%s` | **Runner wall time:** %s s"
        % (report["mode"], report["status"], fmt(report["elapsed_total_s"], 2)))
    add("")
    add("## Host")
    add("")
    add("| Field | Value |")
    add("|---|---|")
    add("| CPU | %s (%s logical CPUs) |" % (report["host"]["cpu_model"], report["host"]["logical_cpus"]))
    add("| Memory | %s GiB |" % report["host"]["memory_gib"])
    add("| Platform | %s |" % report["host"]["platform"])
    add("| Compiler | %s |" % report["host"]["compiler"])
    if gpu:
        add("| GPU backend | requested=%s -> backend=%s (%s) |"
            % (gpu["requested"], gpu["backend"], gpu["name"]))
    else:
        add("| GPU backend | %s |" % report["config"]["device_requested"])
    add("| Git | `%s` @ `%s` (dirty=%s) |"
        % (report["host"]["git_branch"], report["host"]["git_commit"][:12],
           str(report["host"]["git_dirty"]).lower()))
    add("")
    add("## Corpus")
    add("")
    add("| Field | Value |")
    add("|---|---|")
    add("| Source | %s |" % corpus["source"])
    add("| Corpus SHA-256 | `%s` |" % corpus["corpus_sha256"])
    add("| Train slice | %s bytes (`%s`) |"
        % (corpus["train_bytes"], corpus["train_sha256"]))
    add("| Held-out val slice | %s bytes (`%s`) |"
        % (corpus["val_bytes"], corpus["val_sha256"]))
    add("| Split | %s (disjoint=%s) |"
        % (corpus["split"], str(corpus["disjoint"]).lower()))
    add("")
    add("## Compute-Matched Poincaré vs Euclidean")
    add("")
    add("Both arms use the same architecture, steps, batch, workers and seed.")
    add("")
    add("| Metric | Poincaré | Euclidean (matched) |")
    add("|---|---:|---:|")
    pc = report["compare"]["poincare"]
    ec = report["compare"]["euclid"]
    add("| Exact parameters | %s | %s |" % (pc["params"], ec["params"]))
    add("| Steps | %s | %s |" % (pc["steps"], ec["steps"]))
    add("| Tokens seen | %s | %s |" % (pc["tokens_seen"], ec["tokens_seen"]))
    add("| Held-out val BPC | **%s** | **%s** |" % (fmt(pc["val_bpc"], 4), fmt(ec["val_bpc"], 4)))
    add("| Held-out val PPL | %s | %s |" % (fmt(pc["val_ppl"], 2), fmt(ec["val_ppl"], 2)))
    add("| Training best-val BPC | %s | %s |" % (fmt(pc["train_best_val_bpc"], 4), fmt(ec["train_best_val_bpc"], 4)))
    add("| max_bn2 (interior ball) | %s | %s |" % (fmt(pc["max_bn2"], 5), fmt(ec["max_bn2"], 5)))
    add("| Learned curvatures | %s | n/a |"
        % (", ".join("%.4f" % c for c in pc["curvatures"]) if pc["curvatures"] else "n/a"))
    add("| Train wall time | %s s | %s s |" % (fmt(pc["train_seconds"], 2), fmt(ec["train_seconds"], 2)))
    add("| Train tok/s | %s | %s |" % (fmt(pc["train_tok_per_sec"], 0), fmt(ec["train_tok_per_sec"], 0)))
    add("| Eval tok/s | %s | %s |" % (fmt(pc["eval_tok_per_sec"], 0), fmt(ec["eval_tok_per_sec"], 0)))
    add("| Checkpoint SHA-256 | `%s` | `%s` |"
        % (pc["checkpoint_sha256"], ec["checkpoint_sha256"]))
    add("")
    add("**Delta (Euclidean − Poincaré) held-out BPC:** `%s` → **%s**"
        % (fmt(delta, 6), winner))
    add("")
    add("## Exact KV Footprint + Recall")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    add("| Model exact KV bytes/token | **%s** |" % kv_bytes_per_token)
    add("| Formula | `%s` |" % kv_formula)
    if kvfs:
        add("| KVFS exact needle recall | %.4f (%d/%d needles) |"
            % (kvfs["needle_recall"], kvfs["topk_hits"], kvfs["needles"]))
        add("| KVFS probe | haystack=%d tok, pages=%d, disk_reads=%d, evict=%d, crc_ok=%s |"
            % (kvfs["haystack_tokens"], kvfs["pages"], kvfs["disk_reads"],
               kvfs["evictions"], str(kvfs["crc_ok"]).lower()))
    if gate is not None:
        m = gate["metrics"]
        add("| Two-regime evicted recall | %.4f |" % m["evicted_paged_recall"])
        add("| Two-regime resident recall | %.4f |" % m["resident_recall"])
        add("| Two-regime depth gap | %.2f pp |" % m["depth_gap_pp"])
        add("| Two-regime page-read ratio | %.5f (%.0f B read / %.0f B full KV) |"
            % (m["kv_bytes_ratio"], m["page_read_bytes"], m["full_kv_bytes"]))
        add("| Two-regime probe KV bytes/token | %s B/token |"
            % fmt(kv_block.get("probe_kv_bytes_per_token"), 1))
        add("| Two-regime max_bn2 / nan_inf | %.5f / %d |" % (m["max_bn2"], m["nan_inf"]))
    add("")
    add("## `wubuos` Live Tool Turns")
    add("")
    add("| # | Expression | Valid | Value | Error | RC |")
    add("|---:|---|---|---:|---|---:|")
    for turn in tool_turns:
        expr_md = turn["expr"].replace("|", "\\|")
        add("| %d | `%s` | %s | %s | %s | %d |"
            % (turn["index"], expr_md, str(turn["valid"]).lower(),
               turn["value"] if turn["value"] is not None else "—",
               turn["error"] or "—", turn["rc"]))
    add("")
    if smoke:
        add("Runtime smoke: `ok=%s`, `failures=%s`, `syscalls=%s`, `workers=%s`, "
            "`result_digest=%s`"
            % (str(smoke.get("ok")).lower(), smoke.get("failures"),
               smoke.get("syscalls"), smoke.get("workers"), smoke.get("result_digest")))
        add("")
    add("## Honest Caveats")
    add("")
    for caveat in report["caveats"]:
        add("- " + caveat)
    add("")
    add("## Reproduction")
    add("")
    add("```bash")
    add("./scripts/wubu_public_showcase.sh %s"
        % ("--quick" if report["mode"] == "quick" else "--full"))
    add("```")
    add("")
    add("All artifacts are written to the directory passed via `--out` "
        "(default: `showcase/`).")
    add("")
    add("## Seal")
    add("")
    add("- `payload_sha256`: `%s`" % payload_sha)
    add("- Full machine-readable metrics: `report.json`")
    add("- Integrity sidecar: `report.sha256`")
    add("")
    return "\n".join(lines)

with open(os.path.join(work, "report.json"), "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, sort_keys=True)
    handle.write("\n")
with open(os.path.join(work, "report.md"), "w", encoding="utf-8") as handle:
    handle.write(markdown())

with open(os.path.join(work, "report.sha256"), "w", encoding="utf-8") as handle:
    handle.write("%s  report.json\n" % sha256_file(os.path.join(work, "report.json")))
    handle.write("%s  report.md\n" % sha256_file(os.path.join(work, "report.md")))

if problems:
    print("ERROR: showcase checks failed:", file=sys.stderr)
    for problem in problems:
        print("  - " + problem, file=sys.stderr)
    sys.exit(1)

print("showcase report sealed: payload_sha256=%s" % payload_sha)
PYREPORT

if [ "$REPORT_RC" -ne 0 ]; then
  die "showcase report checks failed (see above)"
fi

# ---------------------------------------------------------------------------
# Atomic install into --out (never write directly to the final output path).
# ---------------------------------------------------------------------------
mkdir -p "$OUT_DIR"
install_atomic() {
  local src="$1"
  local dst="$2"
  local tmp="$dst.tmp.$$"
  cp "$src" "$tmp"
  mv -f "$tmp" "$dst"
}
install_atomic "$WORK/report.json" "$OUT_DIR/report.json"
install_atomic "$WORK/report.md" "$OUT_DIR/report.md"
install_atomic "$WORK/report.sha256" "$OUT_DIR/report.sha256"

JSON_SHA="$(sha256sum "$OUT_DIR/report.json" | awk '{print $1}')"
MD_SHA="$(sha256sum "$OUT_DIR/report.md" | awk '{print $1}')"

echo
echo "=== WuBu Public Show-and-Tell: PASS ==="
echo "  report:  $OUT_DIR/report.md"
echo "  json:    $OUT_DIR/report.json"
echo "  sha256:  $OUT_DIR/report.sha256"
echo "  seal:    json=$JSON_SHA md=$MD_SHA"
if [ "$JSON_STDOUT" = "1" ]; then
  cat "$OUT_DIR/report.json"
fi