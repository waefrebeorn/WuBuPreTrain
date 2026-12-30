#!/usr/bin/env bash
# wubu_nest_bench.sh -- Full universal-merge experiment for the RTX 5050 host.
#
# Runs the real pair experiment (default: Hermes C-code base model + mine.wubu):
#   1. nest donor shells into the receiver by geodesic-CKA matching and R o T
#      transition (python3 scripts/wubu_universal_merge.py);
#   2. per-domain held-out BPC for receiver, donor and nested checkpoint;
#   3. token-matched control: fine-tune receiver and nested checkpoint for the
#      same tokens/seed on the training text, then re-evaluate per-domain BPC;
#   4. efficiency Pareto measurement via scripts/wubu_efficiency_pareto.py.
#
# Usage:
#   scripts/wubu_nest_bench.sh [--steps N] [--batch B]
#                              [--gpu-device D] [--outdir DIR] [--merge-only]
#
# Anchors are always training text; validation text is never used as anchors.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${WUBU_BIN:-$ROOT/wubu_fast}"
RECEIVER="${RECEIVER:-/home/box/wubu_swarm_ctl/live/hermes/wubu_gpu_base50k.wubu}"
DONOR="${DONOR:-/home/box/wubu_swarm_ctl/live/hermes/mine.wubu}"
ANCHORS="${ANCHORS:-/home/box/wubu_swarm_ctl/live/hermes/wubu_train.txt}"
VAL1="${VAL1:-/home/box/wubu_swarm_ctl/live/hermes/wubu_val.txt}"
VAL2="${VAL2:-/workspace/wubu-live/data/wubu_val.txt}"
VAL3="${VAL3:-/workspace/wubu-live/data/val_fineweb_edu.txt}"
OUTDIR="${OUTDIR:-$ROOT/checkpoints/nest_bench}"
STEPS=200
BATCH=16
GPU_DEVICE=0
MERGE_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --gpu-device) GPU_DEVICE="$2"; shift 2 ;;
    --outdir) OUTDIR="$2"; shift 2 ;;
    --merge-only) MERGE_ONLY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUTDIR"
for f in "$RECEIVER" "$DONOR" "$ANCHORS" "$VAL1"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing required file: $f" >&2
    echo "This bench targets the RTX 5050 host (WuBuHermes) where the real pair lives." >&2
    exit 2
  fi
done
if [ ! -x "$BIN" ]; then
  echo "ERROR: wubu_fast binary not found at $BIN (build with: make wubu-fast)" >&2
  exit 2
fi

GPU_FLAGS=()
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_FLAGS=(--gpu-backend cuda --gpu-device "$GPU_DEVICE")
  echo "[bench] CUDA: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
else
  echo "[bench] WARN: no NVIDIA GPU detected; training stages run on CPU" >&2
fi

VAL_ARGS=()
DOMAINS=()
for v in "$VAL1" "$VAL2" "$VAL3"; do
  if [ -f "$v" ]; then
    VAL_ARGS+=(--val "$v")
    DOMAINS+=("$v")
  fi
done

echo "[bench] ===== stage 1: nest merge (anchors=$ANCHORS) ====="
python3 "$ROOT/scripts/wubu_universal_merge.py" \
  --receiver "$RECEIVER" \
  --donor "$DONOR" \
  --anchors "$ANCHORS" \
  ${VAL_ARGS[@]+"${VAL_ARGS[@]}"} \
  --out "$OUTDIR/merged.wubu" \
  --json-out "$OUTDIR/merge_report.json" \
  --wubu-bin "$BIN"

if [ "$MERGE_ONLY" -eq 1 ]; then
  echo "[bench] merge-only mode complete. Report: $OUTDIR/merge_report.json"
  exit 0
fi

echo "[bench] ===== stage 2: token-matched control (steps=$STEPS batch=$BATCH) ====="
"$BIN" --load "$RECEIVER" --train "$ANCHORS" --val "$VAL1" \
  --steps "$STEPS" --batch "$BATCH" --seed 1 --save-opt \
  --save "$OUTDIR/control_trained.wubu" \
  ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} \
  | tee "$OUTDIR/control_train.log" | tail -n 5

"$BIN" --load "$OUTDIR/merged.wubu" --train "$ANCHORS" --val "$VAL1" \
  --steps "$STEPS" --batch "$BATCH" --seed 1 --save-opt \
  --save "$OUTDIR/merged_trained.wubu" \
  ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} \
  | tee "$OUTDIR/merged_train.log" | tail -n 5

echo "[bench] ===== stage 3: per-domain BPC (matched tokens) ====="
for ckpt in "$RECEIVER" "$OUTDIR/control_trained.wubu" "$OUTDIR/merged_trained.wubu"; do
  [ -f "$ckpt" ] || continue
  for v in ${DOMAINS[@]+"${DOMAINS[@]}"}; do
    "$BIN" --eval "$ckpt" --val "$v" | grep -E "OVERALL val" \
      | sed "s|^|[$(basename "$ckpt")][$(basename "$v")] |"
  done
done

echo "[bench] ===== stage 4: efficiency Pareto ====="
if [ -f "$ROOT/scripts/wubu_efficiency_pareto.py" ]; then
  for ckpt in "$OUTDIR/control_trained.wubu" "$OUTDIR/merged_trained.wubu"; do
    [ -f "$ckpt" ] || continue
    python3 "$ROOT/scripts/wubu_efficiency_pareto.py" measure \
      --checkpoint "$ckpt" --wubu "$BIN" --val "$VAL1" --seed 1 \
      --tokens "$((STEPS * BATCH * 64))" --json-out "$ckpt.pareto.json" || true
  done
  if [ -f "$OUTDIR/control_trained.wubu.pareto.json" ] && \
     [ -f "$OUTDIR/merged_trained.wubu.pareto.json" ]; then
    python3 "$ROOT/scripts/wubu_efficiency_pareto.py" compare \
      --baseline "$OUTDIR/control_trained.wubu.pareto.json" \
      --candidate "$OUTDIR/merged_trained.wubu.pareto.json" || true
  fi
else
  echo "[bench] scripts/wubu_efficiency_pareto.py not present; skipping Pareto compare"
fi

echo "[bench] done. Artifacts in $OUTDIR"
