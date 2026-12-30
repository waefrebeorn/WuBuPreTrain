#!/usr/bin/env bash
# WuBu GPU Full Send remote bootstrap.
#
# Runs inside an ephemeral free-GPU node (ModelScope AMD 192G, Radeon Cloud 48G,
# Kaggle Dual T4 30G, ModelScope NVIDIA A10 24G, or Colab T4 15G).
#
#  1. Auto-detects hipcc (ROCm), nvcc (CUDA), and AVX-512/AVX2 CPU capability.
#  2. Compiles wubu_fast (plus a GPU backend target when the repo provides one).
#  3. Runs a tiny training sanity check.
#  4. Streams HF Parquet training from research/hf_parquet_mega_2000.json.
#
# Every knob comes from CLI flags or environment variables; nothing is baked in.
set -euo pipefail

ROOT_DIR="${WUBU_BUNDLE_ROOT:-}"
if [ -z "$ROOT_DIR" ]; then
  ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$ROOT_DIR"

STEPS="${WUBU_STEPS:-500}"
LR_HORIZON="${WUBU_LR_HORIZON:-0}"
BATCH="${WUBU_BATCH:-16}"
WORKERS="${WUBU_WORKERS:-4}"
SCALE="${WUBU_SCALE:-base}"
STAGE="${WUBU_MEGA_STAGE:-stage1_base_pretrain}"
TIER="${WUBU_MEGA_TIER:-}"
LIMIT="${WUBU_MEGA_LIMIT:-0}"
MAX_BYTES="${WUBU_MAX_BYTES:-0}"
MAX_SECONDS="${WUBU_MAX_SECONDS:-0}"
SAVE="${WUBU_SAVE:-checkpoints/wubu_remote.wubu}"
RESUME="${WUBU_RESUME:-}"
SEED="${WUBU_SEED:-42}"
SANITY_STEPS="${WUBU_SANITY_STEPS:-10}"
STREAM_RETRIES="${WUBU_STREAM_RETRIES:-3}"
JOBS="${WUBU_MAKE_JOBS:-$(nproc 2>/dev/null || echo 2)}"
DEADLINE="${WUBU_SESSION_DEADLINE_EPOCH:-0}"
SAFETY_MARGIN="${WUBU_SESSION_SAFETY_MARGIN_SEC:-180}"
LOG_DIR="${WUBU_LOG_DIR:-checkpoints}"
STOP_FILE="${WUBU_STOP_FILE:-}"
SHARED_DIR="${WUBU_SHARED_CHECKPOINT_DIR:-}"
CLUSTER_TRANSPORT="${WUBU_CLUSTER_TRANSPORT:-}"
CLUSTER_NODE_ID="${WUBU_CLUSTER_NODE_ID:-}"
CLUSTER_SHARD="${WUBU_CLUSTER_SHARD:-}"

usage() {
  cat <<'USAGE'
Usage: remote_bootstrap.sh [options]

Options:
  --steps N          Training steps for this session (default: 500)
  --lr-horizon N     Fixed LR schedule horizon across resumes (0 = use steps)
  --batch N          Batch size (default: 16)
  --workers N        Data workers (default: 4)
  --scale NAME       WuBu scale preset (default: base)
  --stage NAME       Mega-catalog curriculum stage (default: stage1_base_pretrain)
  --tier S|A|B       Mega-catalog quality tier filter
  --limit N          Cap mega-catalog datasets in the slice (0 = all)
  --max-bytes N      Byte budget for the Parquet stream (0 = unlimited)
  --max-seconds N    Wall-clock cap for training (0 = unlimited)
  --session-deadline-epoch N
                     Unix epoch deadline: stop and save before it
  --resume PATH      Resume from this .wubu checkpoint
  --save PATH        Save/overwrite this .wubu checkpoint
  --seed N           Stream seed (default: 42)
  --sanity-steps N   Sanity-check training steps (default: 10)
  --stream-retries N Retry the stream+train pipeline N times on failure (default: 3)
  --no-sanity        Skip the quick sanity check
  -h, --help         Show this help
USAGE
}

SANITY_STEPS_DEFAULT="$SANITY_STEPS"
while [ $# -gt 0 ]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    --lr-horizon) LR_HORIZON="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --scale) SCALE="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --max-bytes) MAX_BYTES="$2"; shift 2 ;;
    --max-seconds) MAX_SECONDS="$2"; shift 2 ;;
    --session-deadline-epoch) DEADLINE="$2"; shift 2 ;;
    --resume) RESUME="$2"; shift 2 ;;
    --save) SAVE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --sanity-steps) SANITY_STEPS="$2"; shift 2 ;;
    --stream-retries) STREAM_RETRIES="$2"; shift 2 ;;
    --no-sanity) SANITY_STEPS="0"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR" "$(dirname "$SAVE")"

# --- 1. Backend and CPU capability detection ---------------------------------
BACKEND="cpu"
GPU_REQUESTED="${WUBU_GPU_BACKEND:-auto}"
GPU_NVIDIA=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  GPU_NVIDIA=1
fi
if [ "$GPU_REQUESTED" = "cuda" ]; then
  if [ "$GPU_NVIDIA" != "1" ] || ! command -v nvcc >/dev/null 2>&1; then
    echo "[bootstrap] ERROR: WUBU_GPU_BACKEND=cuda requested but no NVIDIA GPU/nvcc is present" >&2
    exit 1
  fi
  BACKEND="cuda"
elif [ "$GPU_REQUESTED" = "rocm" ] || [ "$GPU_REQUESTED" = "hip" ]; then
  if ! command -v hipcc >/dev/null 2>&1; then
    echo "[bootstrap] ERROR: WUBU_GPU_BACKEND=$GPU_REQUESTED requested but hipcc is not present" >&2
    exit 1
  fi
  echo "[bootstrap] ERROR: WUBU_GPU_BACKEND=$GPU_REQUESTED requested but this tree has no ROCm device trainer" >&2
  exit 1
elif [ "$GPU_NVIDIA" = "1" ] && command -v nvcc >/dev/null 2>&1; then
  BACKEND="cuda"
fi
if [ "$GPU_REQUESTED" = "cpu" ]; then
  BACKEND="cpu"
fi
CPU_FEATURES="unknown"
if [ -r /proc/cpuinfo ]; then
  if grep -qm1 -E 'avx512f' /proc/cpuinfo; then
    CPU_FEATURES="avx512"
  elif grep -qm1 -E 'avx2' /proc/cpuinfo; then
    CPU_FEATURES="avx2"
  else
    CPU_FEATURES="scalar"
  fi
fi
echo "[bootstrap] backend=$BACKEND cpu=$CPU_FEATURES jobs=$JOBS"

# --- 2. Compile ---------------------------------------------------------------
make -j"$JOBS" wubu-fast
GPU_TARGET=""
for target in wubu_gpu wubu_cuda wubu_rocm; do
  if make -n "$target" >/dev/null 2>&1; then
    GPU_TARGET="$target"
    break
  fi
done
if [ -n "$GPU_TARGET" ] && [ "$BACKEND" != "cpu" ]; then
  echo "[bootstrap] building GPU backend target: $GPU_TARGET"
  make -j"$JOBS" "$GPU_TARGET"
else
  echo "[bootstrap] no GPU kernel target in Makefile; wubu_fast runs on the node CPU (march=native)"
fi

# --- 3. Sanity check ----------------------------------------------------------
if [ "$SANITY_STEPS" -gt 0 ] 2>/dev/null; then
  SANITY_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wubu_sanity.XXXXXX")"
  cleanup_sanity() { rm -rf "$SANITY_DIR"; }
  trap cleanup_sanity EXIT
  python3 - "$SANITY_DIR/corpus.txt" <<'PYEOF'
import sys
text = "WuBu hyperbolic geometry nested ball pretraining sanity corpus. " * 200
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    handle.write(text)
PYEOF
  ./wubu_fast --train "$SANITY_DIR/corpus.txt" --val "$SANITY_DIR/corpus.txt" \
    --scale tiny --steps "$SANITY_STEPS" --batch 4 --workers 2 --seed "$SEED" \
    --gpu-backend "$BACKEND" \
    --save "$SANITY_DIR/sanity.wubu" >"$SANITY_DIR/sanity.log" 2>&1
  if ! grep -qE 'tok/s|BPC|val_bpc' "$SANITY_DIR/sanity.log"; then
    echo "[bootstrap] sanity check produced no training telemetry" >&2
    tail -n 20 "$SANITY_DIR/sanity.log" >&2
    exit 1
  fi
  if [ "$BACKEND" != "cpu" ]; then
    if ! grep -q "\[WuBu GPU\].*backend=$BACKEND" "$SANITY_DIR/sanity.log"; then
      echo "[bootstrap] ERROR: requested --gpu-backend $BACKEND but the binary did not select it" >&2
      tail -n 20 "$SANITY_DIR/sanity.log" >&2
      exit 1
    fi
    if ! grep -q "\[WuBu GPU TRAIN\] backend=$BACKEND on_device=yes" "$SANITY_DIR/sanity.log"; then
      echo "[bootstrap] ERROR: requested --gpu-backend $BACKEND but device training did not run" >&2
      tail -n 20 "$SANITY_DIR/sanity.log" >&2
      exit 1
    fi
  fi
  echo "[bootstrap] sanity check passed (${SANITY_STEPS} steps, backend=$BACKEND)"
  rm -rf "$SANITY_DIR"
  trap - EXIT
fi

# --- 4. Session deadline budget ----------------------------------------------
if [ "$DEADLINE" -gt 0 ] 2>/dev/null; then
  BUDGET_SECONDS="$(python3 - "$DEADLINE" "$SAFETY_MARGIN" <<'PYEOF'
import sys, time
deadline, margin = float(sys.argv[1]), float(sys.argv[2])
remaining = max(0, int(deadline - time.time() - margin))
print(remaining)
PYEOF
)"
  if [ "$BUDGET_SECONDS" -le 0 ]; then
    echo "[bootstrap] session deadline reached; not starting training" >&2
    exit 0
  fi
  if [ "$MAX_SECONDS" -le 0 ] 2>/dev/null || [ "$BUDGET_SECONDS" -lt "$MAX_SECONDS" ]; then
    MAX_SECONDS="$BUDGET_SECONDS"
  fi
  echo "[bootstrap] session deadline budget: ${MAX_SECONDS}s"
fi

if [ -n "$RESUME" ] && [ "$SAVE" = "checkpoints/wubu_remote.wubu" ]; then
  SAVE="$RESUME"
fi
# Default to resuming the live checkpoint on the tree when the orchestrator did
# not hand us an explicit path, so a restart never throws away trained steps.
if [ -z "$RESUME" ] && [ -f "checkpoints/wubu.wubu" ]; then
  RESUME="checkpoints/wubu.wubu"
  if [ "$SAVE" = "checkpoints/wubu_remote.wubu" ]; then
    SAVE="$RESUME"
  fi
  echo "[bootstrap] resuming from checkpoint in tree: $RESUME"
fi
RESUME_ARGS=()
if [ -n "$RESUME" ]; then
  if [ -f "$RESUME" ]; then
    RESUME_ARGS=(--resume "$RESUME")
    echo "[bootstrap] resuming from $RESUME"
  else
    echo "[bootstrap] resume path $RESUME not found; starting a fresh checkpoint"
  fi
fi

# --- 5. Stream HF Parquet training -------------------------------------------
TRAIN_LOG="$LOG_DIR/wubu_remote_train.log"
MEGA_ARGS=(--mega-catalog research/hf_parquet_mega_2000.json --mega-stage "$STAGE")
if [ -n "$TIER" ]; then
  MEGA_ARGS+=(--mega-tier "$TIER")
fi
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
  MEGA_ARGS+=(--mega-limit "$LIMIT")
fi
if [ "$MAX_BYTES" -gt 0 ] 2>/dev/null; then
  MEGA_ARGS+=(--max-bytes "$MAX_BYTES")
fi
MAX_SECONDS_ARGS=()
if [ "$MAX_SECONDS" -gt 0 ] 2>/dev/null; then
  MAX_SECONDS_ARGS=(--max-seconds "$MAX_SECONDS")
fi

echo "[bootstrap] training: steps=$STEPS batch=$BATCH workers=$WORKERS scale=$SCALE stage=$STAGE save=$SAVE"
if [ -z "$STOP_FILE" ]; then
  STOP_FILE="$LOG_DIR/STOP"
fi
ATTEMPT=0
TRAIN_RC=1
TRAIN_PID=""
WATCH_PID=""
MIRROR_PID=""
CLUSTER_PID=""
GPU_UTIL_LOG="$LOG_DIR/gpu_util.txt"
: >"$GPU_UTIL_LOG"

# Forward SIGTERM/SIGINT to the training pipeline so wubu_fast drains and
# atomically saves the checkpoint instead of dying mid-write.
forward_stop() {
  if [ -n "$TRAIN_PID" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
    kill -TERM -"$TRAIN_PID" 2>/dev/null || pkill -TERM -P "$TRAIN_PID" 2>/dev/null || true
    wait "$TRAIN_PID" 2>/dev/null || true
  fi
}
on_signal() {
  echo "[bootstrap] signal received; asking trainer to save and exit" >&2
  forward_stop
  exit 143
}
trap on_signal TERM INT

# Measure GPU utilization off the training path (5 s cadence, background).
if command -v nvidia-smi >/dev/null 2>&1; then
  (
    while true; do
      nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | awk 'NF {s+=$1; n+=1; if (n>0) printf "%.1f\n", s/n}' >>"$GPU_UTIL_LOG" 2>/dev/null || true
      sleep 5
    done
  ) &
  WATCH_PID="$!"
fi

# Optional autonomous node runtime: heartbeat, fenced coordinator election and
# round merging continue even if the launching host disappears.
if [ -n "$CLUSTER_TRANSPORT" ] && [ -n "$CLUSTER_NODE_ID" ]; then
  python3 tools/gpu_cluster/node_runtime.py run \
    --transport "$CLUSTER_TRANSPORT" \
    --node-id "$CLUSTER_NODE_ID" \
    --provider "${WUBU_PROVIDER_KEY:-}" \
    --shard "${CLUSTER_SHARD:-$WUBU_SHARD_ID}" \
    --deadline-epoch "${DEADLINE:-0}" >>"$TRAIN_LOG" 2>&1 &
  CLUSTER_PID="$!"
fi

while [ "$ATTEMPT" -lt "$STREAM_RETRIES" ] 2>/dev/null || [ "$ATTEMPT" -eq 0 ]; do
  if [ -f "$STOP_FILE" ]; then
    echo "[bootstrap] stop file present before attempt $ATTEMPT; refusing to start" >&2
    break
  fi
  ATTEMPT=$((ATTEMPT + 1))
  set +e
  ( python3 scripts/stream_parquet.py "${MEGA_ARGS[@]}" --seed "$SEED" 2>>"$TRAIN_LOG" \
      | ./wubu_fast --stream-stdin ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
          --save "$SAVE" --save-opt \
          --steps "$STEPS" --lr-horizon "$LR_HORIZON" \
          --batch "$BATCH" --workers "$WORKERS" --scale "$SCALE" \
          --gpu-backend "$BACKEND" \
          ${MAX_SECONDS_ARGS[@]+"${MAX_SECONDS_ARGS[@]}"} >>"$TRAIN_LOG" 2>&1 ) &
  TRAIN_PID="$!"

  # Stop-file watcher: when the supervisor writes STOP, ask the trainer to
  # drain and save immediately instead of waiting for the session deadline.
  (
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
      if [ -f "$STOP_FILE" ]; then
        kill -TERM -"$TRAIN_PID" 2>/dev/null || pkill -TERM -P "$TRAIN_PID" 2>/dev/null || true
        exit 0
      fi
      sleep 2
    done
  ) &
  STOP_WATCH_PID="$!"

  # Off-critical-path upload: mirror the atomically renamed checkpoint into the
  # shared directory while training keeps running on the GPU node.
  if [ -n "$SHARED_DIR" ]; then
    mkdir -p "$SHARED_DIR"
    (
      last_sig=""
      while kill -0 "$TRAIN_PID" 2>/dev/null; do
        if [ -f "$SAVE" ]; then
          sig="$(stat -c '%s:%Y' "$SAVE" 2>/dev/null || true)"
          if [ -n "$sig" ] && [ "$sig" != "$last_sig" ]; then
            last_sig="$sig"
            tmp="$SHARED_DIR/.$(basename "$SAVE").tmp.$$"
            if cp "$SAVE" "$tmp" 2>/dev/null; then
              sync "$tmp" 2>/dev/null || true
              mv -f "$tmp" "$SHARED_DIR/$(basename "$SAVE")" 2>/dev/null || rm -f "$tmp"
            fi
          fi
        fi
        sleep 2
      done
    ) &
    MIRROR_PID="$!"
  fi

  wait "$TRAIN_PID"
  TRAIN_RC="$?"
  kill "$STOP_WATCH_PID" 2>/dev/null || true
  if [ -n "$MIRROR_PID" ]; then
    kill "$MIRROR_PID" 2>/dev/null || true
  fi
  set -e
  TRAIN_PID=""
  if [ "$TRAIN_RC" -eq 0 ]; then
    break
  fi
  if [ -f "$STOP_FILE" ]; then
    echo "[bootstrap] stop file present; not retrying" >&2
    break
  fi
  if [ "$ATTEMPT" -ge "$STREAM_RETRIES" ] 2>/dev/null; then
    echo "[bootstrap] training failed after $ATTEMPT attempt(s) (rc=$TRAIN_RC)" >&2
    break
  fi
  RETRY_WAIT=$((ATTEMPT * 10))
  echo "[bootstrap] training attempt $ATTEMPT failed (rc=$TRAIN_RC); retrying in ${RETRY_WAIT}s"
  sleep "$RETRY_WAIT"
done

if [ -n "$CLUSTER_PID" ]; then
  kill "$CLUSTER_PID" 2>/dev/null || true
fi

GPU_UTIL="$(awk 'NF {s+=$1; n+=1} END {if (n>0) printf "%.2f", s/n; else printf "0"}' "$GPU_UTIL_LOG" 2>/dev/null || echo 0)"
CHECKPOINT_SHA=""
if [ -f "$SAVE" ]; then
  CHECKPOINT_SHA="$(sha256sum "$SAVE" 2>/dev/null | awk '{print $1}')"
fi

# Fail closed if a GPU backend was selected but the training run silently
# fell back to CPU: the live cluster must train on the device.
if [ "$TRAIN_RC" -eq 0 ] && [ "$BACKEND" != "cpu" ]; then
  if ! grep -q "\[WuBu GPU TRAIN\] backend=$BACKEND on_device=yes" "$TRAIN_LOG"; then
    echo "[bootstrap] ERROR: requested --gpu-backend $BACKEND but training did not run on device" >&2
    tail -n 20 "$TRAIN_LOG" >&2
    exit 1
  fi
fi

python3 - "$SAVE" "$BACKEND" "$CPU_FEATURES" "$STEPS" "$STAGE" "$TRAIN_RC" "$ATTEMPT" \
  "$TRAIN_LOG" "$GPU_UTIL" "$CHECKPOINT_SHA" "$CLUSTER_SHARD" "$SEED" "$GPU_REQUESTED" <<'PYEOF' >"$LOG_DIR/bootstrap_result.json"
import json, os, re, sys, time
save, backend, cpu_features, steps, stage = sys.argv[1:6]
train_rc, attempts = int(sys.argv[6]), int(sys.argv[7])
train_log, gpu_util, checkpoint_sha, shard, seed, requested_backend = sys.argv[8:14]
try:
    size = os.path.getsize(save)
except OSError:
    size = 0
step = 0
tokens = 0
tps = 0.0
try:
    with open(train_log, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = re.search(r"\[WuBu\] Done! steps=(\d+) tokens=(\d+) time=[0-9.]+s \(([0-9.]+) tok/s\)", line)
            if match:
                step, tokens, tps = int(match.group(1)), int(match.group(2)), float(match.group(3))
except OSError:
    pass
sitrep = {
    "schema": "wubu.gpu_full_send.sitrep",
    "step": step,
    "tokens_seen": tokens,
    "tokens_per_second": tps,
    "gpu_utilization": float(gpu_util or 0.0),
    "optimizer_state": True,
    "rng_state": int(seed),
    "data_offsets": {shard or "shard-0": tokens},
    "checkpoint_sha256": checkpoint_sha,
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
try:
    with open(os.path.join(os.path.dirname(train_log), "sitrep.json"), "w", encoding="utf-8") as handle:
        json.dump(sitrep, handle, indent=2, sort_keys=True)
        handle.write("\n")
except OSError:
    pass
print(json.dumps({
    "schema": "wubu.gpu_full_send.bootstrap_result",
    "checkpoint": save,
    "checkpoint_bytes": size,
    "checkpoint_sha256": checkpoint_sha,
    "backend": backend,
    "requested_backend": requested_backend,
    "cpu_features": cpu_features,
    "steps": int(steps),
    "stage": stage,
    "returncode": train_rc,
    "attempts": attempts,
    "step": step,
    "tokens_seen": tokens,
    "tokens_per_second": tps,
    "gpu_utilization": float(gpu_util or 0.0),
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}, indent=2, sort_keys=True))
PYEOF
echo "[bootstrap] done; checkpoint=$SAVE log=$TRAIN_LOG"
exit "$TRAIN_RC"
