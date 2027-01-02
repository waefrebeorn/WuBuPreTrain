#!/usr/bin/env bash
# wubu_cuda_probe.sh -- self-contained CUDA training probe (T4-class GPU).
#
# Builds only the pieces needed for the device trainer (never the full
# `wubu-fast` graph at -O3, which exceeds the Colab 2-vCPU build budget) and
# checks:
#   1. primitive kernel parity + dispatch step + bench really run on CUDA
#   2. the full WuBu default model training step runs on device (weights,
#      gradients, AdamW moments and activations resident on the GPU)
#   3. the CUDA loss / parameters match the CPU trainer
#   4. a CUDA-written checkpoint reloads on the CPU path
#   5. CUDA training beats CPU tokens/s
#   6. a small model with the live checkpoint feature set (Muon + GeGLU +
#      top-k FFN + logit softcap + z-loss + ball attention window + DeltaNet-2
#      memory) trains on device and matches a CPU reference step
#   7. the exact live Hermes checkpoint geometry (d128 4L 16H ff256 ctx128,
#      attn_window 16, delta_mem 1, GeGLU, Muon, z_loss 1e-4, softcap 30)
#      trains on device and matches a CPU reference step
#
# Exits 0 and prints CUDA_PROBE PASS only if every gate holds; otherwise prints
# CUDA_PROBE FAIL and exits non-zero.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

fail() {
  echo "[cuda-probe] ERROR: $*" >&2
  echo "CUDA_PROBE FAIL"
  exit 1
}

python3 tests/test_cuda_scratch_layout.py || fail "CUDA scratch layout mismatch"

if ! command -v nvcc >/dev/null 2>&1; then
  fail "nvcc not found"
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  fail "no NVIDIA GPU device visible"
fi

JOBS="${WUBU_PROBE_JOBS:-$(nproc 2>/dev/null || echo 2)}"
if [ "$JOBS" -gt 4 ]; then JOBS=4; fi
SCALE="${WUBU_PROBE_SCALE:-1}"
STEPS="${WUBU_PROBE_STEPS:-3}"

# Real-checkpoint throughput gate.  A normal CUDA_PROBE PASS must exercise and
# enforce the real-checkpoint benchmark; set WUBU_PROBE_ALLOW_NO_CKPT=1 to
# record an explicit operator skip when no checkpoint is available.
CKPT="${WUBU_PROBE_CKPT:-}"
if [ -z "$CKPT" ] && [ -f "$ROOT_DIR/peers/grokbot/wubu.wubu" ]; then
  CKPT="$ROOT_DIR/peers/grokbot/wubu.wubu"
fi
SKIP_REAL_CKPT=0
if [ -z "$CKPT" ]; then
  if [ "${WUBU_PROBE_ALLOW_NO_CKPT:-0}" = "1" ]; then
    SKIP_REAL_CKPT=1
    echo "[cuda-probe] real-ckpt SKIPPED (WUBU_PROBE_ALLOW_NO_CKPT=1)"
  else
    fail "WUBU_PROBE_CKPT is unset and no default checkpoint is present; set WUBU_PROBE_CKPT=<path> or WUBU_PROBE_ALLOW_NO_CKPT=1 to skip the throughput gate explicitly"
  fi
fi
BASELINE_TOK_S="${WUBU_PROBE_BASELINE_TOK_S:-586.7}"
MIN_SPEEDUP="${WUBU_PROBE_MIN_SPEEDUP:-20}"
if [ -z "${WUBU_PROBE_MIN_TOK_S:-}" ]; then
  MIN_TOK_S="$(python3 -c "print(f'{float(${BASELINE_TOK_S}) * float(${MIN_SPEEDUP}):.1f}')")"
else
  MIN_TOK_S="$WUBU_PROBE_MIN_TOK_S"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubu_cuda_probe.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

echo "[cuda-probe] nvcc=$(command -v nvcc) jobs=$JOBS scale=$SCALE steps=$STEPS"
echo "[cuda-probe] throughput gate: baseline=${BASELINE_TOK_S} tok/s x${MIN_SPEEDUP} -> min=${MIN_TOK_S} tok/s ckpt=${CKPT:-<none>}"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null \
  | sed 's/^/[cuda-probe] gpu: /'

# --- 1. Standalone backend parity + dispatch step on CUDA --------------------
echo "[cuda-probe] building kernel parity harness (CUDA)"
if ! ./scripts/build_wubu_gpu.sh --mode cuda >"$WORK/kernels.log" 2>&1; then
  tail -n 40 "$WORK/kernels.log" >&2
  fail "kernel parity harness failed"
fi
grep -E '^\[(parity|bench|dispatch-step)\]' "$WORK/kernels.log"
grep -q '^\[parity\] backend=cuda' "$WORK/kernels.log" \
  || fail "parity suite did not run on CUDA"
grep -q '^\[bench\] backend=cuda' "$WORK/kernels.log" \
  || fail "bench did not run on CUDA"
grep -q '^\[dispatch-step\] backend=cuda' "$WORK/kernels.log" \
  || fail "dispatch step did not run on CUDA"

# --- 2. Fast model-level CUDA probe -----------------------------------------
SRCS=(
  src/wubu_model.c
  src/wubu_space.c
  src/wubu_ball_attn.c
  src/wubu_opt.c
  src/wubu_kernels.c
  src/wubu_hive.c
  src/wubu_plato_key.c
  src/wubu_mp2s.c
  src/wubu_mp2s_host.c
  src/wubu_lorentz_host.c
  src/wubu_ball_ssm.c
  src/wubu_sphere_layers.c
  src/wubu_loxorel.c
  src/wubu_huginn.c
  src/wubu_llb.c
  src/wubu_fastpath.c
  src/wubu_byte_patch.c
  src/wubu_tiling.c
  src/wubu_vision.c
  src/wubu_riemann_opt.c
  src/wubu_register.c
  src/wubu_fastgemm.c
  src/wubu_ball_linsep.c
  src/wubu_ball_moe.c
  src/wubu_physics_scale_util.c
  src/wubu_physics_scale_layout.c
  src/wubu_physics_scale_snapshot.c
  src/wubu_physics_scale_gradmax.c
  src/wubu_physics_scale_calib.c
  src/wubu_physics_scale_probe.c
  src/wubu_physics_scale_grow.c
  src/wubu_physics_scale_shrink.c
  src/wubu_physics_scale_eval.c
  src/wubu_physics_scale_telemetry.c
  src/wubu_physics_scale_config.c
  src/wubu_physics_scale_decide.c
  src/wubu_physics_scale_family.c
  src/wubu_physics_scale_lora.c
  src/wubu_bitball.c
  src/wubu_json_util.c
  src/wubu_codec.c
  src/wubu_omni.c
  src/wubu_omni_unify.c
  src/wubu_gpu_train_loop.c
)
# Pull in the implementation of every wubu header the listed sources include, so
# new modules wired into the model link here without editing this list.
while :; do
  added=0
  for s in "${SRCS[@]}"; do
    for h in $(grep -ho '#include "wubu_[a-z0-9_]*\.h"' "$s" | sed 's/.*"\(.*\)\.h"/\1/'); do
      c="src/$h.c"
      [ -f "$c" ] || continue
      case " ${SRCS[*]} " in *" $c "*) ;; *) SRCS+=("$c"); added=1 ;; esac
    done
  done
  [ "$added" = 0 ] && break
done
CFLAGS=(-std=c11 -O2 -Iinclude -Isrc -D_POSIX_C_SOURCE=200809L -Wno-unused-result)
OBJ_DIR="$WORK/obj"
mkdir -p "$OBJ_DIR"

echo "[cuda-probe] compiling model probe (${#SRCS[@]} C units + CUDA trainer)"
build_failed=0
pids=()
for src in "${SRCS[@]}"; do
  base="$(basename "$src" .c)"
  obj="$OBJ_DIR/$base.o"
  ( gcc "${CFLAGS[@]}" -c "$src" -o "$obj" >"$obj.log" 2>&1 ) &
  pids+=($!)
  if [ "${#pids[@]}" -ge "$JOBS" ]; then
    for pid in "${pids[@]}"; do wait "$pid" || build_failed=1; done
    pids=()
  fi
done
( gcc "${CFLAGS[@]}" -DWUBU_USE_CUDA -c src/wubu_gpu_backend.c -o "$OBJ_DIR/wubu_gpu_backend.o" >"$OBJ_DIR/wubu_gpu_backend.log" 2>&1 ) &
pids+=($!)
( gcc "${CFLAGS[@]}" -c tests/test_wubu_cuda_probe.c -o "$OBJ_DIR/test_wubu_cuda_probe.o" >"$OBJ_DIR/test_wubu_cuda_probe.log" 2>&1 ) &
pids+=($!)
if [ -n "${WUBU_GPU_CUDA_CC:-}" ]; then
  CUDA_CC="$WUBU_GPU_CUDA_CC"
elif command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')"
fi
if [ -z "${CUDA_CC:-}" ]; then CUDA_CC="75"; fi
( nvcc -std=c++17 -O2 -DWUBU_USE_CUDA -Iinclude -Isrc \
    -gencode "arch=compute_${CUDA_CC},code=sm_${CUDA_CC}" \
    -gencode "arch=compute_${CUDA_CC},code=compute_${CUDA_CC}" \
    -c src/wubu_gpu_kernels.cu -o "$OBJ_DIR/wubu_gpu_kernels.o" \
    >"$OBJ_DIR/wubu_gpu_kernels.log" 2>&1 ) &
pids+=($!)

for pid in "${pids[@]}"; do
  if ! wait "$pid"; then build_failed=1; fi
done
if [ "$build_failed" -ne 0 ]; then
  for f in "$OBJ_DIR"/*.log; do
    if [ -s "$f" ]; then echo "--- $f" >&2; tail -n 20 "$f" >&2; fi
  done
  fail "probe compile failed"
fi

echo "[cuda-probe] linking"
if ! nvcc -std=c++17 -O2 "$OBJ_DIR"/*.o -lm -lpthread -o "$WORK/test_wubu_cuda_probe" \
    >"$WORK/link.log" 2>&1; then
  tail -n 40 "$WORK/link.log" >&2
  fail "probe link failed"
fi

echo "[cuda-probe] running model probe"
WUBU_PROBE_REQUIRE_CUDA=1 WUBU_PROBE_SCALE="$SCALE" WUBU_PROBE_STEPS="$STEPS" \
  WUBU_PROBE_CKPT="$CKPT" WUBU_PROBE_MIN_TOK_S="$MIN_TOK_S" \
  "$WORK/test_wubu_cuda_probe" 2>&1 | tee "$WORK/probe.log"
probe_rc=${PIPESTATUS[0]}
if [ "$probe_rc" -ne 0 ]; then
  fail "model probe exited $probe_rc"
fi
if ! tail -n 1 "$WORK/probe.log" | grep -q '^CUDA_PROBE PASS$'; then
  fail "model probe did not report CUDA_PROBE PASS"
fi

# --- 3. Live-checkpoint feature training must have run on device ------------
if ! grep -q '^\[cuda-probe\] live-features ' "$WORK/probe.log"; then
  fail "live-feature (Muon/GeGLU/top-k/attention/delta) probe did not run"
fi
if ! grep -q '^\[cuda-probe\] live-features .*on_device=yes' "$WORK/probe.log"; then
  fail "live-feature training did not run on device"
fi
if ! grep -q '^\[cuda-probe\] live-checkpoint ' "$WORK/probe.log"; then
  fail "live-checkpoint geometry (d128 4L 16H ctx128 attn16 delta GeGLU Muon) probe did not run"
fi
if ! grep -q '^\[cuda-probe\] live-checkpoint .*on_device=yes' "$WORK/probe.log"; then
  fail "live-checkpoint geometry training did not run on device"
fi

# --- 4. Batched parity + real-checkpoint throughput gate -------------------
if [ "$SKIP_REAL_CKPT" = "1" ]; then
  python3 scripts/wubu_cuda_probe_gate.py --log "$WORK/probe.log" \
    --allow-missing-real-ckpt || fail "probe log failed the batched-parity gate"
else
  python3 scripts/wubu_cuda_probe_gate.py --log "$WORK/probe.log" \
    --min-tok-s "$MIN_TOK_S" \
    || fail "probe log failed the batched-parity / real-ckpt throughput gate"
fi

echo "CUDA_PROBE PASS"
exit 0
