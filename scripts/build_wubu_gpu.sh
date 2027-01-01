#!/usr/bin/env bash
# build_wubu_gpu.sh -- build libwubu_gpu.a + test_wubu_gpu_backend.
#
# Auto-detects hipcc / nvcc and falls back to a pure C11 CPU build.
#   --mode cpu|cuda|hip|auto
#   --san   enable ASan + UBSan + LSan
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

MODE="auto"
SAN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --san)
      SAN=1
      shift
      ;;
    -h|--help)
      echo "usage: $0 [--mode cpu|cuda|hip|auto] [--san]"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  cpu|cuda|hip|auto) ;;
  *)
    echo "invalid --mode '$MODE' (expected cpu|cuda|hip|auto)" >&2
    exit 2
    ;;
esac

if [ "$MODE" = "auto" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    MODE="cuda"
  elif command -v hipcc >/dev/null 2>&1; then
    MODE="hip"
  else
    MODE="cpu"
  fi
fi

if [ "$MODE" = "cuda" ] && ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found; cannot build cuda mode" >&2
  exit 1
fi
if [ "$MODE" = "hip" ] && ! command -v hipcc >/dev/null 2>&1; then
  echo "hipcc not found; cannot build hip mode" >&2
  exit 1
fi

CC_BIN="${CC:-}"
if [ -z "$CC_BIN" ]; then
  if command -v gcc >/dev/null 2>&1; then
    CC_BIN="gcc"
  elif command -v cc >/dev/null 2>&1; then
    CC_BIN="cc"
  else
    echo "no C compiler found" >&2
    exit 1
  fi
fi

OBJ_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wubu_gpu_build.XXXXXX")"
trap 'rm -rf "$OBJ_DIR"' EXIT

COMMON_C=(-std=c11 -Wall -Wextra -Werror -Iinclude -Isrc -D_POSIX_C_SOURCE=200809L)
if [ "$SAN" = "1" ]; then
  OPT_C=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
  LINK_SAN=(-fsanitize=address,undefined)
else
  OPT_C=(-O3)
  LINK_SAN=()
fi

BACKEND_DEFS=()
if [ "$MODE" = "cuda" ]; then
  BACKEND_DEFS=(-DWUBU_USE_CUDA)
elif [ "$MODE" = "hip" ]; then
  BACKEND_DEFS=(-DWUBU_USE_HIP)
fi

echo "[wubu-gpu] mode=$MODE san=$SAN compiler=$CC_BIN"

"$CC_BIN" "${COMMON_C[@]}" "${OPT_C[@]}" "${BACKEND_DEFS[@]}" -DWUBU_GPU_STANDALONE \
  -c src/wubu_gpu_backend.c -o "$OBJ_DIR/wubu_gpu_backend.o"

"$CC_BIN" "${COMMON_C[@]}" "${OPT_C[@]}" \
  -c tests/test_wubu_gpu_backend.c -o "$OBJ_DIR/test_wubu_gpu_backend.o"

DEVICE_OBJ=""
# Detect the local GPU compute capability (Tesla T4 = 7.5 -> 75). Emitting
# compute_80 PTX only fails every launch on sm_75; default to 75 when no GPU is
# visible so the same artifact runs on a T4 and JITs forward to newer GPUs.
CUDA_CC="${WUBU_GPU_CUDA_CC:-}"
if [ -z "$CUDA_CC" ] && command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')"
fi
if [ -z "$CUDA_CC" ]; then
  CUDA_CC="75"
fi
if [ "$MODE" = "cuda" ]; then
  echo "[wubu-gpu] cuda_cc=$CUDA_CC (sm_$CUDA_CC cubin + compute_$CUDA_CC PTX)"
  nvcc -std=c++17 -O3 -Xcompiler -Wall,-Wextra,-Werror \
    -DWUBU_USE_CUDA -Iinclude -Isrc \
    -gencode "arch=compute_${CUDA_CC},code=sm_${CUDA_CC}" \
    -gencode "arch=compute_${CUDA_CC},code=compute_${CUDA_CC}" \
    -c src/wubu_gpu_kernels.cu -o "$OBJ_DIR/wubu_gpu_kernels.o"
  DEVICE_OBJ="$OBJ_DIR/wubu_gpu_kernels.o"
elif [ "$MODE" = "hip" ]; then
  hipcc -std=c++17 -O3 -Wall -Wextra -Werror \
    -DWUBU_USE_HIP -Iinclude -Isrc \
    -c src/wubu_gpu_kernels.hip -o "$OBJ_DIR/wubu_gpu_kernels.o"
  DEVICE_OBJ="$OBJ_DIR/wubu_gpu_kernels.o"
fi

rm -f libwubu_gpu.a
# Host helpers the device trainer calls are derived from the undefined wubu_*
# symbols of the nvcc-compiled device object, so a new helper can never be
# forgotten (compile-only checks missed the entail-cone link failure). Each
# helper is located in its defining src/*.c; a helper that still lives in
# wubu_model.c must be moved into its own translation unit.
HOST_OBJS=()
if [ -n "$DEVICE_OBJ" ]; then
  DEVICE_UNDEF="$(nm --undefined-only "$DEVICE_OBJ" | awk '{print $2}' | grep -E '^wubu_' | sort -u || true)"
  while IFS= read -r sym; do
    [ -n "$sym" ] || continue
    defs="$(grep -lE "^[A-Za-z_][A-Za-z0-9_ \*]*[ \*]${sym}[[:space:]]*\(" src/*.c 2>/dev/null | sort -u || true)"
    if [ -z "$defs" ]; then
      echo "[wubu-gpu] unresolved host helper: $sym is called by src/wubu_gpu_kernels.cu but no src/*.c defines it" >&2
      exit 3
    fi
    if printf '%s\n' "$defs" | grep -qx 'src/wubu_model.c'; then
      echo "[wubu-gpu] host helper $sym is defined in src/wubu_model.c; move it into its own src/<name>.c TU so it can be linked into libwubu_gpu.a" >&2
      exit 3
    fi
    while IFS= read -r hs; do
      [ -n "$hs" ] || continue
      ho="$OBJ_DIR/$(basename "${hs%.c}").o"
      if [ ! -f "$ho" ]; then
        "$CC_BIN" -std=c11 -O2 -Iinclude -Isrc -D_POSIX_C_SOURCE=200809L -c "$hs" -o "$ho"
      fi
      HOST_OBJS+=("$ho")
    done <<EOF
$defs
EOF
  done <<EOF
$DEVICE_UNDEF
EOF
  ar rcs libwubu_gpu.a "$OBJ_DIR/wubu_gpu_backend.o" "$DEVICE_OBJ" "${HOST_OBJS[@]}"
else
  ar rcs libwubu_gpu.a "$OBJ_DIR/wubu_gpu_backend.o"
fi

# Link-check: every wubu_* symbol the device object leaves undefined must be
# T-defined in libwubu_gpu.a (symbols nvcc/cuda provide never start with wubu_).
if [ -n "$DEVICE_OBJ" ]; then
  UNDEF_SYMS="$(nm --undefined-only "$DEVICE_OBJ" | awk '{print $2}' | grep -E '^wubu_' | sort -u || true)"
  DEFINED_SYMS="$(nm --defined-only libwubu_gpu.a | awk '$2=="T"{print $3}' | sort -u)"
  MISSING_SYMS="$(comm -23 <(printf '%s\n' "$UNDEF_SYMS") <(printf '%s\n' "$DEFINED_SYMS") | grep -v '^$' || true)"
  NCHECK="$(printf '%s\n' "$UNDEF_SYMS" | grep -c '^wubu_' || true)"
  if [ -n "$MISSING_SYMS" ]; then
    echo "[wubu-gpu] LINK-CHECK FAILED: libwubu_gpu.a is missing $(printf '%s\n' "$MISSING_SYMS" | wc -l) host symbols: $(printf '%s ' $MISSING_SYMS)" >&2
    exit 3
  fi
  echo "[wubu-gpu] link-check OK: wubu_ host symbols checked=$NCHECK unresolved=0"
fi

case "$MODE" in
  cuda)
    nvcc -std=c++17 "${LINK_SAN[@]}" \
      "$OBJ_DIR/test_wubu_gpu_backend.o" libwubu_gpu.a -lm \
      -o test_wubu_gpu_backend
    ;;
  hip)
    hipcc -std=c++17 "${LINK_SAN[@]}" \
      "$OBJ_DIR/test_wubu_gpu_backend.o" libwubu_gpu.a -lm \
      -o test_wubu_gpu_backend
    ;;
  *)
    "$CC_BIN" "${LINK_SAN[@]}" \
      "$OBJ_DIR/test_wubu_gpu_backend.o" libwubu_gpu.a -lm \
      -o test_wubu_gpu_backend
    ;;
esac

if [ "$SAN" = "1" ]; then
  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    ./test_wubu_gpu_backend
else
  ./test_wubu_gpu_backend
fi
