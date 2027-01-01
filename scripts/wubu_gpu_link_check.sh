#!/usr/bin/env bash
# wubu_gpu_link_check.sh -- link-check libwubu_gpu.a against the CUDA kernels.
#
# Compiles src/wubu_gpu_kernels.cu with nvcc and asserts that every wubu_*
# symbol the device object leaves undefined is T-defined in libwubu_gpu.a.
# nvcc/CUDA-provided symbols never start with wubu_, so the filter is exact.
# Exit codes: 0 ok, 2 tool/setup error, 3 unresolved wubu_ host symbols.
#
#   --object PATH   reuse an already compiled wubu_gpu_kernels.o
#   --archive PATH  archive to check (default: ./libwubu_gpu.a)
#   --self-test     prove the check fails on an archive missing a host helper
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

NVCC_VENV_BIN="/workspace/.venvs/nvcc/lib/python3.13/site-packages/nvidia/cu13/bin"
if ! command -v nvcc >/dev/null 2>&1 && [ -x "$NVCC_VENV_BIN/nvcc" ]; then
  export PATH="$NVCC_VENV_BIN:$PATH"
fi

OBJECT=""
ARCHIVE="libwubu_gpu.a"
SELF_TEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --object) OBJECT="${2:-}"; shift 2 ;;
    --object=*) OBJECT="${1#*=}"; shift ;;
    --archive) ARCHIVE="${2:-}"; shift 2 ;;
    --archive=*) ARCHIVE="${1#*=}"; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) echo "usage: $0 [--object PATH] [--archive PATH] [--self-test]"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ ! -f "$ARCHIVE" ]; then
  echo "[gpu-link-check] archive not found: $ARCHIVE (run scripts/build_wubu_gpu.sh --mode cuda first)" >&2
  exit 2
fi

TMP_OBJ=""
if [ -z "$OBJECT" ]; then
  if ! command -v nvcc >/dev/null 2>&1; then
    echo "[gpu-link-check] nvcc not found (looked on PATH and in $NVCC_VENV_BIN)" >&2
    exit 2
  fi
  CUDA_CC="${WUBU_GPU_CUDA_CC:-}"
  if [ -z "$CUDA_CC" ] && command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')"
  fi
  [ -n "$CUDA_CC" ] || CUDA_CC="75"
  TMP_OBJ="$(mktemp "${TMPDIR:-/tmp}/wubu_gpu_link_check.XXXXXX.o")"
  trap 'rm -f "$TMP_OBJ"' EXIT
  nvcc -std=c++17 -O2 -DWUBU_USE_CUDA -Iinclude -Isrc \
    -gencode "arch=compute_${CUDA_CC},code=sm_${CUDA_CC}" \
    -c src/wubu_gpu_kernels.cu -o "$TMP_OBJ"
  OBJECT="$TMP_OBJ"
fi

UNDEF_SYMS="$(nm --undefined-only "$OBJECT" | awk '{print $2}' | grep -E '^wubu_' | sort -u || true)"
DEFINED_SYMS="$(nm --defined-only "$ARCHIVE" | awk '$2=="T"{print $3}' | sort -u)"
MISSING_SYMS="$(comm -23 <(printf '%s\n' "$UNDEF_SYMS") <(printf '%s\n' "$DEFINED_SYMS") | grep -v '^$' || true)"
CHECKED="$(printf '%s\n' "$UNDEF_SYMS" | grep -c '^wubu_' || true)"
UNRESOLVED="$(printf '%s\n' "$MISSING_SYMS" | grep -c . || true)"

if [ "$SELF_TEST" = "1" ]; then
  STUB_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wubu_gpu_selftest.XXXXXX")"
  trap 'rm -f "$TMP_OBJ"; rm -rf "$STUB_DIR"' EXIT
  printf 'int wubu_selftest_stub(void){return 0;}\n' > "$STUB_DIR/stub.c"
  ${CC:-gcc} -std=c11 -c "$STUB_DIR/stub.c" -o "$STUB_DIR/stub.o"
  EMPTY_ARCHIVE="$STUB_DIR/stub.a"
  ar rcs "$EMPTY_ARCHIVE" "$STUB_DIR/stub.o"
  BAD_MISSING="$(comm -23 <(printf '%s\n' "$UNDEF_SYMS") <(nm --defined-only "$EMPTY_ARCHIVE" | awk '$2=="T"{print $3}' | sort -u) | grep -c . || true)"
  if [ "$CHECKED" -gt 0 ] && [ "$BAD_MISSING" -eq 0 ]; then
    echo "[gpu-link-check] self-test FAILED: archive without host helpers was accepted for $CHECKED symbols" >&2
    exit 2
  fi
  echo "[gpu-link-check] self-test OK: host-helper-free archive rejected ($BAD_MISSING of $CHECKED unresolved)"
fi

echo "gpu_link_check checked=$CHECKED unresolved=$UNRESOLVED"
if [ -n "$MISSING_SYMS" ]; then
  echo "[gpu-link-check] LINK-CHECK FAILED: libwubu_gpu.a is missing $UNRESOLVED host symbols: $(printf '%s ' $MISSING_SYMS)" >&2
  exit 3
fi
echo "[gpu-link-check] OK: all $CHECKED wubu_ host symbols T-defined in $ARCHIVE"
