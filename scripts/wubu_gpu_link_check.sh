#!/usr/bin/env bash
# wubu_gpu_link_check.sh -- link-check libwubu_gpu.a against the CUDA kernels.
#
# Compiles src/wubu_gpu_kernels.cu with nvcc and asserts that every wubu_*
# symbol the device object leaves undefined is T-defined in libwubu_gpu.a.
# nvcc/CUDA-provided symbols never start with wubu_, so the filter is exact.
# Fails closed when the device object leaves no wubu_* host symbols (checked=0)
# instead of reporting a vacuous pass.
# Exit codes: 0 ok, 2 tool/setup error, 3 gate failure (unresolved host symbols
# or zero host symbols to verify).
#
#   --object PATH   reuse an already compiled wubu_gpu_kernels.o
#   --archive PATH  archive to check (default: ./libwubu_gpu.a)
#   --self-test     standalone: build its own fixtures and prove the real
#                   failure path rejects a helper-free archive (exit 3), that
#                   a zero-symbol device object fails closed, and that a
#                   non-T definition is not accepted. Needs no archive, no
#                   nvcc, and no pre-existing build artifacts.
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

LINK_CHECKED=0
LINK_UNRESOLVED=0
LINK_MISSING=""

# Single source of truth for the gate predicate. Sets LINK_CHECKED (number of
# undefined wubu_* symbols in the device object), LINK_MISSING (those absent
# from the T-defined symbol set of the archive) and LINK_UNRESOLVED.
gpu_link_check() {
  local obj="$1" ar="$2" undef defined
  undef="$(nm --undefined-only "$obj" | awk '{print $2}' | grep -E '^wubu_' | sort -u || true)"
  defined="$(nm --defined-only "$ar" | awk '$2=="T"{print $3}' | sort -u || true)"
  LINK_CHECKED="$(printf '%s\n' "$undef" | grep -c '^wubu_' || true)"
  LINK_MISSING="$(comm -23 <(printf '%s\n' "$undef") <(printf '%s\n' "$defined") | grep -v '^$' || true)"
  LINK_UNRESOLVED="$(printf '%s\n' "$LINK_MISSING" | grep -c . || true)"
}

# The real verdict path shared by the normal run and the self-test. Returns 3
# on unresolved symbols OR when there was nothing to verify (fail closed).
report_check() {
  echo "gpu_link_check checked=$LINK_CHECKED unresolved=$LINK_UNRESOLVED"
  if [ "$LINK_CHECKED" -eq 0 ]; then
    echo "[gpu-link-check] FAIL-CLOSED: device object leaves no undefined wubu_ host symbols; refusing a vacuous link-check" >&2
    return 3
  fi
  if [ -n "$LINK_MISSING" ]; then
    echo "[gpu-link-check] LINK-CHECK FAILED: libwubu_gpu.a is missing $LINK_UNRESOLVED host symbols: $(printf '%s ' $LINK_MISSING)" >&2
    return 3
  fi
  echo "[gpu-link-check] OK: all $LINK_CHECKED wubu_ host symbols T-defined in $ARCHIVE"
  return 0
}

if [ "$SELF_TEST" = "1" ]; then
  STUB_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wubu_gpu_selftest.XXXXXX")"
  trap 'rm -rf "$STUB_DIR"' EXIT
  CC_BIN="${CC:-gcc}"
  printf 'extern int wubu_selftest_missing(void);\nint wubu_selftest_caller(void){return wubu_selftest_missing();}\n' > "$STUB_DIR/missing.c"
  printf 'extern int wubu_selftest_present(void);\nint wubu_selftest_caller2(void){return wubu_selftest_present();}\n' > "$STUB_DIR/present_caller.c"
  printf 'int wubu_selftest_present(void){return 7;}\n' > "$STUB_DIR/present_impl.c"
  printf 'int wubu_selftest_missing(void){return 9;}\n' > "$STUB_DIR/missing_impl.c"
  printf 'static int wubu_selftest_local(void){return 1;}\nint wubu_selftest_caller_local(void){return wubu_selftest_local();}\n' > "$STUB_DIR/local.c"
  printf 'int wubu_selftest_data = 3;\n' > "$STUB_DIR/data.c"
  printf 'int wubu_selftest_nocalls(void){return 0;}\n' > "$STUB_DIR/nocalls.c"
  for f in missing present_caller present_impl missing_impl local data nocalls; do
    "$CC_BIN" -std=c11 -c "$STUB_DIR/$f.c" -o "$STUB_DIR/$f.o"
  done
  ar rcs "$STUB_DIR/empty.a" "$STUB_DIR/nocalls.o"
  ar rcs "$STUB_DIR/present.a" "$STUB_DIR/present_impl.o" "$STUB_DIR/nocalls.o"
  ar rcs "$STUB_DIR/missing_impl.a" "$STUB_DIR/missing_impl.o"
  ar rcs "$STUB_DIR/local.a" "$STUB_DIR/local.o"
  ar rcs "$STUB_DIR/data.a" "$STUB_DIR/data.o"

  # Failure path: real exit-3 verdict when the helper is missing.
  gpu_link_check "$STUB_DIR/missing.o" "$STUB_DIR/empty.a"
  missing_checked=$LINK_CHECKED; missing_unresolved=$LINK_UNRESOLVED
  set +e
  report_check >/dev/null 2>&1
  rc_missing=$?
  set -e
  if [ "$rc_missing" -ne 3 ] || [ "$missing_checked" -ne 1 ] || [ "$missing_unresolved" -ne 1 ]; then
    echo "[gpu-link-check] self-test FAILED: missing helper rc=$rc_missing checked=$missing_checked unresolved=$missing_unresolved (want rc=3 checked=1 unresolved=1)" >&2
    exit 2
  fi

  # Fail closed: a device object with no wubu_ host symbols must not pass.
  gpu_link_check "$STUB_DIR/nocalls.o" "$STUB_DIR/present.a"
  zero_checked=$LINK_CHECKED
  set +e
  report_check >/dev/null 2>&1
  rc_zero=$?
  set -e
  if [ "$rc_zero" -ne 3 ] || [ "$zero_checked" -ne 0 ]; then
    echo "[gpu-link-check] self-test FAILED: zero-symbol device object accepted rc=$rc_zero checked=$zero_checked (want rc=3 checked=0)" >&2
    exit 2
  fi

  # Non-T definitions (static local / data symbol) are not linkable.
  gpu_link_check "$STUB_DIR/missing.o" "$STUB_DIR/local.a"
  local_unresolved=$LINK_UNRESOLVED
  set +e
  report_check >/dev/null 2>&1
  rc_local=$?
  set -e
  if [ "$rc_local" -ne 3 ] || [ "$local_unresolved" -ne 1 ]; then
    echo "[gpu-link-check] self-test FAILED: non-T definition accepted rc=$rc_local unresolved=$local_unresolved" >&2
    exit 2
  fi
  gpu_link_check "$STUB_DIR/missing.o" "$STUB_DIR/data.a"
  data_unresolved=$LINK_UNRESOLVED
  set +e
  report_check >/dev/null 2>&1
  rc_data=$?
  set -e
  if [ "$rc_data" -ne 3 ] || [ "$data_unresolved" -ne 1 ]; then
    echo "[gpu-link-check] self-test FAILED: data definition accepted rc=$rc_data unresolved=$data_unresolved" >&2
    exit 2
  fi

  # Happy path: T-defined helper passes with checked=1 unresolved=0.
  gpu_link_check "$STUB_DIR/present_caller.o" "$STUB_DIR/present.a"
  present_checked=$LINK_CHECKED; present_unresolved=$LINK_UNRESOLVED
  set +e
  report_check >/dev/null 2>&1
  rc_present=$?
  set -e
  if [ "$rc_present" -ne 0 ] || [ -n "$LINK_MISSING" ] || [ "$present_checked" -ne 1 ] || [ "$present_unresolved" -ne 0 ]; then
    echo "[gpu-link-check] self-test FAILED: present helper not accepted rc=$rc_present checked=$present_checked unresolved=$present_unresolved" >&2
    exit 2
  fi

  echo "[gpu-link-check] self-test OK: missing helper rejected rc=3 checked=$missing_checked unresolved=$missing_unresolved; zero-symbol device object fails closed rc=$rc_zero; non-T definitions rejected; T definition accepted checked=$present_checked unresolved=$present_unresolved"
  exit 0
fi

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

gpu_link_check "$OBJECT" "$ARCHIVE"
report_check

