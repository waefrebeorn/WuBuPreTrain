#!/usr/bin/env bash
# wubu_gpu_trunk_gate.sh -- in-repo trunk build gate for the CUDA link path.
#
# Decides whether a change between --base and HEAD touches the CUDA build
# surface (.cu/.cuh, wubu_gpu* files, or a wubu_* symbol the device kernel
# calls appearing in a changed .c/.h). When triggered it builds libwubu_gpu.a
# with nvcc and runs the shared link-check (scripts/wubu_gpu_link_check.sh);
# any failure exits non-zero so the trunk build refuses the merge.
#
#   --base REF      base revision to diff against (empty = not triggered)
#   --self-test     exercise the trigger predicate and the refusal path on
#                   temporary git repos; needs no nvcc and no build
# Exit codes: 0 pass/not triggered, 2 setup error, 3 build or link-check refusal.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

BASE=""
SELF_TEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE="${2:-}"; shift 2 ;;
    --base=*) BASE="${1#*=}"; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) echo "usage: $0 [--base REF] [--self-test]"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

NVCC_VENV_BIN="/workspace/.venvs/nvcc/lib/python3.13/site-packages/nvidia/cu13/bin"
if ! command -v nvcc >/dev/null 2>&1 && [ -x "$NVCC_VENV_BIN/nvcc" ]; then
  export PATH="$NVCC_VENV_BIN:$PATH"
fi

# Returns 0 when the diff base..HEAD touches the CUDA build surface.
gpu_trigger_for() {
  local repo="$1" base="$2" touched f diff syms s cuh_list
  [ -n "$base" ] || return 1
  touched="$(git -C "$repo" diff --name-only "$base" HEAD 2>/dev/null || true)"
  [ -n "$touched" ] || return 1
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    case "$f" in
      *.cu|*.cuh|*wubu_gpu*) return 0 ;;
    esac
  done <<< "$touched"
  cuh_list="$(printf '%s\n' "$touched" | grep -E '\.(c|h)$' || true)"
  [ -n "$cuh_list" ] || return 1
  [ -f "$repo/src/wubu_gpu_kernels.cu" ] || return 1
  diff="$(git -C "$repo" diff "$base" HEAD -- $cuh_list 2>/dev/null || true)"
  syms="$(grep -oE '\bwubu_[A-Za-z0-9_]+\b' "$repo/src/wubu_gpu_kernels.cu" | sort -u)"
  while IFS= read -r s; do
    [ -n "$s" ] || continue
    if printf '%s' "$diff" | grep -qE "(^|[^A-Za-z0-9_])${s}([^A-Za-z0-9_]|$)"; then
      return 0
    fi
  done <<< "$syms"
  return 1
}

if [ "$SELF_TEST" = "1" ]; then
  SELF_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wubu_trunk_gate.XXXXXX")"
  trap 'rm -rf "$SELF_DIR"' EXIT
  git init -q "$SELF_DIR"
  git -C "$SELF_DIR" config user.email selftest@example.invalid
  git -C "$SELF_DIR" config user.name selftest
  mkdir -p "$SELF_DIR/src" "$SELF_DIR/docs"
  printf 'extern int wubu_fake_host(int);\n' > "$SELF_DIR/src/wubu_gpu_kernels.cu"
  printf 'int main(void){return 0;}\n' > "$SELF_DIR/src/wubu_gpu_backend.c"
  printf 'int wubu_fake_host(int x){return x;}\n' > "$SELF_DIR/src/fake_host.c"
  printf 'x\n' > "$SELF_DIR/docs/notes.md"
  git -C "$SELF_DIR" add -A
  git -C "$SELF_DIR" commit -q -m base
  base0="$(git -C "$SELF_DIR" rev-parse HEAD)"

  printf 'y\n' >> "$SELF_DIR/docs/notes.md"
  git -C "$SELF_DIR" commit -qam docs
  if gpu_trigger_for "$SELF_DIR" "$base0"; then
    echo "[trunk-gpu-gate] self-test FAILED: docs-only change triggered" >&2
    exit 2
  fi
  base1="$(git -C "$SELF_DIR" rev-parse HEAD)"

  printf 'int unrelated(void){return 1;}\n' > "$SELF_DIR/src/unrelated.c"
  git -C "$SELF_DIR" add -A
  git -C "$SELF_DIR" commit -q -m unrelated
  if gpu_trigger_for "$SELF_DIR" "$base1"; then
    echo "[trunk-gpu-gate] self-test FAILED: unrelated .c change triggered" >&2
    exit 2
  fi
  base2="$(git -C "$SELF_DIR" rev-parse HEAD)"

  printf 'int wubu_fake_host(int x){return x+1;}\n' > "$SELF_DIR/src/fake_host.c"
  git -C "$SELF_DIR" commit -qam "touch kernel symbol"
  if ! gpu_trigger_for "$SELF_DIR" "$base2"; then
    echo "[trunk-gpu-gate] self-test FAILED: .c change to a kernel symbol did not trigger" >&2
    exit 2
  fi
  base3="$(git -C "$SELF_DIR" rev-parse HEAD)"

  printf 'extern int wubu_fake_host(int);\n' > "$SELF_DIR/src/new_device.cu"
  git -C "$SELF_DIR" add -A
  git -C "$SELF_DIR" commit -q -m "new cu"
  if ! gpu_trigger_for "$SELF_DIR" "$base3"; then
    echo "[trunk-gpu-gate] self-test FAILED: .cu change did not trigger" >&2
    exit 2
  fi

  # Refusal path: a failing link-check must make the gate exit 3.
  printf '#!/usr/bin/env bash\nexit 0\n' > "$SELF_DIR/fake_build.sh"
  printf '#!/usr/bin/env bash\necho "gpu_link_check checked=1 unresolved=1"\nexit 3\n' > "$SELF_DIR/fake_check.sh"
  chmod +x "$SELF_DIR/fake_build.sh" "$SELF_DIR/fake_check.sh"
  mkdir -p "$SELF_DIR/scripts"
  cp "$(cd "$(dirname "$0")" && pwd)/$(basename "$0")" "$SELF_DIR/scripts/wubu_gpu_trunk_gate.sh"
  set +e
  WUBU_GPU_BUILD_SCRIPT="$SELF_DIR/fake_build.sh" \
  WUBU_GPU_LINK_SCRIPT="$SELF_DIR/fake_check.sh" \
    bash "$SELF_DIR/scripts/wubu_gpu_trunk_gate.sh" --base "$base3" >/dev/null 2>&1
  rc_refuse=$?
  set -e
  if [ "$rc_refuse" -ne 3 ]; then
    echo "[trunk-gpu-gate] self-test FAILED: failing link-check did not refuse (rc=$rc_refuse)" >&2
    exit 2
  fi
  echo "[trunk-gpu-gate] self-test OK: docs/unrelated no-trigger, symbol/.cu trigger, failing link-check refuses rc=3"
  exit 0
fi

if ! gpu_trigger_for "$ROOT_DIR" "$BASE"; then
  echo "[trunk-gpu-gate] gpu_trigger=0"
  exit 0
fi
echo "[trunk-gpu-gate] gpu_trigger=1"

BUILD_SCRIPT="${WUBU_GPU_BUILD_SCRIPT:-$ROOT_DIR/scripts/build_wubu_gpu.sh}"
LINK_SCRIPT="${WUBU_GPU_LINK_SCRIPT:-$ROOT_DIR/scripts/wubu_gpu_link_check.sh}"

if ! bash "$BUILD_SCRIPT" --mode cuda; then
  echo "[trunk-gpu-gate] REFUSE: CUDA build failed (scripts/build_wubu_gpu.sh --mode cuda)" >&2
  exit 3
fi
if ! bash "$LINK_SCRIPT"; then
  echo "[trunk-gpu-gate] REFUSE: CUDA link-check failed (scripts/wubu_gpu_link_check.sh)" >&2
  exit 3
fi
echo "[trunk-gpu-gate] PASS gpu_trigger=1"
