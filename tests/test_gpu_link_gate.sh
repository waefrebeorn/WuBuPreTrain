#!/usr/bin/env bash
# Regression tests for the GPU link gate (G5).
#
# Covers the review defects:
#   1/6 standalone --self-test exercises the real exit-3 path and needs no archive
#   2   build_wubu_gpu.sh fails closed on a zero-host-symbol device object
#   4   helper lookup resolves T definitions with archive-identical flags
#   5   trunk gate trigger/refusal lives in-repo (scripts/wubu_gpu_trunk_gate.sh)
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wubu_gpu_link_gate_test.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); printf 'PASS %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf 'FAIL %s\n' "$1"; }
check() { # check NAME CONDITION_RC
  if [ "$2" -eq 0 ]; then ok "$1"; else bad "$1"; fi
}

# ---- 1/6: --self-test is standalone (no archive, no nvcc needed) ------------
mkdir -p "$TMP_DIR/standalone/scripts"
cp "$ROOT_DIR/scripts/wubu_gpu_link_check.sh" "$TMP_DIR/standalone/scripts/"
out="$(cd "$TMP_DIR/standalone" && bash scripts/wubu_gpu_link_check.sh --self-test 2>&1)"
rc=$?
check "self-test standalone with no libwubu_gpu.a (rc=$rc)" "$rc"
case "$out" in
  *"rc=3"*"zero-symbol"*) ok "self-test executes the real exit-3 path and zero-symbol fail-closed" ;;
  *) bad "self-test must exercise exit-3 rejection and zero-symbol fail-closed: $out" ;;
esac

# ---- 1/2: direct predicate fixtures ----------------------------------------
FIX="$TMP_DIR/fixtures"
mkdir -p "$FIX"
printf 'extern int wubu_fixture_helper(void);\nint caller(void){return wubu_fixture_helper();}\n' > "$FIX/caller.c"
printf 'int wubu_fixture_helper(void){return 5;}\n' > "$FIX/helper.c"
printf 'int wubu_fixture_nocalls(void){return 1;}\n' > "$FIX/nocalls.c"
printf 'static int wubu_fixture_helper(void){return 5;}\nint wubu_fixture_static_caller(void){return wubu_fixture_helper();}\n' > "$FIX/local.c"
for f in caller helper nocalls local; do gcc -std=c11 -c "$FIX/$f.c" -o "$FIX/$f.o"; done
ar rcs "$FIX/good.a" "$FIX/helper.o"
ar rcs "$FIX/empty.a" "$FIX/nocalls.o"
ar rcs "$FIX/local.a" "$FIX/local.o"

out="$(bash "$ROOT_DIR/scripts/wubu_gpu_link_check.sh" --object "$FIX/caller.o" --archive "$FIX/good.a" 2>&1)"
rc=$?
check "present helper accepted (rc=$rc)" "$rc"
case "$out" in *"checked=1 unresolved=0"*) ok "present helper reports checked=1 unresolved=0" ;; *) bad "present helper counts: $out" ;; esac

out="$(bash "$ROOT_DIR/scripts/wubu_gpu_link_check.sh" --object "$FIX/caller.o" --archive "$FIX/empty.a" 2>&1)"
rc=$?
if [ "$rc" -eq 3 ]; then ok "missing helper exits 3"; else bad "missing helper rc=$rc (want 3)"; fi
case "$out" in *"checked=1 unresolved=1"*"LINK-CHECK FAILED"*) ok "missing helper reports checked=1 unresolved=1" ;; *) bad "missing helper output: $out" ;; esac

out="$(bash "$ROOT_DIR/scripts/wubu_gpu_link_check.sh" --object "$FIX/nocalls.o" --archive "$FIX/good.a" 2>&1)"
rc=$?
if [ "$rc" -eq 3 ]; then ok "zero-symbol device object fails closed (rc=3)"; else bad "zero-symbol rc=$rc (want 3)"; fi
case "$out" in *"FAIL-CLOSED"*) ok "zero-symbol output names fail-closed" ;; *) bad "zero-symbol output: $out" ;; esac

out="$(bash "$ROOT_DIR/scripts/wubu_gpu_link_check.sh" --object "$FIX/caller.o" --archive "$FIX/local.a" 2>&1)"
rc=$?
if [ "$rc" -eq 3 ]; then ok "non-T local definition rejected (rc=3)"; else bad "non-T definition rc=$rc (want 3)"; fi

# ---- 2/4: build_wubu_gpu.sh with a fake nvcc --------------------------------
build_fixture() { # build_fixture NAME DEVICE_C ...
  local name="$1" device_c="$2"
  local dir="$TMP_DIR/build_$name"
  mkdir -p "$dir/scripts" "$dir/src" "$dir/tests" "$dir/fakebin"
  cp "$ROOT_DIR/scripts/build_wubu_gpu.sh" "$dir/scripts/"
  cp "$ROOT_DIR/scripts/wubu_gpu_link_check.sh" "$dir/scripts/"
  printf 'int wubu_gpu_backend_touch(void){return 0;}\n' > "$dir/src/wubu_gpu_backend.c"
  printf 'int main(void){return 0;}\n' > "$dir/tests/test_wubu_gpu_backend.c"
  printf '/* fake device source, compiled by fake nvcc */\n' > "$dir/src/wubu_gpu_kernels.cu"
  cp "$device_c" "$dir/device_fixture.c"
  cat > "$dir/fakebin/nvcc" <<'FAKE_NVCC'
#!/usr/bin/env bash
out=""
compile=0
prev=""
link_args=()
for a in "$@"; do
  if [ "$prev" = "-o" ]; then out="$a"; fi
  case "$a" in
    -c) compile=1 ;;
    -std=*) ;;
    *) link_args+=("$a") ;;
  esac
  prev="$a"
done
if [ "$compile" = "1" ]; then
  gcc -std=c11 -c "$FAKE_DEVICE_SRC" -o "$out"
else
  gcc "${link_args[@]}" -lm
fi
FAKE_NVCC
  chmod +x "$dir/fakebin/nvcc"
  printf '%s\n' "$dir"
}

# 4: decoy forward declaration + macro-guarded helper must resolve to the T TU.
dev="$TMP_DIR/device_guarded.c"
printf 'extern int wubu_guarded_helper(void);\nint wubu_fake_kernel(void){return wubu_guarded_helper();}\n' > "$dev"
dir="$(build_fixture guarded "$dev")"
printf 'int wubu_guarded_helper(void);\nint wubu_decoy_unrelated(void){return 0;}\n' > "$dir/src/decoy_decl.c"
printf '#ifdef WUBU_USE_CUDA\nint wubu_guarded_helper(void){return 42;}\n#endif\n' > "$dir/src/guarded_helper.c"
out="$(cd "$dir" && PATH="$dir/fakebin:$PATH" FAKE_DEVICE_SRC="$dev" bash scripts/build_wubu_gpu.sh --mode cuda 2>&1)"
rc=$?
check "build with decoy declaration + WUBU_USE_CUDA-guarded helper succeeds (rc=$rc)" "$rc"
case "$out" in *"link-check OK"*"unresolved=0"*) ok "build reports link-check OK unresolved=0" ;; *) bad "build link-check output: $out" ;; esac
if nm --defined-only "$dir/libwubu_gpu.a" 2>/dev/null | awk '$2=="T"{print $3}' | grep -qx wubu_guarded_helper; then
  ok "archive T-defines the guarded helper"
else
  bad "archive missing T definition of guarded helper"
fi

# 2: zero wubu_ host symbols in the device object must fail closed.
dev0="$TMP_DIR/device_zero.c"
printf 'int wubu_fake_kernel(void){return 0;}\n' > "$dev0"
dir="$(build_fixture zero "$dev0")"
out="$(cd "$dir" && PATH="$dir/fakebin:$PATH" FAKE_DEVICE_SRC="$dev0" bash scripts/build_wubu_gpu.sh --mode cuda 2>&1)"
rc=$?
if [ "$rc" -ne 0 ]; then ok "zero-symbol device object refused by build (rc=$rc)"; else bad "zero-symbol build passed"; fi
case "$out" in *"FAIL-CLOSED"*) ok "build zero-symbol refusal names fail-closed" ;; *) bad "zero-symbol build output: $out" ;; esac

# wubu_model.c host helper must be refused with the move-to-own-TU message.
devm="$TMP_DIR/device_model.c"
printf 'extern int wubu_model_helper(void);\nint wubu_fake_kernel(void){return wubu_model_helper();}\n' > "$devm"
dir="$(build_fixture model "$devm")"
printf 'int wubu_model_helper(void){return 1;}\n' > "$dir/src/wubu_model.c"
out="$(cd "$dir" && PATH="$dir/fakebin:$PATH" FAKE_DEVICE_SRC="$devm" bash scripts/build_wubu_gpu.sh --mode cuda 2>&1)"
rc=$?
if [ "$rc" -ne 0 ]; then ok "helper defined in wubu_model.c refused (rc=$rc)"; else bad "wubu_model.c helper accepted"; fi

# Missing helper source must be refused.
devx="$TMP_DIR/device_missing.c"
printf 'extern int wubu_nowhere_defined(void);\nint wubu_fake_kernel(void){return wubu_nowhere_defined();}\n' > "$devx"
dir="$(build_fixture missing "$devx")"
out="$(cd "$dir" && PATH="$dir/fakebin:$PATH" FAKE_DEVICE_SRC="$devx" bash scripts/build_wubu_gpu.sh --mode cuda 2>&1)"
rc=$?
if [ "$rc" -ne 0 ]; then ok "unresolvable host helper refused (rc=$rc)"; else bad "missing helper accepted"; fi

# ---- 5: in-repo trunk gate self-test ---------------------------------------
out="$(bash "$ROOT_DIR/scripts/wubu_gpu_trunk_gate.sh" --self-test 2>&1)"
rc=$?
check "trunk gate self-test (rc=$rc)" "$rc"
case "$out" in *"self-test OK"*) ok "trunk gate self-test reports OK" ;; *) bad "trunk gate self-test output: $out" ;; esac

out="$(bash "$ROOT_DIR/scripts/wubu_gpu_trunk_gate.sh" --base "" 2>&1)"
rc=$?
check "trunk gate empty base does not trigger (rc=$rc)" "$rc"
case "$out" in *"gpu_trigger=0"*) ok "trunk gate reports gpu_trigger=0" ;; *) bad "trunk gate empty-base output: $out" ;; esac

echo "RESULT pass=$PASS fail=$FAIL"
[ "$FAIL" -eq 0 ]
