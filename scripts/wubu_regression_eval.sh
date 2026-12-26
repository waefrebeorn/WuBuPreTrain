#!/usr/bin/env bash
# WuBu Automated History-to-Evals Regression Gate
# Turns every recurring failure mode from real sessions into a fast, zero-flake check.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

NPROC="$(nproc 2>/dev/null || echo 2)"
STRICT_TIMELESS="${STRICT_TIMELESS:-0}"
REG_TMP="$(mktemp -d "${TMPDIR:-/tmp}/wubu_reg.XXXXXX")"
trap 'rm -rf "$REG_TMP"' EXIT
PASS=0
FAIL=0

gate_pass() {
  echo "[PASS] $1"
  PASS=$((PASS + 1))
}

gate_fail() {
  echo "[FAIL] $1" >&2
  FAIL=$((FAIL + 1))
}

echo "=== WuBu Regression Eval Gate (jobs=$NPROC, strict_timeless=$STRICT_TIMELESS) ==="

# Gate A1: Zero versioned labels in code/tests/scripts/Makefile
if grep -rnEi 'v0\.0[2-9]|v0_0[2-9]|v00[2-9]' src/ include/ tests/ scripts/ Makefile \
     --exclude="wubu_regression_eval.sh" >/tmp/wubu_reg_p$$_a1.out 2>&1; then
  cat /tmp/wubu_reg_p$$_a1.out >&2
  gate_fail "Gate A1: Found forbidden versioned labels"
else
  gate_pass "Gate A1: Zero versioned labels in src/, include/, tests/, scripts/, Makefile"
fi
rm -f /tmp/wubu_reg_p$$_a1.out

# Gate A2: Timeless Naming Rule — ZERO version-coded filenames or C symbols
# Enforce timeless naming across the entire tree.
# While on a pre-rename branch, enforce ZERO *new* version-coded filenames or C symbols in git diff / untracked files.
if [ ! -f src/wubu_"v"001.c ] || [ "$STRICT_TIMELESS" = "1" ]; then
  VER_FILES="$(find src include tests scripts -maxdepth 2 -type f 2>/dev/null | grep -Ei 'v0*0[0-9]|v0[._]0[0-9]' || true)"
  VER_SYMS="$(grep -rnEi '\b(wubu_[v]00[0-9]|WuBu[V]00[0-9]|WUBU_[V]00[0-9]|v[0]0[0-9]|v[0]\.[0][0-9])\b' src/ include/ tests/ scripts/ Makefile .github/ AGENTS.md --exclude='wubu_regression_eval.sh' || true)"
  if [ -n "$VER_FILES" ] || [ -n "$VER_SYMS" ]; then
    [ -n "$VER_FILES" ] && echo "Version-coded filenames:" >&2 && echo "$VER_FILES" >&2
    [ -n "$VER_SYMS" ] && echo "Version-coded C symbols:" >&2 && echo "$VER_SYMS" | head -n 30 >&2
    gate_fail "Gate A2: Found version-coded filenames or C symbols"
  else
    gate_pass "Gate A2: Zero version-coded filenames or C symbols across src/, include/, tests/, scripts/, Makefile"
  fi
else
  NEW_VER_FILES="$(git status --porcelain | awk '{print $NF}' | grep -Ei '^(src|include|tests|scripts)/.*(v0*0[0-9]|v0[._]0[0-9])' || true)"
  # Fallback incremental check
  NEW_VER_FILES="$(git status --porcelain | awk '$1 ~ /^(\?\?|A)/ {print $NF}' | grep -Ei '^(src|include|tests|scripts)/.*(v0*0[0-9]|v0[._]0[0-9])' || true)"
  NEW_VER_SYMS="$(git diff HEAD -- src/ include/ tests/ | grep -E '^\+[^+]' | grep -Ei '\b(wubu_[v]00[0-9]|WuBu[V]00[0-9]|WUBU_[V]00[0-9]|v[0]0[0-9])\b' || true)"
  if [ -n "$NEW_VER_FILES" ] || [ -n "$NEW_VER_SYMS" ]; then
    [ -n "$NEW_VER_FILES" ] && echo "Newly added version-coded filenames:" >&2 && echo "$NEW_VER_FILES" >&2
    [ -n "$NEW_VER_SYMS" ] && echo "Newly added version-coded C symbols:" >&2 && echo "$NEW_VER_SYMS" >&2
    gate_fail "Gate A2: Found newly introduced version-coded filenames or C symbols"
  else
    gate_pass "Gate A2: Zero newly introduced version-coded filenames/C symbols (full-tree strict mode auto-enables post-rename or with STRICT_TIMELESS=1)"
  fi
fi

# Gate B: Zero hardcoded manifold #define constants
if grep -rnE '^[[:space:]]*#[[:space:]]*define[[:space:]]+WUBU_(TANGENT_BETA|MODEL_LAMBDA_CONF|LAMBDA_CONF|C_MIN_BASE|C_MIN_RATIO|LOOP_ALPHA)\b' \
     src/ include/ tests/ >/tmp/wubu_reg_p$$_b.out 2>&1; then
  cat /tmp/wubu_reg_p$$_b.out >&2
  gate_fail "Gate B: Found hardcoded manifold #define constants"
else
  gate_pass "Gate B: Zero hardcoded manifold #define constants (all configurable via config + CLI)"
fi
rm -f /tmp/wubu_reg_p$$_b.out

# Gate C: scripts/stream_parquet.py piped to head -c 4096 exits cleanly (no BrokenPipeError / SIGPIPE crash)
set +e
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  --batch-rows 5 --max-bytes 65536 2>/tmp/wubu_reg_p$$_c.err | head -c 4096 >/tmp/wubu_reg_p$$_c.out
PS_ARR=("${PIPESTATUS[@]}")
set -e
SP_RC="${PS_ARR[0]}"
SP_BYTES="$(wc -c < /tmp/wubu_reg_p$$_c.out)"
if grep -qi "BrokenPipeError\|Traceback" /tmp/wubu_reg_p$$_c.err; then
  cat /tmp/wubu_reg_p$$_c.err >&2
  gate_fail "Gate C: stream_parquet.py emitted BrokenPipeError/Traceback on pipe close (rc=$SP_RC)"
elif [ "$SP_RC" -eq 0 ] && [ "$SP_BYTES" -eq 4096 ]; then
  gate_pass "Gate C: stream_parquet.py | head -c 4096 exited cleanly (rc=0, 4096 bytes, 0 stderr errors)"
elif grep -qiE "URLError|Temporary failure|timed out|Name or service" /tmp/wubu_reg_p$$_c.err; then
  python3 -c "import py_compile; py_compile.compile('scripts/stream_parquet.py', doraise=True)"
  gate_pass "Gate C: stream_parquet.py syntax clean (HF offline in this environment; no BrokenPipeError)"
else
  cat /tmp/wubu_reg_p$$_c.err >&2
  gate_fail "Gate C: stream_parquet.py unexpected exit rc=$SP_RC bytes=$SP_BYTES"
fi
rm -f /tmp/wubu_reg_p$$_c.err /tmp/wubu_reg_p$$_c.out

# Gate D: Zero secrets/tokens in tracked files
SECRET_RE='\b(ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|keen_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,})'
if git ls-files -z | xargs -0 grep -nE "$SECRET_RE" >/tmp/wubu_reg_p$$_d.out 2>&1; then
  cat /tmp/wubu_reg_p$$_d.out >&2
  gate_fail "Gate D: Potential secret/token found in tracked files"
else
  gate_pass "Gate D: Zero secrets/tokens (ghp_, hf_, keen_, sk-, xai-, AIza) in tracked files"
fi
rm -f /tmp/wubu_reg_p$$_d.out

# Gate F1 & F2: Build with -Werror, run unit tests (incl. self-describing .wubu warm-start partial load),
# and run ASan+UBSan.
if make -j"$NPROC" test >/tmp/wubu_reg_p$$_test.out 2>&1; then
  if grep -q "loaded 27/28 tensors, 1 newly initialized, 1 skipped" /tmp/wubu_reg_p$$_test.out; then
    gate_pass "Gate F1: make test passed under -Werror + verified self-describing .wubu warm-start partial load"
  else
    tail -n 20 /tmp/wubu_reg_p$$_test.out >&2
    gate_fail "Gate F1: make test passed but warm-start partial load line missing"
  fi
else
  tail -n 30 /tmp/wubu_reg_p$$_test.out >&2
  gate_fail "Gate F1: make test failed"
fi
rm -f /tmp/wubu_reg_p$$_test.out

if make -j"$NPROC" san >/tmp/wubu_reg_p$$_san.out 2>&1; then
  gate_pass "Gate F2: make san (ASan + UBSan) passed 100% clean"
else
  tail -n 30 /tmp/wubu_reg_p$$_san.out >&2
  gate_fail "Gate F2: make san failed"
fi
rm -f /tmp/wubu_reg_p$$_san.out

# Gate E: Fast smoke test (interior ball closure max_bn2 < 0.80 + distinct curvatures across shells)
FAST_BIN="./wubu_fast"
FAST_TGT="wubu-fast"
if make -j"$NPROC" "$FAST_TGT" >/tmp/wubu_reg_p$$_vfast.out 2>&1; then
  SMOKE_TXT="/tmp/wubu_reg_p$$_smoke_corpus.txt"
  SMOKE_CKPT="/tmp/wubu_reg_p$$_smoke.wubu"
  python3 -c "
s = 'WuBu nested Poincare ball hyperbolic geometry recursive self improvement C11 pretraining. ' * 200
open('$SMOKE_TXT', 'w').write(s)
"
  "$FAST_BIN" --train "$SMOKE_TXT" --val "$SMOKE_TXT" --scale tiny --steps 20 --batch 4 --workers 2 \
    --seed 42 --save "$SMOKE_CKPT" >/tmp/wubu_reg_p$$_smoke.out 2>&1
  if python3 - /tmp/wubu_reg_p$$_smoke.out <<'PYEOF'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
m = list(re.finditer(r"c=\[([0-9.,]+)\]\s*\|\s*bn2=([0-9.]+)", txt))
if not m:
    print("No curvature/bn2 line found in smoke output", file=sys.stderr)
    sys.exit(1)
last = m[-1]
cs = [float(x) for x in last.group(1).split(",")]
bn2 = float(last.group(2))
if not (bn2 < 0.80):
    print(f"Interior ball closure violated: bn2={bn2} >= 0.80", file=sys.stderr)
    sys.exit(1)
if len(set(round(x, 4) for x in cs)) < len(cs):
    print(f"Curvatures not distinct across shells: {cs}", file=sys.stderr)
    sys.exit(1)
print(f"Smoke OK: bn2={bn2:.4f} < 0.80, distinct curvatures={cs}")
PYEOF
  then
    gate_pass "Gate E: Smoke test verified interior ball closure (bn2 < 0.80) and distinct shell curvatures"
  else
    gate_fail "Gate E: Smoke test failed ball closure or curvature check"
  fi
  # Gate G: Checkpoint inspector/verifier/manifest + train/val overlap check (W2500-2048, W2500-2057, W2500-2378, W2500-2397)
  SMOKE_MAN="/tmp/wubu_reg_p$$_smoke.manifest.json"
  SMOKE_VAL2="/tmp/wubu_reg_p$$_smoke_disjoint.txt"
  python3 -c "open('$SMOKE_VAL2','w').write('Completely separate held out validation strings alpha beta gamma delta. '*80)"
  if python3 scripts/wubu_ckpt_tool.py verify "$SMOKE_CKPT" >/tmp/wubu_reg_p$$_g.out 2>&1 &&      python3 scripts/wubu_ckpt_tool.py manifest "$SMOKE_CKPT" --write "$SMOKE_MAN" >>/tmp/wubu_reg_p$$_g.out 2>&1 &&      python3 scripts/wubu_ckpt_tool.py manifest "$SMOKE_CKPT" --verify "$SMOKE_MAN" >>/tmp/wubu_reg_p$$_g.out 2>&1 &&      python3 scripts/wubu_ckpt_tool.py overlap --train "$SMOKE_TXT" --val "$SMOKE_VAL2" >>/tmp/wubu_reg_p$$_g.out 2>&1; then
    gate_pass "Gate G: wubu_ckpt_tool.py verify + SHA-256 manifest seal/verify + overlap check passed"
  else
    cat /tmp/wubu_reg_p$$_g.out >&2
    gate_fail "Gate G: wubu_ckpt_tool.py failed"
  fi
  rm -f "$SMOKE_MAN" "$SMOKE_VAL2" /tmp/wubu_reg_p$$_g.out

  # Gate I: Live 2026 Scorecard offline smoke check (Wilson CI95 + domain BPC + delta)
  SMOKE_SC="/tmp/wubu_reg_p$$_scorecard.json"
  SMOKE_HIST="/tmp/wubu_reg_p$$_history.jsonl"
  if python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN"        --offline --n-samples 4 --val-domains smoke="$SMOKE_TXT"        --out "$SMOKE_SC" --history-jsonl "$SMOKE_HIST" >/tmp/wubu_reg_p$$_i.out 2>&1 &&      python3 -c "import json; d=json.load(open('$SMOKE_SC')); assert 'ci95_half_width' in d['benchmarks']['arc_easy'] and 'smoke' in d['domain_bpc']"; then
    gate_pass "Gate I: eval_scorecard.py --offline verified Wilson 95% CI, domain BPC & history JSONL"
  else
    cat /tmp/wubu_reg_p$$_i.out >&2
    gate_fail "Gate I: eval_scorecard.py --offline failed"
  fi
  rm -f "$SMOKE_SC" "$SMOKE_HIST" /tmp/wubu_reg_p$$_i.out

  # Gate J: Wave 3C mmap load, loop sweep, scorecard JSON + budget gate, and journal/KV inspection
  SMOKE_SCJ="/tmp/wubu_reg_p$$_scj.json"
  if "$FAST_BIN" --eval "$SMOKE_CKPT" --val "$SMOKE_TXT" --mmap-load --eval-stride 16 --sweep-loops --scorecard-json "$SMOKE_SCJ" >/tmp/wubu_reg_p$$_j.out 2>&1 &&
     python3 scripts/wubu_ckpt_tool.py inspect "$SMOKE_CKPT" --json >/tmp/wubu_reg_p$$_j2.json &&
     python3 -c "import json; d=json.load(open('/tmp/wubu_reg_p$$_j2.json')); assert d['journal']['committed'] is True; assert d['kv']['vocab_kind']=='byte256'; assert 'cfg_hash' in d['kv'] and 'curvatures' in d['kv']; sc=json.load(open('$SMOKE_SCJ')); assert sc['model']=='WuBu' and sc['params']>0"; then
    gate_pass "Gate J: Wave 3C mmap load, strided loop-sweep, scorecard JSON, journal & KV metadata verified"
  else
    cat /tmp/wubu_reg_p$$_j.out >&2 || true
    gate_fail "Gate J: Wave 3C smoke check failed"
  fi
  rm -f "$SMOKE_SCJ" /tmp/wubu_reg_p$$_j.out /tmp/wubu_reg_p$$_j2.json "$SMOKE_CKPT.journal"

  # Gate K: Wave 4C file_size_bytes verify, 13-gram contamination, domain regression gate, CLI bounds & eval-history JSONL
  SMOKE_W4_HIST="/tmp/wubu_reg_p$$_w4_hist.jsonl"
  SMOKE_W4_SC="/tmp/wubu_reg_p$$_w4_sc.json"
  SMOKE_W4_VAL="/tmp/wubu_reg_p$$_w4_disjoint.txt"
  rm -f "$SMOKE_W4_HIST" "$SMOKE_W4_SC" "$SMOKE_W4_VAL"
  python3 -c "open('$SMOKE_W4_VAL','w').write('Unrelated held-out geometry validation paragraphs 1234567890. '*80)"
  if ! "$FAST_BIN" --train "$SMOKE_TXT" --steps 1 --workers 99 --save /tmp/wubu_reg_p$$_never.wubu >/dev/null 2>&1 &&
     "$FAST_BIN" --train "$SMOKE_TXT" --val "$SMOKE_W4_VAL" --scale tiny --steps 2 --accum-steps 2 --batch 4 --workers 2 --eval-history "$SMOKE_W4_HIST" --save "$SMOKE_CKPT" >/tmp/wubu_reg_p$$_k.out 2>&1 &&
     python3 scripts/wubu_ckpt_tool.py verify "$SMOKE_CKPT" --json | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['healthy'] and d['file_size_ok']" &&
     python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" --offline --n-samples 4 --val-domains smoke="$SMOKE_W4_VAL" --check-contamination "$SMOKE_TXT:$SMOKE_W4_VAL" --domain-regression-tol 0.10 --out "$SMOKE_W4_SC" >>/tmp/wubu_reg_p$$_k.out 2>&1 &&
     python3 -c "import json; d=json.load(open('$SMOKE_W4_SC')); assert d['contamination']['passed'] and d['domain_regression_gate']['passed']; lines=[json.loads(l) for l in open('$SMOKE_W4_HIST') if l.strip()]; assert len(lines)>=1 and 'val_bpc' in lines[0]"; then
    gate_pass "Gate K: Wave 4C CLI bounds, accum-steps, eval-history JSONL, file_size_ok, 13-gram contamination & domain regression gate verified"
  else
    cat /tmp/wubu_reg_p$$_k.out >&2 || true
    gate_fail "Gate K: Wave 4C verification failed"
  fi
  rm -f "$SMOKE_W4_HIST" "$SMOKE_W4_SC" "$SMOKE_W4_VAL" /tmp/wubu_reg_p$$_k.out /tmp/wubu_reg_p$$_never.wubu
  # Gate L: Wave 5C Multi-Basin Parquet Router, 2026 NIAH/RULER/Code-Math Scorecard, and Checkpoint Prune/Provenance
  SMOKE_W5_SC="/tmp/wubu_reg_p$$_w5_sc.json"
  SMOKE_W5_DIR="/tmp/wubu_reg_p$$_w5_prune"
  rm -rf "$SMOKE_W5_SC" "$SMOKE_W5_DIR"
  mkdir -p "$SMOKE_W5_DIR"
  cp "$SMOKE_CKPT" "$SMOKE_W5_DIR/c1.wubu" && cp "$SMOKE_CKPT" "$SMOKE_W5_DIR/c2.wubu" && cp "$SMOKE_CKPT" "$SMOKE_W5_DIR/c3.wubu"
  if python3 scripts/stream_parquet.py --basin-profile agi_mix --dry-run-mix 500 --seed 42 >/tmp/wubu_reg_p$$_l1.json 2>&1 &&
     python3 -c "import json; d=json.load(open('/tmp/wubu_reg_p$$_l1.json')); assert len(d['counts'])==6 and sum(d['counts'].values())==500" &&
     python3 scripts/eval_scorecard.py --self-test >/tmp/wubu_reg_p$$_l2.json 2>&1 &&
     python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" --offline --benchmarks long_context --n-samples 3 --niah-probe-bytes 256 --out "$SMOKE_W5_SC" >/tmp/wubu_reg_p$$_l3.out 2>&1 &&
     python3 -c "import json; d=json.load(open('$SMOKE_W5_SC')); assert set(d['benchmarks'].keys())=={'niah_single','niah_multi','ruler_reasoning','longbench_code_math'} and d['tokenizer_hygiene']['bytes_per_token']==1.0" &&
     python3 scripts/wubu_ckpt_tool.py inspect "$SMOKE_CKPT" --json | python3 -c "import json,sys; kv=json.load(sys.stdin)['kv']; assert kv['format_rev']==1 and kv['endian']==16909060 and 'crc32c_tensors' in kv and 'build_id' in kv" &&
     python3 scripts/wubu_ckpt_tool.py prune --dir "$SMOKE_W5_DIR" --keep 2 --json | python3 -c "import json,sys; d=json.load(sys.stdin); assert len(d['kept'])==2 and len(d['removed'])==1"; then
    gate_pass "Gate L: Wave 5C Multi-Basin Router, 2026 NIAH/RULER/Code-Math Scorecard, Provenance KVs & Prune verified"
  else
    cat /tmp/wubu_reg_p$$_l1.json /tmp/wubu_reg_p$$_l2.json /tmp/wubu_reg_p$$_l3.out >&2 2>/dev/null || true
    gate_fail "Gate L: Wave 5C verification failed"
  fi
  rm -rf "$SMOKE_W5_SC" "$SMOKE_W5_DIR" /tmp/wubu_reg_p$$_l1.json /tmp/wubu_reg_p$$_l2.json /tmp/wubu_reg_p$$_l3.out
  rm -f "$SMOKE_TXT" "$SMOKE_CKPT" /tmp/wubu_reg_p$$_smoke.out
else
  tail -n 20 /tmp/wubu_reg_p$$_vfast.out >&2
  gate_fail "Gate E: fast binary build failed"
fi
rm -f /tmp/wubu_reg_p$$_vfast.out

# Gate H: stream_parquet.py Domain 04 offline self-test (quality filter, MinHash dedup, DoReMi, anneal, DRR)
if python3 scripts/stream_parquet.py --self-test >/tmp/wubu_reg_p$$_h.out 2>&1; then
  gate_pass "Gate H: stream_parquet.py --self-test passed (QualityFilter, MinHash LSH dedup, DoReMi, Anneal, DRR)"
else
  cat /tmp/wubu_reg_p$$_h.out >&2
  gate_fail "Gate H: stream_parquet.py --self-test failed"
fi
rm -f /tmp/wubu_reg_p$$_h.out

# Gate M: Wave 6A Omni modality-bundle surgery (OMNI-110) + Omni Intelligence Scorecard (OMNI-121)
if python3 scripts/wubu_ckpt_tool.py omni-verify /tmp/test_wubu_wave6a_src.wubuomni --json >/tmp/wubu_reg_p$$_m.json 2>&1 &&
   python3 -c "import json; d=json.load(open('/tmp/wubu_reg_p$$_m.json')); assert d['healthy'] and d['n_tensors']==2" &&
   python3 scripts/wubu_ckpt_tool.py omni-extract /tmp/test_wubu_wave6a_src.wubuomni --modality image --out /tmp/test_wubu_wave6a_extract_gate.wubuomni >/dev/null 2>&1 &&
   python3 scripts/wubu_ckpt_tool.py omni-graft --dst /tmp/test_wubu_wave6a_dst.wubuomni --src /tmp/test_wubu_wave6a_src.wubuomni --modality image --out /tmp/test_wubu_wave6a_graft_gate.wubuomni >/dev/null 2>&1 &&
   python3 scripts/wubu_ckpt_tool.py omni-diff /tmp/test_wubu_wave6a_dst.wubuomni /tmp/test_wubu_wave6a_graft_gate.wubuomni --json >/tmp/wubu_reg_p$$_m2.json 2>&1 &&
   python3 -c "import json; d=json.load(open('/tmp/wubu_reg_p$$_m2.json')); assert d['added']==['mod.vision_zephyr.stem'] and not d['removed']" &&
   python3 scripts/eval_scorecard.py --omni-self-test >/tmp/wubu_reg_p$$_m3.json 2>&1 &&
   python3 -c "import json; d=json.load(open('/tmp/wubu_reg_p$$_m3.json')); assert d['omni_self_test']=='PASS'"; then
  gate_pass "Gate M: Wave 6A Omni modality bundle surgery (verify/extract/graft/diff) & Omni Intelligence Scorecard self-test passed"
else
  cat /tmp/wubu_reg_p$$_m.json /tmp/wubu_reg_p$$_m2.json /tmp/wubu_reg_p$$_m3.json >&2 2>/dev/null || true
  gate_fail "Gate M: Wave 6A Omni surgery or Omni Intelligence Scorecard failed"
fi
rm -f /tmp/wubu_reg_p$$_m.json /tmp/wubu_reg_p$$_m2.json /tmp/wubu_reg_p$$_m3.json /tmp/test_wubu_wave6a_extract_gate.wubuomni /tmp/test_wubu_wave6a_graft_gate.wubuomni

# Gate N0: All public include/wubu_*.h headers compile together in one C11 TU
if ./scripts/check_all_headers.sh >/tmp/wubu_reg_p$$_gate_n_$$0.out 2>&1; then
  gate_pass "Gate N0: All include/wubu_*.h headers compile together in one C11 TU (-Wall -Wextra -Werror)"
else
  cat /tmp/wubu_reg_p$$_gate_n_$$0.out >&2
  gate_fail "Gate N0: Public headers do not compile together in a single TU"
fi
rm -f /tmp/wubu_reg_p$$_gate_n_$$0.out

# Gate N: Compile and run ALL C11 test suites under -O2 -Wall -Wextra -Werror with zero warnings
GATE_N_DIR="/tmp/wubu_reg_p$$_gate_n_$$"
rm -rf "$GATE_N_DIR"
mkdir -p "$GATE_N_DIR/mod"
GATE_N_OK=1
GATE_N_COUNT=0
GATE_N_EXPECTED="$(find tests -maxdepth 1 -name 'test_*.c' | wc -l | tr -d ' ')"
for src in src/*.c; do
  base="$(basename "$src" .c)"
  case "$base" in main|wubu_main) continue ;; esac
    OPT_F="-O2"; case "$src" in *bitball*) OPT_F="-O3 -march=native" ;; esac
  if ! gcc -std=c11 $OPT_F -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
       -c "$src" -o "$GATE_N_DIR/mod/$base.o" >"$GATE_N_DIR/compile.log" 2>&1; then
    echo "Gate N: module compile failed: $src" >&2
    cat "$GATE_N_DIR/compile.log" >&2
    GATE_N_OK=0
    break
  fi
  if grep -qi 'warning:' "$GATE_N_DIR/compile.log"; then
    echo "Gate N: compiler warning in $src" >&2
    cat "$GATE_N_DIR/compile.log" >&2
    GATE_N_OK=0
    break
  fi
done
if [ "$GATE_N_OK" -eq 1 ]; then
  for tsrc in tests/test_*.c; do
    tname="$(basename "$tsrc" .c)"
    tbin="$GATE_N_DIR/$tname"
    OPT_F="-O2"; case "$tsrc" in *bitball*) OPT_F="-O3 -march=native" ;; esac
    if ! gcc -std=c11 $OPT_F -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
         "$tsrc" "$GATE_N_DIR"/mod/*.o -o "$tbin" -lm -lpthread \
         >"$GATE_N_DIR/compile.log" 2>&1; then
      echo "Gate N: test compile failed: $tsrc" >&2
      cat "$GATE_N_DIR/compile.log" >&2
      GATE_N_OK=0
      break
    fi
    if grep -qi 'warning:' "$GATE_N_DIR/compile.log"; then
      echo "Gate N: compiler warning in $tsrc" >&2
      cat "$GATE_N_DIR/compile.log" >&2
      GATE_N_OK=0
      break
    fi
    if ! "$tbin" >"$GATE_N_DIR/$tname.log" 2>&1; then
      echo "Gate N: test FAILED: $tname" >&2
      tail -n 20 "$GATE_N_DIR/$tname.log" >&2
      GATE_N_OK=0
      break
    fi
    GATE_N_COUNT=$((GATE_N_COUNT + 1))
  done
fi
if [ "$GATE_N_OK" -eq 1 ] && [ "$GATE_N_EXPECTED" -ge 13 ] && [ "$GATE_N_COUNT" -eq "$GATE_N_EXPECTED" ]; then
  gate_pass "Gate N: All $GATE_N_COUNT C11 test suites compiled (-O2 -Wall -Wextra -Werror, 0 warnings) and passed"
else
  gate_fail "Gate N: Test suite gate failed ($GATE_N_COUNT/$GATE_N_EXPECTED suites passed)"
fi
rm -rf "$GATE_N_DIR"

# Gate O: End-to-end wubu_fast training quality gate (200 deterministic steps)
GATE_O_DIR="/tmp/wubu_reg_p$$_gate_o"
rm -rf "$GATE_O_DIR"
mkdir -p "$GATE_O_DIR"
python3 - "$GATE_O_DIR" <<'PYEOF'
import random, sys
out = sys.argv[1]
rng = random.Random(42)
vocab = ["wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train"]
lines = [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(400)]
with open(out + "/train.txt", "w") as f:
    f.write("\n".join(lines[:300]))
with open(out + "/val.txt", "w") as f:
    f.write("\n".join(lines[300:]))
PYEOF
if make -j"$NPROC" wubu-fast >"$GATE_O_DIR/build.log" 2>&1 && \
   "$FAST_BIN" --train "$GATE_O_DIR/train.txt" --val "$GATE_O_DIR/val.txt" --scale tiny \
     --steps 200 --batch 4 --workers 2 --seed 42 --save "$GATE_O_DIR/model.wubu" \
     >"$GATE_O_DIR/train.log" 2>&1 && \
   "$FAST_BIN" --eval "$GATE_O_DIR/model.wubu" --val "$GATE_O_DIR/val.txt" \
     >"$GATE_O_DIR/eval.log" 2>&1; then
  if GATE_O_SUMMARY="$(python3 - "$GATE_O_DIR/train.log" "$GATE_O_DIR/eval.log" <<'PYEOF'
import math, re, sys

train_txt = open(sys.argv[1], errors="ignore").read()
eval_txt = open(sys.argv[2], errors="ignore").read()

if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", train_txt + "\n" + eval_txt, re.I):
    print("ERROR: NaN/Inf detected in training transcript", file=sys.stderr)
    sys.exit(1)

bpcs = [float(m.group(1)) for m in re.finditer(r"\bval\s+[0-9.]+\s*\(\s*([0-9.]+)\s*BPC", train_txt)]
m_eval = re.search(r"OVERALL val[^\n]*BPC=([0-9.]+)", eval_txt)
if not bpcs or not m_eval:
    print("ERROR: could not parse BPC figures", file=sys.stderr)
    sys.exit(1)
first_bpc = bpcs[0]
final_bpc = float(m_eval.group(1))
drop = first_bpc - final_bpc
if drop < 0.15:
    print(f"ERROR: BPC drop {drop:.4f} < 0.15 (first={first_bpc:.4f}, final={final_bpc:.4f})", file=sys.stderr)
    sys.exit(1)

bn2 = [float(x) for x in re.findall(r"\bbn2=([0-9.]+)", train_txt)]
bn2 += [float(x) for x in re.findall(r"\bmax_bn2=([0-9.]+)", eval_txt)]
if not bn2:
    print("ERROR: could not parse bn2 values", file=sys.stderr)
    sys.exit(1)
max_bn2 = max(bn2)
if max_bn2 >= 0.80:
    print(f"ERROR: interior ball closure violated: max_bn2={max_bn2:.4f} >= 0.80", file=sys.stderr)
    sys.exit(1)
if "escaped-ball" in train_txt or "escaped-ball" in eval_txt:
    print("ERROR: escaped-ball alarm raised", file=sys.stderr)
    sys.exit(1)

m_tps = re.search(r"\[WuBu\] Done![^\n]*\(([0-9.]+)\s*tok/s\)", train_txt)
if not m_tps:
    m_tps = re.search(r"([0-9.]+)\s*tok/s", train_txt)
if not m_tps:
    print("ERROR: no throughput measurement found", file=sys.stderr)
    sys.exit(1)
throughput = float(m_tps.group(1))
if not math.isfinite(throughput) or throughput <= 0.0:
    print(f"ERROR: invalid throughput {throughput}", file=sys.stderr)
    sys.exit(1)

if "steps=200" not in train_txt:
    print("ERROR: training did not complete 200 steps", file=sys.stderr)
    sys.exit(1)

print(f"200-step training: BPC {first_bpc:.4f} -> {final_bpc:.4f} (drop {drop:.4f} >= 0.15), "
      f"max_bn2={max_bn2:.4f} < 0.80, throughput={throughput:.1f} tok/s")
PYEOF
  )"; then
    echo "  $GATE_O_SUMMARY"
    gate_pass "Gate O: $GATE_O_SUMMARY"
  else
    gate_fail "Gate O: 200-step training quality validation failed"
  fi
else
  [ -f "$GATE_O_DIR/train.log" ] && tail -n 10 "$GATE_O_DIR/train.log" >&2 || true
  gate_fail "Gate O: wubu_fast 200-step training/eval run failed"
fi
LIVE_BOARD_CKPT="${REG_TMP}/live_board.wubu"
if [ -f "$GATE_O_DIR/model.wubu" ]; then
  cp "$GATE_O_DIR/model.wubu" "$LIVE_BOARD_CKPT"
fi
rm -rf "$GATE_O_DIR"

# Gate P: Strict numeric engineering standards + Qwen-standard evaluation harness
GATE_P_DIR="${REG_TMP}/wubu_reg_gate_p"
rm -rf "$GATE_P_DIR"
mkdir -p "$GATE_P_DIR"
python3 - "$GATE_P_DIR" <<'PYEOF'
import random, sys
out = sys.argv[1]
rng = random.Random(2026)
vocab = ["wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train", "eval", "math"]
lines = [" ".join(rng.choice(vocab) for _ in range(16)) for _ in range(250)]
with open(out + "/train.txt", "w") as handle:
    handle.write("\n".join(lines[:200]))
with open(out + "/val.txt", "w") as handle:
    handle.write("\n".join(lines[200:]))
PYEOF
GATE_P_OK=1
if ! make -j"$NPROC" test_standards_gate >"$GATE_P_DIR/build.log" 2>&1; then
  GATE_P_OK=0
elif ! ./test_standards_gate >"$GATE_P_DIR/standards.log" 2>&1; then
  GATE_P_OK=0
elif ! python3 scripts/wubu_qwen_eval.py --self-test >"$GATE_P_DIR/qwen_selftest.json" 2>&1; then
  GATE_P_OK=0
elif ! "$FAST_BIN" --train "$GATE_P_DIR/train.txt" --val "$GATE_P_DIR/val.txt" --scale tiny \
     --steps 2 --batch 4 --workers 2 --seed 42 --save "$GATE_P_DIR/model.wubu" \
     >"$GATE_P_DIR/train.log" 2>&1; then
  GATE_P_OK=0
elif ! python3 scripts/wubu_qwen_eval.py --checkpoint "$GATE_P_DIR/model.wubu" --bin "$FAST_BIN" \
     --fast --tasks mmlu,gsm8k,humaneval,multipl_e,crux_o,mgsm,include,ifeval,bfcl_v3,ruler_1m_niah,omni_audio_probe,omni_vision_probe \
     --train-data "$GATE_P_DIR/train.txt" --omni-checkpoint "$GATE_P_DIR/model.wubu" \
     --out "$GATE_P_DIR/qwen_eval.json" >"$GATE_P_DIR/qwen_eval.log" 2>&1; then
  GATE_P_OK=0
elif ! python3 - "$GATE_P_DIR/qwen_eval.json" "$GATE_P_DIR" <<'PYEOF'
import argparse, importlib.util, json, os, sys

report = json.load(open(sys.argv[1]))
gate_dir = sys.argv[2]
benchmarks = report["benchmarks"]
tasks = ("mmlu", "gsm8k", "humaneval", "multipl_e", "crux_o", "mgsm",
         "include", "ifeval", "bfcl_v3", "ruler_1m_niah")
for task in tasks:
    assert task in benchmarks and benchmarks[task]["n"] > 0, "missing benchmark: " + task
for task in ("mmlu", "multipl_e", "crux_o", "mgsm", "include"):
    assert "ci95_half_width" in benchmarks[task], "Wilson CI missing: " + task
for task in ("multipl_e", "crux_o", "mgsm", "include"):
    assert benchmarks[task]["gap_pp"]["Qwen3-0.6B-Base"] is not None, "gap missing: " + task
assert report["contamination"]["enabled"] is True, "contamination audit not enabled"
assert report["contamination"]["passed"] is True, "contamination audit failed"
assert report["omni_zero_degradation"]["passed"] is True, "omni zero-degradation failed"
assert benchmarks["omni_audio_probe"]["passed"] is True, "omni audio probe failed"
assert benchmarks["omni_vision_probe"]["passed"] is True, "omni vision probe failed"
assert report["omni_live_probes"]["runnable_omni_benchmark_count"] >= 2, "omni runnable probe count missing"
gap = benchmarks["mmlu"]["gap_pp"]["Qwen3-0.6B-Base"]
assert gap is not None, "Qwen3-0.6B gap missing"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

qwen = _load("qwen_eval", "scripts/wubu_qwen_eval.py")
stream = _load("stream_parquet", "scripts/stream_parquet.py")
base = [k for k, v in qwen.QWEN3_0_6B_BASE.items() if v is not None]
assert len(base) == 15 and all(k in qwen.TASK_SPECS for k in base), \
    "not all 15 Qwen3-0.6B-Base benchmarks are runnable"

namespace = argparse.Namespace(ruler_context_bytes=2048)
decontam_tasks = ("mmlu", "multi_if", "polymath", "gsm8k", "math", "multipl_e",
                  "crux_o", "mgsm", "include", "mmmlu")
items_by_task = {task: qwen.load_offline_items(task, 16, namespace) for task in decontam_tasks}
ngram_path = os.path.join(gate_dir, "eval_ngrams.json")
qwen.write_ngram_export(ngram_path, items_by_task)
decontam = stream.BenchmarkDecontaminationFilter.from_ngram_file(ngram_path)
train_docs = []
for task, items in items_by_task.items():
    for item in items:
        pieces = [item.get("prompt", "")]
        pieces.extend(str(choice) for choice in item.get("choices", []))
        train_docs.append("\n".join(pieces))
clean_docs = ["An unrelated essay about ocean currents and coastal weather patterns." * 4
              for _ in range(8)]
filtered = [doc for doc in train_docs + clean_docs if decontam.accept(doc)]
assert decontam.dropped >= len(train_docs), "decontamination filter dropped too few documents"
assert decontam.char_hits > 0 and decontam.word_hits > 0, "char+word 13-gram hits not both active"
filtered_path = os.path.join(gate_dir, "decontam_train.txt")
with open(filtered_path, "w", encoding="utf-8") as handle:
    handle.write("\n\n".join(filtered) + "\n")
auditor = qwen.ContaminationAuditor([filtered_path])
hits = sum(qwen.audit_items(auditor, items)["ngram13_hits"] for items in items_by_task.values())
assert hits == 0, "decontaminated stream still has %d 13-gram hits" % hits
raw_path = os.path.join(gate_dir, "raw_train.txt")
with open(raw_path, "w", encoding="utf-8") as handle:
    handle.write("\n\n".join(train_docs + clean_docs) + "\n")
raw_auditor = qwen.ContaminationAuditor([raw_path])
raw_hits = sum(qwen.audit_items(raw_auditor, items)["ngram13_hits"]
               for items in items_by_task.values())
assert raw_hits > 0, "unfiltered control stream had no contamination hits"
print("Gate P JSON + 13-gram decontamination round-trip OK (raw=%d -> filtered=0)" % raw_hits)
PYEOF
then
  GATE_P_OK=0
fi
if [ "$GATE_P_OK" -eq 1 ]; then
  gate_pass "Gate P: numeric standards gate (38 checks) + wubu_qwen_eval.py --self-test + offline fast report (15/15 Qwen3 benchmarks, Wilson CI, 13-gram audit, Omni zero-degradation, Qwen3-0.6B gap) + char/word 13-gram decontamination round-trip verified"
else
  for log in build.log standards.log qwen_selftest.json train.log qwen_eval.log; do
    [ -f "$GATE_P_DIR/$log" ] && tail -n 15 "$GATE_P_DIR/$log" >&2
  done
  gate_fail "Gate P: numeric standards or Qwen evaluation harness verification failed"
fi
rm -rf "$GATE_P_DIR"

# Gate Q: Lexicon honesty, script regression safety, CLI bounds, prune step ordering and zombie scoping
GATE_Q_DIR="/tmp/wubu_reg_p$$_gate_q"
rm -rf "$GATE_Q_DIR"
mkdir -p "$GATE_Q_DIR/repo/checkpoints"
GATE_Q_OK=1

if ! python3 - "$GATE_Q_DIR" <<'PYEOF' >"$GATE_Q_DIR/lexicon.out" 2>&1
import importlib.util, sys
spec = importlib.util.spec_from_file_location("eval_scorecard", "scripts/eval_scorecard.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
real_ratio, _, real_ppl = mod._lexical_analysis(
    "The capital of France is Paris and the history of the Roman Empire.")
gib_ratio, _, gib_ppl = mod._lexical_analysis(
    "cholesterolic metoring zorblax quimtastic flembric snorfle wuggle")
assert real_ratio > 0.80, f"real English ratio {real_ratio:.4f} <= 0.80"
assert gib_ratio < 0.50, f"gibberish ratio {gib_ratio:.4f} >= 0.50"
assert real_ppl < gib_ppl, f"lexicon ppl real={real_ppl} gib={gib_ppl}"
assert len(mod._load_english_lexicon()) >= 2000, "lexicon smaller than 2000 words"
print(f"lexicon real_ratio={real_ratio:.3f} gibberish_ratio={gib_ratio:.3f} real_ppl={real_ppl:.1f} gib_ppl={gib_ppl:.1f}")
PYEOF
then
  GATE_Q_OK=0
fi

set +e
printf 'BROKENBUNDLE' > "$GATE_Q_DIR/bad.wubuomni"
python3 scripts/stream_omni_parquet.py --offline-selftest --limit 4 2>"$GATE_Q_DIR/omni.err" \
  | head -c 64 >/dev/null
OMNI_ARR=("${PIPESTATUS[@]}")
python3 scripts/wubu_ckpt_tool.py omni-inspect "$GATE_Q_DIR/bad.wubuomni" >/dev/null 2>"$GATE_Q_DIR/omni_bad.err"
OMNI_BAD_RC=$?
"$FAST_BIN" --load /dev/null --tokens -5 >/dev/null 2>"$GATE_Q_DIR/cli1.err"
CLI1_RC=$?
"$FAST_BIN" --train /dev/null --steps 1 --top-p 1.5 >/dev/null 2>"$GATE_Q_DIR/cli2.err"
CLI2_RC=$?
"$FAST_BIN" --train /dev/null --steps 1 --ring-kb -5 >/dev/null 2>"$GATE_Q_DIR/cli3.err"
CLI3_RC=$?
"$FAST_BIN" --train /dev/null --steps 1 --dist-world 0 >/dev/null 2>"$GATE_Q_DIR/cli4.err"
CLI4_RC=$?
set -e

if [ "${OMNI_ARR[0]}" -ne 0 ] || grep -qi "BrokenPipeError\|Traceback" "$GATE_Q_DIR/omni.err"; then
  GATE_Q_OK=0
fi
if [ "$OMNI_BAD_RC" -eq 0 ] || grep -qi "Traceback" "$GATE_Q_DIR/omni_bad.err"; then
  GATE_Q_OK=0
fi
if [ "$CLI1_RC" -ne 2 ] || [ "$CLI2_RC" -ne 2 ] || [ "$CLI3_RC" -ne 2 ] || [ "$CLI4_RC" -ne 2 ]; then
  GATE_Q_OK=0
fi

# Prune must keep the checkpoint with the highest step even if its mtime is older.
python3 -c "open('$GATE_Q_DIR/corpus.txt','w').write('wubu hyperbolic geometry training corpus ' * 200)"
if ! "$FAST_BIN" --train "$GATE_Q_DIR/corpus.txt" --scale tiny --steps 2 --batch 2 --workers 1 \
      --save "$GATE_Q_DIR/a.wubu" >/dev/null 2>&1 || \
   ! "$FAST_BIN" --train "$GATE_Q_DIR/corpus.txt" --scale tiny --steps 5 --batch 2 --workers 1 \
      --save "$GATE_Q_DIR/b.wubu" >/dev/null 2>&1; then
  GATE_Q_OK=0
else
  touch -d "2000-01-01" "$GATE_Q_DIR/b.wubu"
  if ! python3 scripts/wubu_ckpt_tool.py prune --dir "$GATE_Q_DIR" --keep 1 --json \
        >"$GATE_Q_DIR/prune.json" 2>&1 || \
     ! python3 - "$GATE_Q_DIR/prune.json" "$GATE_Q_DIR/b.wubu" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert len(d["kept"]) == 1 and d["kept"][0].endswith("b.wubu"), d
assert len(d["removed"]) == 1 and d["removed"][0].endswith("a.wubu"), d
PYEOF
  then
    GATE_Q_OK=0
  fi
fi

WUBU_REPO_DIR="$GATE_Q_DIR/repo" ./scripts/sitrep.sh >"$GATE_Q_DIR/sitrep.out" 2>&1 || true
if ! grep -q '^zombies: 0$' "$GATE_Q_DIR/sitrep.out" || \
   ! grep -q '^system_zombies: ' "$GATE_Q_DIR/sitrep.out" || \
   ! grep -q 'reap_children' scripts/wubu_daemon.sh; then
  GATE_Q_OK=0
fi

if [ "$GATE_Q_OK" -eq 1 ]; then
  gate_pass "Gate Q: Lexicon honesty, Omni streamer SIGPIPE, malformed-input safety, CLI bounds, prune step ordering & daemon zombie scoping verified"
else
  cat "$GATE_Q_DIR/lexicon.out" "$GATE_Q_DIR/omni.err" "$GATE_Q_DIR/omni_bad.err" \
      "$GATE_Q_DIR/cli1.err" "$GATE_Q_DIR/cli2.err" "$GATE_Q_DIR/cli3.err" \
      "$GATE_Q_DIR/cli4.err" "$GATE_Q_DIR/sitrep.out" >&2 2>/dev/null || true
  gate_fail "Gate Q: Lexicon/script/CLI/zombie regression check failed"
fi
rm -rf "$GATE_Q_DIR"


# Gate R: End-to-end CLI integration (real .wubu -> infer modes + BitBall roundtrip + MoE balancing)
if make -j"$NPROC" wubu-fast >/tmp/wubu_reg_p$$_gate_q_build.log 2>&1 && \
   ./scripts/wubu_cli_integration_test.sh "$FAST_BIN" >/tmp/wubu_reg_p$$_gate_q.log 2>&1; then
  gate_pass "Gate R: CLI integration verified (infer-mode chat/ar/mtp/ttc, quantize/eval BitBall roundtrip, MoE CV<0.05 & excess MaxVio<0.15, MLA rank save/load, canvas 2D diffusion)"
else
  tail -n 30 /tmp/wubu_reg_p$$_gate_q.log >&2 || true
  cat /tmp/wubu_reg_p$$_gate_q_build.log >&2 2>/dev/null || true
  gate_fail "Gate R: End-to-end CLI integration failed"
fi
rm -f /tmp/wubu_reg_p$$_gate_q.log /tmp/wubu_reg_p$$_gate_q_build.log


# Gate S: Automated Devil's Advocacy Board + Community Sniff-Test & Anti-Fraud Suite
# Catches boilerplate haystacks, silent fallbacks, stubbed CLI flags, tautological
# tests, and missing sycophancy / meta-linguistic / procedural anti-overfit suites.
GATE_S_DIR="/tmp/wubu_reg_p$$_gate_s"
rm -rf "$GATE_S_DIR"
mkdir -p "$GATE_S_DIR"
BOARD_LIVE_ARGS=()
if [ -s "$LIVE_BOARD_CKPT" ]; then
  BOARD_LIVE_ARGS=(--bin "$FAST_BIN" --checkpoint "$LIVE_BOARD_CKPT")
fi
if python3 scripts/wubu_sniff_tests.py --self-test >"$GATE_S_DIR/sniff.json" 2>&1 && \
   python3 scripts/wubu_devils_advocate.py --self-test --audit-repo \
     ${BOARD_LIVE_ARGS[@]+"${BOARD_LIVE_ARGS[@]}"} >"$GATE_S_DIR/board.json" 2>&1 && \
   python3 - "$GATE_S_DIR/sniff.json" "$GATE_S_DIR/board.json" "$LIVE_BOARD_CKPT" <<'PYEOF'
import json, os, sys
sniff = json.load(open(sys.argv[1]))
board = json.load(open(sys.argv[2]))
live_ckpt = sys.argv[3]
assert sniff.get("passed") is True, "sniff self-test failed"
assert sniff.get("n_checks", 0) >= 18, "sniff self-test coverage too small"
assert board.get("passed") is True, "devils advocate self-test failed"
assert board.get("n_checks", 0) >= 5, "devils advocate self-test coverage too small"
docket = json.load(open("research/devils_advocacy_docket.json"))
assert docket.get("n_charges", 0) >= 28, "docket too small"
assert sum(docket["verdict_counts"].values()) == docket["n_charges"]
required = ("id", "category", "critic_charge", "evidence_path",
            "defender_rebuttal", "rebuttal_numbers", "judge_verdict", "recommended_fix")
for charge in docket["charges"]:
    for field in required:
        assert field in charge, "charge missing " + field
    assert charge["judge_verdict"] in ("CONFIRMED_WEAKNESS", "REBUTTED_WITH_PROOF", "NEEDS_STRONGER_GATE")
if live_ckpt and os.path.isfile(live_ckpt):
    gates = docket.get("sniff_audit", {}).get("model_gates", {})
    assert gates.get("model_backed") is True, "live board did not score the Gate O checkpoint"
    for cid in ("D10", "D11", "D12"):
        charge = next(c for c in docket["charges"] if c["id"] == cid)
        assert charge["rebuttal_numbers"].get("live_model_scored") is True, \
            "%s was not scored against the live checkpoint" % cid
print("Gate S: sniff self-test %d/%d, board self-test %d/%d, docket %s charges %s" % (
    sniff["n_passed"], sniff["n_checks"], board["n_passed"], board["n_checks"],
    docket["n_charges"], json.dumps(docket["verdict_counts"], sort_keys=True)))
PYEOF
then
  gate_pass "Gate S: Devil's Advocacy Board + sniff-test anti-fraud suite self-test and docket schema verified"
else
  cat "$GATE_S_DIR/sniff.json" "$GATE_S_DIR/board.json" >&2 2>/dev/null || true
  gate_fail "Gate S: Devil's Advocacy Board or sniff-test anti-fraud suite failed"
fi
rm -rf "$GATE_S_DIR"

# Gate T: WuBu Swarm & Gap Accelerator self-test (verified closures, zero false
# closures, conflict-free parallel wave locks, prompt generation)
if python3 scripts/wubu_gap_orchestrator.py --self-test >/tmp/wubu_reg_p$$_gate_t.out 2>&1; then
  gate_pass "Gate T: WuBu Gap Orchestrator self-test passed (verified closures, zero false closures, disjoint wave locks)"
else
  cat /tmp/wubu_reg_p$$_gate_t.out >&2
  gate_fail "Gate T: WuBu Gap Orchestrator self-test failed"
fi
rm -f /tmp/wubu_reg_p$$_gate_t.out

echo "=== Regression Eval Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
