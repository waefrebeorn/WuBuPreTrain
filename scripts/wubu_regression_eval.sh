#!/usr/bin/env bash
# WuBu Automated History-to-Evals Regression Gate
# Turns every recurring failure mode from real sessions into a fast, zero-flake check.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

NPROC="$(nproc 2>/dev/null || echo 2)"
STRICT_TIMELESS="${STRICT_TIMELESS:-0}"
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
     --exclude="wubu_regression_eval.sh" >/tmp/wubu_reg_a1.out 2>&1; then
  cat /tmp/wubu_reg_a1.out >&2
  gate_fail "Gate A1: Found forbidden versioned labels"
else
  gate_pass "Gate A1: Zero versioned labels in src/, include/, tests/, scripts/, Makefile"
fi
rm -f /tmp/wubu_reg_a1.out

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
     src/ include/ tests/ >/tmp/wubu_reg_b.out 2>&1; then
  cat /tmp/wubu_reg_b.out >&2
  gate_fail "Gate B: Found hardcoded manifold #define constants"
else
  gate_pass "Gate B: Zero hardcoded manifold #define constants (all configurable via config + CLI)"
fi
rm -f /tmp/wubu_reg_b.out

# Gate C: scripts/stream_parquet.py piped to head -c 4096 exits cleanly (no BrokenPipeError / SIGPIPE crash)
set +e
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  --batch-rows 5 --max-bytes 65536 2>/tmp/wubu_reg_c.err | head -c 4096 >/tmp/wubu_reg_c.out
PS_ARR=("${PIPESTATUS[@]}")
set -e
SP_RC="${PS_ARR[0]}"
SP_BYTES="$(wc -c < /tmp/wubu_reg_c.out)"
if grep -qi "BrokenPipeError\|Traceback" /tmp/wubu_reg_c.err; then
  cat /tmp/wubu_reg_c.err >&2
  gate_fail "Gate C: stream_parquet.py emitted BrokenPipeError/Traceback on pipe close (rc=$SP_RC)"
elif [ "$SP_RC" -eq 0 ] && [ "$SP_BYTES" -eq 4096 ]; then
  gate_pass "Gate C: stream_parquet.py | head -c 4096 exited cleanly (rc=0, 4096 bytes, 0 stderr errors)"
elif grep -qiE "URLError|Temporary failure|timed out|Name or service" /tmp/wubu_reg_c.err; then
  python3 -c "import py_compile; py_compile.compile('scripts/stream_parquet.py', doraise=True)"
  gate_pass "Gate C: stream_parquet.py syntax clean (HF offline in this environment; no BrokenPipeError)"
else
  cat /tmp/wubu_reg_c.err >&2
  gate_fail "Gate C: stream_parquet.py unexpected exit rc=$SP_RC bytes=$SP_BYTES"
fi
rm -f /tmp/wubu_reg_c.err /tmp/wubu_reg_c.out

# Gate D: Zero secrets/tokens in tracked files
SECRET_RE='(ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|keen_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,})'
if git ls-files -z | xargs -0 grep -nE "$SECRET_RE" >/tmp/wubu_reg_d.out 2>&1; then
  cat /tmp/wubu_reg_d.out >&2
  gate_fail "Gate D: Potential secret/token found in tracked files"
else
  gate_pass "Gate D: Zero secrets/tokens (ghp_, hf_, keen_, sk-, xai-, AIza) in tracked files"
fi
rm -f /tmp/wubu_reg_d.out

# Gate F1 & F2: Build with -Werror, run unit tests (incl. self-describing .wubu warm-start partial load),
# and run ASan+UBSan.
if make -j"$NPROC" test >/tmp/wubu_reg_test.out 2>&1; then
  if grep -q "loaded 27/28 tensors, 1 newly initialized, 1 skipped" /tmp/wubu_reg_test.out; then
    gate_pass "Gate F1: make test passed under -Werror + verified self-describing .wubu warm-start partial load"
  else
    tail -n 20 /tmp/wubu_reg_test.out >&2
    gate_fail "Gate F1: make test passed but warm-start partial load line missing"
  fi
else
  tail -n 30 /tmp/wubu_reg_test.out >&2
  gate_fail "Gate F1: make test failed"
fi
rm -f /tmp/wubu_reg_test.out

if make -j"$NPROC" san >/tmp/wubu_reg_san.out 2>&1; then
  gate_pass "Gate F2: make san (ASan + UBSan) passed 100% clean"
else
  tail -n 30 /tmp/wubu_reg_san.out >&2
  gate_fail "Gate F2: make san failed"
fi
rm -f /tmp/wubu_reg_san.out

# Gate E: Fast smoke test (interior ball closure max_bn2 < 0.80 + distinct curvatures across shells)
FAST_BIN="./wubu_fast"
FAST_TGT="wubu-fast"
if make -j"$NPROC" "$FAST_TGT" >/tmp/wubu_reg_vfast.out 2>&1; then
  SMOKE_TXT="/tmp/wubu_reg_smoke_corpus.txt"
  SMOKE_CKPT="/tmp/wubu_reg_smoke.wubu"
  python3 -c "
s = 'WuBu nested Poincare ball hyperbolic geometry recursive self improvement C11 pretraining. ' * 200
open('$SMOKE_TXT', 'w').write(s)
"
  "$FAST_BIN" --train "$SMOKE_TXT" --val "$SMOKE_TXT" --scale tiny --steps 20 --batch 4 --workers 2 \
    --seed 42 --save "$SMOKE_CKPT" >/tmp/wubu_reg_smoke.out 2>&1
  if python3 - /tmp/wubu_reg_smoke.out <<'PYEOF'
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
  SMOKE_MAN="/tmp/wubu_reg_smoke.manifest.json"
  SMOKE_VAL2="/tmp/wubu_reg_smoke_disjoint.txt"
  python3 -c "open('$SMOKE_VAL2','w').write('Completely separate held out validation strings alpha beta gamma delta. '*80)"
  if python3 scripts/wubu_ckpt_tool.py verify "$SMOKE_CKPT" >/tmp/wubu_reg_g.out 2>&1 &&      python3 scripts/wubu_ckpt_tool.py manifest "$SMOKE_CKPT" --write "$SMOKE_MAN" >>/tmp/wubu_reg_g.out 2>&1 &&      python3 scripts/wubu_ckpt_tool.py manifest "$SMOKE_CKPT" --verify "$SMOKE_MAN" >>/tmp/wubu_reg_g.out 2>&1 &&      python3 scripts/wubu_ckpt_tool.py overlap --train "$SMOKE_TXT" --val "$SMOKE_VAL2" >>/tmp/wubu_reg_g.out 2>&1; then
    gate_pass "Gate G: wubu_ckpt_tool.py verify + SHA-256 manifest seal/verify + overlap check passed"
  else
    cat /tmp/wubu_reg_g.out >&2
    gate_fail "Gate G: wubu_ckpt_tool.py failed"
  fi
  rm -f "$SMOKE_MAN" "$SMOKE_VAL2" /tmp/wubu_reg_g.out

  # Gate I: Live 2026 Scorecard offline smoke check (Wilson CI95 + domain BPC + delta)
  SMOKE_SC="/tmp/wubu_reg_scorecard.json"
  SMOKE_HIST="/tmp/wubu_reg_history.jsonl"
  if python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN"        --offline --n-samples 4 --val-domains smoke="$SMOKE_TXT"        --out "$SMOKE_SC" --history-jsonl "$SMOKE_HIST" >/tmp/wubu_reg_i.out 2>&1 &&      python3 -c "import json; d=json.load(open('$SMOKE_SC')); assert 'ci95_half_width' in d['benchmarks']['arc_easy'] and 'smoke' in d['domain_bpc']"; then
    gate_pass "Gate I: eval_scorecard.py --offline verified Wilson 95% CI, domain BPC & history JSONL"
  else
    cat /tmp/wubu_reg_i.out >&2
    gate_fail "Gate I: eval_scorecard.py --offline failed"
  fi
  rm -f "$SMOKE_SC" "$SMOKE_HIST" /tmp/wubu_reg_i.out

  # Gate J: Wave 3C mmap load, loop sweep, scorecard JSON + budget gate, and journal/KV inspection
  SMOKE_SCJ="/tmp/wubu_reg_scj.json"
  if "$FAST_BIN" --eval "$SMOKE_CKPT" --val "$SMOKE_TXT" --mmap-load --eval-stride 16 --sweep-loops --scorecard-json "$SMOKE_SCJ" >/tmp/wubu_reg_j.out 2>&1 &&
     python3 scripts/wubu_ckpt_tool.py inspect "$SMOKE_CKPT" --json >/tmp/wubu_reg_j2.json &&
     python3 -c "import json; d=json.load(open('/tmp/wubu_reg_j2.json')); assert d['journal']['committed'] is True; assert d['kv']['vocab_kind']=='byte256'; assert 'cfg_hash' in d['kv'] and 'curvatures' in d['kv']; sc=json.load(open('$SMOKE_SCJ')); assert sc['model']=='WuBu' and sc['params']>0"; then
    gate_pass "Gate J: Wave 3C mmap load, strided loop-sweep, scorecard JSON, journal & KV metadata verified"
  else
    cat /tmp/wubu_reg_j.out >&2 || true
    gate_fail "Gate J: Wave 3C smoke check failed"
  fi
  rm -f "$SMOKE_SCJ" /tmp/wubu_reg_j.out /tmp/wubu_reg_j2.json "$SMOKE_CKPT.journal"

  # Gate K: Wave 4C file_size_bytes verify, 13-gram contamination, domain regression gate, CLI bounds & eval-history JSONL
  SMOKE_W4_HIST="/tmp/wubu_reg_w4_hist.jsonl"
  SMOKE_W4_SC="/tmp/wubu_reg_w4_sc.json"
  SMOKE_W4_VAL="/tmp/wubu_reg_w4_disjoint.txt"
  rm -f "$SMOKE_W4_HIST" "$SMOKE_W4_SC" "$SMOKE_W4_VAL"
  python3 -c "open('$SMOKE_W4_VAL','w').write('Unrelated held-out geometry validation paragraphs 1234567890. '*80)"
  if ! "$FAST_BIN" --train "$SMOKE_TXT" --steps 1 --workers 99 --save /tmp/wubu_reg_never.wubu >/dev/null 2>&1 &&
     "$FAST_BIN" --train "$SMOKE_TXT" --val "$SMOKE_W4_VAL" --scale tiny --steps 2 --accum-steps 2 --batch 4 --workers 2 --eval-history "$SMOKE_W4_HIST" --save "$SMOKE_CKPT" >/tmp/wubu_reg_k.out 2>&1 &&
     python3 scripts/wubu_ckpt_tool.py verify "$SMOKE_CKPT" --json | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['healthy'] and d['file_size_ok']" &&
     python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" --offline --n-samples 4 --val-domains smoke="$SMOKE_W4_VAL" --check-contamination "$SMOKE_TXT:$SMOKE_W4_VAL" --domain-regression-tol 0.10 --out "$SMOKE_W4_SC" >>/tmp/wubu_reg_k.out 2>&1 &&
     python3 -c "import json; d=json.load(open('$SMOKE_W4_SC')); assert d['contamination']['passed'] and d['domain_regression_gate']['passed']; lines=[json.loads(l) for l in open('$SMOKE_W4_HIST') if l.strip()]; assert len(lines)>=1 and 'val_bpc' in lines[0]"; then
    gate_pass "Gate K: Wave 4C CLI bounds, accum-steps, eval-history JSONL, file_size_ok, 13-gram contamination & domain regression gate verified"
  else
    cat /tmp/wubu_reg_k.out >&2 || true
    gate_fail "Gate K: Wave 4C verification failed"
  fi
  rm -f "$SMOKE_W4_HIST" "$SMOKE_W4_SC" "$SMOKE_W4_VAL" /tmp/wubu_reg_k.out /tmp/wubu_reg_never.wubu
  # Gate L: Wave 5C Multi-Basin Parquet Router, 2026 NIAH/RULER/Code-Math Scorecard, and Checkpoint Prune/Provenance
  SMOKE_W5_SC="/tmp/wubu_reg_w5_sc.json"
  SMOKE_W5_DIR="/tmp/wubu_reg_w5_prune"
  rm -rf "$SMOKE_W5_SC" "$SMOKE_W5_DIR"
  mkdir -p "$SMOKE_W5_DIR"
  cp "$SMOKE_CKPT" "$SMOKE_W5_DIR/c1.wubu" && cp "$SMOKE_CKPT" "$SMOKE_W5_DIR/c2.wubu" && cp "$SMOKE_CKPT" "$SMOKE_W5_DIR/c3.wubu"
  if python3 scripts/stream_parquet.py --basin-profile agi_mix --dry-run-mix 500 --seed 42 >/tmp/wubu_reg_l1.json 2>&1 &&
     python3 -c "import json; d=json.load(open('/tmp/wubu_reg_l1.json')); assert len(d['counts'])==6 and sum(d['counts'].values())==500" &&
     python3 scripts/eval_scorecard.py --self-test >/tmp/wubu_reg_l2.json 2>&1 &&
     python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" --offline --benchmarks long_context --n-samples 3 --niah-probe-bytes 256 --out "$SMOKE_W5_SC" >/tmp/wubu_reg_l3.out 2>&1 &&
     python3 -c "import json; d=json.load(open('$SMOKE_W5_SC')); assert set(d['benchmarks'].keys())=={'niah_single','niah_multi','ruler_reasoning','longbench_code_math'} and d['tokenizer_hygiene']['bytes_per_token']==1.0" &&
     python3 scripts/wubu_ckpt_tool.py inspect "$SMOKE_CKPT" --json | python3 -c "import json,sys; kv=json.load(sys.stdin)['kv']; assert kv['format_rev']==1 and kv['endian']==16909060 and 'crc32c_tensors' in kv and 'build_id' in kv" &&
     python3 scripts/wubu_ckpt_tool.py prune --dir "$SMOKE_W5_DIR" --keep 2 --json | python3 -c "import json,sys; d=json.load(sys.stdin); assert len(d['kept'])==2 and len(d['removed'])==1"; then
    gate_pass "Gate L: Wave 5C Multi-Basin Router, 2026 NIAH/RULER/Code-Math Scorecard, Provenance KVs & Prune verified"
  else
    cat /tmp/wubu_reg_l1.json /tmp/wubu_reg_l2.json /tmp/wubu_reg_l3.out >&2 2>/dev/null || true
    gate_fail "Gate L: Wave 5C verification failed"
  fi
  rm -rf "$SMOKE_W5_SC" "$SMOKE_W5_DIR" /tmp/wubu_reg_l1.json /tmp/wubu_reg_l2.json /tmp/wubu_reg_l3.out
  rm -f "$SMOKE_TXT" "$SMOKE_CKPT" /tmp/wubu_reg_smoke.out
else
  tail -n 20 /tmp/wubu_reg_vfast.out >&2
  gate_fail "Gate E: fast binary build failed"
fi
rm -f /tmp/wubu_reg_vfast.out

# Gate H: stream_parquet.py Domain 04 offline self-test (quality filter, MinHash dedup, DoReMi, anneal, DRR)
if python3 scripts/stream_parquet.py --self-test >/tmp/wubu_reg_h.out 2>&1; then
  gate_pass "Gate H: stream_parquet.py --self-test passed (QualityFilter, MinHash LSH dedup, DoReMi, Anneal, DRR)"
else
  cat /tmp/wubu_reg_h.out >&2
  gate_fail "Gate H: stream_parquet.py --self-test failed"
fi
rm -f /tmp/wubu_reg_h.out

# Gate M: Wave 6A Omni modality-bundle surgery (OMNI-110) + Omni Intelligence Scorecard (OMNI-121)
if python3 scripts/wubu_ckpt_tool.py omni-verify /tmp/test_wubu_wave6a_src.wubuomni --json >/tmp/wubu_reg_m.json 2>&1 &&
   python3 -c "import json; d=json.load(open('/tmp/wubu_reg_m.json')); assert d['healthy'] and d['n_tensors']==2" &&
   python3 scripts/wubu_ckpt_tool.py omni-extract /tmp/test_wubu_wave6a_src.wubuomni --modality image --out /tmp/test_wubu_wave6a_extract_gate.wubuomni >/dev/null 2>&1 &&
   python3 scripts/wubu_ckpt_tool.py omni-graft --dst /tmp/test_wubu_wave6a_dst.wubuomni --src /tmp/test_wubu_wave6a_src.wubuomni --modality image --out /tmp/test_wubu_wave6a_graft_gate.wubuomni >/dev/null 2>&1 &&
   python3 scripts/wubu_ckpt_tool.py omni-diff /tmp/test_wubu_wave6a_dst.wubuomni /tmp/test_wubu_wave6a_graft_gate.wubuomni --json >/tmp/wubu_reg_m2.json 2>&1 &&
   python3 -c "import json; d=json.load(open('/tmp/wubu_reg_m2.json')); assert d['added']==['mod.vision_zephyr.stem'] and not d['removed']" &&
   python3 scripts/eval_scorecard.py --omni-self-test >/tmp/wubu_reg_m3.json 2>&1 &&
   python3 -c "import json; d=json.load(open('/tmp/wubu_reg_m3.json')); assert d['omni_self_test']=='PASS'"; then
  gate_pass "Gate M: Wave 6A Omni modality bundle surgery (verify/extract/graft/diff) & Omni Intelligence Scorecard self-test passed"
else
  cat /tmp/wubu_reg_m.json /tmp/wubu_reg_m2.json /tmp/wubu_reg_m3.json >&2 2>/dev/null || true
  gate_fail "Gate M: Wave 6A Omni surgery or Omni Intelligence Scorecard failed"
fi
rm -f /tmp/wubu_reg_m.json /tmp/wubu_reg_m2.json /tmp/wubu_reg_m3.json /tmp/test_wubu_wave6a_extract_gate.wubuomni /tmp/test_wubu_wave6a_graft_gate.wubuomni

echo "=== Regression Eval Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
