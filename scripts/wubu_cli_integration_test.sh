#!/usr/bin/env bash
# WuBu end-to-end CLI integration test.
#
# Exercises the real CLI surface against a freshly trained .wubu checkpoint:
#   1. --infer-mode chat / ar / mtp / ttc
#   2. --quantize-bitball -> .wbb -> --eval-bitball roundtrip
#   3. --moe-experts aux-loss-free balancing (CV < 0.05, excess MaxVio < 0.15)
#
# Usage: ./scripts/wubu_cli_integration_test.sh [wubu_binary]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${1:-${WUBU_BIN:-./wubu_fast}}"
if [ ! -x "$BIN" ]; then
  echo "ERROR: CLI binary '$BIN' not found; run 'make fast' first" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubu_cli_it.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0
pass() { echo "  [PASS] $1"; PASS=$((PASS + 1)); }
fail() { echo "  [FAIL] $1" >&2; FAIL=$((FAIL + 1)); }

echo "=== WuBu End-to-End CLI Integration Tests (bin=$BIN) ==="

CORPUS="$WORK/corpus.txt"
python3 - "$CORPUS" <<'PYEOF'
import sys
s = "WuBu nested Poincare ball hyperbolic geometry recursive self improvement C11 pretraining. " * 60
open(sys.argv[1], "w").write(s)
PYEOF

CKPT="$WORK/model.wubu"
WBB="$WORK/model.wbb"

if "$BIN" --train "$CORPUS" --val "$CORPUS" --scale tiny --steps 2 --batch 4 \
     --workers 2 --seed 42 --save "$CKPT" >"$WORK/train.log" 2>&1 && [ -s "$CKPT" ]; then
  pass "trained real .wubu checkpoint ($(stat -c%s "$CKPT") bytes)"
else
  cat "$WORK/train.log" >&2
  fail "train real .wubu checkpoint"
fi

# 1. Real .wubu -> --infer-mode chat / ar / mtp / ttc
for mode in chat ar mtp ttc; do
  LOG="$WORK/infer_$mode.log"
  if "$BIN" --load "$CKPT" --prompt "ROMEO:" --tokens 8 --temp 0.0 \
       --infer-mode "$mode" >"$LOG" 2>&1; then
    if METRIC="$(python3 - "$LOG" "$mode" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
mode = sys.argv[2]
m = re.search(
    r"\[WuBu infer\] mode=(\S+) tokens=(\d+) loops=(\d+) "
    r"tok_per_sec=([0-9.]+) entropy=([0-9.]+) accept=([0-9.]+)", log)
if not m or m.group(1) != mode:
    print(f"missing infer metrics for mode={mode}", file=sys.stderr)
    sys.exit(1)
tokens = int(m.group(2))
tps = float(m.group(4))
if tokens <= 0 or not math.isfinite(tps) or tps <= 0.0:
    print(f"invalid infer metrics tokens={tokens} tps={tps}", file=sys.stderr)
    sys.exit(1)
print(f"tokens={tokens} tok_per_sec={tps:.2f} entropy={float(m.group(5)):.4f}")
PYEOF
    )"; then
      pass "infer-mode $mode -> $METRIC"
    else
      cat "$LOG" >&2
      fail "infer-mode $mode metric parse"
    fi
  else
    cat "$LOG" >&2
    fail "infer-mode $mode exited non-zero"
  fi
done

# 2. BitBall quantize -> .wbb -> eval roundtrip
QLOG="$WORK/quantize.log"
ELOG="$WORK/eval_bitball.log"
if "$BIN" --quantize-bitball "$CKPT" "$WBB" --val "$CORPUS" \
     --bitball-repeats 4 --bitball-batch 4 >"$QLOG" 2>&1 && [ -s "$WBB" ]; then
  if QMETRIC="$(python3 - "$QLOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(
    r"\[WuBu BitBall quantize\].*tensors=(\d+) weights=(\d+) "
    r"bits_per_weight=([0-9.]+) compression=([0-9.]+)x rel_err=([0-9.]+) "
    r"snr_db=([0-9.]+) zero_ratio=([0-9.]+)", log)
p = re.search(r"\[WuBu BitBall quantize\].*parity_max_abs=([0-9.eE+-]+)", log)
if not m or not p:
    print("missing quantize metrics", file=sys.stderr)
    sys.exit(1)
bits = float(m.group(3)); comp = float(m.group(4)); parity = float(p.group(1))
if not (math.isfinite(bits) and 0.0 < bits < 8.0):
    print(f"invalid bits_per_weight={bits}", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(comp) and comp > 1.0):
    print(f"insufficient compression={comp}x", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(parity) and parity < 1e-12):
    print(f"quantize parity not exact: {parity}", file=sys.stderr)
    sys.exit(1)
print(f"tensors={m.group(1)} bits_per_weight={bits:.3f} "
      f"compression={comp:.3f}x parity={parity:.3e}")
PYEOF
  )"; then
    if [ "$(stat -c%s "$WBB")" -lt "$(stat -c%s "$CKPT")" ]; then
      pass "quantize-bitball -> .wbb ($QMETRIC)"
    else
      fail "quantize-bitball .wbb not smaller than .wubu"
    fi
  else
    cat "$QLOG" >&2
    fail "quantize-bitball metric parse"
  fi
else
  cat "$QLOG" >&2
  fail "quantize-bitball exited non-zero"
fi

if "$BIN" --eval-bitball "$WBB" --val "$CORPUS" \
     --bitball-repeats 4 --bitball-batch 4 >"$ELOG" 2>&1; then
  if EMETRIC="$(python3 - "$ELOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(
    r"\[WuBu BitBall eval\].*val_bpc=([0-9.]+) val_ppl=([0-9.]+) "
    r"fp32_bpc=([0-9.]+) fp32_ppl=([0-9.]+) delta_bpc=([-0-9.]+) "
    r"delta_ppl=([-0-9.]+) eval_tok_per_sec=([0-9.]+) has_eval=(\d+)", log)
p = re.search(r"\[WuBu BitBall eval\].*parity_max_abs=([0-9.eE+-]+)", log)
if not m or not p:
    print("missing eval metrics", file=sys.stderr)
    sys.exit(1)
has_eval = int(m.group(8))
tps = float(m.group(7))
parity = float(p.group(1))
if has_eval != 1:
    print("eval-bitball did not evaluate validation data", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(tps) and tps > 0.0):
    print(f"invalid eval tok/s {tps}", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(parity) and parity < 1e-12):
    print(f"eval parity not exact: {parity}", file=sys.stderr)
    sys.exit(1)
print(f"val_bpc={float(m.group(1)):.4f} fp32_bpc={float(m.group(3)):.4f} "
      f"delta_bpc={float(m.group(5)):.4f} eval_tok_per_sec={tps:.1f} "
      f"parity={parity:.3e}")
PYEOF
  )"; then
    pass "eval-bitball roundtrip ($EMETRIC)"
  else
    cat "$ELOG" >&2
    fail "eval-bitball metric parse"
  fi
else
  cat "$ELOG" >&2
  fail "eval-bitball exited non-zero"
fi

# 3. Aux-loss-free MoE router balancing (CV < 0.05, excess MaxVio < 0.15)
MLOG="$WORK/moe.log"
if "$BIN" --load "$CKPT" --moe-experts 4 --moe-topk 2 --moe-reps 2 \
     --moe-steps 200 >"$MLOG" 2>&1; then
  if MMETRIC="$(python3 - "$MLOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(
    r"\[WuBu MoE\] experts=(\d+) topk=(\d+) hidden=(\d+) tokens=(\d+) "
    r"steps=(\d+) cv ([-0-9.]+) -> ([-0-9.]+) \| maxvio ([-0-9.]+) -> "
    r"([-0-9.]+) \(excess ([-0-9.]+)\) \| ([0-9.]+) tok/s \| balanced=(\w+)",
    log)
if not m:
    print("missing MoE metrics", file=sys.stderr)
    sys.exit(1)
cv_before = float(m.group(6)); cv_after = float(m.group(7))
maxvio_after = float(m.group(9)); excess = float(m.group(10))
balanced = m.group(12)
if not (math.isfinite(cv_after) and cv_after < 0.05):
    print(f"MoE CV after balancing too high: {cv_after:.4f} (need < 0.05)", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(excess) and excess < 0.15):
    print(f"MoE max violation too high: {excess:.4f} (need < 0.15)", file=sys.stderr)
    sys.exit(1)
if balanced != "yes":
    print("MoE reported balanced=no", file=sys.stderr)
    sys.exit(1)
print(f"experts={m.group(1)} topk={m.group(2)} cv={cv_before:.4f}->{cv_after:.4f} "
      f"maxvio={maxvio_after:.4f} excess={excess:.4f} tok_per_sec={float(m.group(11)):.1f}")
PYEOF
  )"; then
    pass "moe-experts balanced ($MMETRIC)"
  else
    cat "$MLOG" >&2
    fail "moe-experts balance thresholds"
  fi
else
  cat "$MLOG" >&2
  fail "moe-experts exited non-zero"
fi

# 4. Unified Omni RGB-patch bridge: real WuBuZephyr WAV + Pixel PPM -> live WuBuModel
WAV="$WORK/omni_probe.wav"
PPM="$WORK/omni_probe.ppm"
python3 - "$WAV" "$PPM" <<'PYEOF'
import math, struct, sys, wave
wav_path, ppm_path = sys.argv[1], sys.argv[2]
sr = 16000
n = sr
frames = bytearray()
two_pi = 2.0 * math.pi
for i in range(n):
    t = i / float(sr)
    chirp = two_pi * (220.0 * t + 0.5 * (1760.0 - 220.0) * t * t)
    v = (0.36 * math.sin(two_pi * 440.0 * t)
         + 0.28 * math.sin(two_pi * 660.0 * t + 0.3)
         + 0.22 * math.sin(two_pi * 1320.0 * t + 0.7)
         + 0.14 * math.sin(chirp))
    v = max(-1.0, min(1.0, v))
    frames.extend(struct.pack("<h", int(round(v * 32767.0))))
with wave.open(wav_path, "wb") as handle:
    handle.setnchannels(1)
    handle.setsampwidth(2)
    handle.setframerate(sr)
    handle.writeframes(bytes(frames))
w = h = 64
data = bytearray()
for y in range(h):
    for x in range(w):
        data.extend(((x * 4) % 256, (y * 4) % 256, ((x + y) * 2) % 256))
with open(ppm_path, "wb") as handle:
    handle.write(b"P6\n%d %d\n255\n" % (w, h))
    handle.write(bytes(data))
PYEOF

OM_WAV_LOG="$WORK/omni_wav.log"
if "$BIN" --load "$CKPT" --omni-encode-wav "$WAV" >"$OM_WAV_LOG" 2>&1; then
  if OMMETRIC="$(python3 - "$OM_WAV_LOG" <<'PYEOF'
import json, math, sys
log = open(sys.argv[1], errors="ignore").read()
line = None
for candidate in log.splitlines():
    if candidate.strip().startswith("[WuBu Omni] "):
        line = candidate.strip()[len("[WuBu Omni] "):]
if line is None:
    print("missing [WuBu Omni] JSON line", file=sys.stderr)
    sys.exit(1)
m = json.loads(line)
snr = float(m["zephyr_snr_db"])
parity = float(m["logits_parity_max_abs"])
if m.get("mode") != "wav" or int(m.get("n_tokens", 0)) <= 0:
    print("bad Omni wav token accounting", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(snr) and snr >= 40.0):
    print(f"Zephyr round-trip SNR {snr} < 40 dB", file=sys.stderr)
    sys.exit(1)
if m.get("logits_finite") is not True:
    print("non-finite live model logits", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(parity) and parity < 1e-3):
    print(f"logits parity too large: {parity}", file=sys.stderr)
    sys.exit(1)
if not m.get("gen_tokens"):
    print("no generated tokens", file=sys.stderr)
    sys.exit(1)
print(f"zephyr_snr_db={snr:.2f} n_tokens={m['n_tokens']} "
      f"parity={parity:.2e} token_logprob={float(m['mean_token_logprob']):.4f}")
PYEOF
  )"; then
    pass "omni-encode-wav -> live WuBuModel ($OMMETRIC)"
  else
    cat "$OM_WAV_LOG" >&2
    fail "omni-encode-wav metric parse"
  fi
else
  cat "$OM_WAV_LOG" >&2
  fail "omni-encode-wav exited non-zero"
fi

OM_RGB_LOG="$WORK/omni_rgb.log"
if "$BIN" --load "$CKPT" --omni-encode-rgb "$PPM" >"$OM_RGB_LOG" 2>&1; then
  if OMMETRIC="$(python3 - "$OM_RGB_LOG" <<'PYEOF'
import json, math, sys
log = open(sys.argv[1], errors="ignore").read()
line = None
for candidate in log.splitlines():
    if candidate.strip().startswith("[WuBu Omni] "):
        line = candidate.strip()[len("[WuBu Omni] "):]
if line is None:
    print("missing [WuBu Omni] JSON line", file=sys.stderr)
    sys.exit(1)
m = json.loads(line)
psnr = float(m["quant_psnr_db"])
parity = float(m["logits_parity_max_abs"])
if m.get("mode") != "rgb" or int(m.get("n_patches", 0)) < 4:
    print("bad Omni rgb patch accounting", file=sys.stderr)
    sys.exit(1)
if int(m.get("n_tokens", 0)) != int(m.get("n_patches", 0)):
    print("rgb token count != patch count", file=sys.stderr)
    sys.exit(1)
if m.get("logits_finite") is not True:
    print("non-finite live model logits", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(parity) and parity < 1e-3):
    print(f"logits parity too large: {parity}", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(psnr) and psnr > 15.0):
    print(f"RGB patch quantization PSNR too low: {psnr}", file=sys.stderr)
    sys.exit(1)
print(f"n_patches={m['n_patches']} quant_psnr_db={psnr:.2f} "
      f"parity={parity:.2e} token_logprob={float(m['mean_token_logprob']):.4f}")
PYEOF
  )"; then
    pass "omni-encode-rgb -> live WuBuModel ($OMMETRIC)"
  else
    cat "$OM_RGB_LOG" >&2
    fail "omni-encode-rgb metric parse"
  fi
else
  cat "$OM_RGB_LOG" >&2
  fail "omni-encode-rgb exited non-zero"
fi

# 5. Bidirectional physics-bounded scaling (grow + shrink) with Ball-LoRA
GLOG="$WORK/phys_grow.log"
SLOG="$WORK/phys_shrink.log"
LORA="$WORK/ball_lora.bin"
if "$BIN" --train "$CORPUS" --val "$CORPUS" --scale tiny --steps 20 --batch 4 --workers 2 \
     --seed 42 --physics-scale grow --scale-check-every 10 \
     --scale-eff-rank-high 0.0 --scale-bn2-thresh 0.99 --scale-entropy-high 99 \
     --scale-max-params 300000 --scale-max-bpc-delta 0.05 \
     --ball-lora-rank 4 --ball-lora-save "$LORA" \
     --save "$WORK/grown.wubu" >"$GLOG" 2>&1 && [ -s "$WORK/grown.wubu" ] && [ -s "$LORA" ]; then
  if PMETRIC="$(python3 - "$GLOG" <<'PYEOF'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(r"\[WuBu physics-scale\].*kind=(\w+) params=(\d+)->(\d+)", log)
grew = [(k, int(a), int(b)) for k, a, b in rows if k.startswith("GROW_") and int(b) > int(a)]
lora = "[WuBu ball-lora]" in log and "[WuBu ball-lora] saved" in log
if not rows or not grew or not lora:
    print(f"physics scale/lora missing: rows={rows} grew={grew} lora={lora}", file=sys.stderr)
    sys.exit(1)
print(f"kind={grew[0][0]} params={grew[0][1]}->{grew[0][2]} lora=ok")
PYEOF
  )"; then
    pass "physics-scale grow -> $PMETRIC"
  else
    cat "$GLOG" >&2
    fail "physics-scale grow metric parse"
  fi
else
  cat "$GLOG" >&2
  fail "physics-scale grow exited non-zero"
fi

if "$BIN" --eval "$WORK/grown.wubu" --val "$CORPUS" >"$WORK/grow_eval.log" 2>&1; then
  pass "grown .wubu reloads cleanly"
else
  cat "$WORK/grow_eval.log" >&2
  fail "grown .wubu reload failed"
fi

if "$BIN" --train "$CORPUS" --val "$CORPUS" --resume "$WORK/grown.wubu" --steps 10 --batch 4 \
     --workers 2 --seed 42 --physics-scale shrink --scale-check-every 5 \
     --scale-eff-rank-low 1.0 --scale-entropy-high 99 --scale-max-bpc-delta 10 \
     --scale-energy-floor 0.95 --scale-ffn-step 16 --scale-min-d-ff 64 \
     --save "$WORK/shrunk.wubu" >"$SLOG" 2>&1 && [ -s "$WORK/shrunk.wubu" ]; then
  if SMETRIC="$(python3 - "$SLOG" <<'PYEOF'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(r"\[WuBu physics-scale\].*kind=(\w+) params=(\d+)->(\d+)", log)
shrunk = [(k, int(a), int(b)) for k, a, b in rows if k.startswith("SHRINK_") and int(b) < int(a)]
if not shrunk:
    print(f"no shrink morphism recorded: {rows}", file=sys.stderr)
    sys.exit(1)
print(f"kind={shrunk[0][0]} params={shrunk[0][1]}->{shrunk[0][2]}")
PYEOF
  )"; then
    pass "physics-scale shrink -> $SMETRIC"
  else
    cat "$SLOG" >&2
    fail "physics-scale shrink metric parse"
  fi
else
  cat "$SLOG" >&2
  fail "physics-scale shrink exited non-zero"
fi

if "$BIN" --eval "$WORK/shrunk.wubu" --val "$CORPUS" >"$WORK/shrink_eval.log" 2>&1; then
  pass "shrunk .wubu reloads cleanly"
else
  cat "$WORK/shrink_eval.log" >&2
  fail "shrunk .wubu reload failed"
fi

echo "=== WuBu CLI Integration Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
