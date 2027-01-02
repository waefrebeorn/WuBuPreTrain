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
    r"snr_db=([0-9.]+|inf) zero_ratio=([0-9.]+)", log)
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

# 5. Live RLVR / GRPO training on the loaded WuBuModel parameters
GRPO_LOG="$WORK/rlvr_grpo.log"
if "$BIN" --load "$CKPT" --rlvr-grpo --grpo-group-size 8 --grpo-beta 0.05 \
     --grpo-steps 100 --grpo-lr 0.01 --grpo-tasks 4 --seed 42 >"$GRPO_LOG" 2>&1; then
  if GRMETRIC="$(python3 - "$GRPO_LOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(
    r"\[WuBu RLVR-GRPO\] group=(\d+) steps=(\d+) tasks=(\d+) epochs=(\d+) "
    r"beta=([0-9.]+) lr=([0-9.]+) reward_before=([0-9.]+) reward_after=([0-9.]+) "
    r"lift=([-0-9.]+) loss=([-0-9.eE]+) kl=([0-9.]+) adv_abs=([0-9.]+) "
    r"max_bn2=([0-9.]+) grad_norm=([0-9.]+) changed=(\d+) finite=(\d+)", log)
if not m:
    print("missing RLVR-GRPO metrics", file=sys.stderr)
    sys.exit(1)
before, after = float(m.group(7)), float(m.group(8))
lift = float(m.group(9)); loss = float(m.group(10)); kl = float(m.group(11))
max_bn2 = float(m.group(13)); grad_norm = float(m.group(14))
finite = int(m.group(16)); changed = int(m.group(15))
if finite != 1:
    print(f"RLVR-GRPO reported finite={finite}", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(loss) and math.isfinite(kl) and math.isfinite(grad_norm)):
    print("non-finite RLVR telemetry", file=sys.stderr)
    sys.exit(1)
if not (after > before and lift > 0.02):
    print(f"reward did not lift: {before:.4f} -> {after:.4f} (lift {lift:.4f})", file=sys.stderr)
    sys.exit(1)
if grad_norm <= 0.0 or changed <= 0:
    print(f"no live parameter update (grad_norm={grad_norm}, changed={changed})", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(max_bn2) and max_bn2 < 0.80):
    print(f"ball closure violated: max_bn2={max_bn2:.4f}", file=sys.stderr)
    sys.exit(1)
print(f"reward {before:.4f}->{after:.4f} lift={lift:.4f} loss={loss:.4f} "
      f"grad_norm={grad_norm:.3f} changed={changed} max_bn2={max_bn2:.4f}")
PYEOF
  )"; then
    pass "rlvr-grpo live update ($GRMETRIC)"
  else
    cat "$GRPO_LOG" >&2
    fail "rlvr-grpo metric / reward-lift assertions"
  fi
else
  cat "$GRPO_LOG" >&2
  fail "rlvr-grpo exited non-zero"
fi

# 6. Filesystem-backed paged KV cache: exact needle recall from disk pages
KVDIR="$WORK/kvfs"
mkdir -p "$KVDIR"
KV_LOG="$WORK/kvfs_exact.log"
if "$BIN" --kv-fs-dir "$KVDIR" --kv-fs-tokens 4096 --kv-fs-needles 3 --kv-fs-topk 4 \
     --kvfs-page-tokens 64 --kvfs-ram-pages 4 >"$KV_LOG" 2>&1; then
  if KVMETRIC="$(python3 - "$KV_LOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(
    r"\[WuBu KVFS-EXACT\] haystack=(\d+) pages=(\d+) needles=(\d+) top1_hits=(\d+) "
    r"topk_hits=(\d+) needle_recall=([0-9.]+) \((\d+)/(\d+)\) payload_exact=(\d+) "
    r"evict=(\d+) disk_reads=(\d+) crc_ok=(\d+) mmap=(\d+)", log)
if not m:
    print("missing KVFS-EXACT metrics", file=sys.stderr)
    sys.exit(1)
needles = int(m.group(3)); topk_hits = int(m.group(5))
recall = float(m.group(6)); payload = int(m.group(9))
evict = int(m.group(10)); disk_reads = int(m.group(11))
crc_ok = int(m.group(12)); mmap = int(m.group(13))
recalled, total = int(m.group(7)), int(m.group(8))
if not (math.isfinite(recall) and abs(recall - 1.0) < 1e-12):
    print(f"needle recall not 100%: {recall}", file=sys.stderr)
    sys.exit(1)
if payload != 1 or topk_hits != needles or recalled != total or total <= 0:
    print(f"payload/topk mismatch payload={payload} hits={topk_hits}/{needles} tokens={recalled}/{total}", file=sys.stderr)
    sys.exit(1)
if evict <= 0 or disk_reads <= 0 or crc_ok != 1 or mmap != 1:
    print(f"not disk-backed: evict={evict} reads={disk_reads} crc={crc_ok} mmap={mmap}", file=sys.stderr)
    sys.exit(1)
print(f"recall={recall:.4f} needles={topk_hits}/{needles} tokens={recalled}/{total} "
      f"evictions={evict} disk_reads={disk_reads}")
PYEOF
  )"; then
    pass "kv-fs-dir exact paged needle recall ($KVMETRIC)"
  else
    cat "$KV_LOG" >&2
    fail "kv-fs-dir exact recall assertions"
  fi
else
  cat "$KV_LOG" >&2
  fail "kv-fs-dir exited non-zero"
fi

# 7. Live tool-use symbolic executor: <calc>/<tool> -> <result> injection
TOOL_LOG="$WORK/tool_exec.log"
if "$BIN" --load "$CKPT" --infer-mode tool --tool-exec --tokens 4 \
     --prompt '<calc>2+3*4</calc> <tool>sqrt(144)+max(3,9)</tool>' >"$TOOL_LOG" 2>&1; then
  if TOOLMETRIC="$(python3 - "$TOOL_LOG" <<'PYEOF'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
if "<calc>2+3*4</calc><result>14</result>" not in log:
    print("missing exact calc result injection", file=sys.stderr)
    sys.exit(1)
if "<tool>sqrt(144)+max(3,9)</tool><result>21</result>" not in log:
    print("missing exact tool result injection", file=sys.stderr)
    sys.exit(1)
m = re.search(r"\[WuBu tool-exec\] blocks=(\d+) results=(\d+) errors=(\d+) last_value=(-?\d+)", log)
if not m:
    print("missing tool-exec telemetry", file=sys.stderr)
    sys.exit(1)
blocks, results, errors, last = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
if blocks != 2 or results != 2 or errors != 0 or last != 21:
    print(f"bad tool-exec counters blocks={blocks} results={results} errors={errors} last={last}", file=sys.stderr)
    sys.exit(1)
print(f"blocks={blocks} results={results} last_value={last}")
PYEOF
  )"; then
    pass "infer-mode tool --tool-exec exact arithmetic injection ($TOOLMETRIC)"
  else
    cat "$TOOL_LOG" >&2
    fail "tool-exec arithmetic injection assertions"
  fi
else
  cat "$TOOL_LOG" >&2
  fail "tool-exec exited non-zero"
fi

# 8. MLA compressed KV cache (--mla-rank): train + save + reload + live infer
CKPT_MLA="$WORK/model_mla.wubu"
MLATRAIN_LOG="$WORK/train_mla.log"
if "$BIN" --train "$CORPUS" --val "$CORPUS" --scale tiny --steps 2 --batch 4 \
     --workers 2 --seed 42 --mla-rank 16 --save "$CKPT_MLA" >"$MLATRAIN_LOG" 2>&1 \
     && [ -s "$CKPT_MLA" ]; then
  MLA_INFER_LOG="$WORK/infer_mla.log"
  if "$BIN" --load "$CKPT_MLA" --prompt "ROMEO:" --tokens 8 --temp 0.0 \
       --infer-mode ar >"$MLA_INFER_LOG" 2>&1; then
    if python3 - "$MLATRAIN_LOG" "$MLA_INFER_LOG" <<'PYEOF'
import re, sys
tlog = open(sys.argv[1], errors="ignore").read()
ilog = open(sys.argv[2], errors="ignore").read()
if "1 newly initialized" not in tlog and "0 newly initialized" not in tlog:
    pass  # training does not print warm-start lines; presence of ckpt is checked by shell
if "config fingerprint mismatch" in ilog:
    print("MLA checkpoint fingerprint mismatch", file=sys.stderr)
    sys.exit(1)
if not re.search(r"\[WuBu infer\] mode=ar tokens=\d+ loops=\d+", ilog):
    print("missing MLA infer metrics", file=sys.stderr)
    sys.exit(1)
if "loaded " in ilog and "0 newly initialized" not in ilog:
    print("MLA reload did not restore all tensors", file=sys.stderr)
    sys.exit(1)
print("mla_rank=16 save/load/infer ok")
PYEOF
    then
      pass "mla-rank 16 save/load + live ar infer"
    else
      cat "$MLA_INFER_LOG" >&2
      fail "mla-rank 16 reload parity"
    fi
  else
    cat "$MLA_INFER_LOG" >&2
    fail "mla-rank 16 infer exited non-zero"
  fi
else
  cat "$MLATRAIN_LOG" >&2
  fail "mla-rank 16 train/save"
fi

# 6. Live 2D CanvasGPT masked diffusion with partial infill (--canvas-mask)
CANVAS_LOG="$WORK/canvas_diffusion.log"
if "$BIN" --load "$CKPT" --infer-mode diffusion --canvas-rows 4 --canvas-cols 8 \
     --diffusion-steps 4 --canvas-mask "WuBu.####" --tokens 8 \
     >"$CANVAS_LOG" 2>&1; then
  if CMETRIC="$(python3 - "$CANVAS_LOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
steps = re.findall(
    r"\[WuBu canvas diffusion\] step=(\d+)/(\d+) masked=(\d+) unmasked=(\d+) "
    r"remaining=(\d+) conf=([0-9.eE+-]+) entropy_bits=([0-9.eE+-]+)", log)
conv = re.search(
    r"\[WuBu canvas diffusion\] converged rows=(\d+) cols=(\d+) steps=(\d+) "
    r"initial_masked=(\d+) unmasked=(\d+) remaining=(\d+) mean_conf=([0-9.eE+-]+) "
    r"final_entropy_bits=([0-9.eE+-]+) ball_norm2_mean=([0-9.eE+-]+)", log)
if not steps or not conv:
    print("missing canvas diffusion metrics", file=sys.stderr)
    sys.exit(1)
prev_masked = None
for st in steps:
    masked = int(st[2]); unm = int(st[3]); rem = int(st[4])
    if unm <= 0 or masked - unm != rem:
        print(f"bad step unmask accounting: {st}", file=sys.stderr)
        sys.exit(1)
    if prev_masked is not None and masked >= prev_masked:
        print("unmasked count is not monotone", file=sys.stderr)
        sys.exit(1)
    conf = float(st[5]); ent = float(st[6])
    if not (math.isfinite(conf) and math.isfinite(ent)):
        print("non-finite step confidence/entropy", file=sys.stderr)
        sys.exit(1)
    prev_masked = masked
rows = int(conv.group(1)); cols = int(conv.group(2))
remaining = int(conv.group(6)); bn2 = float(conv.group(9))
if rows != 4 or cols != 8 or remaining != 0:
    print(f"canvas did not converge: rows={rows} cols={cols} remaining={remaining}", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(bn2) and 0.0 < bn2 < 1.0):
    print(f"canvas page not nested in ball: bn2={bn2}", file=sys.stderr)
    sys.exit(1)
print(f"rows={rows} cols={cols} steps={len(steps)} initial_masked={conv.group(4)} "
      f"remaining=0 mean_conf={float(conv.group(7)):.4f} "
      f"ball_norm2_mean={bn2:.4f}")
PYEOF
  )"; then
    pass "canvas 2D masked diffusion converged ($CMETRIC)"
  else
    cat "$CANVAS_LOG" >&2
    fail "canvas 2D masked diffusion metrics"
  fi
else
  cat "$CANVAS_LOG" >&2
  fail "canvas 2D masked diffusion exited non-zero"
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

# 7. Apples-to-apples 200-step optimizer comparison: --opt riemann-muon vs --opt adamw
OPT_TRAIN="$WORK/opt_train.txt"
OPT_VAL="$WORK/opt_val.txt"
python3 - "$OPT_TRAIN" "$OPT_VAL" <<'PYEOF'
import random, sys
rng = random.Random(42)
vocab = ["wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train"]
lines = [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(400)]
with open(sys.argv[1], "w") as f:
    f.write("\n".join(lines[:300]))
with open(sys.argv[2], "w") as f:
    f.write("\n".join(lines[300:]))
PYEOF
ADAM_LOG="$WORK/train_adamw.log"
RMUON_LOG="$WORK/train_riemann_muon.log"
if "$BIN" --train "$OPT_TRAIN" --val "$OPT_VAL" --scale tiny \
     --steps 200 --batch 4 --workers 1 --seed 42 \
     --opt adamw --save "$WORK/adamw.wubu" >"$ADAM_LOG" 2>&1 && \
   "$BIN" --train "$OPT_TRAIN" --val "$OPT_VAL" --scale tiny \
     --steps 200 --batch 4 --workers 1 --seed 42 \
     --opt riemann-muon --save "$WORK/riemann_muon.wubu" >"$RMUON_LOG" 2>&1; then
  if OPTMETRIC="$(python3 - "$ADAM_LOG" "$RMUON_LOG" <<'PYEOF'
import math, re, sys

def parse(path):
    txt = open(path, errors="ignore").read()
    if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", txt, re.I):
        print(f"nan/inf detected in {path}", file=sys.stderr)
        sys.exit(1)
    m = re.search(r"final_val=([0-9.]+) \(([0-9.]+) BPC", txt)
    t = re.search(r"\(([0-9.]+) tok/s\)", txt)
    bn2 = [float(x) for x in re.findall(r"bn2=([0-9.]+)", txt)]
    if not m or not t or not bn2:
        print(f"missing optimizer metrics in {path}", file=sys.stderr)
        sys.exit(1)
    bpc = float(m.group(2))
    tps = float(t.group(1))
    if not (math.isfinite(bpc) and bpc > 0.0 and math.isfinite(tps) and tps > 0.0):
        print(f"invalid bpc/tps in {path}: bpc={bpc} tps={tps}", file=sys.stderr)
        sys.exit(1)
    return bpc, tps, max(bn2)

adam_bpc, adam_tps, adam_bn2 = parse(sys.argv[1])
muon_bpc, muon_tps, muon_bn2 = parse(sys.argv[2])
if adam_bn2 >= 0.80 or muon_bn2 >= 0.80:
    print(f"interior ball closure violated adam_bn2={adam_bn2} muon_bn2={muon_bn2}",
          file=sys.stderr)
    sys.exit(1)
delta_bpc = muon_bpc - adam_bpc
if delta_bpc > 0.02:
    print(f"riemann-muon BPC regressed by {delta_bpc:.4f}", file=sys.stderr)
    sys.exit(1)
print(f"adamw_bpc={adam_bpc:.4f} riemann_muon_bpc={muon_bpc:.4f} "
      f"delta_bpc={delta_bpc:+.4f} adamw_tok_s={adam_tps:.1f} "
      f"riemann_muon_tok_s={muon_tps:.1f} max_bn2={max(adam_bn2, muon_bn2):.4f}")
PYEOF
  )"; then
    pass "200-step apples-to-apples optimizer comparison ($OPTMETRIC)"
  else
    tail -20 "$ADAM_LOG" >&2
    tail -20 "$RMUON_LOG" >&2
    fail "200-step optimizer BPC comparison"
  fi
else
  tail -20 "$ADAM_LOG" >&2 || true
  tail -20 "$RMUON_LOG" >&2 || true
  fail "optimizer comparison training exited non-zero"
fi

# 8. Hybrid Ball-SSM + Ball-Attention layers (--ssm-layers 3:1) train + save/reload parity
SSM_LOG="$WORK/train_ssm.log"
SSM_CKPT="$WORK/ssm_hybrid.wubu"
SSM_EVAL1="$WORK/eval_ssm_1.log"
SSM_EVAL2="$WORK/eval_ssm_2.log"
if "$BIN" --train "$OPT_TRAIN" --val "$OPT_VAL" --scale tiny --n-layers 4 \
     --ssm-layers 3:1 --steps 40 --batch 4 --workers 1 --seed 42 \
     --save "$SSM_CKPT" >"$SSM_LOG" 2>&1 && \
   "$BIN" --eval "$SSM_CKPT" --val "$OPT_VAL" >"$SSM_EVAL1" 2>&1 && \
   "$BIN" --eval "$SSM_CKPT" --val "$OPT_VAL" >"$SSM_EVAL2" 2>&1 && \
   python3 scripts/wubu_ckpt_tool.py inspect "$SSM_CKPT" --json >"$WORK/ssm_inspect.json" 2>&1; then
  if SSMMETRIC="$(python3 - "$SSM_LOG" "$SSM_EVAL1" "$SSM_EVAL2" "$WORK/ssm_inspect.json" <<'PYEOF'
import json, math, re, sys
train_txt = open(sys.argv[1], errors="ignore").read()
if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", train_txt, re.I):
    print("nan/inf detected in hybrid SSM training", file=sys.stderr)
    sys.exit(1)
step_bpc = [float(m.group(1)) for m in re.finditer(r"\bval\s+[0-9.]+\s*\(\s*([0-9.]+)\s*BPC", train_txt)]
if len(step_bpc) < 2:
    print("missing hybrid SSM val BPC trajectory", file=sys.stderr)
    sys.exit(1)
bn2 = [float(x) for x in re.findall(r"\bbn2=([0-9.]+)", train_txt)]
if not bn2 or max(bn2) >= 0.80:
    print(f"hybrid SSM interior ball closure violated: max_bn2={max(bn2) if bn2 else 'none'}",
          file=sys.stderr)
    sys.exit(1)
if step_bpc[-1] >= step_bpc[0] - 0.05:
    print(f"hybrid SSM training did not drop loss: {step_bpc[0]:.4f} -> {step_bpc[-1]:.4f}",
          file=sys.stderr)
    sys.exit(1)
def eval_bpc(path):
    txt = open(path, errors="ignore").read()
    m = re.search(r"OVERALL val[^\n]*BPC=([0-9.]+)", txt)
    if not m:
        print(f"missing eval BPC in {path}", file=sys.stderr)
        sys.exit(1)
    val = float(m.group(1))
    if not math.isfinite(val):
        print(f"non-finite eval BPC in {path}", file=sys.stderr)
        sys.exit(1)
    return val
b1 = eval_bpc(sys.argv[2])
b2 = eval_bpc(sys.argv[3])
if abs(b1 - b2) >= 1e-6:
    print(f"save/reload eval parity violated: {b1:.9f} vs {b2:.9f}", file=sys.stderr)
    sys.exit(1)
kv = json.load(open(sys.argv[4]))["kv"]
if kv.get("ssm_mask") != 7:
    print(f"ssm_mask not persisted: {kv.get('ssm_mask')}", file=sys.stderr)
    sys.exit(1)
print(f"hybrid_ssm_bpc={step_bpc[0]:.4f}->{step_bpc[-1]:.4f} max_bn2={max(bn2):.4f} "
      f"reload_parity={abs(b1-b2):.3e} ssm_mask={kv.get('ssm_mask')}")
PYEOF
  )"; then
    pass "hybrid Ball-SSM --ssm-layers 3:1 train + .wubu save/reload parity ($SSMMETRIC)"
  else
    tail -20 "$SSM_LOG" >&2
    fail "hybrid Ball-SSM training or save/reload parity"
  fi
else
  tail -20 "$SSM_LOG" >&2 || true
  fail "hybrid Ball-SSM training/eval exited non-zero"
fi

# 8. BLT entropy-driven dynamic byte patching: live train/eval/warm-start + compute-matched
# wall-clock BPC comparison with budget-aware held-out quality companion check
#
# The quality companion is budget-aware (scripts/wubu_blt_budget_gate.py):
#   * the raw control is given the same effective byte window as the entropy run
#     (derived from the entropy training log, not hardcoded);
#   * the timed throughput gate keeps its strict median-of-3 entropy_bps > raw_bps
#     comparison, but wall-clock runs consume different step/token budgets and are
#     therefore reported as UNMATCHED rather than claiming a BPC win;
#   * a deterministic matched-budget rerun (fixed steps, same effective window and
#     seed pairs) decides the held-out BPC verdict; BPC_WIN is only claimed when
#     the matched runs actually measure lower entropy BPC, otherwise the verdict
#     stays CONFIRMED_WEAKNESS.
python3 scripts/wubu_blt_budget_gate.py --self-test
# 10s budget (env-overridable) so the entropy-patched run reaches a comparable BPC
# sample window on loaded 4-core CI boxes instead of timing out at one coarse step.
BLT_SECS="${WUBU_BLT_GATE_SECONDS:-10}"
BLT_TRAIN="$WORK/blt_train.txt"
BLT_VAL="$WORK/blt_val.txt"
python3 - "$BLT_TRAIN" "$BLT_VAL" <<'PYEOF'
import sys
train_unit = (
    "The committee rejected the proposal because the projected maintenance costs exceeded "
    "the budget by an order of magnitude. Nobody disputed the ambition of the plan, but "
    "the engineers had already warned that the aging power grid could not sustain the load.\n"
    "static int merge_intervals(Interval *items, size_t count) {\n"
    "    if (!items || count < 2) return 0;\n"
    "    qsort(items, count, sizeof(Interval), compare_by_start);\n"
    "    size_t write = 1;\n"
    "    for (size_t read = 1; read < count; read++) {\n"
    "        if (items[read].start <= items[write - 1].end) {\n"
    "            if (items[read].end > items[write - 1].end) items[write - 1].end = items[read].end;\n"
    "        } else { items[write++] = items[read]; }\n"
    "    }\n"
    "    return (int)write;\n"
    "}\n"
    "A decoder that unrolls patches back to bytes must cross-attend carefully, otherwise "
    "the exact next-byte cross-entropy silently drifts away from the raw byte stream.\n")
val_unit = (
    "Unseen validation paragraphs describe how variable-length patches keep byte-level "
    "cross-entropy exact while the ball transformer runs at patch rate. Predictable runs "
    "merge into a single latent while unpredictable boundaries get fresh patches.\n"
    "int verify_patch_roundtrip(const uint8_t *buf, size_t n) { return n > 0; }\n")
open(sys.argv[1], "w").write(train_unit * 200)
val_txt = val_unit * 80
open(sys.argv[2], "w").write(val_txt[:16000])
PYEOF
BLT_CKPT="$WORK/blt_entropy.wubu"
BLT_TRAIN_LOG="$WORK/blt_train.log"
if "$BIN" --train "$BLT_TRAIN" --val "$BLT_VAL" --scale tiny --steps 12 --batch 4 --workers 2 \
     --seed 42 --patch-mode entropy --patch-max-bytes 16 --patch-entropy-thresh 3.5 \
     --patch-ctx-scale 4 --save "$BLT_CKPT" >"$BLT_TRAIN_LOG" 2>&1 && [ -s "$BLT_CKPT" ]; then
  if BLT_EFF_CTX="$(python3 scripts/wubu_blt_budget_gate.py parse-ctx "$BLT_TRAIN_LOG")" && \
     [ -n "$BLT_EFF_CTX" ] && [ "$BLT_EFF_CTX" -gt 1 ] && \
     grep -q "ctx=$BLT_EFF_CTX" "$BLT_TRAIN_LOG" && \
     grep -q "($((BLT_EFF_CTX * 4)) tok/step)" "$BLT_TRAIN_LOG"; then
    pass "patch-mode entropy expanded effective byte context (ctx=$BLT_EFF_CTX, $((BLT_EFF_CTX * 4)) bytes/step)"
  else
    fail "patch-mode entropy did not expand effective byte context"
  fi
else
  cat "$BLT_TRAIN_LOG" >&2
  fail "patch-mode entropy training exited non-zero"
fi

BLT_EVAL_LOG="$WORK/blt_eval.log"
if "$BIN" --eval "$BLT_CKPT" --val "$BLT_VAL" >"$BLT_EVAL_LOG" 2>&1; then
  if BLT_BPC="$(python3 - "$BLT_EVAL_LOG" <<'PYEOF'
import math, re, sys
log = open(sys.argv[1], errors="ignore").read()
m = re.search(r"OVERALL val \([^)]*\): loss=([0-9.]+)\s+BPC=([0-9.]+)", log)
if not m:
    print("missing entropy eval BPC", file=sys.stderr)
    sys.exit(1)
bpc = float(m.group(2))
if not (math.isfinite(bpc) and 0.0 < bpc < 12.0):
    print(f"invalid entropy eval BPC={bpc}", file=sys.stderr)
    sys.exit(1)
print(f"entropy_bpc={bpc:.4f}")
PYEOF
  )"; then
    pass "patch-mode entropy eval on unseen bytes ($BLT_BPC)"
  else
    cat "$BLT_EVAL_LOG" >&2
    fail "patch-mode entropy eval metric parse"
  fi
else
  cat "$BLT_EVAL_LOG" >&2
  fail "patch-mode entropy eval exited non-zero"
fi

BLT_RESUME_LOG="$WORK/blt_resume.log"
if "$BIN" --train "$BLT_TRAIN" --val "$BLT_VAL" --resume "$BLT_CKPT" --steps 2 \
     --batch 4 --workers 2 --seed 42 --save "$WORK/blt_resumed.wubu" \
     >"$BLT_RESUME_LOG" 2>&1 && [ -n "$BLT_EFF_CTX" ] && grep -q "ctx=$BLT_EFF_CTX" "$BLT_RESUME_LOG"; then
  pass "entropy patch config + weights persist in .wubu (warm-start resume kept ctx=$BLT_EFF_CTX)"
else
  cat "$BLT_RESUME_LOG" >&2
  fail "entropy patch config/weights warm-start persistence"
fi

BLT_RAW_CKPT="$WORK/blt_raw.wubu"
BLT_ENT_CKPT="$WORK/blt_ent_timed.wubu"
# The throughput comparison stays strict (entropy bytes/sec must be strictly
# greater than raw bytes/sec, with no tolerance or skip) and only the
# measurement is stabilized: alternate raw and entropy runs three times and
# compare the median throughput of each mode.
#
# The raw control now runs with the same effective byte window as the entropy
# path (--ctx-len derived from the entropy training log), so neither side gets a
# free context advantage. Wall-clock runs still consume different step/token
# budgets; the budget-aware helper therefore reports the timed quality verdict
# as UNMATCHED instead of claiming a BPC win from an unmatched comparison.
BLT_TIMED_RUNS=3
BLT_RAW_LOGS=()
BLT_ENT_LOGS=()
BLT_TIMED_OK=1
for blt_run in $(seq 1 "$BLT_TIMED_RUNS"); do
  blt_raw_log="$WORK/blt_raw_timed_${blt_run}.log"
  blt_ent_log="$WORK/blt_ent_timed_${blt_run}.log"
  if "$BIN" --train "$BLT_TRAIN" --val "$BLT_VAL" --scale tiny --n-layers 4 --steps 100000 \
        --max-seconds "$BLT_SECS" --batch 4 --workers 2 --seed 42 \
        --ctx-len "$BLT_EFF_CTX" \
        --save "$BLT_RAW_CKPT" >"$blt_raw_log" 2>&1 && \
     "$BIN" --train "$BLT_TRAIN" --val "$BLT_VAL" --scale tiny --n-layers 4 --steps 100000 \
        --max-seconds "$BLT_SECS" --batch 4 --workers 2 --seed 42 \
        --patch-mode entropy --patch-max-bytes 16 --patch-entropy-thresh 3.5 \
        --patch-ctx-scale 4 --save "$BLT_ENT_CKPT" >"$blt_ent_log" 2>&1; then
    BLT_RAW_LOGS+=("$blt_raw_log")
    BLT_ENT_LOGS+=("$blt_ent_log")
  else
    BLT_TIMED_OK=0
    break
  fi
done
if [ "$BLT_TIMED_OK" -eq 1 ] && \
   "$BIN" --eval "$BLT_RAW_CKPT" --val "$BLT_VAL" >"$WORK/blt_raw_eval.log" 2>&1 && \
   "$BIN" --eval "$BLT_ENT_CKPT" --val "$BLT_VAL" >"$WORK/blt_ent_eval.log" 2>&1; then
  if BLT_CMP="$(python3 scripts/wubu_blt_budget_gate.py compare --label timed \
       --raw-train "${BLT_RAW_LOGS[@]}" --ent-train "${BLT_ENT_LOGS[@]}" \
       --raw-eval "$WORK/blt_raw_eval.log" --ent-eval "$WORK/blt_ent_eval.log" \
       --enforce-throughput --json-out "$WORK/blt_timed_report.json")"; then
    pass "wall-clock BLT gate: entropy bytes/sec strictly greater than raw; budget-aware quality verdict reported ($BLT_CMP)"
  else
    for blt_log in "${BLT_RAW_LOGS[@]}" "${BLT_ENT_LOGS[@]}"; do
      cat "$blt_log" >&2 2>/dev/null || true
    done
    fail "wall-clock BPC comparison thresholds"
  fi
else
  for blt_log in "${BLT_RAW_LOGS[@]}" "${BLT_ENT_LOGS[@]}"; do
    cat "$blt_log" >&2 2>/dev/null || true
  done
  fail "wall-clock BPC comparison runs failed"
fi

# Deterministic matched-budget quality rerun: fixed steps and identical effective
# byte window for both modes, alternating with seed pairs. This is the only
# comparison allowed to decide the held-out quality verdict, so a wall-clock or
# window mismatch cannot manufacture a BPC win.
BLT_MATCHED_STEPS="${WUBU_BLT_MATCHED_STEPS:-100}"
BLT_MATCHED_RUNS="${WUBU_BLT_MATCHED_RUNS:-3}"
BLT_MATCHED_SEED_BASE="${WUBU_BLT_MATCHED_SEED_BASE:-42}"
BLT_MATCHED_RAW_LOGS=()
BLT_MATCHED_ENT_LOGS=()
BLT_MATCHED_RAW_EVALS=()
BLT_MATCHED_ENT_EVALS=()
BLT_MATCHED_OK=1
for blt_k in $(seq 0 $((BLT_MATCHED_RUNS - 1))); do
  blt_seed=$((BLT_MATCHED_SEED_BASE + blt_k))
  blt_m_raw_log="$WORK/blt_matched_raw_${blt_k}.log"
  blt_m_ent_log="$WORK/blt_matched_ent_${blt_k}.log"
  blt_m_raw_ckpt="$WORK/blt_matched_raw_${blt_k}.wubu"
  blt_m_ent_ckpt="$WORK/blt_matched_ent_${blt_k}.wubu"
  blt_m_raw_eval="$WORK/blt_matched_raw_${blt_k}.eval"
  blt_m_ent_eval="$WORK/blt_matched_ent_${blt_k}.eval"
  if "$BIN" --train "$BLT_TRAIN" --val "$BLT_VAL" --scale tiny --n-layers 4 \
        --steps "$BLT_MATCHED_STEPS" --batch 4 --workers 2 --seed "$blt_seed" \
        --ctx-len "$BLT_EFF_CTX" --save "$blt_m_raw_ckpt" >"$blt_m_raw_log" 2>&1 && \
     "$BIN" --train "$BLT_TRAIN" --val "$BLT_VAL" --scale tiny --n-layers 4 \
        --steps "$BLT_MATCHED_STEPS" --batch 4 --workers 2 --seed "$blt_seed" \
        --patch-mode entropy --patch-max-bytes 16 --patch-entropy-thresh 3.5 \
        --patch-ctx-scale 4 --save "$blt_m_ent_ckpt" >"$blt_m_ent_log" 2>&1 && \
     "$BIN" --eval "$blt_m_raw_ckpt" --val "$BLT_VAL" >"$blt_m_raw_eval" 2>&1 && \
     "$BIN" --eval "$blt_m_ent_ckpt" --val "$BLT_VAL" >"$blt_m_ent_eval" 2>&1; then
    BLT_MATCHED_RAW_LOGS+=("$blt_m_raw_log")
    BLT_MATCHED_ENT_LOGS+=("$blt_m_ent_log")
    BLT_MATCHED_RAW_EVALS+=("$blt_m_raw_eval")
    BLT_MATCHED_ENT_EVALS+=("$blt_m_ent_eval")
  else
    BLT_MATCHED_OK=0
    break
  fi
done
if [ "$BLT_MATCHED_OK" -eq 1 ]; then
  if BLT_MATCHED_CMP="$(python3 scripts/wubu_blt_budget_gate.py compare --label matched \
       --require-budget-match \
       --raw-train "${BLT_MATCHED_RAW_LOGS[@]}" --ent-train "${BLT_MATCHED_ENT_LOGS[@]}" \
       --raw-eval "${BLT_MATCHED_RAW_EVALS[@]}" --ent-eval "${BLT_MATCHED_ENT_EVALS[@]}" \
       --json-out "$WORK/blt_matched_report.json")"; then
    pass "matched-budget BLT quality rerun (steps/tokens/window parity enforced): $BLT_MATCHED_CMP"
  else
    for blt_log in "${BLT_MATCHED_RAW_LOGS[@]}" "${BLT_MATCHED_ENT_LOGS[@]}"; do
      cat "$blt_log" >&2 2>/dev/null || true
    done
    fail "matched-budget BLT quality budget parity"
  fi
else
  for blt_log in "${BLT_MATCHED_RAW_LOGS[@]}" "${BLT_MATCHED_ENT_LOGS[@]}"; do
    cat "$blt_log" >&2 2>/dev/null || true
  done
  fail "matched-budget BLT quality runs failed"
fi

# 9. Live CLI wiring: fastpath parity, paged-KV recall, wizard distillation
LIVE_WIRING_LOG="$WORK/live_wiring.log"
if ./scripts/wubu_live_wiring_test.sh "$BIN" >"$LIVE_WIRING_LOG" 2>&1; then
  pass "live CLI wiring (fastpath parity / kv-recall / wizard-distill)"
else
  cat "$LIVE_WIRING_LOG" >&2
  fail "live CLI wiring"
fi

echo "=== WuBu CLI Integration Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]