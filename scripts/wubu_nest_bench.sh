#!/usr/bin/env bash
# wubu_nest_bench.sh -- Full universal-merge experiment for the RTX 5050 host.
#
# Runs the real pair experiment (default: Hermes C-code base model + mine.wubu):
#   1. nest donor shells into the receiver by geodesic-CKA matching and R o T
#      transition (python3 scripts/wubu_universal_merge.py);
#   2. per-domain held-out BPC for receiver, donor and nested checkpoint;
#   3. token-matched control: RESUME fine-tune receiver and nested checkpoint
#      for the same tokens/seed on the training text, then re-evaluate per-domain
#      BPC (--load would train from scratch and make the control meaningless);
#   4. efficiency Pareto measurement via scripts/wubu_efficiency_pareto.py;
#   5. strict acceptance gate: the merged model must beat the token-matched
#      control on a donor-stronger domain by ACCEPT_MARGIN BPC and regress no
#      domain by more than ACCEPT_MARGIN.
#
# Usage:
#   scripts/wubu_nest_bench.sh [--steps N] [--batch B] [--wake-scale S]
#                              [--match-cka F] [--gpu-device D] [--outdir DIR]
#                              [--merge-only] [--no-partial-attn]
#
# Anchors are always training text; validation text is never used as anchors.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${WUBU_BIN:-$ROOT/wubu_fast}"
RECEIVER="${RECEIVER:-/home/box/wubu_swarm_ctl/live/hermes/wubu_gpu_base50k.wubu}"
DONOR="${DONOR:-/home/box/wubu_swarm_ctl/live/hermes/mine.wubu}"
ANCHORS="${ANCHORS:-/home/box/wubu_swarm_ctl/live/hermes/wubu_train.txt}"
VAL1="${VAL1:-/home/box/wubu_swarm_ctl/live/hermes/wubu_val.txt}"
VAL2="${VAL2:-/workspace/wubu-live/data/wubu_val.txt}"
VAL3="${VAL3:-/workspace/wubu-live/data/val_fineweb_edu.txt}"
OUTDIR="${OUTDIR:-$ROOT/checkpoints/nest_bench}"
STEPS=200
BATCH=16
GPU_DEVICE=0
MERGE_ONLY=0
WAKE_SCALE="${WAKE_SCALE:-0.0}"
MATCH_CKA="${MATCH_CKA:-}"
PARTIAL_ATTN="${PARTIAL_ATTN:-1}"
ACCEPT_MARGIN="${ACCEPT_MARGIN:-0.02}"
PARETO_TOKENS="${PARETO_TOKENS:-64}"

while [ $# -gt 0 ]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --gpu-device) GPU_DEVICE="$2"; shift 2 ;;
    --outdir) OUTDIR="$2"; shift 2 ;;
    --wake-scale) WAKE_SCALE="$2"; shift 2 ;;
    --match-cka) MATCH_CKA="$2"; shift 2 ;;
    --no-partial-attn) PARTIAL_ATTN=0; shift ;;
    --merge-only) MERGE_ONLY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUTDIR"
for f in "$RECEIVER" "$DONOR" "$ANCHORS" "$VAL1"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing required file: $f" >&2
    echo "This bench targets the RTX 5050 host (WuBuHermes) where the real pair lives." >&2
    exit 2
  fi
done
if [ ! -x "$BIN" ]; then
  echo "ERROR: wubu_fast binary not found at $BIN (build with: make wubu-fast)" >&2
  exit 2
fi

GPU_FLAGS=()
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_FLAGS=(--gpu-backend cuda --gpu-device "$GPU_DEVICE")
  echo "[bench] CUDA: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
else
  echo "[bench] WARN: no NVIDIA GPU detected; training stages run on CPU" >&2
fi

VAL_ARGS=()
DOMAINS=()
for v in "$VAL1" "$VAL2" "$VAL3"; do
  if [ -f "$v" ]; then
    VAL_ARGS+=(--val "$v")
    DOMAINS+=("$v")
  fi
done

MERGE_FLAGS=(--receiver "$RECEIVER" --donor "$DONOR" --anchors "$ANCHORS"
             ${VAL_ARGS[@]+"${VAL_ARGS[@]}"}
             --out "$OUTDIR/merged.wubu"
             --json-out "$OUTDIR/merge_report.json"
             --wubu-bin "$BIN")
if [ "$PARTIAL_ATTN" -eq 1 ]; then MERGE_FLAGS+=(--allow-partial-attn); fi
if [ -n "$MATCH_CKA" ]; then MERGE_FLAGS+=(--match-cka "$MATCH_CKA"); fi
if [ "$(awk -v w="$WAKE_SCALE" 'BEGIN{print (w+0>0)?1:0}')" -eq 1 ]; then
  MERGE_FLAGS+=(--wake-scale "$WAKE_SCALE")
fi

echo "[bench] ===== stage 1: nest merge (anchors=$ANCHORS wake=$WAKE_SCALE) ====="
python3 "$ROOT/scripts/wubu_universal_merge.py" "${MERGE_FLAGS[@]}"

if [ ! -f "$OUTDIR/merged.wubu" ]; then
  echo "ERROR: stage 1 did not produce $OUTDIR/merged.wubu" >&2
  exit 1
fi
python3 - "$OUTDIR/merge_report.json" <<'PY'
import json, sys
rep = json.load(open(sys.argv[1]))
merge = rep.get("merge", {})
new = int(merge.get("new_shells", 0))
attn_skipped = int(merge.get("skipped_attn_shells", 0))
print(f"[bench] merge shells: new={new} attn_skipped={attn_skipped} "
      f"wake={rep.get('wake_scale', 0.0)}")
if new < 1:
    sys.stderr.write("ERROR: merge inserted no shells (nothing was nested)\n")
    sys.exit(1)
PY

if [ "$MERGE_ONLY" -eq 1 ]; then
  echo "[bench] merge-only mode complete. Report: $OUTDIR/merge_report.json"
  exit 0
fi

echo "[bench] ===== stage 2: token-matched control (steps=$STEPS batch=$BATCH) ====="
"$BIN" --resume "$RECEIVER" --train "$ANCHORS" \
  --steps "$STEPS" --batch "$BATCH" --seed 1 --save-opt \
  --save "$OUTDIR/control_trained.wubu" \
  ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} \
  | tee "$OUTDIR/control_train.log" | tail -n 5

"$BIN" --resume "$OUTDIR/merged.wubu" --train "$ANCHORS" \
  --steps "$STEPS" --batch "$BATCH" --seed 1 --save-opt \
  --save "$OUTDIR/merged_trained.wubu" \
  ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} \
  | tee "$OUTDIR/merged_train.log" | tail -n 5

echo "[bench] ===== stage 3: per-domain BPC (matched tokens) ====="
SUMMARY="$OUTDIR/bpc_summary.tsv"
: > "$SUMMARY"
for tag_ckpt in "receiver:$RECEIVER" "donor:$DONOR" "merged:$OUTDIR/merged.wubu" \
                "control_trained:$OUTDIR/control_trained.wubu" \
                "merged_trained:$OUTDIR/merged_trained.wubu"; do
  tag="${tag_ckpt%%:*}"
  ckpt="${tag_ckpt#*:}"
  [ -f "$ckpt" ] || continue
  for v in ${DOMAINS[@]+"${DOMAINS[@]}"}; do
    line=$("$BIN" --eval "$ckpt" --val "$v" --eval-stride 1 2>&1 | grep -E "OVERALL val" | head -n1 || true)
    bpc=$(printf '%s\n' "$line" | sed -n 's/.*BPC=\([0-9.]*\).*/\1/p')
    [ -n "$bpc" ] || { echo "ERROR: no BPC for $tag on $v" >&2; exit 1; }
    echo -e "$tag\t$v\t$bpc" >> "$SUMMARY"
    echo "[bench-bpc] $tag $v BPC=$bpc"
  done
done

echo "[bench] ===== stage 4: efficiency Pareto ====="
if [ -f "$ROOT/scripts/wubu_efficiency_pareto.py" ]; then
  for ckpt in "$OUTDIR/control_trained.wubu" "$OUTDIR/merged_trained.wubu"; do
    [ -f "$ckpt" ] || continue
    python3 "$ROOT/scripts/wubu_efficiency_pareto.py" measure \
      --checkpoint "$ckpt" --bin "$BIN" --val "$VAL1" --seed 1 \
      --tokens "$PARETO_TOKENS" \
      --label "$(basename "$ckpt" .wubu)" \
      --out "$ckpt.pareto.json"
  done
  python3 "$ROOT/scripts/wubu_efficiency_pareto.py" compare \
    "$OUTDIR/control_trained.wubu.pareto.json" \
    "$OUTDIR/merged_trained.wubu.pareto.json" \
    --baseline control_trained --out "$OUTDIR/pareto_compare.json" --json
else
  echo "[bench] scripts/wubu_efficiency_pareto.py not present; skipping Pareto compare"
fi

echo "[bench] ===== stage 5: strict acceptance gate (margin=${ACCEPT_MARGIN} BPC) ====="
python3 - "$SUMMARY" "$ACCEPT_MARGIN" <<'PY'
import sys
from collections import defaultdict

path, margin = sys.argv[1], float(sys.argv[2])
bpc = defaultdict(dict)
for line in open(path):
    model, domain, val = line.rstrip("\n").split("\t")
    bpc[model][domain] = float(val)

domains = sorted(bpc.get("receiver", {}))
if not domains:
    sys.stderr.write("REJECT: no per-domain BPC rows\n")
    sys.exit(3)

donor_domains = [d for d in domains
                 if bpc["donor"][d] < bpc["receiver"][d]]
print(f"[gate] donor-stronger domains: {donor_domains}")

ok = True
for d in domains:
    c = bpc["control_trained"][d]
    m = bpc["merged_trained"][d]
    r = bpc["receiver"][d]
    z = bpc["merged"][d]
    print(f"[gate] {d}: control={c:.4f} merged_trained={m:.4f} "
          f"(delta={m - c:+.4f}) | zero_shot={z:.4f} "
          f"(delta_vs_receiver={z - r:+.4f}) "
          f"| donor={bpc['donor'][d]:.4f}")

best_delta = min((bpc["merged_trained"][d] - bpc["control_trained"][d]
                  for d in domains), default=0.0)
worst_delta = max((bpc["merged_trained"][d] - bpc["control_trained"][d]
                   for d in domains), default=0.0)
worst_zero = max((bpc["merged"][d] - bpc["receiver"][d] for d in domains),
                 default=0.0)

if not donor_domains:
    print("[gate] REJECT: no donor-stronger domain in this validation set")
    sys.exit(3)
if best_delta > -margin:
    print(f"[gate] REJECT: merged_trained never beats control by {margin} BPC "
          f"(best delta {best_delta:+.4f})")
    ok = False
if worst_delta > margin:
    print(f"[gate] REJECT: merged_trained regressed {worst_delta:+.4f} BPC "
          f"(> {margin})")
    ok = False
if worst_zero > margin:
    print(f"[gate] REJECT: zero-shot merged regressed {worst_zero:+.4f} BPC "
          f"(> {margin})")
    ok = False
if not ok:
    sys.exit(3)
print("[gate] ACCEPT: merged transfer beats the token-matched control")
PY
echo "[bench] done. Artifacts in $OUTDIR"
