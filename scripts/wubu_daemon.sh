#!/usr/bin/env bash
# Zero-token programmatic continuous pretraining & live telemetry daemon for WuBu v0.01.
# Sweeps stale processes, streams fresh public HF Parquet rows into wubu_v001_fast,
# runs live --eval, and writes atomic checkpoints/sitrep.json + checkpoints/training_log.md.
set -euo pipefail

REPO_DIR="/workspace/WuBuPreTrain"
CKPT="$REPO_DIR/checkpoints/wubu_v0.01.wubu"
VAL_FILE="$REPO_DIR/data/wubu_v001_val.txt"
LOCKFILE="$REPO_DIR/checkpoints/wubu_daemon.lock"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
LOG_MD="$REPO_DIR/checkpoints/training_log.md"
DAEMON_LOG="$REPO_DIR/checkpoints/daemon.log"

CHUNK_STEPS="${WUBU_CHUNK_STEPS:-400}"
BATCH="${WUBU_BATCH:-16}"
WORKERS="${WUBU_WORKERS:-4}"
LR="${WUBU_LR:-1.5e-3}"
SLEEP_BETWEEN="${WUBU_SLEEP_SEC:-15}"
MAX_BYTES="${WUBU_PARQUET_BYTES:-4194304}"
ROW_STRIDE="${WUBU_PARQUET_ROW_STRIDE:-500}"

cd "$REPO_DIR"
mkdir -p checkpoints

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "[wubu_daemon] already running, exiting." >> "$DAEMON_LOG"
  exit 0
fi
echo $$ > "$PIDFILE"

cleanup() {
  rm -f "$PIDFILE"
}
trap cleanup EXIT INT TERM

sweep_stale() {
  pkill -f "scripts/stream_parquet.py" 2>/dev/null || true
}

get_offset() {
  python3 - "$SITREP_JSON" << 'PYEOF'
import json, sys, os
p = sys.argv[1]
if os.path.exists(p):
    try:
        with open(p) as f:
            print(int(json.load(f).get("parquet_offset", 0)))
            sys.exit(0)
    except Exception:
        pass
print(0)
PYEOF
}

write_sitrep() {
  local status="$1"
  local eval_out="$2"
  local cycle="$3"
  local offset="$4"
  local note="$5"
  python3 - "$SITREP_JSON" "$LOG_MD" "$status" "$cycle" "$offset" "$note" "$$" << 'PYEOF' "$eval_out"
import json, re, sys, os, datetime

sitrep_path, log_md, status, cycle, offset, note, pid, eval_out = sys.argv[1:9]
now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

def grab(pattern, default=None):
    m = re.search(pattern, eval_out)
    return m.group(1).strip() if m else default

step = grab(r"step=(\d+)")
tokens = grab(r"tokens=(\d+)")
val_bpc = grab(r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
max_bn2 = grab(r"max_bn2=([0-9]+\.[0-9]+)")
tok_s = grab(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s")
curv = grab(r"Learned curvatures c_l:\s*(\[[^\]]+\])")

prev = {}
if os.path.exists(sitrep_path):
    try:
        with open(sitrep_path) as f:
            prev = json.load(f)
    except Exception:
        prev = {}

best_bpc = prev.get("best_val_bpc")
if val_bpc is not None:
    vb = float(val_bpc)
    if best_bpc is None or vb < float(best_bpc):
        best_bpc = vb

data = {
    "updated_at": now,
    "status": status,
    "daemon_pid": int(pid),
    "cycle": int(cycle),
    "parquet_offset": int(offset),
    "step": int(step) if step else prev.get("step"),
    "tokens_seen": int(tokens) if tokens else prev.get("tokens_seen"),
    "val_bpc": float(val_bpc) if val_bpc else prev.get("val_bpc"),
    "best_val_bpc": best_bpc,
    "max_bn2": float(max_bn2) if max_bn2 else prev.get("max_bn2"),
    "curvatures": curv if curv else prev.get("curvatures"),
    "throughput_tok_s": float(tok_s) if tok_s else prev.get("throughput_tok_s"),
    "note": note,
}

tmp = sitrep_path + ".tmp"
with open(tmp, "w") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, sitrep_path)

with open(log_md, "a") as f:
    f.write(f"- [{now}] cycle={cycle} status={status} step={data['step']} tokens={data['tokens_seen']} val_bpc={data['val_bpc']} best={data['best_val_bpc']} max_bn2={data['max_bn2']} offset={offset} note={note}\n")
PYEOF
}

# Initial baseline eval into sitrep.json
if [ -x "$REPO_DIR/wubu_v001_fast" ] && [ -f "$CKPT" ]; then
  init_eval=$("$REPO_DIR/wubu_v001_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
  write_sitrep "starting" "$init_eval" "0" "$(get_offset)" "baseline eval recorded"
fi

cycle=0
while true; do
  cycle=$((cycle + 1))
  sweep_stale

  if [ ! -x "$REPO_DIR/wubu_v001_fast" ]; then
    make v001-fast >> "$DAEMON_LOG" 2>&1 || true
  fi
  if [ ! -f "$CKPT" ]; then
    write_sitrep "waiting_for_checkpoint" "" "$cycle" "$(get_offset)" "checkpoint missing"
    sleep 60
    continue
  fi
  if pgrep -x wubu_v001_fast >/dev/null 2>&1; then
    write_sitrep "yielding_to_manual_run" "" "$cycle" "$(get_offset)" "manual wubu_v001_fast active"
    sleep 30
    continue
  fi

  offset=$(get_offset)
  write_sitrep "training" "" "$cycle" "$offset" "streaming HF Parquet ($CHUNK_STEPS steps, offset=$offset)"
  if python3 "$REPO_DIR/scripts/stream_parquet.py" --offset "$offset" --max-bytes "$MAX_BYTES" 2>>"$DAEMON_LOG" | \
     "$REPO_DIR/wubu_v001_fast" --stream-stdin --resume "$CKPT" --save "$CKPT" --save-opt \
       --steps "$CHUNK_STEPS" --batch "$BATCH" --workers "$WORKERS" --lr "$LR" >>"$DAEMON_LOG" 2>&1; then
    next_offset=$((offset + ROW_STRIDE))
    eval_out=$("$REPO_DIR/wubu_v001_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    write_sitrep "healthy" "$eval_out" "$cycle" "$next_offset" "parquet chunk complete"
  else
    eval_out=$("$REPO_DIR/wubu_v001_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    write_sitrep "stream_retry" "$eval_out" "$cycle" "$offset" "parquet stream error, will retry"
  fi

  sleep "$SLEEP_BETWEEN"
done
