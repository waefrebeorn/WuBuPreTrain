#!/usr/bin/env bash
# Zero-token programmatic continuous pretraining & live telemetry daemon for WuBu v0.01.
# Sweeps stale processes, streams public HF Parquet rows into wubu_v001_fast,
# runs live --eval, and writes atomic checkpoints/sitrep.json + checkpoints/training_log.md.
set -euo pipefail

REPO_DIR="/workspace/WuBuPreTrain"
CKPT="$REPO_DIR/checkpoints/wubu_v0.01.wubu"
LOCKFILE="$REPO_DIR/checkpoints/wubu_daemon.lock"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
LOG_MD="$REPO_DIR/checkpoints/training_log.md"
DAEMON_LOG="$REPO_DIR/checkpoints/daemon.log"

CHUNK_STEPS="${WUBU_CHUNK_STEPS:-400}"
BATCH="${WUBU_BATCH:-16}"
WORKERS="${WUBU_WORKERS:-4}"
LR="${WUBU_LR:-2e-3}"
SLEEP_BETWEEN="${WUBU_SLEEP_SEC:-15}"
MAX_ROWS="${WUBU_PARQUET_ROWS:-4000}"

cd "$REPO_DIR"
mkdir -p checkpoints

# Singleton lock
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
  # Clean up any orphaned stream_parquet.py processes not belonging to this daemon
  pkill -f "scripts/stream_parquet.py" 2>/dev/null || true
}

write_sitrep() {
  local status="$1"
  local eval_out="$2"
  local cycle="$3"
  local note="$4"
  python3 - "$SITREP_JSON" "$LOG_MD" "$status" "$cycle" "$note" "$$" << 'PYEOF' "$eval_out"
import json, re, sys, os, datetime

sitrep_path, log_md, status, cycle, note, pid, eval_out = sys.argv[1:8]
now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

def grab(pattern, default=None):
    m = re.search(pattern, eval_out)
    return m.group(1).strip() if m else default

step = grab(r"step[=:\s]+(\d+)")
tokens = grab(r"tokens(?:_seen)?[=:\s]+(\d+)")
val_bpc = grab(r"(?:overall\s+val|val_bpc|val\s+BPC)[^0-9]*([0-9]+\.[0-9]+)")
max_bn2 = grab(r"max_bn2[=:\s]+([0-9]+\.[0-9]+)")
tok_s = grab(r"([0-9]+\.[0-9]+)\s*tok/s")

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
    "step": int(step) if step else prev.get("step"),
    "tokens_seen": int(tokens) if tokens else prev.get("tokens_seen"),
    "val_bpc": float(val_bpc) if val_bpc else prev.get("val_bpc"),
    "best_val_bpc": best_bpc,
    "max_bn2": float(max_bn2) if max_bn2 else prev.get("max_bn2"),
    "throughput_tok_s": float(tok_s) if tok_s else prev.get("throughput_tok_s"),
    "note": note,
    "eval_tail": "\n".join(eval_out.strip().splitlines()[-15:])
}

tmp = sitrep_path + ".tmp"
with open(tmp, "w") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, sitrep_path)

with open(log_md, "a") as f:
    f.write(f"- [{now}] cycle={cycle} status={status} step={data['step']} tokens={data['tokens_seen']} val_bpc={data['val_bpc']} best={data['best_val_bpc']} max_bn2={data['max_bn2']} note={note}\n")
PYEOF
}

cycle=0
while true; do
  cycle=$((cycle + 1))
  sweep_stale

  if [ ! -x "$REPO_DIR/wubu_v001_fast" ]; then
    make v001-fast >> "$DAEMON_LOG" 2>&1 || true
  fi
  if [ ! -f "$CKPT" ]; then
    write_sitrep "waiting_for_checkpoint" "" "$cycle" "checkpoint missing"
    sleep 60
    continue
  fi

  # Pause cleanly if another manual wubu_v001_fast run is active
  if pgrep -x wubu_v001_fast >/dev/null 2>&1; then
    write_sitrep "yielding_to_manual_run" "" "$cycle" "manual wubu_v001_fast active"
    sleep 30
    continue
  fi

  write_sitrep "training" "" "$cycle" "streaming HF Parquet ($CHUNK_STEPS steps)"
  if python3 "$REPO_DIR/scripts/stream_parquet.py" --max-rows "$MAX_ROWS" 2>>"$DAEMON_LOG" | \
     "$REPO_DIR/wubu_v001_fast" --stream-stdin --resume "$CKPT" --save "$CKPT" --save-opt \
       --steps "$CHUNK_STEPS" --batch "$BATCH" --workers "$WORKERS" --lr "$LR" >>"$DAEMON_LOG" 2>&1; then
    eval_out=$("$REPO_DIR/wubu_v001_fast" --load "$CKPT" --eval 2>&1 || true)
    write_sitrep "healthy" "$eval_out" "$cycle" "parquet chunk complete"
  else
    eval_out=$("$REPO_DIR/wubu_v001_fast" --load "$CKPT" --eval 2>&1 || true)
    write_sitrep "stream_retry" "$eval_out" "$cycle" "parquet stream error, will retry"
  fi

  sleep "$SLEEP_BETWEEN"
done
