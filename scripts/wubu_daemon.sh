#!/usr/bin/env bash
# Hot-modifiable, zero-token continuous recursive pretraining & telemetry daemon for WuBu v0.01.
# Re-reads checkpoints/loop_config.json every cycle and auto-rebuilds wubu_v001_fast when C11 sources change.
set -euo pipefail

REPO_DIR="/workspace/WuBuPreTrain"
CKPT="$REPO_DIR/checkpoints/wubu_v0.01.wubu"
VAL_FILE="$REPO_DIR/data/wubu_v001_val.txt"
CFG_JSON="$REPO_DIR/checkpoints/loop_config.json"
LOCKFILE="$REPO_DIR/checkpoints/wubu_daemon.lock"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
LOG_MD="$REPO_DIR/checkpoints/training_log.md"
DAEMON_LOG="$REPO_DIR/checkpoints/daemon.log"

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

read_cfg() {
  python3 - "$CFG_JSON" "$1" << 'PYEOF'
import json, sys, os
cfg_path, cycle = sys.argv[1], int(sys.argv[2])
cfg = {
    "chunk_steps": 400, "batch": 16, "workers": 4, "lr": 0.0015,
    "max_bytes": 4194304, "row_stride": 500, "sleep_sec": 10,
    "datasets": [{"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text"}]
}
if os.path.exists(cfg_path):
    try:
        with open(cfg_path) as f:
            cfg.update(json.load(f))
    except Exception:
        pass
ds_list = cfg.get("datasets") or [{"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text"}]
ds = ds_list[(cycle - 1) % len(ds_list)]
print(f"{cfg['chunk_steps']}|{cfg['batch']}|{cfg['workers']}|{cfg['lr']}|{cfg['max_bytes']}|{cfg['row_stride']}|{cfg['sleep_sec']}|{ds['dataset']}|{ds['config']}|{ds['split']}|{ds['field']}")
PYEOF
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
  local dataset="$5"
  local note="$6"
  python3 - "$SITREP_JSON" "$LOG_MD" "$status" "$cycle" "$offset" "$dataset" "$note" "$$" << 'PYEOF' "$eval_out"
import json, re, sys, os, datetime

sitrep_path, log_md, status, cycle, offset, dataset, note, pid, eval_out = sys.argv[1:10]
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
    "dataset": dataset,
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
    f.write(f"- [{now}] cycle={cycle} status={status} ds={dataset} step={data['step']} tokens={data['tokens_seen']} val_bpc={data['val_bpc']} best={data['best_val_bpc']} max_bn2={data['max_bn2']} offset={offset} note={note}\n")
PYEOF
}

if [ -x "$REPO_DIR/wubu_v001_fast" ] && [ -f "$CKPT" ]; then
  init_eval=$("$REPO_DIR/wubu_v001_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
  write_sitrep "starting" "$init_eval" "0" "$(get_offset)" "baseline" "baseline eval recorded"
fi

cycle=0
while true; do
  cycle=$((cycle + 1))
  sweep_stale

  # Auto-rebuild wubu_v001_fast if any C11 source/header changed
  if [ ! -x "$REPO_DIR/wubu_v001_fast" ] || [ -n "$(find "$REPO_DIR/src" "$REPO_DIR/include" -newer "$REPO_DIR/wubu_v001_fast" 2>/dev/null | head -n 1)" ]; then
    make v001-fast >> "$DAEMON_LOG" 2>&1 || true
  fi
  if [ ! -f "$CKPT" ]; then
    write_sitrep "waiting_for_checkpoint" "" "$cycle" "$(get_offset)" "none" "checkpoint missing"
    sleep 60
    continue
  fi
  if pgrep -x wubu_v001_fast >/dev/null 2>&1; then
    write_sitrep "yielding_to_manual_run" "" "$cycle" "$(get_offset)" "none" "manual wubu_v001_fast active"
    sleep 30
    continue
  fi

  IFS='|' read -r CHUNK_STEPS BATCH WORKERS LR MAX_BYTES ROW_STRIDE SLEEP_BETWEEN DS_NAME DS_CFG DS_SPLIT DS_FIELD <<< "$(read_cfg "$cycle")"
  offset=$(get_offset)
  write_sitrep "training" "" "$cycle" "$offset" "$DS_NAME" "streaming $DS_NAME ($CHUNK_STEPS steps, lr=$LR, offset=$offset)"

  if python3 "$REPO_DIR/scripts/stream_parquet.py" --dataset "$DS_NAME" --config "$DS_CFG" --split "$DS_SPLIT" --field "$DS_FIELD" --offset "$offset" --max-bytes "$MAX_BYTES" 2>>"$DAEMON_LOG" | \
     "$REPO_DIR/wubu_v001_fast" --stream-stdin --resume "$CKPT" --save "$CKPT" --save-opt \
       --steps "$CHUNK_STEPS" --batch "$BATCH" --workers "$WORKERS" --lr "$LR" >>"$DAEMON_LOG" 2>&1; then
    next_offset=$((offset + ROW_STRIDE))
    eval_out=$("$REPO_DIR/wubu_v001_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    write_sitrep "healthy" "$eval_out" "$cycle" "$next_offset" "$DS_NAME" "parquet chunk complete"
  else
    eval_out=$("$REPO_DIR/wubu_v001_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    write_sitrep "stream_retry" "$eval_out" "$cycle" "$offset" "$DS_NAME" "parquet stream error, will retry"
  fi

  sleep "$SLEEP_BETWEEN"
done
