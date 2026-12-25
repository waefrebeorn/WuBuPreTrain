#!/usr/bin/env bash
# Hot-modifiable, zero-token continuous recursive pretraining & telemetry daemon for WuBu.
# Re-reads checkpoints/loop_config.json every cycle, auto-rebuilds wubu_fast when C11 sources change,
# mixes live HF Parquet streaming with local 4-domain replay, and protects checkpoints/wubu.best.wubu.
set -euo pipefail

REPO_DIR="/workspace/WuBuPreTrain"
CKPT="$REPO_DIR/checkpoints/wubu.wubu"
BEST_CKPT="$REPO_DIR/checkpoints/wubu.best.wubu"
VAL_FILE="$REPO_DIR/data/wubu_val.txt"
FW_VAL_FILE="$REPO_DIR/data/val_fineweb_edu.txt"
REPLAY_FILE="$REPO_DIR/data/wubu_train.txt"
CFG_JSON="$REPO_DIR/checkpoints/loop_config.json"
LOCKFILE="$REPO_DIR/checkpoints/wubu_daemon.lock"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
PARQUET_OFFSETS="$REPO_DIR/checkpoints/parquet_offsets.json"
LOG_MD="$REPO_DIR/checkpoints/training_log.md"
DAEMON_LOG="$REPO_DIR/checkpoints/daemon.log"

cd "$REPO_DIR"
mkdir -p checkpoints data

# Rock-solid singleton lock held for the lifetime of the daemon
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

ensure_fw_val() {
  if [ ! -s "$FW_VAL_FILE" ]; then
    python3 "$REPO_DIR/scripts/stream_parquet.py"       --dataset "HuggingFaceFW/fineweb-edu" --config "sample-10BT" --split "train" --field "text"       --offset 900000 --max-bytes 65536 --out-file "$FW_VAL_FILE" >> "$DAEMON_LOG" 2>&1 || true
  fi
}

read_cfg() {
  python3 - "$CFG_JSON" "$1" << 'PYEOF'
import json, sys, os
cfg_path, cycle = sys.argv[1], int(sys.argv[2])
cfg = {
    "chunk_steps": 400, "batch": 16, "workers": 4, "lr": 0.0008,
    "max_bytes": 4194304, "row_stride": 500, "sleep_sec": 10,
    "replay_ratio": 0.50,
    "datasets": [{"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text"}]
}
if os.path.exists(cfg_path):
    try:
        with open(cfg_path) as f:
            cfg.update(json.load(f))
    except Exception:
        pass
raw_ds = cfg.get("datasets") or [{"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text"}]
if isinstance(raw_ds, dict):
    raw_ds = [raw_ds]
mix = []
for entry in raw_ds:
    if not isinstance(entry, dict):
        continue
    item = {
        "dataset": entry.get("dataset", "HuggingFaceFW/fineweb-edu"),
        "config": entry.get("config", "sample-10BT"),
        "split": entry.get("split", "train"),
        "field": entry.get("field", "text"),
        "weight": float(entry.get("weight", 1.0)),
    }
    if entry.get("offset") is not None:
        item["offset"] = int(entry["offset"])
    mix.append(item)
if not mix:
    mix = [{"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text", "weight": 1.0}]
primary = mix[0]
mix_label = "+".join(str(e["dataset"]) for e in mix) if len(mix) > 1 else str(primary["dataset"])
extra = []
for k, flag in [("loops", "--loops"), ("loop_alpha", "--loop-alpha"), ("lambda_conf", "--lambda-conf"), ("tangent_beta", "--tangent-beta"), ("c_min_base", "--c-min-base"), ("c_min_ratio", "--c-min-ratio")]:
    if k in cfg and cfg[k] is not None:
        extra.append(f"{flag} {cfg[k]}")
for k, flag, allowed in [
    ("opt", "--opt", ("adamw", "muon")),
    ("lr_schedule", "--lr-schedule", ("wsd", "cosine")),
    ("muon_lr", "--muon-lr", None),
    ("z_loss", "--z-loss", None),
    ("grad_accum", "--grad-accum", None),
    ("decay_frac", "--decay-frac", None),
    ("rope_base", "--rope-base", None),
    ("ctx_scale", "--ctx-scale", None),
]:
    if k in cfg and cfg[k] is not None:
        val = cfg[k]
        if allowed is not None and str(val).lower() not in allowed:
            continue
        extra.append(f"{flag} {val}")
extra_flags = " ".join(extra)
mix_json = json.dumps(mix, separators=(",", ":"))
print(f"{cfg['chunk_steps']}|{cfg['batch']}|{cfg['workers']}|{cfg['lr']}|{cfg['max_bytes']}|{cfg['row_stride']}|{cfg['sleep_sec']}|{cfg.get('replay_ratio', 0.50)}|{mix_label}|{primary['config']}|{primary['split']}|{primary['field']}|{extra_flags}|{mix_json}")
PYEOF
}

get_offset() {
  python3 - "$PARQUET_OFFSETS" "$SITREP_JSON" << 'PYEOF'
import json, sys, os
off_path, sitrep = sys.argv[1], sys.argv[2]
try:
    if os.path.exists(off_path):
        with open(off_path) as f:
            data = json.load(f)
        if isinstance(data, dict) and data:
            total = 0
            for v in data.values():
                try:
                    total += int(v)
                except (TypeError, ValueError):
                    pass
            print(total)
            sys.exit(0)
except Exception:
    pass
if os.path.exists(sitrep):
    try:
        with open(sitrep) as f:
            print(int(json.load(f).get("parquet_offset", 0)))
            sys.exit(0)
    except Exception:
        pass
print(0)
PYEOF
}

write_sitrep_and_protect_best() {
  local status="$1"
  local eval_out="$2"
  local fw_eval_out="$3"
  local cycle="$4"
  local offset="$5"
  local dataset="$6"
  local replay_ratio="$7"
  local note="$8"
  python3 - "$SITREP_JSON" "$LOG_MD" "$CKPT" "$BEST_CKPT" "$status" "$cycle" "$offset" "$dataset" "$replay_ratio" "$note" "$$" << 'PYEOF' "$eval_out" "$fw_eval_out"
import json, re, sys, os, shutil, datetime

(sitrep_path, log_md, ckpt_path, best_ckpt_path, status, cycle, offset,
 dataset, replay_ratio, note, pid, eval_out, fw_eval_out) = sys.argv[1:14]
now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

def grab(text, pattern, default=None):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default

step     = grab(eval_out, r"step=(\d+)")
tokens   = grab(eval_out, r"tokens=(\d+)")
val_bpc  = grab(eval_out, r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
fw_bpc   = grab(fw_eval_out, r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
max_bn2  = grab(eval_out, r"max_bn2=([0-9]+\.[0-9]+)")
tok_s    = grab(eval_out, r"([0-9]+(?:\.[0-9]+)?)\s*tok/s")
curv     = grab(eval_out, r"Learned curvatures c_l:\s*(\[[^\]]+\])")

prev = {}
if os.path.exists(sitrep_path):
    try:
        with open(sitrep_path) as f:
            prev = json.load(f)
    except Exception:
        prev = {}

best_bpc = prev.get("best_val_bpc")
best_updated = False
if val_bpc is not None:
    vb = float(val_bpc)
    if best_bpc is None or vb < float(best_bpc) or not os.path.exists(best_ckpt_path):
        if best_bpc is None or vb < float(best_bpc):
            best_bpc = vb
        if os.path.exists(ckpt_path):
            tmp_best = best_ckpt_path + ".tmp"
            shutil.copy2(ckpt_path, tmp_best)
            os.replace(tmp_best, best_ckpt_path)
            best_updated = True

best_fw_bpc = prev.get("best_fineweb_val_bpc")
if fw_bpc is not None:
    fb = float(fw_bpc)
    if best_fw_bpc is None or fb < float(best_fw_bpc):
        best_fw_bpc = fb

parquet_offsets = {}
offsets_path = os.path.join(os.path.dirname(sitrep_path) or ".", "parquet_offsets.json")
try:
    if os.path.exists(offsets_path):
        with open(offsets_path) as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            for k, v in loaded.items():
                try:
                    parquet_offsets[str(k)] = int(v)
                except (TypeError, ValueError):
                    pass
except Exception:
    parquet_offsets = {}

data = {
    "updated_at": now,
    "status": status,
    "daemon_pid": int(pid),
    "cycle": int(cycle),
    "dataset": dataset,
    "replay_ratio": float(replay_ratio),
    "parquet_offset": int(offset),
    "parquet_offsets": parquet_offsets,
    "step": int(step) if step else prev.get("step"),
    "tokens_seen": int(tokens) if tokens else prev.get("tokens_seen"),
    "val_bpc": float(val_bpc) if val_bpc else prev.get("val_bpc"),
    "best_val_bpc": best_bpc,
    "fineweb_val_bpc": float(fw_bpc) if fw_bpc else prev.get("fineweb_val_bpc"),
    "best_fineweb_val_bpc": best_fw_bpc,
    "best_ckpt_protected": os.path.exists(best_ckpt_path),
    "max_bn2": float(max_bn2) if max_bn2 else prev.get("max_bn2"),
    "curvatures": curv if curv else prev.get("curvatures"),
    "throughput_tok_s": float(tok_s) if tok_s else prev.get("throughput_tok_s"),
    "note": note + (" [NEW BEST SAVED]" if best_updated else ""),
}

tmp = sitrep_path + ".tmp"
with open(tmp, "w") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, sitrep_path)

with open(log_md, "a") as f:
    f.write(f"- [{now}] cycle={cycle} status={status} ds={dataset} replay={replay_ratio} step={data['step']} tokens={data['tokens_seen']} val_bpc={data['val_bpc']} best={data['best_val_bpc']} fw_bpc={data['fineweb_val_bpc']} max_bn2={data['max_bn2']} offset={offset} note={data['note']}\n")
PYEOF
}

ensure_fw_val

if [ -x "$REPO_DIR/wubu_fast" ] && [ -f "$CKPT" ]; then
  init_eval=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
  init_fw_eval=""
  [ -s "$FW_VAL_FILE" ] && init_fw_eval=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
  write_sitrep_and_protect_best "starting" "$init_eval" "$init_fw_eval" "0" "$(get_offset)" "baseline" "0.50" "baseline eval recorded"
fi

cycle=0
while true; do
  cycle=$((cycle + 1))
  sweep_stale
  ensure_fw_val

  # Auto-rebuild wubu_fast if any C11 source/header changed
  if [ ! -x "$REPO_DIR/wubu_fast" ] || [ -n "$(find "$REPO_DIR/src" "$REPO_DIR/include" -newer "$REPO_DIR/wubu_fast" 2>/dev/null | head -n 1)" ]; then
    make wubu-fast >> "$DAEMON_LOG" 2>&1 || true
  fi
  if [ ! -f "$CKPT" ]; then
    write_sitrep_and_protect_best "waiting_for_checkpoint" "" "" "$cycle" "$(get_offset)" "none" "0.50" "checkpoint missing"
    sleep 60
    continue
  fi
  if pgrep -x wubu_fast >/dev/null 2>&1; then
    write_sitrep_and_protect_best "yielding_to_manual_run" "" "" "$cycle" "$(get_offset)" "none" "0.50" "manual wubu_fast active"
    sleep 30
    continue
  fi

  IFS='|' read -r CHUNK_STEPS BATCH WORKERS LR MAX_BYTES ROW_STRIDE SLEEP_BETWEEN REPLAY_RATIO DS_NAME DS_CFG DS_SPLIT DS_FIELD EXTRA_FLAGS MIX_SPEC <<< "$(read_cfg "$cycle")"
  offset=$(get_offset)
  write_sitrep_and_protect_best "training" "" "" "$cycle" "$offset" "$DS_NAME" "$REPLAY_RATIO" "streaming weighted mix ($DS_NAME) + ${REPLAY_RATIO} replay ($CHUNK_STEPS steps, lr=$LR, offset=$offset)"

  if python3 "$REPO_DIR/scripts/stream_parquet.py" \
        --mix-spec "$MIX_SPEC" --offsets-file "$PARQUET_OFFSETS" --seed "$cycle" \
        --max-bytes "$MAX_BYTES" \
        --replay-file "$REPLAY_FILE" --replay-ratio "$REPLAY_RATIO" 2>>"$DAEMON_LOG" | \
      "$REPO_DIR/wubu_fast" --stream-stdin --resume "$CKPT" --save "$CKPT" --save-opt \
        --steps "$CHUNK_STEPS" --batch "$BATCH" --workers "$WORKERS" --lr "$LR" $EXTRA_FLAGS >>"$DAEMON_LOG" 2>&1; then
    next_offset=$(get_offset)
    eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    fw_eval_out=""
    [ -s "$FW_VAL_FILE" ] && fw_eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
    write_sitrep_and_protect_best "healthy" "$eval_out" "$fw_eval_out" "$cycle" "$next_offset" "$DS_NAME" "$REPLAY_RATIO" "replay-mixed parquet chunk complete"
  else
    eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    fw_eval_out=""
    [ -s "$FW_VAL_FILE" ] && fw_eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
    write_sitrep_and_protect_best "stream_retry" "$eval_out" "$fw_eval_out" "$cycle" "$offset" "$DS_NAME" "$REPLAY_RATIO" "parquet stream error, will retry"
  fi

  sleep "$SLEEP_BETWEEN"
done
