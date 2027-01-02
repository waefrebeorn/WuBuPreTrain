#!/usr/bin/env bash
# Hot-modifiable, zero-token continuous recursive pretraining & telemetry daemon for WuBu.
# Re-reads checkpoints/loop_config.json every cycle (with W2500-1790 range validation),
# auto-rebuilds wubu_fast when C11 sources change, streams filtered+deduped HF Parquet
# with local 4-domain replay, guards against NaN/BPC spikes via auto-rollback (W2500-1786),
# seals checkpoints/wubu.best.wubu with a SHA-256 manifest (W2500-2378), and runs
# eval_scorecard.py periodically (W2500-2376).
set -euo pipefail

REPO_DIR="${WUBU_REPO_DIR:-/workspace/WuBuPreTrain}"
REPO_DIR="${REPO_DIR%/}"
[ -n "$REPO_DIR" ] || REPO_DIR="/"
CKPT="$REPO_DIR/checkpoints/wubu.wubu"
BEST_CKPT="$REPO_DIR/checkpoints/wubu.best.wubu"
BEST_MANIFEST="$REPO_DIR/checkpoints/wubu.best.manifest.json"
VAL_FILE="$REPO_DIR/data/wubu_val.txt"
FW_VAL_FILE="$REPO_DIR/data/val_fineweb_edu.txt"
REPLAY_FILE="$REPO_DIR/data/wubu_train.txt"
CFG_JSON="$REPO_DIR/checkpoints/loop_config.json"
LOCKFILE="$REPO_DIR/checkpoints/wubu_daemon.lock"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
SCORECARD_JSON="$REPO_DIR/checkpoints/scorecard.json"
EVAL_HIST_JSONL="$REPO_DIR/checkpoints/eval_history.jsonl"
QWEN_EVAL_JSON="$REPO_DIR/checkpoints/qwen_standard_eval.json"
QWEN_SNAP="$REPO_DIR/checkpoints/qwen_eval_snapshot.wubu"
QWEN_EVAL_LOCK="$REPO_DIR/checkpoints/qwen_eval.lock"
SAMPLE_LOG="$REPO_DIR/checkpoints/english_samples.log"
DOREMI_WEIGHTS="$REPO_DIR/checkpoints/doremi_weights.json"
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

write_pidfile() {
  mkdir -p "$(dirname "$PIDFILE")"
  printf '%s\n' "$$" > "${PIDFILE}.tmp"
  mv -f "${PIDFILE}.tmp" "$PIDFILE"
}

reap_children() {
  # Reap every completed background child so no zombie can accumulate.
  while wait -n 2>/dev/null; do :; done
  return 0
}

cleanup() {
  local child
  for child in $(pgrep -P "$$" 2>/dev/null || true); do
    kill -TERM "$child" 2>/dev/null || true
  done
  reap_children
  if [ -f "$PIDFILE" ] && [ "$(cat "$PIDFILE" 2>/dev/null)" = "$$" ]; then
    rm -f "$PIDFILE"
  fi
}
trap cleanup EXIT INT TERM
write_pidfile

proc_cmdline() {
  local pid="$1"
  if [ -r "/proc/$pid/cmdline" ]; then
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true
  fi
}

kill_repo_streamers() {
  # Scope the sweep to this REPO_DIR so a live daemon in another worktree is
  # never killed by this one.
  local pid cmd
  for pid in $(pgrep -f "scripts/stream_parquet.py" 2>/dev/null || true); do
    [ "$pid" = "$$" ] && continue
    cmd="$(proc_cmdline "$pid")"
    case "$cmd" in
      *"$REPO_DIR/scripts/stream_parquet.py"*) kill -TERM "$pid" 2>/dev/null || true ;;
    esac
  done
}

wubu_fast_running_in_repo() {
  # Only a manual wubu_fast from THIS repo should make the daemon yield; a run
  # in another worktree must not stall training here.
  local want pid exe cmd
  want="$(readlink -f "$REPO_DIR/wubu_fast" 2>/dev/null || printf '%s' "$REPO_DIR/wubu_fast")"
  for pid in $(pgrep -x wubu_fast 2>/dev/null || true); do
    [ "$pid" = "$$" ] && continue
    exe="$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)"
    [ -n "$exe" ] && [ "$exe" = "$want" ] && return 0
    cmd="$(proc_cmdline "$pid")"
    case "$cmd" in
      "$REPO_DIR/wubu_fast"*|*"$REPO_DIR/wubu_fast "*) return 0 ;;
    esac
  done
  return 1
}

sweep_stale() {
  kill_repo_streamers
  reap_children
}

ensure_fw_val() {
  if [ ! -s "$FW_VAL_FILE" ]; then
    python3 "$REPO_DIR/scripts/stream_parquet.py"       --dataset "HuggingFaceFW/fineweb-edu" --config "sample-10BT" --split "train" --field "text"       --offset 900000 --max-bytes 65536 --out-file "$FW_VAL_FILE" >> "$DAEMON_LOG" 2>&1 || true
  fi
}

run_periodic_qwen_eval() {
  local cycle="$1"
  [ -f "$REPO_DIR/scripts/wubu_qwen_eval.py" ] || return 0
  [ -x "$REPO_DIR/wubu_fast" ] && [ -f "$CKPT" ] || return 0
  # Snapshot the checkpoint so the background eval never races the next training
  # chunk. flock makes this single-flight; the subshell is detached and disowned
  # so the training loop never blocks and leaves no zombies behind.
  (
    exec 8>"$QWEN_EVAL_LOCK"
    flock -n 8 || exit 0
    cp "$CKPT" "$QWEN_SNAP.tmp" 2>/dev/null || exit 0
    mv -f "$QWEN_SNAP.tmp" "$QWEN_SNAP"
    python3 "$REPO_DIR/scripts/wubu_qwen_eval.py" \
      --checkpoint "$QWEN_SNAP" --bin "$REPO_DIR/wubu_fast" \
      --fast --out "$QWEN_EVAL_JSON" \
      --train-data "$REPLAY_FILE" >> "$DAEMON_LOG" 2>&1
  ) >> "$DAEMON_LOG" 2>&1 &
  disown 2>/dev/null || true
}

run_dory_mother_seed_graft() {
  local cycle="$1"
  [ -x "$REPO_DIR/wubu_fast" ] || return 0
  [ -f "$CKPT" ] || return 0
  [ -f "$REPO_DIR/scripts/wubu_dory_live_graft.py" ] || return 0
  local work copy out
  work=$(mktemp -d "${TMPDIR:-/tmp}/wubu_dory_graft.XXXXXX") || return 0
  copy="$work/wubu.copy.wubu"
  out="$work/dory_mother_seed_graft.json"
  if ! cp "$CKPT" "$copy" 2>/dev/null; then
    rm -rf -- "$work"
    return 0
  fi
  local args=()
  [ -n "$DORY_GRAFT_SHARD" ] && args+=(--shard "$DORY_GRAFT_SHARD")
  if [ -n "$DORY_GRAFT_VAL" ] && [ -s "$DORY_GRAFT_VAL" ]; then
    args+=(--val "$DORY_GRAFT_VAL")
  elif [ -s "$VAL_FILE" ]; then
    args+=(--val "$VAL_FILE")
  fi
  if python3 "$REPO_DIR/scripts/wubu_dory_live_graft.py" \
       --live "${args[@]}" --checkpoint "$copy" \
       --rows "$DORY_GRAFT_ROWS" --block-rows "$DORY_GRAFT_BLOCK_ROWS" \
       --steps "$DORY_GRAFT_STEPS" --batch "$DORY_GRAFT_BATCH" \
       --bn2-max "$DORY_GRAFT_BN2_MAX" \
       --min-bpc-drop "$DORY_GRAFT_MIN_BPC_DROP" \
       --graft-alpha "$DORY_GRAFT_ALPHA" \
       --seed "$((1000 + cycle))" --out "$out" >> "$DAEMON_LOG" 2>&1; then
    if cp "$copy" "$CKPT.dory.tmp" && mv -f "$CKPT.dory.tmp" "$CKPT"; then
      echo "[daemon] cycle=$cycle dory mother-seed graft ACCEPTED (held-out BPC win over matched control)" >> "$DAEMON_LOG"
    fi
  else
    echo "[daemon] cycle=$cycle dory mother-seed graft REJECTED (gate/rollback); live checkpoint unchanged" >> "$DAEMON_LOG"
  fi
  rm -rf -- "$work"
  return 0
}

run_periodic_rl_curriculum() {
  # Periodic D10/D11/D12 verifiable curriculum.  The helper builds a
  # fresh-seeded corpus from wubu_rl_curriculum.py, drops every prompt that
  # matches an evaluation item (wubu_sniff_tests.py), blends it with real
  # replay text, and promotes a trained snapshot only when the checkpoint is
  # healthy and the validation BPC stays inside the rollback budget.
  local cycle="$1" seed_base="$2" items="$3" steps="$4" lr="$5"
  local batch="$6" workers="$7" vmax="$8" blend_ratio="$9" max_bpc="${10}"
  [ -f "$REPO_DIR/scripts/wubu_rl_curriculum_daemon.py" ] || return 0
  [ -x "$REPO_DIR/wubu_fast" ] && [ -f "$CKPT" ] || return 0
  local seed=$((seed_base + cycle))
  local blend_arg=""
  local blend_file="${WUBU_RL_CURRICULUM_BLEND_FILE:-$REPLAY_FILE}"
  if [ -s "$blend_file" ]; then
    blend_arg="--blend-file $blend_file --blend-ratio $blend_ratio"
  fi
  local val_arg="$VAL_FILE"
  [ -s "$val_arg" ] || val_arg="$FW_VAL_FILE"
  python3 "$REPO_DIR/scripts/wubu_rl_curriculum_daemon.py" \
    --repo "$REPO_DIR" --bin "$REPO_DIR/wubu_fast" --checkpoint "$CKPT" \
    --seed "$seed" --items "$items" --value-max "$vmax" \
    --steps "$steps" --batch "$batch" --workers "$workers" --lr "$lr" \
    $blend_arg --val-file "$val_arg" --max-bpc-regression "$max_bpc" \
    --work-dir "$REPO_DIR/checkpoints/rl_curriculum" \
    --report "$REPO_DIR/checkpoints/rl_curriculum_report.json" \
    --log "$DAEMON_LOG" >> "$DAEMON_LOG" 2>&1 || true
}

longctx_eval_bpc() {
  local ckpt="$1" val="$2" out
  out=$("$REPO_DIR/wubu_fast" --eval "$ckpt" --val "$val" 2>&1 || true)
  printf '%s\n' "$out" \
    | sed -n 's/.*OVERALL val.*BPC=\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' \
    | tail -n 1
}

longctx_niah_probe() {
  local ckpt="$1"
  python3 - "$REPO_DIR" "$ckpt" <<'PYEOF'
import sys
from pathlib import Path
repo = Path(sys.argv[1])
ckpt = Path(sys.argv[2])
sys.path.insert(0, str(repo / "scripts"))
import wubu_longctx_1m_live as live
result = live.run_checkpoint_niah_ruler(repo / "wubu_fast", ckpt,
                                        [512, 1024], 2, 20261227, 300.0)
print("%d/%d" % (result["correct"], result["n_queries"]))
PYEOF
}

# Synthetic long-context retrieval (NIAH) training stage. Generates a fresh
# multi-needle key/value corpus and continues training from the live checkpoint
# with a context window that covers the whole haystack + question example.
# A temporary checkpoint is promoted only on a matched before/after win:
# strictly lower held-out NIAH BPC and strictly higher same-seed NIAH accuracy
# than the incumbent, both measured in the same cycle.
run_longctx_retrieval_training() {
  local cycle="$1" steps="$2" examples="$3" val_examples="$4"
  local doc_bytes="$5" needles="$6" lr="$7" batch="$8" window="$9"
  local questions="${10}"
  [ -f "$REPO_DIR/scripts/wubu_longctx_train.py" ] || return 0
  [ -x "$REPO_DIR/wubu_fast" ] || return 0
  [ -f "$CKPT" ] || return 0
  local work_dir="$REPO_DIR/checkpoints/longctx"
  local train_txt="$work_dir/niah_train.txt"
  local val_txt="$work_dir/niah_val.txt"
  local tmp_ckpt="${CKPT}.longctx.tmp"
  local seed=$((20261229 + cycle))
  mkdir -p "$work_dir"
  if [ "$window" -lt "$doc_bytes" ]; then
    echo "[daemon] longctx invalid config (cycle=$cycle): window=$window < doc=$doc_bytes; stage skipped" >> "$DAEMON_LOG"
    printf -- '[%s] cycle=%s status=longctx_invalid_config doc=%s window=%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$cycle" "$doc_bytes" "$window" >> "$LOG_MD"
    return 1
  fi
  if ! python3 "$REPO_DIR/scripts/wubu_longctx_train.py" \
      --out "$train_txt" --val-out "$val_txt" \
      --examples "$examples" --val-examples "$val_examples" \
      --document-bytes "$doc_bytes" --needles "$needles" \
      --questions "$questions" \
      --seed "$seed" --window-bytes "$window" >> "$DAEMON_LOG" 2>&1; then
    echo "[daemon] longctx corpus generation failed (cycle=$cycle)" >> "$DAEMON_LOG"
    return 1
  fi
  rm -f "$tmp_ckpt"
  if ! "$REPO_DIR/wubu_fast" --train "$train_txt" --val "$val_txt" \
      --resume "$CKPT" --save "$tmp_ckpt" --steps "$steps" \
      --batch "$batch" --workers "${WORKERS:-4}" --lr "$lr" \
      --ctx-len "$window" --attn-window "$window" >> "$DAEMON_LOG" 2>&1; then
    rm -f "$tmp_ckpt"
    echo "[daemon] longctx retrieval training failed (cycle=$cycle)" >> "$DAEMON_LOG"
    return 1
  fi
  if [ -f "$REPO_DIR/scripts/wubu_ckpt_tool.py" ] && \
     ! python3 "$REPO_DIR/scripts/wubu_ckpt_tool.py" verify "$tmp_ckpt" >> "$DAEMON_LOG" 2>&1; then
    rm -f "$tmp_ckpt"
    echo "[daemon] longctx checkpoint verify failed (cycle=$cycle)" >> "$DAEMON_LOG"
    return 1
  fi
  local before_bpc after_bpc before_niah after_niah promote=0
  before_bpc=$(longctx_eval_bpc "$CKPT" "$val_txt")
  after_bpc=$(longctx_eval_bpc "$tmp_ckpt" "$val_txt")
  before_niah=$(longctx_niah_probe "$CKPT")
  after_niah=$(longctx_niah_probe "$tmp_ckpt")
  if [ -n "$before_bpc" ] && [ -n "$after_bpc" ] && \
     [ -n "$before_niah" ] && [ -n "$after_niah" ] && \
     awk -v a="$after_bpc" -v b="$before_bpc" 'BEGIN { exit !(a < b) }' && \
     awk -v a="${after_niah%/*}" -v b="${before_niah%/*}" \
       'BEGIN { exit !(a > b) }'; then
    promote=1
  fi
  if [ "$promote" -ne 1 ]; then
    rm -f "$tmp_ckpt"
    echo "[daemon] cycle=$cycle longctx REJECTED: val_bpc ${before_bpc:-nan} -> ${after_bpc:-nan}, niah ${before_niah:-nan} -> ${after_niah:-nan}; checkpoint unchanged" >> "$DAEMON_LOG"
    printf -- '[%s] cycle=%s status=longctx_rejected val_bpc=%s->%s niah=%s->%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$cycle" "${before_bpc:-nan}" \
      "${after_bpc:-nan}" "${before_niah:-nan}" "${after_niah:-nan}" >> "$LOG_MD"
    return 0
  fi
  mv -f "$tmp_ckpt" "$CKPT"
  printf -- '[%s] cycle=%s status=longctx steps=%s examples=%s doc=%s needles=%s questions=%s window=%s lr=%s val_bpc=%s->%s niah=%s->%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$cycle" "$steps" "$examples" \
    "$doc_bytes" "$needles" "$questions" "$window" "$lr" \
    "$before_bpc" "$after_bpc" "$before_niah" "$after_niah" >> "$LOG_MD"
}

log_english_sample() {
  local cycle="$1"
  [ -f "$CKPT" ] || return 0
  [ -x "$REPO_DIR/wubu_fast" ] || return 0
  local prompt="${WUBU_SAMPLE_PROMPT:-The future of artificial intelligence is}"
  local text
  text=$("$REPO_DIR/wubu_fast" --load "$CKPT" \
      --prompt "$prompt" --tokens "${WUBU_SAMPLE_TOKENS:-32}" \
      --temp "${WUBU_SAMPLE_TEMP:-0.8}" --top-p 0.9 \
      --seed "$((1000 + cycle))" 2>/dev/null | LC_ALL=C tr -cd '\40-\176' | head -c 240 || true)
  if [ -n "$text" ]; then
    printf -- '[%s] cycle=%s prompt="%s" sample="%s"\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$cycle" "$prompt" "$text" >> "$SAMPLE_LOG"
  fi
}

read_cfg() {
  python3 - "$CFG_JSON" "$1" << 'PYEOF'
import json, sys, os
cfg_path, cycle = sys.argv[1], int(sys.argv[2])
cfg = {
    "chunk_steps": 400, "batch": 16, "workers": 4, "lr": 0.0001,
    "max_bytes": 4194304, "row_stride": 500, "sleep_sec": 10,
    "replay_ratio": 0.50,
    "rollback_bpc_delta": 0.75,
    "scorecard_every_cycles": 10,
    "scorecard_samples": 200,
    "qwen_eval_every_cycles": 20,
    "sample_every_cycles": 5,
    # Periodic D10/D11/D12 verifiable curriculum (scripts/wubu_rl_curriculum.py
    # via scripts/wubu_rl_curriculum_daemon.py).  0 disables.
    "rl_curriculum_every_cycles": 5,
    "rl_curriculum_seed_base": 700000,
    "rl_curriculum_items": 96,
    "rl_curriculum_steps": 64,
    "rl_curriculum_lr": 0.0002,
    "rl_curriculum_batch": 8,
    "rl_curriculum_workers": 2,
    "rl_curriculum_value_max": 19,
    "rl_curriculum_blend_ratio": 0.10,
    "rl_curriculum_max_bpc_regression": 0.15,
    "scheduler": "drr",
    "quality_filter": True,
    "dedup": True,
    "curriculum_stage": "stable",
    # Verified BPC win: GeGLU gated FFN activation.
    "ffn_act": "geglu",
    # Chunked resume runs a fixed --steps budget per invocation while the
    # checkpoint's schedule_steps_done keeps growing; plain cosine/horizon
    # schedules therefore pin LR to lr_min after the first chunk. WSD with a
    # zero decay fraction keeps LR at lr_max (after warmup) across chunks.
    "lr_schedule": "wsd",
    "decay_frac": 0.0,
    # Multi-basin default comes from hf_omni_catalog.STREAM_PROFILES["default"]:
    # FineWeb-Edu + PleIAs/SYNTH + code + math.
    "datasets": None
}
if os.path.exists(cfg_path):
    try:
        with open(cfg_path) as f:
            cfg.update(json.load(f))
    except Exception:
        pass

# Import the live-verified 50-basin catalog from this repo so the default mix
# and per-basin field names stay in sync with hf_omni_catalog.py.
catalog = None
try:
    _repo = os.path.dirname(os.path.dirname(os.path.abspath(cfg_path)))
    _scripts = os.path.join(_repo, "scripts")
    if _scripts not in sys.path:
        sys.path.insert(0, _scripts)
    import hf_omni_catalog as catalog
except Exception:
    catalog = None

def catalog_stream_field(basin):
    try:
        return catalog.stream_field(basin)
    except Exception:
        for name in getattr(basin, "text_fields", ()):
            if name in ("text", "content", "document", "markdown"):
                return name
        fields = getattr(basin, "text_fields", ())
        return fields[0] if fields else "text"

# W2500-1790: Clamp and validate config ranges before C invocation
def clamp_int(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default

def clamp_float(v, lo, hi, default):
    try:
        fv = float(v)
        if fv != fv:
            return default
        return max(lo, min(hi, fv))
    except (TypeError, ValueError):
        return default

chunk_steps = clamp_int(cfg.get("chunk_steps"), 1, 100000, 400)
batch       = clamp_int(cfg.get("batch"), 1, 512, 16)
workers     = clamp_int(cfg.get("workers"), 1, 64, 4)
lr          = clamp_float(cfg.get("lr"), 1e-6, 0.1, 0.0001)
max_bytes   = clamp_int(cfg.get("max_bytes"), 65536, 1073741824, 4194304)
row_stride  = clamp_int(cfg.get("row_stride"), 1, 100000, 500)
sleep_sec   = clamp_int(cfg.get("sleep_sec"), 1, 3600, 10)
replay_rat  = clamp_float(cfg.get("replay_ratio"), 0.0, 0.90, 0.50)
rb_delta    = clamp_float(cfg.get("rollback_bpc_delta"), 0.05, 10.0, 0.75)
sc_every    = clamp_int(cfg.get("scorecard_every_cycles"), 0, 1000, 10)
sc_samples  = clamp_int(cfg.get("scorecard_samples"), 4, 200, 200)
qwen_every  = clamp_int(cfg.get("qwen_eval_every_cycles"), 0, 10000, 20)
sample_every = clamp_int(cfg.get("sample_every_cycles"), 0, 10000, 5)
rl_every    = clamp_int(cfg.get("rl_curriculum_every_cycles"), 0, 10000, 5)
rl_seed_base = clamp_int(cfg.get("rl_curriculum_seed_base"), 1, 2000000000, 700000)
rl_items    = clamp_int(cfg.get("rl_curriculum_items"), 16, 512, 96)
rl_steps    = clamp_int(cfg.get("rl_curriculum_steps"), 1, 10000, 64)
rl_lr       = clamp_float(cfg.get("rl_curriculum_lr"), 1e-6, 1.0, 0.0002)
rl_batch    = clamp_int(cfg.get("rl_curriculum_batch"), 1, 256, 8)
rl_workers  = clamp_int(cfg.get("rl_curriculum_workers"), 1, 64, 2)
rl_vmax     = clamp_int(cfg.get("rl_curriculum_value_max"), 1, 32, 19)
rl_blend    = clamp_float(cfg.get("rl_curriculum_blend_ratio"), 0.0, 1.0, 0.10)
rl_max_bpc  = clamp_float(cfg.get("rl_curriculum_max_bpc_regression"), 0.0, 10.0, 0.15)
# Synthetic long-context retrieval (NIAH) training. Runs periodically by
# default (0 disables it); the training window must cover the whole
# haystack+question example or the needle and query never co-occur in a
# context window (wubu_longctx_train.py fails closed on that mismatch).
longctx_every   = clamp_int(cfg.get("longctx_every_cycles"), 0, 10000, 20)
longctx_steps   = clamp_int(cfg.get("longctx_steps"), 0, 100000, 1000)
longctx_examples = clamp_int(cfg.get("longctx_examples"), 1, 50000, 600)
longctx_val_examples = clamp_int(cfg.get("longctx_val_examples"), 1, 10000, 24)
longctx_doc_bytes = clamp_int(cfg.get("longctx_document_bytes"), 64, 8192, 64)
longctx_needles = clamp_int(cfg.get("longctx_needles"), 1, 16, 2)
longctx_questions = clamp_int(cfg.get("longctx_questions"), 1, 16, 2)
longctx_lr      = clamp_float(cfg.get("longctx_lr"), 1e-6, 0.1, 0.001)
longctx_batch   = clamp_int(cfg.get("longctx_batch"), 1, 128, 4)
longctx_window  = clamp_int(cfg.get("longctx_window_bytes"), 64, 8192, 384)
scheduler   = str(cfg.get("scheduler", "drr")).lower()
if scheduler not in ("weighted", "drr"):
    scheduler = "weighted"
stage       = str(cfg.get("curriculum_stage", "stable")).lower()
if stage not in ("stable", "anneal"):
    stage = "stable"

stream_flags = [f"--scheduler {scheduler}", f"--curriculum-stage {stage}"]
if cfg.get("quality_filter", True):
    stream_flags.append("--quality-filter")
if cfg.get("dedup", True):
    stream_flags.append("--dedup")

raw_ds = cfg.get("datasets")
if not raw_ds and catalog is not None:
    try:
        raw_ds = catalog.stream_profile_specs("default")
    except Exception:
        raw_ds = None
if not raw_ds:
    raw_ds = [
        {"dataset": "HuggingFaceFW/fineweb-edu", "config": "default", "split": "train", "field": "text", "weight": 0.40},
        {"dataset": "PleIAs/SYNTH", "config": "default", "split": "train", "field": "query+synthetic_reasoning+synthetic_answer", "weight": 0.25},
        {"dataset": "codeparrot/codeparrot-clean", "config": "default", "split": "train", "field": "content", "weight": 0.20},
        {"dataset": "open-r1/OpenR1-Math-220k", "config": "default", "split": "train", "field": "problem+solution+answer", "weight": 0.15},
    ]
if isinstance(raw_ds, dict):
    raw_ds = [raw_ds]
mix = []
for entry in raw_ds:
    if not isinstance(entry, dict):
        continue
    ds = entry.get("dataset", "HuggingFaceFW/fineweb-edu")
    b = catalog.BASINS_BY_ID.get(ds) if catalog is not None else None
    item = {
        "dataset": ds,
        "config": entry.get("config") or (b.config if b is not None else "default"),
        "split": entry.get("split") or (b.split if b is not None else "train"),
        "field": entry.get("field") or (catalog_stream_field(b) if b is not None else "text"),
        "weight": clamp_float(entry.get("weight", 1.0), 0.01, 100.0, 1.0),
    }
    if entry.get("offset") is not None:
        item["offset"] = max(0, int(entry["offset"]))
    mix.append(item)
if not mix:
    mix = [{"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text", "weight": 1.0}]
primary = mix[0]
mix_label = "+".join(str(e["dataset"]) for e in mix) if len(mix) > 1 else str(primary["dataset"])

extra = []
for k, flag in [
    ("loops", "--loops"), ("loop_alpha", "--loop-alpha"), ("lambda_conf", "--lambda-conf"),
    ("tangent_beta", "--tangent-beta"), ("c_min_base", "--c-min-base"), ("c_min_ratio", "--c-min-ratio"),
    ("logit_softcap", "--logit-softcap"), ("ema_decay", "--ema-decay"),
]:
    if k in cfg and cfg[k] is not None:
        extra.append(f"{flag} {cfg[k]}")
for k, flag, allowed in [
    ("opt", "--opt", ("adamw", "muon")),
    ("lr_schedule", "--schedule", ("wsd", "cosine", "1sqrt")),
    ("muon_lr", "--muon-lr", None),
    ("z_loss", "--z-loss", None),
    ("grad_accum", "--grad-accum", None),
    ("decay_frac", "--wsd-decay-frac", None),
    ("rope_base", "--rope-base", None),
    ("ffn_act", "--ffn-act", ("swiglu", "reglu", "geglu", "relu2")),
]:
    if k in cfg and cfg[k] is not None:
        val = cfg[k]
        if allowed is not None and str(val).lower() not in allowed:
            continue
        extra.append(f"{flag} {val}")
extra_flags = " ".join(extra)
mix_json = json.dumps(mix, separators=(",", ":"))
stream_flags_str = " ".join(stream_flags)
# Dory2.0 mother-seed graft into the live checkpoint: every knob is read
# from loop_config["dory_mother_seed"], with conservative defaults.
dory = cfg.get("dory_mother_seed") or {}
if not isinstance(dory, dict):
    dory = {}
dory_enabled   = 1 if dory.get("enabled", False) else 0
dory_every     = clamp_int(dory.get("every_cycles"), 1, 100000, 20)
dory_shard     = str(dory.get("shard", "") or "").replace("|", "")
dory_rows      = clamp_int(dory.get("rows"), 1, 1000000, 64)
dory_block     = clamp_int(dory.get("block_rows"), 1, 1000000, 32)
dory_steps     = clamp_int(dory.get("steps"), 1, 100000, 8)
dory_batch     = clamp_int(dory.get("batch"), 1, 512, 4)
dory_bn2_max   = clamp_float(dory.get("bn2_max"), 0.05, 0.999, 0.85)
dory_min_drop  = clamp_float(dory.get("min_bpc_drop"), 0.0, 100.0, 0.001)
dory_alpha     = clamp_float(dory.get("graft_alpha"), 0.0, 1.0, 0.5)
dory_val       = str(dory.get("val", "") or "").replace("|", "")
print(f"{chunk_steps}|{batch}|{workers}|{lr}|{max_bytes}|{row_stride}|{sleep_sec}|{replay_rat}|{mix_label}|{primary['config']}|{primary['split']}|{primary['field']}|{extra_flags}|{mix_json}|{rb_delta}|{sc_every}|{sc_samples}|{qwen_every}|{sample_every}|{stream_flags_str}|{rl_every}|{rl_seed_base}|{rl_items}|{rl_steps}|{rl_lr}|{rl_batch}|{rl_workers}|{rl_vmax}|{rl_blend}|{rl_max_bpc}|{dory_enabled}|{dory_every}|{dory_shard}|{dory_rows}|{dory_block}|{dory_steps}|{dory_batch}|{dory_bn2_max}|{dory_min_drop}|{dory_alpha}|{dory_val}|{longctx_every}|{longctx_steps}|{longctx_examples}|{longctx_val_examples}|{longctx_doc_bytes}|{longctx_needles}|{longctx_questions}|{longctx_lr}|{longctx_batch}|{longctx_window}")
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

get_resumed_cycle() {
  python3 - "$REPO_DIR/checkpoints/loop_state.json" << 'PYEOF'
import json, sys, os
path = sys.argv[1]
try:
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("cycle") is not None:
            print(max(0, int(data["cycle"])))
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
  local rb_delta="${9:-0.75}"
  local best_eval_out="${10:-}"
  local best_fw_eval_out="${11:-}"
  python3 - "$SITREP_JSON" "$LOG_MD" "$EVAL_HIST_JSONL" "$CKPT" "$BEST_CKPT" "$BEST_MANIFEST" "$REPO_DIR/scripts/wubu_ckpt_tool.py" "$status" "$cycle" "$offset" "$dataset" "$replay_ratio" "$note" "$$" "$rb_delta" << 'PYEOF' "$eval_out" "$fw_eval_out" "$best_eval_out" "$best_fw_eval_out"
import json, math, re, sys, os, shutil, subprocess, datetime, time

(sitrep_path, log_md, eval_hist_path, ckpt_path, best_ckpt_path, best_manifest_path, ckpt_tool,
 status, cycle, offset, dataset, replay_ratio, note, pid, rb_delta, eval_out, fw_eval_out,
 best_eval_out, best_fw_eval_out) = sys.argv[1:20]
sys.path.insert(0, os.path.dirname(os.path.abspath(ckpt_tool)))
from wubu_daemon_archive import archive_checkpoint_path
now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
rb_delta_f = float(rb_delta)

def grab(text, pattern, default=None):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default

step     = grab(eval_out, r"step=(\d+)")
tokens   = grab(eval_out, r"tokens=(\d+)")
val_bpc  = grab(eval_out, r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
fw_bpc   = grab(fw_eval_out, r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
best_val_anchor = grab(best_eval_out, r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
best_fw_anchor = grab(best_fw_eval_out, r"OVERALL val[^\n]*BPC=([0-9]+\.[0-9]+)")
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

def as_float(value):
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None

# Anchor the incumbent best on a fresh measurement at startup. A persisted
# best_val_bpc can outlive the checkpoint it described (missing wubu.best.wubu),
# which would otherwise block every genuinely better checkpoint forever.
if status == "starting":
    best_bpc = as_float(best_val_anchor)
    best_fw_bpc = as_float(best_fw_anchor)
else:
    best_bpc = as_float(prev.get("best_val_bpc"))
    best_fw_bpc = as_float(prev.get("best_fineweb_val_bpc"))

rollback_count = int(prev.get("rollback_count") or 0)
rolled_back = False
best_updated = False
ckpt_healthy = True

# Verify checkpoint health (NaN/Inf & FNV-1a) when a chunk completes
if status == "healthy" and os.path.exists(ckpt_path) and os.path.exists(ckpt_tool):
    chk = subprocess.run([sys.executable, ckpt_tool, "verify", ckpt_path], capture_output=True, text=True)
    ckpt_healthy = (chk.returncode == 0)

# W2500-1786: Auto-rollback on NaN/unhealthy checkpoint or sharp BPC spike
vb = as_float(val_bpc)
fb = as_float(fw_bpc)
prev_val_bpc = prev.get("val_bpc")
prev_fw_bpc = prev.get("fineweb_val_bpc")
if vb is None and status == "healthy":
    # Telemetry hygiene: a healthy cycle must never log null val_bpc.
    vb = as_float(prev_val_bpc)
spike = (
    status == "healthy"
    and best_bpc is not None
    and (
        not ckpt_healthy
        or vb is None
        or (vb > best_bpc + rb_delta_f)
    )
)
if spike and os.path.exists(best_ckpt_path):
    archive_path = None
    if os.path.exists(ckpt_path):
        archive_dir = os.path.join(os.path.dirname(ckpt_path) or ".", "archive")
        candidate = archive_checkpoint_path(archive_dir)
        try:
            shutil.copy2(ckpt_path, candidate)
            archive_path = candidate
        except OSError as exc:
            try:
                os.remove(candidate)
            except OSError:
                pass
            note = f"{note} [ROLLBACK HELD: could not preserve newer checkpoint: {exc}]"
    if archive_path is not None or not os.path.exists(ckpt_path):
        tmp_restore = ckpt_path + ".rollback.tmp"
        shutil.copy2(best_ckpt_path, tmp_restore)
        os.replace(tmp_restore, ckpt_path)
        rollback_count += 1
        rolled_back = True
        status = "auto_rollback"
        note = (f"{note} [AUTO-ROLLBACK to best_bpc={float(best_bpc):.4f} after "
                f"spike/unhealthy val_bpc={vb}; newer checkpoint preserved at {archive_path}]")
elif (status == "healthy" and vb is not None and ckpt_healthy
      and os.path.exists(ckpt_path)
      and (best_bpc is None or vb < best_bpc or not os.path.exists(best_ckpt_path))):
    # Promotion is only allowed on a healthy cycle whose FineWeb BPC does not
    # regress relative to the incumbent best checkpoint.
    promote = True
    if fb is None:
        promote = False
        note = f"{note} [PROMOTION HELD: fineweb BPC unavailable]"
    elif best_fw_bpc is not None and fb > best_fw_bpc:
        promote = False
        note = f"{note} [PROMOTION HELD: fineweb BPC regressed {fb:.4f} > best {best_fw_bpc:.4f}]"
    if promote:
        # W2500-2399 & W2500-2478: Gate promotion on eval gate + checkpoint verify + slop floor
        eval_gate_ok = True
        if os.path.exists(ckpt_tool):
            vr = subprocess.run([sys.executable, ckpt_tool, "verify", ckpt_path], capture_output=True, text=True, timeout=30)
            if vr.returncode != 0:
                eval_gate_ok = False
                note = f"{note} [PROMOTION HELD: ckpt verify failed]"
        if eval_gate_ok and max_bn2 is not None and float(max_bn2) >= 0.99:
            eval_gate_ok = False
            note = f"{note} [PROMOTION HELD: max_bn2={max_bn2} >= 0.99]"
        slop_ok = eval_gate_ok
        wubu_bin = os.path.join(os.path.dirname(os.path.dirname(ckpt_path)) or ".", "wubu_fast")
        if slop_ok and os.path.isfile(wubu_bin) and os.access(wubu_bin, os.X_OK):
            sr = subprocess.run([wubu_bin, "--eval", ckpt_path, "--slop-gate"], capture_output=True, text=True, timeout=30)
            if sr.returncode == 2:
                slop_ok = False
                note = f"{note} [PROMOTION HELD: slop_gate failed]"
        if slop_ok:
            tmp_best = best_ckpt_path + ".tmp"
            shutil.copy2(ckpt_path, tmp_best)
            os.replace(tmp_best, best_ckpt_path)
            best_updated = True
            best_bpc = vb
            best_fw_bpc = fb
            # W2500-2378: Seal best checkpoint with atomic SHA-256 manifest
            if os.path.exists(ckpt_tool):
                subprocess.run(
                    [sys.executable, ckpt_tool, "manifest", best_ckpt_path, "--write", best_manifest_path],
                    capture_output=True,
                    text=True,
                )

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
    "val_bpc": vb if (vb is not None and not rolled_back) else prev.get("val_bpc"),
    "best_val_bpc": best_bpc,
    "fineweb_val_bpc": fb if fb is not None else prev.get("fineweb_val_bpc"),
    "best_fineweb_val_bpc": best_fw_bpc,
    "best_ckpt_protected": os.path.exists(best_ckpt_path),
    "best_manifest_sealed": os.path.exists(best_manifest_path),
    "rollback_count": rollback_count,
    "max_bn2": float(max_bn2) if max_bn2 else prev.get("max_bn2"),
    "curvatures": curv if curv else prev.get("curvatures"),
    "throughput_tok_s": float(tok_s) if tok_s else prev.get("throughput_tok_s"),
    "scorecard": prev.get("scorecard"),
    "note": note + (" [NEW BEST SAVED+SEALED]" if best_updated else ""),
}

tmp = sitrep_path + ".tmp"
with open(tmp, "w") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, sitrep_path)

# W2500-1756: Persist stream byte and Parquet row cursor ledger to loop_state.json
loop_state_path = os.path.join(os.path.dirname(sitrep_path) or ".", "loop_state.json")
loop_state = {
    "updated_at": now,
    "cycle": int(cycle),
    "step": data.get("step"),
    "tokens_seen": data.get("tokens_seen"),
    "parquet_offset": int(offset),
    "parquet_offsets": parquet_offsets,
}
tmp_ls = loop_state_path + ".tmp"
with open(tmp_ls, "w") as f:
    json.dump(loop_state, f, indent=2)
os.replace(tmp_ls, loop_state_path)

# W2500-2376: Append machine-readable eval history record
if eval_out:
    hist_rec = {
        "timestamp": now,
        "cycle": int(cycle),
        "status": status,
        "step": data["step"],
        "tokens_seen": data["tokens_seen"],
        "val_bpc": vb if vb is not None else prev_val_bpc,
        "best_val_bpc": best_bpc,
        "fineweb_val_bpc": fb if fb is not None else prev_fw_bpc,
        "max_bn2": data["max_bn2"],
        "rolled_back": rolled_back,
    }
    with open(eval_hist_path, "a") as hf:
        hf.write(json.dumps(hist_rec, sort_keys=True) + "\n")

with open(log_md, "a") as f:
    f.write(f"- [{now}] cycle={cycle} status={status} ds={dataset} replay={replay_ratio} step={data['step']} tokens={data['tokens_seen']} val_bpc={data['val_bpc']} best={data['best_val_bpc']} fw_bpc={data['fineweb_val_bpc']} max_bn2={data['max_bn2']} rollbacks={rollback_count} offset={offset} note={data['note']}\n")
PYEOF
}

ensure_fw_val

cycle=$(get_resumed_cycle)

if [ -x "$REPO_DIR/wubu_fast" ] && [ -f "$CKPT" ]; then
  init_eval=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
  init_fw_eval=""
  [ -s "$FW_VAL_FILE" ] && init_fw_eval=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
  init_best_eval=""
  [ -f "$BEST_CKPT" ] && init_best_eval=$("$REPO_DIR/wubu_fast" --eval "$BEST_CKPT" --val "$VAL_FILE" 2>&1 || true)
  init_best_fw_eval=""
  [ -f "$BEST_CKPT" ] && [ -s "$FW_VAL_FILE" ] && init_best_fw_eval=$("$REPO_DIR/wubu_fast" --eval "$BEST_CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
  write_sitrep_and_protect_best "starting" "$init_eval" "$init_fw_eval" "$cycle" "$(get_offset)" "baseline" "0.50" "baseline eval recorded" "0.75" "$init_best_eval" "$init_best_fw_eval"
fi

lr_damp_factor="1.0"
stream_retry_streak=0
retry_sleep=0
while true; do
  cycle=$((cycle + 1))
  write_pidfile
  sweep_stale
  ensure_fw_val

  # Auto-rebuild wubu_fast if any C11 source/header changed
  if [ ! -x "$REPO_DIR/wubu_fast" ] || [ -n "$(find "$REPO_DIR/src" "$REPO_DIR/include" -newer "$REPO_DIR/wubu_fast" 2>/dev/null | head -n 1)" ]; then
    make wubu-fast >> "$DAEMON_LOG" 2>&1 || true
  fi
  if [ ! -f "$CKPT" ]; then
    write_sitrep_and_protect_best "waiting_for_checkpoint" "" "" "$cycle" "$(get_offset)" "none" "0.50" "checkpoint missing" "0.75"
    sleep 60
    continue
  fi
  if wubu_fast_running_in_repo; then
    write_sitrep_and_protect_best "yielding_to_manual_run" "" "" "$cycle" "$(get_offset)" "none" "0.50" "manual wubu_fast active" "0.75"
    sleep 30
    continue
  fi

  IFS='|' read -r CHUNK_STEPS BATCH WORKERS LR MAX_BYTES ROW_STRIDE SLEEP_BETWEEN REPLAY_RATIO DS_NAME DS_CFG DS_SPLIT DS_FIELD EXTRA_FLAGS MIX_SPEC RB_DELTA SC_EVERY SC_SAMPLES QWEN_EVERY SAMPLE_EVERY STREAM_FLAGS RL_CURR_EVERY RL_CURR_SEED_BASE RL_CURR_ITEMS RL_CURR_STEPS RL_CURR_LR RL_CURR_BATCH RL_CURR_WORKERS RL_CURR_VALUE_MAX RL_CURR_BLEND_RATIO RL_CURR_MAX_BPC DORY_GRAFT DORY_GRAFT_EVERY DORY_GRAFT_SHARD DORY_GRAFT_ROWS DORY_GRAFT_BLOCK_ROWS DORY_GRAFT_STEPS DORY_GRAFT_BATCH DORY_GRAFT_BN2_MAX DORY_GRAFT_MIN_BPC_DROP DORY_GRAFT_ALPHA DORY_GRAFT_VAL LONGCTX_EVERY LONGCTX_STEPS LONGCTX_EXAMPLES LONGCTX_VAL_EXAMPLES LONGCTX_DOC_BYTES LONGCTX_NEEDLES LONGCTX_QUESTIONS LONGCTX_LR LONGCTX_BATCH LONGCTX_WINDOW <<< "$(read_cfg "$cycle")"
  EFF_LR=$(python3 -c "print(f'{max(1e-6, float($LR) * float($lr_damp_factor)):.8g}')")
  offset=$(get_offset)
  DOREMI_ARG=""
  [ -f "$DOREMI_WEIGHTS" ] && DOREMI_ARG="--doremi-weights-file $DOREMI_WEIGHTS"

  write_sitrep_and_protect_best "training" "" "" "$cycle" "$offset" "$DS_NAME" "$REPLAY_RATIO" "streaming weighted mix ($DS_NAME) + ${REPLAY_RATIO} replay ($CHUNK_STEPS steps, lr=$EFF_LR, offset=$offset)" "$RB_DELTA"

  STREAM_ERR_FILE="$(mktemp "${TMPDIR:-/tmp}/wubu_stream_err.XXXXXX")"
  if python3 "$REPO_DIR/scripts/stream_parquet.py"         --mix-spec "$MIX_SPEC" --offsets-file "$PARQUET_OFFSETS" --seed "$cycle"         --max-bytes "$MAX_BYTES" $STREAM_FLAGS $DOREMI_ARG         --replay-file "$REPLAY_FILE" --replay-ratio "$REPLAY_RATIO" 2>"$STREAM_ERR_FILE" |       "$REPO_DIR/wubu_fast" --stream-stdin --resume "$CKPT" --save "$CKPT" --save-opt         --steps "$CHUNK_STEPS" --batch "$BATCH" --workers "$WORKERS" --lr "$EFF_LR" $EXTRA_FLAGS >>"$DAEMON_LOG" 2>&1; then
    cat "$STREAM_ERR_FILE" >> "$DAEMON_LOG"
    rm -f "$STREAM_ERR_FILE"
    stream_retry_streak=0
    retry_sleep=0
    reap_children
    next_offset=$(get_offset)
    eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    fw_eval_out=""
    [ -s "$FW_VAL_FILE" ] && fw_eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
    write_sitrep_and_protect_best "healthy" "$eval_out" "$fw_eval_out" "$cycle" "$next_offset" "$DS_NAME" "$REPLAY_RATIO" "replay-mixed parquet chunk complete" "$RB_DELTA"

    # Periodic gated Dory2.0 mother-seed graft into the live checkpoint. The
    # driver works on a disposable copy and promotes it only when a held-out
    # BPC win over a matched-budget control clears DORY_GRAFT_MIN_BPC_DROP.
    if [ "$DORY_GRAFT" -eq 1 ] && [ "$DORY_GRAFT_EVERY" -gt 0 ] && [ $((cycle % DORY_GRAFT_EVERY)) -eq 0 ]; then
      run_dory_mother_seed_graft "$cycle" || true
    fi
    # Periodic D10/D11/D12 verifiable curriculum (evaluation-disjoint, BPC-guarded).
    if [ "$RL_CURR_EVERY" -gt 0 ] && [ $((cycle % RL_CURR_EVERY)) -eq 0 ]; then
      run_periodic_rl_curriculum "$cycle" "$RL_CURR_SEED_BASE" "$RL_CURR_ITEMS" \
        "$RL_CURR_STEPS" "$RL_CURR_LR" "$RL_CURR_BATCH" "$RL_CURR_WORKERS" \
        "$RL_CURR_VALUE_MAX" "$RL_CURR_BLEND_RATIO" "$RL_CURR_MAX_BPC" || true
    fi

    # If auto-rollback triggered, damp LR by 0.7x for safety. A healthy chunk
    # slowly restores the damping so a transient rollback never freezes training.
    if grep -q '"status": "auto_rollback"' "$SITREP_JSON" 2>/dev/null; then
      lr_damp_factor=$(python3 -c "print(f'{max(0.1, float($lr_damp_factor) * 0.7):.4f}')")
    else
      lr_damp_factor=$(python3 -c "print(f'{min(1.0, float($lr_damp_factor) * 1.25):.4f}')")
    fi

    # Periodic live 2026 scorecard eval (W2500-2376)
    if [ "$SC_EVERY" -gt 0 ] && [ $((cycle % SC_EVERY)) -eq 0 ] && [ -f "$REPO_DIR/scripts/eval_scorecard.py" ]; then
      VAL_DOMAINS_ARG=""
      [ -s "$FW_VAL_FILE" ] && VAL_DOMAINS_ARG="--val-domains fineweb=$FW_VAL_FILE"
      scorecard_rc=0
      python3 "$REPO_DIR/scripts/eval_scorecard.py"         --checkpoint "$CKPT" --bin "$REPO_DIR/wubu_fast"         --n-samples "$SC_SAMPLES" --out "$SCORECARD_JSON"         --update-sitrep "$SITREP_JSON" --history-jsonl "$EVAL_HIST_JSONL"         --coherence-check $VAL_DOMAINS_ARG >>"$DAEMON_LOG" 2>&1 || scorecard_rc=$?
      if [ "$scorecard_rc" -ne 0 ]; then
        echo "[daemon] eval_scorecard failed with exit status $scorecard_rc" >>"$DAEMON_LOG"
        python3 - "$SITREP_JSON" "$scorecard_rc" <<'PYEOF'
import json, sys, time
path, rc = sys.argv[1], int(sys.argv[2])
try:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
except (OSError, json.JSONDecodeError):
    data = {}
data["last_scorecard_rc"] = rc
data["last_scorecard_failed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
try:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
except OSError as exc:
    sys.stderr.write("[daemon] could not record scorecard rc: %s\n" % exc)
PYEOF
      else
        python3 - "$SITREP_JSON" <<'PYEOF'
import json, sys, time
path = sys.argv[1]
try:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
except (OSError, json.JSONDecodeError):
    sys.exit(0)
if data.get("last_scorecard_rc") not in (None, 0):
    data["last_scorecard_rc"] = 0
    data["last_scorecard_ok_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
    except OSError:
        pass
PYEOF
      fi
    fi

    # Periodic real English sample logging (non-blocking smoke of live quality)
    if [ "$SAMPLE_EVERY" -gt 0 ] && [ $((cycle % SAMPLE_EVERY)) -eq 0 ]; then
      log_english_sample "$cycle" || true
    fi

    # Periodic lightweight Qwen3-standards eval on a snapshot (single-flight)
    if [ "$QWEN_EVERY" -gt 0 ] && [ $((cycle % QWEN_EVERY)) -eq 0 ]; then
      run_periodic_qwen_eval "$cycle" || true
    fi

    # Periodic synthetic long-context retrieval (NIAH) training
    if [ "$LONGCTX_EVERY" -gt 0 ] && [ $((cycle % LONGCTX_EVERY)) -eq 0 ]; then
      if ! run_longctx_retrieval_training "$cycle" "$LONGCTX_STEPS" "$LONGCTX_EXAMPLES" \
        "$LONGCTX_VAL_EXAMPLES" "$LONGCTX_DOC_BYTES" "$LONGCTX_NEEDLES" \
        "$LONGCTX_LR" "$LONGCTX_BATCH" "$LONGCTX_WINDOW" "$LONGCTX_QUESTIONS"; then
        echo "[daemon] cycle=$cycle longctx retrieval stage FAILED; live checkpoint unchanged" >> "$DAEMON_LOG"
      fi
    fi
  else
    stream_rc=$?
    cat "$STREAM_ERR_FILE" >> "$DAEMON_LOG"
    stream_err_tail="$(tail -c 400 "$STREAM_ERR_FILE" | tr '\n' ' ' | tr -d '\r')"
    [ -z "$stream_err_tail" ] && stream_err_tail="stream_parquet or wubu_fast exited non-zero (rc=$stream_rc)"
    rm -f "$STREAM_ERR_FILE"
    stream_retry_streak=$((stream_retry_streak + 1))
    retry_sleep=$((5 * stream_retry_streak))
    [ "$retry_sleep" -gt 120 ] && retry_sleep=120
    reap_children
    eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$VAL_FILE" 2>&1 || true)
    fw_eval_out=""
    [ -s "$FW_VAL_FILE" ] && fw_eval_out=$("$REPO_DIR/wubu_fast" --eval "$CKPT" --val "$FW_VAL_FILE" 2>&1 || true)
    write_sitrep_and_protect_best "stream_retry" "$eval_out" "$fw_eval_out" "$cycle" "$offset" "$DS_NAME" "$REPLAY_RATIO" "parquet stream error (rc=$stream_rc, streak=$stream_retry_streak, backoff=${retry_sleep}s): $stream_err_tail" "$RB_DELTA"
  fi

  if [ "$stream_retry_streak" -gt 0 ]; then
    sleep "$retry_sleep"
  else
    sleep "$SLEEP_BETWEEN"
  fi
done
