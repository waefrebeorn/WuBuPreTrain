#!/usr/bin/env bash
# Zero-Grok-Bot-token Agentastic Swarm Wave Runner for ~ WuBu ~
# Offloads 100% of coding, refactoring, auditing, and research to Agentastic's free model
# (`agentastic exec --subagents --dangerously-bypass-approvals-and-sandbox`) inside isolated
# git worktrees, plus automatic `-Werror`, `make test`, `make san`, and regression verification.
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="${WUBU_REPO_ROOT:-/workspace/WuBuPreTrain}"
AGENTASTIC_BIN="${AGENTASTIC_BIN:-/home/box/.agentastic/bin/agentastic}"
KEENABLE_BIN="${KEENABLE_BIN:-/home/box/.cargo/bin/keenable}"
STATE_ROOT="${WUBU_SWARM_STATE_ROOT:-/tmp/wubu_swarm}"
PLAN_FILE="${WUBU_SWARM_PLAN:-$REPO_ROOT/research/swarm_wave_plan.json}"
MAX_WORKERS="${WUBU_MAX_WORKERS:-5}"

usage() {
  cat << 'USAGE'
Usage:
  scripts/agentastic_swarm_wave.sh launch <wave_id> <branch> <worktree_dir> <prompt_file>
  scripts/agentastic_swarm_wave.sh review <worktree_dir> [out_file]
  scripts/agentastic_swarm_wave.sh verify <worktree_dir>
  scripts/agentastic_swarm_wave.sh status [wave_id]
  scripts/agentastic_swarm_wave.sh stop <wave_id>
  scripts/agentastic_swarm_wave.sh preflight [--plan <plan.json>] [--max-workers N]
  scripts/agentastic_swarm_wave.sh clean-stale [--dry-run]
  scripts/agentastic_swarm_wave.sh auto-queue [--wave <wave_id>] [--plan <plan.json>]
                                             [--max-workers N] [--dry-run] [--force]
USAGE
}

active_worker_count() {
  local count=0
  if [[ -d "$STATE_ROOT" ]]; then
    local run_dir run_status run_pid
    for run_dir in "$STATE_ROOT"/*; do
      [[ -d "$run_dir" ]] || continue
      run_status="$(cat "$run_dir/status.txt" 2>/dev/null || true)"
      run_pid="$(cat "$run_dir/worker.pid" 2>/dev/null || true)"
      if [[ "$run_status" == RUNNING* && "$run_pid" =~ ^[0-9]+$ ]] && kill -0 "$run_pid" 2>/dev/null; then
        count=$((count + 1))
      fi
    done
  fi
  printf '%s\n' "$count"
}

scoped_zombie_count() {
  local count=0
  # Zombies parented by any swarm worker we launched.
  if [[ -d "$STATE_ROOT" ]]; then
    local pid_file run_pid child_zombies
    for pid_file in "$STATE_ROOT"/*/worker.pid; do
      [[ -f "$pid_file" ]] || continue
      run_pid="$(cat "$pid_file" 2>/dev/null || true)"
      [[ "$run_pid" =~ ^[0-9]+$ ]] || continue
      child_zombies="$(ps -eo ppid=,stat= 2>/dev/null | awk -v p="$run_pid" '$1 == p && $2 ~ /^Z/' | wc -l | tr -d ' ')"
      count=$((count + child_zombies))
    done
  fi
  # Plus any zombie whose command is clearly WuBu or Agentastic.
  local named_zombies
  named_zombies="$(ps -eo stat=,comm= 2>/dev/null | awk '$1 ~ /^Z/ && $2 ~ /(wubu|agentastic)/' | wc -l | tr -d ' ')"
  count=$((count + named_zombies))
  printf '%s\n' "$count"
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  launch)
    if [[ $# -lt 4 ]]; then usage; exit 2; fi
    wave_id="$1"
    branch="$2"
    wt_dir="$3"
    prompt_file="$4"
    if [[ ! -x "$AGENTASTIC_BIN" ]]; then
      echo "ERROR: Agentastic binary not found at $AGENTASTIC_BIN" >&2
      exit 1
    fi
    if [[ ! -f "$prompt_file" ]]; then
      echo "ERROR: Prompt file not found: $prompt_file" >&2
      exit 1
    fi

    mkdir -p "$STATE_ROOT"
    exec 9>"$STATE_ROOT/.launch.lock"
    flock -w 30 9 || { echo "ERROR: Could not acquire launch lock" >&2; exit 1; }

    run_dir="$STATE_ROOT/$wave_id"
    mkdir -p "$run_dir"

    # Guard against overlapping ticks launching a duplicate worker for the same wave_id or worktree
    if [[ -f "$run_dir/worker.pid" ]]; then
      existing_pid="$(cat "$run_dir/worker.pid" 2>/dev/null || true)"
      if [[ "$existing_pid" =~ ^[0-9]+$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
        echo "SKIP: wave_id=$wave_id already running (pid=$existing_pid)" >&2
        exit 0
      fi
    fi
    if pgrep -f "agentastic exec -C ${wt_dir} " >/dev/null 2>&1; then
      echo "SKIP: worktree $wt_dir already has an active agentastic worker" >&2
      exit 0
    fi

    # Reuse existing worktree/branch if already created, otherwise create off main
    if [[ ! -d "$wt_dir/.git" && ! -f "$wt_dir/.git" ]]; then
      if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$branch"; then
        git -C "$REPO_ROOT" worktree add "$wt_dir" "$branch"
      else
        git -C "$REPO_ROOT" worktree add -b "$branch" "$wt_dir" main
      fi
    fi

    full_prompt="$run_dir/prompt.txt"
    {
      cat << 'PREAMBLE'
You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Use `--subagents` internally if helpful to parallelize edits/tests inside Agentastic's free model.
5. Before finishing, run ALL gates inside this worktree and fix any failure:
   - `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `make -j4 test` (100% pass)
   - `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB)
   - `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
6. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
PREAMBLE
      cat "$prompt_file"
    } > "$full_prompt"

    log_file="$run_dir/agentastic.log"
    out_file="$run_dir/final_report.md"
    status_file="$run_dir/status.txt"
    pid_file="$run_dir/worker.pid"
    echo "RUNNING" > "$status_file"

    nohup bash -c '
      set -o pipefail
      "$1" exec \
        -C "$2" \
        --subagents \
        --dangerously-bypass-approvals-and-sandbox \
        --ephemeral \
        -o "$3" \
        - < "$4" > "$5" 2>&1
      rc=$?
      if [[ $rc -eq 0 ]]; then
        echo "DONE (rc=0)" > "$6"
      else
        echo "FAILED (rc=$rc)" > "$6"
      fi
    ' _ "$AGENTASTIC_BIN" "$wt_dir" "$out_file" "$full_prompt" "$log_file" "$status_file" \
      >/dev/null 2>&1 </dev/null 9>&- &
    worker_pid=$!
    echo "$worker_pid" > "$pid_file"
    echo "Launched Agentastic Swarm worker wave_id=$wave_id pid=$worker_pid branch=$branch wt=$wt_dir"
    echo "  log: $log_file"
    echo "  report: $out_file"
    ;;

  review)
    if [[ $# -lt 1 ]]; then usage; exit 2; fi
    wt_dir="$1"
    out_file="${2:-/tmp/wubu_swarm/review_$(date +%s).md}"
    mkdir -p "$(dirname "$out_file")"
    "$AGENTASTIC_BIN" exec review \
      -C "$wt_dir" \
      --dangerously-bypass-approvals-and-sandbox \
      --ephemeral \
      -o "$out_file" \
      "Review the latest commit/diff for C11 UB, memory leaks, gradient bugs, hardcoded manifold constants, version strings, and missing tests. Be concise."
    echo "Review saved to $out_file"
    ;;

  verify)
    if [[ $# -lt 1 ]]; then usage; exit 2; fi
    wt_dir="$1"
    (
      cd "$wt_dir"
      make clean && make -j4 all && make -j4 fast
      ./wubu --zephyr-selftest
      ./wubu --plato-key-selftest
      make -j4 test
      make -j4 san
      STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
    )
    ;;

  status)
    target="${1:-}"
    if [[ ! -d "$STATE_ROOT" ]]; then
      echo "No swarm waves recorded yet."
      exit 0
    fi
    for d in "$STATE_ROOT"/${target:-*}; do
      [[ -d "$d" ]] || continue
      wid="$(basename "$d")"
      st="$(cat "$d/status.txt" 2>/dev/null || echo UNKNOWN)"
      pid="$(cat "$d/worker.pid" 2>/dev/null || echo -)"
      alive="no"
      if [[ "$pid" != "-" ]] && kill -0 "$pid" 2>/dev/null; then alive="yes"; fi
      printf "%-24s | status=%-14s | pid=%-7s | alive=%s\n" "$wid" "$st" "$pid" "$alive"
    done
    ;;

  stop)
    if [[ $# -lt 1 ]]; then usage; exit 2; fi
    wid="$1"
    pid_file="$STATE_ROOT/$wid/worker.pid"
    if [[ -f "$pid_file" ]]; then
      pid="$(cat "$pid_file")"
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
      echo "STOPPED" > "$STATE_ROOT/$wid/status.txt"
      echo "Stopped $wid (pid $pid)"
    else
      echo "No pid file for $wid"
    fi
    ;;

  preflight)
    plan_file="$PLAN_FILE"
    max_workers="$MAX_WORKERS"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --plan) plan_file="$2"; shift 2 ;;
        --max-workers) max_workers="$2"; shift 2 ;;
        *) echo "preflight: unknown argument: $1" >&2; exit 2 ;;
      esac
    done
    fail=0
    load1="$(awk '{print $1}' /proc/loadavg 2>/dev/null || echo 0)"
    cores="$(nproc 2>/dev/null || echo 1)"
    active="$(active_worker_count)"
    zombies="$(scoped_zombie_count)"
    system_zombies="$(ps -eo stat= 2>/dev/null | awk '$1 ~ /^Z/' | wc -l | tr -d ' ')"
    echo "preflight: cpu_load=$load1 cores=$cores active_workers=$active/$max_workers zombies=$zombies system_zombies=$system_zombies"
    if awk -v load="$load1" -v cores="$cores" 'BEGIN { exit !(load > cores) }'; then
      echo "WARN: 1-minute load $load1 is above core count $cores" >&2
    fi
    if [[ "$zombies" -gt 0 ]]; then
      echo "FAIL: $zombies zombie(s) belong to WuBu/Agentastic workers" >&2
      fail=1
    fi
    if [[ "$active" -gt "$max_workers" ]]; then
      echo "FAIL: $active active workers exceeds max $max_workers" >&2
      fail=1
    fi
    if [[ -f "$plan_file" ]]; then
      if ! python3 - "$plan_file" << 'PYEOF'
import json, sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))
bad = []
for wave in plan.get("waves", []):
    owners = {}
    for lane in wave.get("lanes", []):
        worker = lane.get("worker_id", "?")
        for lock in lane.get("file_locks", []):
            if lock in owners and owners[lock] != worker:
                bad.append((wave.get("wave_id", "?"), lock, owners[lock], worker))
            owners[lock] = worker
if bad:
    for item in bad[:20]:
        print("FAIL: file-lock overlap wave=%s file=%s lanes=%s,%s" % item, file=sys.stderr)
    sys.exit(1)
print("preflight: file_locks=disjoint across %d waves" % len(plan.get("waves", [])))
PYEOF
      then
        fail=1
      fi
    else
      echo "WARN: wave plan not found at $plan_file (run python3 scripts/wubu_gap_orchestrator.py)" >&2
    fi
    if [[ "$fail" -ne 0 ]]; then
      echo "preflight: FAILED" >&2
      exit 1
    fi
    echo "preflight: OK"
    ;;

  clean-stale)
    dry_run=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --dry-run) dry_run=1; shift ;;
        *) echo "clean-stale: unknown argument: $1" >&2; exit 2 ;;
      esac
    done
    cleaned=0
    if [[ ! -d "$STATE_ROOT" ]]; then
      echo "clean-stale: no state root at $STATE_ROOT"
      exit 0
    fi
    for run_dir in "$STATE_ROOT"/*; do
      [[ -d "$run_dir" ]] || continue
      run_id="$(basename "$run_dir")"
      run_status="$(cat "$run_dir/status.txt" 2>/dev/null || echo UNKNOWN)"
      run_pid="$(cat "$run_dir/worker.pid" 2>/dev/null || true)"
      stale=0
      if [[ "$run_status" == RUNNING* ]]; then
        if [[ ! "$run_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$run_pid" 2>/dev/null; then
          stale=1
        fi
      elif [[ "$run_status" == UNKNOWN && ! -f "$run_dir/status.txt" ]]; then
        if [[ ! "$run_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$run_pid" 2>/dev/null; then
          stale=1
        fi
      fi
      if [[ "$stale" -eq 1 ]]; then
        if [[ "$dry_run" -eq 1 ]]; then
          echo "would mark STALE: $run_id (pid=${run_pid:-none})"
        else
          echo "STALE" > "$run_dir/status.txt"
          rm -f "$run_dir/worker.pid"
          echo "marked STALE: $run_id"
        fi
        cleaned=$((cleaned + 1))
      fi
    done
    echo "clean-stale: $cleaned stale run(s) processed"
    ;;

  auto-queue)
    plan_file="$PLAN_FILE"
    target_wave=""
    max_workers="$MAX_WORKERS"
    dry_run=0
    force=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --plan) plan_file="$2"; shift 2 ;;
        --wave) target_wave="$2"; shift 2 ;;
        --max-workers) max_workers="$2"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --force) force=1; shift ;;
        *) echo "auto-queue: unknown argument: $1" >&2; exit 2 ;;
      esac
    done
    if [[ ! -f "$plan_file" ]]; then
      echo "ERROR: wave plan not found: $plan_file" >&2
      exit 1
    fi
    if [[ "$force" -eq 0 && "$dry_run" -eq 0 ]]; then
      if ! "$SCRIPT_PATH" preflight --plan "$plan_file" --max-workers "$max_workers"; then
        echo "auto-queue: preflight failed (use --force to override)" >&2
        exit 1
      fi
    fi
    active="$(active_worker_count)"
    slots=$((max_workers - active))
    if [[ "$slots" -le 0 ]]; then
      echo "auto-queue: at capacity ($active/$max_workers active workers)"
      exit 0
    fi
    if ! lanes="$(python3 - "$plan_file" "$target_wave" << 'PYEOF'
import json, os, sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))
target = sys.argv[2]
state_root = os.environ.get("WUBU_SWARM_STATE_ROOT", "/tmp/wubu_swarm")
chosen = None
for wave in plan.get("waves", []):
    if target and wave.get("wave_id") != target:
        continue
    lanes = wave.get("lanes", [])
    if not lanes:
        continue
    pending = [
        lane for lane in lanes
        if not os.path.isdir(os.path.join(state_root, lane.get("worker_id", "")))
    ]
    if target:
        chosen = (wave, pending or lanes)
        break
    if pending:
        chosen = (wave, pending)
        break
if chosen is None:
    sys.exit(3)
wave, lanes = chosen
for lane in lanes:
    print("|".join([
        str(lane.get("worker_id", "")),
        str(lane.get("branch", "")),
        str(lane.get("worktree", "")),
        str(lane.get("prompt_file", "")),
    ]))
PYEOF
    )"; then
      echo "auto-queue: no pending wave found in $plan_file"
      exit 0
    fi
    launched=0
    while IFS='|' read -r worker_id branch worktree prompt_file; do
      [[ -n "$worker_id" ]] || continue
      if [[ "$launched" -ge "$slots" ]]; then
        echo "auto-queue: reached capacity ($max_workers active workers)"
        break
      fi
      if [[ -d "$STATE_ROOT/$worker_id" ]]; then
        echo "auto-queue: skip already-launched $worker_id"
        continue
      fi
      prompt_path="$prompt_file"
      [[ "$prompt_path" = /* ]] || prompt_path="$REPO_ROOT/$prompt_path"
      if [[ ! -f "$prompt_path" ]]; then
        echo "ERROR: prompt file not found: $prompt_path" >&2
        exit 1
      fi
      if [[ "$dry_run" -eq 1 ]]; then
        echo "would launch $worker_id branch=$branch wt=$worktree prompt=$prompt_path"
      else
        "$SCRIPT_PATH" launch "$worker_id" "$branch" "$worktree" "$prompt_path"
      fi
      launched=$((launched + 1))
    done <<< "$lanes"
    ;;

  *)
    usage
    ;;
esac
