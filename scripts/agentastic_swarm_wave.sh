#!/usr/bin/env bash
# Zero-Grok-Bot-token Agentastic Swarm Wave Runner for ~ WuBu ~
# Offloads 100% of coding, refactoring, auditing, and research to Agentastic's free model
# (`agentastic exec --subagents --dangerously-bypass-approvals-and-sandbox`) inside isolated
# git worktrees, plus automatic `-Werror`, `make test`, `make san`, and regression verification.
set -euo pipefail

REPO_ROOT="/workspace/WuBuPreTrain"
AGENTASTIC_BIN="${AGENTASTIC_BIN:-/home/box/.agentastic/bin/agentastic}"
KEENABLE_BIN="${KEENABLE_BIN:-/home/box/.cargo/bin/keenable}"
STATE_ROOT="/tmp/wubu_swarm"

usage() {
  cat << 'USAGE'
Usage:
  scripts/agentastic_swarm_wave.sh launch <wave_id> <branch> <worktree_dir> <prompt_file>
  scripts/agentastic_swarm_wave.sh review <worktree_dir> [out_file]
  scripts/agentastic_swarm_wave.sh verify <worktree_dir>
  scripts/agentastic_swarm_wave.sh status [wave_id]
  scripts/agentastic_swarm_wave.sh stop <wave_id>
USAGE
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

    run_dir="$STATE_ROOT/$wave_id"
    mkdir -p "$run_dir"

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
1. ZERO version coding (no numeric version suffixes, release tags, or versioned symbols) anywhere in filenames, binaries, C structs/functions/macros, or code.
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
      >/dev/null 2>&1 </dev/null &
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

  *)
    usage
    ;;
esac
