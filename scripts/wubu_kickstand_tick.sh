#!/usr/bin/env bash
# Zero-token kickstand heartbeat tick for WuBu Agentastic 5-worker swarm.
set -euo pipefail
REPO="/workspace/WuBuPreTrain"
cd "$REPO"

ZOMBIES=$(ps -eo stat | grep -c '^Z' || true)
RUNNING=0
FINISHED=()
FAILED=()

for d in /tmp/wubu_swarm/*; do
  [ -d "$d" ] || continue
  wid=$(basename "$d")
  st=$(cat "$d/status.txt" 2>/dev/null || echo "UNKNOWN")
  pid=$(cat "$d/worker.pid" 2>/dev/null || echo "")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    RUNNING=$((RUNNING + 1))
  else
    # Check if matching worktree still exists (skip already-merged historical waves)
    norm=${wid//_/-}
    norm=${norm%-resume}
    if [ -d "/workspace/WuBuPreTrain-$norm" ] || [ -d "/workspace/WuBuPreTrain-$wid" ]; then
      case "$st" in
        DONE*) FINISHED+=("$wid") ;;
        FAILED*|RUNNING*)
          # Only flag FAILED if no newer *_resume worker is actively running for the same worktree
          if ! ([ -f "/tmp/wubu_swarm/${wid}_resume/worker.pid" ] && kill -0 "$(cat "/tmp/wubu_swarm/${wid}_resume/worker.pid" 2>/dev/null)" 2>/dev/null); then
            FAILED+=("$wid:$st")
          fi
          ;;
      esac
    fi
  fi
done

HEAD_SHA=$(git rev-parse --short HEAD)
AHEAD=$(git rev-list --count origin/main..HEAD 2>/dev/null || echo "0")
echo "TICK=$(date '+%Y-%m-%d %H:%M:%S %Z') HEAD=$HEAD_SHA AHEAD=$AHEAD RUNNING=$RUNNING/5 ZOMBIES=$ZOMBIES"
if [ ${#FINISHED[@]} -gt 0 ]; then echo "FINISHED=${FINISHED[*]}"; fi
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED=${FAILED[*]}"; fi
if [ "$RUNNING" -lt 5 ]; then echo "OPEN_SLOTS=$((5 - RUNNING))"; fi
