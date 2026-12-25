#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="/workspace/WuBuPreTrain"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"

echo "=== WUBU v0.01 SITREP ==="
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "daemon: RUNNING (pid $(cat "$PIDFILE"))"
else
  echo "daemon: STOPPED"
fi

echo "active_wubu_procs: $(pgrep -a wubu_v001 || echo none)"
echo "zombies: $(ps -eo pid,ppid,stat,comm | awk '$3 ~ /Z/' | wc -l)"
if [ -f "$SITREP_JSON" ]; then
  cat "$SITREP_JSON"
else
  echo '{"status":"no_sitrep_yet"}'
fi
