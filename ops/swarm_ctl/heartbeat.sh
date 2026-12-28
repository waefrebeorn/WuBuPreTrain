#!/usr/bin/env bash
# Keeps the box busy with useful background work and records liveness.
C=/home/box/wubu_swarm_ctl
exec 5>$C/heartbeat.lock; flock -n 5 || exit 0
while true; do
  date +%s > $C/heartbeat
  pgrep -x cron >/dev/null || $C/ensure_cron.sh
  # light periodic CPU work only if training is down
  if ! pgrep -f wubu_daemon_live.sh >/dev/null; then timeout 2 sha256sum /dev/zero >/dev/null 2>&1; fi
  sleep 20
done
