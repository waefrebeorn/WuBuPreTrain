#!/usr/bin/env bash
C=/home/box/wubu_swarm_ctl
pgrep -x cron >/dev/null || $C/ensure_cron.sh
# After a machine sleep, tick the scheduler once before reading the board.
if [ $(( $(date +%s) - $(stat -c %Y $C/status.txt 2>/dev/null || echo 0) )) -gt 300 ]; then timeout 60 $C/orchestrator.sh >> $C/cron.err 2>&1; fi
python3 $C/kanban.py; cat $C/kanban.md
