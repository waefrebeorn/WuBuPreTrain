#!/usr/bin/env bash
[ -x /usr/sbin/cron ] || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cron >/dev/null 2>&1
pgrep -x cron >/dev/null || sudo /usr/sbin/cron
crontab /home/box/wubu_swarm_ctl/crontab
