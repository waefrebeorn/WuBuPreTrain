#!/usr/bin/env bash
# Free disk from finished swarm worktrees; branches are kept.
S=/tmp/wubu_swarm; R=/workspace/WuBuPreTrain
tip=$(cat /home/box/wubu_swarm_ctl/integration_tip 2>/dev/null || git -C $R rev-parse HEAD)
for d in $S/swarm_l*/; do
  [ -f $d/branch ] || continue
  st=$(cat $d/status.txt); br=$(cat $d/branch)
  w="/workspace/WuBuPreTrain-swarm-$(basename $d | cut -d_ -f2)"; [ -d "$w" ] || continue
  case "$st" in
    DONE*|SUPERSEDED*) [ -d "$w/obj" ] && (cd "$w" && /usr/bin/make clean >/dev/null 2>&1; rm -rf obj)
      git -C $R merge-base --is-ancestor "$br" "$tip" && git -C $R worktree remove --force "$w";;
    ABANDONED*) git -C $R worktree remove --force "$w";;
  esac
done
git -C $R worktree prune
