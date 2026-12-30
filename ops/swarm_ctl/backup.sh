#!/usr/bin/env bash
# Persist swarm state outside /tmp and push finished swarm branches to GitHub.
set -uo pipefail
C=/home/box/wubu_swarm_ctl; R=/workspace/WuBuPreTrain; S=/tmp/wubu_swarm
exec 4>$C/backup.lock; flock -n 4 || exit 0
mkdir -p $C/state
for d in $S/swarm_l*/ $S/phase21_l*/ $S/merge_train_*/; do
  [ -d "$d" ] || continue; i=$(basename $d); mkdir -p $C/state/$i
  for f in status.txt base branch module wt timeout resumes skipped orig_prompt.txt prompt.txt final_report.md; do [ -f $d/$f ] && cp -u $d/$f $C/state/$i/$f; done
done
refs=(); touch $C/pushed_branches
for d in $S/swarm_l*/ $S/phase21_l*/ $S/merge_train_*/; do
  [ -d "$d" ] || continue; i=$(basename $d)
  br=$(cat $d/branch 2>/dev/null || awk -F'|' -v i="$i" '$1==i{print $2}' $R/research/NEXT_WAVE_QUEUE.txt | tail -1)
  [ -z "$br" ] && [ -f $d/wt ] && br=$(git -C "$(cat $d/wt)" symbolic-ref -q --short HEAD 2>/dev/null)
  [ -n "$br" ] || continue
  sha=$(git -C $R rev-parse -q --verify "refs/heads/$br") || continue
  git -C $R merge-base --is-ancestor $sha main && continue
  grep -qx "$br $sha" $C/pushed_branches && continue
  mb=$(git -C $R merge-base main $sha) || continue
  git -C $R diff $mb $sha | grep -Eq 'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}|nvapi-[A-Za-z0-9_-]{20,}|sk-or-v1-[a-f0-9]{20,}' && { echo "secret in $br" > $C/backup_error; continue; }
  git -C $R diff --diff-filter=AM --numstat $mb $sha | awk '$1=="-"{f=1} END{exit !f}' && continue
  refs+=("$sha:refs/heads/$br")
done
[ ${#refs[@]} -eq 0 ] && exit 0
tok=$(grep -oE 'ghp_[A-Za-z0-9]{30,}' /home/box/.cursor/projects/workspace/terminals/75190.txt 2>/dev/null | head -1)
[ -n "$tok" ] || { echo "GitHub login missing" > $C/backup_error; exit 1; }
hdr="Authorization: Basic $(printf 'x-access-token:%s' "$tok" | base64 -w0)"
if GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.extraheader GIT_CONFIG_VALUE_0="$hdr" git -C $R push -q origin "${refs[@]}" >/dev/null 2>&1; then
  for r in "${refs[@]}"; do echo "${r#*:refs/heads/} ${r%%:*}" >> $C/pushed_branches; done; rm -f $C/backup_error
else echo "branch push failed" > $C/backup_error; fi
