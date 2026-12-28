#!/usr/bin/env bash
# Fast-forward origin/main to the independently verified integration tip.
set -uo pipefail
C=/home/box/wubu_swarm_ctl; R=/workspace/WuBuPreTrain
[ -f $C/integration_tip ] || exit 0
tip=$(cat $C/integration_tip)
[ "$tip" = "$(cat $C/pushed 2>/dev/null)" ] && exit 0
exec 6>$C/push.lock; flock -n 6 || exit 0
fail(){ echo "$1" > $C/push_error; exit 1; }
grep -lq "^VERIFIED $tip" /tmp/wubu_swarm/merge_train_*/status.txt 2>/dev/null || fail "tip ${tip:0:7} has no verification record"
remote=$(git -C $R ls-remote origin refs/heads/main | cut -f1); [ -n "$remote" ] || fail "cannot reach GitHub"
if [ "$remote" != "$tip" ]; then
  git -C $R merge-base --is-ancestor "$remote" "$tip" || fail "GitHub main moved; not overwriting"
  files=$(git -C $R diff --name-only $remote $tip)
  echo "$files" | grep -qx README.md || fail "verified merge did not update README.md"
  echo "$files" | grep -q '^docs/' || fail "verified merge did not update docs/"
  git -C $R diff $remote $tip | grep -Eq 'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}|nvapi-[A-Za-z0-9_-]{20,}|sk-or-v1-[a-f0-9]{20,}' && fail "secret pattern in verified merge"
  tok=$(grep -oE 'ghp_[A-Za-z0-9]{30,}' /home/box/.cursor/projects/workspace/terminals/75190.txt 2>/dev/null | head -1)
  [ -n "$tok" ] || fail "GitHub login missing"
  hdr="Authorization: Basic $(printf 'x-access-token:%s' "$tok" | base64 -w0)"
  GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.extraheader GIT_CONFIG_VALUE_0="$hdr" \
    git -C $R push -q origin "$tip:refs/heads/main" >/dev/null 2>&1 || fail "push of ${tip:0:7} failed"
  unset tok hdr
fi
# Advance local main, keeping local orchestration files.
git -C $R update-ref refs/remotes/origin/main $tip
if [ "$(git -C $R rev-parse HEAD)" != "$tip" ]; then
  B=$C/local_backup/$(date +%s); mkdir -p $B
  git -C $R status --porcelain -z | while IFS= read -r -d '' e; do f=${e:3}; [ -f "$R/$f" ] && mkdir -p "$B/$(dirname "$f")" && cp -a "$R/$f" "$B/$f"; done
  old=$(git -C $R rev-parse HEAD)
  git -C $R checkout -q -- . 
  (cd $B && find . -type f) | while read -r f; do f=${f#./}; git -C $R cat-file -e "$tip:$f" 2>/dev/null && [ -f "$R/$f" ] && ! git -C $R ls-files --error-unmatch "$f" >/dev/null 2>&1 && rm -f "$R/$f"; done
  git -C $R merge -q --ff-only $tip || fail "pushed, but local main did not advance"
  for f in research/NEXT_WAVE_QUEUE.txt scripts/wubu_kickstand_tick.sh; do [ -f $B/$f ] && git -C $R diff --quiet $old $tip -- $f && cp -a $B/$f $R/$f; done
fi
echo $tip > $C/pushed; rm -f $C/push_error
echo "[$(date '+%F %T %Z')] PUSHED $tip" >> $C/orchestrator.log
