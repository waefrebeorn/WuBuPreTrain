#!/usr/bin/env bash
# Zero-Grok-Bot-token local orchestrator for the WuBu Agentastic swarm.
set -uo pipefail
REPO=/workspace/WuBuPreTrain
S=/tmp/wubu_swarm
C=/home/box/wubu_swarm_ctl
AG=/home/box/.agentastic/bin/agentastic
MAX=${WUBU_MAX_WORKERS:-40}
LOG=$C/orchestrator.log
export PATH=$C/bin:$PATH
export WUBU_SWARM=1
log(){ echo "[$(date '+%F %T %Z')] $*" >> "$LOG"; }

running(){ local n=0 d p; for d in $S/*/; do p=$(cat "$d/worker.pid" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && n=$((n+1)); done; echo $n; }
alive(){ local p; p=$(cat "$S/$1/worker.pid" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
memok(){ [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -gt 1500 ] && [ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -gt 8 ]; }

launch(){ # id wt
  local d=$S/$1
  echo "$2" > "$d/wt"; echo "${3:-3h}" > "$d/timeout"
  echo RUNNING > "$d/status.txt"
  setsid nohup bash -c '
    set -o pipefail
    timeout $3 '"$AG"' exec -C "$1" --subagents --dangerously-bypass-approvals-and-sandbox --ephemeral -o "$2/final_report.md" - < "$2/prompt.txt" > "$2/agentastic.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then echo "DONE (rc=0)" > "$2/status.txt"; else echo "FAILED (rc=$rc)" > "$2/status.txt"; fi
  ' _ "$2" "$d" "${3:-3h}" >/dev/null 2>&1 < /dev/null &
  echo $! > "$d/worker.pid"
  log "LAUNCH $1 $2"
}

base(){ cat $C/integration_tip 2>/dev/null || git -C $REPO rev-parse HEAD; }

RULES='MANDATORY INVARIANTS (read AGENTS.md first):
1. No version numbers in filenames, binaries, C identifiers, or code. No hardcoded manifold constants or hyperparameters.
2. Live web research only via /home/box/.cargo/bin/keenable search/fetch and /home/box/.local/bin/fxread for X. Do not fabricate sources.
3. Stay in your own worktree. Do not touch /workspace/WuBuPreTrain, do not push, do not read or print secrets, and never commit binaries.
4. Be honest. Keep D10/D11/D12 and NIAH as CONFIRMED_WEAKNESS unless a real trained checkpoint clears chance at p<0.05. Never loosen a gate to make it pass.
5. Update README.md (one short line) and the relevant docs/ file for your change.
6. Measure before changing. Turn the confirmed weakness into a strict numeric regression test.
7. Finish with a clean commit and a concise report: SHA, before/after numbers, exact verification commands and counts, caveats.'

launch_lane(){
  local mod=$1 n id wt br d b
  n=$(cat $C/lane_counter 2>/dev/null || echo 36)
  echo $((n+1)) > $C/lane_counter
  id="swarm_l${n}_${mod}"; br="feat/swarm-l${n}-${mod//_/-}"; wt="/workspace/WuBuPreTrain-swarm-l${n}"
  d=$S/$id; b=$(base)
  mkdir -p "$d"
  git -C $REPO worktree add -q -b "$br" "$wt" "$b" || { echo "FAILED (worktree)" > "$d/status.txt"; return; }
  echo "$mod" > "$d/module"; echo "$b" > "$d/base"; echo "$br" > "$d/branch"
  cat > "$d/prompt.txt" <<P
You are an Agentastic Swarm worker for ~ WuBu ~ (WuBuPreTrain).
$RULES

TASK: Own src/${mod}.c on branch $br in $wt, starting from $b.
1. Inspect src/${mod}.c, its header, callers, and tests. Find the most important real weakness: unwired code, silent fallback, wrong math, missing gradient check, toy test, slow hot path, or a gap versus the state of the art.
2. Research the issue online with keenable (Kevin Bacon hop to adjacent papers/repos; Lily Pad toward wubuos and wizard training).
3. Implement a real fix or improvement in pure C11. Keep edits centered on src/${mod}.c, its header, and its own test file. Add a new dedicated test file rather than editing shared ones where possible. Touch src/wubu_main.c or Makefile only minimally for wiring.
4. Verify with: make -j2 all && make -j2 fast (-Werror), ./scripts/check_all_headers.sh, and only your own tests plus a targeted gate. Never run the full scripts/wubu_regression_eval.sh or full make san.
5. If the module is already sound, say so and make the next most valuable measured improvement instead of inventing busywork.
P
  launch "$id" "$wt"
}

launch_backlog(){
  local line id task n wid wt br d b
  line=$(python3 -c '
import json,os
C="/home/box/wubu_swarm_ctl"; b=json.load(open(C+"/backlog.json"))
merged=os.path.exists(C+"/integration_tip")
for x in b:
    if x.get("task") and not x.get("lane") and (not x.get("after") or (x["after"]=="verified-merge" and merged)):
        print(x["id"]); break')
  [ -z "$line" ] && return 1
  task=$(python3 -c 'import json,sys;print(next(x["task"] for x in json.load(open("/home/box/wubu_swarm_ctl/backlog.json")) if x["id"]==sys.argv[1]))' "$line")
  n=$(cat $C/lane_counter 2>/dev/null || echo 36); echo $((n+1)) > $C/lane_counter
  wid="swarm_l${n}_${line//-/_}"; br="feat/swarm-l${n}-${line}"; wt="/workspace/WuBuPreTrain-swarm-l${n}"; d=$S/$wid; b=$(base)
  mkdir -p $d; git -C $REPO worktree add -q -b "$br" "$wt" "$b" || return 1
  echo "$b" > $d/base; echo "$br" > $d/branch
  printf 'You are an Agentastic Swarm worker for ~ WuBu ~ (WuBuPreTrain).\n%s\n\nTASK on %s in %s from %s:\n%s\nResearch online with keenable. Verify with make -j2 all && make -j2 fast, ./scripts/check_all_headers.sh and only your own tests. Never run the full regression suite.\n' "$RULES" "$br" "$wt" "$b" "$task" > $d/prompt.txt
  python3 -c 'import json,sys
p="/home/box/wubu_swarm_ctl/backlog.json"; b=json.load(open(p))
for x in b:
    if x["id"]==sys.argv[1]: x["lane"]=sys.argv[2]
json.dump(b,open(p,"w"),indent=1)' "$line" "$wid"
  launch "$wid" "$wt"; }

merge_running(){ local d; for d in $S/merge_train_*/; do alive "$(basename $d)" && return 0; done; return 1; }

collect_finished(){ # prints id|sha for finished unmerged lanes
  local d id st br sha tip; tip=$(base)
  for d in $S/phase21_l*/ $S/swarm_l*/; do
    [ -d "$d" ] || continue
    id=$(basename $d); st=$(cat $d/status.txt 2>/dev/null)
    if [[ "$st" == SUPERSEDED* ]]; then
      t=${st#SUPERSEDED (by }; t=${t%)}
      [[ "$(cat $S/$t/status.txt 2>/dev/null)" == VERIFIED* ]] || continue
      [ "$(cat $d/skipped 2>/dev/null || echo 0)" -ge 2 ] && continue
    else [[ "$st" == DONE* ]] || continue; fi
    [[ "$id" == *_plan ]] && continue
    br=$(cat $d/branch 2>/dev/null)
    [ -z "$br" ] && br=$(awk -F'|' -v i="$id" '$1==i{print $2}' $REPO/research/NEXT_WAVE_QUEUE.txt | tail -1)
    [ -z "$br" ] && continue
    sha=$(git -C $REPO rev-parse -q --verify "$br") || continue
    git -C $REPO merge-base --is-ancestor "$sha" "$tip" && continue
    [ "$sha" = "$(cat $d/base 2>/dev/null)" ] && continue
    echo "$id|$sha"
  done
}

verify_train(){ # id
  local id=$1 d=$S/$1 wt br sha
  wt=$(cat $d/wt 2>/dev/null || echo "/workspace/WuBuPreTrain-${id//_/-}")
  [ -d "$wt" ] || { echo "FAILED (no worktree)" > $d/status.txt; return; }
  sha=$(git -C "$wt" rev-parse HEAD)
  git -C "$wt" checkout -q -- research/devils_advocacy_docket.json 2>/dev/null
  if [ -n "$(git -C "$wt" status --porcelain --untracked-files=no)" ]; then
    echo "$sha" > $C/retry_from; echo "REJECTED (dirty tree)" > $d/status.txt; log "REJECT $id dirty"; return; fi
  if ! git -C $REPO merge-base --is-ancestor "$(git -C $REPO rev-parse HEAD)" "$sha"; then
    echo "REJECTED (not descendant of main)" > $d/status.txt; log "REJECT $id ancestry"; return; fi
  if git -C $REPO diff "$(git -C $REPO rev-parse HEAD)" "$sha" | grep -Eq 'gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|nvapi-[A-Za-z0-9_-]{20,}|sk-or-v1-[a-f0-9]{20,}'; then
    echo "REJECTED (secret)" > $d/status.txt; log "REJECT $id secret"; return; fi
  if git -C $REPO diff --diff-filter=AM --numstat "$(git -C $REPO rev-parse HEAD)" "$sha" | awk '$1=="-"{f=1} END{exit !f}'; then
    echo "$sha" > $C/retry_from; echo "REJECTED (binary in diff)" > $d/status.txt; log "REJECT $id binary"; return; fi
  echo "VERIFYING $sha" > $d/status.txt
  ( cd "$wt" && PATH=/usr/bin:/bin:$PATH $REPO/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh ) > $d/verify.log 2>&1
  local rc=$?
  git -C "$wt" checkout -q -- . 2>/dev/null
  if [ $rc -eq 0 ] && grep -q 'Regression Eval Summary: [0-9]* passed, 0 failed' $d/verify.log; then
    echo "$sha" > $C/integration_tip; echo 0 > $C/train_retries
    echo "VERIFIED $sha" > $d/status.txt
    log "VERIFIED $id $sha $(grep 'Regression Eval Summary' $d/verify.log)"
  else
    echo "REJECTED (verify rc=$rc)" > $d/status.txt
    log "REJECT $id verify rc=$rc"
    echo "$sha" > $C/retry_from
  fi
}

start_train(){
  local list n id wt br d b
  list=$(collect_finished | head -n 20)
  [ -z "$list" ] && [ ! -f $C/retry_from ] && return
  n=$(cat $C/train_counter 2>/dev/null || echo 1); echo $((n+1)) > $C/train_counter
  id="merge_train_auto_${n}"; br="merge/train-auto-${n}"; wt="/workspace/WuBuPreTrain-merge-train-auto-${n}"
  d=$S/$id; mkdir -p $d; b=$(base)
  if [ -f $C/retry_from ]; then b=$(cat $C/retry_from); rm -f $C/retry_from
    rc=$(cat $C/train_retries 2>/dev/null || echo 0); echo $((rc+1)) > $C/train_retries
    [ $rc -ge 3 ] && list=""
    [ $rc -ge 5 ] && { log "TRAIN_HALTED"; echo $b > $C/halted_tip; echo 0 > $C/train_retries; b=$(base); list=$(collect_finished | head -n 5); [ -z "$list" ] && return; }
  fi
  git -C $REPO worktree add -q -b "$br" "$wt" "$b" || return
  echo "$wt" > $d/wt
  {
    echo "You are the single WuBu merge train in $wt on $br, starting from $b."
    echo "$RULES"
    echo "Union-merge these finished commits one by one with git merge --no-ff. If one cannot be integrated safely, abort that merge, skip it, and list it in your report:"
    echo "$list" | while IFS='|' read -r i s; do [ -n "$i" ] && echo "- $s ($i)"; done
    cat <<'P'
Then commit all wiring and docs BEFORE the final strict regression.
Run heavy checks through /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh:
make -j4 all && make -j4 fast; ./scripts/check_all_headers.sh --json; make -j4 test; make -j4 san; STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh.
If anything fails, fix it, commit, and rerun. Do not lower thresholds. Restore any docs/DEVILS_ADVOCACY_REPORT.md addenda that Gate S overwrites, and restore research/devils_advocacy_docket.json.
Remove untracked binaries and untrack any committed build binaries. Leave the tree clean.
P
  } > $d/prompt.txt
  echo "$list" | while IFS='|' read -r i s; do [ -n "$i" ] || continue
    [[ "$(cat $S/$i/status.txt)" == SUPERSEDED* ]] && echo $(( $(cat $S/$i/skipped 2>/dev/null || echo 0) + 1 )) > $S/$i/skipped
    echo "SUPERSEDED (by $id)" > $S/$i/status.txt; done
  launch "$id" "$wt" 8h
}

reclaim(){ # drop build artifacts of finished swarm worktrees
  local d id wt
  for d in $S/swarm_l*/; do
    [ -d "$d" ] || continue; id=$(basename $d)
    alive "$id" && continue; [ -f $d/reclaimed ] && continue
    wt="/workspace/WuBuPreTrain-swarm-$(echo $id | cut -d_ -f2)"
    [ -d "$wt" ] && (cd "$wt" && /usr/bin/make clean >/dev/null 2>&1; rm -rf obj)
    touch $d/reclaimed
  done
}

pick_module(){
  local used m
  used=$(for d in $S/swarm_l*/; do [ -f $d/module ] && alive "$(basename $d)" && cat $d/module; done)
  used="$used main wubu_os_shell wubu_wizard_train wubu_os_agent wubu_os_main wubu_wizard_shard wubu_main"
  for m in $(ls $REPO/src/*.c | xargs -n1 basename | sed 's/\.c$//' | shuf); do
    echo " $used " | tr '\n' ' ' | grep -q " $m " && continue
    grep -qx "$m" $C/done_modules 2>/dev/null && continue
    echo "$m" >> $C/done_modules; echo "$m"; return
  done
  : > $C/done_modules
}


wt_of(){ local id=$1 d=$S/$1 w
  w=$(cat $d/wt 2>/dev/null)
  [ -z "$w" ] && [[ $id == swarm_l* ]] && w="/workspace/WuBuPreTrain-swarm-$(echo $id | cut -d_ -f2)"
  [ -z "$w" ] && w=$(awk -F'|' -v i="$id" '$1==i{print $3}' $REPO/research/NEXT_WAVE_QUEUE.txt | tail -1)
  [ -z "$w" ] && [[ $id == merge_train_* ]] && w="/workspace/WuBuPreTrain-${id//_/-}"
  echo "$w"; }

resume(){ local id=$1 d=$S/$1 w t n
  w=$(wt_of "$id"); [ -d "$w" ] || { echo "ABANDONED (no worktree)" > $d/status.txt; return 1; }
  n=$(cat $d/resumes 2>/dev/null || echo 0)
  if [ "$n" -ge 12 ]; then echo "ABANDONED (too many failures)" > $d/status.txt; return 1; fi
  if ! tail -c 2000 $d/agentastic.log 2>/dev/null | grep -q 429; then echo $((n+1)) > $d/resumes; fi
  [ -f $d/orig_prompt.txt ] || cp $d/prompt.txt $d/orig_prompt.txt
  mv -f $d/agentastic.log $d/agentastic.prev.log 2>/dev/null
  { echo "RESUME: a previous worker on this exact task was interrupted. Inspect git status and git log in $w and continue from the existing work; do not redo finished merges or discard uncommitted changes."
    cat $d/orig_prompt.txt; } > $d/prompt.txt
  t=$(cat $d/timeout 2>/dev/null || { [[ $id == merge_train_* ]] && echo 8h || echo 3h; })
  launch "$id" "$w" "$t"; }

exec 8>$C/tick.lock; flock -n 8 || exit 0
mkdir -p $S
for d in $C/state/*/; do [ -d "$d" ] || continue; i=$(basename $d); [ -d $S/$i ] && continue
  cp -a $d $S/$i; [[ "$(cat $S/$i/status.txt)" == RUNNING* ]] && echo "FAILED (died)" > $S/$i/status.txt
  [[ "$(cat $S/$i/status.txt)" == VERIFYING* ]] && echo "DONE (rc=0)" > $S/$i/status.txt; done
cap=$(cat $C/cap 2>/dev/null || echo 8)
for d in $S/swarm_l*/ $S/phase21_l*/; do [ -d "$d" ] && [ ! -f $d/wt ] && wt_of "$(basename $d)" > $d/wt; done
# detect fresh rate limits
hits=0
for d in $S/merge_train_p21_l17_l31/ $S/merge_train_auto_*/ $S/phase21_l3[0-9]_*/ $S/swarm_l*/; do
  [ -d "$d" ] || continue; id=$(basename $d)
  st=$(cat $d/status.txt 2>/dev/null)
  if [[ "$st" == RUNNING* ]] && ! alive "$id"; then echo "FAILED (died)" > $d/status.txt; st="FAILED (died)"; fi
  if [[ "$st" == FAILED* ]]; then
    tail -c 2000 $d/agentastic.log 2>/dev/null | grep -q '429' && hits=$((hits+1))
    echo "RETRY_PENDING" > $d/status.txt
  fi
done
if [ $hits -gt 0 ]; then
  cap=$(( cap / 2 )); [ $cap -lt 4 ] && cap=4
  bo=$(cat $C/backoff 2>/dev/null || echo 120); bo=$((bo*2)); [ $bo -gt 1800 ] && bo=1800; echo $bo > $C/backoff
  echo $(( $(date +%s) + bo )) > $C/cooldown
  log "RATE_LIMIT hits=$hits cap=$cap"
elif [ "$(date +%s)" -gt "$(cat $C/last_up 2>/dev/null || echo 0)" ] && [ "$(running)" -ge "$cap" ] && [ "$(cut -d. -f1 /proc/loadavg)" -lt $(( $(nproc) * 2 )) ]; then
  cap=$((cap+1)); [ $cap -gt $MAX ] && cap=$MAX; echo $(( $(date +%s) + 600 )) > $C/last_up
fi
echo $cap > $C/cap

for d in $S/merge_train_p21_l17_l31/ $S/merge_train_auto_*/; do
  [ -d "$d" ] || continue
  st=$(cat $d/status.txt 2>/dev/null)
  if [[ "$st" == DONE* ]] && ! alive "$(basename $d)"; then
    echo "VERIFYING" > $d/status.txt
    ( verify_train "$(basename $d)" ) 8>&- &
  fi
done

cool=$(cat $C/cooldown 2>/dev/null || echo 0)
if [ "$(date +%s)" -ge "$cool" ]; then
  # merge train first
  for d in $S/merge_train_p21_l17_l31/ $S/merge_train_auto_*/; do
    [ -d "$d" ] && [ "$(cat $d/status.txt)" = RETRY_PENDING ] && resume "$(basename $d)" 8>&-
  done
  verifying=$(grep -l '^VERIFYING' $S/merge_train_*/status.txt 2>/dev/null | head -1)
  pending=$(grep -l '^RETRY_PENDING' $S/merge_train_*/status.txt 2>/dev/null | head -1)
  if ! merge_running && [ -z "$verifying" ] && [ -z "$pending" ]; then start_train 8>&-; fi
  launched=0
  # Hold new lanes while the merge train is still waiting to resume.
  grep -q RETRY_PENDING $S/merge_train_*/status.txt 2>/dev/null && launched=3
  [ -n "$verifying" ] && launched=3
  [ "$(cut -d. -f1 /proc/loadavg)" -ge $(( $(nproc) * 2 )) ] && launched=3
  if [ $launched -lt 3 ] && [ "$(running)" -lt "$cap" ] && memok && launch_backlog 8>&-; then launched=$((launched+1)); fi
  for d in $S/phase21_l3[0-9]_*/ $S/swarm_l*/; do
    [ -d "$d" ] || continue
    [ "$(cat $d/status.txt 2>/dev/null)" = RETRY_PENDING ] || continue
    { [ "$(running)" -ge "$cap" ] || [ $launched -ge 3 ] || ! memok; } && break
    resume "$(basename $d)" 8>&- && launched=$((launched+1))
  done
  while [ "$(running)" -lt "$cap" ] && [ $launched -lt 3 ] && memok; do
    if launch_backlog 8>&-; then launched=$((launched+1)); continue; fi
    m=$(pick_module); [ -z "$m" ] && break
    launch_lane "$m" 8>&-; launched=$((launched+1))
  done
fi
[ "$(date +%s)" -gt $(( $(cat $C/cooldown 2>/dev/null || echo 0) + 600 )) ] && echo 120 > $C/backoff
echo "$(date '+%F %T %Z') running=$(running)/$cap (max $MAX) tip=$(base | cut -c1-7) mem_avail_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" > $C/status.txt
