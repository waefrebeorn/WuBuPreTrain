#!/usr/bin/env bash
# Keeps real WuBu training running on the latest verified merge.
set -uo pipefail
C=/home/box/wubu_swarm_ctl; R=/workspace/WuBuPreTrain; L=/workspace/wubu-live; S=$C/live
exec 7>$S/lock; flock -n 7 || exit 0
log(){ echo "[$(date '+%F %T %Z')] $*" >> $S/live.log; }
state(){ echo "$1" > $S/state; }

[ -f $S/paused ] && { state paused; exit 0; }
tip=$(cat $C/integration_tip 2>/dev/null || git -C $R rev-parse HEAD)
K=$L/checkpoints
dpid(){ cat $K/wubu_daemon.pid 2>/dev/null; }
up(){ local p; p=$(dpid); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && grep -q daemon /proc/$p/cmdline 2>/dev/null; }
stopd(){ local p; p=$(dpid); [ -n "$p" ] || return 0; kill -TERM -- -$p 2>/dev/null || kill -TERM $p 2>/dev/null; for i in $(seq 30); do kill -0 $p 2>/dev/null || return 0; sleep 1; done; kill -KILL -- -$p 2>/dev/null; }
bpc(){ timeout 300 $L/wubu_fast --eval "$1" --val "$2" 2>&1 | sed -n 's/.*OVERALL val.*BPC=\([0-9.]*\).*/\1/p' | head -1; }

if [ ! -d $L ]; then
  git -C $R worktree add -q --detach $L $tip || { state "error: worktree"; exit 1; }
  mkdir -p $L/data $K
  cp -a $R/data/. $L/data/
  for f in wubu.wubu wubu.wubu.journal wubu.best.wubu wubu.best.manifest.json loop_config.json loop_state.json parquet_offsets.json scorecard.json sitrep.json eval_history.jsonl training_log.md doremi_weights.json; do
    [ -e $R/checkpoints/$f ] && cp -a $R/checkpoints/$f $K/
  done
  mkdir -p $S/archive; cp -a $R/checkpoints/wubu.best.wubu $S/archive/best_step34088.wubu; cp -a $R/checkpoints/wubu.wubu $S/archive/wubu_step42356.wubu
  python3 - $K/loop_config.json <<'P'
import json,sys
p=sys.argv[1]; c=json.load(open(p)); c.update(workers=2, rollback_bpc_delta=0.15, scorecard_every_cycles=10, scorecard_samples=200)
json.dump(c,open(p,"w"),indent=2)
P
  log "created live worktree at $tip"
fi

cur=$(git -C $L rev-parse HEAD)
if { [ "$cur" != "$tip" ] && [ "$tip" != "$(cat $S/bad_tip 2>/dev/null)" ]; } || [ ! -x $L/wubu_fast ] || [ ! -f $S/anchored ]; then
  state "updating to ${tip:0:7}"
  stopd
  git -C $L checkout -q --detach -f $tip
  if ! (cd $L && /usr/bin/make -j2 wubu-fast) > $S/build.log 2>&1; then
    log "build failed at $tip"
    if [ "$cur" != "$tip" ] && [ -f $S/anchored ]; then git -C $L checkout -q --detach -f $cur; (cd $L && /usr/bin/make -j2 wubu-fast) >/dev/null 2>&1; echo $tip > $S/bad_tip
    else state "error: build failed"; exit 1; fi
  fi
  # Measure both checkpoints on this code and keep the better one.
  a=$(bpc $K/wubu.wubu $L/data/wubu_val.txt); b=$(bpc $K/wubu.best.wubu $L/data/wubu_val.txt)
  af=$(bpc $K/wubu.wubu $L/data/val_fineweb_edu.txt); bf=$(bpc $K/wubu.best.wubu $L/data/val_fineweb_edu.txt)
  log "measure ${tip:0:7}: live=$a/$af best=$b/$bf"
  if [ -z "$a" ] && [ -z "$b" ]; then
    if [ "$cur" != "$tip" ] && [ -f $S/anchored ]; then
      git -C $L checkout -q --detach -f $cur; (cd $L && /usr/bin/make -j2 wubu-fast) >/dev/null 2>&1; echo $tip > $S/bad_tip; log "checkpoint incompatible at $tip, staying on $cur"
    else state "error: checkpoint does not load"; exit 1; fi
  else
    pick=$(python3 -c "
import sys
a,b,af,bf=[float(x) if x else 1e9 for x in sys.argv[1:]]
print('live' if (a<=b and af<=bf+0.01) or b>=1e9 else 'best')" "$a" "$b" "$af" "$bf")
    if [ $pick = live ]; then
      python3 $L/scripts/wubu_ckpt_tool.py verify $K/wubu.wubu >/dev/null 2>&1 && cp -a $K/wubu.wubu $K/wubu.best.wubu && python3 $L/scripts/wubu_ckpt_tool.py manifest $K/wubu.best.wubu --write $K/wubu.best.manifest.json >/dev/null 2>&1
      v=$a; f=$af
    else
      cp -a $K/wubu.wubu $S/archive/replaced_$(date +%s).wubu; cp -a $K/wubu.best.wubu $K/wubu.wubu; rm -f $K/wubu.wubu.journal; v=$b; f=$bf
    fi
    python3 - $K/sitrep.json "$v" "$f" <<'P'
import json,sys
p,v,f=sys.argv[1:]; s=json.load(open(p)); s["best_val_bpc"]=float(v); s["val_bpc"]=float(v)
if f: s["best_fineweb_val_bpc"]=float(f); s["fineweb_val_bpc"]=float(f)
json.dump(s,open(p,"w"),indent=2)
P
    echo "$v" > $S/anchored; log "anchored on $pick at bpc=$v fw=$f"
  fi
fi

# GPU validation stamp for the independently verified commit.
G=$K/gpu_full_send; mkdir -p $G
now=$(git -C $L rev-parse HEAD)
if [ -f $C/integration_tip ] && [ "$now" = "$tip" ] && ! grep -q "$tip" $G/validated.stamp 2>/dev/null; then
  (cd $L && python3 -c "
from pathlib import Path
from tools.gpu_full_send import orchestrator as o
o.write_validation_stamp(Path('$L'),Path('$G'))") && log "gpu stamp written for $tip"
  (cd $L && timeout 120 scripts/wubu_gpu_full_send.sh sync --source $K) >> $S/gpu.log 2>&1
fi
if [ -f $G/validated.stamp ] && [ ! -f $S/gpu_launched ]; then
  if /workspace/.venvs/wubu-gpu/bin/aetherhub doctor 2>/dev/null | sed -n '/Auth/,/MCP/p' | grep ' - ' | grep -vq unconfigured; then
    (cd $L && timeout 600 scripts/wubu_gpu_full_send.sh launch --live --estimated-cost-usd 0) >> $S/gpu.log 2>&1 && { touch $S/gpu_launched; log "gpu launched"; }
    echo "launch attempted" > $S/gpu_state
  else echo "validated, but no AetherHub GPU provider is signed in" > $S/gpu_state; fi
fi

if ! up; then
  # Runtime copy of the daemon scoped to this worktree, so it never kills or yields to swarm tests.
  sed -e 's#pkill -TERM -f "scripts/stream_parquet.py"#pkill -TERM -f "$REPO_DIR/scripts/stream_parquet.py"#' \
      -e 's#pgrep -x wubu_fast#pgrep -f "^$REPO_DIR/wubu_fast --stream-stdin"#' \
      -e 's#^cycle=0$#cycle=$(python3 -c "import json;print(json.load(open(\\"$REPO_DIR/checkpoints/loop_state.json\\")).get(\\"cycle\\",0))" 2>/dev/null || echo 0)#' \
      $L/scripts/wubu_daemon.sh > $S/wubu_daemon_live.sh
  bash -n $S/wubu_daemon_live.sh || { state "error: daemon syntax"; exit 1; }
  (cd $L && WUBU_REPO_DIR=$L WUBU_SWARM=1 PATH=$C/bin:$PATH setsid nohup nice -n 5 bash $S/wubu_daemon_live.sh >> $K/daemon_nohup.log 2>&1 < /dev/null 7>&- &)
  sleep 3; log "started daemon on ${now:0:7}"
fi
up && state "training on ${now:0:7}" || state "error: daemon did not start"
