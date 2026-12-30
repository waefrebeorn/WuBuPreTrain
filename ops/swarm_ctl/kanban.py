#!/usr/bin/env python3
"""WuBu swarm kanban: builds kanban.md/json and flags red items."""
import json, os, re, subprocess, time, glob, shutil
C="/home/box/wubu_swarm_ctl"; S="/tmp/wubu_swarm"; R="/workspace/WuBuPreTrain"
now=time.time()
def rd(p,d=""):
    try: return open(p).read().strip()
    except OSError: return d
def alive(d):
    try: os.kill(int(rd(d+"/worker.pid")),0); return True
    except Exception: return False
def git(*a): return subprocess.run(["git","-C",R,*a],capture_output=True,text=True).stdout.strip()
# Machine sleep freezes uptime while wall time advances; exclude those gaps.
up=float(open("/proc/uptime").read().split()[0]); off=now-up
try: clk=json.load(open(C+"/clock.json"))
except Exception: clk={"offset":off,"pauses":[]}
g=off-clk["offset"]
if g>120: clk["pauses"].append([now-g,now])
clk["offset"]=off; clk["pauses"]=[x for x in clk["pauses"] if now-x[1]<86400]
json.dump(clk,open(C+"/clock.json","w"))
def since(t):
    return now-t-sum(max(0,min(b,now)-max(a,t)) for a,b in clk["pauses"])
def age(p):
    try: return since(os.path.getmtime(p))
    except OSError: return 1e9
# CPU time of processes working inside each worktree
busy={}
for pd in glob.glob("/proc/[0-9]*"):
    try:
        cwd=os.readlink(pd+"/cwd")
        f=open(pd+"/stat").read().rsplit(")",1)[1].split()
        busy[cwd]=busy.get(cwd,0)+int(f[11])+int(f[12])+int(f[13])+int(f[14])
    except Exception: pass
def active(d):
    w=rd(d+"/wt")
    if not w: return False
    c=sum(v for k,v in busy.items() if k==w or k.startswith(w+"/"))
    f=d+"/cpu_seen"; prev=rd(f).split()
    last=float(prev[1]) if len(prev)==2 else now
    if len(prev)!=2 or c!=int(prev[0]): last=now
    open(f,"w").write(f"{c} {last}")
    return since(last)<900
cols={k:[] for k in ["Backlog","Queued","In progress","Review","Merging","Verifying","Done","Red"]}
red=[]
def R_(k,msg): red.append({"key":k,"msg":msg}); cols["Red"].append(msg)
head=git("rev-parse","HEAD"); tip=rd(C+"/integration_tip",head)
q={}
for l in rd(R+"/research/NEXT_WAVE_QUEUE.txt").splitlines():
    f=l.split("|")
    if len(f)>=3: q[f[0]]=f[1]
dirs=sorted(glob.glob(S+"/phase21_l*")+[S+"/merge_train_p21_l17_l31"]+glob.glob(S+"/merge_train_auto_*")+glob.glob(S+"/swarm_l*"))
running=0; done_recent=0
for d in dirs:
    i=os.path.basename(d)
    if not os.path.isdir(d) or i.endswith("_plan"): continue
    st=rd(d+"/status.txt","?")
    br=rd(d+"/branch") or q.get(i,"")
    sha=git("rev-parse","--short",br) if br else ""
    card=f"{i} {sha}".strip()
    if st.startswith("RUNNING"):
        if not alive(d): cols["Queued"].append(card+" (died, will retry)"); continue
        running+=1
        a=age(d+"/agentastic.log")
        act=active(d)
        if a>2700 and not act: R_("stall:"+i,f"{i} silent for {int(a/60)} min")
        (cols["Merging"] if i.startswith("merge_train") else cols["In progress"]).append(card)
    elif st.startswith(("RETRY_PENDING","FAILED")):
        cols["Queued"].append(card+" (retry)")
    elif st.startswith("DONE"):
        if age(d+"/status.txt")<3600: done_recent+=1
        base=rd(d+"/base")
        if base and git("rev-parse",br)==base: R_("empty:"+i,f"{i} finished with no commit"); continue
        cols["Review"].append(card)
    elif st.startswith("VERIFYING"):
        cols["Verifying"].append(card)
        if age(d+"/status.txt")>7200: R_("verify:"+i,f"{i} verification stuck")
    elif st.startswith("VERIFIED"): cols["Done"].append(card+" verified")
    elif st.startswith("REJECTED"):
        if "secret" in st or "ancestor" in st or "descendant" in st: R_("rej:"+i,f"{i} {st}")
        else: cols["Queued"].append(card+" "+st)
    elif st.startswith("ABANDONED"): R_("aband:"+i,f"{i} {st}")
    elif st.startswith("SUPERSEDED"):
        if br and subprocess.run(["git","-C",R,"merge-base","--is-ancestor",br,tip]).returncode==0: cols["Done"].append(card)
        else: cols["Merging"].append(card+" (in train)")
# backlog
for b in json.load(open(C+"/backlog.json")):
    if b.get("lane"): continue
    cols["Backlog"].append(b["title"]+(f" (after {b['after']})" if b.get("after") else ""))
# confirmed weaknesses from docket
try:
    dk=json.load(open(R+"/research/devils_advocacy_docket.json"))
    items=dk.get("charges") or dk.get("docket") or dk.get("items") or next((v for v in dk.values() if isinstance(v,list) and v and isinstance(v[0],dict) and "judge_verdict" in v[0]),[])
    for c in items:
        if c.get("judge_verdict") in ("CONFIRMED_WEAKNESS","NEEDS_STRONGER_GATE"):
            cols["Backlog"].append(f"{c.get('id')} {c.get('category')} ({c.get('judge_verdict')})")
except Exception: pass
mods=[os.path.basename(m)[:-2] for m in glob.glob(R+"/src/*.c")]
seen=set(rd(C+"/done_modules").split())
left=[m for m in mods if m not in seen]
cols["Backlog"].append(f"Module improvement sweep: {len(left)} of {len(mods)} modules not yet assigned")
# health
if subprocess.run(["pgrep","-x","cron"],capture_output=True).returncode: R_("cron","cron daemon is not running")
if age(C+"/status.txt")>900: R_("tick","swarm scheduler has not ticked in 15+ min")
if rd(C+"/cron.err") and age(C+"/cron.err")<600: R_("cronerr","cron job error: "+rd(C+"/cron.err").splitlines()[-1][:160])
mem=int(re.search(r"MemAvailable:\s+(\d+)",open("/proc/meminfo").read()).group(1))//1024
disk=shutil.disk_usage("/workspace").free//2**30
if mem<500: R_("mem",f"low memory: {mem} MB")
if disk<8: R_("disk",f"low disk: {disk} GB")
log=rd(C+"/orchestrator.log").splitlines()
rl=[l for l in log if "RATE_LIMIT" in l]
if running==0 and rl:
    # red only if rate limiting has blocked all work for 2h
    first=None
    for l in reversed(log):
        if "RATE_LIMIT" in l: first=l[1:20]
        elif "VERIFIED" in l: break
    if first and since(time.mktime(time.strptime(first,"%Y-%m-%d %H:%M:%S")))>7200 and done_recent==0:
        R_("ratelimit","Agentastic rate limit has stalled the swarm for 2h+")
for d in [S+"/merge_train_p21_l17_l31"]+glob.glob(S+"/merge_train_auto_*"):
    if rd(d+"/status.txt").startswith(("RETRY_PENDING","FAILED")):
        f=d+"/blocked_since"
        if not os.path.exists(f): open(f,"w").write(str(now))
        if since(float(rd(f)))>5400: R_("train:"+os.path.basename(d),f"{os.path.basename(d)} blocked for over 90 min")
    elif os.path.exists(d+"/blocked_since") and alive(d) and age(d+"/status.txt")>600: os.remove(d+"/blocked_since")
if len(cols["Review"])>60: R_("backlog","more than 60 finished lanes waiting to merge")
if tip!=head: cols["Review"].insert(0,f"Verified merge {tip[:7]} ready to push to GitHub")
cap=rd(C+"/cap","?")
board={"time":time.strftime("%F %T %Z"),"health":"RED" if red else "GREEN","main":head[:7],"tip":tip[:7],
       "running":running,"cap":cap,"mem_mb":mem,"disk_gb":disk,"columns":cols,"red":red}
json.dump(board,open(C+"/kanban.json","w"),indent=1)
out=[f"# WuBu Kanban [{board['health']}] {board['time']}",
     f"main {head[:7]} | verified tip {tip[:7]} | agents {running}/{cap} (max 40) | RAM free {mem} MB | disk free {disk} GB"]
for k in ["Red","In progress","Merging","Verifying","Review","Queued","Backlog","Done"]:
    v=cols[k]; out.append(f"\n## {k} ({len(v)})")
    lim=len(v) if k in ("Red","In progress","Verifying","Backlog") else 8
    out+=["- "+x for x in v[:lim]]
    if len(v)>lim: out.append(f"- ... and {len(v)-lim} more")
open(C+"/kanban.md","w").write("\n".join(out)+"\n")
