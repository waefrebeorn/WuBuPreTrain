#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="${WUBU_REPO_DIR:-/workspace/WuBuPreTrain}"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
BEST_MANIFEST="$REPO_DIR/checkpoints/wubu.best.manifest.json"
EVAL_HIST="$REPO_DIR/checkpoints/eval_history.jsonl"

echo "=== WUBU SITREP ==="
DAEMON_PID=""
if [ -f "$PIDFILE" ]; then
  DAEMON_PID="$(cat "$PIDFILE" 2>/dev/null || true)"
fi
if [ -n "$DAEMON_PID" ] && kill -0 "$DAEMON_PID" 2>/dev/null; then
  echo "daemon: RUNNING (pid $DAEMON_PID)"
else
  DAEMON_PID=""
  echo "daemon: STOPPED"
fi

# Count zombies that actually belong to the daemon; system-wide zombies from
# unrelated desktop/sandbox helpers must not be reported as WuBu zombies.
ALL_ZOMBIES="$(ps -eo pid,ppid,stat,comm | awk '$3 ~ /^Z/' | wc -l)"
DAEMON_ZOMBIES=0
if [ -n "$DAEMON_PID" ]; then
  DAEMON_ZOMBIES="$(ps -eo pid,ppid,stat,comm | awk -v p="$DAEMON_PID" '$2 == p && $3 ~ /^Z/' | wc -l)"
fi
echo "active_wubu_procs: $(pgrep -a wubu || echo none)"
echo "zombies: $DAEMON_ZOMBIES"
echo "system_zombies: $ALL_ZOMBIES"

if [ -f "$SITREP_JSON" ]; then
  python3 - "$SITREP_JSON" "$BEST_MANIFEST" "$EVAL_HIST" << 'PYEOF'
import json, os, sys

sitrep_path, manifest_path, hist_path = sys.argv[1:4]
try:
    with open(sitrep_path, "r", encoding="utf-8") as f:
        d = json.load(f)
except (OSError, ValueError) as exc:
    print(f"sitrep: UNREADABLE ({exc})")
    sys.exit(0)
if not isinstance(d, dict):
    print("sitrep: UNREADABLE (JSON root is not an object)")
    sys.exit(0)

print(
    f"status={d.get('status')} | cycle={d.get('cycle')} | step={d.get('step')} | "
    f"tokens={d.get('tokens_seen')} | val_bpc={d.get('val_bpc')} | best_bpc={d.get('best_val_bpc')} | "
    f"fw_bpc={d.get('fineweb_val_bpc')} | max_bn2={d.get('max_bn2')} | rollbacks={d.get('rollback_count', 0)}"
)
if d.get("curvatures"):
    curvs = d.get("curvatures") or []
    collapse_flag = ""
    if isinstance(curvs, list) and len(curvs) >= 2:
        cmin, cmax = min(curvs), max(curvs)
        cmean = sum(curvs) / len(curvs)
        if abs(cmax - cmin) < 1e-5 * abs(cmean):
            collapse_flag = " [CURVATURE_COLLAPSE!]"
    print(f"curvatures={curvs}{collapse_flag} | tok/s={d.get('throughput_tok_s')} | updated={d.get('updated_at')}")
ckpt_dir = os.path.dirname(sitrep_path) or "."
slot_status = []
for slot in ("wubu.a.wubu", "wubu.b.wubu"):
    sp = os.path.join(ckpt_dir, slot)
    if os.path.isfile(sp):
        slot_status.append(f"{slot}({os.path.getsize(sp)}B)")
if slot_status:
    print("dual_slots: " + ", ".join(slot_status))
jrn = os.path.join(ckpt_dir, "wubu.wubu.journal")
if os.path.isfile(jrn):
    import struct
    with open(jrn, "rb") as jf:
        jraw = jf.read(40)
    if len(jraw) == 40:
        j_step, j_tok, _, _, j_comm, _ = struct.unpack("<QQQQII", jraw)
        print(f"journal: step={j_step} tokens={j_tok} committed={bool(j_comm)}")
sc = d.get("scorecard")
if isinstance(sc, dict) and sc.get("macro_average"):
    ma = sc["macro_average"]
    dv = (sc.get("delta_vs_prev") or {}).get("delta_macro_acc_norm")
    dv_str = f" ({dv:+.2f} pp)" if dv is not None else ""
    print(f"scorecard_macro_acc_norm={ma.get('acc_norm', 0.0):.2f}%{dv_str} @ {sc.get('timestamp')}")
if os.path.isfile(manifest_path):
    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            m = json.load(mf)
        print(f"best_manifest: SEALED sha256={str(m.get('sha256',''))[:16]}... step={m.get('step')} bpc={m.get('best_val_bpc')}")
    except Exception:
        print("best_manifest: UNREADABLE")
if os.path.isfile(hist_path):
    try:
        with open(hist_path, "r", encoding="utf-8") as hf:
            tail = [line.strip() for line in hf if line.strip()][-3:]
        if tail:
            print(f"recent_eval_history ({len(tail)} latest):")
            for line in tail:
                print("  " + line)
    except Exception:
        pass
qwen_path = os.path.join(ckpt_dir, "qwen_standard_eval.json")
if os.path.isfile(qwen_path):
    try:
        with open(qwen_path, "r", encoding="utf-8") as qf:
            q = json.load(qf)
        bms = q.get("benchmarks") or {}
        scores = []
        for b in bms.values():
            if isinstance(b, dict):
                s = b.get("accuracy", b.get("pass_at_1"))
                if s is not None:
                    scores.append(float(s))
        macro = sum(scores) / len(scores) if scores else 0.0
        mmlu = bms.get("mmlu") or {}
        gap = (mmlu.get("gap_pp") or {}).get("Qwen3-0.6B-Base")
        gap_str = f"{gap:+.2f} pp" if gap is not None else "n/a"
        print(f"qwen_standard_eval: mode={q.get('mode')} benchmarks={len(bms)} macro_acc={macro:.2f}% mmlu_gap_vs_qwen3={gap_str} @ {q.get('generated_at')}")
    except Exception:
        print("qwen_standard_eval: UNREADABLE")
sample_path = os.path.join(ckpt_dir, "english_samples.log")
if os.path.isfile(sample_path):
    try:
        with open(sample_path, "r", encoding="utf-8") as sf:
            last = [line.strip() for line in sf if line.strip()][-1:]
        if last:
            print("latest_english_sample: " + last[0][:240])
    except Exception:
        pass
print(json.dumps(d, indent=2))
PYEOF
else
  echo '{"status":"no_sitrep_yet"}'
fi
