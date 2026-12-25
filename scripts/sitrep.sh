#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="${WUBU_REPO_DIR:-/workspace/WuBuPreTrain}"
PIDFILE="$REPO_DIR/checkpoints/wubu_daemon.pid"
SITREP_JSON="$REPO_DIR/checkpoints/sitrep.json"
BEST_MANIFEST="$REPO_DIR/checkpoints/wubu.best.manifest.json"
EVAL_HIST="$REPO_DIR/checkpoints/eval_history.jsonl"

echo "=== WUBU SITREP ==="
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "daemon: RUNNING (pid $(cat "$PIDFILE"))"
else
  echo "daemon: STOPPED"
fi

echo "active_wubu_procs: $(pgrep -a wubu || echo none)"
echo "zombies: $(ps -eo pid,ppid,stat,comm | awk '$3 ~ /Z/' | wc -l)"

if [ -f "$SITREP_JSON" ]; then
  python3 - "$SITREP_JSON" "$BEST_MANIFEST" "$EVAL_HIST" << 'PYEOF'
import json, os, sys

sitrep_path, manifest_path, hist_path = sys.argv[1:4]
with open(sitrep_path, "r", encoding="utf-8") as f:
    d = json.load(f)

print(
    f"status={d.get('status')} | cycle={d.get('cycle')} | step={d.get('step')} | "
    f"tokens={d.get('tokens_seen')} | val_bpc={d.get('val_bpc')} | best_bpc={d.get('best_val_bpc')} | "
    f"fw_bpc={d.get('fineweb_val_bpc')} | max_bn2={d.get('max_bn2')} | rollbacks={d.get('rollback_count', 0)}"
)
if d.get("curvatures"):
    print(f"curvatures={d.get('curvatures')} | tok/s={d.get('throughput_tok_s')} | updated={d.get('updated_at')}")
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
print(json.dumps(d, indent=2))
PYEOF
else
  echo '{"status":"no_sitrep_yet"}'
fi
