#!/usr/bin/env python3
"""WuBu Ball-MoE sequence-FFN matched-token A/B pilot.

Trains four arms at matched budgets across seeds and compares per-domain
held-out BPC and the Pareto efficiency ledger:

  ball_moe      --ball-moe-experts E --ball-moe-topk K --ball-moe-hidden F
                (Poincare geodesic prototype router, Einstein-midpoint combine)
  euclid_router same shapes + --ball-moe-euclid   (equal-parameter control)
  dense         --curv-moe-off --ff K*F           (active-parameter matched)
  dense_total   --curv-moe-off --ff E*F           (total-parameter matched)

Win criteria (from refs/lanes/swarm-l590-math-ball-moe-live-ffn): mean paired
BPC delta vs the dense arm <= -0.008 with 95% CI upper bound < 0, no domain
worse than +0.010, no dropped tokens, expert load inside [0.5/E, 2.0/E] of
uniform, max_bn2 < 0.95 and a Pareto win on the efficiency ledger. A result
that misses any criterion is reported as negative; the design stays wired and
enabled behind its flags (BPC is not a keep/drop gate).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "wubu.ball_moe.pilot/1"

_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
_PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
_BPC_RE = re.compile(r"final_val=[0-9.]+\s+\(([0-9.]+)\s+BPC")
_DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+)\s+tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)
_OVERALL_RE = re.compile(
    r"OVERALL val \(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)
_LOADS_RE = re.compile(
    r"ball_moe_loads layer=(\d+) experts=(\d+) :([0-9.eE+-]+(?:,[0-9.eE+-]+)*)"
)


def run_cmd(cmd, timeout=7200):
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc, time.time() - t0


def train_arm(binary, train_path, mon_val, outdir, arm, seed, args):
    ckpt = outdir / "arms" / arm / ("s%d" % seed) / "checkpoint.wubu"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ctx = args.ctx_len
    per_step = args.batch * ctx
    steps = max(1, int(math.ceil(args.tokens / per_step)))
    ff = args.experts * args.expert_ff if arm == "dense_total" else args.topk * args.expert_ff
    cmd = [
        str(binary), "--train", str(train_path),
        "--val", str(mon_val),
        "--steps", str(steps), "--batch", str(args.batch), "--workers", str(args.workers),
        "--d-model", str(args.d_model), "--n-layers", str(args.n_layers),
        "--n-heads", str(args.n_heads), "--ff", str(ff),
        "--ctx-len", str(ctx), "--vocab-size", "256",
        "--seed", str(seed), "--lr", str(args.lr),
        "--schedule", "1-sqrt", "--wsd-decay-frac", str(args.decay_frac),
        "--opt", args.opt, "--save", str(ckpt), "--save-opt",
        "--curv-moe-off",
    ]
    if arm in ("ball_moe", "euclid_router"):
        cmd += ["--ball-moe-experts", str(args.experts),
                "--ball-moe-topk", str(args.topk),
                "--ball-moe-hidden", str(args.expert_ff),
                "--ball-moe-shared", str(args.shared),
                "--ball-moe-temp", str(args.temp),
                "--ball-moe-balance", str(args.balance),
                "--ball-moe-bias-rate", str(args.bias_rate)]
        if arm == "euclid_router":
            cmd += ["--ball-moe-euclid"]
    if args.gpu_backend:
        cmd += ["--gpu-backend", args.gpu_backend, "--gpu-device", str(args.gpu_device)]
    proc, wall = run_cmd(cmd, args.timeout)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError("train failed (%d): %s\n%s" % (proc.returncode, " ".join(cmd), out[-1200:]))
    m_params = _PARAMS_RE.search(out)
    m_done = _DONE_RE.search(out)
    m_bpc = _BPC_RE.search(out)
    if not m_done:
        raise RuntimeError("missing Done! line for %s/%s" % (arm, seed))
    return {
        "arm": arm, "seed": seed, "checkpoint": str(ckpt),
        "params": int(m_params.group(1)) if m_params else None,
        "steps": int(m_done.group(1)),
        "tokens": int(m_done.group(2)),
        "train_seconds": float(m_done.group(3)),
        "wall_seconds": round(wall, 4),
        "tokens_per_second": round(int(m_done.group(2)) / max(wall, 1e-9), 3),
        "final_val_bpc": float(m_bpc.group(1)) if m_bpc else None,
        "disk_bytes": ckpt.stat().st_size if ckpt.exists() else 0,
    }


def eval_arm(binary, ckpt, args):
    val_domains = ",".join("%s:%s" % (name, path) for name, path in args.domain_list)
    cmd = [str(binary), "--eval", str(ckpt), "--val", str(args.val),
           "--val-domains", val_domains]
    proc, wall = run_cmd(cmd, args.timeout)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError("eval failed (%d): %s\n%s" % (proc.returncode, " ".join(cmd), out[-800:]))
    per_domain = {}
    for m in _DOMAIN_RE.finditer(out):
        per_domain[m.group(1)] = {
            "tokens": int(m.group(2)), "loss": float(m.group(3)),
            "bpc": float(m.group(4)), "ppl": float(m.group(5)),
        }
    overall = None
    mo = _OVERALL_RE.search(out)
    if mo:
        overall = {"loss": float(mo.group(1)), "bpc": float(mo.group(2)), "ppl": float(mo.group(3))}
    max_bn2 = None
    mb = re.search(r"max_bn2=([0-9.eE+-]+)", out)
    if mb:
        max_bn2 = float(mb.group(1))
    loads = []
    for m in _LOADS_RE.finditer(out):
        loads.append([float(x) for x in m.group(3).split(",")])
    dropped = None
    md = re.search(r"ball_moe_dropped=(\d+)", out)
    if md:
        dropped = int(md.group(1))
    return {"per_domain": per_domain, "overall": overall,
            "max_bn2": max_bn2, "loads": loads, "dropped_tokens": dropped}


def mean_ci95(values):
    n = len(values)
    if n == 0:
        return None, None, None, None
    mean = statistics.fmean(values)
    if n == 1:
        return mean, mean, mean, 0.0
    sd = statistics.stdev(values)
    se = sd / math.sqrt(n)
    t_crit = {2: 4.303, 3: 3.182, 4: 2.776}.get(n - 1, 2.0)
    half = t_crit * se
    return mean, mean - half, mean + half, sd


def efficiency_measure(binary, ckpt, label, args, out_path):
    cmd = [sys.executable, str(ROOT / "scripts" / "wubu_efficiency_pareto.py"), "measure",
           "--checkpoint", str(ckpt), "--bin", str(binary),
           "--val", str(args.val), "--seed", str(args.seed_for_efficiency),
           "--tokens", str(args.eff_decode_tokens),
           "--prefill-tokens", str(args.eff_prefill_tokens),
           "--warmups", str(args.eff_warmups), "--trials", str(args.eff_trials),
           "--label", label, "--out", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    if proc.returncode != 0:
        return None, proc.stdout + proc.stderr
    try:
        return json.loads(Path(out_path).read_text()), proc.stdout
    except Exception:
        return None, proc.stdout + proc.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="wubu_fast")
    ap.add_argument("--train", default="data/wubu_train.txt")
    ap.add_argument("--val", default="data/wubu_val.txt")
    ap.add_argument("--domains", default="",
                    help="comma list name:path; default val + fineweb + subdomains")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--tokens", type=int, default=2000000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ctx-len", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--n-heads", type=int, default=2)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--expert-ff", type=int, default=32)
    ap.add_argument("--shared", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--decay-frac", type=float, default=0.3)
    ap.add_argument("--opt", default="adamw")
    ap.add_argument("--balance", type=float, default=0.01)
    ap.add_argument("--bias-rate", type=float, default=0.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--gpu-backend", default="")
    ap.add_argument("--gpu-device", type=int, default=0)
    ap.add_argument("--arms", default="ball_moe,euclid_router,dense,dense_total")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--skip-efficiency", action="store_true")
    ap.add_argument("--seed-for-efficiency", type=int, default=42)
    ap.add_argument("--eff-decode-tokens", type=int, default=64)
    ap.add_argument("--eff-prefill-tokens", type=int, default=64)
    ap.add_argument("--eff-warmups", type=int, default=3)
    ap.add_argument("--eff-trials", type=int, default=9)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    binary = Path(args.binary)
    if not binary.is_absolute():
        binary = (ROOT / binary).resolve()
    if not binary.exists():
        raise SystemExit("missing binary: %s" % binary)
    args.val = Path(args.val)
    if not args.val.is_absolute():
        args.val = (ROOT / args.val).resolve()
    train_path = Path(args.train)
    if not train_path.is_absolute():
        train_path = (ROOT / train_path).resolve()
    if args.domains:
        args.domain_list = [tuple(p.split(":", 1)) for p in args.domains.split(",")]
        args.domain_list = [(n, str((ROOT / p).resolve()) if not os.path.isabs(p) else p)
                            for n, p in args.domain_list]
    else:
        args.domain_list = [("wubu_val", str(args.val))]
        for name, rel in (("fineweb", "data/val_fineweb_edu.txt"),
                          ("code", "data/val_code.txt"),
                          ("literature", "data/val_literature.txt"),
                          ("plato", "data/val_plato.txt"),
                          ("shakespeare", "data/val_shakespeare.txt")):
            p = ROOT / rel
            if p.exists():
                args.domain_list.append((name, str(p)))

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="wubu_ball_moe_"))
    workdir.mkdir(parents=True, exist_ok=True)
    mon_val = workdir / "mon_val.txt"
    mon_val.write_bytes(args.val.read_bytes())

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a for a in args.arms.split(",") if a.strip()]
    results = {a: {} for a in arms}
    for arm in arms:
        for seed in seeds:
            res = train_arm(binary, train_path, mon_val, workdir, arm, seed, args)
            ev = eval_arm(binary, res["checkpoint"], args)
            res.update(ev)
            results[arm][seed] = res
            print("[%s seed=%d] params=%s tokens=%s val_bpc=%s domains=%s bn2=%s loads=%s"
                  % (arm, seed, res["params"], res["tokens"], res["final_val_bpc"],
                     {k: round(v["bpc"], 4) for k, v in ev["per_domain"].items()},
                     res.get("max_bn2"), res.get("loads")), flush=True)

    def dom_values(arm, seed):
        row = results[arm][seed]
        out = {"wubu_val": row["overall"]["bpc"] if row.get("overall") else None}
        for d, v in row.get("per_domain", {}).items():
            out[d] = v["bpc"]
        return out

    deltas = {}
    domains_all = sorted({d for a in arms for s in seeds for d in dom_values(a, s)})
    for baseline_arm in ("dense", "dense_total", "euclid_router"):
        if baseline_arm not in results:
            continue
        deltas[baseline_arm] = {}
        for arm in arms:
            if arm == baseline_arm:
                continue
            per_seed = []
            per_dom = {d: [] for d in domains_all}
            for seed in seeds:
                va = dom_values(arm, seed)
                vb = dom_values(baseline_arm, seed)
                if "wubu_val" in va and "wubu_val" in vb and va["wubu_val"] is not None and vb["wubu_val"] is not None:
                    per_seed.append(va["wubu_val"] - vb["wubu_val"])
                for d in domains_all:
                    if va.get(d) is not None and vb.get(d) is not None:
                        per_dom[d].append(va[d] - vb[d])
            mean, lo, hi, sd = mean_ci95(per_seed)
            dom_mean = {d: (statistics.fmean(v) if v else None) for d, v in per_dom.items()}
            deltas[baseline_arm][arm] = {
                "paired_seed_deltas_bpc": [round(x, 6) for x in per_seed],
                "mean_delta_bpc": mean, "ci95_lo": lo, "ci95_hi": hi,
                "per_domain_mean_delta_bpc": dom_mean,
                "worst_domain_delta_bpc": max([x for x in dom_mean.values() if x is not None], default=None),
            }

    uniform_band = []
    for arm in ("ball_moe", "euclid_router"):
        if arm not in results:
            continue
        E = args.experts
        ok = True
        obs = []
        for seed in seeds:
            for layer_loads in results[arm][seed].get("loads") or []:
                if len(layer_loads) != E:
                    ok = False
                    continue
                obs.append(layer_loads)
                for frac in layer_loads:
                    if frac < 0.5 / E - 1e-9 or frac > 2.0 / E + 1e-9:
                        ok = False
        uniform_band.append({"arm": arm, "in_band": bool(ok), "observed": obs})

    dropped_total = 0
    for arm in ("ball_moe", "euclid_router"):
        if arm not in results:
            continue
        for seed in seeds:
            d = results[arm][seed].get("dropped_tokens")
            if d:
                dropped_total += int(d)

    ledger = {"measure": {}, "compare": {}}
    if not args.skip_efficiency:
        for arm in arms:
            seed = args.seed_for_efficiency if args.seed_for_efficiency in results[arm] else seeds[0]
            rec = workdir / ("eff_%s.json" % arm)
            data, out = efficiency_measure(binary, results[arm][seed]["checkpoint"],
                                           arm, args, rec)
            if data is not None:
                ledger["measure"][arm] = data
        recs = [str(workdir / ("eff_%s.json" % a)) for a in arms
                if (workdir / ("eff_%s.json" % a)).exists()]
        if len(recs) >= 2:
            cmd = [sys.executable, str(ROOT / "scripts" / "wubu_efficiency_pareto.py"),
                   "compare", "--baseline", "dense", "--json"] + recs
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            ledger["compare_returncode"] = proc.returncode
            ledger["compare_stdout"] = proc.stdout[-4000:]
            ledger["compare_stderr"] = proc.stderr[-2000:]

    max_bn2 = {a: max([s.get("max_bn2") or 0.0 for s in results[a].values()]) for a in arms}

    paid = deltas.get("dense", {}).get("ball_moe")
    accuracy_win = False
    if paid:
        accuracy_win = (paid["mean_delta_bpc"] is not None and paid["mean_delta_bpc"] <= -0.008
                        and paid["ci95_hi"] is not None and paid["ci95_hi"] < 0.0
                        and paid["worst_domain_delta_bpc"] is not None
                        and paid["worst_domain_delta_bpc"] <= 0.010
                        and all(x["in_band"] for x in uniform_band if x["arm"] == "ball_moe")
                        and dropped_total == 0
                        and max_bn2.get("ball_moe", 1.0) < 0.95)
    pareto_win = False
    if ledger.get("compare_returncode", 1) == 0:
        comp = ledger.get("compare_stdout", "")
        idx = comp.find('{\n  "baseline"')
        if idx < 0:
            idx = comp.find('{')
        try:
            doc = json.loads(comp[idx:])
            for row in doc.get("results", []):
                if row.get("label") == "ball_moe":
                    pareto_win = (str(row.get("status", "")).strip() == "WIN"
                                  and "dense" in (row.get("dominates") or []))
        except Exception:
            pareto_win = False
    win = bool(accuracy_win and pareto_win)

    summary = {
        "schema": SCHEMA,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "results": {a: {str(s): results[a][s] for s in results[a]} for a in results},
        "paired_deltas": deltas,
        "expert_load_band": uniform_band,
        "dropped_tokens": dropped_total,
        "max_bn2": max_bn2,
        "efficiency_ledger": ledger,
        "win": bool(win),
        "win_threshold": {
            "mean_delta_bpc_max": -0.008, "ci95_hi_max": 0.0,
            "worst_domain_delta_max": 0.010,
            "load_band": [0.5, 2.0], "max_bn2_max": 0.95,
        },
    }
    out_path = Path(args.out) if args.out else (workdir / "summary.json")
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({"win": summary["win"],
                      "deltas": {base: {a: d["mean_delta_bpc"] for a, d in rows.items()}
                                 for base, rows in deltas.items()},
                      "max_bn2": max_bn2,
                      "load_band": [{"arm": x["arm"], "in_band": x["in_band"]} for x in uniform_band],
                      "summary": str(out_path)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
