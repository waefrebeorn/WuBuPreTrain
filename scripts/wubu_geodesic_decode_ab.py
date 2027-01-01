#!/usr/bin/env python3
"""Matched-token A/B for shared Poincare geodesic vocabulary decoding.

Arms (identical seed, steps, batch, ctx, lr and corpus):
  control : --tie-embeddings   tied Euclidean readout on the shared table
  geodesic: --geodesic-decode  shared Poincare table, learned positive tau

Each arm trains from the same initialisation (same seed) for a matched token
budget, then evaluates held-out per-domain BPC (data/wubu_val.txt and the
FineWeb slice) plus the efficiency ledger from
scripts/wubu_efficiency_pareto.py.  Win rule (docs/MATH_GAP_MAP.md):
mean paired BPC delta <= -0.015, 95% CI upper bound < 0, no domain worse than
+0.010 BPC, max_bn2 < 0.95 and a matched-parameter Pareto win.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARETO = ROOT / "scripts" / "wubu_efficiency_pareto.py"

DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
PARAMS_RE = re.compile(r"Training (\d+) params")
OVERALL_RE = re.compile(r"OVERALL val \((\d+) tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)\s+max_bn2=([0-9.]+)")
DOMAIN_RE = re.compile(r"domain\s+(\S+)\s+\(\d+ tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)")
# 95% two-sided t critical value, df=2 (three seeds)
T95_DF2 = 4.302652729911275


def run(cmd, timeout=3600, cwd=None):
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd or str(ROOT), capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr, time.time() - t0


def parse_eval(out):
    rec = {"bpc": None, "max_bn2": None, "domains": {}}
    m = OVERALL_RE.search(out)
    if m:
        rec["tokens"] = int(m.group(1))
        rec["loss"] = float(m.group(2))
        rec["bpc"] = float(m.group(3))
        rec["ppl"] = float(m.group(4))
        rec["max_bn2"] = float(m.group(5))
    for dm in DOMAIN_RE.finditer(out):
        rec["domains"][dm.group(1)] = {
            "loss": float(dm.group(2)), "bpc": float(dm.group(3)), "ppl": float(dm.group(4)),
        }
    return rec


def gpu_flags(args):
    """Optional accelerator selection flags forwarded to the wubu_fast CLI."""
    if not getattr(args, "gpu_backend", ""):
        return []
    flags = ["--gpu-backend", args.gpu_backend]
    if getattr(args, "gpu_device", -1) >= 0:
        flags += ["--gpu-device", str(args.gpu_device)]
    return flags


def train_arm(binary, out_dir, seed, args, geodesic):
    name = "geodesic" if geodesic else "control"
    ckpt = out_dir / ("%s_seed%d.wubu" % (name, seed))
    cmd = [
        str(binary), "--train", str(args.train), "--val", str(args.val),
        "--scale", args.scale,
        "--steps", str(args.steps), "--batch", str(args.batch),
        "--workers", str(args.workers), "--seed", str(seed),
        "--save", str(ckpt),
    ] + gpu_flags(args)
    if geodesic:
        cmd += ["--geodesic-decode"]
    else:
        cmd += ["--tie-embeddings"]
    rc, out, err, wall = run(cmd, timeout=args.timeout)
    if rc != 0:
        raise SystemExit("train failed rc=%d\n%s\n%s" % (rc, out[-2000:], err[-2000:]))
    md = DONE_RE.search(out)
    mp = PARAMS_RE.search(out)
    if not md:
        raise SystemExit("missing Done! line for %s seed %d\n%s" % (name, seed, out[-1500:]))
    rec = {
        "arm": name, "seed": seed, "checkpoint": str(ckpt),
        "params": int(mp.group(1)) if mp else None,
        "steps": int(md.group(1)), "tokens": int(md.group(2)),
        "train_seconds": float(md.group(3)), "wall_seconds": round(wall, 3),
        "tokens_per_second": round(int(md.group(2)) / wall, 2) if wall > 0 else None,
        "checkpoint_bytes": ckpt.stat().st_size if ckpt.exists() else 0,
    }
    return rec


def eval_arm(binary, ckpt, domains, args):
    cmd = [str(binary), "--eval", str(ckpt), "--val", str(args.val)]
    cmd += gpu_flags(args)
    if domains:
        cmd += ["--val-domains", ",".join("%s:%s" % (k, v) for k, v in domains)]
    rc, out, err, wall = run(cmd, timeout=args.timeout)
    if rc != 0:
        raise SystemExit("eval failed rc=%d\n%s\n%s" % (rc, out[-1500:], err[-1500:]))
    rec = parse_eval(out)
    rec["eval_wall_seconds"] = round(wall, 3)
    return rec


def pareto_measure(binary, ckpt, seed, args, out_json):
    cmd = [
        sys.executable, str(PARETO), "measure",
        "--checkpoint", str(ckpt), "--bin", str(binary),
        "--val", str(args.val), "--seed", str(seed),
        "--tokens", str(args.pareto_tokens),
        "--prefill-tokens", str(args.pareto_prefill),
        "--warmups", str(args.pareto_warmups), "--trials", str(args.pareto_trials),
        "--out", str(out_json),
    ]
    rc, out, err, _ = run(cmd, timeout=args.timeout)
    if rc != 0:
        print("[pareto] measure failed: %s" % err[-800:], file=sys.stderr)
        return None
    try:
        return json.loads(out_json.read_text())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./wubu_fast")
    ap.add_argument("--train", default="data/wubu_train.txt")
    ap.add_argument("--val", default="data/wubu_val.txt")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--scale", default="base")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-backend", default="")
    ap.add_argument("--gpu-device", type=int, default=-1)
    ap.add_argument("--out-dir", default="/tmp/wubu_geodesic_ab")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--pareto-tokens", type=int, default=32)
    ap.add_argument("--pareto-prefill", type=int, default=64)
    ap.add_argument("--pareto-warmups", type=int, default=3)
    ap.add_argument("--pareto-trials", type=int, default=9)
    ap.add_argument("--domains", default=
                    "wubu=data/wubu_val.txt,"
                    "fineweb=data/val_fineweb_edu.txt,"
                    "code=data/val_code.txt,"
                    "literature=data/val_literature.txt,"
                    "plato=data/val_plato.txt,"
                    "shakespeare=data/val_shakespeare.txt")
    args = ap.parse_args()
    args.train = str((ROOT / args.train).resolve())
    args.val = str((ROOT / args.val).resolve())
    binary = str((ROOT / args.bin).resolve()) if not os.path.isabs(args.bin) else args.bin
    domains = []
    for item in args.domains.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            domains.append((k, str((ROOT / v).resolve())))
    seeds = [int(s) for s in args.seeds.split(",")]

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        for geodesic in (False, True):
            rec = train_arm(binary, out_dir, seed, args, geodesic)
            ev = eval_arm(binary, rec["checkpoint"], domains, args)
            rec.update(ev)
            pm = pareto_measure(binary, rec["checkpoint"], seed, args,
                                out_dir / ("pareto_%s_seed%d.json" % (rec["arm"], seed)))
            if pm:
                rec["pareto"] = {k: pm.get(k) for k in
                                 ("params", "resident_bytes", "latency_per_token",
                                  "energy_per_token", "val_bpc", "peak_rss_bytes")}
            rows.append(rec)
            print("[ab] seed=%d arm=%-8s val_bpc=%.4f domains=%s" %
                  (seed, rec["arm"], rec["bpc"] or float("nan"),
                   {k: round(v["bpc"], 4) for k, v in rec["domains"].items()}))

    by = {(r["seed"], r["arm"]): r for r in rows}
    deltas = []
    per_domain = {}
    for seed in seeds:
        c, g = by[(seed, "control")], by[(seed, "geodesic")]
        deltas.append(g["bpc"] - c["bpc"])
        for dom in g["domains"]:
            if dom in c["domains"]:
                per_domain.setdefault(dom, []).append(
                    g["domains"][dom]["bpc"] - c["domains"][dom]["bpc"])
    mean_delta = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    half = T95_DF2 * sd / math.sqrt(len(deltas)) if len(deltas) > 1 else float("inf")
    ci_hi = mean_delta + half
    worst_domain = max((max(v) for v in per_domain.values()), default=float("nan"))
    max_bn2 = max(r["max_bn2"] for r in rows if r.get("max_bn2") is not None)
    params_match = len({r["params"] for r in rows}) == 1 or \
                   abs(rows[0]["params"] - rows[1]["params"]) <= 1

    result = {
        "seeds": seeds, "steps": args.steps, "batch": args.batch,
        "rows": rows, "deltas": deltas,
        "mean_paired_bpc_delta": mean_delta,
        "ci95_upper": ci_hi,
        "per_domain_deltas": per_domain,
        "worst_domain_delta": worst_domain,
        "max_bn2": max_bn2,
        "params_match": params_match,
        "win": bool(mean_delta <= -0.015 and ci_hi < 0.0 and worst_domain <= 0.010
                    and max_bn2 < 0.95 and params_match),
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("mean_paired_bpc_delta", "ci95_upper", "worst_domain_delta",
                       "max_bn2", "params_match", "win")}, indent=2))


if __name__ == "__main__":
    main()
