#!/usr/bin/env python3
"""Matched-token A/B for the nested multi-ball Poincare SSM.

Arms (identical seed, steps, batch, ctx, lr and corpus):
  control : --nested-balls 1   the existing single-ball hybrid Ball-SSM
  nested  : --nested-balls K   K nested balls, golden-chain radii, softmax
                               gating over ball outputs

The nested arm may reduce FF width with ``--nested-ff`` (default 0 keeps the
control width), but the harness fail-closes the win gate unless both arms
record the exact same token count per seed and stay within the 0.05%
matched-parameter tolerance.
Win rule (docs/MATH_GAP_MAP.md / docs/NESTED_MULTIBALL_SSM.md):
mean paired BPC delta <= -0.010, 95% CI upper bound < 0, no domain worse than
+0.010 BPC, max_bn2 < 0.95, exact matched tokens, matched params and no Pareto
regression in params, resident bytes, latency/token or energy/token.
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
T95_DF2 = 4.302652729911275


def run(cmd, timeout=3600, cwd=None):
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd or str(ROOT), capture_output=True, text=True,
                          timeout=timeout)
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
            "loss": float(dm.group(2)), "bpc": float(dm.group(3)),
            "ppl": float(dm.group(4)),
        }
    return rec


def train_arm(binary, out_dir, seed, args, arm, extra_flags):
    ckpt = out_dir / ("%s_seed%d.wubu" % (arm, seed))
    cmd = [
        str(binary), "--train", str(args.train), "--val", str(args.val),
        "--scale", args.scale,
        "--steps", str(args.steps), "--batch", str(args.batch),
        "--workers", str(args.workers), "--seed", str(seed),
        "--save", str(ckpt),
    ]
    cmd += list(extra_flags)
    rc, out, err, wall = run(cmd, timeout=args.timeout)
    if rc != 0:
        raise SystemExit("train failed rc=%d\n%s\n%s" % (rc, out[-2000:], err[-2000:]))
    md = DONE_RE.search(out)
    mp = PARAMS_RE.search(out)
    rec = {
        "arm": arm,
        "seed": seed,
        "checkpoint": str(ckpt),
        "train_wall_seconds": round(wall, 3),
        "tokens": int(md.group(2)) if md else None,
        "train_tokens_per_second": float(md.group(3)) if md else None,
        "params": int(mp.group(1)) if mp else None,
        "flags": list(extra_flags),
    }
    return rec


def eval_arm(binary, ckpt, domains, args):
    cmd = [str(binary), "--eval", str(ckpt), "--val", str(args.val)]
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


def win_rule(mean_delta, ci_hi, worst_domain, max_bn2, params_match,
             tokens_match, pareto_regressions):
    return bool(tokens_match and mean_delta <= -0.010 and ci_hi < 0.0
                and worst_domain <= 0.010 and max_bn2 < 0.95
                and params_match and not pareto_regressions)


def self_test():
    good = dict(mean_delta=-0.02, ci_hi=-0.005, worst_domain=-0.001,
                max_bn2=0.5, params_match=True, pareto_regressions=[])
    checks = [
        ("matched tokens win", win_rule(tokens_match=True, **good), True),
        ("mismatched tokens never win",
         win_rule(tokens_match=False, **good), False),
        ("unmatched params never win",
         win_rule(tokens_match=True, **{**good, "params_match": False}), False),
        ("pareto regression never wins",
         win_rule(tokens_match=True,
                  **{**good, "pareto_regressions": [{"axis": "latency_per_token"}]}),
         False),
    ]
    failed = 0
    for name, got, want in checks:
        ok = got is want
        print("[self-test] %s: %s" % (name, "ok" if ok else "FAIL"))
        if not ok:
            failed += 1
    return 0 if failed == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./wubu_fast")
    ap.add_argument("--train", default="data/wubu_train.txt")
    ap.add_argument("--val", default="data/wubu_val.txt")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--scale", default="base")
    ap.add_argument("--steps", type=int, default=977)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--nested-balls", type=int, default=2)
    ap.add_argument("--ssm-layers", default="0,2")
    ap.add_argument("--nested-ff", type=int, default=0,
                    help="FF width for the nested arm (0 = same as control)")
    ap.add_argument("--out-dir", default="/tmp/wubu_nested_ball_ab")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--pareto-tokens", type=int, default=32)
    ap.add_argument("--pareto-prefill", type=int, default=64)
    ap.add_argument("--pareto-warmups", type=int, default=3)
    ap.add_argument("--pareto-trials", type=int, default=9)
    ap.add_argument("--domains", default=
                    "wubu=data/wubu_val.txt,fineweb=data/val_fineweb_edu.txt")
    ap.add_argument("--self-test", action="store_true",
                    help="check the fail-closed win rule and exit")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())
    args.train = str((ROOT / args.train).resolve())
    args.val = str((ROOT / args.val).resolve())
    binary = str((ROOT / args.bin).resolve()) if not os.path.isabs(args.bin) else args.bin
    domains = []
    for item in args.domains.split(","):
        item = item.strip()
        if not item:
            continue
        sep = ":" if ":" in item else ("=" if "=" in item else None)
        if sep:
            k, v = item.split(sep, 1)
            domains.append((k, str((ROOT / v).resolve())))
    seeds = [int(s) for s in args.seeds.split(",")]

    arms = {
        "control": ["--ssm-layers", args.ssm_layers, "--nested-balls", "1"],
        "nested": ["--ssm-layers", args.ssm_layers,
                   "--nested-balls", str(args.nested_balls)],
    }
    if args.nested_ff > 0:
        arms["nested"] += ["--ff", str(args.nested_ff)]

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        for arm in ("control", "nested"):
            rec = train_arm(binary, out_dir, seed, args, arm, arms[arm])
            ev = eval_arm(binary, rec["checkpoint"], domains, args)
            rec.update(ev)
            pm = pareto_measure(binary, rec["checkpoint"], seed, args,
                                out_dir / ("pareto_%s_seed%d.json" % (arm, seed)))
            if pm:
                rec["pareto"] = {k: pm.get(k) for k in
                                 ("params", "resident_bytes", "latency_per_token",
                                  "energy_per_token", "val_bpc", "peak_rss_bytes")}
            rows.append(rec)
            print("[ab] seed=%d arm=%-8s val_bpc=%.4f params=%s domains=%s" %
                  (seed, arm, rec["bpc"] or float("nan"), rec["params"],
                   {k: round(v["bpc"], 4) for k, v in rec["domains"].items()}))

    by = {(r["seed"], r["arm"]): r for r in rows}
    deltas = []
    per_domain = {}
    for seed in seeds:
        c, n = by[(seed, "control")], by[(seed, "nested")]
        deltas.append(n["bpc"] - c["bpc"])
        for dom in n["domains"]:
            if dom in c["domains"]:
                per_domain.setdefault(dom, []).append(
                    n["domains"][dom]["bpc"] - c["domains"][dom]["bpc"])
    mean_delta = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    half = T95_DF2 * sd / math.sqrt(len(deltas)) if len(deltas) > 1 else float("inf")
    ci_hi = mean_delta + half
    worst_domain = max((max(v) for v in per_domain.values()), default=float("nan"))
    max_bn2 = max(r["max_bn2"] for r in rows if r.get("max_bn2") is not None)
    params = [r["params"] for r in rows if r.get("params") is not None]
    params_match = bool(params) and (max(params) <= min(params) * 1.0005)
    tokens_match = True
    for seed in seeds:
        control_tokens = by[(seed, "control")].get("tokens")
        nested_tokens = by[(seed, "nested")].get("tokens")
        if (control_tokens is None or nested_tokens is None or
                control_tokens != nested_tokens):
            tokens_match = False

    pareto_regressions = []
    for seed in seeds:
        c = by[(seed, "control")].get("pareto") or {}
        n = by[(seed, "nested")].get("pareto") or {}
        for key in ("params", "resident_bytes", "latency_per_token", "energy_per_token"):
            cv, nv = c.get(key), n.get(key)
            if cv is None or nv is None:
                continue
            if nv > cv * 1.02:
                pareto_regressions.append({"seed": seed, "axis": key,
                                           "control": cv, "nested": nv})

    win = win_rule(mean_delta, ci_hi, worst_domain, max_bn2, params_match,
                   tokens_match, pareto_regressions)

    result = {
        "seeds": seeds, "steps": args.steps, "batch": args.batch,
        "rows": rows, "deltas": deltas,
        "mean_paired_bpc_delta": mean_delta,
        "ci95_upper": ci_hi,
        "per_domain_deltas": per_domain,
        "worst_domain_delta": worst_domain,
        "max_bn2": max_bn2,
        "params_match": params_match,
        "tokens_match": tokens_match,
        "pareto_regressions": pareto_regressions,
        "win": win,
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("mean_paired_bpc_delta", "ci95_upper", "worst_domain_delta",
                       "max_bn2", "params_match", "tokens_match",
                       "pareto_regressions", "win")},
                     indent=2))


if __name__ == "__main__":
    main()
