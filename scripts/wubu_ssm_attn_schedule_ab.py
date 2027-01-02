#!/usr/bin/env python3
"""Matched-token A/B sweep of Ball-SSM / Ball-attention layer schedules.

Uses only the live ``--ssm-layers`` mask, ``--ssm-curvature`` and
``--delta-mem`` flags (no new math). Every arm runs at the same layer count,
token count and (by default) the same parameter layout: ``--attn-window`` is
passed to every arm so both the attention and SSM blocks exist in each layer.

Arms compared against the all-attention control (``--ssm-layers 0``):
  * default_mask      current default: Ball-SSM on every layer
  * contiguous_3_1    contiguous 3 SSM : 1 attention blocks
  * contiguous_2_2    contiguous 2 SSM : 2 attention blocks
  * interleaved_1_1   alternating SSM / attention
  * interleaved_1_3   odd layers SSM (1,3) interleaved
  * delta_memory      default SSM mask + Gated DeltaNet associative memory

Held-out per-domain BPC is measured on data/wubu_val.txt and FineWeb for
seeds 42/43/44 at >=2,000,000 matched tokens per seed, and the efficiency
ledger comes from scripts/wubu_efficiency_pareto.py.

Win rule (docs/MATH_GAP_MAP.md card ssm-attn-layer-schedule), fail-closed:
mean paired BPC delta <= -0.008 versus the all-attention control, 95% CI
upper < 0, no domain worse than +0.008, max_bn2 < 0.95, identical tokens,
matched params and no Pareto regression in params, resident bytes,
latency/token or energy/token. The all-attention control cannot be
parameter-identical because the per-layer SSM block (8*d_model + nested
params) only exists when ssm_mask != 0, so the rule requires every schedule
arm to share one parameter count (0.05% tolerance) and to be no larger than
the control: use --control-ff 264 at --scale base (control 1,123,203 params
vs schedule arms 1,090,451 params). The DeltaNet arm is width-matched with
--delta-rank 7 --delta-ff 96 (1,090,579 params, 0.012%).

If no GPU is free, request the run via docs/NOW.md ``## needs-gpu`` instead
of starting it here.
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

DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)")
PARAMS_RE = re.compile(r"Training (\d+) params")
OVERALL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)\s+max_bn2=([0-9.]+)")
DOMAIN_RE = re.compile(r"domain\s+(\S+)\s+\(\d+ tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)")
T95_DF2 = 4.302652729911275


def run(cmd, timeout=7200, cwd=None):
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
            "loss": float(dm.group(2)),
            "bpc": float(dm.group(3)),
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
    if args.context_len > 0:
        cmd += ["--ctx-len", str(args.context_len)]
    if args.gpu_backend:
        cmd += ["--gpu-backend", args.gpu_backend]
        if args.gpu_device is not None:
            cmd += ["--gpu-device", str(args.gpu_device)]
    cmd += list(extra_flags)
    rc, out, err, wall = run(cmd, timeout=args.timeout)
    if rc != 0:
        raise SystemExit("train failed rc=%d for %s\n%s\n%s" % (rc, cmd, out[-2000:], err[-2000:]))
    md = DONE_RE.search(out)
    mp = PARAMS_RE.search(out)
    rec = {
        "arm": arm,
        "seed": seed,
        "checkpoint": str(ckpt),
        "train_wall_seconds": round(wall, 3),
        "tokens": int(md.group(2)) if md else None,
        "train_tokens_per_second": float(md.group(4)) if md else None,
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
        raise SystemExit("eval failed rc=%d for %s\n%s\n%s" % (rc, ckpt, out[-1500:], err[-1500:]))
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
    return bool(tokens_match and mean_delta is not None and mean_delta <= -0.008
                and ci_hi < 0.0 and worst_domain is not None and worst_domain <= 0.008
                and max_bn2 is not None and max_bn2 < 0.95
                and params_match and not pareto_regressions)


def self_test():
    good = dict(mean_delta=-0.02, ci_hi=-0.005, worst_domain=-0.001,
                max_bn2=0.5, params_match=True, tokens_match=True,
                pareto_regressions=[])
    checks = [
        ("matched tokens win", win_rule(**good), True),
        ("mismatched tokens never win",
         win_rule(**{**good, "tokens_match": False}), False),
        ("unmatched params never win",
         win_rule(**{**good, "params_match": False}), False),
        ("pareto regression never wins",
         win_rule(**{**good, "pareto_regressions": [{"axis": "latency_per_token"}]}), False),
        ("threshold -0.008 in win", win_rule(**{**good, "mean_delta": -0.008}), True),
        ("threshold -0.0079 not win", win_rule(**{**good, "mean_delta": -0.0079}), False),
        ("CI upper >= 0 not win", win_rule(**{**good, "ci_hi": 0.0}), False),
        ("domain worse than 0.008 not win",
         win_rule(**{**good, "worst_domain": 0.0081}), False),
        ("max_bn2 0.95 not win", win_rule(**{**good, "max_bn2": 0.95}), False),
    ]
    failed = 0
    for name, got, want in checks:
        ok = got is want
        print("[self-test] %s: %s" % (name, "ok" if ok else "FAIL"))
        if not ok:
            failed += 1
    return 0 if failed == 0 else 1


def schedule_flags(args):
    W = str(args.attn_window)
    control = ["--ssm-layers", "0", "--attn-window", W]
    if args.control_ff > 0:
        control += ["--ff", str(args.control_ff)]
    arms = {
        "all_attention": control,
        "default_mask": ["--attn-window", W],
        "contiguous_3_1": ["--ssm-layers", "3:1", "--attn-window", W],
        "contiguous_2_2": ["--ssm-layers", "2:2", "--attn-window", W],
        "interleaved_1_1": ["--ssm-layers", "1:1", "--attn-window", W],
        "interleaved_1_3": ["--ssm-layers", "1,3", "--attn-window", W],
        "delta_memory": ["--delta-mem", "--attn-window", W],
    }
    if args.delta_ff > 0:
        arms["delta_memory"] = list(arms["delta_memory"]) + ["--ff", str(args.delta_ff)]
    if args.delta_rank > 0:
        arms["delta_memory"] = list(arms["delta_memory"]) + ["--delta-rank", str(args.delta_rank)]
    if args.ssm_curvature > 0.0:
        for key in arms:
            if key != "all_attention":
                arms[key] = list(arms[key]) + ["--ssm-curvature", str(args.ssm_curvature)]
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./wubu_fast")
    ap.add_argument("--train", default="data/wubu_train.txt")
    ap.add_argument("--val", default="data/wubu_val.txt")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--scale", default="base")
    ap.add_argument("--steps", type=int, default=977)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--context-len", type=int, default=0)
    ap.add_argument("--attn-window", type=int, default=64)
    ap.add_argument("--ssm-curvature", type=float, default=0.0,
                    help="optional global ssm curvature for every non-control arm")
    ap.add_argument("--control-ff", type=int, default=0,
                    help="FF width for the all-attention control; base: 264 keeps the control >= schedule params")
    ap.add_argument("--delta-ff", type=int, default=0,
                    help="FF width for the DeltaNet arm to match params; base: 96 with --delta-rank 7")
    ap.add_argument("--delta-rank", type=int, default=0,
                    help="DeltaNet rank for the DeltaNet arm; base: 7 with --delta-ff 96")
    ap.add_argument("--gpu-backend", default="cuda")
    ap.add_argument("--gpu-device", type=int, default=0)
    ap.add_argument("--out-dir", default="/tmp/wubu_ssm_schedule_ab")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--pareto-tokens", type=int, default=32)
    ap.add_argument("--pareto-prefill", type=int, default=64)
    ap.add_argument("--pareto-warmups", type=int, default=3)
    ap.add_argument("--pareto-trials", type=int, default=9)
    ap.add_argument("--domains", default=
                    "wubu_val=data/wubu_val.txt,fineweb=data/val_fineweb_edu.txt")
    ap.add_argument("--skip-pareto", action="store_true")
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
    arms = schedule_flags(args)
    arm_names = list(arms.keys())

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        for arm in arm_names:
            rec = train_arm(binary, out_dir, seed, args, arm, arms[arm])
            ev = eval_arm(binary, rec["checkpoint"], domains, args)
            rec.update(ev)
            if not args.skip_pareto:
                pm = pareto_measure(binary, rec["checkpoint"], seed, args,
                                    out_dir / ("pareto_%s_seed%d.json" % (arm, seed)))
                if pm:
                    rec["pareto"] = {k: pm.get(k) for k in
                                     ("params", "resident_bytes", "latency_per_token",
                                      "energy_per_token", "val_bpc", "peak_rss_bytes")}
            rows.append(rec)
            print("[ab] seed=%d arm=%-16s val_bpc=%.4f params=%s domains=%s" %
                  (seed, arm, rec["bpc"] or float("nan"), rec["params"],
                   {k: round(v["bpc"], 4) for k, v in rec["domains"].items()}))

    by = {(r["seed"], r["arm"]): r for r in rows}
    summary = {}
    for arm in arm_names:
        if arm == "all_attention":
            continue
        deltas = []
        per_domain = {}
        for seed in seeds:
            c, n = by[(seed, "all_attention")], by[(seed, arm)]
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
        arm_rows = [by[(s, arm)] for s in seeds]
        params = [r["params"] for r in arm_rows if r.get("params") is not None]
        control_params = [by[(s, "all_attention")].get("params") for s in seeds]
        not_larger = bool(params) and all(
            p is not None and c is not None and p <= c
            for p, c in zip(params, control_params))
        schedule_params = [by[(s, a)].get("params")
                           for s in seeds for a in arm_names if a != "all_attention"]
        schedule_params = [p for p in schedule_params if p is not None]
        schedule_equal = bool(schedule_params) and (
            max(schedule_params) <= min(schedule_params) * 1.0005)
        params_match = schedule_equal and not_larger
        tokens_match = all(
            by[(s, "all_attention")].get("tokens") is not None and
            by[(s, "all_attention")].get("tokens") == by[(s, arm)].get("tokens")
            for s in seeds)
        max_bn2 = max((r.get("max_bn2") for r in arm_rows if r.get("max_bn2") is not None),
                      default=None)
        pareto_regressions = []
        for seed in seeds:
            c = by[(seed, "all_attention")].get("pareto") or {}
            n = by[(seed, arm)].get("pareto") or {}
            for key in ("params", "resident_bytes", "latency_per_token", "energy_per_token"):
                cv, nv = c.get(key), n.get(key)
                if cv is None or nv is None:
                    continue
                if nv > cv * 1.02:
                    pareto_regressions.append({"seed": seed, "axis": key,
                                               "control": cv, "candidate": nv})
        win = win_rule(mean_delta, ci_hi, worst_domain, max_bn2, params_match,
                       tokens_match, pareto_regressions)
        summary[arm] = {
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
        print("[arm] %-16s mean_delta=%+.5f ci95_hi=%+.5f worst_dom=%+.5f "
              "max_bn2=%s params_match=%s tokens_match=%s pareto_reg=%d win=%s" %
              (arm, mean_delta, ci_hi, worst_domain, max_bn2, params_match,
               tokens_match, len(pareto_regressions), win))

    result = {
        "seeds": seeds, "steps": args.steps, "batch": args.batch,
        "attn_window": args.attn_window, "control_ff": args.control_ff,
        "rows": rows, "arms": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v["win"] for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
