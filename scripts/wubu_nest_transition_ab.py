#!/usr/bin/env python3
"""Matched-token A/B for the opt-in learned SO(d) nest transition.

Three arms per seed on the same init / corpus / token budget:

  * baseline   : current main recurrence (--nest-transition off)
  * control    : matched-parameter identity rotation (--nest-transition-identity)
  * learned    : learned Householder/quaternion SO(d) transition (--nest-transition)

Reports per-domain held-out BPC for data/wubu_val.txt and a fixed FineWeb slice,
paired deltas vs the matched-parameter control, 95% CI across seeds, max_bn2,
and can emit the efficiency ledger via scripts/wubu_efficiency_pareto.py.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_PARAMS_RE = re.compile(r"Training (\d+) params")
_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)")
_BN2_RE = re.compile(r"bn2=([0-9.]+)")
_DOMAIN_RE = re.compile(r"domain\s+(\S+)\s+\(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)")
_OVERALL_RE = re.compile(r"OVERALL val \(\d+ tok\): loss=([0-9.]+)\s+BPC=([0-9.]+).*max_bn2=([0-9.]+)")

T95_2DF = 4.302652729911275


def run_cmd(cmd: list[str], timeout: int) -> tuple[str, str, float]:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.stdout, proc.stderr, time.time() - t0


def train_arm(binary: str, train: str, val: str, seed: int, steps: int,
              batch: int, workers: int, scale: str, out: Path,
              arm: str, timeout: int) -> dict:
    cmd = [binary, "--train", train, "--val", val, "--scale", scale,
           "--steps", str(steps), "--batch", str(batch),
           "--workers", str(workers), "--seed", str(seed),
           "--save", str(out)]
    if arm == "learned":
        cmd.append("--nest-transition")
    elif arm == "control":
        cmd.append("--nest-transition-identity")
    stdout, stderr, wall = run_cmd(cmd, timeout)
    params = int(_PARAMS_RE.search(stdout).group(1)) if _PARAMS_RE.search(stdout) else None
    done = _DONE_RE.search(stdout)
    tokens = int(done.group(2)) if done else None
    tok_s = float(done.group(4)) if done else None
    bn2_vals = [float(m.group(1)) for m in _BN2_RE.finditer(stdout)]
    if params is None or tokens is None:
        raise SystemExit("failed to parse training output for %s\n%s\n%s" % (cmd, stdout[-2000:], stderr[-2000:]))
    return {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "tokens": tokens,
        "params": params,
        "tok_s": tok_s,
        "wall_s": wall,
        "max_bn2_train": max(bn2_vals) if bn2_vals else None,
        "checkpoint": str(out),
    }


def eval_arm(binary: str, ckpt: str, val: str, fineweb: str, timeout: int) -> dict:
    cmd = [binary, "--eval", ckpt, "--val", val,
           "--val-domains", "wubu_val:%s,fineweb:%s" % (val, fineweb)]
    stdout, stderr, wall = run_cmd(cmd, timeout)
    domains = {}
    for m in _DOMAIN_RE.finditer(stdout):
        domains[m.group(1)] = {"loss": float(m.group(2)), "bpc": float(m.group(3))}
    overall = _OVERALL_RE.search(stdout)
    if not domains or overall is None:
        raise SystemExit("failed to parse eval output for %s\n%s\n%s" % (cmd, stdout[-2000:], stderr[-2000:]))
    return {
        "domains": domains,
        "val_loss": float(overall.group(1)),
        "val_bpc": float(overall.group(2)),
        "max_bn2": float(overall.group(3)),
        "wall_s": wall,
    }


def mean_ci95(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, mean, mean
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    half = (T95_2DF if n == 3 else 1.959963984540054) * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(ROOT / "wubu_fast"))
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--fineweb", required=True)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scale", default="tiny")
    ap.add_argument("--workdir", default="/tmp/wubu_nest_transition_ab")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    arms = ["control", "learned"] if args.skip_baseline else ["baseline", "control", "learned"]
    rows = []
    for seed in seeds:
        for arm in arms:
            ckpt = workdir / ("%s_seed%d.wubu" % (arm, seed))
            print("[nest-ab] training %s seed=%d steps=%d batch=%d" % (arm, seed, args.steps, args.batch),
                  flush=True)
            tr = train_arm(args.bin, args.train, args.val, seed, args.steps,
                           args.batch, args.workers, args.scale, ckpt, arm, args.timeout)
            ev = eval_arm(args.bin, str(ckpt), args.val, args.fineweb, args.timeout)
            row = {"arm": arm, "seed": seed, "train": tr, "eval": ev}
            rows.append(row)
            print("[nest-ab] %s seed=%d tokens=%d params=%d tok/s=%.1f domains=%s max_bn2=%.4f" % (
                arm, seed, tr["tokens"], tr["params"], tr["tok_s"] or 0.0,
                {k: round(v["bpc"], 4) for k, v in ev["domains"].items()},
                ev["max_bn2"]), flush=True)

    domains = sorted(rows[0]["eval"]["domains"].keys())
    report = {
        "schema": "wubu.nest_transition_ab/1",
        "config": {"steps": args.steps, "batch": args.batch, "workers": args.workers,
                   "scale": args.scale, "seeds": seeds},
        "rows": rows,
        "per_domain_vs_control": {},
        "per_domain_vs_baseline": {},
    }
    for ref in ("control", "baseline"):
        if not any(r["arm"] == ref for r in rows):
            continue
        for d in domains:
            deltas = []
            for seed in seeds:
                base = next(r for r in rows if r["seed"] == seed and r["arm"] == ref)
                arm = next(r for r in rows if r["seed"] == seed and r["arm"] == "learned")
                deltas.append(arm["eval"]["domains"][d]["bpc"] - base["eval"]["domains"][d]["bpc"])
            mean, lo, hi = mean_ci95(deltas)
            report["per_domain_vs_" + ref][d] = {
                "mean_delta_bpc": mean, "ci95_low": lo, "ci95_high": hi,
                "per_seed": deltas,
            }
    max_bn2_learned = max(r["eval"]["max_bn2"] for r in rows if r["arm"] == "learned")
    report["max_bn2_learned"] = max_bn2_learned
    ref_key = "per_domain_vs_control" if "per_domain_vs_control" in report and report["per_domain_vs_control"] else "per_domain_vs_baseline"
    stats = report[ref_key]
    # Win threshold: paired mean delta <= -0.010, 95% CI upper < 0, no domain
    # worse than +0.010, finite max_bn2 < 0.95.
    win = bool(stats) and all(
        s["mean_delta_bpc"] <= -0.010 and s["ci95_high"] < 0.0 and max(s["per_seed"]) <= 0.010
        for s in stats.values()
    ) and math.isfinite(max_bn2_learned) and max_bn2_learned < 0.95
    report["win"] = win
    out_json = workdir / "report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print("[nest-ab] report:", out_json)
    print("[nest-ab] win:", win)
    for d, s in stats.items():
        print("[nest-ab] %s delta=%+.4f ci95=[%+.4f,%+.4f] seeds=%s" % (
            d, s["mean_delta_bpc"], s["ci95_low"], s["ci95_high"],
            ["%+.4f" % v for v in s["per_seed"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
