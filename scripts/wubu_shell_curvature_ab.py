#!/usr/bin/env python3
"""Matched-token A/B for the golden-ratio nested-shell curvature ladder.

Runs two arms through the live ``./wubu_fast`` CLI at identical seed, step
count, batch, workers, corpus and token budget:

  * baseline: current floor ladder (shell_scale = 1.0, objective off)
  * shell:    golden-ratio shell init plus the spread/floor objective

Reports per-domain held-out BPC (data/wubu_val.txt and FineWeb), paired deltas,
95% CI across seeds, effective rank, max_bn2 and the efficiency ledger produced
by scripts/wubu_efficiency_pareto.py.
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
_BESTVAL_RE = re.compile(r"best_val=([0-9.]+) \(([0-9.]+) BPC")
_BN2_RE = re.compile(r"bn2=([0-9.]+)")
_DOMAIN_RE = re.compile(r"domain\s+(\S+)\s+\(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)")
_OVERALL_RE = re.compile(r"OVERALL val \(\d+ tok\): loss=([0-9.]+)\s+BPC=([0-9.]+).*max_bn2=([0-9.]+)")
_EFFRANK_RE = re.compile(r"EFF_RANK val:\s+([0-9.]+)")

T95_2DF = 4.302652729911275


def run_cmd(cmd: list[str], timeout: int) -> tuple[str, str, float]:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.stdout, proc.stderr, time.time() - t0


def train_arm(binary: str, train: str, val: str, seed: int, steps: int,
              batch: int, workers: int, scale: str, out: Path,
              arm_flags: list[str], timeout: int) -> dict:
    cmd = [binary, "--train", train, "--val", val, "--scale", scale,
           "--steps", str(steps), "--batch", str(batch),
           "--workers", str(workers), "--seed", str(seed),
           "--save", str(out)] + list(arm_flags)
    stdout, stderr, wall = run_cmd(cmd, timeout)
    params = int(_PARAMS_RE.search(stdout).group(1)) if _PARAMS_RE.search(stdout) else None
    done = _DONE_RE.search(stdout)
    tokens = int(done.group(2)) if done else None
    tok_s = float(done.group(4)) if done else None
    best = _BESTVAL_RE.search(stdout)
    best_bpc = float(best.group(2)) if best else None
    bn2_vals = [float(m.group(1)) for m in _BN2_RE.finditer(stdout)]
    if params is None or tokens is None or best_bpc is None:
        raise SystemExit("failed to parse training output for %s\n%s\n%s" % (cmd, stdout[-2000:], stderr[-2000:]))
    return {
        "arm": "shell" if arm_flags else "baseline",
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "tokens": tokens,
        "params": params,
        "tok_s": tok_s,
        "wall_s": wall,
        "train_best_bpc": best_bpc,
        "max_bn2_seen": max(bn2_vals) if bn2_vals else None,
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
    eff = _EFFRANK_RE.search(stdout)
    if not domains or overall is None:
        raise SystemExit("failed to parse eval output for %s\n%s\n%s" % (cmd, stdout[-2000:], stderr[-2000:]))
    return {
        "domains": domains,
        "val_loss": float(overall.group(1)),
        "val_bpc": float(overall.group(2)),
        "max_bn2": float(overall.group(3)),
        "effective_rank": float(eff.group(1)) if eff else None,
        "wall_s": wall,
    }


def mean_ci95(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, mean, mean
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    if n == 3:
        half = T95_2DF * sd / math.sqrt(n)
    else:
        half = 1.959963984540054 * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def measure_efficiency(binary: str, ckpt: str, val: str, seed: int, label: str,
                       workdir: Path, out_json: Path) -> int:
    cmd = [sys.executable, str(ROOT / "scripts/wubu_efficiency_pareto.py"),
           "measure", "--checkpoint", ckpt, "--bin", binary, "--val", val,
           "--seed", str(seed), "--label", label, "--out", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-1000:], file=sys.stderr)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(ROOT / "wubu_fast"))
    ap.add_argument("--train", default=str(ROOT / "data/wubu_train.txt"))
    ap.add_argument("--val", default=str(ROOT / "data/wubu_val.txt"))
    ap.add_argument("--fineweb", default=str(ROOT / "data/val_fineweb_edu.txt"))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--steps", type=int, default=977)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scale", default="tiny")
    ap.add_argument("--shell-scale", default="PHI")
    ap.add_argument("--shell-spread-lambda", type=float, default=1.0)
    ap.add_argument("--shell-schedule-warmup", type=int, default=0)
    ap.add_argument("--shell-schedule-decay", type=float, default=0.0)
    ap.add_argument("--workdir", default="/tmp/wubu_shell_curvature_ab")
    ap.add_argument("--out", default=None)
    ap.add_argument("--efficiency", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse existing checkpoints instead of retraining")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    arm_flags = [
        "--shell-scale", str(args.shell_scale),
        "--shell-spread-lambda", str(args.shell_spread_lambda),
        "--shell-schedule-warmup", str(args.shell_schedule_warmup),
        "--shell-schedule-decay", str(args.shell_schedule_decay),
    ]
    rows = []
    for seed in seeds:
        for use_arm in (False, True):
            arm = "shell" if use_arm else "baseline"
            ckpt = workdir / ("%s_seed%d.wubu" % (arm, seed))
            print("[ab] training %s seed=%d steps=%d batch=%d" % (arm, seed, args.steps, args.batch),
                  flush=True)
            if args.reuse and ckpt.exists():
                tr = {"arm": arm, "seed": seed, "tokens": args.steps * args.batch * 64,
                      "params": None, "tok_s": None, "checkpoint": str(ckpt)}
            else:
                tr = train_arm(args.bin, args.train, args.val, seed, args.steps,
                               args.batch, args.workers, args.scale, ckpt,
                               arm_flags if use_arm else [], args.timeout)
            ev = eval_arm(args.bin, str(ckpt), args.val, args.fineweb, args.timeout)
            row = {"arm": arm, "seed": seed, "train": tr, "eval": ev}
            rows.append(row)
            print("[ab] %s seed=%d tokens=%s tok/s=%.1f domains=%s max_bn2=%.4f eff_rank=%s" % (
                arm, seed, tr["tokens"], tr["tok_s"] or 0.0,
                {k: round(v["bpc"], 4) for k, v in ev["domains"].items()},
                ev["max_bn2"], ev["effective_rank"]), flush=True)

    domains = sorted(rows[0]["eval"]["domains"].keys())
    deltas = {d: [] for d in domains}
    overall_deltas = []
    for seed in seeds:
        base = next(r for r in rows if r["seed"] == seed and r["arm"] == "baseline")
        arm = next(r for r in rows if r["seed"] == seed and r["arm"] == "shell")
        overall_deltas.append(arm["eval"]["val_bpc"] - base["eval"]["val_bpc"])
        for d in domains:
            deltas[d].append(arm["eval"]["domains"][d]["bpc"] - base["eval"]["domains"][d]["bpc"])
    stats = {}
    for d in domains:
        mean, lo, hi = mean_ci95(deltas[d])
        stats[d] = {"mean_delta_bpc": mean, "ci95_low": lo, "ci95_high": hi,
                    "per_seed": deltas[d]}
    ov_mean, ov_lo, ov_hi = mean_ci95(overall_deltas)
    max_bn2 = max(r["eval"]["max_bn2"] for r in rows if r["arm"] == "shell")
    ok = (ov_mean <= -0.008 and ov_hi < 0.0 and
          all(max(deltas[d]) <= 0.010 for d in domains) and max_bn2 < 0.95)

    report = {
        "schema": "wubu.shell_curvature_ab/1",
        "config": {"steps": args.steps, "batch": args.batch, "workers": args.workers,
                   "scale": args.scale, "seeds": seeds,
                   "shell_scale": args.shell_scale,
                   "shell_spread_lambda": args.shell_spread_lambda,
                   "shell_schedule_warmup": args.shell_schedule_warmup,
                   "shell_schedule_decay": args.shell_schedule_decay},
        "rows": rows,
        "per_domain": stats,
        "overall": {"mean_delta_bpc": ov_mean, "ci95_low": ov_lo,
                    "ci95_high": ov_hi, "per_seed": overall_deltas},
        "max_bn2": max_bn2,
        "win": ok,
    }
    if args.efficiency:
        eff = {}
        for seed in seeds:
            base_rec = workdir / ("eff_baseline_seed%d.json" % seed)
            arm_rec = workdir / ("eff_shell_seed%d.json" % seed)
            rc1 = measure_efficiency(args.bin, str(workdir / ("baseline_seed%d.wubu" % seed)),
                                     args.val, seed, "baseline", workdir, base_rec)
            rc2 = measure_efficiency(args.bin, str(workdir / ("shell_seed%d.wubu" % seed)),
                                     args.val, seed, "shell", workdir, arm_rec)
            cmp_json = workdir / ("eff_compare_seed%d.json" % seed)
            proc = subprocess.run([sys.executable, str(ROOT / "scripts/wubu_efficiency_pareto.py"),
                                   "compare", str(base_rec), str(arm_rec), "--json",
                                   "--out", str(cmp_json)],
                                  capture_output=True, text=True)
            eff["seed_%d" % seed] = {"baseline": str(base_rec), "shell": str(arm_rec),
                                     "rc": [rc1, rc2],
                                     "compare_rc": proc.returncode,
                                     "compare_json": str(cmp_json)}
        report["efficiency"] = eff

    out = Path(args.out) if args.out else workdir / "report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("[ab] report=%s win=%s" % (out, ok))
    print("[ab] overall delta=%+.4f 95%%CI[%+.4f,%+.4f] per_seed=%s" % (
        ov_mean, ov_lo, ov_hi, [round(x, 4) for x in overall_deltas]))
    for d in domains:
        s = stats[d]
        print("[ab] domain %-10s delta=%+.4f 95%%CI[%+.4f,%+.4f] per_seed=%s" % (
            d, s["mean_delta_bpc"], s["ci95_low"], s["ci95_high"],
            [round(x, 4) for x in s["per_seed"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
