#!/usr/bin/env python3
"""Matched-token A/B for the golden-ratio nested-shell curvature ladder.

Runs up to four arms through the live ``./wubu_fast`` CLI at identical seed,
step count, batch, workers, corpus and token budget:

  * baseline:  floor ladder (shell_scale = 1.0, objective off)
  * init_only: golden-ratio shell init only (objective off)
  * obj_only:  objective only (shell_scale = 1.0)
  * full:      golden-ratio shell init plus the spread/floor objective

With the default ``c_min_ratio = phi`` the golden init coincides with the
legacy floor ladder, so ``init_only`` is a no-op and the baseline-vs-full
delta isolates the regulariser.  Pass a non-phi ``--c-min-ratio`` to make the
init arm active as well.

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
              arm_flags: list[str], timeout: int, arm_name: str = "baseline") -> dict:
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
        "arm": arm_name,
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
    ap.add_argument("--c-min-ratio", default=None,
                    help="override c_min_ratio for every arm (non-phi isolates the init)")
    ap.add_argument("--arms", default="baseline,init_only,obj_only,full",
                    help="comma separated subset of baseline,init_only,obj_only,full")
    ap.add_argument("--workdir", default="/tmp/wubu_shell_curvature_ab")
    ap.add_argument("--out", default=None)
    ap.add_argument("--efficiency", action="store_true")
    ap.add_argument("--gpu-backend", default="cpu",
                    help="training backend passthrough (cpu or cuda)")
    ap.add_argument("--gpu-device", type=int, default=0,
                    help="CUDA device index when --gpu-backend cuda")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse existing checkpoints instead of retraining")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arm_names:
        if a not in ("baseline", "init_only", "obj_only", "full"):
            raise SystemExit("unknown arm %r" % a)
    if "baseline" not in arm_names:
        arm_names = ["baseline"] + arm_names

    common = []
    if args.c_min_ratio is not None:
        common = ["--c-min-ratio", str(args.c_min_ratio)]
    if args.gpu_backend and args.gpu_backend != "cpu":
        common += ["--gpu-backend", args.gpu_backend,
                   "--gpu-device", str(args.gpu_device)]

    def flags_for(arm: str) -> list[str]:
        # All-on presets default shell_scale=PHI and shell_spread_lambda=1.0,
        # so every arm sets both flags explicitly for a clean isolation.
        if arm == "baseline":
            return common + [
                "--shell-scale", "1.0",
                "--shell-spread-lambda", "0.0",
            ]
        if arm == "init_only":
            return common + [
                "--shell-scale", str(args.shell_scale),
                "--shell-spread-lambda", "0.0",
            ]
        if arm == "obj_only":
            return common + [
                "--shell-scale", "1.0",
                "--shell-spread-lambda", str(args.shell_spread_lambda),
                "--shell-schedule-warmup", str(args.shell_schedule_warmup),
                "--shell-schedule-decay", str(args.shell_schedule_decay),
            ]
        return common + [
            "--shell-scale", str(args.shell_scale),
            "--shell-spread-lambda", str(args.shell_spread_lambda),
            "--shell-schedule-warmup", str(args.shell_schedule_warmup),
            "--shell-schedule-decay", str(args.shell_schedule_decay),
        ]

    rows = []
    for seed in seeds:
        for arm in arm_names:
            ckpt = workdir / ("%s_seed%d.wubu" % (arm, seed))
            print("[ab] training %s seed=%d steps=%d batch=%d" % (arm, seed, args.steps, args.batch),
                  flush=True)
            if args.reuse and ckpt.exists():
                tr = {"arm": arm, "seed": seed, "tokens": args.steps * args.batch * 64,
                      "params": None, "tok_s": None, "checkpoint": str(ckpt)}
            else:
                tr = train_arm(args.bin, args.train, args.val, seed, args.steps,
                               args.batch, args.workers, args.scale, ckpt,
                               flags_for(arm), args.timeout, arm_name=arm)
            ev = eval_arm(args.bin, str(ckpt), args.val, args.fineweb, args.timeout)
            row = {"arm": arm, "seed": seed, "train": tr, "eval": ev}
            rows.append(row)
            print("[ab] %s seed=%d tokens=%s tok/s=%.1f domains=%s max_bn2=%.4f eff_rank=%s" % (
                arm, seed, tr["tokens"], tr["tok_s"] or 0.0,
                {k: round(v["bpc"], 4) for k, v in ev["domains"].items()},
                ev["max_bn2"], ev["effective_rank"]), flush=True)

    domains = sorted(rows[0]["eval"]["domains"].keys())

    def pairwise(arm_name: str) -> dict:
        deltas = {d: [] for d in domains}
        overall_deltas = []
        for seed in seeds:
            base = next(r for r in rows if r["seed"] == seed and r["arm"] == "baseline")
            arm = next(r for r in rows if r["seed"] == seed and r["arm"] == arm_name)
            overall_deltas.append(arm["eval"]["val_bpc"] - base["eval"]["val_bpc"])
            for d in domains:
                deltas[d].append(arm["eval"]["domains"][d]["bpc"] - base["eval"]["domains"][d]["bpc"])
        stats = {}
        for d in domains:
            mean, lo, hi = mean_ci95(deltas[d])
            stats[d] = {"mean_delta_bpc": mean, "ci95_low": lo, "ci95_high": hi,
                        "per_seed": deltas[d]}
        ov_mean, ov_lo, ov_hi = mean_ci95(overall_deltas)
        max_bn2 = max(r["eval"]["max_bn2"] for r in rows if r["arm"] == arm_name)
        ok = (ov_mean <= -0.008 and ov_hi < 0.0 and
              all(max(deltas[d]) <= 0.010 for d in domains) and max_bn2 < 0.95)
        return {"per_domain": stats, "overall": {
                    "mean_delta_bpc": ov_mean, "ci95_low": ov_lo,
                    "ci95_high": ov_hi, "per_seed": overall_deltas},
                "max_bn2": max_bn2, "win": ok}

    arms_stats = {a: pairwise(a) for a in arm_names if a != "baseline"}
    comparison_arm = "full" if "full" in arms_stats else arm_names[-1]
    stats = arms_stats[comparison_arm]
    ov_mean = stats["overall"]["mean_delta_bpc"]
    ov_lo = stats["overall"]["ci95_low"]
    ov_hi = stats["overall"]["ci95_high"]
    overall_deltas = stats["overall"]["per_seed"]
    max_bn2 = stats["max_bn2"]
    ok = stats["win"]
    # Fail closed when the full arm wins but neither isolated component does.
    if ok and comparison_arm == "full":
        isolated = [a for a in ("init_only", "obj_only") if a in arms_stats]
        if isolated and not any(arms_stats[a]["win"] for a in isolated):
            ok = False

    report = {
        "schema": "wubu.shell_curvature_ab/2",
        "config": {"steps": args.steps, "batch": args.batch, "workers": args.workers,
                   "scale": args.scale, "seeds": seeds, "arms": arm_names,
                   "c_min_ratio": args.c_min_ratio,
                   "gpu_backend": args.gpu_backend,
                   "gpu_device": args.gpu_device,
                   "shell_scale": args.shell_scale,
                   "shell_spread_lambda": args.shell_spread_lambda,
                   "shell_schedule_warmup": args.shell_schedule_warmup,
                   "shell_schedule_decay": args.shell_schedule_decay},
        "rows": rows,
        "comparison_arm": comparison_arm,
        "arms": arms_stats,
        "per_domain": stats["per_domain"],
        "overall": stats["overall"],
        "max_bn2": max_bn2,
        "win": ok,
    }
    if args.efficiency:
        eff = {}
        for seed in seeds:
            base_rec = workdir / ("eff_baseline_seed%d.json" % seed)
            arm_rec = workdir / ("eff_%s_seed%d.json" % (comparison_arm, seed))
            rc1 = measure_efficiency(args.bin, str(workdir / ("baseline_seed%d.wubu" % seed)),
                                     args.val, seed, "baseline", workdir, base_rec)
            rc2 = measure_efficiency(args.bin, str(workdir / ("%s_seed%d.wubu" % (comparison_arm, seed))),
                                     args.val, seed, comparison_arm, workdir, arm_rec)
            cmp_json = workdir / ("eff_compare_seed%d.json" % seed)
            proc = subprocess.run([sys.executable, str(ROOT / "scripts/wubu_efficiency_pareto.py"),
                                   "compare", str(base_rec), str(arm_rec), "--json",
                                   "--out", str(cmp_json)],
                                  capture_output=True, text=True)
            eff["seed_%d" % seed] = {"baseline": str(base_rec), comparison_arm: str(arm_rec),
                                     "rc": [rc1, rc2],
                                     "compare_rc": proc.returncode,
                                     "compare_json": str(cmp_json)}
        report["efficiency"] = eff

    out = Path(args.out) if args.out else workdir / "report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("[ab] report=%s comparison_arm=%s win=%s" % (out, comparison_arm, ok))
    print("[ab] overall delta=%+.4f 95%%CI[%+.4f,%+.4f] per_seed=%s" % (
        ov_mean, ov_lo, ov_hi, [round(x, 4) for x in overall_deltas]))
    for d in domains:
        s = stats["per_domain"][d]
        print("[ab] domain %-10s delta=%+.4f 95%%CI[%+.4f,%+.4f] per_seed=%s" % (
            d, s["mean_delta_bpc"], s["ci95_low"], s["ci95_high"],
            [round(x, 4) for x in s["per_seed"]]))
    for a, ast in arms_stats.items():
        print("[ab] arm %-10s mean_delta=%+.4f 95%%CI[%+.4f,%+.4f] win=%s" % (
            a, ast["overall"]["mean_delta_bpc"], ast["overall"]["ci95_low"],
            ast["overall"]["ci95_high"], ast["win"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
