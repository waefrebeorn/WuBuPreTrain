#!/usr/bin/env python3
"""Matched-token A/B for the per-level learnable nest boundary points.

Two arms per seed, same init / corpus / token budget / parameter count:

  * control  : --nest-boundary --nest-boundary-k 0  (K=0 identity control with
               the same parameter block, WUBU_NEST_BOUNDARY_CTRL_K vectors)
  * learned  : --nest-boundary-k 3                  (K=3 active boundaries)

Both arms keep the shared nest transition (--nest-transition) ON, so this is
the boundary arm against the nest-transition-core arm at identical params.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_PARAMS_RE = re.compile(r"Training (\d+) params")
_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)")
_DOMAIN_RE = re.compile(r"domain\s+(\S+)\s+\(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)")
_OVERALL_RE = re.compile(r"OVERALL val \(\d+ tok\): loss=([0-9.]+)\s+BPC=([0-9.]+).*max_bn2=([0-9.]+)")

T95_2DF = 4.302652729911275


def run_cmd(cmd, timeout):
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.stdout, proc.stderr, time.time() - t0


def mean_ci95(values):
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, mean, mean
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    half = (T95_2DF if n == 3 else 1.959963984540054) * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def train_arm(binary, base_args, seed, steps, batch, workers, scale, out,
              extra, timeout):
    cmd = [binary, "--train", base_args["train"], "--val", base_args["val"],
           "--scale", scale, "--steps", str(steps), "--batch", str(batch),
           "--workers", str(workers), "--seed", str(seed), "--save", str(out)]
    if base_args.get("gpu"):
        cmd += ["--gpu-backend", "cuda", "--gpu-device", str(base_args["gpu"])]
    cmd += extra
    stdout, stderr, wall = run_cmd(cmd, timeout)
    pm = _PARAMS_RE.search(stdout)
    dm = _DONE_RE.search(stdout)
    if pm is None or dm is None:
        raise SystemExit("train failed: %s\n%s\n%s" % (cmd, stdout[-2000:], stderr[-2000:]))
    bn2 = [float(m.group(1)) for m in re.finditer(r"bn2=([0-9.]+)", stdout)]
    return {"params": int(pm.group(1)), "tokens": int(dm.group(2)),
            "tok_s": float(dm.group(4)), "wall_s": wall,
            "max_bn2_train": max(bn2) if bn2 else None, "checkpoint": str(out)}


def eval_arm(binary, ckpt, val, fineweb, timeout):
    cmd = [binary, "--eval", ckpt, "--val", val,
           "--val-domains", "wubu_val:%s,fineweb:%s" % (val, fineweb)]
    stdout, stderr, wall = run_cmd(cmd, timeout)
    domains = {m.group(1): {"loss": float(m.group(2)), "bpc": float(m.group(3))}
               for m in _DOMAIN_RE.finditer(stdout)}
    overall = _OVERALL_RE.search(stdout)
    if not domains or overall is None:
        raise SystemExit("eval failed: %s\n%s\n%s" % (cmd, stdout[-2000:], stderr[-2000:]))
    return {"domains": domains, "val_bpc": float(overall.group(2)),
            "max_bn2": float(overall.group(3)), "wall_s": wall}


def main():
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
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--workdir", default="/tmp/wubu_nest_boundary_ab")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    base = {"train": args.train, "val": args.val, "gpu": args.gpu}
    arms = {
        "control": ["--nest-boundary", "--nest-boundary-k", "0"],
        "learned": ["--nest-boundary", "--nest-boundary-k", "3"],
    }
    rows = []
    for seed in seeds:
        for arm, extra in arms.items():
            ckpt = workdir / ("%s_seed%d.wubu" % (arm, seed))
            print("[nb-ab] %s seed=%d" % (arm, seed), flush=True)
            tr = train_arm(args.bin, base, seed, args.steps, args.batch,
                           args.workers, args.scale, ckpt, extra, args.timeout)
            ev = eval_arm(args.bin, str(ckpt), args.val, args.fineweb, args.timeout)
            rows.append({"arm": arm, "seed": seed, "train": tr, "eval": ev})
            print("[nb-ab] %s seed=%d params=%d tokens=%d tok/s=%.1f max_bn2=%.4f domains=%s" %
                  (arm, seed, tr["params"], tr["tokens"], tr["tok_s"],
                   ev["max_bn2"], {k: round(v["bpc"], 4) for k, v in ev["domains"].items()}),
                  flush=True)
    domains = sorted(rows[0]["eval"]["domains"].keys())
    report = {"schema": "wubu.nest_boundary_ab/1", "rows": rows, "paired": {}}
    for d in domains:
        deltas = []
        for seed in seeds:
            c = next(r for r in rows if r["seed"] == seed and r["arm"] == "control")
            a = next(r for r in rows if r["seed"] == seed and r["arm"] == "learned")
            deltas.append(a["eval"]["domains"][d]["bpc"] - c["eval"]["domains"][d]["bpc"])
        mean, lo, hi = mean_ci95(deltas)
        report["paired"][d] = {"mean": mean, "ci95": [lo, hi], "deltas": deltas}
    all_deltas = []
    for seed in seeds:
        c = next(r for r in rows if r["seed"] == seed and r["arm"] == "control")
        a = next(r for r in rows if r["seed"] == seed and r["arm"] == "learned")
        all_deltas.append(a["eval"]["val_bpc"] - c["eval"]["val_bpc"])
    mean, lo, hi = mean_ci95(all_deltas)
    report["pooled_val_bpc"] = {"mean": mean, "ci95": [lo, hi], "deltas": all_deltas}
    print(json.dumps({"paired": report["paired"], "pooled": report["pooled_val_bpc"]}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
