#!/usr/bin/env python3
"""Matched-token GPU A/B for ball attention value aggregation.

The baseline control arms use ``--ball-attn-agg tangent`` (tangent-space
log_0 aggregation); the treatment arm uses ``--ball-attn-agg gyromid`` (the
exact weighted gyromidpoint).  Both arms resume the same checkpoint, seed,
data order, token budget, learning-rate schedule and held-out domains, then
write per-domain BPC and ``wubu_efficiency_pareto.py`` records.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wubu_hive_node as hive  # noqa: E402

PARETO = REPO_ROOT / "scripts" / "wubu_efficiency_pareto.py"
TRAIN_RE = re.compile(
    r"\[WuBu GPU TRAIN\] backend=(\S+) on_device=(\S+) steps=(\d+) tokens=(\d+) "
    r"tok/s=([0-9.]+) loss=([0-9.eE+-]+) val_bpc=([0-9.eE+-]+)")
OVERALL_RE = re.compile(
    r"OVERALL val\s*\((\d+) tok\):\s*loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)"
    r"\s+PPL=([0-9.eE+-]+)\s+max_bn2=([0-9.eE+-]+)")


def run(cmd, timeout=7200):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p, time.time() - t0


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def ci95(deltas):
    n = len(deltas)
    if n < 2:
        return float("nan")
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n - 1, 1.96)
    return t * statistics.stdev(deltas) / math.sqrt(n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="",
                    help="optional warm-start checkpoint (omit for same-seed scratch control)")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--domain", action="append", required=True,
                    help="name=path (repeatable)")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--tangent-control", action="store_true", default=True,
                    help="use tangent aggregation as the matched control (default)")
    ap.add_argument("--steps", type=int, default=977)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.0008)
    ap.add_argument("--gpu-backend", default="cuda", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--gpu-device", type=int, default=0)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--skip-pareto", action="store_true")
    args = ap.parse_args(argv)

    binary = REPO_ROOT / "wubu_fast"
    if not binary.is_file():
        print(f"missing binary {binary}; run make wubu-fast", file=sys.stderr)
        return 1
    domains = []
    for spec in args.domain:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            print(f"bad --domain {spec!r}; expected name=path", file=sys.stderr)
            return 2
        domains.append((name, path))
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="wubu_ball_attn_agg_ab_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    union = out_dir / "union_val.txt"
    union.write_bytes(b"".join(
        (Path(path).read_bytes() + (b"" if Path(path).read_bytes().endswith(b"\n") else b"\n"))
        for _, path in domains))
    val_domains = ",".join(f"{name}:{path}" for name, path in domains)
    log_path = out_dir / "ab.log"

    def log(line):
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    tokens = args.steps * args.batch * 128
    log(f"# ball-attn-agg A/B ckpt={args.checkpoint or 'fresh-same-seed'} "
        f"control=tangent treatment=gyromid "
        f"seeds={seeds} steps={args.steps} tokens/run={tokens} "
        f"gpu={args.gpu_backend}:{args.gpu_device}")
    arms = [("baseline", "tangent"), ("gyromid", "gyromid")]
    results = {}
    pareto = {}
    for seed in seeds:
        for arm, agg in arms:
            ckpt = out_dir / f"{arm}_seed{seed}.wubu"
            cmd = [
                str(binary), "--train", args.train_file,
                "--save", str(ckpt), "--steps", str(args.steps),
                "--batch", str(args.batch), "--workers", str(args.workers),
                "--lr", f"{args.lr:g}", "--seed", str(seed),
                "--gpu-backend", args.gpu_backend, "--gpu-device", str(args.gpu_device),
                "--schedule", "wsd", "--wsd-decay-frac", "0", "--ball-attn-agg", agg,
            ]
            if args.checkpoint:
                cmd += ["--resume", args.checkpoint]
            p, elapsed = run(cmd)
            out = p.stdout + p.stderr
            m = TRAIN_RE.search(out)
            if p.returncode != 0 or not ckpt.is_file() or not m:
                log(f"RUN seed={seed} arm={arm} rc={p.returncode} FAILED")
                log(out[-1200:])
                continue
            ev, ev_elapsed = run([str(binary), "--eval", str(ckpt),
                                  "--val", str(union), "--val-domains", val_domains])
            scored = hive.parse_eval_output(ev.stdout + ev.stderr)
            om = OVERALL_RE.search(ev.stdout + ev.stderr)
            if scored.get("bpc") is None or not om:
                log(f"EVAL seed={seed} arm={arm} rc={ev.returncode} FAILED")
                log((ev.stdout + ev.stderr)[-1200:])
                continue
            row = {
                "tokens": int(m.group(4)), "tok_s": float(m.group(5)),
                "train_time_s": elapsed, "eval_time_s": ev_elapsed,
                "overall_bpc": float(om.group(3)), "max_bn2": float(om.group(5)),
                "domains": {n: float(v["bpc"]) for n, v in scored["domains"].items()},
            }
            results[(seed, arm)] = row
            per = " ".join(f"{n}={row['domains'].get(n, float('nan')):.4f}"
                           for n, _ in domains)
            log(f"RUN seed={seed} arm={arm} tokens={row['tokens']} "
                f"overall={row['overall_bpc']:.4f} max_bn2={row['max_bn2']:.5f} {per}")
            if not args.skip_pareto:
                rec = out_dir / f"pareto_{arm}_seed{seed}.json"
                pp, _ = run([sys.executable, str(PARETO), "measure",
                             "--checkpoint", str(ckpt), "--bin", str(binary),
                             "--val", str(union), "--out", str(rec),
                             "--label", f"{arm}_seed{seed}"], timeout=3600)
                if pp.returncode == 0:
                    pareto[(seed, arm)] = rec
    common = [s for s in seeds if (s, "baseline") in results and (s, "gyromid") in results]
    summary = {"seeds": seeds, "tokens_per_run": tokens, "aggregation": "gyromid_vs_tangent"}
    if common:
        deltas = [results[(s, "gyromid")]["overall_bpc"] - results[(s, "baseline")]["overall_bpc"]
                  for s in common]
        hw = ci95(deltas)
        domain_deltas = {}
        for n, _ in domains:
            ds = [results[(s, "gyromid")]["domains"][n] - results[(s, "baseline")]["domains"][n]
                  for s in common]
            domain_deltas[n] = mean(ds)
        worst = max(domain_deltas.items(), key=lambda kv: kv[1])
        summary.update({
            "overall_deltas": deltas, "mean_delta": mean(deltas),
            "ci95_upper": mean(deltas) + hw, "domain_deltas": domain_deltas,
            "worst_domain": list(worst),
        })
        log(f"PAIRED n={len(common)} mean_delta={mean(deltas):+.4f} "
            f"ci95=[{mean(deltas)-hw:+.4f},{mean(deltas)+hw:+.4f}] "
            f"worst_domain={worst[0]}:{worst[1]:+.4f}")
        summary["gate"] = {
            "mean_delta_ok": mean(deltas) <= -0.010,
            "ci95_upper_below_zero": (mean(deltas) + hw) < 0.0,
            "no_domain_regress_gt_0p010": worst[1] <= 0.010,
        }
        log("GATE " + " ".join(f"{k}={int(v)}" for k, v in summary["gate"].items()))
    if pareto and common:
        statuses = []
        for s in common:
            base = pareto.get((s, "baseline"))
            arm = pareto.get((s, "gyromid"))
            if not base or not arm:
                continue
            cp, _ = run([sys.executable, str(PARETO), "compare", str(base), str(arm),
                         "--baseline", f"baseline_seed{s}", "--json"], timeout=600)
            try:
                report = json.loads(cp.stdout[cp.stdout.index("{"):])
                statuses.extend(r.get("status") for r in report.get("results", []))
            except Exception:
                statuses.append("compare-error")
        summary["pareto_status"] = statuses
        log(f"PARETO_STATUS {statuses}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
