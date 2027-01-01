#!/usr/bin/env python3
"""Matched-token GPU A/B for the wired static E/H product head split.

Trains a baseline arm (``product_head_split = 0``) and an arm
(``--product-head-split K``: heads 0..K-1 flat Euclidean, K..H-1 Poincare)
from the *same* warm-start checkpoint with identical architecture, seed,
steps, batch and data, then scores both on every held-out domain and runs
``scripts/wubu_efficiency_pareto.py measure`` for the efficiency ledger.

The paired delta is ``arm - baseline`` (negative means the arm is better).
Win gate: mean paired held-out BPC delta <= -0.010 with the 95% paired CI
upper bound < 0, no domain regression worse than +0.010 BPC, finite
max_bn2 < 0.95, and a Pareto win at matched tokens/params/seeds.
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

PARETO_TOOL = REPO_ROOT / "scripts" / "wubu_efficiency_pareto.py"

_TRAIN_RE = re.compile(
    r"\[WuBu GPU TRAIN\] backend=(\S+) on_device=(\S+) steps=(\d+) tokens=(\d+) "
    r"tok/s=([0-9.]+) loss=([0-9.eE+-]+) val_bpc=([0-9.eE+-]+)")
_OVERALL_RE = re.compile(
    r"OVERALL val\s*\((\d+) tok\):\s*loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)"
    r"\s+PPL=([0-9.eE+-]+)\s+max_bn2=([0-9.eE+-]+)")


def _run(cmd, timeout=7200):
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc, time.time() - started


def _mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def _ci95_halfwidth(deltas):
    """Two-sided 95% CI half-width for the mean of paired deltas."""
    n = len(deltas)
    if n < 2:
        return float("nan")
    sd = statistics.stdev(deltas)
    # t_{0.975, df=n-1}
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n - 1)
    if t is None:
        t = 1.96
    return t * sd / math.sqrt(n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="warm-start checkpoint")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--domain", action="append", required=True,
                    help="name=path (repeatable); held-out per-domain validation")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--steps", type=int, default=977,
                    help="steps so steps*batch*128 covers >=2,000,000 tokens")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.0008)
    ap.add_argument("--split", type=int, default=8,
                    help="K Euclidean heads (arm); heads K..H-1 stay Poincare")
    ap.add_argument("--gpu-backend", default="cuda", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--gpu-device", type=int, default=0)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--skip-pareto", action="store_true")
    ap.add_argument("--skip-train", action="store_true",
                    help="score existing checkpoints in --out-dir")
    args = ap.parse_args(argv)

    binary = REPO_ROOT / "wubu_fast"
    if not binary.is_file():
        print(f"missing binary {binary}; run make wubu-fast", file=sys.stderr)
        return 1
    domains: list[tuple[str, str]] = []
    for spec in args.domain:
        name, _, path = spec.partition("=")
        if not name or not path:
            print(f"bad --domain {spec!r}; expected name=path", file=sys.stderr)
            return 2
        domains.append((name, path))
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="product_head_split_ab_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    union_path = out_dir / "union_val.txt"
    pieces = []
    for _, path in domains:
        data = Path(path).read_bytes()
        pieces.append(data if data.endswith(b"\n") else data + b"\n")
    union_path.write_bytes(b"".join(pieces))
    val_domains = ",".join(f"{name}:{path}" for name, path in domains)

    log_path = Path(args.log) if args.log else out_dir / "ab.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    tokens_per_run = args.steps * args.batch * 128
    log(f"# product-head-split A/B ckpt={args.checkpoint}")
    log(f"# seeds={seeds} steps={args.steps} batch={args.batch} "
        f"tokens/run={tokens_per_run} lr={args.lr:g} split={args.split} "
        f"gpu={args.gpu_backend}:{args.gpu_device}")
    log(f"# domains={val_domains}")

    arms = [("baseline", 0), ("split", args.split)]
    results: dict[tuple[int, str], dict] = {}
    pareto_records: dict[tuple[int, str], dict] = {}

    for seed in seeds:
        for arm, k in arms:
            key = (seed, arm)
            ckpt = out_dir / f"{arm}_seed{seed}.wubu"
            cmd = [
                str(binary), "--train", args.train_file,
                "--resume", args.checkpoint, "--save", str(ckpt),
                "--steps", str(args.steps), "--batch", str(args.batch),
                "--workers", str(args.workers), "--lr", f"{args.lr:g}",
                "--seed", str(seed),
                "--gpu-backend", args.gpu_backend,
                "--gpu-device", str(args.gpu_device),
                "--schedule", "wsd", "--wsd-decay-frac", "0",
            ]
            if k > 0:
                cmd += ["--product-head-split", str(k)]
            else:
                # `--product-head-split 0` must be explicit: the all-on resume
                # path otherwise inherits a checkpoint-stored non-zero split.
                cmd += ["--product-head-split", "0"]
            ok = True
            if not args.skip_train:
                proc, elapsed = _run(cmd)
                out = proc.stdout + proc.stderr
                m = _TRAIN_RE.search(out)
                if proc.returncode != 0 or not ckpt.is_file() or not m:
                    log(f"RUN seed={seed} arm={arm} rc={proc.returncode} "
                        f"time={elapsed:.1f}s FAILED")
                    log("\n".join(out.splitlines()[-8:]))
                    log(proc.stderr[-800:])
                    continue
                results[key] = {
                    "backend": m.group(1), "on_device": m.group(2),
                    "steps": int(m.group(3)), "tokens": int(m.group(4)),
                    "tok_s": float(m.group(5)), "loss": float(m.group(6)),
                    "train_val_bpc": float(m.group(7)), "time_s": elapsed,
                }
            if not ckpt.is_file():
                log(f"RUN seed={seed} arm={arm} missing {ckpt}")
                continue
            ev_cmd = [str(binary), "--eval", str(ckpt),
                      "--val", str(union_path), "--val-domains", val_domains]
            ev, ev_elapsed = _run(ev_cmd)
            scored = hive.parse_eval_output(ev.stdout + ev.stderr)
            om = _OVERALL_RE.search(ev.stdout + ev.stderr)
            if scored.get("bpc") is None or not om:
                log(f"EVAL seed={seed} arm={arm} rc={ev.returncode} FAILED")
                log((ev.stdout + ev.stderr)[-800:])
                continue
            row = results.setdefault(key, {})
            row.update({
                "overall_bpc": float(om.group(3)),
                "max_bn2": float(om.group(5)),
                "eval_time_s": ev_elapsed,
                "domains": {n: float(v["bpc"]) for n, v in scored["domains"].items()},
            })
            per = " ".join(f"{n}={row['domains'].get(n, float('nan')):.4f}"
                           for n, _ in domains)
            log(f"RUN seed={seed} arm={arm} tokens={row.get('tokens', 0)} "
                f"overall={row['overall_bpc']:.4f} max_bn2={row['max_bn2']:.5f} {per}")

            if not args.skip_pareto:
                rec_path = out_dir / f"pareto_{arm}_seed{seed}.json"
                pcmd = [
                    sys.executable, str(PARETO_TOOL), "measure",
                    "--checkpoint", str(ckpt), "--bin", str(binary),
                    "--val", str(union_path), "--out", str(rec_path),
                    "--label", f"{arm}_seed{seed}",
                ]
                pp, p_el = _run(pcmd, timeout=3600)
                if pp.returncode == 0 and rec_path.is_file():
                    pareto_records[key] = json.loads(rec_path.read_text())
                else:
                    log(f"PARETO seed={seed} arm={arm} FAILED rc={pp.returncode}")
                    log((pp.stdout + pp.stderr)[-600:])

    log("\n# per-domain BPC (mean across seeds; never pooled)")
    for n, _ in domains:
        base = [results[(s, "baseline")]["domains"][n] for s in seeds
                if (s, "baseline") in results and n in results[(s, "baseline")].get("domains", {})]
        armv = [results[(s, "split")]["domains"][n] for s in seeds
                if (s, "split") in results and n in results[(s, "split")].get("domains", {})]
        log(f"DOMAIN {n} baseline={_mean(base):.4f} arm={_mean(armv):.4f} "
            f"delta={_mean(armv) - _mean(base):+.4f}")

    common = [s for s in seeds
              if (s, "baseline") in results and (s, "split") in results]
    summary = {"seeds": seeds, "tokens_per_run": tokens_per_run,
               "split": args.split, "n_paired": len(common)}
    if common:
        overall_deltas = [results[(s, "split")]["overall_bpc"] -
                          results[(s, "baseline")]["overall_bpc"] for s in common]
        mean_delta = _mean(overall_deltas)
        hw = _ci95_halfwidth(overall_deltas)
        domain_deltas = {}
        worst_domain = None
        for n, _ in domains:
            dd = [results[(s, "split")]["domains"][n] -
                  results[(s, "baseline")]["domains"][n]
                  for s in common
                  if n in results[(s, "split")].get("domains", {})
                  and n in results[(s, "baseline")].get("domains", {})]
            domain_deltas[n] = _mean(dd)
            if worst_domain is None or _mean(dd) > worst_domain[1]:
                worst_domain = (n, _mean(dd))
        max_bn2_split = max(results[(s, "split")]["max_bn2"] for s in common)
        max_bn2_base = max(results[(s, "baseline")]["max_bn2"] for s in common)
        summary.update({
            "overall_deltas": overall_deltas,
            "mean_delta": mean_delta,
            "ci95_halfwidth": hw,
            "ci95_upper": mean_delta + hw,
            "domain_deltas": domain_deltas,
            "worst_domain": worst_domain,
            "max_bn2_split": max_bn2_split,
            "max_bn2_baseline": max_bn2_base,
        })
        log(f"\nPAIRED n={len(common)} mean_delta={mean_delta:+.4f} "
            f"ci95=[{mean_delta - hw:+.4f},{mean_delta + hw:+.4f}]")
        log(f"MAX_BN2 baseline={max_bn2_base:.5f} split={max_bn2_split:.5f}")
        gate = {
            "mean_delta_ok": mean_delta <= -0.010,
            "ci95_upper_below_zero": (mean_delta + hw) < 0.0,
            "no_domain_regress_gt_0p010": worst_domain is not None and worst_domain[1] <= 0.010,
            "max_bn2_lt_0p95": math.isfinite(max_bn2_split) and max_bn2_split < 0.95,
        }
        summary["gate"] = gate
        log("GATE " + " ".join(f"{k}={int(v)}" for k, v in gate.items()))

    if pareto_records and common:
        log("\n# pareto compare (arm vs baseline, matched tokens/params/seed)")
        compare_cmd = [sys.executable, str(PARETO_TOOL), "compare"]
        for s in common:
            compare_cmd.append(str(out_dir / f"pareto_baseline_seed{s}.json"))
            compare_cmd.append(str(out_dir / f"pareto_split_seed{s}.json"))
        cp, _ = _run(compare_cmd, timeout=600)
        log(cp.stdout.strip())
        # per-seed pairwise dominance
        pareto_wins = []
        for s in common:
            b = pareto_records.get((s, "baseline"))
            a = pareto_records.get((s, "split"))
            if b is None or a is None:
                continue
            pb = [sys.executable, str(PARETO_TOOL), "compare",
                  str(out_dir / f"pareto_baseline_seed{s}.json"),
                  str(out_dir / f"pareto_split_seed{s}.json"),
                  "--baseline", f"baseline_seed{s}", "--json"]
            q, _ = _run(pb, timeout=600)
            try:
                rep = json.loads(q.stdout[q.stdout.index("{"):])
                for res in rep.get("results", []):
                    if res.get("label") == f"split_seed{s}":
                        pareto_wins.append(res.get("status"))
            except Exception as exc:
                pareto_wins.append(f"error:{type(exc).__name__}")
        summary["pareto_status"] = pareto_wins
        log(f"PARETO_STATUS {pareto_wins}")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    log(f"\n# summary written to {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
