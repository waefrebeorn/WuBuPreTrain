#!/usr/bin/env python3
"""Matched-token A/B for curvature-aware Poincare RMSNorm and Riemannian RoPE.

Three arms share one initialization seed, data, tokens and parameter count:

  baseline        Euclidean RMSNorm + Euclidean RoPE
  hyp_norm        --hyp-rmsnorm            (curvature-aware Poincare RMSNorm)
  hyp_norm_rope   --hyp-rmsnorm --hyp-rope (plus per-head Riemannian RoPE)

For every (arm, seed) it trains at least --tokens tokens, evaluates held-out
BPC (overall + each --domain), and records `wubu_efficiency_pareto.py measure`
metrics.  Compare the produced records with `wubu_efficiency_pareto.py
compare`.

The harness fails closed: a failed training run, a missing checkpoint, an
unmatched token count (`tokens != tokens_per_seed`), a failed evaluation or a
missing domain makes the whole comparison ineligible (`"eligible": false`) and
the script exits nonzero instead of reporting an unmatched comparison.

Runs the real `wubu_fast` trainer (CUDA when available, CPU otherwise).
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

ARMS = {
    "baseline": [],
    "hyp_norm": ["--hyp-rmsnorm"],
    "hyp_norm_rope": ["--hyp-rmsnorm", "--hyp-rope"],
}

DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)")
OVERALL_RE = re.compile(r"OVERALL val .*BPC=([0-9.]+).*max_bn2=([0-9.]+)")
DOMAIN_RE = re.compile(r"domain\s+(\S+)\s+\((\d+) tok\):.*BPC=([0-9.]+)")
BATCH_RE = re.compile(r"batch=(\d+)")
EVAL_RE = re.compile(r"\bBPC=([0-9.]+)")


def run(cmd: list[str], log: Path, timeout: int) -> int:
    with open(log, "w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
    return proc.returncode


def parse_eval(text: str) -> dict:
    overall = OVERALL_RE.search(text)
    out = {
        "val_bpc": float(overall.group(1)) if overall else None,
        "max_bn2": float(overall.group(2)) if overall else None,
        "domains": {},
    }
    for match in DOMAIN_RE.finditer(text):
        out["domains"][match.group(1)] = float(match.group(3))
    return out


def validate_record(rec: dict, tokens_per_seed: int, domains: list, pareto: bool) -> list:
    """Fail-closed check for one (arm, seed) cell.

    A record is only admissible when training succeeded, produced a checkpoint,
    consumed exactly `tokens_per_seed` tokens, and evaluated every requested
    held-out domain.  Anything else makes the whole comparison unmatched.
    """
    problems = []
    if rec.get("train_rc") != 0:
        problems.append("train_rc=%r" % (rec.get("train_rc"),))
    if not rec.get("checkpoint"):
        problems.append("checkpoint missing")
    if rec.get("tokens") != tokens_per_seed:
        problems.append("tokens=%r != %d" % (rec.get("tokens"), tokens_per_seed))
    if rec.get("eval_rc") != 0:
        problems.append("eval_rc=%r" % (rec.get("eval_rc"),))
    if rec.get("val_bpc") is None:
        problems.append("val_bpc missing")
    missing_domains = [name for name, _ in domains
                       if rec.get("domains", {}).get(name) is None]
    if missing_domains:
        problems.append("missing domains: %s" % ",".join(missing_domains))
    if pareto and rec.get("pareto_rc") != 0:
        problems.append("pareto_rc=%r" % (rec.get("pareto_rc"),))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--domain", action="append", default=[],
                    help="name=path held-out domain (repeatable)")
    ap.add_argument("--scale", default="base")
    ap.add_argument("--steps", type=int, default=0,
                    help="override steps (otherwise derived from --tokens)")
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--gpu-backend", default="cuda")
    ap.add_argument("--gpu-device", default="0")
    ap.add_argument("--outdir", default="checkpoints/hyp_geom_ab")
    ap.add_argument("--bin", default="./wubu_fast")
    ap.add_argument("--out", default="checkpoints/hyp_geom_ab/results.json")
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--pareto", action="store_true",
                    help="also run scripts/wubu_efficiency_pareto.py measure")
    ap.add_argument("--arm", action="append", default=[],
                    help="limit to one/more arms (default: all)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    domains = []
    for spec in args.domain:
        name, _, path = spec.partition("=")
        if not name or not path:
            ap.error("--domain expects name=path")
        domains.append((name, path))

    ctx_len = 128 if args.scale == "base" else 64
    if args.scale == "cluster":
        ctx_len = 256
    steps = args.steps if args.steps > 0 else int(math.ceil(args.tokens / (args.batch * ctx_len)))

    selected = set(args.arm) if args.arm else set(ARMS)
    unknown = selected - set(ARMS)
    if unknown:
        ap.error("unknown --arm: %s" % ", ".join(sorted(unknown)))

    results = {"schema": "wubu.hyp_geom_ab/1", "scale": args.scale, "steps": steps,
               "batch": args.batch, "ctx_len": ctx_len,
               "tokens_per_seed": steps * args.batch * ctx_len,
               "seeds": seeds, "arms": {}}
    out_path = Path(args.out)
    if out_path.exists() and args.arm:
        try:
            prev = json.loads(out_path.read_text())
            if prev.get("schema") == results["schema"]:
                results["arms"] = prev.get("arms", {})
        except Exception as exc:
            results["resume_error"] = "%s: %s" % (type(exc).__name__, exc)

    for arm, flags in ARMS.items():
        if arm not in selected:
            continue
        results["arms"].setdefault(arm, {})
        for seed in seeds:
            tag = f"{arm}.s{seed}"
            ckpt = outdir / f"{tag}.wubu"
            train_log = outdir / f"{tag}.train.log"
            eval_log = outdir / f"{tag}.eval.log"
            cmd = [args.bin, "--train", args.train, "--val", args.val,
                   "--scale", args.scale, "--steps", str(steps),
                   "--batch", str(args.batch), "--workers", str(args.workers),
                   "--seed", str(seed), "--gpu-backend", args.gpu_backend,
                   "--gpu-device", str(args.gpu_device), "--save", str(ckpt)]
            cmd += list(flags)
            t0 = time.time()
            rc = run(cmd, train_log, args.timeout)
            train_text = train_log.read_text(errors="replace") if train_log.exists() else ""
            done = DONE_RE.search(train_text)
            rec = {
                "train_rc": rc,
                "train_wall_s": round(time.time() - t0, 2),
                "tokens": int(done.group(2)) if done else None,
                "tok_per_s": float(done.group(4)) if done else None,
                "checkpoint": str(ckpt) if ckpt.exists() else None,
            }
            if rc == 0 and ckpt.exists():
                eval_cmd = [args.bin, "--eval", str(ckpt), "--val", args.val]
                if domains:
                    eval_cmd += ["--val-domains",
                                 ",".join(f"{n}:{p}" for n, p in domains)]
                erc = run(eval_cmd, eval_log, args.timeout)
                eval_text = eval_log.read_text(errors="replace") if eval_log.exists() else ""
                rec["eval_rc"] = erc
                rec.update(parse_eval(eval_text))
                if args.pareto:
                    pareto_json = outdir / f"{tag}.pareto.json"
                    pcmd = [sys.executable, "scripts/wubu_efficiency_pareto.py", "measure",
                            "--checkpoint", str(ckpt), "--bin", args.bin,
                            "--val", args.val, "--seed", "42",
                            "--tokens", "64", "--prefill-tokens", "64",
                            "--warmups", "2", "--trials", "5",
                            "--label", arm, "--out", str(pareto_json)]
                    rec["pareto_rc"] = run(pcmd, outdir / f"{tag}.pareto.log", 600)
                    if pareto_json.exists():
                        rec["pareto"] = json.loads(pareto_json.read_text())
            results["arms"][arm][str(seed)] = rec
            print(json.dumps({"arm": arm, "seed": seed, **{k: rec.get(k) for k in
                              ("train_rc", "tokens", "val_bpc", "domains", "max_bn2")}}),
                  flush=True)

    # Fail closed: every requested (arm, seed) cell must be a real matched-token
    # run with a completed evaluation.  Incomplete or failed cells make the
    # comparison ineligible and force a nonzero exit.
    failures = []
    for arm in ARMS:
        if arm not in selected:
            continue
        for seed in seeds:
            rec = results["arms"].get(arm, {}).get(str(seed))
            if rec is None:
                failures.append({"arm": arm, "seed": seed, "problems": ["missing record"]})
                continue
            problems = validate_record(rec, results["tokens_per_seed"], domains, args.pareto)
            if problems:
                failures.append({"arm": arm, "seed": seed, "problems": problems})

    results["eligible"] = not failures
    results["failures"] = failures
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out_path}")
    if failures:
        for item in failures:
            print("INELIGIBLE %s seed %s: %s" % (item["arm"], item["seed"],
                                                 "; ".join(item["problems"])),
                  file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
