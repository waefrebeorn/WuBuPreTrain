#!/usr/bin/env python3
"""Matched-token continual-LR sweep from a shared checkout.

Mirrors the hive default training protocol (same checkpoint, steps, batch,
workers, seed, --physics-scale grow and --schedule wsd --wsd-decay-frac 0)
while changing only --lr, then scores every candidate on the same held-out
per-domain validation sets. The raw log is written as the sweep runs.

Example:
  python3 scripts/wubu_hive_lr_sweep.py \
      --checkpoint /home/box/wubu_swarm_ctl/live/hermes/mine.wubu \
      --train-file /home/box/wubu_swarm_ctl/live/hermes/wubu_train.txt \
      --domain wubu=/home/box/wubu_swarm_ctl/live/pub/wubu_val.txt \
      --domain fineweb=/home/box/wubu_swarm_ctl/live/pub/val_fineweb_edu.txt \
      --domain hermes=/home/box/wubu_swarm_ctl/live/hermes/wubu_val.txt \
      --log docs/hive_lr_sweep_results.log
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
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


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def _paired_t(deltas: list[float]) -> float:
    if len(deltas) < 2:
        return float("nan")
    spread = statistics.stdev(deltas)
    if spread == 0:
        return float("inf") if _mean(deltas) > 0 else (float("-inf") if _mean(deltas) < 0 else 0.0)
    return _mean(deltas) / (spread / math.sqrt(len(deltas)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--domain", action="append", required=True,
                    help="name=path (repeatable); held-out per-domain validation")
    ap.add_argument("--lrs", default="0.0001,0.0008")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--physics-scale", default="grow",
                    choices=("off", "auto", "grow", "shrink"))
    ap.add_argument("--gpu-backend", default="cpu",
                    choices=("auto", "cpu", "cuda", "rocm"))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--log", default="")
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
    lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="hive_lr_sweep_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    union_path = out_dir / "union_val.txt"
    union_pieces = []
    for _, path in domains:
        data = Path(path).read_bytes()
        union_pieces.append(data if data.endswith(b"\n") else data + b"\n")
    union_path.write_bytes(b"".join(union_pieces))
    val_domains = ",".join(f"{name}:{path}" for name, path in domains)

    log_path = Path(args.log) if args.log else out_dir / "sweep.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(f"# matched LR sweep: ckpt={args.checkpoint} train={args.train_file}")
    log(f"# steps={args.steps} batch={args.batch} workers={args.workers} "
        f"tokens/run={args.steps * args.batch * 128} physics-scale={args.physics_scale} "
        f"gpu-backend={args.gpu_backend} lrs={lrs} seeds={seeds}")
    log(f"# domains={val_domains}")

    results: dict[tuple[float, int], dict[str, float]] = {}
    # Resume from an existing log so an interrupted sweep does not retrain
    # completed (lr, seed) cells.
    if log_path.is_file():
        pattern = re.compile(r"^RUN lr=(\S+) seed=(\d+) rc=0 .*?overall=([0-9.]+)(.*)$")
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.match(line)
            if not match:
                continue
            lr_val, seed_val, overall, rest = match.groups()
            if float(lr_val) not in lrs or int(seed_val) not in seeds:
                continue
            row = {"overall": float(overall)}
            for name, _ in domains:
                needle = re.search(rf"\b{re.escape(name)}=([0-9.]+)", rest)
                if needle:
                    row[name] = float(needle.group(1))
            results[(float(lr_val), int(seed_val))] = row

    for lr in lrs:
        for seed in seeds:
            if (lr, seed) in results:
                log(f"SKIP lr={lr:g} seed={seed} (already in log: "
                    f"overall={results[(lr, seed)]['overall']:.4f})")
                continue
            out_ckpt = out_dir / f"lr{lr:g}_seed{seed}.wubu"
            cmd = [
                str(binary), "--train", args.train_file,
                "--resume", args.checkpoint, "--save", str(out_ckpt),
                "--steps", str(args.steps), "--batch", str(args.batch),
                "--workers", str(args.workers), "--lr", f"{lr:g}",
                "--gpu-backend", args.gpu_backend,
                "--physics-scale", args.physics_scale,
                "--schedule", "wsd", "--wsd-decay-frac", "0",
                "--seed", str(seed),
            ]
            started = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
            elapsed = time.time() - started
            train_tail = "\n".join(proc.stdout.splitlines()[-6:])
            if proc.returncode != 0 or not out_ckpt.is_file():
                log(f"RUN lr={lr:g} seed={seed} rc={proc.returncode} "
                    f"time={elapsed:.1f}s FAILED")
                log(train_tail)
                log(proc.stderr[-800:])
                continue
            eval_cmd = [
                str(binary), "--eval", str(out_ckpt), "--val", str(union_path),
                "--val-domains", val_domains,
            ]
            ev = subprocess.run(eval_cmd, capture_output=True, text=True, timeout=7200)
            scored = hive.parse_eval_output(ev.stdout + ev.stderr)
            if scored.get("bpc") is None:
                log(f"RUN lr={lr:g} seed={seed} eval failed rc={ev.returncode}")
                log((ev.stdout + ev.stderr)[-800:])
                continue
            row = {"overall": float(scored["bpc"])}
            for name, _ in domains:
                det = scored.get("domains", {}).get(name)
                if det and det.get("bpc") is not None:
                    row[name] = float(det["bpc"])
            results[(lr, seed)] = row
            per = " ".join(f"{name}={row.get(name, float('nan')):.4f}"
                           for name, _ in domains)
            log(f"RUN lr={lr:g} seed={seed} rc=0 time={elapsed:.1f}s "
                f"overall={row['overall']:.4f} {per}")
            log(train_tail)

    base_lr = lrs[-1]  # higher LR is the baseline
    cand_lr = lrs[0]   # lower LR is the candidate
    log("\n# summary (mean across seeds; delta = baseline - candidate, >0 means candidate better)")
    for lr in lrs:
        rows = [results[(lr, s)] for s in seeds if (lr, s) in results]
        if not rows:
            continue
        overall = _mean([r["overall"] for r in rows])
        per = " ".join(f"{name}={_mean([r[name] for r in rows if name in r]):.4f}"
                       for name, _ in domains)
        log(f"MEAN lr={lr:g} n={len(rows)} overall={overall:.4f} {per}")

    common_seeds = [s for s in seeds
                    if (cand_lr, s) in results and (base_lr, s) in results]
    if common_seeds:
        deltas = [results[(base_lr, s)]["overall"] - results[(cand_lr, s)]["overall"]
                  for s in common_seeds]
        log(f"PAIRED n={len(common_seeds)} delta_overall={_mean(deltas):+.4f} "
            f"t={_paired_t(deltas):.2f} seeds_improved="
            f"{sum(d > 0 for d in deltas)}/{len(deltas)}")
        for name, _ in domains:
            dd = [results[(base_lr, s)][name] - results[(cand_lr, s)][name]
                  for s in common_seeds
                  if name in results[(base_lr, s)] and name in results[(cand_lr, s)]]
            if dd:
                log(f"PAIRED domain={name} delta={_mean(dd):+.4f} "
                    f"t={_paired_t(dd):.2f} seeds_improved={sum(d > 0 for d in dd)}/{len(dd)}")
    log(f"# out_dir={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
