#!/usr/bin/env python3
"""Gate: same-seed sync vs async vs async+Error-Feedback training comparison.

Async mode implements a bounded delayed gradient pipeline (PipeDream-2BW style,
arXiv:2606.30634): workers compute the next gradient on a weight snapshot while
the optimizer applies a previous gradient. Arm 8 staleness controls are on the
live training path: max_staleness drops stale gradients, stale_decay downweights
stale step sizes by age, async_grad_clip clips gradients under delay, and
async_ef applies the paper's optimizer-agnostic update correction
(p <- p_before - 2 u_t + u_{t-1}) for both Muon and AdamW.

The gate reports the same-seed final-train and held-out BPC deltas plus measured
end-to-end wall-clock speedup for sync vs async vs async+EF, and verifies that a
deeper pipeline drops gradients older than its staleness budget.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "wubu_fast"
REF_ARXIV = "arXiv:2606.30634"
REF_ICML = "ICML 2026 PMLR 306:28166-28186"


def make_tiny_corpus(directory: Path, size: int) -> tuple[Path, Path]:
    src = ROOT / "data" / "wubu_train.txt"
    if src.is_file():
        chunk = src.read_bytes()[:size]
    else:
        chunk = (b"WuBu bounded asynchronous training gate. " * ((size // 42) + 1))[:size]
    if len(chunk) < 4096:
        chunk = (chunk + b"\n" + chunk)[:4096]
    train = directory / "train.txt"
    val = directory / "val.txt"
    train.write_bytes(chunk)
    val.write_bytes(chunk[: max(512, len(chunk) // 4)])
    return train, val


def run_training(binary: Path, train: Path, val: Path, ckpt: Path,
                 common: list[str], extra: list[str], timeout: float) -> dict:
    cmd = [str(binary), "--train", str(train), "--val", str(val),
           "--save", str(ckpt), *common, *extra]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError(f"command failed (rc={proc.returncode}): {' '.join(cmd)}")
    loss_match = re.search(r"final_train=([-+0-9.eE]+)", proc.stdout)
    if not loss_match:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError("final_train metric not found in output")
    loss = float(loss_match.group(1))
    if not math.isfinite(loss):
        raise RuntimeError(f"non-finite final_train loss: {loss}")
    bpc_match = re.search(r"final_val=[-+0-9.eE]+ \(([-+0-9.eE]+) BPC", proc.stdout)
    bpc = float(bpc_match.group(1)) if bpc_match else float("nan")
    if not math.isfinite(bpc):
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError("final_val BPC metric not found in output")
    dropped_match = re.search(r"\[WuBu ASYNC\] steps_applied=(\d+) stale_dropped=(\d+)", proc.stdout)
    steps_applied = int(dropped_match.group(1)) if dropped_match else 0
    stale_dropped = int(dropped_match.group(2)) if dropped_match else 0
    tok_match = re.search(r"time=([0-9.]+)s \(([0-9.]+) tok/s\)", proc.stdout)
    return {
        "final_train": loss,
        "final_val_bpc": bpc,
        "async_banner": ("[WuBu ASYNC]" in proc.stdout),
        "steps_applied": steps_applied,
        "stale_dropped": stale_dropped,
        "elapsed_sec": round(elapsed, 6),
        "report_time_sec": float(tok_match.group(1)) if tok_match else float("nan"),
        "tok_per_sec": float(tok_match.group(2)) if tok_match else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(DEFAULT_BIN))
    ap.add_argument("--tol", type=float, default=0.35,
                    help="maximum allowed |async - sync| final_train delta")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    if not binary.is_file():
        print(json.dumps({"passed": False, "error": f"missing binary {binary}"}))
        return 2

    common = [
        "--d-model", "32", "--n-layers", "2", "--n-heads", "2",
        "--ctx-len", "32", "--ff", "64",
        "--steps", str(args.steps), "--batch", str(args.batch),
        "--grad-accum", str(args.grad_accum), "--workers", str(args.workers),
        "--seed", str(args.seed), "--eval-every", str(max(1, args.steps)),
    ]

    with tempfile.TemporaryDirectory(prefix="wubu_async_gate_") as td:
        tmp = Path(td)
        train, val = make_tiny_corpus(tmp, 20000)
        try:
            sync = run_training(binary, train, val, tmp / "sync.wubu", common,
                                [], args.timeout)
            async_run = run_training(binary, train, val, tmp / "async.wubu", common,
                                     ["--async-step"], args.timeout)
            async_ef = run_training(binary, train, val, tmp / "async_ef.wubu", common,
                                    ["--async-step", "--async-ef"], args.timeout)
            stale_run = None
            if args.steps >= 4:
                stale_run = run_training(
                    binary, train, val, tmp / "stale.wubu", common,
                    ["--async-step", "--async-delay", "2",
                     "--async-max-staleness", "1"], args.timeout)
        except Exception as exc:
            print(json.dumps({"passed": False, "error": str(exc)}))
            return 2

    sync_loss = sync["final_train"]
    async_loss = async_run["final_train"]
    ef_loss = async_ef["final_train"]
    delta = async_loss - sync_loss
    abs_delta = abs(delta)
    bpc_delta = async_run["final_val_bpc"] - sync["final_val_bpc"]
    ef_bpc_delta = async_ef["final_val_bpc"] - sync["final_val_bpc"]
    sync_tps = sync["tok_per_sec"]
    speedup_async = (async_run["tok_per_sec"] / sync_tps if sync_tps > 0 else 0.0)
    speedup_ef = (async_ef["tok_per_sec"] / sync_tps if sync_tps > 0 else 0.0)
    wall_speedup_async = (sync["elapsed_sec"] / async_run["elapsed_sec"]
                          if async_run["elapsed_sec"] > 0 else 0.0)
    checks = {
        "sync_banner_absent": not sync["async_banner"],
        "async_banner_present": async_run["async_banner"],
        "async_ef_banner_present": async_ef["async_banner"],
        "finite_losses": all(math.isfinite(v) for v in
                             (sync_loss, async_loss, ef_loss)),
        "within_tolerance": abs_delta <= args.tol,
    }
    if stale_run is not None:
        checks["staleness_discard_active"] = stale_run["stale_dropped"] >= 1
    passed = all(checks.values())
    result = {
        "passed": passed,
        "sync_loss": round(sync_loss, 6),
        "async_loss": round(async_loss, 6),
        "async_ef_loss": round(ef_loss, 6),
        "delta": round(delta, 6),
        "abs_delta": round(abs_delta, 6),
        "sync_bpc": round(sync["final_val_bpc"], 6),
        "async_bpc": round(async_run["final_val_bpc"], 6),
        "async_ef_bpc": round(async_ef["final_val_bpc"], 6),
        "async_bpc_delta": round(bpc_delta, 6),
        "async_ef_bpc_delta": round(ef_bpc_delta, 6),
        "ef_bpc_recovery": round(bpc_delta - ef_bpc_delta, 6),
        "sync_elapsed_sec": sync["elapsed_sec"],
        "async_elapsed_sec": async_run["elapsed_sec"],
        "async_ef_elapsed_sec": async_ef["elapsed_sec"],
        "speedup_async": round(speedup_async, 4),
        "speedup_async_ef": round(speedup_ef, 4),
        "wall_speedup_async": round(wall_speedup_async, 4),
        "sync_tok_per_sec": sync["tok_per_sec"],
        "async_tok_per_sec": async_run["tok_per_sec"],
        "async_ef_tok_per_sec": async_ef["tok_per_sec"],
        "tolerance": args.tol,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "workers": args.workers,
        "seed": args.seed,
        "checks": checks,
        "references": [REF_ARXIV, REF_ICML],
    }
    if stale_run is not None:
        result["stale_delay2_max1_steps_applied"] = stale_run["steps_applied"]
        result["stale_delay2_max1_dropped"] = stale_run["stale_dropped"]
    print(json.dumps(result, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
