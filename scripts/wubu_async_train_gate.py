#!/usr/bin/env python3
"""Gate: measured sync-vs-async training loss delta on a tiny deterministic model.

Async mode implements a constant one-step gradient delay (PipeDream-2BW style,
arXiv:2606.30634): workers compute the next gradient on a weight snapshot while
the optimizer applies the previous gradient, keeping wubu_hclip_tangent in the
optimizer path. Conformal tangent clipping bounds the update so the oracle
complexity does not depend on maximum delay (Erickson & Johansson, ICML 2026,
PMLR 306:28166-28186).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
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
                 common: list[str], async_mode: bool, timeout: float) -> tuple[float, bool]:
    cmd = [str(binary), "--train", str(train), "--val", str(val),
           "--save", str(ckpt), *common]
    if async_mode:
        cmd.append("--async-step")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError(f"command failed (rc={proc.returncode}): {' '.join(cmd)}")
    match = re.search(r"final_train=([-+0-9.eE]+)", proc.stdout)
    if not match:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError("final_train metric not found in output")
    loss = float(match.group(1))
    if not math.isfinite(loss):
        raise RuntimeError(f"non-finite final_train loss: {loss}")
    return loss, ("[WuBu ASYNC]" in proc.stdout)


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
            sync_loss, sync_banner = run_training(
                binary, train, val, tmp / "sync.wubu", common, False, args.timeout)
            async_loss, async_banner = run_training(
                binary, train, val, tmp / "async.wubu", common, True, args.timeout)
        except Exception as exc:
            print(json.dumps({"passed": False, "error": str(exc)}))
            return 2

    delta = async_loss - sync_loss
    abs_delta = abs(delta)
    checks = {
        "sync_banner_absent": not sync_banner,
        "async_banner_present": async_banner,
        "finite_losses": math.isfinite(sync_loss) and math.isfinite(async_loss),
        "within_tolerance": abs_delta <= args.tol,
    }
    passed = all(checks.values())
    result = {
        "passed": passed,
        "sync_loss": round(sync_loss, 6),
        "async_loss": round(async_loss, 6),
        "delta": round(delta, 6),
        "abs_delta": round(abs_delta, 6),
        "tolerance": args.tol,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "workers": args.workers,
        "seed": args.seed,
        "checks": checks,
        "references": [REF_ARXIV, REF_ICML],
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
