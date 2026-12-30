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

ASYNC_BANNER_RE = re.compile(
    r"\[WuBu ASYNC\] bounded delayed gradient pipeline "
    r"\(delay=(\d+) max_staleness=(\d+) stale_decay=([0-9.]+) "
    r"grad_clip=([0-9.]+) ef=(on|off)\)"
)
ASYNC_SUMMARY_RE = re.compile(
    r"\[WuBu ASYNC\] steps_applied=(\d+) stale_dropped=(\d+) ef=(on|off)"
)


def parse_async_banner(stdout: str) -> dict:
    """Parse the runtime async banner/summary so each control is verified."""
    banner = ASYNC_BANNER_RE.search(stdout)
    summary = ASYNC_SUMMARY_RE.search(stdout)
    return {
        "async_banner": banner is not None,
        "async_banner_any": "[WuBu ASYNC]" in stdout,
        "banner_delay": int(banner.group(1)) if banner else None,
        "banner_max_staleness": int(banner.group(2)) if banner else None,
        "banner_stale_decay": float(banner.group(3)) if banner else None,
        "banner_grad_clip": float(banner.group(4)) if banner else None,
        "banner_ef": banner.group(5) if banner else None,
        "steps_applied": int(summary.group(1)) if summary else 0,
        "stale_dropped": int(summary.group(2)) if summary else 0,
        "summary_ef": summary.group(3) if summary else None,
    }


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
    banner = parse_async_banner(proc.stdout)
    return {
        "final_train": loss,
        "final_val_bpc": bpc,
        "async_banner": banner["async_banner_any"],
        "banner_delay": banner["banner_delay"],
        "banner_max_staleness": banner["banner_max_staleness"],
        "banner_stale_decay": banner["banner_stale_decay"],
        "banner_grad_clip": banner["banner_grad_clip"],
        "banner_ef": banner["banner_ef"],
        "summary_ef": banner["summary_ef"],
        "steps_applied": steps_applied,
        "stale_dropped": stale_dropped,
        "elapsed_sec": round(elapsed, 6),
        "report_time_sec": float(tok_match.group(1)) if tok_match else float("nan"),
        "tok_per_sec": float(tok_match.group(2)) if tok_match else float("nan"),
    }


def evaluate(sync: dict, async_run: dict, async_ef: dict,
             stale_run: dict | None, control_run: dict | None,
             decay_run: dict | None, clip_run: dict | None,
             args: argparse.Namespace) -> dict:
    sync_loss = sync["final_train"]
    async_loss = async_run["final_train"]
    ef_loss = async_ef["final_train"]
    delta = async_loss - sync_loss
    abs_delta = abs(delta)
    ef_delta = ef_loss - sync_loss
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
        "async_banner_ef_off": (async_run["banner_ef"] == "off"
                                and async_run["summary_ef"] == "off"),
        "async_ef_banner_on": (async_ef["async_banner"]
                               and async_ef["banner_ef"] == "on"
                               and async_ef["summary_ef"] == "on"),
        "finite_losses": all(math.isfinite(v) for v in
                             (sync_loss, async_loss, ef_loss)),
        "train_within_tolerance": (abs_delta <= args.tol
                                   and abs(ef_delta) <= args.tol),
        "bpc_within_tolerance": (abs(bpc_delta) <= args.tol
                                 and abs(ef_bpc_delta) <= args.tol),
        "ef_bpc_not_worse_than_async": ef_bpc_delta <= bpc_delta + 1e-9,
    }
    if stale_run is not None:
        checks["staleness_discard_active"] = (
            stale_run["stale_dropped"] >= 1
            and stale_run["steps_applied"] >= 1
            and stale_run["stale_dropped"] < stale_run["steps_applied"]
        )
    if decay_run is not None and control_run is not None:
        decay_changed = (decay_run["final_train"] != control_run["final_train"]
                         or decay_run["final_val_bpc"] != control_run["final_val_bpc"])
        checks["stale_decay_active"] = (
            decay_run["banner_stale_decay"] is not None
            and abs(decay_run["banner_stale_decay"] - 0.5) < 1e-6
            and decay_run["steps_applied"] >= 1
            and math.isfinite(decay_run["final_train"])
            and decay_changed
        )
    if clip_run is not None and control_run is not None:
        clip_changed = (clip_run["final_train"] != control_run["final_train"]
                        or clip_run["final_val_bpc"] != control_run["final_val_bpc"])
        checks["grad_clip_active"] = (
            clip_run["banner_grad_clip"] is not None
            and abs(clip_run["banner_grad_clip"] - 0.01) < 1e-6
            and clip_run["steps_applied"] >= 1
            and math.isfinite(clip_run["final_train"])
            and clip_changed
        )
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
    if control_run is not None:
        result["control_delay2_steps_applied"] = control_run["steps_applied"]
        result["control_delay2_dropped"] = control_run["stale_dropped"]
        result["control_delay2_loss"] = round(control_run["final_train"], 6)
        result["control_delay2_bpc"] = round(control_run["final_val_bpc"], 6)
    if decay_run is not None:
        result["stale_decay_loss"] = round(decay_run["final_train"], 6)
        result["stale_decay_bpc"] = round(decay_run["final_val_bpc"], 6)
        result["stale_decay_steps_applied"] = decay_run["steps_applied"]
    if clip_run is not None:
        result["grad_clip_loss"] = round(clip_run["final_train"], 6)
        result["grad_clip_bpc"] = round(clip_run["final_val_bpc"], 6)
        result["grad_clip_steps_applied"] = clip_run["steps_applied"]
    return result


STUB_TEMPLATE = '''#!/usr/bin/env python3
import sys

DEFECT = __DEFECT__


def get(name, default=None):
    if name in sys.argv:
        index = sys.argv.index(name)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return default


async_step = "--async-step" in sys.argv
async_ef = "--async-ef" in sys.argv
delay = int(get("--async-delay", "1"))
max_staleness = int(get("--async-max-staleness", "1"))
decay = float(get("--async-stale-decay", "1.0"))
clip = float(get("--async-grad-clip", "0.0"))

if DEFECT == "ef":
    banner_ef = "off"
else:
    banner_ef = "on" if async_ef else "off"
if DEFECT == "decay":
    decay = 1.0
if DEFECT == "clip":
    clip = 0.0

train = 4.6000
bpc = 6.5000
steps_applied = 0
stale_dropped = 0
tps = 7000.0

if async_step:
    if async_ef:
        train, bpc = 4.7000, 6.6400
    elif decay < 1.0:
        train, bpc = 4.8200, 6.6900
    elif clip > 0.0:
        train, bpc = 4.8400, 6.6950
    else:
        train, bpc = 4.8500, 6.7000
    steps_applied = 4
    if max_staleness == 1:
        steps_applied, stale_dropped = 3, 1
    if DEFECT == "dropall" and max_staleness == 1:
        steps_applied, stale_dropped = 0, 5
    if DEFECT == "bpc" and not async_ef:
        bpc = 7.2000
    print("[WuBu ASYNC] bounded delayed gradient pipeline "
          "(delay=%d max_staleness=%d stale_decay=%.3f grad_clip=%.4f ef=%s)"
          % (delay, max_staleness, decay, clip, banner_ef))
print("  final_train=%.4f | best_val=2.0000 (1.0000 BPC, PPL 2.74) | "
      "final_val=2.0000 (%.4f BPC, PPL 2.74)" % (train, bpc))
if async_step:
    print("[WuBu ASYNC] steps_applied=%d stale_dropped=%d ef=%s"
          % (steps_applied, stale_dropped, banner_ef))
print("time=0.1000s (%.1f tok/s)" % tps)
'''


def run_self_test() -> int:
    script = str(Path(__file__).resolve())
    cases = [
        ("good", 0, None),
        ("ef", 1, "async_ef_banner_on"),
        ("decay", 1, "stale_decay_active"),
        ("clip", 1, "grad_clip_active"),
        ("dropall", 1, "staleness_discard_active"),
        ("bpc", 1, "bpc_within_tolerance"),
    ]
    passed = 0
    with tempfile.TemporaryDirectory(prefix="wubu_async_gate_selftest_") as td:
        for defect, expected_rc, failed_check in cases:
            stub = Path(td) / f"stub_{defect}.py"
            stub.write_text(STUB_TEMPLATE.replace("__DEFECT__", repr(defect)))
            stub.chmod(0o755)
            proc = subprocess.run(
                [sys.executable, script, "--binary", str(stub), "--steps", "5"],
                capture_output=True, text=True, check=False,
            )
            lines = proc.stdout.strip().splitlines()
            ok = (proc.returncode == expected_rc and bool(lines))
            doc = {}
            if ok:
                try:
                    doc = json.loads(lines[-1])
                except json.JSONDecodeError:
                    ok = False
            if ok:
                ok = doc.get("passed") is (expected_rc == 0)
            if ok and failed_check is not None:
                ok = doc.get("checks", {}).get(failed_check) is False
            passed += 1 if ok else 0
            if not ok:
                sys.stderr.write(f"self-test case {defect} failed: rc={proc.returncode} "
                                 f"doc={doc}\n")
    print(f"ASYNC_GATE_SELFTEST pass={passed}/{len(cases)}")
    return 0 if passed == len(cases) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(DEFAULT_BIN))
    ap.add_argument("--tol", type=float, default=0.35,
                    help="maximum allowed |async - sync| final_train/BPC delta")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--self-test", action="store_true",
                    help="planted-failure self-test of the gate checks")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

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
    delayed = ["--async-step", "--async-delay", "2"]
    control_flags = delayed + ["--async-max-staleness", "2"]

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
            control_run = None
            decay_run = None
            clip_run = None
            if args.steps >= 4:
                stale_run = run_training(
                    binary, train, val, tmp / "stale.wubu", common,
                    delayed + ["--async-max-staleness", "1"], args.timeout)
                control_run = run_training(
                    binary, train, val, tmp / "control_d2.wubu", common,
                    control_flags, args.timeout)
                decay_run = run_training(
                    binary, train, val, tmp / "decay.wubu", common,
                    control_flags + ["--async-stale-decay", "0.5"], args.timeout)
                clip_run = run_training(
                    binary, train, val, tmp / "clip.wubu", common,
                    control_flags + ["--async-grad-clip", "0.01"], args.timeout)
        except Exception as exc:
            print(json.dumps({"passed": False, "error": str(exc)}))
            return 2

    result = evaluate(sync, async_run, async_ef, stale_run, control_run,
                      decay_run, clip_run, args)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
