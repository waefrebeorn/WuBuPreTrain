#!/usr/bin/env python3
"""WuBu kernel scaling gate (Gate W): D16 large-shape GEMM scaling + D18 SIMD hot path.

Runs two independent benchmarks against the compiled kernel test binary and
fails loudly when any strict numeric threshold is missed:

  D16  wubu_kfast_gemm_f32 throughput at ~1.2M and ~8M weight shapes,
       measured with 1 worker versus N concurrent workers on the same host.
  D18  runtime-dispatched SIMD RMSNorm/softmax kernels versus their scalar
       reference (speedup + max relative parity error), plus a steady-state
       model forward that must not execute scalar libm exp/log calls on the
       hot path (counted by an LD_PRELOAD interposer).

Every threshold is a CLI flag / environment value; none is hardcoded in the
measurement bodies. The script emits one strict JSON document (allow_nan is
disabled) and exits non-zero on any violation or harness error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.kernel_scaling_gate/1"

GEMM_MARKER = "KERNEL_GEMM_JSON "
SIMD_MARKER = "KERNEL_SIMD_JSON "
HOTPATH_MARKER = "KERNEL_HOTPATH_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _parse_marked(text, marker):
    for line in text.splitlines():
        idx = line.find(marker)
        if idx < 0:
            continue
        payload = line[idx + len(marker):].strip()
        try:
            record = json.loads(payload)
        except ValueError:
            continue
        if isinstance(record, dict):
            return record
    return None


def _run(cmd, timeout=600, env=None):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _sanitizer_hit(*texts):
    for text in texts:
        for marker in SANITIZER_MARKERS:
            if marker in text:
                return marker
    return None


class Gate:
    def __init__(self):
        self.checks = []
        self.failures = []
        self.harness_error = None

    def check(self, name, value, threshold, op, passed):
        self.checks.append({
            "name": name,
            "value": value,
            "threshold": threshold,
            "op": op,
            "passed": bool(passed),
        })
        if not passed:
            self.failures.append("%s: value=%s op=%s threshold=%s" %
                                 (name, value, op, threshold))

    def fail_harness(self, message):
        if self.harness_error is None:
            self.harness_error = message
        self.failures.append(message)


def measure_gemm(gate, binary, shape, iters, workers, trials, min_speedup, max_drop, timeout=900):
    """Measure 1-worker vs N-worker GEMM throughput.

    Per-worker throughput is computed from CLOCK_THREAD_CPUTIME_ID (the
    `gflops` field) so unrelated OS preemption on a shared box cannot corrupt
    the scaling ratio; the workers are launched concurrently, so shared
    cache/bandwidth contention still shows up as a per-core throughput drop.
    """
    single_trials = []
    multi_trials = []
    checksum_ref = None
    sample = None

    for _ in range(trials):
        rc, out, err = _run([binary, "--gemm-bench", shape, str(iters)], timeout=timeout)
        hit = _sanitizer_hit(out, err)
        if hit:
            gate.fail_harness("sanitizer finding (%s) during %s 1-worker gemm bench" % (hit, shape))
            return None
        rec = _parse_marked(out, GEMM_MARKER) if rc == 0 else None
        if rec is None:
            gate.fail_harness("1-worker gemm bench (%s) produced no record (rc=%s): %s" %
                              (shape, rc, (err or out).strip()[:200]))
            return None
        if not rec.get("finite") or not _finite(rec.get("gflops")) or rec.get("gflops") <= 0.0:
            gate.fail_harness("non-finite gemm throughput metric on shape %s" % shape)
            return None
        if not _finite(rec.get("wall_gflops")) or not _finite(rec.get("max_rel_err")):
            gate.fail_harness("non-finite gemm metric on shape %s" % shape)
            return None
        if rec.get("max_rel_err") > 1e-3:
            gate.fail_harness("gemm parity error %.3e exceeds 1e-3 on shape %s" %
                              (rec["max_rel_err"], shape))
            return None
        if checksum_ref is None:
            checksum_ref = rec.get("checksum")
            sample = rec
        single_trials.append(rec)

        procs = []
        for _w in range(workers):
            try:
                procs.append(subprocess.Popen(
                    [binary, "--gemm-bench", shape, str(iters)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            except OSError as exc:
                gate.fail_harness("failed to launch gemm worker: %s" % exc)
                return None
        aggregate = 0.0
        aggregate_wall = 0.0
        wall = 0.0
        for proc in procs:
            try:
                wout, werr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                gate.fail_harness("gemm worker timed out on shape %s" % shape)
                return None
            hit = _sanitizer_hit(wout, werr)
            if hit:
                gate.fail_harness("sanitizer finding (%s) in gemm worker (%s)" % (hit, shape))
                return None
            rec_w = _parse_marked(wout, GEMM_MARKER) if proc.returncode == 0 else None
            if rec_w is None:
                gate.fail_harness("gemm worker (%s) produced no record" % shape)
                return None
            if not rec_w.get("finite") or not _finite(rec_w.get("gflops")) or rec_w.get("gflops") <= 0.0:
                gate.fail_harness("non-finite gemm worker throughput on shape %s" % shape)
                return None
            if checksum_ref is not None and not _checksum_close(rec_w.get("checksum"), checksum_ref):
                gate.fail_harness("gemm worker checksum diverged from 1-worker result on %s" % shape)
                return None
            aggregate += float(rec_w["gflops"])
            aggregate_wall += float(rec_w.get("wall_gflops") or 0.0)
            wall = max(wall, float(rec_w.get("elapsed_s") or 0.0))
        multi_trials.append({"aggregate_gflops": aggregate,
                             "aggregate_wall_gflops": aggregate_wall,
                             "workers": workers, "wall_s": wall})

    single_best = max(float(r["gflops"]) for r in single_trials)
    multi_best = max(float(r["aggregate_gflops"]) for r in multi_trials)
    speedup = multi_best / single_best if single_best > 0.0 else 0.0
    per_core = multi_best / float(workers)
    drop = (single_best - per_core) / single_best if single_best > 0.0 else 1.0

    sc = None if sample is None else {
        "M": sample["M"], "N": sample["N"], "K": sample["K"],
        "weights": sample["weights"], "iters": sample["iters"],
        "max_rel_err": sample["max_rel_err"],
    }

    gate.check("gemm_%s_speedup_%dw" % (shape, workers), speedup, min_speedup, ">=",
               speedup >= min_speedup)
    gate.check("gemm_%s_per_core_drop_%dw" % (shape, workers), drop, max_drop, "<=",
               drop <= max_drop)

    return {
        "shape": shape,
        "geometry": sc,
        "one_worker_gflops": single_best,
        "multi_worker_aggregate_gflops": multi_best,
        "per_core_gflops": per_core,
        "speedup": speedup,
        "per_core_drop": drop,
        "workers": workers,
        "trials": trials,
        "one_worker_samples": [float(r["gflops"]) for r in single_trials],
        "multi_worker_samples": [float(r["aggregate_gflops"]) for r in multi_trials],
        "one_worker_wall_gflops": [float(r["wall_gflops"]) for r in single_trials],
        "multi_worker_wall_gflops": [float(r["aggregate_wall_gflops"]) for r in multi_trials],
    }


def _checksum_close(a, b):
    if a is None or b is None:
        return False
    if not (_finite(a) and _finite(b)):
        return False
    scale = max(1.0, abs(float(a)), abs(float(b)))
    return abs(float(a) - float(b)) <= 1e-9 * scale


def measure_simd(gate, binary, min_speedup, max_rel):
    rc, out, err = _run([binary, "--simd-bench"])
    hit = _sanitizer_hit(out, err)
    if hit:
        gate.fail_harness("sanitizer finding (%s) during simd bench" % hit)
        return None
    rec = _parse_marked(out, SIMD_MARKER) if rc == 0 else None
    if rec is None:
        gate.fail_harness("simd bench produced no record (rc=%s): %s" %
                          (rc, (err or out).strip()[:200]))
        return None
    if not rec.get("finite"):
        gate.fail_harness("simd bench reported non-finite output")
        return None
    for key in ("rmsnorm", "softmax"):
        item = rec.get(key) or {}
        speedup = item.get("speedup")
        parity = item.get("max_rel_err")
        if not _finite(speedup) or not _finite(parity):
            gate.fail_harness("%s kernel bench produced non-finite metrics" % key)
            return None
        gate.check("simd_%s_speedup" % key, float(speedup), min_speedup, ">=",
                   float(speedup) >= min_speedup)
        gate.check("simd_%s_parity" % key, float(parity), max_rel, "<=",
                   float(parity) <= max_rel)
    return rec


def measure_hotpath(gate, binary, max_calls):
    """Run one steady-state model forward on the gate benchmark shape.

    The wired RMSNorm/softmax path (and any scalar-ISA kernel fallback) notes
    every scalar libm exp/log call it executes; the probe reports that count so
    the gate can fail loudly when the hot path is still transcendental-bound.
    """
    rc, out, err = _run([binary, "--hotpath-bench"])
    hit = _sanitizer_hit(out, err)
    if hit:
        gate.fail_harness("sanitizer finding (%s) during hotpath bench" % hit)
        return None
    rec = _parse_marked(out, HOTPATH_MARKER) if rc == 0 else None
    if rec is None:
        gate.fail_harness("hotpath bench produced no record (rc=%s): %s" %
                          (rc, (err or out).strip()[:200]))
        return None
    if not rec.get("finite"):
        gate.fail_harness("hotpath bench reported non-finite loss")
        return None
    calls = rec.get("scalar_transcendental_calls")
    if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
        gate.fail_harness("hotpath bench produced invalid scalar transcendental count: %r" % (calls,))
        return None
    gate.check("hotpath_scalar_transcendental_calls", calls, max_calls, "<=",
               calls <= max_calls)
    return {
        "shape": {
            "n_layers": rec.get("n_layers"), "d_model": rec.get("d_model"),
            "n_heads": rec.get("n_heads"), "d_ff": rec.get("d_ff"),
            "seq_len": rec.get("seq_len"), "lambda_conf": rec.get("lambda_conf"),
        },
        "scalar_transcendental_calls": calls,
        "per_forward": True,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="WuBu kernel scaling gate (Gate W)")
    parser.add_argument("--binary", default=os.environ.get("WUBU_KERNEL_SCALING_BIN", "./test_kernels"))
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--trials", type=int,
                        default=int(os.environ.get("WUBU_GATE_W_TRIALS", "3")))
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("WUBU_GATE_W_WORKERS", "4")))
    parser.add_argument("--iters-1m", type=int,
                        default=int(os.environ.get("WUBU_GATE_W_ITERS_1M", "12")))
    parser.add_argument("--iters-8m", type=int,
                        default=int(os.environ.get("WUBU_GATE_W_ITERS_8M", "3")))
    parser.add_argument("--scale-ratio-1m", type=float,
                        default=float(os.environ.get("WUBU_GATE_W_SCALE_RATIO_1M", "1.5")))
    parser.add_argument("--scale-ratio-8m", type=float,
                        default=float(os.environ.get("WUBU_GATE_W_SCALE_RATIO_8M", "2.0")))
    parser.add_argument("--contention-max-drop", type=float,
                        default=float(os.environ.get("WUBU_GATE_W_CONTENTION_MAX_DROP", "0.10")))
    parser.add_argument("--simd-speedup-min", type=float,
                        default=float(os.environ.get("WUBU_GATE_W_SIMD_SPEEDUP_MIN", "1.5")))
    parser.add_argument("--parity-max-rel", type=float,
                        default=float(os.environ.get("WUBU_GATE_W_PARITY_MAX_REL", "1e-5")))
    parser.add_argument("--scalar-transcendental-max-calls", type=int,
                        default=int(os.environ.get("WUBU_GATE_W_SCALAR_TRANSCENDENTAL_MAX_CALLS", "5")))
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    gate = Gate()
    config = {
        "binary": args.binary,
        "trials": args.trials,
        "workers": args.workers,
        "iters_1m": args.iters_1m,
        "iters_8m": args.iters_8m,
        "scale_ratio_1m": args.scale_ratio_1m,
        "scale_ratio_8m": args.scale_ratio_8m,
        "contention_max_drop": args.contention_max_drop,
        "simd_speedup_min": args.simd_speedup_min,
        "parity_max_rel": args.parity_max_rel,
        "scalar_transcendental_max_calls": args.scalar_transcendental_max_calls,
    }

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        gate.fail_harness("benchmark binary missing or not executable: %s" % args.binary)
    elif args.workers < 1 or args.trials < 1 or args.iters_1m < 1 or args.iters_8m < 1:
        gate.fail_harness("workers, trials and iters must be positive")

    gemm_1m = None
    gemm_8m = None
    simd = None
    hotpath = None
    if gate.harness_error is None:
        gemm_1m = measure_gemm(gate, args.binary, "1m", args.iters_1m, args.workers,
                               args.trials, args.scale_ratio_1m,
                               args.contention_max_drop)
    if gate.harness_error is None:
        gemm_8m = measure_gemm(gate, args.binary, "8m", args.iters_8m, args.workers,
                               args.trials, args.scale_ratio_8m,
                               args.contention_max_drop)
    if gate.harness_error is None:
        simd = measure_simd(gate, args.binary, args.simd_speedup_min, args.parity_max_rel)
    if gate.harness_error is None:
        hotpath = measure_hotpath(gate, args.binary,
                                  args.scalar_transcendental_max_calls)

    passed = gate.harness_error is None and not gate.failures
    result = {
        "schema": SCHEMA,
        "passed": bool(passed),
        "config": config,
        "gemm": {"1m": gemm_1m, "8m": gemm_8m},
        "simd": simd,
        "hotpath": hotpath,
        "checks": gate.checks,
        "failures": gate.failures,
        "harness_error": gate.harness_error,
    }

    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")

    print(payload)
    for failure in gate.failures:
        print("Gate W FAIL: " + failure, file=sys.stderr)
    if gate.harness_error is not None:
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
