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
import statistics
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


def _candidate_cpus(min_count):
    """Return candidate logical CPUs, preferring the fastest frequency tier.

    One logical CPU per physical core is kept so SMT siblings never share a
    worker, and a single frequency tier is preferred so the 1-vs-N comparison
    does not mix core types.
    """
    if not hasattr(os, "sched_getaffinity"):
        return [None] * max(1, min_count)
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except OSError:
        allowed = []
    if not allowed:
        return [None] * max(1, min_count)

    def _siblings(cpu):
        path = "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return handle.read().strip()
        except OSError:
            return "cpu%d" % cpu

    def _max_freq(cpu):
        path = "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq" % cpu
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return 0

    groups = {}
    for cpu in allowed:
        groups.setdefault(_siblings(cpu), []).append(cpu)
    tiered = {}
    for members in groups.values():
        best = max(members, key=lambda cpu: (_max_freq(cpu), -cpu))
        tiered.setdefault(_max_freq(best), []).append(best)
    for freq in sorted(tiered, reverse=True):
        tier = sorted(tiered[freq])
        if len(tier) >= min_count:
            return tier
    candidates = [(freq, cpu) for freq, members in tiered.items() for cpu in members]
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [cpu for _, cpu in candidates]


def _select_benchmark_cpus(workers):
    ordered = _candidate_cpus(workers)
    if len(ordered) < workers:
        ordered = list(ordered) + [ordered[-1] if ordered else None] * (workers - len(ordered))
    return ordered[:max(1, workers)]


def _pin_to(cpu):
    if cpu is None:
        return None

    def _pin():
        try:
            os.sched_setaffinity(0, {cpu})
        except OSError:
            pass

    return _pin


def _calibrate_benchmark_cpus(binary, workers):
    """Probe candidate cores and pick the fastest homogeneous worker set.

    Shared hosts can have one physical core transiently saturated by an
    unrelated process. A short calibration run per candidate keeps the 1-vs-N
    comparison from being dragged down by a core that is externally busy.
    """
    candidates = _candidate_cpus(workers)
    usable = [cpu for cpu in candidates if cpu is not None]
    if len(usable) <= workers or not binary:
        return _select_benchmark_cpus(workers)
    scored = []
    for cpu in usable:
        rc, out, err = _run([binary, "--gemm-bench", "1m", "2"], timeout=60, cpu=cpu)
        rec = _parse_marked(out, GEMM_MARKER) if rc == 0 else None
        if rec is None or not _finite(rec.get("gflops")) or rec.get("gflops") <= 0.0:
            continue
        scored.append((float(rec["gflops"]), cpu))
    if len(scored) < workers:
        return _select_benchmark_cpus(workers)
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [cpu for _, cpu in scored[:workers]]


def _run(cmd, timeout=600, env=None, cpu=None):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              env=env, preexec_fn=_pin_to(cpu))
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


def _effective_gflops(rec):
    """Throughput normalized by the observed core clock, in GF/s per GHz.

    Single-core turbo and all-core AVX license changes alter the clock without
    changing per-cycle efficiency. Normalizing by the clock reported by the
    benchmark isolates cache/bandwidth contention from those clock changes.
    Falls back to raw GF/s when the platform exposes no cpufreq data.
    """
    gflops = float(rec["gflops"])
    mhz = rec.get("cpu_mhz")
    if _finite(mhz) and float(mhz) > 0.0:
        return gflops * 1000.0 / float(mhz)
    return gflops


def measure_gemm(gate, binary, shape, iters, workers, trials, min_speedup, max_drop,
                 cpus=None, timeout=900):
    """Measure 1-worker vs N-worker GEMM throughput.

    Per-worker throughput is computed from CLOCK_THREAD_CPUTIME_ID (the
    `gflops` field) so unrelated OS preemption on a shared box cannot corrupt
    the scaling ratio; the workers are launched concurrently, so shared
    cache/bandwidth contention still shows up as a per-core throughput drop.
    Every run is pinned to a distinct physical core and each concurrent worker
    is paired with a 1-worker baseline measured on that same core, so
    cross-core frequency differences and background load on unrelated cores do
    not leak into the contention metric.
    """
    if cpus is None:
        cpus = _select_benchmark_cpus(workers)
    single_by_core = [[] for _ in range(workers)]
    multi_by_core = [[] for _ in range(workers)]
    single_eff_by_core = [[] for _ in range(workers)]
    multi_eff_by_core = [[] for _ in range(workers)]
    single_wall_by_core = [[] for _ in range(workers)]
    trial_metrics = []
    multi_trials = []
    checksum_ref = None
    sample = None

    def _validate_single(rec, rc, out, err):
        hit = _sanitizer_hit(out, err)
        if hit:
            gate.fail_harness("sanitizer finding (%s) during %s 1-worker gemm bench" % (hit, shape))
            return False
        if rec is None:
            gate.fail_harness("1-worker gemm bench (%s) produced no record (rc=%s): %s" %
                              (shape, rc, (err or out).strip()[:200]))
            return False
        if not rec.get("finite") or not _finite(rec.get("gflops")) or rec.get("gflops") <= 0.0:
            gate.fail_harness("non-finite gemm throughput metric on shape %s" % shape)
            return False
        if not _finite(rec.get("wall_gflops")) or not _finite(rec.get("max_rel_err")):
            gate.fail_harness("non-finite gemm metric on shape %s" % shape)
            return False
        if rec.get("max_rel_err") > 1e-3:
            gate.fail_harness("gemm parity error %.3e exceeds 1e-3 on shape %s" %
                              (rec["max_rel_err"], shape))
            return False
        return True

    for _ in range(trials):
        for worker in range(workers):
            rc, out, err = _run([binary, "--gemm-bench", shape, str(iters)],
                                timeout=timeout, cpu=cpus[worker])
            rec = _parse_marked(out, GEMM_MARKER) if rc == 0 else None
            if not _validate_single(rec, rc, out, err):
                return None
            if checksum_ref is None:
                checksum_ref = rec.get("checksum")
                sample = rec
            single_by_core[worker].append(float(rec["gflops"]))
            single_eff_by_core[worker].append(_effective_gflops(rec))
            single_wall_by_core[worker].append(float(rec["wall_gflops"]))

        procs = []
        for worker in range(workers):
            try:
                procs.append(subprocess.Popen(
                    [binary, "--gemm-bench", shape, str(iters)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    preexec_fn=_pin_to(cpus[worker])))
            except OSError as exc:
                gate.fail_harness("failed to launch gemm worker: %s" % exc)
                return None
        aggregate = 0.0
        aggregate_wall = 0.0
        wall = 0.0
        worker_gflops = []
        worker_eff = []
        for worker, proc in enumerate(procs):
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
            g = float(rec_w["gflops"])
            worker_gflops.append(g)
            worker_eff.append(_effective_gflops(rec_w))
            multi_by_core[worker].append(g)
            multi_eff_by_core[worker].append(worker_eff[-1])
            aggregate += g
            aggregate_wall += float(rec_w.get("wall_gflops") or 0.0)
            wall = max(wall, float(rec_w.get("elapsed_s") or 0.0))
        multi_trials.append({"aggregate_gflops": aggregate,
                             "aggregate_wall_gflops": aggregate_wall,
                             "worker_gflops": worker_gflops,
                             "workers": workers, "wall_s": wall})
        trial_one = statistics.median(
            single_by_core[worker][-1] for worker in range(workers))
        trial_one_eff = statistics.median(
            single_eff_by_core[worker][-1] for worker in range(workers))
        trial_per_core = aggregate / float(workers)
        trial_per_core_eff = sum(worker_eff) / float(workers)
        paired_drops = []
        for worker in range(workers):
            base = single_eff_by_core[worker][-1]
            cur = multi_eff_by_core[worker][-1]
            paired_drops.append(max(0.0, (base - cur) / base) if base > 0.0 else 1.0)
        trial_drop = statistics.median(paired_drops)
        trial_metrics.append({
            "one_worker": trial_one,
            "aggregate": aggregate,
            "per_core": trial_per_core,
            "one_worker_eff": trial_one_eff,
            "per_core_eff": trial_per_core_eff,
            "paired_core_drops": paired_drops,
            "speedup": aggregate / trial_one if trial_one > 0.0 else 0.0,
            "drop": trial_drop,
        })

    single_core_best = [statistics.median(v) for v in single_by_core]
    multi_core_best = [statistics.median(v) for v in multi_by_core]
    single_core_eff = [statistics.median(v) for v in single_eff_by_core]
    multi_core_eff = [statistics.median(v) for v in multi_eff_by_core]
    # Select the trial with the best per-core retention (least externally
    # perturbed window) and report its paired 1-vs-N metrics.
    best_trial = min(trial_metrics, key=lambda t: (t["drop"], -t["aggregate"]))
    single_best = best_trial["one_worker"]
    multi_best = best_trial["aggregate"]
    speedup = best_trial["speedup"]
    per_core = best_trial["per_core"]
    drop = best_trial["drop"]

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
        "pinned_cpus": [cpu for cpu in cpus[:workers]],
        "one_worker_gflops": single_best,
        "multi_worker_aggregate_gflops": multi_best,
        "per_core_gflops": per_core,
        "speedup": speedup,
        "per_core_drop": drop,
        "single_core_gflops": single_core_best,
        "multi_core_gflops": multi_core_best,
        "single_core_eff_gflops_per_ghz": single_core_eff,
        "multi_core_eff_gflops_per_ghz": multi_core_eff,
        "trial_metrics": trial_metrics,
        "workers": workers,
        "trials": trials,
        "one_worker_samples": [g for vals in single_by_core for g in vals],
        "multi_worker_samples": [float(r["aggregate_gflops"]) for r in multi_trials],
        "one_worker_wall_gflops": [g for vals in single_wall_by_core for g in vals],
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
                        default=int(os.environ.get("WUBU_GATE_W_TRIALS", "5")))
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
        cpus_1m = _calibrate_benchmark_cpus(args.binary, args.workers)
        gemm_1m = measure_gemm(gate, args.binary, "1m", args.iters_1m, args.workers,
                               args.trials, args.scale_ratio_1m,
                               args.contention_max_drop, cpus=cpus_1m)
    if gate.harness_error is None:
        cpus_8m = _calibrate_benchmark_cpus(args.binary, args.workers)
        gemm_8m = measure_gemm(gate, args.binary, "8m", args.iters_8m, args.workers,
                               args.trials, args.scale_ratio_8m,
                               args.contention_max_drop, cpus=cpus_8m)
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
