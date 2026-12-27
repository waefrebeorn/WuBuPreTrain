#!/usr/bin/env python3
"""WuBu fastpath gate (Gate AH): runtime-dispatched hot-path control fusion.

Runs the compiled fastpath test binary and fails loudly when any strict
numeric threshold is missed:

  * scalar-vs-fused parity across shapes (odd tails included) <= max_rel
  * RMSNorm / online-softmax fused speedup vs the scalar baseline
  * full-model throughput (tokens/s) and speedup vs the scalar baseline
  * held-out BPC delta <= max_bpc_delta
  * hot-path scalar exp/log calls == 0 (runtime counter probe)
  * forced-unsupported ISA rejection
  * 1-vs-N independent-process throughput scaling with a bounded per-process
    contention drop (measured by spawning N processes, one replica each; this
    is cross-process replication scaling, not in-model thread scaling)
  * any missing or non-finite metric fails the gate

Every threshold is a CLI flag / environment value; nothing is hardcoded in
the measurement bodies. The script emits one strict JSON document
(allow_nan is disabled) and exits non-zero on any violation or harness error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.fastpath_gate_result/1"
BENCH_MARKER = "FASTPATH_JSON "
MODEL_MARKER = "FASTPATH_MODEL_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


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


def _run(cmd, timeout=900):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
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


def _require_finite(gate, container, key, label):
    if not isinstance(container, dict) or key not in container:
        gate.fail_harness("missing metric %s.%s" % (label, key))
        return None
    value = container[key]
    if not _finite(value):
        gate.fail_harness("non-finite metric %s.%s = %r" % (label, key, value))
        return None
    return float(value)


def measure_bench(gate, binary, args):
    cmd = [binary, "--gate-bench", "--model-iters", str(args.model_iters)]
    rc, out, err = _run(cmd)
    hit = _sanitizer_hit(out, err)
    if hit:
        gate.fail_harness("sanitizer finding (%s) during fastpath bench" % hit)
        return None
    rec = _parse_marked(out, BENCH_MARKER) if rc == 0 else None
    if rec is None:
        gate.fail_harness("fastpath bench produced no record (rc=%s): %s" %
                          (rc, (err or out).strip()[:300]))
        return None
    if rec.get("schema") != "wubu.fastpath_gate_bench/1":
        gate.fail_harness("unexpected bench schema: %r" % (rec.get("schema"),))
        return None
    if rec.get("finite") is not True:
        gate.fail_harness("fastpath bench reported non-finite output")
        return None
    for key in ("detected_isa", "active_isa"):
        if not isinstance(rec.get(key), str) or not rec.get(key):
            gate.fail_harness("missing %s string in bench record" % key)
            return None
    if rec.get("forced_unsupported_rejected") is not True:
        gate.fail_harness("forced unsupported ISA was not rejected")
    gate.check("forced_unsupported_rejected",
               1 if rec.get("forced_unsupported_rejected") is True else 0, 1, "==",
               rec.get("forced_unsupported_rejected") is True)
    if rec.get("planted_config_rejected") is not True:
        gate.fail_harness("planted invalid/NaN configuration was not rejected")
    gate.check("planted_config_rejected",
               1 if rec.get("planted_config_rejected") is True else 0, 1, "==",
               rec.get("planted_config_rejected") is True)

    parity = rec.get("parity") or {}
    shapes = parity.get("shapes")
    if not isinstance(shapes, int) or isinstance(shapes, bool):
        gate.fail_harness("missing/invalid parity shapes count")
        shapes = 0
    gate.check("parity_shapes", shapes, args.min_shapes, ">=",
               shapes >= args.min_shapes)
    p_max = _require_finite(gate, parity, "max_rel_err", "parity")
    p_nf = parity.get("nonfinite")
    if not isinstance(p_nf, int) or isinstance(p_nf, bool):
        gate.fail_harness("missing/invalid parity nonfinite count")
        p_nf = -1
    gate.check("parity_nonfinite", p_nf, 0, "==", p_nf == 0)
    p_fail = parity.get("failures")
    if not isinstance(p_fail, int) or isinstance(p_fail, bool):
        gate.fail_harness("missing/invalid parity failures count")
        p_fail = -1
    gate.check("parity_failures", p_fail, 0, "==", p_fail == 0)
    if p_max is not None:
        gate.check("parity_max_rel_err", p_max, args.parity_max_rel, "<=",
                   p_max <= args.parity_max_rel)

    for op_name, min_speedup in (("rmsnorm", args.min_rmsnorm_speedup),
                                 ("softmax", args.min_softmax_speedup)):
        item = rec.get(op_name) or {}
        speedup = _require_finite(gate, item, "speedup", op_name)
        rel = _require_finite(gate, item, "max_rel_err", op_name)
        if speedup is not None:
            gate.check("%s_speedup" % op_name, speedup, min_speedup, ">=",
                       speedup >= min_speedup)
        if rel is not None:
            gate.check("%s_parity" % op_name, rel, args.parity_max_rel, "<=",
                       rel <= args.parity_max_rel)

    bb = rec.get("bitball") or {}
    if bb.get("ok") != 1:
        gate.fail_harness("bitball packed-weight dispatch failed")
    gate.check("bitball_ok", 1 if bb.get("ok") == 1 else 0, 1, "==",
               bb.get("ok") == 1)
    bb_rel = _require_finite(gate, bb, "max_rel_err", "bitball")
    if bb_rel is not None:
        gate.check("bitball_parity", bb_rel, args.parity_max_rel, "<=",
                   bb_rel <= args.parity_max_rel)
    packed = bb.get("packed_bytes")
    fp32 = bb.get("fp32_bytes")
    if (not isinstance(packed, int) or isinstance(packed, bool) or
            not isinstance(fp32, int) or isinstance(fp32, bool) or fp32 <= 0):
        gate.fail_harness("invalid bitball byte accounting")
    else:
        gate.check("bitball_packed_lt_fp32", packed, fp32, "<", packed < fp32)

    model = rec.get("model") or {}
    toks = _require_finite(gate, model, "fused_toks_per_sec", "model")
    msp = _require_finite(gate, model, "speedup", "model")
    _require_finite(gate, model, "scalar_toks_per_sec", "model")
    if toks is not None:
        gate.check("model_fused_toks_per_sec", toks, args.min_toks, ">=",
                   toks >= args.min_toks)
    if msp is not None:
        gate.check("model_toks_speedup", msp, args.min_toks_speedup, ">=",
                   msp >= args.min_toks_speedup)

    bpc = rec.get("bpc") or {}
    b_delta = _require_finite(gate, bpc, "delta", "bpc")
    _require_finite(gate, bpc, "scalar", "bpc")
    _require_finite(gate, bpc, "fused", "bpc")
    if b_delta is not None:
        gate.check("bpc_delta", b_delta, args.max_bpc_delta, "<=",
                   b_delta <= args.max_bpc_delta)

    hot = rec.get("hotpath") or {}
    calls = hot.get("scalar_transcendental_calls")
    if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
        gate.fail_harness("invalid hotpath scalar transcendental count: %r" % (calls,))
    else:
        gate.check("hotpath_scalar_transcendental_calls", calls, 0, "==",
                   calls == 0)
    _require_finite(gate, hot, "loss", "hotpath")

    return rec


def _run_model_probe(gate, binary, iters, workers=1, timeout=900):
    """Return per-process tok/s list (one subprocess, or `workers` concurrent)."""
    if workers == 1:
        rc, out, err = _run([binary, "--model-bench", "--isa", "auto",
                             "--iters", str(iters)], timeout=timeout)
        hit = _sanitizer_hit(out, err)
        if hit:
            gate.fail_harness("sanitizer finding (%s) during model bench" % hit)
            return []
        rec = _parse_marked(out, MODEL_MARKER) if rc == 0 else None
        if rec is None or rec.get("finite") is not True:
            gate.fail_harness("1-worker model bench produced no finite record")
            return []
        val = rec.get("toks_per_sec")
        if not _finite(val) or float(val) <= 0.0:
            gate.fail_harness("non-finite 1-worker model throughput")
            return []
        return [float(val)]

    procs = []
    for _ in range(workers):
        try:
            procs.append(subprocess.Popen(
                [binary, "--model-bench", "--isa", "auto", "--iters", str(iters)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        except OSError as exc:
            gate.fail_harness("failed to launch model worker: %s" % exc)
            for proc in procs:
                proc.kill()
            return []
    values = []
    for proc in procs:
        try:
            wout, werr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            gate.fail_harness("model worker timed out")
            return []
        hit = _sanitizer_hit(wout, werr)
        if hit:
            gate.fail_harness("sanitizer finding (%s) in model worker" % hit)
            return []
        rec = _parse_marked(wout, MODEL_MARKER) if proc.returncode == 0 else None
        if rec is None or rec.get("finite") is not True:
            gate.fail_harness("model worker produced no finite record")
            return []
        val = rec.get("toks_per_sec")
        if not _finite(val) or float(val) <= 0.0:
            gate.fail_harness("non-finite model worker throughput")
            return []
        values.append(float(val))
    return values


def measure_workers(gate, binary, workers, trials, iters,
                    min_scaling, max_drop):
    one_trials = []
    multi_trials = []
    for _ in range(trials):
        one_vals = _run_model_probe(gate, binary, iters, workers=1)
        if gate.harness_error is not None or not one_vals:
            return None
        one_trials.append(one_vals[0])
        multi_vals = _run_model_probe(gate, binary, iters, workers=workers)
        if gate.harness_error is not None or len(multi_vals) != workers:
            return None
        multi_trials.append(sum(multi_vals))

    one_best = max(one_trials)
    multi_best = max(multi_trials)
    scaling = multi_best / one_best if one_best > 0.0 else 0.0
    per_core = multi_best / float(workers)
    drop = (one_best - per_core) / one_best if one_best > 0.0 else 1.0
    if not _finite(scaling) or not _finite(drop):
        gate.fail_harness("non-finite process scaling metrics")
        return None
    gate.check("process_scaling", scaling, min_scaling, ">=",
               scaling >= min_scaling)
    gate.check("process_contention_drop", drop, max_drop, "<=",
               drop <= max_drop)
    return {
        "measurement": "independent_process_replicas",
        "workers": workers,
        "one_worker_toks_per_sec": one_best,
        "multi_worker_aggregate_toks_per_sec": multi_best,
        "per_core_toks_per_sec": per_core,
        "scaling": scaling,
        "per_core_drop": drop,
        "trials": trials,
        "one_worker_samples": one_trials,
        "multi_worker_samples": multi_trials,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="WuBu fastpath gate (Gate AH)")
    parser.add_argument("--binary", default=os.environ.get("WUBU_FASTPATH_BIN", "./test_fastpath"))
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--parity-max-rel", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_PARITY_MAX_REL", "1e-6")))
    parser.add_argument("--min-shapes", type=int,
                        default=int(os.environ.get("WUBU_GATE_AH_MIN_SHAPES", "8")))
    parser.add_argument("--min-rmsnorm-speedup", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MIN_RMSNORM_SPEEDUP", "2.0")))
    parser.add_argument("--min-softmax-speedup", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MIN_SOFTMAX_SPEEDUP", "1.5")))
    parser.add_argument("--min-toks", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MIN_TOKS", "12000")))
    parser.add_argument("--min-toks-speedup", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MIN_TOKS_SPEEDUP", "1.3")))
    parser.add_argument("--max-bpc-delta", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MAX_BPC_DELTA", "0.005")))
    parser.add_argument("--min-worker-scaling", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MIN_WORKER_SCALING", "1.5")))
    parser.add_argument("--max-contention-drop", type=float,
                        default=float(os.environ.get("WUBU_GATE_AH_MAX_CONTENTION_DROP", "0.35")))
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("WUBU_GATE_AH_WORKERS", "4")))
    parser.add_argument("--trials", type=int,
                        default=int(os.environ.get("WUBU_GATE_AH_TRIALS", "2")))
    parser.add_argument("--model-iters", type=int,
                        default=int(os.environ.get("WUBU_GATE_AH_MODEL_ITERS", "2000")))
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    gate = Gate()
    config = {
        "binary": args.binary,
        "parity_max_rel": args.parity_max_rel,
        "min_shapes": args.min_shapes,
        "min_rmsnorm_speedup": args.min_rmsnorm_speedup,
        "min_softmax_speedup": args.min_softmax_speedup,
        "min_toks": args.min_toks,
        "min_toks_speedup": args.min_toks_speedup,
        "max_bpc_delta": args.max_bpc_delta,
        "min_worker_scaling": args.min_worker_scaling,
        "max_contention_drop": args.max_contention_drop,
        "workers": args.workers,
        "trials": args.trials,
        "model_iters": args.model_iters,
    }

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        gate.fail_harness("benchmark binary missing or not executable: %s" % args.binary)
    elif args.workers < 1 or args.trials < 1 or args.model_iters < 1:
        gate.fail_harness("workers, trials and model_iters must be positive")

    bench = None
    workers = None
    if gate.harness_error is None:
        bench = measure_bench(gate, args.binary, args)
    if gate.harness_error is None:
        workers = measure_workers(gate, args.binary, args.workers, args.trials,
                                  args.model_iters, args.min_worker_scaling,
                                  args.max_contention_drop)

    passed = gate.harness_error is None and not gate.failures
    result = {
        "schema": SCHEMA,
        "passed": bool(passed),
        "config": config,
        "metrics": {
            "active_isa": (bench or {}).get("active_isa"),
            "detected_isa": (bench or {}).get("detected_isa"),
            "parity": (bench or {}).get("parity"),
            "rmsnorm": (bench or {}).get("rmsnorm"),
            "softmax": (bench or {}).get("softmax"),
            "bitball": (bench or {}).get("bitball"),
            "model": (bench or {}).get("model"),
            "bpc": (bench or {}).get("bpc"),
            "hotpath": (bench or {}).get("hotpath"),
            "workers": workers,
        },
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
        print("Gate AH FAIL: " + failure, file=sys.stderr)
    if gate.harness_error is not None:
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
