#!/usr/bin/env python3
"""WuBu Gate AB: hardware-aware fused BitBall GEMM + Flash-Hyperbolic attention.

Runs the compiled `test_fastgemm` binary, parses its FASTGEMM_JSON document, and
enforces the strict numeric thresholds. Every threshold is a CLI flag / env
value; any missing or non-finite metric fails the gate loudly. Emits one strict
JSON document (NaN/Inf rejected) and exits non-zero on any violation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.fastgemm_gate/1"
MARKER = "FASTGEMM_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "isa_active",
    "isa_best",
    "isa_paths",
    "isa_paths_tested",
    "isa_parity_max_err",
    "shapes_tested",
    "shapes_passed",
    "shape_failures",
    "gflops",
    "scalar_gflops",
    "speedup",
    "weight_byte_ratio",
    "weight_bytes_read",
    "weight_fp32_bytes",
    "attn_score_max_err",
    "attn_output_max_err",
    "attn_bn2_max",
    "attn_nonfinite",
    "attn_shapes",
    "forced_unsupported_rejected",
    "checks",
    "failures",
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


def build_arg_parser():
    parser = argparse.ArgumentParser(description="WuBu fastgemm gate (Gate AB)")
    parser.add_argument("--binary",
                        default=os.environ.get("WUBU_FASTGEMM_BIN", "./test_fastgemm"))
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--timeout", type=float,
                        default=float(os.environ.get("WUBU_FASTGEMM_TIMEOUT", "600")))
    parser.add_argument("--isa-parity-max-err", type=float,
                        default=float(os.environ.get("WUBU_GATE_AB_ISA_PARITY_MAX_ERR", "1e-6")))
    parser.add_argument("--min-gflops", type=float,
                        default=float(os.environ.get("WUBU_GATE_AB_MIN_GFLOPS", "4.0")))
    parser.add_argument("--min-speedup", type=float,
                        default=float(os.environ.get("WUBU_GATE_AB_MIN_SPEEDUP", "1.5")))
    parser.add_argument("--max-weight-byte-ratio", type=float,
                        default=float(os.environ.get("WUBU_GATE_AB_MAX_WEIGHT_BYTE_RATIO", "0.25")))
    parser.add_argument("--attn-score-max-err", type=float,
                        default=float(os.environ.get("WUBU_GATE_AB_ATTN_SCORE_MAX_ERR", "1e-5")))
    parser.add_argument("--attn-bn2-max", type=float,
                        default=float(os.environ.get("WUBU_GATE_AB_ATTN_BN2_MAX", "0.999")))
    parser.add_argument("--min-shapes", type=int,
                        default=int(os.environ.get("WUBU_GATE_AB_MIN_SHAPES", "6")))
    parser.add_argument("--require-all-isas", type=int,
                        default=int(os.environ.get("WUBU_GATE_AB_REQUIRE_ALL_ISAS", "1")))
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    gate = Gate()
    config = {
        "binary": args.binary,
        "isa_parity_max_err": args.isa_parity_max_err,
        "min_gflops": args.min_gflops,
        "min_speedup": args.min_speedup,
        "max_weight_byte_ratio": args.max_weight_byte_ratio,
        "attn_score_max_err": args.attn_score_max_err,
        "attn_bn2_max": args.attn_bn2_max,
        "min_shapes": args.min_shapes,
        "require_all_isas": bool(args.require_all_isas),
    }

    metrics = None
    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        gate.fail_harness("test binary missing or not executable: %s" % args.binary)
    elif args.min_shapes < 1:
        gate.fail_harness("min_shapes must be positive")
    else:
        try:
            proc = subprocess.run([args.binary], capture_output=True, text=True,
                                  timeout=args.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            gate.fail_harness("failed to run %s: %s" % (args.binary, exc))
        else:
            hit = _sanitizer_hit(proc.stdout, proc.stderr)
            if hit:
                gate.fail_harness("sanitizer finding (%s)" % hit)
            if proc.returncode != 0:
                gate.fail_harness("test binary exited %d" % proc.returncode)
            metrics = _parse_marked(proc.stdout, MARKER)
            if metrics is None:
                gate.fail_harness("missing or malformed FASTGEMM_JSON record")

    if gate.harness_error is None:
        missing = [key for key in REQUIRED_METRICS if key not in metrics]
        if missing:
            gate.fail_harness("missing metrics: %s" % ",".join(missing))

    if gate.harness_error is None:
        numeric = ("isa_paths_tested", "isa_parity_max_err", "shapes_tested",
                   "shapes_passed", "shape_failures", "gflops", "scalar_gflops",
                   "speedup", "weight_byte_ratio", "weight_bytes_read",
                   "weight_fp32_bytes", "attn_score_max_err",
                   "attn_output_max_err", "attn_bn2_max", "attn_nonfinite",
                   "attn_shapes", "forced_unsupported_rejected", "checks",
                   "failures")
        bad = [key for key in numeric if not _finite(metrics.get(key))]
        if bad:
            gate.fail_harness("non-finite or missing metrics: %s" % ",".join(bad))

    if gate.harness_error is None:
        gate.check("isa_parity_max_err", metrics["isa_parity_max_err"],
                   args.isa_parity_max_err, "<=",
                   metrics["isa_parity_max_err"] <= args.isa_parity_max_err)
        gate.check("gflops", metrics["gflops"], args.min_gflops, ">=",
                   metrics["gflops"] >= args.min_gflops)
        gate.check("speedup", metrics["speedup"], args.min_speedup, ">=",
                   metrics["speedup"] >= args.min_speedup)
        gate.check("weight_byte_ratio", metrics["weight_byte_ratio"],
                   args.max_weight_byte_ratio, "<=",
                   metrics["weight_byte_ratio"] <= args.max_weight_byte_ratio)
        gate.check("weight_bytes_read", metrics["weight_bytes_read"], 0, ">",
                   metrics["weight_bytes_read"] > 0)
        gate.check("attn_score_max_err", metrics["attn_score_max_err"],
                   args.attn_score_max_err, "<=",
                   metrics["attn_score_max_err"] <= args.attn_score_max_err)
        gate.check("attn_bn2_max", metrics["attn_bn2_max"], args.attn_bn2_max, "<=",
                   metrics["attn_bn2_max"] <= args.attn_bn2_max)
        gate.check("attn_nonfinite", metrics["attn_nonfinite"], 0, "==",
                   metrics["attn_nonfinite"] == 0)
        gate.check("attn_shapes", metrics["attn_shapes"], 1, ">=",
                   metrics["attn_shapes"] >= 1)
        gate.check("shapes_passed", metrics["shapes_passed"], args.min_shapes, ">=",
                   metrics["shapes_passed"] >= args.min_shapes)
        gate.check("shape_failures", metrics["shape_failures"], 0, "==",
                   metrics["shape_failures"] == 0)
        gate.check("forced_unsupported_rejected",
                   metrics["forced_unsupported_rejected"], 1, "==",
                   metrics["forced_unsupported_rejected"] == 1)
        gate.check("unit_test_failures", metrics["failures"], 0, "==",
                   metrics["failures"] == 0)
        gate.check("weight_bytes_read_consistency",
                   metrics["weight_bytes_read"], metrics["weight_fp32_bytes"],
                   "<=",
                   metrics["weight_bytes_read"] <= metrics["weight_fp32_bytes"])
        if config["require_all_isas"]:
            paths = metrics.get("isa_paths", [])
            best = metrics.get("isa_best", "")
            required = ["scalar"]
            if best in ("avx2", "avx512", "avx512_vnni"):
                required.append("avx2")
            if best in ("avx512", "avx512_vnni"):
                required.append("avx512")
            if best == "avx512_vnni":
                required.append("avx512_vnni")
            have = [name for name in required if name in paths]
            gate.check("isa_paths_required", ",".join(have),
                       ",".join(required), "==", len(have) == len(required))
            gate.check("isa_active_is_best", metrics.get("isa_active", ""),
                       best, "==", metrics.get("isa_active") == best)

    passed = gate.harness_error is None and not gate.failures
    result = {
        "schema": SCHEMA,
        "passed": bool(passed),
        "config": config,
        "isa": {
            "active": metrics.get("isa_active") if metrics else None,
            "best": metrics.get("isa_best") if metrics else None,
            "paths": metrics.get("isa_paths") if metrics else None,
        },
        "metrics": metrics,
        "checks": gate.checks,
        "failures": gate.failures,
        "harness_error": gate.harness_error,
    }

    payload = json.dumps(result, sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")

    print(payload)
    if metrics is not None:
        print("Gate AB: isa=%s gflops=%.2f speedup=%.2fx shapes=%d/%d "
              "weight_ratio=%.4f attn_score_err=%.3e bn2=%.5f" % (
                  metrics.get("isa_active"), float(metrics.get("gflops", 0.0)),
                  float(metrics.get("speedup", 0.0)),
                  int(metrics.get("shapes_passed", 0)),
                  int(metrics.get("shapes_tested", 0)),
                  float(metrics.get("weight_byte_ratio", 0.0)),
                  float(metrics.get("attn_score_max_err", 0.0)),
                  float(metrics.get("attn_bn2_max", 0.0))))
    for failure in gate.failures:
        print("Gate AB FAIL: " + failure, file=sys.stderr)
    if gate.harness_error is not None:
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
