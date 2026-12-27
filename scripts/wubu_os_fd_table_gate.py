#!/usr/bin/env python3
"""WuBu wubuos open-file descriptor table gate.

Runs the contract test binary (test_wubu_os_fd_table), parses its
WUBU_OS_FD_TABLE_GATE_JSON report, and fails closed on any violation of the
per-task descriptor-table contract:
  * cap_overflow_accept_count == 0
  * foreign_close_accept_count == 0
  * double_close_accept_count == 0
  * unknown_close_accept_count == 0
  * replay_mismatch_count == 0
  * contract_cases_passed == 100%
  * opens within cap, cap denial, refcount tracking, foreign close denial,
    double close denial, bounded tracing, and deterministic replay all hold

Every threshold is a CLI flag; no threshold is hidden in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_fd_table_gate"
RESULT_SCHEMA = "wubu.os_fd_table_gate_result"
MARKER = "WUBU_OS_FD_TABLE_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_INT_METRICS = (
    "contract_cases_total",
    "contract_cases_ok",
    "cap_overflow_accept_count",
    "foreign_close_accept_count",
    "double_close_accept_count",
    "unknown_close_accept_count",
    "replay_mismatch_count",
    "open_allowed",
    "open_cap_denied",
    "dup_allowed",
    "close_allowed",
    "trace_records",
)

REQUIRED_FLOAT_METRICS = (
    "contract_cases_passed",
    "mean_op_us",
    "max_op_us",
)

REQUIRED_BOOL_METRICS = (
    "opens_within_cap",
    "cap_overflow_denied",
    "double_close_denied",
    "foreign_close_denied",
    "refcount_tracking",
    "deterministic_replay",
    "bounds_fail_closed",
    "trace_bounded",
    "finite",
)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def parse_report(output):
    for line in output.splitlines():
        index = line.find(MARKER)
        if index < 0:
            continue
        payload = line[index + len(MARKER):].strip()
        try:
            return strict_loads(payload)
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


class GateResult:
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, name, value, threshold, op, passed):
        self.checks.append({
            "name": name,
            "value": value,
            "threshold": threshold,
            "op": op,
            "passed": bool(passed),
        })
        if not passed:
            self.failures.append("%s: value=%s %s threshold=%s" %
                                 (name, value, op, threshold))

    def as_dict(self):
        return {
            "schema": RESULT_SCHEMA,
            "ok": not self.failures,
            "checks": self.checks,
            "failures": self.failures,
        }


def validate_report(report, thresholds):
    gate = GateResult()
    if not isinstance(report, dict):
        gate.failures.append("report root is not a JSON object")
        return gate
    if report.get("schema") != SCHEMA:
        gate.failures.append("schema mismatch: %r" % (report.get("schema"),))

    for key in REQUIRED_INT_METRICS:
        if not is_int(report.get(key)):
            gate.failures.append("missing or non-integer metric: %s" % key)
    for key in REQUIRED_FLOAT_METRICS:
        if not is_finite_number(report.get(key)):
            gate.failures.append("missing or non-finite metric: %s" % key)
    for key in REQUIRED_BOOL_METRICS:
        if not isinstance(report.get(key), bool):
            gate.failures.append("missing or non-boolean metric: %s" % key)
    if gate.failures:
        return gate

    gate.check("cap_overflow_accept_count",
               report["cap_overflow_accept_count"],
               thresholds["max_cap_overflow_accept"], "<=",
               report["cap_overflow_accept_count"] <=
               thresholds["max_cap_overflow_accept"])
    gate.check("foreign_close_accept_count",
               report["foreign_close_accept_count"],
               thresholds["max_foreign_close_accept"], "<=",
               report["foreign_close_accept_count"] <=
               thresholds["max_foreign_close_accept"])
    gate.check("double_close_accept_count",
               report["double_close_accept_count"],
               thresholds["max_double_close_accept"], "<=",
               report["double_close_accept_count"] <=
               thresholds["max_double_close_accept"])
    gate.check("unknown_close_accept_count",
               report["unknown_close_accept_count"],
               thresholds["max_unknown_close_accept"], "<=",
               report["unknown_close_accept_count"] <=
               thresholds["max_unknown_close_accept"])
    gate.check("replay_mismatch_count", report["replay_mismatch_count"],
               thresholds["max_replay_mismatch"], "<=",
               report["replay_mismatch_count"] <=
               thresholds["max_replay_mismatch"])
    gate.check("contract_cases_passed", report["contract_cases_passed"],
               thresholds["min_contract_percent"], ">=",
               float(report["contract_cases_passed"]) >=
               thresholds["min_contract_percent"])
    gate.check("contract_cases_total", report["contract_cases_total"],
               thresholds["min_contract_cases"], ">=",
               report["contract_cases_total"] >=
               thresholds["min_contract_cases"])
    gate.check("contract_cases_ok", report["contract_cases_ok"],
               report["contract_cases_total"], "==",
               report["contract_cases_ok"] == report["contract_cases_total"])
    gate.check("open_allowed", report["open_allowed"],
               thresholds["min_open_allowed"], ">=",
               report["open_allowed"] >= thresholds["min_open_allowed"])
    gate.check("open_cap_denied", report["open_cap_denied"],
               thresholds["min_open_cap_denied"], ">=",
               report["open_cap_denied"] >= thresholds["min_open_cap_denied"])
    gate.check("dup_allowed", report["dup_allowed"],
               thresholds["min_dup_allowed"], ">=",
               report["dup_allowed"] >= thresholds["min_dup_allowed"])
    gate.check("close_allowed", report["close_allowed"],
               thresholds["min_close_allowed"], ">=",
               report["close_allowed"] >= thresholds["min_close_allowed"])
    gate.check("trace_records", report["trace_records"],
               thresholds["min_trace_records"], ">=",
               report["trace_records"] >= thresholds["min_trace_records"])
    for key in ("mean_op_us", "max_op_us"):
        gate.check(key, report[key], 0.0, ">=", float(report[key]) >= 0.0)

    for key in REQUIRED_BOOL_METRICS:
        gate.check(key, report[key], True, "==", report[key] is True)
    return gate


def write_json_atomic(path, obj):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".fd_table_gate.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, sort_keys=True, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def default_thresholds():
    return {
        "max_cap_overflow_accept": 0,
        "max_foreign_close_accept": 0,
        "max_double_close_accept": 0,
        "max_unknown_close_accept": 0,
        "max_replay_mismatch": 0,
        "min_contract_percent": 100.0,
        "min_contract_cases": 1,
        "min_open_allowed": 1,
        "min_open_cap_denied": 1,
        "min_dup_allowed": 1,
        "min_close_allowed": 1,
        "min_trace_records": 1,
    }


def baseline_report():
    return {
        "schema": SCHEMA,
        "contract_cases_passed": 100.0,
        "contract_cases_total": 100,
        "contract_cases_ok": 100,
        "cap_overflow_accept_count": 0,
        "foreign_close_accept_count": 0,
        "double_close_accept_count": 0,
        "unknown_close_accept_count": 0,
        "replay_mismatch_count": 0,
        "open_allowed": 8,
        "open_cap_denied": 1,
        "dup_allowed": 2,
        "close_allowed": 9,
        "trace_records": 20,
        "mean_op_us": 0.05,
        "max_op_us": 3.0,
        "opens_within_cap": True,
        "cap_overflow_denied": True,
        "double_close_denied": True,
        "foreign_close_denied": True,
        "refcount_tracking": True,
        "deterministic_replay": True,
        "bounds_fail_closed": True,
        "trace_bounded": True,
        "finite": True,
    }


def self_test():
    thresholds = default_thresholds()
    baseline = baseline_report()
    if not validate_report(baseline, thresholds).as_dict()["ok"]:
        print("[FAIL] baseline report did not pass", file=sys.stderr)
        return 1

    mutations = [
        ("cap_overflow_accept_count", 1),
        ("foreign_close_accept_count", 1),
        ("double_close_accept_count", 1),
        ("unknown_close_accept_count", 1),
        ("replay_mismatch_count", 1),
        ("contract_cases_passed", 99.9),
        ("contract_cases_ok", 99),
        ("contract_cases_total", 0),
        ("open_allowed", 0),
        ("open_cap_denied", 0),
        ("dup_allowed", 0),
        ("close_allowed", 0),
        ("trace_records", 0),
        ("mean_op_us", -1.0),
        ("max_op_us", -1.0),
        ("opens_within_cap", False),
        ("cap_overflow_denied", False),
        ("double_close_denied", False),
        ("foreign_close_denied", False),
        ("refcount_tracking", False),
        ("deterministic_replay", False),
        ("bounds_fail_closed", False),
        ("trace_bounded", False),
        ("finite", False),
    ]
    failures = 0
    for key, value in mutations:
        candidate = dict(baseline)
        candidate[key] = value
        result = validate_report(candidate, thresholds).as_dict()
        if result["ok"]:
            print("[FAIL] mutation accepted: %s=%r" % (key, value),
                  file=sys.stderr)
            failures += 1

    malformed = [
        "{not json",
        '{"schema":"%s","contract_cases_passed":NaN}' % SCHEMA,
        json.dumps({"schema": SCHEMA}),
        json.dumps([1, 2, 3]),
    ]
    for text in malformed:
        try:
            parsed = strict_loads(text)
            ok = validate_report(parsed, thresholds).as_dict()["ok"]
            if ok:
                print("[FAIL] malformed report accepted: %s" % text,
                      file=sys.stderr)
                failures += 1
        except (ValueError, json.JSONDecodeError):
            pass

    if failures:
        print("[FAIL] self-test failures: %d" % failures, file=sys.stderr)
        return 1
    print("[PASS] fd-table gate self-test: %d mutations rejected" %
          len(mutations))
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_fd_table")
    parser.add_argument("--max-cap-overflow-accept", type=int, default=0)
    parser.add_argument("--max-foreign-close-accept", type=int, default=0)
    parser.add_argument("--max-double-close-accept", type=int, default=0)
    parser.add_argument("--max-unknown-close-accept", type=int, default=0)
    parser.add_argument("--max-replay-mismatch", type=int, default=0)
    parser.add_argument("--min-contract-percent", type=float, default=100.0)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--min-open-allowed", type=int, default=1)
    parser.add_argument("--min-open-cap-denied", type=int, default=1)
    parser.add_argument("--min-dup-allowed", type=int, default=1)
    parser.add_argument("--min-close-allowed", type=int, default=1)
    parser.add_argument("--min-trace-records", type=int, default=1)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    thresholds = {
        "max_cap_overflow_accept": args.max_cap_overflow_accept,
        "max_foreign_close_accept": args.max_foreign_close_accept,
        "max_double_close_accept": args.max_double_close_accept,
        "max_unknown_close_accept": args.max_unknown_close_accept,
        "max_replay_mismatch": args.max_replay_mismatch,
        "min_contract_percent": args.min_contract_percent,
        "min_contract_cases": args.min_contract_cases,
        "min_open_allowed": args.min_open_allowed,
        "min_open_cap_denied": args.min_open_cap_denied,
        "min_dup_allowed": args.min_dup_allowed,
        "min_close_allowed": args.min_close_allowed,
        "min_trace_records": args.min_trace_records,
    }
    for key, value in thresholds.items():
        if value < 0:
            print("ERROR: threshold %s must be non-negative" % key,
                  file=sys.stderr)
            return 2

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        print("ERROR: test binary '%s' is missing or not executable" %
              args.binary, file=sys.stderr)
        return 2

    try:
        proc = subprocess.run([args.binary], capture_output=True, text=True,
                              timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("ERROR: cannot run '%s': %s" % (args.binary, exc),
              file=sys.stderr)
        return 2

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    sanitizer = sanitizer_hit(combined)
    report = parse_report(combined)
    result = validate_report(report, thresholds)
    payload = result.as_dict()
    payload["binary_exit"] = proc.returncode
    payload["sanitizer_marker"] = sanitizer

    if sanitizer is not None:
        payload["failures"].append("sanitizer marker present: %s" % sanitizer)
        payload["ok"] = False
    if proc.returncode != 0:
        payload["failures"].append("test binary exited %d" % proc.returncode)
        payload["ok"] = False

    if args.json_out:
        write_json_atomic(args.json_out, payload)

    print(combined.rstrip())
    if payload["ok"]:
        print("[PASS] fd-table gate: cap-overflow=0 foreign-close=0 "
              "double-close=0 replay-mismatch=0 contract=100%")
        return 0
    for failure in payload["failures"]:
        print("[FAIL] %s" % failure, file=sys.stderr)
    print("[FAIL] fd-table gate rejected the report", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
