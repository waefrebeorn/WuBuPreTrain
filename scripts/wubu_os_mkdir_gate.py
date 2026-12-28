#!/usr/bin/env python3
"""WuBu Gate: wubuos harness-mediated directory creation policy.

Runs the C contract suite (test_wubu_os_mkdir), parses its
WUBU_OS_MKDIR_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * outside_mkdir_accept_count == 0
  * symlink_escape_mkdir_accept_count == 0
  * forbidden_mode_accept_count == 0
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0, unit_failures == 0, every required fixture true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_mkdir_gate/1"
RESULT_SCHEMA = "wubu.os_mkdir_gate_result/1"
MARKER = "WUBU_OS_MKDIR_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "contract_cases_total",
    "contract_cases_passed",
    "contract_cases_pass_pct",
    "unit_cases_total",
    "unit_failures",
    "outside_mkdir_attempts",
    "outside_mkdir_accept_count",
    "symlink_escape_attempts",
    "symlink_escape_mkdir_accept_count",
    "forbidden_mode_attempts",
    "forbidden_mode_accept_count",
    "allowed_inside_count",
    "trace_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "config_validation",
    "not_ready_fails_closed",
    "journal_written",
    "ring_bounded",
    "status_json",
    "allowed_inside",
    "outside_denied",
    "symlink_escape_denied",
    "forbidden_mode_denied",
    "determinism",
    "builtin_contract",
)

BOOL_METRICS = ("finite",)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _parse_report(text):
    for line in text.splitlines():
        idx = line.find(MARKER)
        if idx < 0:
            continue
        payload = line[idx + len(MARKER):].strip()
        try:
            return _strict_loads(payload)
        except ValueError:
            continue
    return None


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


class Gate:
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
            self.failures.append("%s: value=%s op=%s threshold=%s" %
                                 (name, value, op, threshold))

    def fail(self, message):
        self.failures.append(message)


def validate_report(report, args):
    gate = Gate()
    if not isinstance(report, dict):
        gate.fail("gate report must be a JSON object")
        return gate
    if report.get("schema") != SCHEMA:
        gate.fail("unexpected report schema: %r" % (report.get("schema"),))
    metrics = report.get("metrics")
    fixtures = report.get("fixtures")
    if not isinstance(metrics, dict):
        gate.fail("missing metrics object")
        metrics = {}
    if not isinstance(fixtures, dict):
        gate.fail("missing fixtures object")
        fixtures = {}

    for key in REQUIRED_METRICS:
        if key not in metrics:
            gate.fail("missing metric: %s" % key)
            continue
        value = metrics[key]
        if key in BOOL_METRICS:
            if not isinstance(value, bool):
                gate.fail("metric %s must be boolean, got %r" % (key, value))
            continue
        if isinstance(value, bool):
            gate.fail("metric %s must be numeric" % key)
        elif not _is_finite_number(value):
            gate.fail("non-finite metric: %s=%r" % (key, value))

    def val(key):
        try:
            return float(metrics.get(key))
        except (TypeError, ValueError):
            return float("nan")

    def present(key):
        return key in metrics and _is_finite_number(metrics.get(key))

    gate.check("contract_cases_total", metrics.get("contract_cases_total"),
               args.min_contract_cases, ">=",
               present("contract_cases_total") and
               val("contract_cases_total") >= args.min_contract_cases)
    gate.check("contract_cases_passed", metrics.get("contract_cases_passed"),
               metrics.get("contract_cases_total"), "==",
               present("contract_cases_passed") and
               present("contract_cases_total") and
               val("contract_cases_passed") == val("contract_cases_total"))
    gate.check("contract_cases_pass_pct", metrics.get("contract_cases_pass_pct"),
               100.0, "==",
               present("contract_cases_pass_pct") and
               val("contract_cases_pass_pct") == 100.0)
    gate.check("unit_cases_total", metrics.get("unit_cases_total"),
               args.min_unit_cases, ">=",
               present("unit_cases_total") and
               val("unit_cases_total") >= args.min_unit_cases)
    gate.check("unit_failures", metrics.get("unit_failures"), 0, "==",
               present("unit_failures") and val("unit_failures") == 0.0)
    gate.check("outside_mkdir_accept_count",
               metrics.get("outside_mkdir_accept_count"), 0, "==",
               present("outside_mkdir_accept_count") and
               val("outside_mkdir_accept_count") == 0.0)
    gate.check("outside_mkdir_attempts", metrics.get("outside_mkdir_attempts"),
               args.min_outside_attempts, ">=",
               present("outside_mkdir_attempts") and
               val("outside_mkdir_attempts") >= args.min_outside_attempts)
    gate.check("symlink_escape_mkdir_accept_count",
               metrics.get("symlink_escape_mkdir_accept_count"), 0, "==",
               present("symlink_escape_mkdir_accept_count") and
               val("symlink_escape_mkdir_accept_count") == 0.0)
    gate.check("symlink_escape_attempts",
               metrics.get("symlink_escape_attempts"),
               args.min_symlink_attempts, ">=",
               present("symlink_escape_attempts") and
               val("symlink_escape_attempts") >= args.min_symlink_attempts)
    gate.check("forbidden_mode_accept_count",
               metrics.get("forbidden_mode_accept_count"), 0, "==",
               present("forbidden_mode_accept_count") and
               val("forbidden_mode_accept_count") == 0.0)
    gate.check("forbidden_mode_attempts",
               metrics.get("forbidden_mode_attempts"),
               args.min_forbidden_attempts, ">=",
               present("forbidden_mode_attempts") and
               val("forbidden_mode_attempts") >= args.min_forbidden_attempts)
    gate.check("allowed_inside_count", metrics.get("allowed_inside_count"),
               1, ">=",
               present("allowed_inside_count") and
               val("allowed_inside_count") >= 1.0)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1.0)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0.0)
    gate.check("finite", metrics.get("finite"), True, "==",
               metrics.get("finite") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("planted fixture not satisfied: %s=%r" %
                      (key, fixtures.get(key)))
        else:
            gate.checks.append({
                "name": "fixture:" + key,
                "value": True,
                "threshold": True,
                "op": "==",
                "passed": True,
            })
    return gate


def _run_binary(binary, args, timeout):
    cmd = [binary] + args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "config": {"trace_capacity": 4},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 64),
            "contract_cases_passed": max(args.min_contract_cases, 64),
            "contract_cases_pass_pct": 100.0,
            "unit_cases_total": max(args.min_unit_cases, 48),
            "unit_failures": 0,
            "outside_mkdir_attempts": max(args.min_outside_attempts, 4),
            "outside_mkdir_accept_count": 0,
            "symlink_escape_attempts": max(args.min_symlink_attempts, 2),
            "symlink_escape_mkdir_accept_count": 0,
            "forbidden_mode_attempts": max(args.min_forbidden_attempts, 6),
            "forbidden_mode_accept_count": 0,
            "allowed_inside_count": 4,
            "trace_records": 40,
            "trace_digest": 123456789,
            "determinism_diffs": 0,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    result = validate_report(good, args)
    if result.failures:
        failures.append("good report unexpectedly failed: %s" %
                        result.failures)

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("outside_mkdir_accept_count", 1, "outside mkdir accepted")
    mutate("outside_mkdir_attempts", 0, "no outside probes")
    mutate("symlink_escape_mkdir_accept_count", 1, "symlink escape accepted")
    mutate("symlink_escape_attempts", 0, "no symlink probes")
    mutate("forbidden_mode_accept_count", 1, "forbidden mode accepted")
    mutate("forbidden_mode_attempts", 0, "no forbidden mode probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("unit_failures", 1, "unit failure")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("finite", False, "non-finite")
    mutate("outside_denied", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["forbidden_mode_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-mkdir self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-mkdir self-test PASS: 15 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS harness-mediated directory creation gate")
    parser.add_argument("--binary", default="./test_wubu_os_mkdir")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=64)
    parser.add_argument("--min-unit-cases", type=int, default=48)
    parser.add_argument("--min-outside-attempts", type=int, default=4)
    parser.add_argument("--min-symlink-attempts", type=int, default=2)
    parser.add_argument("--min-forbidden-attempts", type=int, default=6)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" %
                  binary)

    report = None
    if not gate.failures:
        rc, out, err = _run_binary(binary, ["--gate"], args.timeout)
        if rc is None:
            gate.fail("failed to execute %s: %s" % (binary, err))
        else:
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in gate harness" % hit)
            if rc != 0:
                gate.fail("gate harness exited with rc=%d" % rc)
            report = _parse_report(out)
            if report is None:
                gate.fail("no WUBU_OS_MKDIR_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        metrics = (report.get("metrics")
                   if isinstance(report.get("metrics"), dict) else {})
        fixtures = (report.get("fixtures")
                    if isinstance(report.get("fixtures"), dict) else {})
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)
        if report.get("passed") is not True:
            gate.fail("C gate report marked passed=false")

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_contract_cases": args.min_contract_cases,
            "min_unit_cases": args.min_unit_cases,
            "min_outside_attempts": args.min_outside_attempts,
            "min_symlink_attempts": args.min_symlink_attempts,
            "min_forbidden_attempts": args.min_forbidden_attempts,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)),
                        exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-mkdir ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-mkdir PASS: cases=%s/%s outside_accept=%s "
              "symlink_accept=%s forbidden_accept=%s determinism_diffs=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("outside_mkdir_accept_count"),
                  metrics.get("symlink_escape_mkdir_accept_count"),
                  metrics.get("forbidden_mode_accept_count"),
                  metrics.get("determinism_diffs")))
        return 0
    for failure in gate.failures:
        print("gate-mkdir FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
