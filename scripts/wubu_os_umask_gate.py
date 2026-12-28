#!/usr/bin/env python3
"""WuBu Gate: wubuos creation-mode ceiling with task umask applied.

Runs the C contract suite (test_wubu_os_umask), parses its
WUBU_OS_UMASK_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * ceiling_violations_allowed == 0 (no post-umask mode outside ceiling)
  * special_bits_allowed_without_grant == 0 (setuid/setgid/sticky fail closed)
  * out_of_range_accepted == 0 (out-of-range modes/umasks/ceilings rejected)
  * contract_cases_passed == contract_cases_total (100%)
  * benign allows, umask masking, trace digest and determinism all exercised
  * every required fixture present and satisfied

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_umask/1"
RESULT_SCHEMA = "wubu.os_umask_gate_result/1"
MARKER = "WUBU_OS_UMASK_GATE_JSON "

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
    "ceiling_violations_attempted",
    "ceiling_violations_allowed",
    "special_bits_attempted",
    "special_bits_allowed_without_grant",
    "out_of_range_attempted",
    "out_of_range_accepted",
    "benign_allowed",
    "masked_creates",
    "trace_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "default_cfg_valid",
    "umask_applied",
    "group_write_denied",
    "other_write_denied",
    "setuid_denied",
    "setgid_denied",
    "sticky_denied",
    "special_bits_allowed_when_granted",
    "out_of_range_rejected",
    "invalid_kind_rejected",
    "journal_recorded",
    "journal_ring_bound",
    "determinism",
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
    gate.check("ceiling_violations_allowed",
               metrics.get("ceiling_violations_allowed"), 0, "==",
               present("ceiling_violations_allowed") and
               val("ceiling_violations_allowed") == 0)
    gate.check("ceiling_violations_attempted",
               metrics.get("ceiling_violations_attempted"),
               args.min_violation_attempts, ">=",
               present("ceiling_violations_attempted") and
               val("ceiling_violations_attempted") >= args.min_violation_attempts)
    gate.check("special_bits_allowed_without_grant",
               metrics.get("special_bits_allowed_without_grant"), 0, "==",
               present("special_bits_allowed_without_grant") and
               val("special_bits_allowed_without_grant") == 0)
    gate.check("special_bits_attempted", metrics.get("special_bits_attempted"),
               args.min_special_attempts, ">=",
               present("special_bits_attempted") and
               val("special_bits_attempted") >= args.min_special_attempts)
    gate.check("out_of_range_accepted",
               metrics.get("out_of_range_accepted"), 0, "==",
               present("out_of_range_accepted") and
               val("out_of_range_accepted") == 0)
    gate.check("out_of_range_attempted", metrics.get("out_of_range_attempted"),
               args.min_range_attempts, ">=",
               present("out_of_range_attempted") and
               val("out_of_range_attempted") >= args.min_range_attempts)
    gate.check("benign_allowed", metrics.get("benign_allowed"), 1, ">=",
               present("benign_allowed") and val("benign_allowed") >= 1)
    gate.check("masked_creates", metrics.get("masked_creates"), 1, ">=",
               present("masked_creates") and val("masked_creates") >= 1)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0)
    gate.check("finite", metrics.get("finite"), True, "==",
               metrics.get("finite") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("planted fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    cases = max(args.min_contract_cases, 40)
    return {
        "schema": SCHEMA,
        "metrics": {
            "contract_cases_total": cases,
            "contract_cases_passed": cases,
            "contract_cases_pass_pct": 100.0,
            "ceiling_violations_attempted": max(args.min_violation_attempts, 8),
            "ceiling_violations_allowed": 0,
            "special_bits_attempted": max(args.min_special_attempts, 3),
            "special_bits_allowed_without_grant": 0,
            "out_of_range_attempted": max(args.min_range_attempts, 4),
            "out_of_range_accepted": 0,
            "benign_allowed": 5,
            "masked_creates": 3,
            "trace_records": 4,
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
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)
        return doc

    mutate("ceiling_violations_allowed", 1, "ceiling violation allowed")
    mutate("ceiling_violations_attempted", 0, "no violation probes")
    mutate("special_bits_allowed_without_grant", 1, "special bit allowed")
    mutate("special_bits_attempted", 0, "no special probes")
    mutate("out_of_range_accepted", 1, "out-of-range accepted")
    mutate("out_of_range_attempted", 0, "no range probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1, "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_allowed", 0, "no benign allow")
    mutate("masked_creates", 0, "umask never applied")
    mutate("trace_records", 0, "no trace records")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("group_write_denied", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["ceiling_violations_allowed"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["setuid_denied"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-umask self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-umask self-test PASS: 18 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS creation-mode ceiling with task umask gate")
    parser.add_argument("--binary", default="./test_wubu_os_umask")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-violation-attempts", type=int, default=8)
    parser.add_argument("--min-special-attempts", type=int, default=3)
    parser.add_argument("--min-range-attempts", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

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
                gate.fail("no WUBU_OS_UMASK_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" % (report.get("schema"),))
        metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(report.get("fixtures"), dict) else {}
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
            "min_violation_attempts": args.min_violation_attempts,
            "min_special_attempts": args.min_special_attempts,
            "min_range_attempts": args.min_range_attempts,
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
                json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-umask ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-umask PASS: cases=%s/%s ceiling_violations=%s "
              "special_bits=%s out_of_range=%s masked=%s trace=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("ceiling_violations_allowed"),
                  metrics.get("special_bits_allowed_without_grant"),
                  metrics.get("out_of_range_accepted"),
                  metrics.get("masked_creates"),
                  metrics.get("trace_records")))
        return 0
    for failure in gate.failures:
        print("gate-umask FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())