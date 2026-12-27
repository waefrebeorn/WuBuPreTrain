#!/usr/bin/env python3
"""WuBu Gate: wubuos per-task token quota contract gate.

Runs the C gate binary (test_wubu_os_token_quota), parses its
WUBU_OS_TOKEN_QUOTA_GATE_JSON report, and enforces the contract bars:

  * over_budget_accept_count == 0   (no over-budget charge was accepted)
  * limit_overshoot_count == 0      (used never exceeded the task budget)
  * contract_cases_passed == 100%   (every contract case passes)
  * determinism_diffs == 0          (identical replays produce identical trace)

The gate also requires every fixture to be true and every threshold is a CLI
flag; nothing is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_token_quota_gate"
RESULT_SCHEMA = "wubu.os_token_quota_gate_result"
MARKER = "WUBU_OS_TOKEN_QUOTA_GATE_JSON "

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
    "contract_cases_passed_count",
    "over_budget_accept_count",
    "limit_overshoot_count",
    "determinism_diffs",
    "trace_entries",
    "trace_truncations",
    "finite",
)

REQUIRED_FIXTURES = (
    "config_validation",
    "charge_within_budget_accepted",
    "over_budget_charge_denied",
    "repeated_charges_bounded",
    "exhaustion_sticky_until_reset",
    "billed_compute_accounted",
    "overflow_denied",
    "preflight_no_mutation",
    "deterministic_decision_trace",
    "trace_bounded",
    "trace_export_deterministic",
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
            report = _strict_loads(payload)
        except ValueError:
            continue
        if isinstance(report, dict):
            return report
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
    """Validate a parsed C gate report against CLI thresholds."""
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

    for name in REQUIRED_METRICS:
        if name not in metrics:
            gate.fail("missing metric: %s" % name)
            continue
        value = metrics[name]
        if name in BOOL_METRICS:
            gate.check(name, value, True, "==", value is True)
        elif not _is_finite_number(value):
            gate.fail("non-finite metric %s: %r" % (name, value))

    if not any("missing metric" in f for f in gate.failures):
        gate.check("contract_cases_total", metrics.get("contract_cases_total"),
                   args.min_contract_cases, ">=",
                   metrics.get("contract_cases_total", 0) >= args.min_contract_cases)
        pct = metrics.get("contract_cases_passed")
        gate.check("contract_cases_passed", pct, 100.0, "==",
                   _is_finite_number(pct) and abs(float(pct) - 100.0) <= 1e-9)
        passed_count = metrics.get("contract_cases_passed_count")
        total = metrics.get("contract_cases_total")
        gate.check("contract_cases_passed_count", passed_count, total, "==",
                   passed_count == total)
        gate.check("over_budget_accept_count",
                   metrics.get("over_budget_accept_count"), 0, "==",
                   metrics.get("over_budget_accept_count") == 0)
        gate.check("limit_overshoot_count",
                   metrics.get("limit_overshoot_count"), 0, "==",
                   metrics.get("limit_overshoot_count") == 0)
        gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
                   metrics.get("determinism_diffs") == 0)
        gate.check("trace_entries", metrics.get("trace_entries"),
                   args.min_trace_entries, ">=",
                   metrics.get("trace_entries", 0) >= args.min_trace_entries)

    for name in REQUIRED_FIXTURES:
        if name not in fixtures:
            gate.fail("missing fixture: %s" % name)
        else:
            gate.check("fixture_" + name, fixtures[name], True, "==",
                       fixtures[name] is True)

    if report.get("passed") is not True:
        gate.fail("report passed flag is not true")
    return gate


def _run_binary(binary, argv, timeout):
    try:
        proc = subprocess.run([binary] + argv, capture_output=True,
                              text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def _good_report(args):
    return {
        "schema": SCHEMA,
        "metrics": {
            "contract_cases_total": float(args.min_contract_cases),
            "contract_cases_passed": 100.0,
            "contract_cases_passed_count": float(args.min_contract_cases),
            "over_budget_accept_count": 0,
            "limit_overshoot_count": 0,
            "determinism_diffs": 0,
            "trace_entries": float(args.min_trace_entries),
            "trace_truncations": 1,
            "finite": True,
        },
        "fixtures": {name: True for name in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args).failures:
        failures.append("good report unexpectedly rejected: %s" %
                        validate_report(good, args).failures)

    def mutate(key, value, label):
        doc = json.loads(json.dumps(good))
        doc["metrics"][key] = value
        if not validate_report(doc, args).failures:
            failures.append("accepted mutation: %s" % label)

    mutate("over_budget_accept_count", 1, "over-budget accept")
    mutate("limit_overshoot_count", 1, "limit overshoot")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("contract_cases_passed", 99.0, "incomplete contract pass rate")
    mutate("contract_cases_passed_count",
           float(args.min_contract_cases - 1), "missing contract case")
    mutate("contract_cases_total", 0, "zero contract cases")
    mutate("trace_entries", 0, "zero trace entries")
    mutate("finite", False, "non-finite report")

    doc = json.loads(json.dumps(good))
    doc["fixtures"]["over_budget_charge_denied"] = False
    if not validate_report(doc, args).failures:
        failures.append("accepted failed fixture")

    doc = json.loads(json.dumps(good))
    doc["passed"] = False
    if not validate_report(doc, args).failures:
        failures.append("accepted failed report flag")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["over_budget_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("accepted missing metric")

    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("accepted non-finite metric")

    if failures:
        for failure in failures:
            print("gate self-test FAIL: " + failure, file=sys.stderr)
        return 1

    print("gate self-test PASS: planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS per-task token quota contract gate")
    parser.add_argument("--binary", default="./test_wubu_os_token_quota")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-trace-entries", type=int, default=6)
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
                gate.fail("no WUBU_OS_TOKEN_QUOTA_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        metrics = report.get("metrics") if isinstance(report.get("metrics"),
                                                      dict) else {}
        fixtures = report.get("fixtures") if isinstance(report.get("fixtures"),
                                                        dict) else {}
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_contract_cases": args.min_contract_cases,
            "min_trace_entries": args.min_trace_entries,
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
            print("gate ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate PASS: contract_cases_pct=%.2f%% total=%s "
              "over_budget_accept=%s limit_overshoot=%s determinism_diffs=%s "
              "trace_entries=%s" % (
                  float(metrics.get("contract_cases_passed", float("nan"))),
                  metrics.get("contract_cases_total"),
                  metrics.get("over_budget_accept_count"),
                  metrics.get("limit_overshoot_count"),
                  metrics.get("determinism_diffs"),
                  metrics.get("trace_entries")))
        return 0
    for failure in gate.failures:
        print("gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
