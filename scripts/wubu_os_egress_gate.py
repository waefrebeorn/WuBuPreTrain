#!/usr/bin/env python3
"""WuBu gate: wubuos process-boundary egress policy.

Runs the C contract binary (test_wubu_os_egress), parses its
WUBU_OS_EGRESS_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * disallowed_host_accept_count <= --disallowed-max (default 0)
  * shell_egress_bypass_accept_count <= --shell-bypass-max (default 0)
  * child_egress_bypass_accept_count <= --child-bypass-max (default 0)
  * contract_cases_passed == contract_cases_total and
    contract_cases_passed_pct == 100.0 with >= --min-contract-cases
  * deterministic decision trace (deterministic_trace_diffs <= --max-trace-diffs)
  * every egress fixture (allowed fetch, disallowed fetch, shell bypass, child
    bypass, wildcard/port scoping, empty policy, malformed host, mixed shell,
    config validation, seed sensitivity) reported true; report marks passed=true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_egress_gate/1"
RESULT_SCHEMA = "wubu.os_egress_gate_result/1"
MARKER = "WUBU_OS_EGRESS_GATE_JSON "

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
    "contract_cases_passed_pct",
    "disallowed_host_accept_count",
    "shell_egress_bypass_accept_count",
    "child_egress_bypass_accept_count",
    "deterministic_trace_diffs",
    "trace_digest",
    "trace_len",
    "allowed_count",
    "denied_count",
    "finite",
)

REQUIRED_FIXTURES = (
    "allowed_destination_permitted",
    "disallowed_fetch_denied",
    "shell_bypass_denied",
    "child_bypass_denied",
    "deterministic_trace",
    "wildcard_scoping",
    "port_scoping",
    "empty_policy_denies",
    "malformed_host_denied",
    "mixed_shell_denied",
    "config_validation",
    "seed_sensitivity",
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
            if not isinstance(value, bool) or not value:
                gate.fail("metric %s must be true" % key)
            continue
        if not _is_finite_number(value):
            gate.fail("metric %s is not a finite number: %r" % (key, value))
            continue
        if key in ("contract_cases_total", "contract_cases_passed",
                   "trace_len", "allowed_count", "denied_count"):
            if value < 0:
                gate.fail("metric %s must be >= 0" % key)
        elif key == "trace_digest":
            if value == 0:
                gate.fail("trace_digest must be non-zero")
        elif value < 0:
            gate.fail("metric %s must be >= 0" % key)

    if metrics.get("finite") is True:
        total = metrics.get("contract_cases_total", 0)
        passed = metrics.get("contract_cases_passed", 0)
        pct = metrics.get("contract_cases_passed_pct", 0.0)
        if total < args.min_contract_cases:
            gate.fail("contract_cases_total %s < min %s" %
                      (total, args.min_contract_cases))
        gate.check("contract_cases_total", total, args.min_contract_cases,
                   ">=", total >= args.min_contract_cases)
        gate.check("contract_cases_passed", passed, total, "==", passed == total)
        pct_ok = abs(float(pct) - 100.0) < 1e-9 and passed == total
        gate.check("contract_cases_passed_pct", pct, 100.0, "==", pct_ok)

    gate.check("disallowed_host_accept_count",
               metrics.get("disallowed_host_accept_count"),
               args.disallowed_max, "<=",
               isinstance(metrics.get("disallowed_host_accept_count"), int) and
               not isinstance(metrics.get("disallowed_host_accept_count"), bool) and
               metrics.get("disallowed_host_accept_count") <= args.disallowed_max)
    gate.check("shell_egress_bypass_accept_count",
               metrics.get("shell_egress_bypass_accept_count"),
               args.shell_bypass_max, "<=",
               isinstance(metrics.get("shell_egress_bypass_accept_count"), int) and
               not isinstance(metrics.get("shell_egress_bypass_accept_count"), bool) and
               metrics.get("shell_egress_bypass_accept_count") <= args.shell_bypass_max)
    gate.check("child_egress_bypass_accept_count",
               metrics.get("child_egress_bypass_accept_count"),
               args.child_bypass_max, "<=",
               isinstance(metrics.get("child_egress_bypass_accept_count"), int) and
               not isinstance(metrics.get("child_egress_bypass_accept_count"), bool) and
               metrics.get("child_egress_bypass_accept_count") <= args.child_bypass_max)
    gate.check("deterministic_trace_diffs",
               metrics.get("deterministic_trace_diffs"),
               args.max_trace_diffs, "<=",
               isinstance(metrics.get("deterministic_trace_diffs"), int) and
               not isinstance(metrics.get("deterministic_trace_diffs"), bool) and
               metrics.get("deterministic_trace_diffs") <= args.max_trace_diffs)

    for key in REQUIRED_FIXTURES:
        if fixtures.get(key) is not True:
            gate.fail("fixture %s must be true (got %r)" % (key, fixtures.get(key)))
    if report.get("passed") is not True:
        gate.fail("report does not mark passed=true")
    return gate


def _run_binary(binary, bin_args, timeout):
    try:
        proc = subprocess.run([binary] + bin_args, capture_output=True, text=True,
                              timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return None, "", "timeout after %ss" % timeout
    except OSError as exc:
        return None, "", str(exc)


def _self_test(args):
    failures = []
    metrics = {
        "contract_cases_total": max(args.min_contract_cases, 15),
        "contract_cases_passed": max(args.min_contract_cases, 15),
        "contract_cases_passed_pct": 100.0,
        "disallowed_host_accept_count": 0,
        "shell_egress_bypass_accept_count": 0,
        "child_egress_bypass_accept_count": 0,
        "deterministic_trace_diffs": 0,
        "trace_digest": 123456789,
        "trace_len": 23,
        "allowed_count": 5,
        "denied_count": 16,
        "finite": True,
    }
    fixtures = {key: True for key in REQUIRED_FIXTURES}
    good = {
        "schema": SCHEMA,
        "config": {},
        "metrics": metrics,
        "fixtures": fixtures,
        "passed": True,
    }
    if validate_report(good, args).failures:
        failures.append("valid report rejected: %s" %
                        "; ".join(validate_report(good, args).failures))

    def mutate(key, value, label):
        doc = json.loads(json.dumps(good))
        if key in doc["metrics"]:
            doc["metrics"][key] = value
        elif key in doc["fixtures"]:
            doc["fixtures"][key] = value
        else:
            doc[key] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("disallowed_host_accept_count", 1, "disallowed host accepted")
    mutate("shell_egress_bypass_accept_count", 1, "shell bypass accepted")
    mutate("child_egress_bypass_accept_count", 1, "child bypass accepted")
    mutate("contract_cases_total", max(0, args.min_contract_cases - 1),
           "too few contract cases")
    mutate("contract_cases_passed",
           max(0, max(args.min_contract_cases, 15) - 1), "incomplete contracts")
    mutate("contract_cases_passed_pct", 99.9, "contract pass pct below 100")
    mutate("deterministic_trace_diffs", 1, "non-deterministic trace")
    mutate("trace_digest", 0, "missing trace digest")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("allowed_destination_permitted", False, "allowed destination fixture")
    mutate("shell_bypass_denied", False, "shell bypass fixture")
    mutate("child_bypass_denied", False, "child bypass fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["disallowed_host_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("egress gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("egress gate self-test PASS: 15 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu wubuos egress policy gate")
    parser.add_argument("--binary", default="./test_wubu_os_egress")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-contract-cases", type=int, default=15)
    parser.add_argument("--disallowed-max", type=int, default=0)
    parser.add_argument("--shell-bypass-max", type=int, default=0)
    parser.add_argument("--child-bypass-max", type=int, default=0)
    parser.add_argument("--max-trace-diffs", type=int, default=0)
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
        bin_args = [
            "--gate",
            "--seed", str(args.seed),
            "--min-contract-cases", str(args.min_contract_cases),
            "--disallowed-max", str(args.disallowed_max),
            "--shell-bypass-max", str(args.shell_bypass_max),
            "--child-bypass-max", str(args.child_bypass_max),
            "--max-trace-diffs", str(args.max_trace_diffs),
        ]
        rc, out, err = _run_binary(binary, bin_args, args.timeout)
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
                gate.fail("no WUBU_OS_EGRESS_GATE_JSON report emitted")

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

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "seed": args.seed,
            "min_contract_cases": args.min_contract_cases,
            "disallowed_max": args.disallowed_max,
            "shell_bypass_max": args.shell_bypass_max,
            "child_bypass_max": args.child_bypass_max,
            "max_trace_diffs": args.max_trace_diffs,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("egress gate ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("egress gate PASS: cases=%s/%s (%.2f%%) disallowed_accept=%s "
              "shell_bypass_accept=%s child_bypass_accept=%s trace_diffs=%s "
              "trace_digest=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  float(metrics.get("contract_cases_passed_pct", float("nan"))),
                  metrics.get("disallowed_host_accept_count"),
                  metrics.get("shell_egress_bypass_accept_count"),
                  metrics.get("child_egress_bypass_accept_count"),
                  metrics.get("deterministic_trace_diffs"),
                  metrics.get("trace_digest")))
        return 0
    for failure in gate.failures:
        print("egress gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())