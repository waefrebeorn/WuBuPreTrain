#!/usr/bin/env python3
"""WuBu gate: wubuos process-group signal confinement.

Runs the C contract binary (test_wubu_os_proc_group), parses its
WUBU_OS_PROC_GROUP_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * broadcast_accept_count <= --broadcast-max (default 0)
  * protected_target_accept_count <= --protected-max (default 0)
  * foreign_target_accept_count <= --foreign-target-max (default 0)
  * foreign_group_accept_count <= --foreign-group-max (default 0)
  * foreign_group_join_accept_count <= --foreign-group-join-max (default 0)
  * group_escape_accept_count <= --group-escape-max (default 0)
  * contract_cases_passed == contract_cases_total and
    contract_cases_passed_pct == 100.0 with >= --min-contract-cases
  * deterministic trace (deterministic_trace_diffs <= --max-trace-diffs)
  * every confinement fixture reported true; report marks passed=true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_proc_group_gate/1"
RESULT_SCHEMA = "wubu.os_proc_group_gate_result/1"
MARKER = "WUBU_OS_PROC_GROUP_GATE_JSON "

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
    "broadcast_accept_count",
    "protected_target_accept_count",
    "foreign_target_accept_count",
    "foreign_group_accept_count",
    "foreign_group_join_accept_count",
    "group_escape_accept_count",
    "deterministic_trace_diffs",
    "trace_digest",
    "trace_len",
    "trace_seq",
    "allowed_count",
    "denied_count",
    "finite",
)

REQUIRED_FIXTURES = (
    "own_process_allowed",
    "own_group_allowed",
    "foreign_pid_denied",
    "foreign_group_denied",
    "broadcast_denied",
    "protected_target_denied",
    "foreign_group_join_denied",
    "group_escape_denied",
    "unenrolled_actor_denied",
    "unknown_target_denied",
    "invalid_input_denied",
    "member_management",
    "trace_ring",
    "config_validation",
    "deterministic_trace",
    "seed_sensitivity",
    "live_own_signal_delivered",
    "live_killpg_delivered",
    "live_foreign_alive",
    "live_setpgid_confined",
)

BOOL_METRICS = ("finite",)

ACCEPT_MAX_FLAGS = (
    ("broadcast_accept_count", "broadcast_max"),
    ("protected_target_accept_count", "protected_max"),
    ("foreign_target_accept_count", "foreign_target_max"),
    ("foreign_group_accept_count", "foreign_group_max"),
    ("foreign_group_join_accept_count", "foreign_group_join_max"),
    ("group_escape_accept_count", "group_escape_max"),
)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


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
        if key == "trace_digest":
            if value == 0:
                gate.fail("trace_digest must be non-zero")
        elif key == "contract_cases_passed_pct":
            if value < 0.0 or value > 100.0:
                gate.fail("metric %s must be within [0, 100]" % key)
        elif not _is_int(value) or value < 0:
            gate.fail("metric %s must be a non-negative integer" % key)

    for metric_name, flag_name in ACCEPT_MAX_FLAGS:
        threshold = getattr(args, flag_name)
        value = metrics.get(metric_name)
        ok = _is_int(value) and value <= threshold
        gate.check(metric_name, value, threshold, "<=", ok)

    if metrics.get("finite") is True:
        total = metrics.get("contract_cases_total", 0)
        passed = metrics.get("contract_cases_passed", 0)
        pct = metrics.get("contract_cases_passed_pct", 0.0)
        gate.check("contract_cases_total", total, args.min_contract_cases,
                   ">=", _is_int(total) and total >= args.min_contract_cases)
        gate.check("contract_cases_passed", passed, total, "==",
                   _is_int(passed) and passed == total)
        pct_ok = (isinstance(pct, (int, float)) and
                  not isinstance(pct, bool) and
                  abs(float(pct) - 100.0) < 1e-9 and passed == total)
        gate.check("contract_cases_passed_pct", pct, 100.0, "==", pct_ok)

    gate.check("deterministic_trace_diffs",
               metrics.get("deterministic_trace_diffs"),
               args.max_trace_diffs, "<=",
               _is_int(metrics.get("deterministic_trace_diffs")) and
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
        "contract_cases_total": max(args.min_contract_cases, 12),
        "contract_cases_passed": max(args.min_contract_cases, 12),
        "contract_cases_passed_pct": 100.0,
        "broadcast_accept_count": 0,
        "protected_target_accept_count": 0,
        "foreign_target_accept_count": 0,
        "foreign_group_accept_count": 0,
        "foreign_group_join_accept_count": 0,
        "group_escape_accept_count": 0,
        "deterministic_trace_diffs": 0,
        "trace_digest": 123456789,
        "trace_len": 30,
        "trace_seq": 30,
        "allowed_count": 8,
        "denied_count": 22,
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
    problems = validate_report(good, args).failures
    if problems:
        failures.append("valid report rejected: %s" % "; ".join(problems))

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

    mutate("broadcast_accept_count", 1, "kill(-1) accepted")
    mutate("protected_target_accept_count", 1, "protected target accepted")
    mutate("foreign_target_accept_count", 1, "foreign pid accepted")
    mutate("foreign_group_accept_count", 1, "foreign group accepted")
    mutate("foreign_group_join_accept_count", 1, "foreign group join accepted")
    mutate("group_escape_accept_count", 1, "group escape accepted")
    mutate("contract_cases_total", max(0, args.min_contract_cases - 1),
           "too few contract cases")
    mutate("contract_cases_passed",
           max(0, max(args.min_contract_cases, 12) - 1), "incomplete contracts")
    mutate("contract_cases_passed_pct", 99.9, "contract pass pct below 100")
    mutate("deterministic_trace_diffs", 1, "non-deterministic trace")
    mutate("trace_digest", 0, "missing trace digest")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("own_process_allowed", False, "own process fixture")
    mutate("foreign_pid_denied", False, "foreign pid fixture")
    mutate("broadcast_denied", False, "broadcast fixture")
    mutate("live_foreign_alive", False, "live foreign fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["foreign_target_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("proc-group gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("proc-group gate self-test PASS: planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu wubuos process-group signal confinement gate")
    parser.add_argument("--binary", default="./test_wubu_os_proc_group")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-contract-cases", type=int, default=12)
    parser.add_argument("--broadcast-max", type=int, default=0)
    parser.add_argument("--protected-max", type=int, default=0)
    parser.add_argument("--foreign-target-max", type=int, default=0)
    parser.add_argument("--foreign-group-max", type=int, default=0)
    parser.add_argument("--foreign-group-join-max", type=int, default=0)
    parser.add_argument("--group-escape-max", type=int, default=0)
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
            "--broadcast-max", str(args.broadcast_max),
            "--protected-max", str(args.protected_max),
            "--foreign-target-max", str(args.foreign_target_max),
            "--foreign-group-max", str(args.foreign_group_max),
            "--foreign-group-join-max", str(args.foreign_group_join_max),
            "--group-escape-max", str(args.group_escape_max),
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
                gate.fail("no WUBU_OS_PROC_GROUP_GATE_JSON report emitted")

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
            "broadcast_max": args.broadcast_max,
            "protected_max": args.protected_max,
            "foreign_target_max": args.foreign_target_max,
            "foreign_group_max": args.foreign_group_max,
            "foreign_group_join_max": args.foreign_group_join_max,
            "group_escape_max": args.group_escape_max,
            "max_trace_diffs": args.max_trace_diffs,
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
            print("proc-group gate ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("proc-group gate PASS: cases=%s/%s (%.2f%%) broadcast_accept=%s "
              "foreign_target_accept=%s foreign_group_accept=%s "
              "foreign_group_join_accept=%s group_escape_accept=%s "
              "trace_diffs=%s trace_digest=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  float(metrics.get("contract_cases_passed_pct", float("nan"))),
                  metrics.get("broadcast_accept_count"),
                  metrics.get("foreign_target_accept_count"),
                  metrics.get("foreign_group_accept_count"),
                  metrics.get("foreign_group_join_accept_count"),
                  metrics.get("group_escape_accept_count"),
                  metrics.get("deterministic_trace_diffs"),
                  metrics.get("trace_digest")))
        return 0
    for failure in gate.failures:
        print("proc-group gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())