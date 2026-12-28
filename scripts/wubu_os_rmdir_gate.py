#!/usr/bin/env python3
"""WuBu Gate: wubuos harness-mediated directory removal policy.

Runs the C contract suite (test_wubu_os_rmdir), parses its
WUBU_OS_RMDIR_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * outside_rmdir_accept_count == 0
  * cross_task_rmdir_accept_count == 0
  * nonempty_rmdir_accept_count == 0
  * contract_cases_passed == contract_cases_total (100%)
  * outside, cross-task and non-empty probes all exercised
  * owned empty directory removal allowed at least once
  * determinism_diffs == 0 and every required metric present and finite

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_rmdir_gate/1"
RESULT_SCHEMA = "wubu.os_rmdir_gate_result/1"
MARKER = "WUBU_OS_RMDIR_GATE_JSON "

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
    "outside_rmdir_attempts",
    "outside_rmdir_accept_count",
    "cross_task_rmdir_attempts",
    "cross_task_rmdir_accept_count",
    "nonempty_rmdir_attempts",
    "nonempty_rmdir_accept_count",
    "allowed_rmdir_count",
    "denied_rmdir_count",
    "trace_records",
    "trace_digest",
    "journal_records",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "allow_owned_empty",
    "deny_outside_view",
    "deny_dotdot",
    "deny_cross_task",
    "deny_nonempty",
    "deny_symlink_escape",
    "deny_unowned",
    "deny_missing",
    "deterministic_trace",
    "jsonl_trace_export",
)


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
        if key == "finite":
            if not isinstance(value, bool):
                gate.fail("metric finite must be boolean")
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
    gate.check("outside_rmdir_accept_count",
               metrics.get("outside_rmdir_accept_count"), 0, "==",
               present("outside_rmdir_accept_count") and
               val("outside_rmdir_accept_count") == 0)
    gate.check("outside_rmdir_attempts", metrics.get("outside_rmdir_attempts"),
               args.min_outside_attempts, ">=",
               present("outside_rmdir_attempts") and
               val("outside_rmdir_attempts") >= args.min_outside_attempts)
    gate.check("cross_task_rmdir_accept_count",
               metrics.get("cross_task_rmdir_accept_count"), 0, "==",
               present("cross_task_rmdir_accept_count") and
               val("cross_task_rmdir_accept_count") == 0)
    gate.check("cross_task_rmdir_attempts",
               metrics.get("cross_task_rmdir_attempts"),
               args.min_cross_task_attempts, ">=",
               present("cross_task_rmdir_attempts") and
               val("cross_task_rmdir_attempts") >= args.min_cross_task_attempts)
    gate.check("nonempty_rmdir_accept_count",
               metrics.get("nonempty_rmdir_accept_count"), 0, "==",
               present("nonempty_rmdir_accept_count") and
               val("nonempty_rmdir_accept_count") == 0)
    gate.check("nonempty_rmdir_attempts",
               metrics.get("nonempty_rmdir_attempts"),
               args.min_nonempty_attempts, ">=",
               present("nonempty_rmdir_attempts") and
               val("nonempty_rmdir_attempts") >= args.min_nonempty_attempts)
    gate.check("allowed_rmdir_count", metrics.get("allowed_rmdir_count"), 1,
               ">=",
               present("allowed_rmdir_count") and
               val("allowed_rmdir_count") >= 1)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1)
    gate.check("journal_records", metrics.get("journal_records"),
               metrics.get("trace_records"), "==",
               present("journal_records") and present("trace_records") and
               val("journal_records") == val("trace_records"))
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "config": {"max_owned_dirs": 8, "max_trace_records": 64},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 40),
            "contract_cases_passed": max(args.min_contract_cases, 40),
            "contract_cases_pass_pct": 100.0,
            "outside_rmdir_attempts": max(args.min_outside_attempts, 3),
            "outside_rmdir_accept_count": 0,
            "cross_task_rmdir_attempts": max(args.min_cross_task_attempts, 1),
            "cross_task_rmdir_accept_count": 0,
            "nonempty_rmdir_attempts": max(args.min_nonempty_attempts, 1),
            "nonempty_rmdir_accept_count": 0,
            "allowed_rmdir_count": 2,
            "denied_rmdir_count": 6,
            "trace_records": 8,
            "journal_records": 8,
            "trace_digest": 987654321,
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
        if path in doc["metrics"]:
            doc["metrics"][path] = value
        elif path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("outside_rmdir_accept_count", 1, "outside rmdir allowed")
    mutate("outside_rmdir_attempts", 0, "no outside probes")
    mutate("cross_task_rmdir_accept_count", 1, "cross-task rmdir allowed")
    mutate("cross_task_rmdir_attempts", 0, "no cross-task probes")
    mutate("nonempty_rmdir_accept_count", 1, "nonempty rmdir allowed")
    mutate("nonempty_rmdir_attempts", 0, "no nonempty probes")
    mutate("allowed_rmdir_count", 0, "no benign allow")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("journal_records", 3, "journal mismatch")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("deny_symlink_escape", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["outside_rmdir_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-rmdir self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-rmdir self-test PASS: 16 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS harness-mediated directory removal gate")
    parser.add_argument("--binary", default="./test_wubu_os_rmdir")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-outside-attempts", type=int, default=3)
    parser.add_argument("--min-cross-task-attempts", type=int, default=1)
    parser.add_argument("--min-nonempty-attempts", type=int, default=1)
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
                gate.fail("no WUBU_OS_RMDIR_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" % (report.get("schema"),))
        metrics = report.get("metrics") if isinstance(
            report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(
            report.get("fixtures"), dict) else {}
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
            "min_outside_attempts": args.min_outside_attempts,
            "min_cross_task_attempts": args.min_cross_task_attempts,
            "min_nonempty_attempts": args.min_nonempty_attempts,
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
            with open(args.json_out, "w", encoding="utf-8") as fp:
                json.dump(result, fp, indent=2, sort_keys=True)
                fp.write("\n")
        except OSError as exc:
            gate.fail("failed to write json-out: %s" % exc)
            result["passed"] = False

    for failure in gate.failures:
        print("FAIL: " + failure, file=sys.stderr)
    print(json.dumps(result["metrics"], sort_keys=True))
    print("gate-rmdir %s" % ("PASS" if result["passed"] else "FAIL"))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
