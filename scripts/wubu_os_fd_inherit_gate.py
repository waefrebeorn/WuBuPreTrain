#!/usr/bin/env python3
"""WuBu Gate: wubuos descriptor-inheritance control.

Runs the C contract suite (test_wubu_os_fd_inherit), parses its
WUBU_OS_FD_INHERIT_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * forbidden_inherit_accept_count == 0 (no unlisted descriptor reached a child)
  * cross_task_inherit_accept_count == 0 (no foreign-task descriptor reached a child)
  * contract_cases_passed == contract_cases_total (100%)
  * contract_cases_pass_pct == 100.0
  * forbidden/cross-task attempts actually exercised
  * a forbidden descriptor that would remain open fails closed (ELEAK)
  * a real fork/exec child was launched and a forbidden descriptor was observed
    closed in the child
  * deterministic trace digest, NDJSON journal parity and finite metrics

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_fd_inherit_gate/1"
RESULT_SCHEMA = "wubu.os_fd_inherit_gate_result/1"
MARKER = "WUBU_OS_FD_INHERIT_GATE_JSON "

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
    "forbidden_inherit_attempts",
    "forbidden_inherit_closed",
    "forbidden_inherit_leak_detected",
    "forbidden_inherit_accept_count",
    "cross_task_inherit_attempts",
    "cross_task_inherit_closed",
    "cross_task_inherit_accept_count",
    "cross_task_pass_rejected",
    "fail_closed_count",
    "real_child_launches",
    "real_child_allowed_present",
    "real_child_forbidden_leaks",
    "trace_records",
    "trace_digest",
    "determinism_diffs",
    "journal_records",
    "journal_file_records",
    "finite",
)

REQUIRED_FIXTURES = (
    "plan_compile",
    "allowed_descriptor_inherited",
    "unlisted_descriptor_closed",
    "cross_task_descriptor_closed",
    "cross_task_pass_rejected",
    "leak_fails_closed",
    "invalid_rejected",
    "duplicate_rejected",
    "bound_rejected",
    "trace_recorded",
    "journal_file_written",
    "trace_deterministic",
    "real_child_isolation",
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
    gate.check("forbidden_inherit_accept_count",
               metrics.get("forbidden_inherit_accept_count"),
               args.max_forbidden_accepts, "==",
               present("forbidden_inherit_accept_count") and
               val("forbidden_inherit_accept_count") == args.max_forbidden_accepts)
    gate.check("cross_task_inherit_accept_count",
               metrics.get("cross_task_inherit_accept_count"),
               args.max_cross_task_accepts, "==",
               present("cross_task_inherit_accept_count") and
               val("cross_task_inherit_accept_count") == args.max_cross_task_accepts)
    gate.check("forbidden_inherit_attempts",
               metrics.get("forbidden_inherit_attempts"),
               args.min_forbidden_attempts, ">=",
               present("forbidden_inherit_attempts") and
               val("forbidden_inherit_attempts") >= args.min_forbidden_attempts)
    gate.check("cross_task_inherit_attempts",
               metrics.get("cross_task_inherit_attempts"),
               args.min_cross_task_attempts, ">=",
               present("cross_task_inherit_attempts") and
               val("cross_task_inherit_attempts") >= args.min_cross_task_attempts)
    gate.check("cross_task_pass_rejected",
               metrics.get("cross_task_pass_rejected"), 1, ">=",
               present("cross_task_pass_rejected") and
               val("cross_task_pass_rejected") >= 1)
    gate.check("fail_closed_count", metrics.get("fail_closed_count"),
               args.min_fail_closed, ">=",
               present("fail_closed_count") and
               val("fail_closed_count") >= args.min_fail_closed)
    gate.check("forbidden_inherit_leak_detected",
               metrics.get("forbidden_inherit_leak_detected"), 1, ">=",
               present("forbidden_inherit_leak_detected") and
               val("forbidden_inherit_leak_detected") >= 1)
    gate.check("real_child_launches", metrics.get("real_child_launches"), 1, ">=",
               present("real_child_launches") and
               val("real_child_launches") >= 1)
    gate.check("real_child_allowed_present",
               metrics.get("real_child_allowed_present"), 1, ">=",
               present("real_child_allowed_present") and
               val("real_child_allowed_present") >= 1)
    gate.check("real_child_forbidden_leaks",
               metrics.get("real_child_forbidden_leaks"), 0, "==",
               present("real_child_forbidden_leaks") and
               val("real_child_forbidden_leaks") == 0)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0)
    gate.check("journal_records", metrics.get("journal_records"), 1, ">=",
               present("journal_records") and val("journal_records") >= 1)
    gate.check("journal_file_records", metrics.get("journal_file_records"),
               metrics.get("journal_records"), "==",
               present("journal_file_records") and
               present("journal_records") and
               val("journal_file_records") == val("journal_records"))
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
    return {
        "schema": SCHEMA,
        "config": {"task_id": 7, "other_task": 9},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 40),
            "contract_cases_passed": max(args.min_contract_cases, 40),
            "contract_cases_pass_pct": 100.0,
            "forbidden_inherit_attempts": max(args.min_forbidden_attempts, 8),
            "forbidden_inherit_closed": 4,
            "forbidden_inherit_leak_detected": 1,
            "forbidden_inherit_accept_count": 0,
            "cross_task_inherit_attempts": max(args.min_cross_task_attempts, 6),
            "cross_task_inherit_closed": 2,
            "cross_task_inherit_accept_count": 0,
            "cross_task_pass_rejected": 2,
            "fail_closed_count": max(args.min_fail_closed, 2),
            "real_child_launches": 1,
            "real_child_allowed_present": 1,
            "real_child_forbidden_leaks": 0,
            "trace_records": 7,
            "trace_digest": 123456789,
            "determinism_diffs": 0,
            "journal_records": 3,
            "journal_file_records": 3,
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
        return doc

    mutate("forbidden_inherit_accept_count", 1, "forbidden descriptor accepted")
    mutate("cross_task_inherit_accept_count", 1, "cross-task descriptor accepted")
    mutate("contract_cases_passed", args.min_contract_cases - 1, "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("forbidden_inherit_attempts", 0, "no forbidden probes")
    mutate("cross_task_inherit_attempts", 0, "no cross-task probes")
    mutate("cross_task_pass_rejected", 0, "cross-task pass not rejected")
    mutate("fail_closed_count", 0, "no fail-closed exercise")
    mutate("forbidden_inherit_leak_detected", 0, "no leak detection")
    mutate("real_child_launches", 0, "no real child launch")
    mutate("real_child_allowed_present", 0, "allowed descriptor not inherited")
    mutate("real_child_forbidden_leaks", 1, "forbidden leak in real child")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("journal_file_records", 2, "journal file mismatch")
    mutate("finite", False, "non-finite")
    mutate("real_child_isolation", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["forbidden_inherit_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["leak_fails_closed"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-fd-inherit self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-fd-inherit self-test PASS: 20 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS descriptor-inheritance control gate")
    parser.add_argument("--binary", default="./test_wubu_os_fd_inherit")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-forbidden-attempts", type=int, default=4)
    parser.add_argument("--min-cross-task-attempts", type=int, default=2)
    parser.add_argument("--min-fail-closed", type=int, default=1)
    parser.add_argument("--max-forbidden-accepts", type=int, default=0)
    parser.add_argument("--max-cross-task-accepts", type=int, default=0)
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
        bin_args = ["--gate"]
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
                gate.fail("no WUBU_OS_FD_INHERIT_GATE_JSON report emitted")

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
            "min_forbidden_attempts": args.min_forbidden_attempts,
            "min_cross_task_attempts": args.min_cross_task_attempts,
            "min_fail_closed": args.min_fail_closed,
            "max_forbidden_accepts": args.max_forbidden_accepts,
            "max_cross_task_accepts": args.max_cross_task_accepts,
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
            print("gate-fd-inherit ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-fd-inherit PASS: cases=%s/%s forbidden_accept=%s "
              "cross_task_accept=%s fail_closed=%s child_leaks=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("forbidden_inherit_accept_count"),
                  metrics.get("cross_task_inherit_accept_count"),
                  metrics.get("fail_closed_count"),
                  metrics.get("real_child_forbidden_leaks")))
        return 0
    for failure in gate.failures:
        print("gate-fd-inherit FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
