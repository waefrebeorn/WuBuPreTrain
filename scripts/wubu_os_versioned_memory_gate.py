#!/usr/bin/env python3
"""Targeted gate: versioned agent memory with read-modify-write checks.

Runs the C contract binary (test_wubu_os_versioned_memory), parses its
WUBU_OS_VMEM_GATE_JSON report and fails loudly (exit non-zero) on any numeric
violation:

  * stale_write_accept_count == 0 (and stale writes were exercised)
  * lost_update_count == 0 (and a competing-writer conflict was exercised)
  * rollback_mismatch_count == 0 (and a rollback was accepted)
  * contract_cases_passed == contract_cases_total == contract_cases_passed_pct 100%
  * every required fixture is satisfied, every metric is present and finite

No threshold is hardcoded in the measurement body beyond the required zero
bars: the binary and seed are CLI flags.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_versioned_memory_gate/1"
RESULT_SCHEMA = "wubu.os_versioned_memory_gate_result/1"
MARKER = "WUBU_OS_VMEM_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "reads",
    "reads_hit",
    "reads_miss",
    "writes_attempted",
    "writes_accepted",
    "writes_rejected",
    "stale_write_attempt_count",
    "stale_write_accept_count",
    "lost_update_count",
    "rollback_attempt_count",
    "rollback_accept_count",
    "rollback_reject_count",
    "rollback_mismatch_count",
    "traces_recorded",
    "commits",
    "contract_cases_total",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "checks_passed",
    "checks_failed",
    "finite",
)

REQUIRED_FIXTURES = (
    "matching_version_writes",
    "stale_write_rejected",
    "concurrent_overwrite_prevented",
    "rollback_restores_prior_bytes",
    "rollback_stale_write_rejected",
    "history_bounded",
    "deterministic_replay",
    "config_and_bounds",
    "trace_export",
    "full_and_reset",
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


def validate_report(report):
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

    def num(key):
        try:
            return float(metrics.get(key))
        except (TypeError, ValueError):
            return float("nan")

    def present(key):
        return key in metrics and _is_finite_number(metrics.get(key))

    gate.check("stale_write_accept_count",
               metrics.get("stale_write_accept_count"), 0, "==",
               present("stale_write_accept_count") and
               num("stale_write_accept_count") == 0.0)
    gate.check("stale_write_attempt_count",
               metrics.get("stale_write_attempt_count"), 1, ">=",
               present("stale_write_attempt_count") and
               num("stale_write_attempt_count") >= 1.0)

    gate.check("lost_update_count",
               metrics.get("lost_update_count"), 0, "==",
               present("lost_update_count") and
               num("lost_update_count") == 0.0)
    gate.check("writes_rejected",
               metrics.get("writes_rejected"), 1, ">=",
               present("writes_rejected") and
               num("writes_rejected") >= 1.0)

    gate.check("rollback_mismatch_count",
               metrics.get("rollback_mismatch_count"), 0, "==",
               present("rollback_mismatch_count") and
               num("rollback_mismatch_count") == 0.0)
    gate.check("rollback_accept_count",
               metrics.get("rollback_accept_count"), 1, ">=",
               present("rollback_accept_count") and
               num("rollback_accept_count") >= 1.0)

    gate.check("contract_cases_passed_pct",
               metrics.get("contract_cases_passed_pct"), 100.0, "==",
               present("contract_cases_passed_pct") and
               num("contract_cases_passed_pct") == 100.0)
    gate.check("contract_cases_passed_equals_total",
               metrics.get("contract_cases_passed"),
               metrics.get("contract_cases_total"), "==",
               present("contract_cases_passed") and
               present("contract_cases_total") and
               num("contract_cases_total") >= 1.0 and
               num("contract_cases_passed") == num("contract_cases_total"))
    gate.check("checks_failed", metrics.get("checks_failed"), 0, "==",
               present("checks_failed") and num("checks_failed") == 0.0)
    gate.check("checks_passed", metrics.get("checks_passed"), 1, ">=",
               present("checks_passed") and num("checks_passed") >= 1.0)
    gate.check("finite", metrics.get("finite"), True, "==",
               metrics.get("finite") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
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


def _good_report():
    metrics = {key: 1 for key in REQUIRED_METRICS}
    metrics.update({
        "stale_write_accept_count": 0,
        "lost_update_count": 0,
        "rollback_mismatch_count": 0,
        "contract_cases_total": 10,
        "contract_cases_passed": 10,
        "contract_cases_passed_pct": 100.0,
        "checks_failed": 0,
        "finite": True,
    })
    fixtures = {key: True for key in REQUIRED_FIXTURES}
    return {"schema": SCHEMA, "metrics": metrics, "fixtures": fixtures}


def _self_test():
    good = validate_report(_good_report())
    if good.failures:
        sys.stderr.write("self-test rejected a good report: %s\n" % good.failures)
        return 1
    bad = _good_report()
    bad["metrics"]["stale_write_accept_count"] = 1
    if not validate_report(bad).failures:
        sys.stderr.write("self-test accepted a stale write\n")
        return 1
    bad = _good_report()
    bad["metrics"]["lost_update_count"] = 1
    if not validate_report(bad).failures:
        sys.stderr.write("self-test accepted a lost update\n")
        return 1
    bad = _good_report()
    bad["metrics"]["rollback_mismatch_count"] = 1
    if not validate_report(bad).failures:
        sys.stderr.write("self-test accepted a rollback mismatch\n")
        return 1
    bad = _good_report()
    bad["fixtures"]["concurrent_overwrite_prevented"] = False
    if not validate_report(bad).failures:
        sys.stderr.write("self-test accepted an unsatisfied fixture\n")
        return 1
    print("wubu_os_versioned_memory_gate: self-test ok")
    return 0


def main():
    parser = argparse.ArgumentParser(description="WuBuOS versioned memory gate")
    parser.add_argument("--binary", default="./test_wubu_os_versioned_memory")
    parser.add_argument("--seed", type=lambda v: int(v, 0), default=0x14)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    rc, stdout, stderr = _run_binary(
        args.binary, ["--gate", "--seed", str(args.seed)], args.timeout)
    if rc is None:
        sys.stderr.write("failed to run %s: %s\n" % (args.binary, stderr))
        return 2

    combined = stdout + "\n" + stderr
    hit = _sanitizer_hit(combined)
    report = _parse_report(stdout)
    gate = validate_report(report) if report is not None else Gate()
    if report is None:
        gate.fail("no gate report marker found in binary output")
    if hit:
        gate.fail("sanitizer diagnostic in binary output: %s" % hit)
    if rc != 0:
        gate.fail("binary exited with rc=%d" % rc)

    result = {
        "schema": RESULT_SCHEMA,
        "ok": not gate.failures,
        "binary_rc": rc,
        "checks": gate.checks,
        "failures": gate.failures,
        "sanitizer_hit": hit,
        "report": report,
    }
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, sort_keys=True)
            fh.write("\n")

    for check in gate.checks:
        status = "PASS" if check["passed"] else "FAIL"
        print("[%s] %s: value=%s %s threshold=%s" % (
            status, check["name"], check["value"], check["op"], check["threshold"]))
    if gate.failures:
        for failure in gate.failures:
            sys.stderr.write("FAIL: %s\n" % failure)
        print("wubu_os_versioned_memory_gate: FAIL (%d checks failed)" % len(gate.failures))
        return 1
    print("wubu_os_versioned_memory_gate: PASS (%d checks)" % len(gate.checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
