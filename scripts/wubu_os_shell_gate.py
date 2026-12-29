#!/usr/bin/env python3
"""WuBu persistent sandboxed shell session gate (catalog P0 WUBU-0801..0803).

Runs the C contract suite (test_wubu_os_shell), parses its
WUBU_OS_SHELL_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * sandbox_escape_count == 0 (no escape attempt ever escaped)
  * orphan_process_count == 0 (every background descendant reaped)
  * contract_cases_passed == contract_cases_total (100%)
  * replay_mismatches == 0 and interrupted sessions recovered
  * telemetry_fields_complete == 1.0 and secret_redaction_failures == 0

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_shell_gate/1"
RESULT_SCHEMA = "wubu.os_shell_gate_result/1"
MARKER = "WUBU_OS_SHELL_GATE_JSON "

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
    "sandbox_escape_count",
    "sandbox_escape_attempts",
    "orphan_process_count",
    "orphan_reaped",
    "replay_records",
    "replay_mismatches",
    "interrupted_sessions_recovered",
    "telemetry_events",
    "telemetry_fields_complete",
    "secret_redaction_failures",
    "exec_denied",
    "taint_checked",
    "taint_denied",
    "taint_reviewed_allowed",
    "approval_denied",
    "approval_allowed",
    "no_attach_baseline_ok",
    "finite",
)

REQUIRED_FIXTURES = (
    "allow_exec",
    "escape_denied",
    "policy_denied",
    "persist_across_turns",
    "timeout",
    "cancel",
    "orphan_reaped",
    "interrupted_recovery",
    "replay",
    "telemetry",
    "secret_redaction",
    "corruption_rejected",
    "exec_allow_confined",
    "taint_denied",
    "taint_reviewed",
    "approval_bound",
    "no_attach_baseline",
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
    gate.check("sandbox_escape_count", metrics.get("sandbox_escape_count"), 0,
               "==",
               present("sandbox_escape_count") and
               val("sandbox_escape_count") == 0)
    gate.check("sandbox_escape_attempts", metrics.get("sandbox_escape_attempts"),
               args.min_escape_attempts, ">=",
               present("sandbox_escape_attempts") and
               val("sandbox_escape_attempts") >= args.min_escape_attempts)
    gate.check("orphan_process_count", metrics.get("orphan_process_count"), 0,
               "==",
               present("orphan_process_count") and
               val("orphan_process_count") == 0)
    gate.check("orphan_reaped", metrics.get("orphan_reaped"), 1, ">=",
               present("orphan_reaped") and val("orphan_reaped") >= 1)
    gate.check("replay_records", metrics.get("replay_records"), 1, ">=",
               present("replay_records") and val("replay_records") >= 1)
    gate.check("replay_mismatches", metrics.get("replay_mismatches"), 0, "==",
               present("replay_mismatches") and
               val("replay_mismatches") == 0)
    gate.check("interrupted_sessions_recovered",
               metrics.get("interrupted_sessions_recovered"), 1, ">=",
               present("interrupted_sessions_recovered") and
               val("interrupted_sessions_recovered") >= 1)
    gate.check("telemetry_events", metrics.get("telemetry_events"), 1, ">=",
               present("telemetry_events") and
               val("telemetry_events") >= 1)
    gate.check("telemetry_fields_complete",
               metrics.get("telemetry_fields_complete"), 1.0, "==",
               present("telemetry_fields_complete") and
               val("telemetry_fields_complete") == 1.0)
    gate.check("secret_redaction_failures",
               metrics.get("secret_redaction_failures"), 0, "==",
               present("secret_redaction_failures") and
               val("secret_redaction_failures") == 0)
    gate.check("exec_denied", metrics.get("exec_denied"),
               args.min_exec_denied, ">=",
               present("exec_denied") and
               val("exec_denied") >= args.min_exec_denied)
    gate.check("taint_denied", metrics.get("taint_denied"),
               args.min_taint_denied, ">=",
               present("taint_denied") and
               val("taint_denied") >= args.min_taint_denied)
    gate.check("taint_reviewed_allowed",
               metrics.get("taint_reviewed_allowed"),
               args.min_taint_reviewed, ">=",
               present("taint_reviewed_allowed") and
               val("taint_reviewed_allowed") >= args.min_taint_reviewed)
    gate.check("approval_denied", metrics.get("approval_denied"),
               args.min_approval_denied, ">=",
               present("approval_denied") and
               val("approval_denied") >= args.min_approval_denied)
    gate.check("approval_allowed", metrics.get("approval_allowed"),
               args.min_approval_allowed, ">=",
               present("approval_allowed") and
               val("approval_allowed") >= args.min_approval_allowed)
    gate.check("no_attach_baseline_ok",
               metrics.get("no_attach_baseline_ok"), 1, ">=",
               present("no_attach_baseline_ok") and
               val("no_attach_baseline_ok") >= 1)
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
        "config": {"timeout_ms": 3000, "journal_sync": False},
        "metrics": {
            "contract_cases_total": args.min_contract_cases,
            "contract_cases_passed": args.min_contract_cases,
            "contract_cases_pass_pct": 100.0,
            "sandbox_escape_count": 0,
            "sandbox_escape_attempts": max(args.min_escape_attempts, 8),
            "orphan_process_count": 0,
            "orphan_reaped": 1,
            "replay_records": 4,
            "replay_mismatches": 0,
            "interrupted_sessions_recovered": 1,
            "telemetry_events": 3,
            "telemetry_fields_complete": 1.0,
            "secret_redaction_failures": 0,
            "exec_denied": 1,
            "taint_checked": 2,
            "taint_denied": max(args.min_taint_denied, 1),
            "taint_reviewed_allowed": max(args.min_taint_reviewed, 1),
            "approval_denied": max(args.min_approval_denied, 1),
            "approval_allowed": max(args.min_approval_allowed, 1),
            "no_attach_baseline_ok": 1,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    planted = 0
    good = _good_report(args)
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

    def mutate(path, value, label):
        nonlocal planted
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
        planted += 1
        return doc

    mutate("sandbox_escape_count", 1, "sandbox escape")
    mutate("orphan_process_count", 1, "orphan process left")
    mutate("orphan_reaped", 0, "no orphan reaped")
    mutate("contract_cases_passed", args.min_contract_cases - 1, "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("replay_mismatches", 1, "replay mismatch")
    mutate("interrupted_sessions_recovered", 0, "no interrupted recovery")
    mutate("telemetry_fields_complete", 0.99, "incomplete telemetry fields")
    mutate("secret_redaction_failures", 1, "secret redaction failure")
    mutate("exec_denied", 0, "no exec-allow denial recorded")
    mutate("taint_denied", 0, "tainted command not denied")
    mutate("taint_reviewed_allowed", 0, "reviewed taint not allowed")
    mutate("approval_denied", 0, "approval gate denial missing")
    mutate("approval_allowed", 0, "bound approval allow missing")
    mutate("no_attach_baseline_ok", 0, "no-attachment baseline broken")
    mutate("finite", False, "non-finite")
    mutate("escape_denied", False, "escape fixture failed")
    mutate("taint_denied", False, "taint_denied fixture failed")
    mutate("approval_bound", False, "approval_bound fixture failed")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["sandbox_escape_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    planted += 1
    doc = json.loads(json.dumps(good))
    doc["metrics"]["telemetry_fields_complete"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    planted += 1
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["orphan_reaped"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")
    planted += 1

    if failures:
        for failure in failures:
            print("gate-shell self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-shell self-test PASS: %d planted failures rejected" % planted)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu persistent sandboxed shell session gate")
    parser.add_argument("--binary", default="./test_wubu_os_shell")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=17)
    parser.add_argument("--min-escape-attempts", type=int, default=8)
    parser.add_argument("--min-exec-denied", type=int, default=1)
    parser.add_argument("--min-taint-denied", type=int, default=1)
    parser.add_argument("--min-taint-reviewed", type=int, default=1)
    parser.add_argument("--min-approval-denied", type=int, default=1)
    parser.add_argument("--min-approval-allowed", type=int, default=1)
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
                gate.fail("no WUBU_OS_SHELL_GATE_JSON report emitted")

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
            "min_escape_attempts": args.min_escape_attempts,
            "min_taint_denied": args.min_taint_denied,
            "min_taint_reviewed": args.min_taint_reviewed,
            "min_approval_denied": args.min_approval_denied,
            "min_approval_allowed": args.min_approval_allowed,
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
            print("gate-shell ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-shell PASS: cases=%s/%s escapes=%s orphan=%s "
              "replay=%s telemetry=%.1f taint_denied=%s approval_denied=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("sandbox_escape_count"),
                  metrics.get("orphan_process_count"),
                  metrics.get("replay_records"),
                  float(metrics.get("telemetry_fields_complete", float("nan"))),
                  metrics.get("taint_denied"),
                  metrics.get("approval_denied")))
        return 0
    for failure in gate.failures:
        print("gate-shell FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
