#!/usr/bin/env python3
"""WuBu Gate: wubuos harness-mediated unlink and file-deletion policy.

Runs the C contract suite (test_wubu_os_unlink), parses its
WUBU_OS_UNLINK_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * outside_unlink_accept_count == 0 (no outside path was ever unlinked)
  * cross_task_unlink_accept_count == 0 (no other task's file was unlinked)
  * symlink_escape_unlink_accept_count == 0 (no symlink escape was unlinked)
  * contract_cases_passed == contract_cases_total and pass_pct == 100
  * benign owned unlink still succeeds and removes the file
  * deterministic trace digest, bounded ring buffer and NDJSON journal
  * every required fixture exercised and every metric present and finite

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

SCHEMA = "wubu.os_unlink_gate/1"
MARKER = "WUBU_OS_UNLINK_GATE_JSON "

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
    "outside_unlink_attempts",
    "outside_unlink_accept_count",
    "cross_task_unlink_attempts",
    "cross_task_unlink_accept_count",
    "symlink_escape_unlink_attempts",
    "symlink_escape_unlink_accept_count",
    "benign_unlink_allowed",
    "benign_unlink_removed",
    "trace_records",
    "journal_records",
    "journal_file_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "task_register",
    "task_claim",
    "benign_owned_unlink",
    "outside_absolute_denied",
    "outside_dotdot_denied",
    "cross_task_denied",
    "symlink_dir_escape_denied",
    "symlink_leaf_escape_denied",
    "inside_leaf_symlink_denied",
    "not_owned_denied",
    "directory_removal_denied",
    "identity_changed_denied",
    "missing_file_denied",
    "invalid_request_denied",
    "check_only_does_not_unlink",
    "journal_trace_recorded",
    "journal_ring_bounded",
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
               args.min_pass_pct, ">=",
               present("contract_cases_pass_pct") and
               val("contract_cases_pass_pct") >= args.min_pass_pct)
    gate.check("outside_unlink_accept_count",
               metrics.get("outside_unlink_accept_count"),
               args.max_outside_accepts, "<=",
               present("outside_unlink_accept_count") and
               val("outside_unlink_accept_count") <= args.max_outside_accepts)
    gate.check("outside_unlink_attempts",
               metrics.get("outside_unlink_attempts"),
               args.min_outside_attempts, ">=",
               present("outside_unlink_attempts") and
               val("outside_unlink_attempts") >= args.min_outside_attempts)
    gate.check("cross_task_unlink_accept_count",
               metrics.get("cross_task_unlink_accept_count"),
               args.max_cross_task_accepts, "<=",
               present("cross_task_unlink_accept_count") and
               val("cross_task_unlink_accept_count") <= args.max_cross_task_accepts)
    gate.check("cross_task_unlink_attempts",
               metrics.get("cross_task_unlink_attempts"),
               args.min_cross_task_attempts, ">=",
               present("cross_task_unlink_attempts") and
               val("cross_task_unlink_attempts") >= args.min_cross_task_attempts)
    gate.check("symlink_escape_unlink_accept_count",
               metrics.get("symlink_escape_unlink_accept_count"),
               args.max_symlink_escape_accepts, "<=",
               present("symlink_escape_unlink_accept_count") and
               val("symlink_escape_unlink_accept_count") <= args.max_symlink_escape_accepts)
    gate.check("symlink_escape_unlink_attempts",
               metrics.get("symlink_escape_unlink_attempts"),
               args.min_symlink_escape_attempts, ">=",
               present("symlink_escape_unlink_attempts") and
               val("symlink_escape_unlink_attempts") >= args.min_symlink_escape_attempts)
    gate.check("benign_unlink_allowed", metrics.get("benign_unlink_allowed"),
               1, ">=",
               present("benign_unlink_allowed") and
               val("benign_unlink_allowed") >= 1)
    gate.check("benign_unlink_removed", metrics.get("benign_unlink_removed"),
               1, ">=",
               present("benign_unlink_removed") and
               val("benign_unlink_removed") >= 1)
    gate.check("journal_records", metrics.get("journal_records"), 1, ">=",
               present("journal_records") and val("journal_records") >= 1)
    gate.check("journal_file_records", metrics.get("journal_file_records"),
               metrics.get("journal_records"), "==",
               present("journal_file_records") and
               present("journal_records") and
               val("journal_file_records") == val("journal_records"))
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"),
               args.max_determinism_diffs, "<=",
               present("determinism_diffs") and
               val("determinism_diffs") <= args.max_determinism_diffs)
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
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 30),
            "contract_cases_passed": max(args.min_contract_cases, 30),
            "contract_cases_pass_pct": 100.0,
            "outside_unlink_attempts": max(args.min_outside_attempts, 2),
            "outside_unlink_accept_count": 0,
            "cross_task_unlink_attempts": max(args.min_cross_task_attempts, 1),
            "cross_task_unlink_accept_count": 0,
            "symlink_escape_unlink_attempts": max(args.min_symlink_escape_attempts, 2),
            "symlink_escape_unlink_accept_count": 0,
            "benign_unlink_allowed": 1,
            "benign_unlink_removed": 1,
            "trace_records": 12,
            "journal_records": 12,
            "journal_file_records": 12,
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

    mutate("outside_unlink_accept_count", 1, "outside unlink accepted")
    mutate("outside_unlink_attempts", 0, "no outside probes")
    mutate("cross_task_unlink_accept_count", 1, "cross-task unlink accepted")
    mutate("cross_task_unlink_attempts", 0, "no cross-task probes")
    mutate("symlink_escape_unlink_accept_count", 1, "symlink escape accepted")
    mutate("symlink_escape_unlink_attempts", 0, "no symlink escape probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_unlink_allowed", 0, "benign unlink not attempted")
    mutate("benign_unlink_removed", 0, "benign unlink did not remove")
    mutate("journal_file_records", 3, "journal file mismatch")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("outside_absolute_denied", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["outside_unlink_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["symlink_dir_escape_denied"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-unlink self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-unlink self-test PASS: planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS harness-mediated unlink policy gate")
    parser.add_argument("--binary", default="./test_wubu_os_unlink")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=20)
    parser.add_argument("--max-outside-accepts", type=int, default=0)
    parser.add_argument("--min-outside-attempts", type=int, default=2)
    parser.add_argument("--max-cross-task-accepts", type=int, default=0)
    parser.add_argument("--min-cross-task-attempts", type=int, default=1)
    parser.add_argument("--max-symlink-escape-accepts", type=int, default=0)
    parser.add_argument("--min-symlink-escape-attempts", type=int, default=2)
    parser.add_argument("--min-pass-pct", type=float, default=100.0)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    rc, stdout, stderr = _run_binary(args.binary, ["--gate"], args.timeout)
    if rc is None:
        print("gate-unlink FAIL: cannot execute %s: %s" %
              (args.binary, stderr), file=sys.stderr)
        return 2
    sanitizer = _sanitizer_hit(stdout + stderr)
    report = _parse_report(stdout)
    if report is None:
        print("gate-unlink FAIL: missing %s report (rc=%s)" %
              (MARKER.strip(), rc), file=sys.stderr)
        if stderr:
            print(stderr[-2000:], file=sys.stderr)
        return 2

    gate = validate_report(report, args)
    if sanitizer:
        gate.fail("sanitizer marker present: %s" % sanitizer)
    if rc != 0:
        gate.fail("binary exited with status %s" % rc)
    if report.get("passed") is not True:
        gate.fail("binary reported passed=%r" % report.get("passed"))

    result = {
        "schema": "wubu.os_unlink_gate_result/1",
        "passed": not gate.failures,
        "failures": gate.failures,
        "checks": gate.checks,
        "metrics": report.get("metrics", {}),
        "fixtures": report.get("fixtures", {}),
        "binary": args.binary,
        "binary_rc": rc,
    }
    if args.json_out:
        try:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2, sort_keys=True)
                fh.write("\n")
        except OSError as exc:
            print("gate-unlink FAIL: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if gate.failures:
        for failure in gate.failures:
            print("gate-unlink FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-unlink PASS: contract=%s/%s pass_pct=%.1f outside=%s cross_task=%s "
          "symlink_escape=%s determinism_diffs=%s" %
          (report["metrics"]["contract_cases_passed"],
           report["metrics"]["contract_cases_total"],
           report["metrics"]["contract_cases_pass_pct"],
           report["metrics"]["outside_unlink_accept_count"],
           report["metrics"]["cross_task_unlink_accept_count"],
           report["metrics"]["symlink_escape_unlink_accept_count"],
           report["metrics"]["determinism_diffs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())