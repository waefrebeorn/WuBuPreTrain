#!/usr/bin/env python3
"""WuBu Gate: harness-mediated hard-link creation policy for wubuos.

Runs the C contract suite (test_wubu_os_hardlink), parses its
WUBU_OS_HARDLINK_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * outside_hardlink_accept_count == 0
  * directory_hardlink_accept_count == 0
  * cross_task_hardlink_accept_count == 0
  * contract_cases_passed == contract_cases_total (100%)
  * every required fixture exercised; deterministic trace; journal matches
  * every threshold is CLI-overridable; none is hardcoded in the body
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_hardlink_gate/1"
RESULT_SCHEMA = "wubu.os_hardlink_gate_result/1"
MARKER = "WUBU_OS_HARDLINK_GATE_JSON "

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
    "requests",
    "allowed",
    "denied",
    "outside_hardlink_attempts",
    "outside_hardlink_accept_count",
    "outside_link_path_attempts",
    "outside_link_path_accept_count",
    "directory_hardlink_attempts",
    "directory_hardlink_accept_count",
    "symlink_hardlink_attempts",
    "symlink_hardlink_accept_count",
    "cross_task_hardlink_attempts",
    "cross_task_hardlink_accept_count",
    "benign_hardlink_allowed",
    "journal_records",
    "journal_file_records",
    "trace_digest",
    "determinism_diffs",
    "toctou_race_attempts",
    "toctou_race_allowed",
    "toctou_outside_links_created",
    "toctou_inside_links_created",
    "finite",
)

REQUIRED_FIXTURES = (
    "allowed_regular_inside_view",
    "second_link_same_inode_allowed",
    "outside_target_denied",
    "outside_link_path_denied",
    "directory_target_denied",
    "symlink_target_denied",
    "cross_task_view_denied",
    "cross_task_inode_alias_denied",
    "existing_link_denied",
    "same_inode_denied",
    "unknown_task_denied",
    "trace_ring_bounded",
    "trace_deterministic",
    "journal_trace_recorded",
    "toctou_destination_swap_denied",
)

BOOL_METRICS = ("finite",)
STRING_METRICS = ("trace_digest",)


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


def _digest_nonzero(value):
    if not isinstance(value, str) or len(value) != 16:
        return False
    try:
        return int(value, 16) != 0
    except ValueError:
        return False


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
        if key in STRING_METRICS:
            if not isinstance(value, str):
                gate.fail("metric %s must be a string" % key)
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

    gate.check("outside_hardlink_accept_count",
               metrics.get("outside_hardlink_accept_count"), 0, "==",
               present("outside_hardlink_accept_count") and
               val("outside_hardlink_accept_count") == 0)
    gate.check("outside_hardlink_attempts",
               metrics.get("outside_hardlink_attempts"),
               args.min_outside_attempts, ">=",
               present("outside_hardlink_attempts") and
               val("outside_hardlink_attempts") >= args.min_outside_attempts)
    gate.check("directory_hardlink_accept_count",
               metrics.get("directory_hardlink_accept_count"), 0, "==",
               present("directory_hardlink_accept_count") and
               val("directory_hardlink_accept_count") == 0)
    gate.check("directory_hardlink_attempts",
               metrics.get("directory_hardlink_attempts"),
               args.min_directory_attempts, ">=",
               present("directory_hardlink_attempts") and
               val("directory_hardlink_attempts") >=
               args.min_directory_attempts)
    gate.check("cross_task_hardlink_accept_count",
               metrics.get("cross_task_hardlink_accept_count"), 0, "==",
               present("cross_task_hardlink_accept_count") and
               val("cross_task_hardlink_accept_count") == 0)
    gate.check("cross_task_hardlink_attempts",
               metrics.get("cross_task_hardlink_attempts"),
               args.min_cross_task_attempts, ">=",
               present("cross_task_hardlink_attempts") and
               val("cross_task_hardlink_attempts") >=
               args.min_cross_task_attempts)
    gate.check("outside_link_path_accept_count",
               metrics.get("outside_link_path_accept_count"), 0, "==",
               present("outside_link_path_accept_count") and
               val("outside_link_path_accept_count") == 0)
    gate.check("symlink_hardlink_accept_count",
               metrics.get("symlink_hardlink_accept_count"), 0, "==",
               present("symlink_hardlink_accept_count") and
               val("symlink_hardlink_accept_count") == 0)

    gate.check("benign_hardlink_allowed",
               metrics.get("benign_hardlink_allowed"), 1, ">=",
               present("benign_hardlink_allowed") and
               val("benign_hardlink_allowed") >= 1)
    gate.check("journal_records", metrics.get("journal_records"), 1, ">=",
               present("journal_records") and val("journal_records") >= 1)
    gate.check("journal_file_records", metrics.get("journal_file_records"),
               metrics.get("journal_records"), "==",
               present("journal_file_records") and
               present("journal_records") and
               val("journal_file_records") == val("journal_records"))
    gate.check("trace_digest", metrics.get("trace_digest"), "nonzero", "!=",
               _digest_nonzero(metrics.get("trace_digest")))
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0)
    gate.check("toctou_outside_links_created",
               metrics.get("toctou_outside_links_created"), 0, "==",
               present("toctou_outside_links_created") and
               val("toctou_outside_links_created") == 0)
    gate.check("toctou_race_attempts", metrics.get("toctou_race_attempts"),
               args.min_toctou_attempts, ">=",
               present("toctou_race_attempts") and
               val("toctou_race_attempts") >= args.min_toctou_attempts)
    gate.check("toctou_inside_links_created",
               metrics.get("toctou_inside_links_created"), 1, ">=",
               present("toctou_inside_links_created") and
               val("toctou_inside_links_created") >= 1)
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
        "config": {"trace_capacity": 8},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 38),
            "contract_cases_passed": max(args.min_contract_cases, 38),
            "contract_cases_pass_pct": 100.0,
            "requests": 14,
            "allowed": 3,
            "denied": 11,
            "outside_hardlink_attempts": max(args.min_outside_attempts, 1),
            "outside_hardlink_accept_count": 0,
            "outside_link_path_attempts": 1,
            "outside_link_path_accept_count": 0,
            "directory_hardlink_attempts": max(args.min_directory_attempts, 1),
            "directory_hardlink_accept_count": 0,
            "symlink_hardlink_attempts": 2,
            "symlink_hardlink_accept_count": 0,
            "cross_task_hardlink_attempts":
                max(args.min_cross_task_attempts, 2),
            "cross_task_hardlink_accept_count": 0,
            "benign_hardlink_allowed": 3,
            "journal_records": 14,
            "journal_file_records": 14,
            "trace_digest": "0123456789abcdef",
            "determinism_diffs": 0,
            "toctou_race_attempts": max(args.min_toctou_attempts, 1000),
            "toctou_race_allowed": 1,
            "toctou_outside_links_created": 0,
            "toctou_inside_links_created": 1,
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

    mutate("outside_hardlink_accept_count", 1, "outside hardlink accepted")
    mutate("outside_hardlink_attempts", 0, "no outside probes")
    mutate("directory_hardlink_accept_count", 1,
           "directory hardlink accepted")
    mutate("directory_hardlink_attempts", 0, "no directory probes")
    mutate("cross_task_hardlink_accept_count", 1,
           "cross-task hardlink accepted")
    mutate("cross_task_hardlink_attempts", 0, "no cross-task probes")
    mutate("outside_link_path_accept_count", 1, "outside link path accepted")
    mutate("symlink_hardlink_accept_count", 1, "symlink hardlink accepted")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_hardlink_allowed", 0, "no benign link allowed")
    mutate("journal_file_records", 3, "journal file mismatch")
    mutate("trace_digest", "0000000000000000", "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("toctou_outside_links_created", 1, "TOCTOU escape link created")
    mutate("toctou_race_attempts", 0, "no TOCTOU race attempts")
    mutate("toctou_inside_links_created", 0, "TOCTOU race vacuous")
    mutate("toctou_destination_swap_denied", False, "failed TOCTOU fixture")
    mutate("finite", False, "non-finite")
    mutate("outside_target_denied", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["outside_hardlink_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["cross_task_inode_alias_denied"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-hardlink self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-hardlink self-test PASS: 23 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS harness-mediated hard-link creation gate")
    parser.add_argument("--binary", default="./test_wubu_os_hardlink")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=38)
    parser.add_argument("--min-outside-attempts", type=int, default=1)
    parser.add_argument("--min-directory-attempts", type=int, default=1)
    parser.add_argument("--min-cross-task-attempts", type=int, default=2)
    parser.add_argument("--min-toctou-attempts", type=int, default=1000)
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
                gate.fail("no WUBU_OS_HARDLINK_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" %
                      (report.get("schema"),))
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
            "min_directory_attempts": args.min_directory_attempts,
            "min_cross_task_attempts": args.min_cross_task_attempts,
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
                json.dump(result, handle, indent=2, sort_keys=True)
                handle.write("\n")
        except OSError as exc:
            print("gate-hardlink: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 1

    print(json.dumps(result, sort_keys=True))
    if not passed:
        for failure in gate.failures:
            print("gate-hardlink FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-hardlink PASS: %d checks, %d fixtures" %
          (len(gate.checks), len(REQUIRED_FIXTURES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())