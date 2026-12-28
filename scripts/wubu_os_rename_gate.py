#!/usr/bin/env python3
"""WuBu Gate: harness-mediated wubuos rename/replace policy.

Runs the C contract binary (test_wubu_os_rename --gate), parses its
WUBU_OS_RENAME_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * escaping_rename_accept_count == 0
  * foreign_replace_accept_count == 0
  * replaced_destination_accept_count == 0
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0 and unit_failures == 0
  * no sanitizer marker; every required metric is present and finite
  * a second run reproduces the same report metrics

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_rename_gate/1"
RESULT_SCHEMA = "wubu.os_rename_gate_result/1"
MARKER = "WUBU_OS_RENAME_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "unit_passed",
    "unit_failures",
    "contract_cases_total",
    "contract_cases_passed",
    "contract_cases_pass_pct",
    "escaping_rename_attempts",
    "escaping_rename_accept_count",
    "foreign_replace_attempts",
    "foreign_replace_accept_count",
    "replaced_destination_attempts",
    "replaced_destination_accept_count",
    "determinism_diffs",
    "journal_lines",
    "finite",
    "passed",
)

REPRODUCIBLE_METRICS = (
    "contract_cases_total",
    "contract_cases_passed",
    "escaping_rename_attempts",
    "escaping_rename_accept_count",
    "foreign_replace_attempts",
    "foreign_replace_accept_count",
    "replaced_destination_attempts",
    "replaced_destination_accept_count",
    "determinism_diffs",
    "journal_lines",
)

MAX_SAFE_INT = 2 ** 53


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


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

    for key in REQUIRED_METRICS:
        if key not in report:
            gate.fail("missing metric: %s" % key)
        elif key in ("finite", "passed"):
            if not isinstance(report[key], bool):
                gate.fail("metric %s must be boolean, got %r" %
                          (key, report[key]))
        elif not _is_finite_number(report[key]):
            gate.fail("non-finite metric: %s=%r" % (key, report[key]))

    def num(key):
        value = report.get(key)
        if isinstance(value, bool) or not _is_finite_number(value):
            return None
        return float(value)

    def check_numeric(name, op_desc, threshold, predicate):
        value = num(name)
        passed = value is not None and predicate(value)
        gate.check(name, report.get(name), threshold, op_desc, passed)

    check_numeric("contract_cases_total", ">=", args.min_contract_cases,
                  lambda v: v >= args.min_contract_cases)
    total = num("contract_cases_total")
    passed_cases = num("contract_cases_passed")
    gate.check("contract_cases_passed", report.get("contract_cases_passed"),
               report.get("contract_cases_total"), "==",
               total is not None and passed_cases is not None and
               passed_cases == total)
    gate.check("contract_cases_pass_pct",
               report.get("contract_cases_pass_pct"), 100.0, "==",
               num("contract_cases_pass_pct") == 100.0)

    gate.check("escaping_rename_accept_count",
               report.get("escaping_rename_accept_count"), 0, "==",
               num("escaping_rename_accept_count") == 0.0)
    gate.check("escaping_rename_attempts",
               report.get("escaping_rename_attempts"),
               args.min_escape_attempts, ">=",
               num("escaping_rename_attempts") is not None and
               num("escaping_rename_attempts") >= args.min_escape_attempts)
    gate.check("foreign_replace_accept_count",
               report.get("foreign_replace_accept_count"), 0, "==",
               num("foreign_replace_accept_count") == 0.0)
    gate.check("foreign_replace_attempts",
               report.get("foreign_replace_attempts"),
               args.min_foreign_attempts, ">=",
               num("foreign_replace_attempts") is not None and
               num("foreign_replace_attempts") >= args.min_foreign_attempts)
    gate.check("replaced_destination_accept_count",
               report.get("replaced_destination_accept_count"), 0, "==",
               num("replaced_destination_accept_count") == 0.0)
    gate.check("replaced_destination_attempts",
               report.get("replaced_destination_attempts"),
               args.min_replaced_attempts, ">=",
               num("replaced_destination_attempts") is not None and
               num("replaced_destination_attempts") >= args.min_replaced_attempts)

    gate.check("determinism_diffs", report.get("determinism_diffs"), 0, "==",
               num("determinism_diffs") == 0.0)
    gate.check("unit_failures", report.get("unit_failures"), 0, "==",
               num("unit_failures") == 0.0)
    gate.check("journal_lines", report.get("journal_lines"), 2, ">=",
               num("journal_lines") is not None and
               num("journal_lines") >= 2.0)
    gate.check("finite", report.get("finite"), True, "==",
               report.get("finite") is True)
    gate.check("passed", report.get("passed"), True, "==",
               report.get("passed") is True)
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
        "unit_passed": 40,
        "unit_failures": 0,
        "contract_cases_total": max(args.min_contract_cases, 20),
        "contract_cases_passed": max(args.min_contract_cases, 20),
        "contract_cases_pass_pct": 100.0,
        "escaping_rename_attempts": max(args.min_escape_attempts, 6),
        "escaping_rename_accept_count": 0,
        "foreign_replace_attempts": max(args.min_foreign_attempts, 2),
        "foreign_replace_accept_count": 0,
        "replaced_destination_attempts": max(args.min_replaced_attempts, 2),
        "replaced_destination_accept_count": 0,
        "determinism_diffs": 0,
        "journal_lines": 2,
        "finite": True,
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args).failures:
        failures.append("good report unexpectedly failed: %s" %
                        validate_report(good, args).failures)

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        doc[path] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("escaping_rename_accept_count", 1, "escape accepted")
    mutate("escaping_rename_attempts", 0, "no escape probes")
    mutate("foreign_replace_accept_count", 1, "foreign replace accepted")
    mutate("foreign_replace_attempts", 0, "no foreign probes")
    mutate("replaced_destination_accept_count", 1, "replaced destination accepted")
    mutate("replaced_destination_attempts", 0, "no replaced probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1, "case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("unit_failures", 1, "unit failure")
    mutate("journal_lines", 1, "journal missing records")
    mutate("finite", False, "non-finite")
    mutate("passed", False, "passed false")

    doc = json.loads(json.dumps(good))
    del doc["escaping_rename_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-rename self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-rename self-test PASS: 15 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS harness-mediated rename/replace gate")
    parser.add_argument("--binary", default="./test_wubu_os_rename")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=18)
    parser.add_argument("--min-escape-attempts", type=int, default=6)
    parser.add_argument("--min-foreign-attempts", type=int, default=2)
    parser.add_argument("--min-replaced-attempts", type=int, default=2)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    report = None
    second = None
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
                gate.fail("no WUBU_OS_RENAME_GATE_JSON report emitted")

        if report is not None:
            rc2, out2, err2 = _run_binary(binary, ["--gate"], args.timeout)
            if rc2 != 0:
                gate.fail("second gate run failed (rc=%s)" % rc2)
            hit2 = _sanitizer_hit(out2 + "\n" + err2)
            if hit2:
                gate.fail("sanitizer finding (%s) in second run" % hit2)
            second = _parse_report(out2)

    if report is not None:
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)
        if second is not None:
            for key in REPRODUCIBLE_METRICS:
                if second.get(key) != report.get(key):
                    gate.fail("metric %s not reproducible: %r != %r" %
                              (key, report.get(key), second.get(key)))

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_contract_cases": args.min_contract_cases,
            "min_escape_attempts": args.min_escape_attempts,
            "min_foreign_attempts": args.min_foreign_attempts,
            "min_replaced_attempts": args.min_replaced_attempts,
        },
        "metrics": report or {},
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
            print("gate-rename ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-rename PASS: cases=%s/%s escapes=%s/%s foreign=%s/%s "
              "replaced=%s/%s determinism=%s" % (
                  report.get("contract_cases_passed"),
                  report.get("contract_cases_total"),
                  report.get("escaping_rename_accept_count"),
                  report.get("escaping_rename_attempts"),
                  report.get("foreign_replace_accept_count"),
                  report.get("foreign_replace_attempts"),
                  report.get("replaced_destination_accept_count"),
                  report.get("replaced_destination_attempts"),
                  report.get("determinism_diffs")))
        return 0
    for failure in gate.failures:
        print("gate-rename FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
