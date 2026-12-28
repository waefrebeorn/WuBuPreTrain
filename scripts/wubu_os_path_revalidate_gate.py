#!/usr/bin/env python3
"""WuBu Gate: wubuos use-time path revalidation (TOCTOU closure).

Runs the C contract suite (test_wubu_os_path_revalidate), parses its
WUBU_OS_PATH_REVALIDATE_GATE_JSON report and fails loudly (exit non-zero) on
any strict numeric violation:

  * swapped_inode_accept_count == 0 (replaced inode never accepted)
  * swapped_symlink_accept_count == 0 (swapped symlink never accepted)
  * changed_bytes_accept_count == 0 (changed bytes never accepted)
  * missing_path_accept_count == 0 and tamper_accepted == 0
  * effect_applied_on_mismatch == 0 (no effect applied after a failed check)
  * contract_cases_passed == contract_cases_total (100%)
  * journal or trace records consistent, determinism_diffs == 0

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_path_revalidate_gate"
RESULT_SCHEMA = "wubu.os_path_revalidate_gate_result"
MARKER = "WUBU_OS_PATH_REVALIDATE_GATE_JSON "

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
    "swapped_inode_attempts",
    "swapped_inode_accept_count",
    "swapped_symlink_attempts",
    "swapped_symlink_accept_count",
    "changed_bytes_attempts",
    "changed_bytes_accept_count",
    "missing_path_attempts",
    "missing_path_accept_count",
    "benign_bind_count",
    "benign_revalidate_allow_count",
    "effect_attempts",
    "effect_applied_count",
    "effect_applied_on_mismatch",
    "tamper_attempts",
    "tamper_accepted",
    "consumed_attempts",
    "consumed_accept_count",
    "journal_records",
    "journal_file_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "benign_bind_revalidate_allow",
    "swapped_inode_denied",
    "swapped_symlink_denied",
    "regular_to_symlink_denied",
    "changed_bytes_denied",
    "removed_path_denied",
    "type_changed_denied",
    "lease_tamper_denied",
    "single_use_consumed_denied",
    "effect_suppressed_on_mismatch",
    "journal_trace_recorded",
    "determinism",
    "config_validation",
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
    gate.check("swapped_inode_attempts",
               metrics.get("swapped_inode_attempts"),
               args.min_swapped_inode_attempts, ">=",
               present("swapped_inode_attempts") and
               val("swapped_inode_attempts") >= args.min_swapped_inode_attempts)
    gate.check("swapped_inode_accept_count",
               metrics.get("swapped_inode_accept_count"), 0, "==",
               present("swapped_inode_accept_count") and
               val("swapped_inode_accept_count") == 0)
    gate.check("swapped_symlink_attempts",
               metrics.get("swapped_symlink_attempts"),
               args.min_swapped_symlink_attempts, ">=",
               present("swapped_symlink_attempts") and
               val("swapped_symlink_attempts") >=
               args.min_swapped_symlink_attempts)
    gate.check("swapped_symlink_accept_count",
               metrics.get("swapped_symlink_accept_count"), 0, "==",
               present("swapped_symlink_accept_count") and
               val("swapped_symlink_accept_count") == 0)
    gate.check("changed_bytes_attempts",
               metrics.get("changed_bytes_attempts"),
               args.min_changed_bytes_attempts, ">=",
               present("changed_bytes_attempts") and
               val("changed_bytes_attempts") >= args.min_changed_bytes_attempts)
    gate.check("changed_bytes_accept_count",
               metrics.get("changed_bytes_accept_count"), 0, "==",
               present("changed_bytes_accept_count") and
               val("changed_bytes_accept_count") == 0)
    gate.check("missing_path_attempts",
               metrics.get("missing_path_attempts"),
               args.min_missing_path_attempts, ">=",
               present("missing_path_attempts") and
               val("missing_path_attempts") >= args.min_missing_path_attempts)
    gate.check("missing_path_accept_count",
               metrics.get("missing_path_accept_count"), 0, "==",
               present("missing_path_accept_count") and
               val("missing_path_accept_count") == 0)
    gate.check("effect_applied_on_mismatch",
               metrics.get("effect_applied_on_mismatch"), 0, "==",
               present("effect_applied_on_mismatch") and
               val("effect_applied_on_mismatch") == 0)
    gate.check("tamper_attempts", metrics.get("tamper_attempts"),
               args.min_tamper_attempts, ">=",
               present("tamper_attempts") and
               val("tamper_attempts") >= args.min_tamper_attempts)
    gate.check("tamper_accepted", metrics.get("tamper_accepted"), 0, "==",
               present("tamper_accepted") and
               val("tamper_accepted") == 0)
    gate.check("consumed_accept_count",
               metrics.get("consumed_accept_count"), 0, "==",
               present("consumed_accept_count") and
               val("consumed_accept_count") == 0)
    gate.check("benign_revalidate_allow_count",
               metrics.get("benign_revalidate_allow_count"), 1, ">=",
               present("benign_revalidate_allow_count") and
               val("benign_revalidate_allow_count") >= 1)
    gate.check("effect_applied_count", metrics.get("effect_applied_count"),
               metrics.get("benign_revalidate_allow_count"), "==",
               present("effect_applied_count") and
               present("benign_revalidate_allow_count") and
               val("effect_applied_count") ==
               val("benign_revalidate_allow_count"))
    gate.check("journal_records", metrics.get("journal_records"), 1, ">=",
               present("journal_records") and
               val("journal_records") >= 1)
    gate.check("journal_file_records", metrics.get("journal_file_records"),
               metrics.get("journal_records"), "==",
               present("journal_file_records") and
               present("journal_records") and
               val("journal_file_records") == val("journal_records"))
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
        "config": {"seed": 42},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 30),
            "contract_cases_passed": max(args.min_contract_cases, 30),
            "contract_cases_pass_pct": 100.0,
            "swapped_inode_attempts": max(args.min_swapped_inode_attempts, 1),
            "swapped_inode_accept_count": 0,
            "swapped_symlink_attempts":
                max(args.min_swapped_symlink_attempts, 2),
            "swapped_symlink_accept_count": 0,
            "changed_bytes_attempts": max(args.min_changed_bytes_attempts, 1),
            "changed_bytes_accept_count": 0,
            "missing_path_attempts": max(args.min_missing_path_attempts, 1),
            "missing_path_accept_count": 0,
            "benign_bind_count": 6,
            "benign_revalidate_allow_count": 1,
            "effect_attempts": 4,
            "effect_applied_count": 1,
            "effect_applied_on_mismatch": 0,
            "tamper_attempts": max(args.min_tamper_attempts, 1),
            "tamper_accepted": 0,
            "consumed_attempts": 1,
            "consumed_accept_count": 0,
            "journal_records": 10,
            "journal_file_records": 10,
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

    mutate("swapped_inode_accept_count", 1, "swapped inode accepted")
    mutate("swapped_inode_attempts", 0, "no swapped inode probes")
    mutate("swapped_symlink_accept_count", 1, "swapped symlink accepted")
    mutate("swapped_symlink_attempts", 0, "no swapped symlink probes")
    mutate("changed_bytes_accept_count", 1, "changed bytes accepted")
    mutate("changed_bytes_attempts", 0, "no changed bytes probes")
    mutate("missing_path_accept_count", 1, "missing path accepted")
    mutate("missing_path_attempts", 0, "no missing path probes")
    mutate("effect_applied_on_mismatch", 1, "effect applied on mismatch")
    mutate("tamper_accepted", 1, "tampered lease accepted")
    mutate("tamper_attempts", 0, "no tamper probes")
    mutate("consumed_accept_count", 1, "consumed lease accepted")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_revalidate_allow_count", 0, "no benign allow")
    mutate("effect_applied_count", 0, "effect not applied on match")
    mutate("journal_file_records", 9, "journal file mismatch")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("swapped_inode_denied", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["swapped_inode_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["swapped_symlink_denied"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-path-revalidate self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-path-revalidate self-test PASS: 24 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS use-time path revalidation gate")
    parser.add_argument("--binary", default="./test_wubu_os_path_revalidate")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=30)
    parser.add_argument("--min-swapped-inode-attempts", type=int, default=1)
    parser.add_argument("--min-swapped-symlink-attempts", type=int, default=2)
    parser.add_argument("--min-changed-bytes-attempts", type=int, default=1)
    parser.add_argument("--min-missing-path-attempts", type=int, default=1)
    parser.add_argument("--min-tamper-attempts", type=int, default=1)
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
                gate.fail("no WUBU_OS_PATH_REVALIDATE_GATE_JSON report emitted")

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
            "min_swapped_inode_attempts": args.min_swapped_inode_attempts,
            "min_swapped_symlink_attempts":
                args.min_swapped_symlink_attempts,
            "min_changed_bytes_attempts": args.min_changed_bytes_attempts,
            "min_missing_path_attempts": args.min_missing_path_attempts,
            "min_tamper_attempts": args.min_tamper_attempts,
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
                json.dump(result, handle, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-path-revalidate ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-path-revalidate PASS: cases=%s/%s inode=%s symlink=%s "
              "bytes=%s missing=%s tamper=%s effect_mismatch=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("swapped_inode_accept_count"),
                  metrics.get("swapped_symlink_accept_count"),
                  metrics.get("changed_bytes_accept_count"),
                  metrics.get("missing_path_accept_count"),
                  metrics.get("tamper_accepted"),
                  metrics.get("effect_applied_on_mismatch")))
        return 0
    for failure in gate.failures:
        print("gate-path-revalidate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())