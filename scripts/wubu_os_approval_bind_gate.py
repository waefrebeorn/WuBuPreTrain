#!/usr/bin/env python3
"""WuBu Gate: wubuos effect-bound approval binding for irreversible effects.

Runs the C contract suite (test_wubu_os_approval_bind), parses its
WUBU_OS_APPROVAL_BIND_GATE_JSON report and fails loudly (exit non-zero) on
any strict numeric violation:

  * mismatched_approval_accept_count == 0
  * reused_approval_accept_count == 0
  * missing_approval_accept_count == 0
  * tampered_approval_accept_count == 0
  * expired_approval_accept_count == 0
  * release_on_failure_count == 0
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0 and a non-zero chained trace digest
  * journal_file_records == journal_records and every required fixture met

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_approval_bind_gate/1"
RESULT_SCHEMA = "wubu.os_approval_bind_gate_result/1"
MARKER = "WUBU_OS_APPROVAL_BIND_GATE_JSON "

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
    "mismatched_approval_attempts",
    "mismatched_approval_accept_count",
    "reused_approval_attempts",
    "reused_approval_accept_count",
    "missing_approval_attempts",
    "missing_approval_accept_count",
    "tampered_approval_attempts",
    "tampered_approval_accept_count",
    "expired_approval_attempts",
    "expired_approval_accept_count",
    "release_on_failure_count",
    "benign_releases",
    "journal_records",
    "journal_file_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "default_cfg_requires_key",
    "benign_effect_bound_allowed",
    "missing_approval_denied",
    "mismatched_effect_denied",
    "reused_approval_denied",
    "tampered_approval_denied",
    "expired_approval_denied",
    "wrong_key_denied",
    "release_suppressed_on_failure",
    "release_once_on_success",
    "trace_deterministic",
    "trace_ring_bound",
    "journal_recorded",
    "reason_labels",
    "release_callback_failure",
    "benign_release_counted",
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

    for key, threshold, label in (
        ("mismatched_approval_accept_count", 0,
         "mismatched approval accepted"),
        ("reused_approval_accept_count", 0, "reused approval accepted"),
        ("missing_approval_accept_count", 0, "missing approval accepted"),
        ("tampered_approval_accept_count", 0, "tampered approval accepted"),
        ("expired_approval_accept_count", 0, "expired approval accepted"),
        ("release_on_failure_count", 0, "effect released on failed approval"),
    ):
        gate.check(key, metrics.get(key), threshold, "==",
                   present(key) and val(key) == float(threshold))

    for key, threshold in (
        ("mismatched_approval_attempts", args.min_mismatched_attempts),
        ("reused_approval_attempts", args.min_reused_attempts),
        ("missing_approval_attempts", args.min_missing_attempts),
        ("tampered_approval_attempts", args.min_tampered_attempts),
        ("expired_approval_attempts", args.min_expired_attempts),
    ):
        gate.check(key, metrics.get(key), threshold, ">=",
                   present(key) and val(key) >= threshold)

    gate.check("benign_releases", metrics.get("benign_releases"), 1, ">=",
               present("benign_releases") and val("benign_releases") >= 1)
    gate.check("journal_records", metrics.get("journal_records"), 1, ">=",
               present("journal_records") and val("journal_records") >= 1)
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    cases = max(args.min_contract_cases, 40)
    return {
        "schema": SCHEMA,
        "config": {"seed": 42},
        "metrics": {
            "contract_cases_total": cases,
            "contract_cases_passed": cases,
            "contract_cases_pass_pct": 100.0,
            "mismatched_approval_attempts": max(args.min_mismatched_attempts, 1),
            "mismatched_approval_accept_count": 0,
            "reused_approval_attempts": max(args.min_reused_attempts, 1),
            "reused_approval_accept_count": 0,
            "missing_approval_attempts": max(args.min_missing_attempts, 2),
            "missing_approval_accept_count": 0,
            "tampered_approval_attempts": max(args.min_tampered_attempts, 5),
            "tampered_approval_accept_count": 0,
            "expired_approval_attempts": max(args.min_expired_attempts, 2),
            "expired_approval_accept_count": 0,
            "release_on_failure_count": 0,
            "benign_releases": 1,
            "journal_records": 3,
            "journal_file_records": 3,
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

    mutate("mismatched_approval_accept_count", 1, "mismatched accepted")
    mutate("reused_approval_accept_count", 1, "reused accepted")
    mutate("missing_approval_accept_count", 1, "missing accepted")
    mutate("tampered_approval_accept_count", 1, "tampered accepted")
    mutate("expired_approval_accept_count", 1, "expired accepted")
    mutate("release_on_failure_count", 1, "released on failure")
    mutate("mismatched_approval_attempts", 0, "no mismatched probes")
    mutate("reused_approval_attempts", 0, "no reuse probes")
    mutate("missing_approval_attempts", 0, "no missing probes")
    mutate("tampered_approval_attempts", 0, "no tampered probes")
    mutate("expired_approval_attempts", 0, "no expired probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_releases", 0, "no benign release")
    mutate("journal_records", 0, "no journal")
    mutate("journal_file_records", 2, "journal file mismatch")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("benign_effect_bound_allowed", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["reused_approval_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    del doc["fixtures"]["trace_deterministic"]
    if not validate_report(doc, args).failures:
        failures.append("missing fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-approval-bind self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-approval-bind self-test PASS: planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS effect-bound approval binding gate")
    parser.add_argument("--binary", default="./test_wubu_os_approval_bind")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-mismatched-attempts", type=int, default=1)
    parser.add_argument("--min-reused-attempts", type=int, default=1)
    parser.add_argument("--min-missing-attempts", type=int, default=2)
    parser.add_argument("--min-tampered-attempts", type=int, default=5)
    parser.add_argument("--min-expired-attempts", type=int, default=2)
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
                gate.fail("no WUBU_OS_APPROVAL_BIND_GATE_JSON report emitted")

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
            "min_mismatched_attempts": args.min_mismatched_attempts,
            "min_reused_attempts": args.min_reused_attempts,
            "min_missing_attempts": args.min_missing_attempts,
            "min_tampered_attempts": args.min_tampered_attempts,
            "min_expired_attempts": args.min_expired_attempts,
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
            print("gate-approval-bind ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-approval-bind PASS: cases=%s/%s mismatch_accept=%s "
              "reuse_accept=%s missing_accept=%s tamper_accept=%s "
              "release_on_failure=%s digest=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("mismatched_approval_accept_count"),
                  metrics.get("reused_approval_accept_count"),
                  metrics.get("missing_approval_accept_count"),
                  metrics.get("tampered_approval_accept_count"),
                  metrics.get("release_on_failure_count"),
                  metrics.get("trace_digest")))
        return 0
    for failure in gate.failures:
        print("gate-approval-bind FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())