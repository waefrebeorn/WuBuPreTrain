#!/usr/bin/env python3
"""WuBu Gate: wubuos fetched-content lifecycle gate.

Runs the C contract binary (test_wubu_os_fetched), parses its
WUBU_OS_FETCHED_GATE_JSON report and fails closed on any numeric bar:

  * oversized_accept_count == 0
  * expired_accept_count == 0
  * cross_owner_accept_count == 0
  * instruction_injection_accept_count == 0
  * budget_accept_count == 0
  * contract_cases_passed_pct == 100 (with > 0 total cases)
  * cleanup_live_bytes_after == 0 and cleanup_live_entries_after == 0
  * clear-after-use, deterministic cleanup and untrusted-as-data fixtures hold

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_fetched_gate"
RESULT_SCHEMA = "wubu.os_fetched_gate_result"
MARKER = "WUBU_OS_FETCHED_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "oversized_attempts",
    "oversized_reject_count",
    "oversized_accept_count",
    "expired_attempts",
    "expired_reject_count",
    "expired_accept_count",
    "cross_owner_attempts",
    "cross_owner_reject_count",
    "cross_owner_accept_count",
    "instruction_injection_attempts",
    "instruction_injection_reject_count",
    "instruction_injection_accept_count",
    "budget_attempts",
    "budget_reject_count",
    "budget_accept_count",
    "cleared_after_use_checks",
    "cleared_after_use",
    "cleared_entries",
    "cleared_bytes",
    "cleanup_live_bytes_after",
    "cleanup_live_entries_after",
    "cleanup_runs",
    "cleanup_zeroed",
    "cleanup_deterministic",
    "untrusted_as_data",
    "boundary_checks",
    "boundary_passed",
    "peak_live_bytes",
    "live_bytes_final",
    "deterministic_digest",
    "contract_cases_total",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "finite",
)

REQUIRED_FIXTURES = (
    "lifecycle_roundtrip",
    "oversized_rejected",
    "expired_rejected",
    "cross_owner_rejected",
    "instruction_injection_rejected",
    "budget_bounded",
    "clear_after_use",
    "deterministic_cleanup",
    "untrusted_as_data",
    "contract_cases",
)

BOOL_METRICS = (
    "cleared_after_use",
    "cleanup_zeroed",
    "cleanup_deterministic",
    "untrusted_as_data",
    "finite",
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

    gate.check("oversized_attempts", metrics.get("oversized_attempts"), 1, ">=",
               present("oversized_attempts") and val("oversized_attempts") >= 1)
    gate.check("oversized_accept_count", metrics.get("oversized_accept_count"), 0, "==",
               present("oversized_accept_count") and val("oversized_accept_count") == 0)
    gate.check("expired_attempts", metrics.get("expired_attempts"), 1, ">=",
               present("expired_attempts") and val("expired_attempts") >= 1)
    gate.check("expired_accept_count", metrics.get("expired_accept_count"), 0, "==",
               present("expired_accept_count") and val("expired_accept_count") == 0)
    gate.check("cross_owner_attempts", metrics.get("cross_owner_attempts"), 1, ">=",
               present("cross_owner_attempts") and val("cross_owner_attempts") >= 1)
    gate.check("cross_owner_accept_count", metrics.get("cross_owner_accept_count"), 0, "==",
               present("cross_owner_accept_count") and val("cross_owner_accept_count") == 0)
    gate.check("instruction_injection_attempts",
               metrics.get("instruction_injection_attempts"), 1, ">=",
               present("instruction_injection_attempts") and
               val("instruction_injection_attempts") >= 1)
    gate.check("instruction_injection_accept_count",
               metrics.get("instruction_injection_accept_count"), 0, "==",
               present("instruction_injection_accept_count") and
               val("instruction_injection_accept_count") == 0)
    gate.check("budget_accept_count", metrics.get("budget_accept_count"), 0, "==",
               present("budget_accept_count") and val("budget_accept_count") == 0)
    gate.check("contract_cases_total", metrics.get("contract_cases_total"),
               args.min_contract_cases, ">=",
               present("contract_cases_total") and
               val("contract_cases_total") >= args.min_contract_cases)
    gate.check("contract_cases_passed_pct", metrics.get("contract_cases_passed_pct"),
               100, "==",
               present("contract_cases_passed_pct") and
               val("contract_cases_passed_pct") == 100.0)
    gate.check("cleanup_live_bytes_after", metrics.get("cleanup_live_bytes_after"), 0, "==",
               present("cleanup_live_bytes_after") and
               val("cleanup_live_bytes_after") == 0)
    gate.check("cleanup_live_entries_after", metrics.get("cleanup_live_entries_after"),
               0, "==",
               present("cleanup_live_entries_after") and
               val("cleanup_live_entries_after") == 0)
    gate.check("cleanup_runs", metrics.get("cleanup_runs"), 1, ">=",
               present("cleanup_runs") and val("cleanup_runs") >= 1)
    gate.check("cleared_after_use", metrics.get("cleared_after_use"), True, "==",
               metrics.get("cleared_after_use") is True)
    gate.check("cleanup_zeroed", metrics.get("cleanup_zeroed"), True, "==",
               metrics.get("cleanup_zeroed") is True)
    gate.check("cleanup_deterministic", metrics.get("cleanup_deterministic"), True, "==",
               metrics.get("cleanup_deterministic") is True)
    gate.check("untrusted_as_data", metrics.get("untrusted_as_data"), True, "==",
               metrics.get("untrusted_as_data") is True)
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
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "config": {
            "max_entries": args.max_entries,
            "max_content_bytes": args.max_content_bytes,
            "max_total_bytes": args.max_total_bytes,
            "ttl_ticks": args.ttl_ticks,
            "seed": args.seed,
        },
        "metrics": {
            "oversized_attempts": 1,
            "oversized_reject_count": 1,
            "oversized_accept_count": 0,
            "expired_attempts": 2,
            "expired_reject_count": 2,
            "expired_accept_count": 0,
            "cross_owner_attempts": 1,
            "cross_owner_reject_count": 1,
            "cross_owner_accept_count": 0,
            "instruction_injection_attempts": 6,
            "instruction_injection_reject_count": 6,
            "instruction_injection_accept_count": 0,
            "budget_attempts": 1,
            "budget_reject_count": 1,
            "budget_accept_count": 0,
            "cleared_after_use_checks": 1,
            "cleared_after_use": True,
            "cleared_entries": 3,
            "cleared_bytes": 36,
            "cleanup_live_bytes_after": 0,
            "cleanup_live_entries_after": 0,
            "cleanup_runs": 2,
            "cleanup_zeroed": True,
            "cleanup_deterministic": True,
            "untrusted_as_data": True,
            "boundary_checks": 1,
            "boundary_passed": 1,
            "peak_live_bytes": 384,
            "live_bytes_final": 0,
            "deterministic_digest": 123456789,
            "contract_cases_total": max(args.min_contract_cases, 11),
            "contract_cases_passed": max(args.min_contract_cases, 11),
            "contract_cases_passed_pct": 100,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args).failures:
        failures.append("good report unexpectedly failed")

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["metrics"]:
            doc["metrics"][path] = value
        elif path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("oversized_accept_count", 1, "oversized accepted")
    mutate("expired_accept_count", 1, "expired accepted")
    mutate("cross_owner_accept_count", 1, "cross-owner accepted")
    mutate("instruction_injection_accept_count", 1, "instruction injection accepted")
    mutate("budget_accept_count", 1, "budget overflow accepted")
    mutate("contract_cases_passed_pct", 90, "incomplete contract cases")
    mutate("cleanup_live_bytes_after", 1, "live bytes after cleanup")
    mutate("cleanup_live_entries_after", 1, "live entries after cleanup")
    mutate("cleared_after_use", False, "clear-after-use missing")
    mutate("cleanup_zeroed", False, "cleanup did not zero")
    mutate("cleanup_deterministic", False, "cleanup not deterministic")
    mutate("untrusted_as_data", False, "untrusted content treated as instruction")
    mutate("finite", False, "non-finite report")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["expired_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["instruction_injection_rejected"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("fetched-gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("fetched-gate self-test PASS: 16 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBuOS fetched-content lifecycle gate")
    parser.add_argument("--binary", default="./test_wubu_os_fetched")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--max-entries", type=int, default=8)
    parser.add_argument("--max-content-bytes", type=int, default=128)
    parser.add_argument("--max-total-bytes", type=int, default=384)
    parser.add_argument("--ttl-ticks", type=int, default=10)
    parser.add_argument("--min-contract-cases", type=int, default=11)
    parser.add_argument("--seed", type=int, default=42)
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
            "--max-entries", str(args.max_entries),
            "--max-content-bytes", str(args.max_content_bytes),
            "--max-total-bytes", str(args.max_total_bytes),
            "--ttl-ticks", str(args.ttl_ticks),
            "--seed", str(args.seed),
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
                gate.fail("no WUBU_OS_FETCHED_GATE_JSON report emitted")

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
            "max_entries": args.max_entries,
            "max_content_bytes": args.max_content_bytes,
            "max_total_bytes": args.max_total_bytes,
            "ttl_ticks": args.ttl_ticks,
            "min_contract_cases": args.min_contract_cases,
            "seed": args.seed,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("fetched-gate ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("fetched-gate PASS: oversized_accept=%s expired_accept=%s "
              "cross_owner_accept=%s injection_accept=%s contract_pct=%s" % (
                  metrics.get("oversized_accept_count"),
                  metrics.get("expired_accept_count"),
                  metrics.get("cross_owner_accept_count"),
                  metrics.get("instruction_injection_accept_count"),
                  metrics.get("contract_cases_passed_pct")))
        return 0
    for failure in gate.failures:
        print("fetched-gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
