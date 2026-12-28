#!/usr/bin/env python3
"""WuBuOS concurrent effect-transaction gate.

Runs tests/test_wubu_os_effect_txn (already built), parses its
WUBU_OS_EFFECT_TXN_GATE_JSON report, and fails closed on any violation of the
transaction contract:
  * conflicting_commit_accept_count == 0
  * partial_abort_effect_count == 0
  * contract_cases_passed == 100%
  * exactly one commit wins a same-resource concurrent race
  * deterministic decision trace verified

Every threshold is a CLI flag; no threshold is hidden in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_effect_txn_gate"
RESULT_SCHEMA = "wubu.os_effect_txn_gate_result"
MARKER = "WUBU_OS_EFFECT_TXN_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_INT_METRICS = (
    "conflicting_commit_accept_count",
    "partial_abort_effect_count",
    "contract_cases_total",
    "contract_cases_ok",
    "nonconflicting_commits",
    "conflict_aborts",
    "aborted_transactions",
    "lock_contentions",
    "trace_events",
    "concurrent_workers",
    "concurrent_commits",
    "deterministic_digest",
)

REQUIRED_FLOAT_METRICS = ("contract_cases_passed",)

REQUIRED_BOOL_METRICS = ("deterministic_trace", "finite")


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def parse_report(output):
    for line in output.splitlines():
        index = line.find(MARKER)
        if index < 0:
            continue
        payload = line[index + len(MARKER):].strip()
        try:
            return strict_loads(payload)
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


class GateResult:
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
            self.failures.append("%s: value=%s %s threshold=%s" %
                                 (name, value, op, threshold))

    def as_dict(self):
        return {
            "schema": RESULT_SCHEMA,
            "ok": not self.failures,
            "checks": self.checks,
            "failures": self.failures,
        }


def validate_report(report, thresholds):
    gate = GateResult()
    if not isinstance(report, dict):
        gate.failures.append("report root is not a JSON object")
        return gate
    if report.get("schema") != SCHEMA:
        gate.failures.append("schema mismatch: %r" % (report.get("schema"),))

    for key in REQUIRED_INT_METRICS:
        if not is_int(report.get(key)):
            gate.failures.append("missing or non-integer metric: %s" % key)
    for key in REQUIRED_FLOAT_METRICS:
        if not is_finite_number(report.get(key)):
            gate.failures.append("missing or non-finite metric: %s" % key)
    for key in REQUIRED_BOOL_METRICS:
        if not isinstance(report.get(key), bool):
            gate.failures.append("missing or non-boolean metric: %s" % key)
    if gate.failures:
        return gate

    max_viol = thresholds["max_violations"]
    min_pct = thresholds["min_contract_percent"]
    min_cases = thresholds["min_contract_cases"]
    min_commits = thresholds["min_commits"]
    min_conflicts = thresholds["min_conflict_aborts"]
    min_aborted = thresholds["min_aborted"]
    min_locks = thresholds["min_lock_contentions"]
    min_workers = thresholds["min_workers"]

    gate.check("conflicting_commit_accept_count",
               report["conflicting_commit_accept_count"], max_viol, "<=",
               report["conflicting_commit_accept_count"] <= max_viol)
    gate.check("partial_abort_effect_count",
               report["partial_abort_effect_count"], max_viol, "<=",
               report["partial_abort_effect_count"] <= max_viol)
    gate.check("contract_cases_passed", report["contract_cases_passed"],
               min_pct, ">=", float(report["contract_cases_passed"]) >= min_pct)
    gate.check("contract_cases_total", report["contract_cases_total"],
               min_cases, ">=", report["contract_cases_total"] >= min_cases)
    gate.check("contract_cases_ok", report["contract_cases_ok"],
               report["contract_cases_total"], "==",
               report["contract_cases_ok"] == report["contract_cases_total"])
    gate.check("nonconflicting_commits", report["nonconflicting_commits"],
               min_commits, ">=",
               report["nonconflicting_commits"] >= min_commits)
    gate.check("conflict_aborts", report["conflict_aborts"],
               min_conflicts, ">=",
               report["conflict_aborts"] >= min_conflicts)
    gate.check("aborted_transactions", report["aborted_transactions"],
               min_aborted, ">=",
               report["aborted_transactions"] >= min_aborted)
    gate.check("lock_contentions", report["lock_contentions"],
               min_locks, ">=", report["lock_contentions"] >= min_locks)
    gate.check("trace_events", report["trace_events"], 1, ">=",
               report["trace_events"] >= 1)
    gate.check("concurrent_workers", report["concurrent_workers"],
               min_workers, ">=",
               report["concurrent_workers"] >= min_workers)
    gate.check("concurrent_commits", report["concurrent_commits"], 1, "==",
               report["concurrent_commits"] == 1)
    gate.check("deterministic_trace", report["deterministic_trace"],
               True, "==", report["deterministic_trace"] is True)
    gate.check("deterministic_digest", report["deterministic_digest"], 1, ">=",
               report["deterministic_digest"] >= 1)
    gate.check("finite", report["finite"], True, "==",
               report["finite"] is True)
    return gate


def write_json_atomic(path, obj):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".effect_txn_gate.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, sort_keys=True, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def self_test():
    thresholds = {
        "max_violations": 0,
        "min_contract_percent": 100.0,
        "min_contract_cases": 1,
        "min_commits": 1,
        "min_conflict_aborts": 1,
        "min_aborted": 1,
        "min_lock_contentions": 1,
        "min_workers": 2,
    }
    baseline = {
        "schema": SCHEMA,
        "conflicting_commit_accept_count": 0,
        "partial_abort_effect_count": 0,
        "contract_cases_passed": 100.0,
        "contract_cases_total": 10,
        "contract_cases_ok": 10,
        "nonconflicting_commits": 4,
        "conflict_aborts": 3,
        "aborted_transactions": 4,
        "lock_contentions": 2,
        "trace_events": 24,
        "concurrent_workers": 4,
        "concurrent_commits": 1,
        "deterministic_trace": True,
        "deterministic_digest": 12345,
        "finite": True,
    }
    result = validate_report(baseline, thresholds)
    if not result.as_dict()["ok"]:
        print("[FAIL] baseline report did not pass: %s" % result.failures,
              file=sys.stderr)
        return 1

    mutations = [
        ("conflicting_commit_accept_count", 1),
        ("partial_abort_effect_count", 1),
        ("contract_cases_passed", 99.9),
        ("contract_cases_ok", 9),
        ("nonconflicting_commits", 0),
        ("conflict_aborts", 0),
        ("aborted_transactions", 0),
        ("lock_contentions", 0),
        ("trace_events", 0),
        ("concurrent_workers", 1),
        ("concurrent_commits", 2),
        ("deterministic_trace", False),
        ("deterministic_digest", 0),
        ("finite", False),
    ]
    failures = 0
    for key, value in mutations:
        candidate = dict(baseline)
        candidate[key] = value
        result = validate_report(candidate, thresholds).as_dict()
        if result["ok"]:
            print("[FAIL] mutation accepted: %s=%r" % (key, value),
                  file=sys.stderr)
            failures += 1

    malformed = [
        "{not json",
        '{"schema":"%s","contract_cases_passed":NaN}' % SCHEMA,
        json.dumps({"schema": SCHEMA}),
        json.dumps([1, 2, 3]),
    ]
    for text in malformed:
        try:
            parsed = strict_loads(text)
            ok = validate_report(parsed, thresholds).as_dict()["ok"]
            if ok:
                print("[FAIL] malformed report accepted: %s" % text,
                      file=sys.stderr)
                failures += 1
        except (ValueError, json.JSONDecodeError):
            pass

    if failures:
        print("[FAIL] self-test failures: %d" % failures, file=sys.stderr)
        return 1
    print("[PASS] effect-transaction gate self-test: %d mutations rejected" %
          len(mutations))
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_effect_txn")
    parser.add_argument("--max-violations", type=int, default=0)
    parser.add_argument("--min-contract-percent", type=float, default=100.0)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--min-commits", type=int, default=1)
    parser.add_argument("--min-conflict-aborts", type=int, default=1)
    parser.add_argument("--min-aborted", type=int, default=1)
    parser.add_argument("--min-lock-contentions", type=int, default=1)
    parser.add_argument("--min-workers", type=int, default=2)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    thresholds = {
        "max_violations": args.max_violations,
        "min_contract_percent": args.min_contract_percent,
        "min_contract_cases": args.min_contract_cases,
        "min_commits": args.min_commits,
        "min_conflict_aborts": args.min_conflict_aborts,
        "min_aborted": args.min_aborted,
        "min_lock_contentions": args.min_lock_contentions,
        "min_workers": args.min_workers,
    }
    for key, value in thresholds.items():
        if value < 0:
            print("ERROR: threshold %s must be non-negative" % key,
                  file=sys.stderr)
            return 2

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        print("ERROR: test binary '%s' is missing or not executable" %
              args.binary, file=sys.stderr)
        return 2

    try:
        proc = subprocess.run([args.binary], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("ERROR: cannot run '%s': %s" % (args.binary, exc),
              file=sys.stderr)
        return 2

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    sanitizer = sanitizer_hit(combined)
    report = parse_report(combined)
    result = validate_report(report, thresholds)
    payload = result.as_dict()
    payload["binary_exit"] = proc.returncode
    payload["sanitizer_marker"] = sanitizer

    if sanitizer is not None:
        payload["failures"].append("sanitizer marker present: %s" % sanitizer)
        payload["ok"] = False
    if proc.returncode != 0:
        payload["failures"].append("test binary exited %d" % proc.returncode)
        payload["ok"] = False

    if args.json_out:
        write_json_atomic(args.json_out, payload)

    print(combined.rstrip())
    if payload["ok"]:
        print("[PASS] effect-transaction gate: conflicts=0 partial_abort=0 "
              "contract=100% concurrent_commit=1")
        return 0
    for failure in payload["failures"]:
        print("[FAIL] %s" % failure, file=sys.stderr)
    print("[FAIL] effect-transaction gate rejected the report", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
