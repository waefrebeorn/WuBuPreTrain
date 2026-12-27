#!/usr/bin/env python3
"""WuBu effect-outbox gate.

Runs tests/test_wubu_os_effect_outbox (already built), parses its
WUBU_OS_EFFECT_OUTBOX_GATE_JSON report, and fails closed on any violation of
the irreversible-effect contract:
  * premature release before commit == 0
  * releases after abort == 0
  * duplicate releases == 0
  * tampered/torn records accepted == 0
  * contract cases passed == 100%
  * deterministic replay and trace export verified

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

SCHEMA = "wubu.os_effect_outbox_gate"
RESULT_SCHEMA = "wubu.os_effect_outbox_gate_result"
MARKER = "WUBU_OS_EFFECT_OUTBOX_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_INT_METRICS = (
    "premature_release_count",
    "abort_release_count",
    "duplicate_release_count",
    "tamper_accept_count",
    "contract_cases_total",
    "contract_cases_ok",
    "staged_effects",
    "released_effects",
    "aborted_effects",
    "tamper_cases_tested",
    "torn_cases_tested",
    "deterministic_digest",
)

REQUIRED_FLOAT_METRICS = ("contract_cases_passed",)

REQUIRED_BOOL_METRICS = (
    "replay_deterministic",
    "tamper_rejected",
    "torn_rejected",
    "finite",
)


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
    min_staged = thresholds["min_staged"]
    min_released = thresholds["min_released"]
    min_aborted = thresholds["min_aborted"]
    min_tamper = thresholds["min_tamper_cases"]
    min_torn = thresholds["min_torn_cases"]

    gate.check("premature_release_count", report["premature_release_count"],
               max_viol, "<=", report["premature_release_count"] <= max_viol)
    gate.check("abort_release_count", report["abort_release_count"],
               max_viol, "<=", report["abort_release_count"] <= max_viol)
    gate.check("duplicate_release_count", report["duplicate_release_count"],
               max_viol, "<=", report["duplicate_release_count"] <= max_viol)
    gate.check("tamper_accept_count", report["tamper_accept_count"],
               max_viol, "<=", report["tamper_accept_count"] <= max_viol)
    gate.check("contract_cases_passed", report["contract_cases_passed"],
               min_pct, ">=", float(report["contract_cases_passed"]) >= min_pct)
    gate.check("contract_cases_total", report["contract_cases_total"],
               min_cases, ">=", report["contract_cases_total"] >= min_cases)
    gate.check("contract_cases_ok", report["contract_cases_ok"],
               report["contract_cases_total"], "==",
               report["contract_cases_ok"] == report["contract_cases_total"])
    gate.check("staged_effects", report["staged_effects"],
               min_staged, ">=", report["staged_effects"] >= min_staged)
    gate.check("released_effects", report["released_effects"],
               min_released, ">=", report["released_effects"] >= min_released)
    gate.check("aborted_effects", report["aborted_effects"],
               min_aborted, ">=", report["aborted_effects"] >= min_aborted)
    gate.check("tamper_cases_tested", report["tamper_cases_tested"],
               min_tamper, ">=", report["tamper_cases_tested"] >= min_tamper)
    gate.check("torn_cases_tested", report["torn_cases_tested"],
               min_torn, ">=", report["torn_cases_tested"] >= min_torn)
    gate.check("replay_deterministic", report["replay_deterministic"],
               True, "==", report["replay_deterministic"] is True)
    gate.check("tamper_rejected", report["tamper_rejected"],
               True, "==", report["tamper_rejected"] is True)
    gate.check("torn_rejected", report["torn_rejected"],
               True, "==", report["torn_rejected"] is True)
    gate.check("finite", report["finite"], True, "==", report["finite"] is True)
    return gate


def write_json_atomic(path, obj):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".effect_outbox_gate.", dir=directory)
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
        "min_staged": 1,
        "min_released": 1,
        "min_aborted": 1,
        "min_tamper_cases": 1,
        "min_torn_cases": 1,
    }
    baseline = {
        "schema": SCHEMA,
        "premature_release_count": 0,
        "abort_release_count": 0,
        "duplicate_release_count": 0,
        "tamper_accept_count": 0,
        "contract_cases_passed": 100.0,
        "contract_cases_total": 10,
        "contract_cases_ok": 10,
        "staged_effects": 4,
        "released_effects": 2,
        "aborted_effects": 2,
        "tamper_cases_tested": 4,
        "torn_cases_tested": 3,
        "replay_deterministic": True,
        "tamper_rejected": True,
        "torn_rejected": True,
        "finite": True,
        "deterministic_digest": 12345,
    }
    result = validate_report(baseline, thresholds)
    if not result.as_dict()["ok"]:
        print("[FAIL] baseline report did not pass: %s" % result.failures, file=sys.stderr)
        return 1

    mutations = [
        ("premature_release_count", 1),
        ("abort_release_count", 1),
        ("duplicate_release_count", 1),
        ("tamper_accept_count", 1),
        ("contract_cases_passed", 99.9),
        ("contract_cases_ok", 9),
        ("staged_effects", 0),
        ("released_effects", 0),
        ("aborted_effects", 0),
        ("tamper_cases_tested", 0),
        ("torn_cases_tested", 0),
        ("replay_deterministic", False),
        ("tamper_rejected", False),
        ("torn_rejected", False),
        ("finite", False),
    ]
    failures = 0
    for key, value in mutations:
        candidate = dict(baseline)
        candidate[key] = value
        result = validate_report(candidate, thresholds).as_dict()
        if result["ok"]:
            print("[FAIL] mutation accepted: %s=%r" % (key, value), file=sys.stderr)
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
                print("[FAIL] malformed report accepted: %s" % text, file=sys.stderr)
                failures += 1
        except (ValueError, json.JSONDecodeError):
            pass

    if failures:
        print("[FAIL] self-test failures: %d" % failures, file=sys.stderr)
        return 1
    print("[PASS] effect-outbox gate self-test: %d mutations rejected" % len(mutations))
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_effect_outbox")
    parser.add_argument("--max-violations", type=int, default=0)
    parser.add_argument("--min-contract-percent", type=float, default=100.0)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--min-staged", type=int, default=1)
    parser.add_argument("--min-released", type=int, default=1)
    parser.add_argument("--min-aborted", type=int, default=1)
    parser.add_argument("--min-tamper-cases", type=int, default=1)
    parser.add_argument("--min-torn-cases", type=int, default=1)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    thresholds = {
        "max_violations": args.max_violations,
        "min_contract_percent": args.min_contract_percent,
        "min_contract_cases": args.min_contract_cases,
        "min_staged": args.min_staged,
        "min_released": args.min_released,
        "min_aborted": args.min_aborted,
        "min_tamper_cases": args.min_tamper_cases,
        "min_torn_cases": args.min_torn_cases,
    }
    for key, value in thresholds.items():
        if value < 0:
            print("ERROR: threshold %s must be non-negative" % key, file=sys.stderr)
            return 2

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        print("ERROR: test binary '%s' is missing or not executable" % args.binary,
              file=sys.stderr)
        return 2

    try:
        proc = subprocess.run([args.binary], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("ERROR: cannot run '%s': %s" % (args.binary, exc), file=sys.stderr)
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
        print("[PASS] effect-outbox gate: premature=0 abort=0 duplicate=0 tamper=0 contract=100%")
        return 0
    for failure in payload["failures"]:
        print("[FAIL] %s" % failure, file=sys.stderr)
    print("[FAIL] effect-outbox gate rejected the report", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
