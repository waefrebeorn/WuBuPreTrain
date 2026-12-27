#!/usr/bin/env python3
"""WuBu wubuos pre-effect taint-log gate.

Runs the contract test binary (test_wubu_os_taint_log), parses its
WUBU_OS_TAINT_LOG_GATE_JSON report, and fails closed on any violation of the
pre-effect taint-log contract:
  * unlogged_effect_count == 0
  * broken_chain_accept_count == 0
  * tainted_unreviewed_accept_count == 0
  * replay_mismatch_count == 0
  * contract_cases_passed == 100%
  * pre-effect record, missing pre-log denial, tainted denial, reviewed
    allowance, broken-chain rejection and deterministic replay all hold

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

SCHEMA = "wubu.os_taint_log_gate"
RESULT_SCHEMA = "wubu.os_taint_log_gate_result"
MARKER = "WUBU_OS_TAINT_LOG_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_INT_METRICS = (
    "contract_cases_total",
    "contract_cases_ok",
    "unlogged_effect_count",
    "broken_chain_accept_count",
    "tainted_unreviewed_accept_count",
    "replay_mismatch_count",
    "gate_calls",
    "allowed_effects",
    "denied_effects",
    "tainted_denied",
    "reviewed_allowed",
    "records_replayed",
    "log_bytes",
)

REQUIRED_FLOAT_METRICS = (
    "contract_cases_passed",
    "mean_gate_us",
    "max_gate_us",
    "max_sync_gate_us",
)

REQUIRED_BOOL_METRICS = (
    "preeffect_recorded",
    "missing_prelog_denies",
    "tainted_unreviewed_denied",
    "reviewed_clean_allowed",
    "broken_chain_rejected",
    "replay_deterministic",
    "windows_configurable",
    "bounds_fail_closed",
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

    gate.check("unlogged_effect_count", report["unlogged_effect_count"],
               thresholds["max_unlogged"], "<=",
               report["unlogged_effect_count"] <= thresholds["max_unlogged"])
    gate.check("broken_chain_accept_count", report["broken_chain_accept_count"],
               thresholds["max_broken_chain_accept"], "<=",
               report["broken_chain_accept_count"] <= thresholds["max_broken_chain_accept"])
    gate.check("tainted_unreviewed_accept_count",
               report["tainted_unreviewed_accept_count"],
               thresholds["max_tainted_unreviewed_accept"], "<=",
               report["tainted_unreviewed_accept_count"] <=
               thresholds["max_tainted_unreviewed_accept"])
    gate.check("replay_mismatch_count", report["replay_mismatch_count"],
               thresholds["max_replay_mismatch"], "<=",
               report["replay_mismatch_count"] <= thresholds["max_replay_mismatch"])
    gate.check("contract_cases_passed", report["contract_cases_passed"],
               thresholds["min_contract_percent"], ">=",
               float(report["contract_cases_passed"]) >= thresholds["min_contract_percent"])
    gate.check("contract_cases_total", report["contract_cases_total"],
               thresholds["min_contract_cases"], ">=",
               report["contract_cases_total"] >= thresholds["min_contract_cases"])
    gate.check("contract_cases_ok", report["contract_cases_ok"],
               report["contract_cases_total"], "==",
               report["contract_cases_ok"] == report["contract_cases_total"])
    gate.check("gate_calls", report["gate_calls"], thresholds["min_gate_calls"], ">=",
               report["gate_calls"] >= thresholds["min_gate_calls"])
    gate.check("allowed_effects", report["allowed_effects"],
               thresholds["min_allowed"], ">=",
               report["allowed_effects"] >= thresholds["min_allowed"])
    gate.check("denied_effects", report["denied_effects"],
               thresholds["min_denied"], ">=",
               report["denied_effects"] >= thresholds["min_denied"])
    gate.check("tainted_denied", report["tainted_denied"],
               thresholds["min_tainted_denied"], ">=",
               report["tainted_denied"] >= thresholds["min_tainted_denied"])
    gate.check("reviewed_allowed", report["reviewed_allowed"],
               thresholds["min_reviewed_allowed"], ">=",
               report["reviewed_allowed"] >= thresholds["min_reviewed_allowed"])
    gate.check("records_replayed", report["records_replayed"],
               thresholds["min_records_replayed"], ">=",
               report["records_replayed"] >= thresholds["min_records_replayed"])
    gate.check("log_bytes", report["log_bytes"],
               thresholds["min_log_bytes"], ">=",
               report["log_bytes"] >= thresholds["min_log_bytes"])
    for key in ("mean_gate_us", "max_gate_us", "max_sync_gate_us"):
        gate.check(key, report[key], 0.0, ">=", float(report[key]) >= 0.0)

    for key in REQUIRED_BOOL_METRICS:
        gate.check(key, report[key], True, "==", report[key] is True)
    return gate


def write_json_atomic(path, obj):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".taint_log_gate.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, sort_keys=True, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def default_thresholds():
    return {
        "max_unlogged": 0,
        "max_broken_chain_accept": 0,
        "max_tainted_unreviewed_accept": 0,
        "max_replay_mismatch": 0,
        "min_contract_percent": 100.0,
        "min_contract_cases": 1,
        "min_gate_calls": 1,
        "min_allowed": 1,
        "min_denied": 1,
        "min_tainted_denied": 1,
        "min_reviewed_allowed": 1,
        "min_records_replayed": 1,
        "min_log_bytes": 1,
    }


def baseline_report():
    return {
        "schema": SCHEMA,
        "contract_cases_passed": 100.0,
        "contract_cases_total": 12,
        "contract_cases_ok": 12,
        "unlogged_effect_count": 0,
        "broken_chain_accept_count": 0,
        "tainted_unreviewed_accept_count": 0,
        "replay_mismatch_count": 0,
        "gate_calls": 5,
        "allowed_effects": 2,
        "denied_effects": 1,
        "tainted_denied": 1,
        "reviewed_allowed": 1,
        "records_replayed": 5,
        "log_bytes": 900,
        "mean_gate_us": 12.5,
        "max_gate_us": 25.0,
        "max_sync_gate_us": 400.0,
        "preeffect_recorded": True,
        "missing_prelog_denies": True,
        "tainted_unreviewed_denied": True,
        "reviewed_clean_allowed": True,
        "broken_chain_rejected": True,
        "replay_deterministic": True,
        "windows_configurable": True,
        "bounds_fail_closed": True,
        "finite": True,
    }


def self_test():
    thresholds = default_thresholds()
    baseline = baseline_report()
    if not validate_report(baseline, thresholds).as_dict()["ok"]:
        print("[FAIL] baseline report did not pass", file=sys.stderr)
        return 1

    mutations = [
        ("unlogged_effect_count", 1),
        ("broken_chain_accept_count", 1),
        ("tainted_unreviewed_accept_count", 1),
        ("replay_mismatch_count", 1),
        ("contract_cases_passed", 99.9),
        ("contract_cases_ok", 11),
        ("contract_cases_total", 0),
        ("gate_calls", 0),
        ("allowed_effects", 0),
        ("denied_effects", 0),
        ("tainted_denied", 0),
        ("reviewed_allowed", 0),
        ("records_replayed", 0),
        ("log_bytes", 0),
        ("mean_gate_us", -1.0),
        ("max_gate_us", -1.0),
        ("max_sync_gate_us", -1.0),
        ("preeffect_recorded", False),
        ("missing_prelog_denies", False),
        ("tainted_unreviewed_denied", False),
        ("reviewed_clean_allowed", False),
        ("broken_chain_rejected", False),
        ("replay_deterministic", False),
        ("windows_configurable", False),
        ("bounds_fail_closed", False),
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
    print("[PASS] taint-log gate self-test: %d mutations rejected" % len(mutations))
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_taint_log")
    parser.add_argument("--max-unlogged", type=int, default=0)
    parser.add_argument("--max-broken-chain-accept", type=int, default=0)
    parser.add_argument("--max-tainted-unreviewed-accept", type=int, default=0)
    parser.add_argument("--max-replay-mismatch", type=int, default=0)
    parser.add_argument("--min-contract-percent", type=float, default=100.0)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--min-gate-calls", type=int, default=1)
    parser.add_argument("--min-allowed", type=int, default=1)
    parser.add_argument("--min-denied", type=int, default=1)
    parser.add_argument("--min-tainted-denied", type=int, default=1)
    parser.add_argument("--min-reviewed-allowed", type=int, default=1)
    parser.add_argument("--min-records-replayed", type=int, default=1)
    parser.add_argument("--min-log-bytes", type=int, default=1)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    thresholds = {
        "max_unlogged": args.max_unlogged,
        "max_broken_chain_accept": args.max_broken_chain_accept,
        "max_tainted_unreviewed_accept": args.max_tainted_unreviewed_accept,
        "max_replay_mismatch": args.max_replay_mismatch,
        "min_contract_percent": args.min_contract_percent,
        "min_contract_cases": args.min_contract_cases,
        "min_gate_calls": args.min_gate_calls,
        "min_allowed": args.min_allowed,
        "min_denied": args.min_denied,
        "min_tainted_denied": args.min_tainted_denied,
        "min_reviewed_allowed": args.min_reviewed_allowed,
        "min_records_replayed": args.min_records_replayed,
        "min_log_bytes": args.min_log_bytes,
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
                              timeout=120)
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
        print("[PASS] taint-log gate: unlogged=0 broken-chain=0 tainted-unreviewed=0 "
              "replay-mismatch=0 contract=100%")
        return 0
    for failure in payload["failures"]:
        print("[FAIL] %s" % failure, file=sys.stderr)
    print("[FAIL] taint-log gate rejected the report", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
