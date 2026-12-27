#!/usr/bin/env python3
"""WuBu signed skill-admission gate for wubuos.

Runs the C contract binary (test_wubu_os_skill_admit), parses its
WUBU_OS_SKILL_ADMIT_GATE_JSON report and fails loudly (non-zero exit) on any
numeric-bar violation:

  * unsigned_skill_accept_count == 0
  * tampered_skill_accept_count == 0
  * unknown_signer_accept_count == 0
  * contract_cases_passed_pct == 100.0 (with >= --min-contract-cases cases)
  * deterministic_trace_diffs == 0
  * admitted_count >= --min-admitted-count (avoid vacuous deny-all)
  * unsigned/tampered/unknown rejected counts >= their minimums
  * every fixture true and the C report marked passed=true

Every numeric threshold is a CLI flag; none is hardcoded in the measurement
body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_skill_admit_gate/1"
RESULT_SCHEMA = "wubu.os_skill_admit_gate_result/1"
MARKER = "WUBU_OS_SKILL_ADMIT_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "contract_cases",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "unsigned_skill_accept_count",
    "tampered_skill_accept_count",
    "unknown_signer_accept_count",
    "deterministic_trace_diffs",
    "admitted_count",
    "unsigned_rejected_count",
    "tampered_rejected_count",
    "unknown_signer_rejected_count",
    "trace_entries",
    "trace_digest",
)

REQUIRED_FIXTURES = (
    "signed_skill_admitted",
    "unsigned_skill_rejected",
    "tampered_skill_rejected",
    "unknown_signer_rejected",
    "revoked_signer_rejected",
    "empty_trust_root_fails_closed",
    "bounded_trace_ring",
    "deterministic_decision_trace",
    "trace_replayable_entries",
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
        if not _is_finite_number(metrics[key]):
            gate.fail("metric %s is not a finite number: %r" %
                      (key, metrics[key]))
    for key in BOOL_METRICS:
        if metrics.get(key) is not True:
            gate.fail("%s: expected true, got %r" % (key, metrics.get(key)))
    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture: %s" % key)
        elif fixtures[key] is not True:
            gate.fail("fixture %s failed" % key)

    def m(key, default=0.0):
        value = metrics.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        if not math.isfinite(float(value)):
            return default
        return value

    gate.check("unsigned_skill_accept_count",
               m("unsigned_skill_accept_count"), 0, "==",
               m("unsigned_skill_accept_count") == 0)
    gate.check("tampered_skill_accept_count",
               m("tampered_skill_accept_count"), 0, "==",
               m("tampered_skill_accept_count") == 0)
    gate.check("unknown_signer_accept_count",
               m("unknown_signer_accept_count"), 0, "==",
               m("unknown_signer_accept_count") == 0)
    gate.check("contract_cases_passed_pct", m("contract_cases_passed_pct"),
               100.0, "==", m("contract_cases_passed_pct") == 100.0)
    gate.check("contract_cases", m("contract_cases"), args.min_contract_cases,
               ">=", m("contract_cases") >= args.min_contract_cases)
    gate.check("contract_cases_passed", m("contract_cases_passed"),
               m("contract_cases"), "==",
               m("contract_cases_passed") == m("contract_cases"))
    gate.check("deterministic_trace_diffs", m("deterministic_trace_diffs"), 0,
               "==", m("deterministic_trace_diffs") == 0)
    gate.check("admitted_count", m("admitted_count"), args.min_admitted_count,
               ">=", m("admitted_count") >= args.min_admitted_count)
    gate.check("unsigned_rejected_count", m("unsigned_rejected_count"),
               args.min_unsigned_rejected, ">=",
               m("unsigned_rejected_count") >= args.min_unsigned_rejected)
    gate.check("tampered_rejected_count", m("tampered_rejected_count"),
               args.min_tampered_rejected, ">=",
               m("tampered_rejected_count") >= args.min_tampered_rejected)
    gate.check("unknown_signer_rejected_count",
               m("unknown_signer_rejected_count"),
               args.min_unknown_rejected, ">=",
               m("unknown_signer_rejected_count") >= args.min_unknown_rejected)
    if report.get("passed") is not True:
        gate.fail("C gate report marked passed=false")
    return gate


def _run_binary(binary, args, timeout):
    try:
        proc = subprocess.run([binary] + args, capture_output=True, text=True,
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "metrics": {
            "contract_cases": max(args.min_contract_cases, 40),
            "contract_cases_passed": max(args.min_contract_cases, 40),
            "contract_cases_passed_pct": 100.0,
            "unsigned_skill_accept_count": 0,
            "tampered_skill_accept_count": 0,
            "unknown_signer_accept_count": 0,
            "deterministic_trace_diffs": 0,
            "admitted_count": max(args.min_admitted_count, 1),
            "unsigned_rejected_count": max(args.min_unsigned_rejected, 1),
            "tampered_rejected_count": max(args.min_tampered_rejected, 1),
            "unknown_signer_rejected_count": max(
                args.min_unknown_rejected, 1),
            "trace_entries": 4,
            "trace_digest": 123456789,
            "finite": True,
        },
        "fixtures": {name: True for name in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args).failures:
        failures.append("good report was rejected")

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["metrics"]:
            doc["metrics"][path] = value
        elif path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc[path] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("unsigned_skill_accept_count", 1, "unsigned skill accepted")
    mutate("tampered_skill_accept_count", 1, "tampered skill accepted")
    mutate("unknown_signer_accept_count", 1, "unknown signer accepted")
    mutate("contract_cases_passed_pct", 99.0, "contract pass pct below 100")
    mutate("contract_cases", args.min_contract_cases - 1, "too few cases")
    mutate("deterministic_trace_diffs", 1, "non-deterministic trace")
    mutate("admitted_count", 0, "vacuous deny-all")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("deterministic_decision_trace", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["trace_digest"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["trace_digest"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("skill-admit gate self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("skill-admit gate self-test PASS: 12 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu wubuos signed skill-admission contract gate")
    parser.add_argument("--binary", default="./test_wubu_os_skill_admit")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-admitted-count", type=int, default=1)
    parser.add_argument("--min-unsigned-rejected", type=int, default=1)
    parser.add_argument("--min-tampered-rejected", type=int, default=2)
    parser.add_argument("--min-unknown-rejected", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("contract binary missing or not executable: %s" % binary)

    report = None
    if not gate.failures:
        rc, out, err = _run_binary(binary, ["--gate"], args.timeout)
        if rc is None:
            gate.fail("failed to execute %s: %s" % (binary, err))
        else:
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in contract binary" % hit)
            if rc != 0:
                gate.fail("contract binary exited with rc=%d" % rc)
            report = _parse_report(out)
            if report is None:
                gate.fail("no WUBU_OS_SKILL_ADMIT_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        metrics = report.get("metrics") if isinstance(
            report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(
            report.get("fixtures"), dict) else {}
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_contract_cases": args.min_contract_cases,
            "min_admitted_count": args.min_admitted_count,
            "min_unsigned_rejected": args.min_unsigned_rejected,
            "min_tampered_rejected": args.min_tampered_rejected,
            "min_unknown_rejected": args.min_unknown_rejected,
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
            print("skill-admit gate ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("skill-admit gate PASS: cases=%s/%s (%.2f%%) "
              "unsigned_accept=%s tampered_accept=%s unknown_accept=%s "
              "trace_diffs=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases"),
                  float(metrics.get("contract_cases_passed_pct",
                                    float("nan"))),
                  metrics.get("unsigned_skill_accept_count"),
                  metrics.get("tampered_skill_accept_count"),
                  metrics.get("unknown_signer_accept_count"),
                  metrics.get("deterministic_trace_diffs")))
        return 0
    for failure in gate.failures:
        print("skill-admit gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())