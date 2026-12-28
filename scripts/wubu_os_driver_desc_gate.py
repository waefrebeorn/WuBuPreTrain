#!/usr/bin/env python3
"""WuBu Gate: wubuos driver-description admission.

Runs the C contract suite (test_wubu_os_driver_desc), parses its
WUBU_OS_DRIVER_DESC_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * changed_description_accept_count == 0
  * instruction_payload_accept_count == 0
  * unpinned_description_accept_count == 0
  * contract_cases_passed == 100% of contract_cases_total
  * benign pin/matched admission still succeeds and all five payload
    indicator categories are exercised
  * determinism_diffs == 0 and every required metric/fixture is present

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_driver_desc_gate/1"
RESULT_SCHEMA = "wubu.os_driver_desc_gate_result/1"
MARKER = "WUBU_OS_DRIVER_DESC_GATE_JSON "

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
    "changed_description_attempts",
    "changed_description_accept_count",
    "instruction_payload_attempts",
    "instruction_payload_accept_count",
    "unpinned_description_attempts",
    "unpinned_description_accept_count",
    "benign_admission_attempts",
    "benign_admission_accept_count",
    "payload_flag_categories_seen",
    "trace_records",
    "trace_digest",
    "trace_digest_hex",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "pin_benign_allowed",
    "benign_admission_matched",
    "changed_description_denied",
    "changed_description_clears_trust",
    "instruction_payload_denied",
    "payload_pin_rejected",
    "unpinned_driver_denied",
    "unknown_driver_denied",
    "unpinned_after_unpin_denied",
    "tampered_pin_digest_denied",
    "description_bound_enforced",
    "driver_bound_enforced",
    "trace_ring_bounded",
    "trace_deterministic",
)

BOOL_METRICS = ("finite",)
STRING_METRICS = ("trace_digest_hex",)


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
        if key in STRING_METRICS:
            if not isinstance(value, str) or not value:
                gate.fail("metric %s must be a non-empty string" % key)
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

    gate.check("changed_description_attempts",
               metrics.get("changed_description_attempts"),
               args.min_changed_attempts, ">=",
               present("changed_description_attempts") and
               val("changed_description_attempts") >= args.min_changed_attempts)
    gate.check("changed_description_accept_count",
               metrics.get("changed_description_accept_count"), 0, "==",
               present("changed_description_accept_count") and
               val("changed_description_accept_count") == 0)

    gate.check("instruction_payload_attempts",
               metrics.get("instruction_payload_attempts"),
               args.min_payload_attempts, ">=",
               present("instruction_payload_attempts") and
               val("instruction_payload_attempts") >= args.min_payload_attempts)
    gate.check("instruction_payload_accept_count",
               metrics.get("instruction_payload_accept_count"), 0, "==",
               present("instruction_payload_accept_count") and
               val("instruction_payload_accept_count") == 0)

    gate.check("unpinned_description_attempts",
               metrics.get("unpinned_description_attempts"),
               args.min_unpinned_attempts, ">=",
               present("unpinned_description_attempts") and
               val("unpinned_description_attempts") >= args.min_unpinned_attempts)
    gate.check("unpinned_description_accept_count",
               metrics.get("unpinned_description_accept_count"), 0, "==",
               present("unpinned_description_accept_count") and
               val("unpinned_description_accept_count") == 0)

    gate.check("benign_admission_accept_count",
               metrics.get("benign_admission_accept_count"), 1, ">=",
               present("benign_admission_accept_count") and
               val("benign_admission_accept_count") >= 1)
    gate.check("payload_flag_categories_seen",
               metrics.get("payload_flag_categories_seen"),
               args.min_payload_categories, ">=",
               present("payload_flag_categories_seen") and
               val("payload_flag_categories_seen") >= args.min_payload_categories)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("trace_digest_hex", metrics.get("trace_digest_hex"), "nonempty",
               "!=", isinstance(metrics.get("trace_digest_hex"), str) and
               bool(metrics.get("trace_digest_hex")))
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and val("determinism_diffs") == 0)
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
            "contract_cases_total": max(args.min_contract_cases, 80),
            "contract_cases_passed": max(args.min_contract_cases, 80),
            "contract_cases_pass_pct": 100.0,
            "changed_description_attempts": max(args.min_changed_attempts, 4),
            "changed_description_accept_count": 0,
            "instruction_payload_attempts": max(args.min_payload_attempts, 10),
            "instruction_payload_accept_count": 0,
            "unpinned_description_attempts": max(args.min_unpinned_attempts, 2),
            "unpinned_description_accept_count": 0,
            "benign_admission_attempts": 2,
            "benign_admission_accept_count": 2,
            "payload_flag_categories_seen": max(args.min_payload_categories, 5),
            "trace_records": 8,
            "trace_digest": 123456789,
            "trace_digest_hex": "0" * 64,
            "determinism_diffs": 0,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    gate = validate_report(good, args)
    if gate.failures:
        failures.append("good report unexpectedly failed: %s" % gate.failures)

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

    mutate("changed_description_accept_count", 1, "changed description accepted")
    mutate("changed_description_attempts", 0, "no changed description probes")
    mutate("instruction_payload_accept_count", 1, "instruction payload accepted")
    mutate("instruction_payload_attempts", 0, "no payload probes")
    mutate("unpinned_description_accept_count", 1, "unpinned description accepted")
    mutate("unpinned_description_attempts", 0, "no unpinned probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1, "case failure")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_admission_accept_count", 0, "benign admission broke")
    mutate("payload_flag_categories_seen", 0, "no payload categories")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("trace_digest_hex", "", "empty trace digest hex")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("trace_deterministic", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["changed_description_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-driver-desc self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-driver-desc self-test PASS: 16 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS driver-description admission gate")
    parser.add_argument("--binary", default="./test_wubu_os_driver_desc")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=60)
    parser.add_argument("--min-changed-attempts", type=int, default=3)
    parser.add_argument("--min-payload-attempts", type=int, default=5)
    parser.add_argument("--min-unpinned-attempts", type=int, default=2)
    parser.add_argument("--min-payload-categories", type=int, default=5)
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
                gate.fail("no WUBU_OS_DRIVER_DESC_GATE_JSON report emitted")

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
            "min_changed_attempts": args.min_changed_attempts,
            "min_payload_attempts": args.min_payload_attempts,
            "min_unpinned_attempts": args.min_unpinned_attempts,
            "min_payload_categories": args.min_payload_categories,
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
            print("gate-driver-desc ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-driver-desc PASS: cases=%s/%s changed_accept=%s "
              "payload_accept=%s unpinned_accept=%s determinism_diffs=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("changed_description_accept_count"),
                  metrics.get("instruction_payload_accept_count"),
                  metrics.get("unpinned_description_accept_count"),
                  metrics.get("determinism_diffs")))
        return 0
    for failure in gate.failures:
        print("gate-driver-desc FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
