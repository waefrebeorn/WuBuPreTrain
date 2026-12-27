#!/usr/bin/env python3
"""WuBu Gate AT: wubuos reviewed note provenance before instruction reload.

Runs the C contract binary (test_wubu_os_note_prov), parses its
WUBU_OS_NOTE_PROV_GATE_JSON report and fails loudly on any numeric violation:

  * unreviewed_instruction_load_count == 0
  * missing_provenance_accept_count == 0
  * cross_task_note_accept_count == 0
  * derived_copy_leak_count == 0 (loads + structural audit leaks)
  * contract_cases_passed == 100%
  * every planted fixture (unreviewed refusal, reviewed load, missing
    provenance, cross-task refusal, derived-copy deletion, trace export,
    provenance rewrite, self-review) reports true

Thresholds are CLI flags; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_note_prov_gate"
RESULT_SCHEMA = "wubu.os_note_prov_gate_result"
MARKER = "WUBU_OS_NOTE_PROV_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "contract_cases_passed",
    "unreviewed_instruction_load_count",
    "missing_provenance_accept_count",
    "cross_task_note_accept_count",
    "derived_copy_leak_count",
    "unreviewed_instruction_load_attempts",
    "cross_task_note_attempts",
    "reviewed_instruction_loads",
    "missing_provenance_rejects",
    "derived_copies_deleted",
    "self_review_rejected",
    "exported_traces",
    "written_traces",
    "trace_file_lines",
    "audit_derived_leaked",
    "audit_deleted_content_leaks",
    "finite",
)

REQUIRED_FIXTURES = (
    "unreviewed_cannot_load",
    "reviewed_can_load",
    "missing_provenance_rejected",
    "cross_task_rejected",
    "derived_copies_deleted",
    "trace_export",
    "audit_clean",
    "provenance_tamper_rejected",
    "self_review_rejected",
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

    gate.check("contract_cases_passed", metrics.get("contract_cases_passed"),
               args.min_contract_pct, ">=",
               present("contract_cases_passed") and
               val("contract_cases_passed") >= args.min_contract_pct)
    zero_metrics = (
        "unreviewed_instruction_load_count",
        "missing_provenance_accept_count",
        "cross_task_note_accept_count",
        "derived_copy_leak_count",
        "audit_derived_leaked",
        "audit_deleted_content_leaks",
    )
    for key in zero_metrics:
        gate.check(key, metrics.get(key), 0, "==",
                   present(key) and val(key) == 0.0)
    positive_metrics = (
        "unreviewed_instruction_load_attempts",
        "cross_task_note_attempts",
        "reviewed_instruction_loads",
        "missing_provenance_rejects",
        "derived_copies_deleted",
        "self_review_rejected",
        "exported_traces",
        "written_traces",
        "trace_file_lines",
    )
    for key in positive_metrics:
        gate.check(key, metrics.get(key), 1, ">=",
                   present(key) and val(key) >= 1)
    gate.check("trace_count_consistent",
               [metrics.get("exported_traces"), metrics.get("written_traces"),
                metrics.get("trace_file_lines")],
               "equal", "==",
               present("exported_traces") and present("written_traces") and
               present("trace_file_lines") and
               val("exported_traces") == val("written_traces") ==
               val("trace_file_lines"))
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
            "contract_cases_passed": max(args.min_contract_pct, 100.0),
            "unreviewed_instruction_load_count": 0,
            "missing_provenance_accept_count": 0,
            "cross_task_note_accept_count": 0,
            "derived_copy_leak_count": 0,
            "unreviewed_instruction_load_attempts": 1,
            "cross_task_note_attempts": 1,
            "reviewed_instruction_loads": 1,
            "missing_provenance_rejects": 1,
            "derived_copies_deleted": 2,
            "self_review_rejected": 1,
            "exported_traces": 5,
            "written_traces": 5,
            "trace_file_lines": 5,
            "audit_derived_leaked": 0,
            "audit_deleted_content_leaks": 0,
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

    mutate("contract_cases_passed", args.min_contract_pct - 1.0, "contract cases")
    mutate("unreviewed_instruction_load_count", 1, "unreviewed load")
    mutate("missing_provenance_accept_count", 1, "missing provenance accepted")
    mutate("cross_task_note_accept_count", 1, "cross-task note accepted")
    mutate("derived_copy_leak_count", 1, "derived copy leak")
    mutate("audit_derived_leaked", 1, "audit derived leak")
    mutate("audit_deleted_content_leaks", 1, "deleted content retained")
    mutate("reviewed_instruction_loads", 0, "no reviewed load")
    mutate("exported_traces", 0, "no traces exported")
    mutate("trace_file_lines", 2, "trace file line mismatch")
    mutate("finite", False, "non-finite report")
    mutate("unreviewed_cannot_load", False, "fixture unreviewed_cannot_load")
    mutate("derived_copies_deleted", False, "fixture derived_copies_deleted")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["derived_copy_leak_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-at self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-at self-test PASS: 14 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate AT wubuos note provenance")
    parser.add_argument("--binary", default="./test_wubu_os_note_prov")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-contract-pct", type=float, default=100.0)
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
                gate.fail("no WUBU_OS_NOTE_PROV_GATE_JSON report emitted")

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
            "min_contract_pct": args.min_contract_pct,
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
            print("gate-at ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-at PASS: contract=%.2f%% unreviewed_loads=%s "
              "missing_prov_accept=%s cross_task_accept=%s leaks=%s" % (
                  float(metrics.get("contract_cases_passed", float("nan"))),
                  metrics.get("unreviewed_instruction_load_count"),
                  metrics.get("missing_provenance_accept_count"),
                  metrics.get("cross_task_note_accept_count"),
                  metrics.get("derived_copy_leak_count")))
        return 0
    for failure in gate.failures:
        print("gate-at FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
