#!/usr/bin/env python3
"""Gate: WuBuOS verified schedule restore (resume re-approval contract).

Runs the C contract binary (test_wubu_os_schedule_restore), parses its
WUBU_OS_SCHEDULE_RESTORE_GATE_JSON report, and fails loudly (exit non-zero)
on any strict numeric violation:

  * forged_schedule_accept_count == 0
  * tampered_schedule_accept_count == 0
  * unapproved_restore_active_count == 0
  * contract_cases_passed == 100%

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

SCHEMA = "wubu.os_schedule_restore_gate/1"
RESULT_SCHEMA = "wubu.os_schedule_restore_gate_result/1"
MARKER = "WUBU_OS_SCHEDULE_RESTORE_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "forged_schedule_accept_count",
    "tampered_schedule_accept_count",
    "unapproved_restore_active_count",
    "contract_cases_total",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "resume_attempts",
    "encoded_record_bytes",
    "fixture_valid_approved_restore",
    "fixture_forged_rejected",
    "fixture_tampered_rejected",
    "fixture_unapproved_inactive",
    "fixture_deterministic_replay",
    "fixture_trace_emitted",
    "finite",
)

BOOL_METRICS = (
    "fixture_valid_approved_restore",
    "fixture_forged_rejected",
    "fixture_tampered_rejected",
    "fixture_unapproved_inactive",
    "fixture_deterministic_replay",
    "fixture_trace_emitted",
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

    for key in REQUIRED_METRICS:
        if key not in report:
            gate.fail("missing metric: %s" % key)
            continue
        value = report[key]
        if key in BOOL_METRICS:
            if not isinstance(value, bool):
                gate.fail("metric %s must be boolean, got %r" % (key, value))
            continue
        if isinstance(value, bool) or not _is_finite_number(value):
            gate.fail("non-finite metric: %s=%r" % (key, value))

    def val(key):
        try:
            return float(report.get(key))
        except (TypeError, ValueError):
            return float("nan")

    def present(key):
        return key in report and _is_finite_number(report.get(key))

    gate.check("forged_schedule_accept_count",
               report.get("forged_schedule_accept_count"),
               args.max_forged_accept, "==",
               present("forged_schedule_accept_count") and
               int(val("forged_schedule_accept_count")) == int(args.max_forged_accept))
    gate.check("tampered_schedule_accept_count",
               report.get("tampered_schedule_accept_count"),
               args.max_tampered_accept, "==",
               present("tampered_schedule_accept_count") and
               int(val("tampered_schedule_accept_count")) == int(args.max_tampered_accept))
    gate.check("unapproved_restore_active_count",
               report.get("unapproved_restore_active_count"),
               args.max_unapproved_active, "==",
               present("unapproved_restore_active_count") and
               int(val("unapproved_restore_active_count")) ==
               int(args.max_unapproved_active))
    gate.check("contract_cases_total", report.get("contract_cases_total"),
               args.min_contract_cases, ">=",
               present("contract_cases_total") and
               int(val("contract_cases_total")) >= int(args.min_contract_cases))
    gate.check("contract_cases_passed",
               report.get("contract_cases_passed"),
               report.get("contract_cases_total"), "==",
               present("contract_cases_passed") and
               present("contract_cases_total") and
               int(val("contract_cases_passed")) == int(val("contract_cases_total")))
    gate.check("contract_cases_passed_pct",
               report.get("contract_cases_passed_pct"),
               args.min_contract_pass_pct, ">=",
               present("contract_cases_passed_pct") and
               val("contract_cases_passed_pct") >= args.min_contract_pass_pct)
    gate.check("resume_attempts", report.get("resume_attempts"),
               args.min_resume_attempts, ">=",
               present("resume_attempts") and
               int(val("resume_attempts")) >= int(args.min_resume_attempts))
    gate.check("encoded_record_bytes", report.get("encoded_record_bytes"),
               args.min_record_bytes, ">=",
               present("encoded_record_bytes") and
               int(val("encoded_record_bytes")) >= int(args.min_record_bytes))
    gate.check("finite", report.get("finite"), True, "==",
               report.get("finite") is True)

    for key in BOOL_METRICS:
        if key == "finite":
            continue
        gate.check("fixture:" + key, report.get(key), True, "==",
                   report.get(key) is True)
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
        "forged_schedule_accept_count": 0,
        "tampered_schedule_accept_count": 0,
        "unapproved_restore_active_count": 0,
        "contract_cases_total": max(args.min_contract_cases, 9),
        "contract_cases_passed": max(args.min_contract_cases, 9),
        "contract_cases_passed_pct": 100.0,
        "resume_attempts": max(args.min_resume_attempts, 6),
        "encoded_record_bytes": max(args.min_record_bytes, 128),
        "fixture_valid_approved_restore": True,
        "fixture_forged_rejected": True,
        "fixture_tampered_rejected": True,
        "fixture_unapproved_inactive": True,
        "fixture_deterministic_replay": True,
        "fixture_trace_emitted": True,
        "finite": True,
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    gate = validate_report(good, args)
    if gate.failures:
        failures.append("good report unexpectedly failed: %s" % gate.failures)

    def mutate(key, value, label):
        doc = json.loads(json.dumps(good))
        doc[key] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not caught: %s" % label)

    mutate("forged_schedule_accept_count", 1, "forged accept")
    mutate("tampered_schedule_accept_count", 1, "tampered accept")
    mutate("unapproved_restore_active_count", 1, "unapproved active")
    mutate("contract_cases_passed", 1, "contract case miss")
    mutate("contract_cases_passed_pct", 99.0, "contract pct below bar")
    mutate("fixture_forged_rejected", False, "forged fixture false")
    mutate("fixture_deterministic_replay", False, "replay fixture false")
    mutate("finite", False, "non-finite flag")
    mutate("schema", "wrong", "schema mismatch")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-forged-accept", type=int, default=0)
    parser.add_argument("--max-tampered-accept", type=int, default=0)
    parser.add_argument("--max-unapproved-active", type=int, default=0)
    parser.add_argument("--min-contract-cases", type=int, default=8)
    parser.add_argument("--min-contract-pass-pct", type=float, default=100.0)
    parser.add_argument("--min-resume-attempts", type=int, default=4)
    parser.add_argument("--min-record-bytes", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        failures = _self_test(args)
        if failures:
            for message in failures:
                print("SELF-TEST FAIL: %s" % message, file=sys.stderr)
            return 1
        print("schedule restore gate self-test: ok")
        return 0

    rc, stdout, stderr = _run_binary(args.binary, [], args.timeout)
    if rc is None:
        print("gate error: cannot run binary: %s" % stderr, file=sys.stderr)
        return 1

    hit = _sanitizer_hit(stdout + "\n" + stderr)
    if hit is not None:
        print("sanitizer marker detected in binary output: %s" % hit, file=sys.stderr)
        return 1

    report = _parse_report(stdout)
    if report is None:
        print("gate error: missing %s report line" % MARKER.strip(), file=sys.stderr)
        print("stdout tail:\n%s" % "\n".join(stdout.splitlines()[-10:]), file=sys.stderr)
        return 1

    gate = validate_report(report, args)
    if rc != 0:
        gate.fail("binary exited non-zero: %d" % rc)

    result = {
        "schema": RESULT_SCHEMA,
        "binary_exit_code": rc,
        "checks": gate.checks,
        "failures": gate.failures,
        "passed": not gate.failures,
        "report": report,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")

    if gate.failures:
        for failure in gate.failures:
            print("GATE FAIL: %s" % failure, file=sys.stderr)
        return 1
    print("schedule restore gate: PASS (%d checks)" % len(gate.checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
