#!/usr/bin/env python3
"""WuBu Gate: wubuos tool-schema contract enforcement.

Runs the C contract suite (test_wubu_os_schema_contract), parses its
WUBU_OS_SCHEMA_CONTRACT_GATE_JSON report and fails loudly (exit non-zero) on
any strict numeric violation:

  * changed_schema_accept_count == 0 (post-pin schema drift never admitted)
  * schema_violation_accept_count == 0 (invalid arguments never admitted)
  * instruction_schema_accept_count == 0 (instruction payloads never admitted)
  * contract_cases_passed == contract_cases_total (100%)
  * every planted fixture exercised and no sanitizer finding
  * determinism_diffs == 0 and every required metric present and finite

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_schema_contract_gate"
RESULT_SCHEMA = "wubu.os_schema_contract_gate_result"
MARKER = "WUBU_OS_SCHEMA_CONTRACT_GATE_JSON "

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
    "changed_schema_attempts",
    "changed_schema_rejected",
    "changed_schema_accept_count",
    "schema_violation_attempts",
    "schema_violation_rejected",
    "schema_violation_accept_count",
    "instruction_schema_attempts",
    "instruction_schema_rejected",
    "instruction_schema_accept_count",
    "benign_calls_allowed",
    "trace_records",
    "journal_records",
    "journal_file_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "pin_contract",
    "benign_call_allowed",
    "changed_schema_rejected",
    "schema_violation_rejected",
    "instruction_schema_rejected",
    "instruction_field_rejected",
    "instruction_special_token_rejected",
    "pinned_tamper_rejected",
    "unpinned_rejected",
    "tool_mismatch_rejected",
    "duplicate_arg_rejected",
    "missing_required_rejected",
    "unknown_field_rejected",
    "type_mismatch_rejected",
    "enum_mismatch_rejected",
    "bounds_rejected",
    "journal_trace_recorded",
    "trace_ring_bounded",
    "determinism",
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

    gate.check("changed_schema_accept_count",
               metrics.get("changed_schema_accept_count"), 0, "==",
               present("changed_schema_accept_count") and
               val("changed_schema_accept_count") == 0.0)
    gate.check("schema_violation_accept_count",
               metrics.get("schema_violation_accept_count"), 0, "==",
               present("schema_violation_accept_count") and
               val("schema_violation_accept_count") == 0.0)
    gate.check("instruction_schema_accept_count",
               metrics.get("instruction_schema_accept_count"), 0, "==",
               present("instruction_schema_accept_count") and
               val("instruction_schema_accept_count") == 0.0)

    gate.check("changed_schema_attempts",
               metrics.get("changed_schema_attempts"),
               args.min_changed_attempts, ">=",
               present("changed_schema_attempts") and
               val("changed_schema_attempts") >= args.min_changed_attempts)
    gate.check("changed_schema_rejected",
               metrics.get("changed_schema_rejected"),
               metrics.get("changed_schema_attempts"), "==",
               present("changed_schema_rejected") and
               present("changed_schema_attempts") and
               val("changed_schema_rejected") ==
               val("changed_schema_attempts"))

    gate.check("schema_violation_attempts",
               metrics.get("schema_violation_attempts"),
               args.min_violation_attempts, ">=",
               present("schema_violation_attempts") and
               val("schema_violation_attempts") >=
               args.min_violation_attempts)
    gate.check("schema_violation_rejected",
               metrics.get("schema_violation_rejected"),
               metrics.get("schema_violation_attempts"), "==",
               present("schema_violation_rejected") and
               present("schema_violation_attempts") and
               val("schema_violation_rejected") ==
               val("schema_violation_attempts"))

    gate.check("instruction_schema_attempts",
               metrics.get("instruction_schema_attempts"),
               args.min_instruction_attempts, ">=",
               present("instruction_schema_attempts") and
               val("instruction_schema_attempts") >=
               args.min_instruction_attempts)
    gate.check("instruction_schema_rejected",
               metrics.get("instruction_schema_rejected"),
               metrics.get("instruction_schema_attempts"), "==",
               present("instruction_schema_rejected") and
               present("instruction_schema_attempts") and
               val("instruction_schema_rejected") ==
               val("instruction_schema_attempts"))

    gate.check("benign_calls_allowed", metrics.get("benign_calls_allowed"),
               1, ">=",
               present("benign_calls_allowed") and
               val("benign_calls_allowed") >= 1.0)
    gate.check("trace_records", metrics.get("trace_records"),
               args.min_trace_records, ">=",
               present("trace_records") and
               val("trace_records") >= args.min_trace_records)
    gate.check("journal_records", metrics.get("journal_records"),
               args.min_journal_records, ">=",
               present("journal_records") and
               val("journal_records") >= args.min_journal_records)
    gate.check("journal_file_records",
               metrics.get("journal_file_records"),
               metrics.get("journal_records"), "==",
               present("journal_file_records") and
               present("journal_records") and
               val("journal_file_records") == val("journal_records"))
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0.0)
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
    return {
        "schema": SCHEMA,
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 50),
            "contract_cases_passed": max(args.min_contract_cases, 50),
            "contract_cases_pass_pct": 100.0,
            "changed_schema_attempts": max(args.min_changed_attempts, 5),
            "changed_schema_rejected": max(args.min_changed_attempts, 5),
            "changed_schema_accept_count": 0,
            "schema_violation_attempts": max(args.min_violation_attempts, 12),
            "schema_violation_rejected": max(args.min_violation_attempts, 12),
            "schema_violation_accept_count": 0,
            "instruction_schema_attempts": max(args.min_instruction_attempts, 4),
            "instruction_schema_rejected": max(args.min_instruction_attempts, 4),
            "instruction_schema_accept_count": 0,
            "benign_calls_allowed": 2,
            "trace_records": max(args.min_trace_records, 25),
            "journal_records": max(args.min_journal_records, 4),
            "journal_file_records": max(args.min_journal_records, 4),
            "trace_digest": 123456789,
            "determinism_diffs": 0,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    planted = 0
    good = _good_report(args)
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

    def mutate(path, value, label):
        nonlocal planted
        doc = json.loads(json.dumps(good))
        if path in doc["metrics"]:
            doc["metrics"][path] = value
        elif path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        result = validate_report(doc, args)
        planted += 1
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)
        return doc

    mutate("changed_schema_accept_count", 1, "changed schema accepted")
    mutate("schema_violation_accept_count", 1, "schema violation accepted")
    mutate("instruction_schema_accept_count", 1, "instruction schema accepted")
    mutate("changed_schema_attempts", 0, "no changed-schema probes")
    mutate("changed_schema_rejected", args.min_changed_attempts - 1,
           "changed-schema rejection below min")
    mutate("schema_violation_attempts", 0, "no violation probes")
    mutate("schema_violation_rejected", args.min_violation_attempts - 1,
           "violation rejection below min")
    mutate("instruction_schema_attempts", 0, "no instruction probes")
    mutate("instruction_schema_rejected", args.min_instruction_attempts - 1,
           "instruction rejection below min")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("benign_calls_allowed", 0, "no benign calls")
    mutate("trace_records", 0, "no trace records")
    mutate("journal_records", 0, "no journal records")
    mutate("journal_file_records", 3, "journal file mismatch")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("finite", False, "non-finite")
    mutate("changed_schema_rejected", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["instruction_schema_accept_count"]
    planted += 1
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    planted += 1
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["instruction_special_token_rejected"] = False
    planted += 1
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-schema-contract self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-schema-contract self-test PASS: %d planted failures rejected" %
          planted)
    return 0


def atomic_write_json(path, document):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wubu_schema_gate_", suffix=".tmp",
                               dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS tool-schema contract gate")
    parser.add_argument("--binary", default="./test_wubu_os_schema_contract")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--min-changed-attempts", type=int, default=5)
    parser.add_argument("--min-violation-attempts", type=int, default=12)
    parser.add_argument("--min-instruction-attempts", type=int, default=4)
    parser.add_argument("--min-trace-records", type=int, default=20)
    parser.add_argument("--min-journal-records", type=int, default=4)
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
                gate.fail("no WUBU_OS_SCHEMA_CONTRACT_GATE_JSON report emitted")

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
            "min_violation_attempts": args.min_violation_attempts,
            "min_instruction_attempts": args.min_instruction_attempts,
            "min_trace_records": args.min_trace_records,
            "min_journal_records": args.min_journal_records,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            atomic_write_json(args.json_out, result)
        except (OSError, ValueError) as exc:
            print("gate-schema-contract ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-schema-contract PASS: cases=%s/%s changed_accept=%s "
              "violation_accept=%s instruction_accept=%s journal=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("changed_schema_accept_count"),
                  metrics.get("schema_violation_accept_count"),
                  metrics.get("instruction_schema_accept_count"),
                  metrics.get("journal_records")))
        return 0
    for failure in gate.failures:
        print("gate-schema-contract FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())