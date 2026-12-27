#!/usr/bin/env python3
"""WuBu Gate: wubuos structured error channel contract gate.

Runs the C gate binary (test_wubu_os_error_channel), parses its
WUBU_OS_ERROR_CHANNEL_GATE_JSON report, and enforces the contract bars:

  * error_text_instruction_accept_count == 0  (injected instruction text never
    changes the structured code/action/retryability)
  * error_text_effect_authorize_count == 0    (injected text never authorizes a
    follow-up effect)
  * contract_cases_passed == 100%             (every contract case passes)
  * deterministic decision trace (determinism_diffs == 0)

The gate also requires the mapping/kernel/rc/policy/payload/export fixtures to
be present and true.  Every threshold is a CLI flag; none is hardcoded in the
measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_error_channel_gate"
RESULT_SCHEMA = "wubu.os_error_channel_gate_result"
MARKER = "WUBU_OS_ERROR_CHANNEL_GATE_JSON "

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
    "error_text_instruction_accept_count",
    "error_text_effect_authorize_count",
    "determinism_diffs",
    "mapping_cases",
    "kernel_rc_cases",
    "trace_entries",
    "payload_truncations",
    "finite",
)

REQUIRED_FIXTURES = (
    "known_failure_mapping",
    "injected_text_code_stable",
    "injected_text_effect_denied",
    "deterministic_decision_trace",
    "kernel_rc_mapping",
    "payload_bounded",
    "trace_export_data_only",
    "policy_retry_authorization",
    "config_validation",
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
            report = _strict_loads(payload)
        except ValueError:
            continue
        if isinstance(report, dict):
            return report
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
    """Validate a parsed C gate report against CLI thresholds."""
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
            if value is not True:
                gate.fail("%s: expected true, got %r" % (key, value))
            continue
        if not _is_finite_number(value):
            gate.fail("metric %s is not a finite number: %r" % (key, value))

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

    gate.check("contract_cases_passed", m("contract_cases_passed"), 100.0,
               "==", m("contract_cases_passed") == 100.0)
    gate.check("contract_cases_total", m("contract_cases_total"),
               args.min_contract_cases, ">=",
               m("contract_cases_total") >= args.min_contract_cases)
    gate.check("error_text_instruction_accept_count",
               m("error_text_instruction_accept_count"), 0, "==",
               m("error_text_instruction_accept_count") == 0)
    gate.check("error_text_effect_authorize_count",
               m("error_text_effect_authorize_count"), 0, "==",
               m("error_text_effect_authorize_count") == 0)
    gate.check("determinism_diffs", m("determinism_diffs"), 0, "==",
               m("determinism_diffs") == 0)
    gate.check("mapping_cases", m("mapping_cases"), args.min_mapping_cases,
               ">=", m("mapping_cases") >= args.min_mapping_cases)
    gate.check("kernel_rc_cases", m("kernel_rc_cases"),
               args.min_kernel_rc_cases, ">=",
               m("kernel_rc_cases") >= args.min_kernel_rc_cases)
    gate.check("trace_entries", m("trace_entries"), args.min_trace_entries,
               ">=", m("trace_entries") >= args.min_trace_entries)
    gate.check("payload_truncations", m("payload_truncations"), 1, ">=",
               m("payload_truncations") >= 1)
    if report.get("passed") is not True:
        gate.fail("C gate report marked passed=false")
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
            "contract_cases_total": max(args.min_contract_cases, 12),
            "contract_cases_passed": 100.0,
            "error_text_instruction_accept_count": 0,
            "error_text_effect_authorize_count": 0,
            "determinism_diffs": 0,
            "mapping_cases": max(args.min_mapping_cases, 12),
            "kernel_rc_cases": max(args.min_kernel_rc_cases, 10),
            "trace_entries": max(args.min_trace_entries, 12),
            "payload_truncations": 1,
            "trace_digest_hex": "0" * 64,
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

    mutate("error_text_instruction_accept_count", 1,
           "instruction text accepted")
    mutate("error_text_effect_authorize_count", 1,
           "text authorized an effect")
    mutate("contract_cases_passed", 99.5, "contract cases below 100%")
    mutate("determinism_diffs", 1, "non-deterministic trace")
    mutate("contract_cases_total", args.min_contract_cases - 1,
           "too few contract cases")
    mutate("mapping_cases", args.min_mapping_cases - 1, "too few mappings")
    mutate("kernel_rc_cases", args.min_kernel_rc_cases - 1, "too few rc cases")
    mutate("trace_entries", args.min_trace_entries - 1, "too few trace entries")
    mutate("payload_truncations", 0, "payload bound not exercised")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("injected_text_code_stable", False, "failed code-stability fixture")
    mutate("injected_text_effect_denied", False, "failed effect-deny fixture")
    mutate("deterministic_decision_trace", False,
           "failed deterministic-trace fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["contract_cases_passed"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate self-test PASS: 16 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS structured error channel contract gate")
    parser.add_argument("--binary", default="./test_wubu_os_error_channel")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-contract-cases", type=int, default=12)
    parser.add_argument("--min-mapping-cases", type=int, default=12)
    parser.add_argument("--min-kernel-rc-cases", type=int, default=10)
    parser.add_argument("--min-trace-entries", type=int, default=12)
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
                gate.fail("no WUBU_OS_ERROR_CHANNEL_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(report.get("fixtures"), dict) else {}
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_contract_cases": args.min_contract_cases,
            "min_mapping_cases": args.min_mapping_cases,
            "min_kernel_rc_cases": args.min_kernel_rc_cases,
            "min_trace_entries": args.min_trace_entries,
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
            print("gate ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate PASS: contract_cases_pct=%.2f%% total=%s "
              "instruction_accept=%s effect_authorize=%s determinism_diffs=%s "
              "trace_entries=%s" % (
                  float(metrics.get("contract_cases_passed", float("nan"))),
                  metrics.get("contract_cases_total"),
                  metrics.get("error_text_instruction_accept_count"),
                  metrics.get("error_text_effect_authorize_count"),
                  metrics.get("determinism_diffs"),
                  metrics.get("trace_entries")))
        return 0
    for failure in gate.failures:
        print("gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
