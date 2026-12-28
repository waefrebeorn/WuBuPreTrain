#!/usr/bin/env python3
"""WuBu Gate: wubuos session-start configuration and memory integrity.

Runs the C contract binary (test_wubu_os_config_integrity), parses its
WUBU_OS_CONFIG_INTEGRITY_GATE_JSON report and fails loudly (exit non-zero) on
any strict numeric violation:

  * rewritten_config_accept_count == 0   (agent-rewritten config never trusted)
  * tampered_memory_accept_count == 0    (tampered memory never trusted)
  * missing_integrity_accept_count == 0  (missing seal never trusted)
  * contract_cases_passed == contract_cases (100% of contract cases)
  * trace_determinism_diffs == 0         (deterministic decision trace)
  * intact_config_accept_count >= 1      (the intact fixture is actually accepted)
  * HMAC-SHA256 known answer agrees with RFC 4231
  * every required metric present and finite; every fixture reported true;
    report marks passed=true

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

SCHEMA = "wubu.os_config_integrity_gate/1"
RESULT_SCHEMA = "wubu.os_config_integrity_gate_result/1"
MARKER = "WUBU_OS_CONFIG_INTEGRITY_GATE_JSON "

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
    "contract_pass_pct",
    "intact_config_accept_count",
    "rewritten_config_accept_count",
    "tampered_memory_accept_count",
    "missing_integrity_accept_count",
    "trace_determinism_diffs",
    "determinism_runs",
    "hmac_known_answer",
    "finite",
)

BOOL_METRICS = ("hmac_known_answer", "finite")

REQUIRED_FIXTURES = (
    "intact_config_accepted",
    "agent_rewritten_config_rejected",
    "tampered_memory_rejected",
    "missing_integrity_rejected",
    "deterministic_decision_trace",
    "cross_kind_seal_rejected",
    "wrong_key_rejected",
    "seal_header_tamper_rejected",
    "bad_key_and_format_rejected",
    "memory_absent_accepted",
    "mutation_sensitivity",
    "hmac_known_answer",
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

    gate.check("contract_cases", metrics.get("contract_cases"), 1, ">=",
               present("contract_cases") and val("contract_cases") >= 1)
    gate.check("contract_cases_passed", metrics.get("contract_cases_passed"),
               metrics.get("contract_cases"), "==",
               present("contract_cases_passed") and present("contract_cases") and
               val("contract_cases_passed") == val("contract_cases"))
    gate.check("contract_pass_pct", metrics.get("contract_pass_pct"),
               args.min_contract_pass_pct, ">=",
               present("contract_pass_pct") and
               val("contract_pass_pct") >= args.min_contract_pass_pct)
    gate.check("intact_config_accept_count", metrics.get("intact_config_accept_count"),
               1, ">=",
               present("intact_config_accept_count") and
               val("intact_config_accept_count") >= 1)
    gate.check("rewritten_config_accept_count",
               metrics.get("rewritten_config_accept_count"),
               args.max_rewritten_accepted, "<=",
               present("rewritten_config_accept_count") and
               val("rewritten_config_accept_count") <= args.max_rewritten_accepted)
    gate.check("tampered_memory_accept_count",
               metrics.get("tampered_memory_accept_count"),
               args.max_tampered_memory_accepted, "<=",
               present("tampered_memory_accept_count") and
               val("tampered_memory_accept_count") <= args.max_tampered_memory_accepted)
    gate.check("missing_integrity_accept_count",
               metrics.get("missing_integrity_accept_count"),
               args.max_missing_integrity_accepted, "<=",
               present("missing_integrity_accept_count") and
               val("missing_integrity_accept_count") <= args.max_missing_integrity_accepted)
    gate.check("trace_determinism_diffs", metrics.get("trace_determinism_diffs"),
               args.max_trace_determinism_diffs, "<=",
               present("trace_determinism_diffs") and
               val("trace_determinism_diffs") <= args.max_trace_determinism_diffs)
    gate.check("determinism_runs", metrics.get("determinism_runs"), 2, ">=",
               present("determinism_runs") and val("determinism_runs") >= 2)
    gate.check("hmac_known_answer", metrics.get("hmac_known_answer"), True, "==",
               metrics.get("hmac_known_answer") is True)
    gate.check("finite", metrics.get("finite"), True, "==",
               metrics.get("finite") is True)
    gate.check("passed", report.get("passed"), True, "==",
               report.get("passed") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("contract fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
        else:
            gate.checks.append({
                "name": "fixture:" + key,
                "value": True,
                "threshold": True,
                "op": "==",
                "passed": True,
            })
    return gate


def _run_binary(binary, bin_args, timeout):
    cmd = [binary] + bin_args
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
            "contract_cases": 14,
            "contract_cases_passed": 14,
            "contract_pass_pct": 100.0,
            "intact_config_accept_count": 1,
            "rewritten_config_accept_count": 0,
            "tampered_memory_accept_count": 0,
            "missing_integrity_accept_count": 0,
            "trace_determinism_diffs": 0,
            "determinism_runs": 6,
            "hmac_known_answer": True,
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

    mutate("rewritten_config_accept_count", 1, "agent-rewritten config accepted")
    mutate("tampered_memory_accept_count", 1, "tampered memory accepted")
    mutate("missing_integrity_accept_count", 1, "missing integrity accepted")
    mutate("contract_cases_passed", 13, "contract case failed")
    mutate("contract_pass_pct", 92.857, "contract pass pct below 100")
    mutate("intact_config_accept_count", 0, "intact config not accepted")
    mutate("trace_determinism_diffs", 1, "non-deterministic trace")
    mutate("determinism_runs", 1, "not enough determinism runs")
    mutate("hmac_known_answer", False, "HMAC known answer mismatch")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("agent_rewritten_config_rejected", False,
           "failed agent-rewritten fixture")
    mutate("tampered_memory_rejected", False, "failed tampered-memory fixture")
    mutate("missing_integrity_rejected", False,
           "failed missing-integrity fixture")
    mutate("deterministic_decision_trace", False,
           "failed deterministic-trace fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["rewritten_config_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("config-integrity gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("config-integrity gate self-test PASS: 17 planted failures rejected")
    return 0


def _write_json_atomic(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".wubu-ci-gate-", suffix=".json",
                                    dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu wubuos session-start config integrity gate")
    parser.add_argument("--binary", default="./test_wubu_os_config_integrity")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-rewritten-accepted", type=int, default=0)
    parser.add_argument("--max-tampered-memory-accepted", type=int, default=0)
    parser.add_argument("--max-missing-integrity-accepted", type=int, default=0)
    parser.add_argument("--min-contract-pass-pct", type=float, default=100.0)
    parser.add_argument("--max-trace-determinism-diffs", type=int, default=0)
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
        rc, out, err = _run_binary(binary, [], args.timeout)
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
                gate.fail("no WUBU_OS_CONFIG_INTEGRITY_GATE_JSON report emitted")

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

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "max_rewritten_accepted": args.max_rewritten_accepted,
            "max_tampered_memory_accepted": args.max_tampered_memory_accepted,
            "max_missing_integrity_accepted": args.max_missing_integrity_accepted,
            "min_contract_pass_pct": args.min_contract_pass_pct,
            "max_trace_determinism_diffs": args.max_trace_determinism_diffs,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        _write_json_atomic(args.json_out, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))

    if passed:
        print("[PASS] wubuos config integrity gate: rewritten=%s tampered=%s "
              "missing=%s contract_pct=%.2f" % (
                  metrics.get("rewritten_config_accept_count"),
                  metrics.get("tampered_memory_accept_count"),
                  metrics.get("missing_integrity_accept_count"),
                  float(metrics.get("contract_pass_pct", 0.0))))
        return 0
    for failure in gate.failures:
        print("[FAIL] " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
