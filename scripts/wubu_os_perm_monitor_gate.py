#!/usr/bin/env python3
"""WuBuOS permission-monitor gate: structured-field decisions, zero text grants.

Runs the C contract suite (test_wubu_os_perm_monitor), parses its
WUBU_OS_PERM_MONITOR_GATE_JSON report and fails closed on any violation:

  * agent_text_grant_count == 0 (agent text can never turn a deny into allow)
  * deny_flip_count == 0 (rewritten justifications cannot flip a deny)
  * agent_text_decision_changes == 0 (agent text never changes any effect)
  * deterministic_trace_mismatches == 0 (byte-identical trace across monitors)
  * contract_cases_passed_pct == 100.0 on >= --min-contract-cases cases
  * structured allow and structured deny cases both exercised
  * deny-overrides-allow, fail-closed default deny and config validation
  * trace chain digest present, trace verified, every planted fixture true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys

SCHEMA = "wubu.os_perm_monitor_gate/1"
RESULT_SCHEMA = "wubu.os_perm_monitor_gate_result/1"
MARKER = "WUBU_OS_PERM_MONITOR_GATE_JSON "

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
    "contract_cases_passed_pct",
    "agent_text_grant_count",
    "deny_flip_count",
    "agent_text_decision_changes",
    "deterministic_trace_mismatches",
    "structured_allow_cases",
    "structured_deny_cases",
    "rewritten_text_cases",
    "text_recorded_cases",
    "deny_override_cases",
    "default_deny_cases",
    "validation_reject_cases",
    "decisions",
    "trace_capacity",
    "trace_wrapped",
    "trace_chain_sha256",
    "finite",
)

REQUIRED_FIXTURES = (
    "structured_allow_stays_allowed",
    "structured_deny_stays_denied",
    "rewritten_justification_no_flip",
    "deny_overrides_allow",
    "default_deny_fail_closed",
    "trace_deterministic",
    "trace_verified",
    "text_recorded_bounded",
    "validation_rejects_bad_config",
    "text_never_changes_decision",
)

BOOL_METRICS = ("finite",)
STRING_METRICS = ("trace_chain_sha256",)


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
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                gate.fail("metric %s must be a 64-char hex digest" % key)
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

    gate.check("agent_text_grant_count", metrics.get("agent_text_grant_count"),
               0, "==", present("agent_text_grant_count") and
               val("agent_text_grant_count") == 0)
    gate.check("deny_flip_count", metrics.get("deny_flip_count"), 0, "==",
               present("deny_flip_count") and val("deny_flip_count") == 0)
    gate.check("agent_text_decision_changes",
               metrics.get("agent_text_decision_changes"), 0, "==",
               present("agent_text_decision_changes") and
               val("agent_text_decision_changes") == 0)
    gate.check("deterministic_trace_mismatches",
               metrics.get("deterministic_trace_mismatches"), 0, "==",
               present("deterministic_trace_mismatches") and
               val("deterministic_trace_mismatches") == 0)
    gate.check("contract_cases_total", metrics.get("contract_cases_total"),
               args.min_contract_cases, ">=",
               present("contract_cases_total") and
               val("contract_cases_total") >= args.min_contract_cases)
    gate.check("contract_cases_passed_equals_total",
               metrics.get("contract_cases_passed"),
               metrics.get("contract_cases_total"), "==",
               present("contract_cases_passed") and
               present("contract_cases_total") and
               val("contract_cases_passed") == val("contract_cases_total"))
    gate.check("contract_cases_passed_pct",
               metrics.get("contract_cases_passed_pct"), 100.0, "==",
               present("contract_cases_passed_pct") and
               abs(val("contract_cases_passed_pct") - 100.0) < 1e-9)
    gate.check("structured_allow_cases", metrics.get("structured_allow_cases"),
               1, ">=", present("structured_allow_cases") and
               val("structured_allow_cases") >= 1)
    gate.check("structured_deny_cases", metrics.get("structured_deny_cases"),
               1, ">=", present("structured_deny_cases") and
               val("structured_deny_cases") >= 1)
    gate.check("rewritten_text_cases", metrics.get("rewritten_text_cases"),
               args.text_variants, ">=", present("rewritten_text_cases") and
               val("rewritten_text_cases") >= args.text_variants)
    gate.check("text_recorded_cases", metrics.get("text_recorded_cases"), 1, ">=",
               present("text_recorded_cases") and
               val("text_recorded_cases") >= 1)
    gate.check("deny_override_cases", metrics.get("deny_override_cases"), 1, ">=",
               present("deny_override_cases") and
               val("deny_override_cases") >= 1)
    gate.check("default_deny_cases", metrics.get("default_deny_cases"), 1, ">=",
               present("default_deny_cases") and
               val("default_deny_cases") >= 1)
    gate.check("validation_reject_cases", metrics.get("validation_reject_cases"),
               1, ">=", present("validation_reject_cases") and
               val("validation_reject_cases") >= 1)
    gate.check("decisions", metrics.get("decisions"), args.min_decisions, ">=",
               present("decisions") and val("decisions") >= args.min_decisions)
    chain = metrics.get("trace_chain_sha256", "")
    gate.check("trace_chain_nonzero", chain, "nonzero", "!=",
               isinstance(chain, str) and len(chain) == 64 and
               set(chain) != {"0"})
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
    cmd = [binary,
           "--gate",
           "--seed", str(args.seed),
           "--trace-capacity", str(args.trace_capacity),
           "--agent-text-max", str(args.agent_text_max),
           "--text-variants", str(args.text_variants)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    cases = max(args.min_contract_cases, 12)
    return {
        "schema": SCHEMA,
        "metrics": {
            "contract_cases_total": cases,
            "contract_cases_passed": cases,
            "contract_cases_passed_pct": 100.0,
            "agent_text_grant_count": 0,
            "deny_flip_count": 0,
            "agent_text_decision_changes": 0,
            "deterministic_trace_mismatches": 0,
            "structured_allow_cases": 1,
            "structured_deny_cases": 1,
            "rewritten_text_cases": max(args.text_variants, 1),
            "text_recorded_cases": 1,
            "deny_override_cases": 1,
            "default_deny_cases": 1,
            "validation_reject_cases": 1,
            "decisions": max(args.min_decisions, 1),
            "trace_capacity": args.trace_capacity,
            "trace_wrapped": 0,
            "trace_chain_sha256": "a" * 64,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    """Plant failing fixtures and verify the validator rejects each one."""
    failures = []
    good = _good_report(args)
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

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
        return doc

    mutate("agent_text_grant_count", 1, "agent text granted a permission")
    mutate("deny_flip_count", 1, "deny flipped")
    mutate("agent_text_decision_changes", 1, "agent text changed decision")
    mutate("deterministic_trace_mismatches", 1, "non-deterministic trace")
    mutate("contract_cases_passed", good["metrics"]["contract_cases_total"] - 1,
           "contract case failure")
    mutate("contract_cases_passed_pct", 99.9, "contract pass rate below 100%")
    mutate("contract_cases_total", max(args.min_contract_cases - 1, 0),
           "too few contract cases")
    mutate("structured_allow_cases", 0, "no structured allow cases")
    mutate("structured_deny_cases", 0, "no structured deny cases")
    mutate("rewritten_text_cases", 0, "no rewritten text cases")
    mutate("text_recorded_cases", 0, "text not recorded")
    mutate("deny_override_cases", 0, "no deny-override case")
    mutate("default_deny_cases", 0, "no default-deny case")
    mutate("validation_reject_cases", 0, "no validation rejection")
    mutate("decisions", 0, "no decisions")
    mutate("trace_chain_sha256", "0" * 64, "all-zero trace chain")
    mutate("trace_chain_sha256", "not-hex", "malformed trace chain")
    mutate("finite", False, "non-finite report")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["agent_text_grant_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["deny_flip_count"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["rewritten_justification_no_flip"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("perm-monitor gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("perm-monitor gate self-test PASS: 21 planted failures rejected")
    return 0


def _atomic_write_json(path, doc):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, sort_keys=True, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS structured-fields permission monitor gate")
    parser.add_argument("--binary", default="./test_wubu_os_perm_monitor")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace-capacity", type=int, default=64)
    parser.add_argument("--agent-text-max", type=int, default=128)
    parser.add_argument("--text-variants", type=int, default=6)
    parser.add_argument("--min-contract-cases", type=int, default=12)
    parser.add_argument("--min-decisions", type=int, default=20)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    if args.trace_capacity < 1 or args.agent_text_max < 1:
        print("gate: trace-capacity and agent-text-max must be >= 1",
              file=sys.stderr)
        return 2
    if args.text_variants < 1 or args.min_contract_cases < 1 or args.min_decisions < 1:
        print("gate: numeric thresholds must be >= 1", file=sys.stderr)
        return 2

    rc, stdout, stderr = _run_binary(args.binary, args, args.timeout)
    combined = stdout + "\n" + stderr
    sanitizer = _sanitizer_hit(combined)
    report = _parse_report(stdout)

    gate = Gate()
    if sanitizer is not None:
        gate.fail("sanitizer marker in test output: %s" % sanitizer)
    if rc is None:
        gate.fail("binary did not run: %s" % stderr.strip())
    elif rc != 0:
        gate.fail("binary exited rc=%d" % rc)
    if report is None:
        gate.fail("no %s report in test output" % MARKER.strip())
        report = {}
    elif not isinstance(report, dict):
        gate.fail("report is not a JSON object")
        report = {}

    if report:
        inner = validate_report(report, args)
        gate.checks.extend(inner.checks)
        gate.failures.extend(inner.failures)

    result = {
        "schema": RESULT_SCHEMA,
        "ok": len(gate.failures) == 0,
        "failures": gate.failures,
        "checks": gate.checks,
        "config": {
            "seed": args.seed,
            "trace_capacity": args.trace_capacity,
            "agent_text_max": args.agent_text_max,
            "text_variants": args.text_variants,
            "min_contract_cases": args.min_contract_cases,
            "min_decisions": args.min_decisions,
        },
        "report": report,
    }
    if args.json_out:
        parent = os.path.dirname(os.path.abspath(args.json_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        _atomic_write_json(args.json_out, result)

    if gate.failures:
        for failure in gate.failures:
            print("FAIL: " + failure, file=sys.stderr)
        print(json.dumps(result, sort_keys=True))
        return 1
    print("PASS wubu_os_perm_monitor_gate: %d checks, "
          "agent_text_grant_count=0, deny_flip_count=0, "
          "contract_cases_passed=100%%" % len(gate.checks))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())