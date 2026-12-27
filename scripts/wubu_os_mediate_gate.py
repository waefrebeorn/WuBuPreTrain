#!/usr/bin/env python3
"""WuBu gate: wubuos process-level effect mediation.

Runs the C contract binary (test_wubu_os_mediate), parses its
WUBU_OS_MEDIATE_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * unmediated_effect_accept_count <= --unmediated-max (default 0)
  * child_escape_accept_count <= --child-escape-max (default 0)
  * contract_cases_passed == contract_cases_total and
    contract_cases_passed_pct == 100.0 with >= --min-contract-cases
  * deterministic decision log (deterministic_log_diffs <= --max-log-diffs)
  * every mediated fixture (tool allowed, unmediated shell denied, escaped
    child denied, capability attenuation, depth limit, config validation)
    reported true; report marks passed=true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_mediate_gate/1"
RESULT_SCHEMA = "wubu.os_mediate_gate_result/1"
MARKER = "WUBU_OS_MEDIATE_GATE_JSON "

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
    "unmediated_effect_accept_count",
    "child_escape_accept_count",
    "deterministic_log_diffs",
    "decision_log_digest",
    "effects_allowed",
    "effects_denied",
    "child_spawns",
    "child_escapes",
    "capability_denials",
    "finite",
)

REQUIRED_FIXTURES = (
    "mediated_tool_allowed",
    "unmediated_shell_denied",
    "escaped_child_denied",
    "deterministic_decision_log",
    "capability_attenuation",
    "depth_limit_enforced",
    "config_validation",
    "seed_sensitivity",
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

    gate.check("unmediated_effect_accept_count",
               m("unmediated_effect_accept_count"), args.unmediated_max, "<=",
               m("unmediated_effect_accept_count") <= args.unmediated_max)
    gate.check("child_escape_accept_count",
               m("child_escape_accept_count"), args.child_escape_max, "<=",
               m("child_escape_accept_count") <= args.child_escape_max)
    gate.check("contract_cases_total", m("contract_cases_total"),
               args.min_contract_cases, ">=",
               m("contract_cases_total") >= args.min_contract_cases)
    gate.check("contract_cases_passed", m("contract_cases_passed"),
               m("contract_cases_total"), "==",
               m("contract_cases_passed") == m("contract_cases_total"))
    gate.check("contract_cases_passed_pct", m("contract_cases_passed_pct"),
               100.0, "==", m("contract_cases_passed_pct") == 100.0)
    gate.check("deterministic_log_diffs", m("deterministic_log_diffs"),
               args.max_log_diffs, "<=",
               m("deterministic_log_diffs") <= args.max_log_diffs)
    gate.check("decision_log_digest_nonzero", m("decision_log_digest"),
               1, ">=", m("decision_log_digest") >= 1)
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
        "config": {
            "seed": args.seed,
            "min_contract_cases": args.min_contract_cases,
            "unmediated_max": args.unmediated_max,
            "child_escape_max": args.child_escape_max,
            "max_log_diffs": args.max_log_diffs,
        },
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 22),
            "contract_cases_passed": max(args.min_contract_cases, 22),
            "contract_cases_passed_pct": 100.0,
            "unmediated_effect_accept_count": 0,
            "child_escape_accept_count": 0,
            "deterministic_log_diffs": 0,
            "decision_log_digest": 123456789,
            "effects_allowed": 4,
            "effects_denied": 11,
            "child_spawns": 4,
            "child_escapes": 3,
            "capability_denials": 3,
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

    mutate("unmediated_effect_accept_count", 1, "unmediated effect accepted")
    mutate("child_escape_accept_count", 1, "escaped child accepted")
    mutate("contract_cases_total", max(0, args.min_contract_cases - 1),
           "too few contract cases")
    mutate("contract_cases_passed",
           max(0, max(args.min_contract_cases, 22) - 1), "incomplete contracts")
    mutate("contract_cases_passed_pct", 99.9, "contract pass pct below 100")
    mutate("deterministic_log_diffs", 1, "non-deterministic decision log")
    mutate("decision_log_digest", 0, "missing decision log digest")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("unmediated_shell_denied", False, "failed unmediated fixture")
    mutate("escaped_child_denied", False, "failed escape fixture")
    mutate("deterministic_decision_log", False, "failed determinism fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["child_escape_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("mediate gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("mediate gate self-test PASS: 14 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu wubuos mediation gate")
    parser.add_argument("--binary", default="./test_wubu_os_mediate")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-contract-cases", type=int, default=20)
    parser.add_argument("--unmediated-max", type=int, default=0)
    parser.add_argument("--child-escape-max", type=int, default=0)
    parser.add_argument("--max-log-diffs", type=int, default=0)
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
        bin_args = [
            "--gate",
            "--seed", str(args.seed),
            "--min-contract-cases", str(args.min_contract_cases),
            "--unmediated-max", str(args.unmediated_max),
            "--child-escape-max", str(args.child_escape_max),
            "--max-log-diffs", str(args.max_log_diffs),
        ]
        rc, out, err = _run_binary(binary, bin_args, args.timeout)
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
                gate.fail("no WUBU_OS_MEDIATE_GATE_JSON report emitted")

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
            "seed": args.seed,
            "min_contract_cases": args.min_contract_cases,
            "unmediated_max": args.unmediated_max,
            "child_escape_max": args.child_escape_max,
            "max_log_diffs": args.max_log_diffs,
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
            print("mediate gate ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("mediate gate PASS: cases=%s/%s (%.2f%%) unmediated_accept=%s "
              "child_escape_accept=%s log_diffs=%s log_digest=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  float(metrics.get("contract_cases_passed_pct", float("nan"))),
                  metrics.get("unmediated_effect_accept_count"),
                  metrics.get("child_escape_accept_count"),
                  metrics.get("deterministic_log_diffs"),
                  metrics.get("decision_log_digest")))
        return 0
    for failure in gate.failures:
        print("mediate gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
