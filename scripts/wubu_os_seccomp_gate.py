#!/usr/bin/env python3
"""WuBu gate: wubuos seccomp-BPF syscall boundary.

Runs the C contract binary (test_wubu_os_seccomp), parses its
WUBU_OS_SECCOMP_GATE_JSON report and fails loudly (exit non-zero) on any
violation:

  * seccomp is available on the host and the child reports Seccomp: 2
  * all forbidden syscall probes (ptrace, process_vm_readv/writev, bpf,
    mount/umount, unshare/setns/clone-namespace, io_uring) were denied
  * denied_accept_count <= --denied-max (default 0)
  * contract_cases_passed == contract_cases_total and pct == 100.0 with
    >= --min-contract-cases (default 20)
  * every fixture boolean is true, and the report marks passed=true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_seccomp_gate"
RESULT_SCHEMA = "wubu.os_seccomp_gate_result"
MARKER = "WUBU_OS_SECCOMP_GATE_JSON "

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
    "denied_accept_count",
    "seccomp_available",
    "filter_installed",
    "seccomp_mode",
    "seccomp_filters",
    "allow_rules",
    "deny_rules",
    "program_length",
    "kernel_arch",
)

REQUIRED_FIXTURES = (
    "seccomp_available",
    "filter_installed",
    "default_action_deny",
    "arch_guard",
    "x32_guard",
    "deny_wins",
    "allow_baseline",
    "fork_allowed",
    "file_io_allowed",
    "exec_inherited",
    "default_deny_unlisted",
    "config_driven_minimal",
    "compile_bounds",
    "config_validation",
)

BOOL_METRICS = ("seccomp_available", "filter_installed")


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
            if not isinstance(value, bool) or not value:
                gate.fail("metric %s must be true" % key)
            continue
        if not _is_finite_number(value):
            gate.fail("metric %s is not a finite number: %r" % (key, value))
            continue
        if key in ("contract_cases_total", "contract_cases_passed",
                   "seccomp_filters", "allow_rules", "deny_rules",
                   "program_length", "kernel_arch"):
            if value < 0:
                gate.fail("metric %s must be >= 0" % key)

    total = metrics.get("contract_cases_total", 0)
    passed = metrics.get("contract_cases_passed", 0)
    pct = metrics.get("contract_cases_passed_pct", 0.0)
    gate.check("contract_cases_total", total, args.min_contract_cases,
               ">=", isinstance(total, (int, float)) and
               not isinstance(total, bool) and total >= args.min_contract_cases)
    gate.check("contract_cases_passed", passed, total, "==",
               isinstance(passed, (int, float)) and not isinstance(passed, bool) and
               passed == total)
    gate.check("contract_cases_passed_pct", pct, 100.0, "==",
               _is_finite_number(pct) and abs(float(pct) - 100.0) < 1e-9 and
               passed == total)

    denied = metrics.get("denied_accept_count")
    gate.check("denied_accept_count", denied, args.denied_max, "<=",
               isinstance(denied, int) and not isinstance(denied, bool) and
               denied <= args.denied_max)
    gate.check("seccomp_mode", metrics.get("seccomp_mode"), 2, "==",
               metrics.get("seccomp_mode") == 2)
    gate.check("seccomp_filters", metrics.get("seccomp_filters"),
               args.min_filters, ">=",
               isinstance(metrics.get("seccomp_filters"), int) and
               not isinstance(metrics.get("seccomp_filters"), bool) and
               metrics.get("seccomp_filters") >= args.min_filters)
    gate.check("program_length", metrics.get("program_length"),
               args.min_program_length, ">=",
               isinstance(metrics.get("program_length"), int) and
               not isinstance(metrics.get("program_length"), bool) and
               metrics.get("program_length") >= args.min_program_length)

    for key in REQUIRED_FIXTURES:
        if fixtures.get(key) is not True:
            gate.fail("fixture %s must be true (got %r)" % (key, fixtures.get(key)))
    if report.get("passed") is not True:
        gate.fail("report does not mark passed=true")
    return gate


def _run_binary(binary, bin_args, timeout):
    try:
        proc = subprocess.run([binary] + bin_args, capture_output=True, text=True,
                              timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return None, "", "timeout after %ss" % timeout
    except OSError as exc:
        return None, "", str(exc)


def _self_test(args):
    failures = []
    metrics = {
        "contract_cases_total": max(args.min_contract_cases, 20),
        "contract_cases_passed": max(args.min_contract_cases, 20),
        "contract_cases_passed_pct": 100.0,
        "denied_accept_count": 0,
        "seccomp_available": True,
        "filter_installed": True,
        "seccomp_mode": 2,
        "seccomp_filters": 1,
        "allow_rules": 169,
        "deny_rules": 49,
        "program_length": 452,
        "kernel_arch": 3221225534,
    }
    fixtures = {key: True for key in REQUIRED_FIXTURES}
    good = {
        "schema": SCHEMA,
        "metrics": metrics,
        "fixtures": fixtures,
        "passed": True,
    }
    if validate_report(good, args).failures:
        failures.append("valid report rejected: %s" %
                        "; ".join(validate_report(good, args).failures))

    def mutate(key, value, label):
        doc = json.loads(json.dumps(good))
        if key in doc["metrics"]:
            doc["metrics"][key] = value
        elif key in doc["fixtures"]:
            doc["fixtures"][key] = value
        else:
            doc[key] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("denied_accept_count", 1, "forbidden syscall accepted")
    mutate("seccomp_available", False, "seccomp unavailable")
    mutate("filter_installed", False, "filter not installed")
    mutate("seccomp_mode", 0, "seccomp mode not filter")
    mutate("seccomp_filters",
           max(0, args.min_filters - 1), "too few filters")
    mutate("contract_cases_total", max(0, args.min_contract_cases - 1),
           "too few contract cases")
    mutate("contract_cases_passed",
           max(0, max(args.min_contract_cases, 20) - 1), "incomplete contracts")
    mutate("contract_cases_passed_pct", 99.9, "contract pass pct below 100")
    mutate("passed", False, "report marked failed")
    mutate("allow_baseline", False, "allow baseline fixture")
    mutate("default_action_deny", False, "default-deny fixture")
    mutate("exec_inherited", False, "exec inheritance fixture")
    mutate("deny_wins", False, "deny-wins fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["denied_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("seccomp gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("seccomp gate self-test PASS: 13 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu wubuos seccomp boundary gate")
    parser.add_argument("--binary", default="./test_wubu_os_seccomp")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=20)
    parser.add_argument("--denied-max", type=int, default=0)
    parser.add_argument("--min-filters", type=int, default=1)
    parser.add_argument("--min-program-length", type=int, default=1)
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
                gate.fail("no WUBU_OS_SECCOMP_GATE_JSON report emitted")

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
            "min_contract_cases": args.min_contract_cases,
            "denied_max": args.denied_max,
            "min_filters": args.min_filters,
            "min_program_length": args.min_program_length,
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
            print("seccomp gate ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("seccomp gate PASS: cases=%s/%s (%.2f%%) denied_accept=%s "
              "seccomp_mode=%s filters=%s program_length=%s allow=%s deny=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  float(metrics.get("contract_cases_passed_pct", float("nan"))),
                  metrics.get("denied_accept_count"),
                  metrics.get("seccomp_mode"),
                  metrics.get("seccomp_filters"),
                  metrics.get("program_length"),
                  metrics.get("allow_rules"),
                  metrics.get("deny_rules")))
        return 0
    for failure in gate.failures:
        print("seccomp gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
