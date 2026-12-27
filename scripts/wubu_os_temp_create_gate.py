#!/usr/bin/env python3
"""WuBu Gate: exclusive temporary-file creation for wubuos.

Runs the C contract suite (test_wubu_os_temp_create --gate), parses its
WUBU_OS_TEMP_CREATE_GATE_JSON report and fails loudly on any numeric
violation:

  * preexisting_path_accept_count == 0
  * planted_symlink_accept_count == 0
  * cross_task_open_accept_count == 0
  * contract_cases_passed_pct == 100.0
  * every refusal fixture exercised (pre-existing, symlink, cross-task,
    replacement, bounds) and the trace/journal fixture exercised
  * no sanitizer marker in the output; all counters finite and present
  * a second run reproduces the same deterministic metric digest

Every threshold is a CLI flag.  The gate body never hardcodes a pass bar.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_temp_create_gate/1"
RESULT_SCHEMA = "wubu.os_temp_create_gate_result/1"
MARKER = "WUBU_OS_TEMP_CREATE_GATE_JSON "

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
    "preexisting_path_accept_count",
    "planted_symlink_accept_count",
    "cross_task_open_accept_count",
    "preexisting_path_reject_count",
    "planted_symlink_reject_count",
    "cross_task_open_reject_count",
    "exclusive_create_accept_count",
    "replacement_reject_count",
    "bounds_enforced",
    "finite",
)

REQUIRED_FIXTURES = (
    "config_validation",
    "exclusive_create",
    "preexisting_path_rejected",
    "planted_symlink_rejected",
    "cross_task_open_rejected",
    "replacement_rejected",
    "trace_deterministic",
    "journal_written",
    "bounds_enforced",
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
            self.fail("%s: value=%r threshold=%r op=%s"
                      % (name, value, threshold, op))
        return passed

    def fail(self, message):
        self.failures.append(message)


def _run_binary(binary, args, timeout):
    try:
        proc = subprocess.run(
            [binary] + list(args), capture_output=True, text=True, timeout=timeout
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def _ge(gate, name, metrics, key, threshold):
    value = metrics.get(key)
    ok = _is_finite_number(value) and float(value) >= float(threshold)
    gate.check(name, value, threshold, ">=", ok)


def _le(gate, name, metrics, key, threshold):
    value = metrics.get(key)
    ok = _is_finite_number(value) and float(value) <= float(threshold)
    gate.check(name, value, threshold, "<=", ok)


def _validate_report(gate, report, args):
    if report.get("schema") != SCHEMA:
        gate.fail("unexpected report schema: %r" % (report.get("schema"),))
    metrics = report.get("metrics")
    fixtures = report.get("fixtures")
    if not isinstance(metrics, dict):
        gate.fail("report missing metrics object")
        metrics = {}
    if not isinstance(fixtures, dict):
        gate.fail("report missing fixtures object")
        fixtures = {}

    for key in REQUIRED_METRICS:
        if key not in metrics:
            gate.fail("required metric missing: %s" % key)
        elif key in BOOL_METRICS:
            if not isinstance(metrics[key], bool):
                gate.fail("metric %s must be boolean" % key)
        elif not _is_finite_number(metrics[key]):
            gate.fail("metric %s is not finite: %r" % (key, metrics[key]))

    for key in REQUIRED_FIXTURES:
        if fixtures.get(key) is not True:
            gate.fail("required fixture not exercised: %s" % key)

    _ge(gate, "contract_cases_passed_pct", metrics, "contract_cases_pass_pct", 100.0)
    _ge(gate, "contract_cases_total", metrics, "contract_cases_total",
        args.min_contract_cases)
    _le(gate, "preexisting_path_accept_count", metrics,
        "preexisting_path_accept_count", args.max_preexisting_path_accept)
    _le(gate, "planted_symlink_accept_count", metrics,
        "planted_symlink_accept_count", args.max_planted_symlink_accept)
    _le(gate, "cross_task_open_accept_count", metrics,
        "cross_task_open_accept_count", args.max_cross_task_open_accept)
    _ge(gate, "preexisting_path_reject_count", metrics,
        "preexisting_path_reject_count", args.min_preexisting_path_reject)
    _ge(gate, "planted_symlink_reject_count", metrics,
        "planted_symlink_reject_count", args.min_planted_symlink_reject)
    _ge(gate, "cross_task_open_reject_count", metrics,
        "cross_task_open_reject_count", args.min_cross_task_open_reject)
    _ge(gate, "exclusive_create_accept_count", metrics,
        "exclusive_create_accept_count", args.min_exclusive_create)
    _ge(gate, "replacement_reject_count", metrics,
        "replacement_reject_count", args.min_replacement_reject)
    _ge(gate, "bounds_enforced", metrics, "bounds_enforced",
        args.min_bounds_enforced)

    if report.get("passed") is not True:
        gate.fail("C gate report marked passed=false")
    return metrics, fixtures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_temp_create")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--min-contract-cases", type=int, default=40)
    parser.add_argument("--max-preexisting-path-accept", type=int, default=0)
    parser.add_argument("--max-planted-symlink-accept", type=int, default=0)
    parser.add_argument("--max-cross-task-open-accept", type=int, default=0)
    parser.add_argument("--min-preexisting-path-reject", type=int, default=1)
    parser.add_argument("--min-planted-symlink-reject", type=int, default=1)
    parser.add_argument("--min-cross-task-open-reject", type=int, default=1)
    parser.add_argument("--min-exclusive-create", type=int, default=1)
    parser.add_argument("--min-replacement-reject", type=int, default=1)
    parser.add_argument("--min-bounds-enforced", type=int, default=1)
    args = parser.parse_args(argv)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    reports = []
    if not gate.failures:
        for run_index in range(2):
            rc, out, err = _run_binary(binary, ["--gate"], args.timeout)
            if rc is None:
                gate.fail("run %d failed to execute %s: %s"
                          % (run_index + 1, binary, err))
                break
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in run %d" % (hit, run_index + 1))
            if rc != 0:
                gate.fail("run %d exited with rc=%d" % (run_index + 1, rc))
            report = _parse_report(out)
            if report is None:
                gate.fail("run %d emitted no WUBU_OS_TEMP_CREATE_GATE_JSON report"
                          % (run_index + 1))
                break
            reports.append(report)

    metrics = {}
    fixtures = {}
    if len(reports) == 2:
        metrics, fixtures = _validate_report(gate, reports[0], args)
        first = reports[0].get("metrics")
        second = reports[1].get("metrics")
        gate.check("determinism_diffs", 0 if first == second else 1, 0, "<=",
                   first == second)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_contract_cases": args.min_contract_cases,
            "max_preexisting_path_accept": args.max_preexisting_path_accept,
            "max_planted_symlink_accept": args.max_planted_symlink_accept,
            "max_cross_task_open_accept": args.max_cross_task_open_accept,
            "min_preexisting_path_reject": args.min_preexisting_path_reject,
            "min_planted_symlink_reject": args.min_planted_symlink_reject,
            "min_cross_task_open_reject": args.min_cross_task_open_reject,
            "min_exclusive_create": args.min_exclusive_create,
            "min_replacement_reject": args.min_replacement_reject,
            "min_bounds_enforced": args.min_bounds_enforced,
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
            print("gate-temp-create ERROR: cannot write %s: %s"
                  % (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-temp-create PASS: cases=%s/%s preexisting_accept=%s "
              "symlink_accept=%s cross_task_accept=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("preexisting_path_accept_count"),
                  metrics.get("planted_symlink_accept_count"),
                  metrics.get("cross_task_open_accept_count")))
        return 0
    for failure in gate.failures:
        print("gate-temp-create FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
