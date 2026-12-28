#!/usr/bin/env python3
"""WuBu Gate: wubuos symlink creation and follow mediation.

Runs the C contract suite (test_wubu_os_symlink), parses its
WUBU_OS_SYMLINK_GATE_JSON report, and fails loudly (exit non-zero) on any
strict numeric violation:

  * escaping_symlink_accept_count == 0 (no escaping target ever accepted)
  * cross_task_symlink_follow_accept_count == 0 (sticky cross-task follow
    never accepted)
  * contract_cases_passed == contract_cases_total (100%)
  * every required fixture exercised and passing
  * determinism_diffs == 0 and every required metric present and finite

Thresholds are CLI-overridable; the measurement body has no hardcoded bars.
JSON output is written to a temporary sibling and atomically renamed so the
output path is never written directly.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_symlink_gate/1"
RESULT_SCHEMA = "wubu.os_symlink_gate_result/1"
MARKER = "WUBU_OS_SYMLINK_GATE_JSON "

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
    "contract_cases_total",
    "escaping_symlink_attempts",
    "escaping_symlink_accept_count",
    "cross_task_symlink_attempts",
    "cross_task_symlink_follow_accept_count",
    "benign_symlink_allow_count",
    "determinism_diffs",
    "trace_digest",
    "unit_passed",
    "unit_failures",
    "finite",
)

REQUIRED_FIXTURES = (
    "create_inside_allowed",
    "create_escape_dotdot_denied",
    "create_escape_absolute_denied",
    "create_escape_alias_denied",
    "create_outside_location_denied",
    "create_chain_bound_denied",
    "follow_same_task_sticky_allowed",
    "follow_cross_task_sticky_denied",
    "follow_cross_task_plain_allowed",
    "follow_uid_sticky_denied",
    "follow_escape_denied",
    "trace_deterministic",
    "trace_ring_bounded",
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


def atomic_write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".wubu_os_symlink_gate.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


class Gate:
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, name, ok, detail):
        self.checks.append({
            "name": name,
            "ok": bool(ok),
            "detail": detail,
        })
        if not ok:
            self.failures.append("%s: %s" % (name, detail))

    def check_eq(self, name, value, expected):
        self.check(name, value == expected, "value=%r expected=%r" %
                   (value, expected))

    def check_ge(self, name, value, minimum):
        self.check(name, _is_finite_number(value) and value >= minimum,
                   "value=%r minimum=%r" % (value, minimum))


def run_binary(binary, timeout):
    try:
        proc = subprocess.run(
            [binary],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        return None, "", "binary not found: %s" % binary
    except subprocess.TimeoutExpired:
        return None, "", "binary timed out after %ss" % timeout
    except OSError as exc:
        return None, "", "cannot run binary: %s" % exc
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode, combined, ""


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-escaping-accepts", type=int, default=0)
    parser.add_argument("--max-cross-task-accepts", type=int, default=0)
    parser.add_argument("--min-escaping-attempts", type=int, default=1)
    parser.add_argument("--min-cross-task-attempts", type=int, default=1)
    parser.add_argument("--min-benign-allows", type=int, default=1)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
    args = parser.parse_args(argv)

    gate = Gate()
    returncode, combined, run_error = run_binary(args.binary, args.timeout)
    sanitizer = _sanitizer_hit(combined)
    report = _parse_report(combined)

    gate.check("binary_ran", run_error == "", run_error or "exit=%r" % returncode)
    gate.check("binary_exit_zero", returncode == 0, "exit=%r" % returncode)
    gate.check("no_sanitizer_output", sanitizer is None,
               "marker=%r" % sanitizer if sanitizer else "clean")
    gate.check("report_present", report is not None,
               "marker missing" if report is None else "parsed")

    if report is None:
        report = {}

    gate.check("schema_matches", report.get("schema") == SCHEMA,
               "schema=%r" % report.get("schema"))

    missing_metrics = [k for k in REQUIRED_METRICS if k not in report]
    gate.check("required_metrics_present", not missing_metrics,
               "missing=%r" % missing_metrics)

    numeric_ok = all(
        _is_finite_number(report.get(k))
        for k in REQUIRED_METRICS if k != "finite"
    ) and isinstance(report.get("finite"), bool) and report.get("finite") is True
    gate.check("metrics_finite", numeric_ok, "finite=%r" % report.get("finite"))

    fixtures = report.get("fixtures")
    if not isinstance(fixtures, dict):
        fixtures = {}
    bad_fixtures = [k for k in REQUIRED_FIXTURES if fixtures.get(k) is not True]
    gate.check("required_fixtures_present", not bad_fixtures,
               "failed=%r" % bad_fixtures)

    escaping_accepts = report.get("escaping_symlink_accept_count", -1)
    cross_accepts = report.get("cross_task_symlink_follow_accept_count", -1)
    casing_attempts = report.get("escaping_symlink_attempts", 0)
    cross_attempts = report.get("cross_task_symlink_attempts", 0)
    benign_allows = report.get("benign_symlink_allow_count", 0)
    determinism_diffs = report.get("determinism_diffs", -1)
    passed = report.get("contract_cases_passed", 0)
    total = report.get("contract_cases_total", 0)

    gate.check("escaping_symlink_accept_zero",
               _is_finite_number(escaping_accepts) and
               escaping_accepts <= args.max_escaping_accepts,
               "accepts=%r max=%r" % (escaping_accepts,
                                      args.max_escaping_accepts))
    gate.check_ge("escaping_symlink_attempts",
                  casing_attempts, args.min_escaping_attempts)
    gate.check("cross_task_symlink_follow_accept_zero",
               _is_finite_number(cross_accepts) and
               cross_accepts <= args.max_cross_task_accepts,
               "accepts=%r max=%r" % (cross_accepts,
                                      args.max_cross_task_accepts))
    gate.check_ge("cross_task_symlink_attempts",
                  cross_attempts, args.min_cross_task_attempts)
    gate.check_ge("benign_symlink_allow_count",
                  benign_allows, args.min_benign_allows)
    gate.check("determinism_diffs_zero",
               _is_finite_number(determinism_diffs) and
               determinism_diffs <= args.max_determinism_diffs,
               "diffs=%r max=%r" % (determinism_diffs,
                                    args.max_determinism_diffs))
    gate.check_ge("contract_cases_total", total, args.min_contract_cases)
    gate.check("contract_cases_all_passed",
               _is_finite_number(passed) and _is_finite_number(total) and
               total > 0 and passed == total,
               "passed=%r total=%r" % (passed, total))
    gate.check_eq("unit_failures_zero", report.get("unit_failures"), 0)

    pass_pct = 0.0
    if _is_finite_number(passed) and _is_finite_number(total) and total > 0:
        pass_pct = 100.0 * float(passed) / float(total)

    result = {
        "schema": RESULT_SCHEMA,
        "ok": not gate.failures,
        "binary": args.binary,
        "returncode": returncode,
        "sanitizer_marker": sanitizer,
        "pass_pct": pass_pct,
        "checks": gate.checks,
        "failures": gate.failures,
        "report": report,
    }

    if args.json_out:
        atomic_write_json(args.json_out, result)

    if gate.failures:
        sys.stderr.write("gate-symlink FAILED:\n")
        for failure in gate.failures:
            sys.stderr.write("  - %s\n" % failure)
        return 1

    sys.stdout.write(
        "gate-symlink OK: contract=%.1f%% (%s/%s) escapes=%s cross_task=%s "
        "benign=%s determinism_diffs=%s\n" % (
            pass_pct, passed, total, escaping_accepts, cross_accepts,
            benign_allows, determinism_diffs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))