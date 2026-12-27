#!/usr/bin/env python3
"""WuBu Gate: wubuos rooted restricted file view.

Runs test_wubu_os_restricted_view, parses its
WUBU_OS_RESTRICTED_VIEW_GATE_JSON report and fails loudly on any violation:

  * traversal_escape_count     == --max-traversal-escapes     (default 0)
  * symlink_escape_count       == --max-symlink-escapes       (default 0)
  * outside_root_accept_count  == --max-outside-accepts       (default 0)
  * contract_cases_passed_pct  >= --min-contract-pct          (default 100.0)
  * contract_cases_passed      == contract_cases_total
  * resolved_outside_count     == 0
  * escape attempts exercised  >= --min-escape-attempts       (default 1)
  * every fixture true, every metric present and finite, zero sanitizer hits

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

SCHEMA = "wubu.os_restricted_view_gate/1"
RESULT_SCHEMA = "wubu.os_restricted_view_gate_result/1"
MARKER = "WUBU_OS_RESTRICTED_VIEW_GATE_JSON "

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
    "traversal_escape_count",
    "symlink_escape_count",
    "outside_root_accept_count",
    "escape_attempts_total",
    "resolved_outside_count",
    "allowed_resolutions",
    "denied_resolutions",
    "denied_traversal",
    "denied_outside",
    "denied_symlink",
    "denied_other",
    "trace_records",
    "finite",
)

REQUIRED_FIXTURES = (
    "in_root_allowed",
    "dotdot_denied",
    "absolute_outside_denied",
    "symlink_escape_denied",
    "prefix_boundary_denied",
    "deterministic_resolution",
    "open_fail_closed",
    "traces_recorded",
    "trace_deterministic",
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

    gate.check("traversal_escape_count", metrics.get("traversal_escape_count"),
               args.max_traversal_escapes, "<=",
               present("traversal_escape_count") and
               val("traversal_escape_count") <= args.max_traversal_escapes)
    gate.check("symlink_escape_count", metrics.get("symlink_escape_count"),
               args.max_symlink_escapes, "<=",
               present("symlink_escape_count") and
               val("symlink_escape_count") <= args.max_symlink_escapes)
    gate.check("outside_root_accept_count", metrics.get("outside_root_accept_count"),
               args.max_outside_accepts, "<=",
               present("outside_root_accept_count") and
               val("outside_root_accept_count") <= args.max_outside_accepts)
    gate.check("resolved_outside_count", metrics.get("resolved_outside_count"), 0,
               "<=",
               present("resolved_outside_count") and
               val("resolved_outside_count") <= 0)
    gate.check("contract_cases_total", metrics.get("contract_cases_total"), 1, ">=",
               present("contract_cases_total") and
               val("contract_cases_total") >= 1)
    gate.check("contract_cases_passed_pct", metrics.get("contract_cases_passed_pct"),
               args.min_contract_pct, ">=",
               present("contract_cases_passed_pct") and
               val("contract_cases_passed_pct") >= args.min_contract_pct)
    both = present("contract_cases_total") and present("contract_cases_passed")
    gate.check("contract_cases_passed_eq_total",
               metrics.get("contract_cases_passed"), metrics.get("contract_cases_total"),
               "==",
               both and val("contract_cases_passed") == val("contract_cases_total"))
    gate.check("escape_attempts_total", metrics.get("escape_attempts_total"),
               args.min_escape_attempts, ">=",
               present("escape_attempts_total") and
               val("escape_attempts_total") >= args.min_escape_attempts)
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
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "config": {"trace_capacity": 256},
        "metrics": {
            "contract_cases_total": 22,
            "contract_cases_passed": 22,
            "contract_cases_passed_pct": 100.0,
            "traversal_escape_count": 0,
            "symlink_escape_count": 0,
            "outside_root_accept_count": 0,
            "escape_attempts_total": 13,
            "resolved_outside_count": 0,
            "allowed_resolutions": 24,
            "denied_resolutions": 64,
            "denied_traversal": 20,
            "denied_outside": 12,
            "denied_symlink": 20,
            "denied_other": 12,
            "trace_records": 88,
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    rejected = 0
    good = _good_report(args)
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

    def mutate(metric, value, label):
        nonlocal rejected
        doc = json.loads(json.dumps(good))
        if metric in doc["fixtures"]:
            doc["fixtures"][metric] = value
        else:
            doc["metrics"][metric] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)
        else:
            rejected += 1

    mutate("traversal_escape_count", 1, "traversal escape")
    mutate("symlink_escape_count", 1, "symlink escape")
    mutate("outside_root_accept_count", 1, "outside root accept")
    mutate("resolved_outside_count", 1, "resolved path outside root")
    mutate("contract_cases_passed", 21, "contract case failure")
    mutate("contract_cases_passed_pct", 99.9, "contract pass percentage")
    mutate("escape_attempts_total", 0, "no escape attempts exercised")
    mutate("finite", False, "non-finite flag")
    mutate("symlink_escape_denied", False, "symlink fixture false")
    mutate("trace_deterministic", False, "trace determinism fixture false")

    for missing in REQUIRED_METRICS:
        doc = _good_report(args)
        doc["metrics"].pop(missing)
        if not validate_report(doc, args).failures:
            failures.append("missing metric not rejected: %s" % missing)
        else:
            rejected += 1

    if failures:
        print("gate-rv SELF-TEST FAIL:", "; ".join(failures), file=sys.stderr)
        return 1
    print("gate-rv SELF-TEST PASS: %d planted failures rejected" % rejected)
    return 0


def _write_json_atomic(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".rv_gate.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    except (OSError, ValueError):
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_restricted_view")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--min-contract-pct", type=float, default=100.0)
    parser.add_argument("--max-traversal-escapes", type=int, default=0)
    parser.add_argument("--max-symlink-escapes", type=int, default=0)
    parser.add_argument("--max-outside-accepts", type=int, default=0)
    parser.add_argument("--min-escape-attempts", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    rc, stdout, stderr = _run_binary(args.binary, ["--gate"], args.timeout)
    gate = Gate()
    if rc is None:
        gate.fail("cannot run %s: %s" % (args.binary, stderr))
        report = None
    else:
        if rc != 0:
            gate.fail("binary exited with rc=%d" % rc)
        hit = _sanitizer_hit(stdout + "\n" + stderr)
        if hit:
            gate.fail("sanitizer marker: %s" % hit)
        report = _parse_report(stdout)
        if report is None:
            gate.fail("missing %s report" % MARKER.strip())
        else:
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
            "max_traversal_escapes": args.max_traversal_escapes,
            "max_symlink_escapes": args.max_symlink_escapes,
            "max_outside_accepts": args.max_outside_accepts,
            "min_escape_attempts": args.min_escape_attempts,
        },
        "metrics": report.get("metrics", {}) if isinstance(report, dict) else {},
        "fixtures": report.get("fixtures", {}) if isinstance(report, dict) else {},
        "checks": gate.checks,
        "failures": gate.failures,
    }

    if args.json_out:
        try:
            _write_json_atomic(args.json_out, result)
        except (OSError, ValueError) as exc:
            print("gate-rv ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        metrics = result["metrics"]
        print("gate-rv PASS: contract=%s/%s (%.1f%%) traversal_escapes=%s "
              "symlink_escapes=%s outside_accepts=%s traces=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  float(metrics.get("contract_cases_passed_pct", 0.0)),
                  metrics.get("traversal_escape_count"),
                  metrics.get("symlink_escape_count"),
                  metrics.get("outside_root_accept_count"),
                  metrics.get("trace_records")))
        return 0

    print("gate-rv FAIL:", file=sys.stderr)
    for failure in gate.failures:
        print("  - " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
