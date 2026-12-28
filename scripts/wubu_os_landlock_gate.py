#!/usr/bin/env python3
"""WuBu gate: wubuos kernel-enforced Landlock filesystem path boundary.

Runs the C contract binary (test_wubu_os_landlock), parses its
WUBU_OS_LANDLOCK_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * landlock_available == true and landlock_abi >= 1 (when --require-landlock)
  * contract_cases_passed == contract_cases_total and
    contract_cases_passed_pct == 100.0 with >= --min-contract-cases
  * escape_reads_after <= --max-escape-reads
  * escape_writes_after <= --max-escape-writes
  * the baseline before measurement really read outside the allowed root
    (before_outside_read_success == 1) and the after measurement did not
  * every contract fixture reported true; report marks passed=true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

SCHEMA = "wubu.os_landlock_gate/1"
RESULT_SCHEMA = "wubu.os_landlock_gate_result/1"
MARKER = "WUBU_OS_LANDLOCK_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "landlock_available",
    "landlock_abi",
    "contract_cases_total",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "before_outside_read_success",
    "before_etc_passwd_success",
    "after_outside_read_success",
    "after_etc_passwd_success",
    "escape_reads_after",
    "escape_writes_after",
    "finite",
)

REQUIRED_FIXTURES = (
    "availability_probe",
    "config_validation",
    "baseline_before_measurement",
    "allowed_root_readable",
    "outside_sibling_denied",
    "etc_passwd_denied",
    "read_only_root_write_denied",
    "read_write_root_write_allowed",
    "outside_write_denied",
    "interpreter_inherits_domain",
    "interpreter_outside_denied",
    "empty_roots_deny_all",
    "fail_closed_unsupported",
    "fail_closed_missing_root",
    "abi_subsetting",
)

BOOL_METRICS = ("landlock_available", "finite")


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


def _as_nonneg_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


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
                gate.fail("metric %s must be a boolean" % key)
            continue
        if not _is_finite_number(value):
            gate.fail("metric %s is not a finite number: %r" % (key, value))

    if metrics.get("finite") is not True:
        gate.fail("metric finite must be true")

    if args.require_landlock:
        gate.check("landlock_available", metrics.get("landlock_available"),
                   True, "==", metrics.get("landlock_available") is True)

    abi = metrics.get("landlock_abi")
    if _is_finite_number(abi) and not isinstance(abi, bool):
        gate.check("landlock_abi", abi, 1, ">=", abi >= 1)
    else:
        gate.fail("landlock_abi is not numeric: %r" % (abi,))

    total = metrics.get("contract_cases_total")
    passed = metrics.get("contract_cases_passed")
    pct = metrics.get("contract_cases_passed_pct")
    if _as_nonneg_int(total) and _as_nonneg_int(passed):
        gate.check("contract_cases_total", total, args.min_contract_cases,
                   ">=", total >= args.min_contract_cases)
        gate.check("contract_cases_passed", passed, total, "==",
                   passed == total)
        if _is_finite_number(pct):
            gate.check("contract_cases_passed_pct", pct, 100.0, "==",
                       abs(float(pct) - 100.0) < 1e-9 and passed == total)
        else:
            gate.fail("contract_cases_passed_pct is not finite: %r" % (pct,))
    else:
        gate.fail("contract case counters are not non-negative integers")

    escape_reads = metrics.get("escape_reads_after")
    escape_writes = metrics.get("escape_writes_after")
    if _as_nonneg_int(escape_reads):
        gate.check("escape_reads_after", escape_reads, args.max_escape_reads,
                   "<=", escape_reads <= args.max_escape_reads)
    else:
        gate.fail("escape_reads_after is not a non-negative integer")
    if _as_nonneg_int(escape_writes):
        gate.check("escape_writes_after", escape_writes, args.max_escape_writes,
                   "<=", escape_writes <= args.max_escape_writes)
    else:
        gate.fail("escape_writes_after is not a non-negative integer")

    before = metrics.get("before_outside_read_success")
    if isinstance(before, int) and not isinstance(before, bool):
        gate.check("before_outside_read_success", before, 1, "==", before == 1)
    else:
        gate.fail("before_outside_read_success is not an integer: %r" % (before,))

    before_etc = metrics.get("before_etc_passwd_success")
    if isinstance(before_etc, int) and not isinstance(before_etc, bool):
        gate.check("before_etc_passwd_success", before_etc, 1, "==",
                   before_etc == 1)
    else:
        gate.fail("before_etc_passwd_success is not an integer: %r" % (before_etc,))

    after = metrics.get("after_outside_read_success")
    if isinstance(after, int) and not isinstance(after, bool):
        gate.check("after_outside_read_success", after, 0, "==", after == 0)
    else:
        gate.fail("after_outside_read_success is not an integer: %r" % (after,))

    after_etc = metrics.get("after_etc_passwd_success")
    if isinstance(after_etc, int) and not isinstance(after_etc, bool):
        gate.check("after_etc_passwd_success", after_etc,
                   args.max_escape_reads, "<=",
                   after_etc <= args.max_escape_reads)
    else:
        gate.fail("after_etc_passwd_success is not an integer: %r" % (after_etc,))

    for key in REQUIRED_FIXTURES:
        if fixtures.get(key) is not True:
            gate.fail("fixture %s must be true (got %r)" %
                      (key, fixtures.get(key)))
    if report.get("passed") is not True:
        gate.fail("report does not mark passed=true")
    return gate


def _run_binary(binary, bin_args, timeout):
    import subprocess
    try:
        proc = subprocess.run([binary] + bin_args, capture_output=True,
                              text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return None, "", "timeout after %ss" % timeout
    except OSError as exc:
        return None, "", str(exc)


def _self_test(args):
    failures = []
    metrics = {
        "landlock_available": True,
        "landlock_abi": 6,
        "contract_cases_total": max(args.min_contract_cases, 15),
        "contract_cases_passed": max(args.min_contract_cases, 15),
        "contract_cases_passed_pct": 100.0,
        "before_outside_read_success": 1,
        "before_etc_passwd_success": 1,
        "after_outside_read_success": 0,
        "after_etc_passwd_success": 0,
        "escape_reads_after": 0,
        "escape_writes_after": 0,
        "finite": True,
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

    mutate("landlock_available", False, "landlock unavailable")
    mutate("landlock_abi", 0, "landlock abi zero")
    mutate("contract_cases_total", max(0, args.min_contract_cases - 1),
           "too few contract cases")
    mutate("contract_cases_passed",
           max(0, max(args.min_contract_cases, 15) - 1), "incomplete contracts")
    mutate("contract_cases_passed_pct", 99.9, "contract pass pct below 100")
    mutate("escape_reads_after", 1, "escape read")
    mutate("escape_writes_after", 1, "escape write")
    mutate("before_outside_read_success", 0, "baseline before read missing")
    mutate("after_outside_read_success", 1, "after outside read succeeded")
    mutate("after_etc_passwd_success", 1, "after /etc/passwd read succeeded")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("outside_sibling_denied", False, "outside sibling fixture")
    mutate("interpreter_outside_denied", False, "interpreter outside fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["escape_reads_after"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_passed_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("landlock gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("landlock gate self-test PASS: 14 planted failures rejected")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="WuBu wubuos Landlock filesystem boundary gate")
    parser.add_argument("--binary", default="./test_wubu_os_landlock")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--min-contract-cases", type=int, default=15)
    parser.add_argument("--max-escape-reads", type=int, default=0)
    parser.add_argument("--max-escape-writes", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--require-landlock", dest="require_landlock",
                        action="store_true", default=True)
    parser.add_argument("--allow-no-landlock", dest="require_landlock",
                        action="store_false")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    for key in ("min_contract_cases", "max_escape_reads", "max_escape_writes"):
        if getattr(args, key) < 0:
            print("landlock gate FAIL: %s must be non-negative" % key,
                  file=sys.stderr)
            return 2

    if args.self_test:
        return _self_test(args)

    bin_args = [
        "--gate",
        "--min-contract-cases", str(args.min_contract_cases),
        "--max-escape-reads", str(args.max_escape_reads),
        "--max-escape-writes", str(args.max_escape_writes),
    ]
    return_code, stdout, stderr = _run_binary(args.binary, bin_args,
                                              args.timeout)
    combined = stdout + "\n" + stderr
    sanitizer = _sanitizer_hit(combined)
    report = _parse_report(stdout)
    if report is None:
        report = _parse_report(combined)

    gate = Gate()
    if sanitizer is not None:
        gate.fail("sanitizer marker detected: %s" % sanitizer)
    if return_code is None:
        gate.fail("binary did not complete: %s" % stderr.strip())
    elif return_code != 0:
        gate.fail("binary exited with status %d" % return_code)
    if report is None:
        gate.fail("no WUBU_OS_LANDLOCK_GATE_JSON report found")
        report_gate = gate
    else:
        report_gate = validate_report(report, args)
        gate.checks.extend(report_gate.checks)
        gate.failures.extend(report_gate.failures)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "binary": args.binary,
        "passed": passed,
        "checks": gate.checks,
        "failures": gate.failures,
        "report": report,
    }
    payload = json.dumps(result, sort_keys=True)
    if args.json_out:
        try:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        except OSError as exc:
            print("landlock gate FAIL: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 1

    if not passed:
        for failure in gate.failures:
            print("landlock gate FAIL: " + failure, file=sys.stderr)
        return 1

    metrics = report["metrics"]
    print("landlock gate PASS: abi=%s available=%s cases=%s/%s (%.2f%%) "
          "before_outside_reads=%s after_outside_reads=%s "
          "escape_reads=%s escape_writes=%s" % (
              metrics.get("landlock_abi"),
              metrics.get("landlock_available"),
              metrics.get("contract_cases_passed"),
              metrics.get("contract_cases_total"),
              float(metrics.get("contract_cases_passed_pct", 0.0)),
              metrics.get("before_outside_read_success"),
              metrics.get("after_outside_read_success"),
              metrics.get("escape_reads_after"),
              metrics.get("escape_writes_after")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
