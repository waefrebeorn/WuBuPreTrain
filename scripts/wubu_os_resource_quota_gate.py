#!/usr/bin/env python3
"""WuBu Gate: wubuos non-token resource accounting quotas.

Runs the C contract suite (test_wubu_os_resource_quota), parses its
WUBU_OS_RESOURCE_QUOTA_GATE_JSON report and fails loudly (exit non-zero) on
any strict numeric violation:

  * over_budget_accept_count == 0 (no over-budget request ever accepted)
  * partial_debit_on_refusal_count == 0 (no refusal mutated usage)
  * sticky_violation_count == 0 (exhaustion stays refused until reset)
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0 and every required metric present and finite
  * all four resource kinds exercised with a refusal probe
  * journal records match the NDJSON file and every required fixture holds

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_resource_quota_gate/1"
RESULT_SCHEMA = "wubu.os_resource_quota_gate_result/1"
MARKER = "WUBU_OS_RESOURCE_QUOTA_GATE_JSON "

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
    "over_budget_accept_count",
    "partial_debit_on_refusal_count",
    "sticky_violation_count",
    "reset_recovery_count",
    "determinism_diffs",
    "chain_records_total",
    "chain_records_with_digest",
    "chain_link_mismatches",
    "journal_failure_surfaced",
    "kind_child_probes",
    "kind_wall_probes",
    "kind_bytes_probes",
    "kind_output_probes",
    "trace_records",
    "trace_digest",
    "journal_records",
    "journal_file_records",
    "finite",
)

REQUIRED_FIXTURES = (
    "task_open_allow_debit",
    "refuse_child_processes",
    "refuse_wall_clock",
    "refuse_bytes_written",
    "refuse_output_bytes",
    "multi_resource_atomic_refusal",
    "sticky_exhaustion_until_reset",
    "explicit_reset_recovery",
    "trace_determinism",
    "trace_chain_records_carry_digest",
    "journal_failure_not_silent",
    "contract_all_passed",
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
    gate.check("over_budget_accept_count",
               metrics.get("over_budget_accept_count"), 0, "==",
               present("over_budget_accept_count") and
               val("over_budget_accept_count") == 0)
    gate.check("partial_debit_on_refusal_count",
               metrics.get("partial_debit_on_refusal_count"), 0, "==",
               present("partial_debit_on_refusal_count") and
               val("partial_debit_on_refusal_count") == 0)
    gate.check("sticky_violation_count",
               metrics.get("sticky_violation_count"), 0, "==",
               present("sticky_violation_count") and
               val("sticky_violation_count") == 0)
    gate.check("reset_recovery_count", metrics.get("reset_recovery_count"),
               1, ">=",
               present("reset_recovery_count") and
               val("reset_recovery_count") >= 1)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0)
    gate.check("chain_records_total", metrics.get("chain_records_total"),
               1, ">=",
               present("chain_records_total") and
               val("chain_records_total") >= 1)
    gate.check("chain_records_with_digest",
               metrics.get("chain_records_with_digest"),
               metrics.get("chain_records_total"), "==",
               present("chain_records_with_digest") and
               present("chain_records_total") and
               val("chain_records_with_digest") ==
               val("chain_records_total"))
    gate.check("chain_link_mismatches",
               metrics.get("chain_link_mismatches"), 0, "==",
               present("chain_link_mismatches") and
               val("chain_link_mismatches") == 0)
    gate.check("journal_failure_surfaced",
               metrics.get("journal_failure_surfaced"), 3, ">=",
               present("journal_failure_surfaced") and
               val("journal_failure_surfaced") >= 3)
    for key in ("kind_child_probes", "kind_wall_probes",
                "kind_bytes_probes", "kind_output_probes"):
        gate.check(key, metrics.get(key), args.min_kind_probes, ">=",
                   present(key) and val(key) >= args.min_kind_probes)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("journal_records", metrics.get("journal_records"), 1, ">=",
               present("journal_records") and val("journal_records") >= 1)
    gate.check("journal_file_records", metrics.get("journal_file_records"),
               metrics.get("journal_records"), "==",
               present("journal_file_records") and
               present("journal_records") and
               val("journal_file_records") == val("journal_records"))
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
    metrics = {
        "contract_cases_total": max(args.min_contract_cases, 40),
        "contract_cases_passed": max(args.min_contract_cases, 40),
        "contract_cases_pass_pct": 100.0,
        "over_budget_accept_count": 0,
        "partial_debit_on_refusal_count": 0,
        "sticky_violation_count": 0,
        "reset_recovery_count": 2,
        "determinism_diffs": 0,
        "chain_records_total": 4,
        "chain_records_with_digest": 4,
        "chain_link_mismatches": 0,
        "journal_failure_surfaced": 3,
        "kind_child_probes": max(args.min_kind_probes, 1),
        "kind_wall_probes": max(args.min_kind_probes, 1),
        "kind_bytes_probes": max(args.min_kind_probes, 1),
        "kind_output_probes": max(args.min_kind_probes, 1),
        "trace_records": 4,
        "trace_digest": 123456789,
        "journal_records": 3,
        "journal_file_records": 3,
        "finite": True,
    }
    return {
        "schema": SCHEMA,
        "config": {"seed": 42, "trace_capacity": 64},
        "metrics": metrics,
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)
        return doc

    mutate("over_budget_accept_count", 1, "over-budget accepted")
    mutate("partial_debit_on_refusal_count", 1, "partial debit")
    mutate("sticky_violation_count", 1, "sticky violation")
    mutate("sticky_exhaustion_until_reset", False, "failed sticky fixture")
    mutate("contract_cases_passed", args.min_contract_cases - 1, "contract failure")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("chain_records_with_digest", 0, "trace records missing digest")
    mutate("chain_link_mismatches", 1, "broken trace chain link")
    mutate("journal_failure_surfaced", 0, "silent journal failure")
    mutate("trace_chain_records_carry_digest", False,
           "failed chain digest fixture")
    mutate("journal_failure_not_silent", False,
           "failed journal failure fixture")
    mutate("kind_child_probes", 0, "missing child probe")
    mutate("kind_wall_probes", 0, "missing wall probe")
    mutate("kind_bytes_probes", 0, "missing bytes probe")
    mutate("kind_output_probes", 0, "missing output probe")
    mutate("reset_recovery_count", 0, "no reset recovery")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("journal_file_records", 2, "journal file mismatch")
    mutate("finite", False, "non-finite")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["over_budget_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-resource-quota self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-resource-quota self-test PASS: 22 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS non-token resource accounting quota gate")
    parser.add_argument("--binary", default="./test_wubu_os_resource_quota")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace-capacity", type=int, default=64)
    parser.add_argument("--min-contract-cases", type=int, default=30)
    parser.add_argument("--min-kind-probes", type=int, default=1)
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
        bin_args = ["--gate", "--seed", str(args.seed),
                    "--trace-capacity", str(args.trace_capacity)]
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
                gate.fail("no WUBU_OS_RESOURCE_QUOTA_GATE_JSON report emitted")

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
            "seed": args.seed,
            "trace_capacity": args.trace_capacity,
            "min_contract_cases": args.min_contract_cases,
            "min_kind_probes": args.min_kind_probes,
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
            print("gate-resource-quota ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-resource-quota PASS: cases=%s/%s over_budget_accept=%s "
              "partial_debits=%s sticky_violations=%s determinism_diffs=%s "
              "journal=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("over_budget_accept_count"),
                  metrics.get("partial_debit_on_refusal_count"),
                  metrics.get("sticky_violation_count"),
                  metrics.get("determinism_diffs"),
                  metrics.get("journal_records")))
        return 0
    for failure in gate.failures:
        print("gate-resource-quota FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
