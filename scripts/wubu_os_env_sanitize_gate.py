#!/usr/bin/env python3
"""WuBu Gate: wubuos child environment sanitization.

Runs the C contract suite (test_wubu_os_env_sanitize), parses its
WUBU_OS_ENV_SANITIZE_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * inherited_secret_accept_count == 0
  * loader_variable_accept_count == 0
  * non_allowlisted_accept_count == 0
  * fail_closed_accepted == 0
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0, trace digest non-zero, journal matches trace
  * every required fixture exercised and every metric present and finite

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_env_sanitize_gate/1"
RESULT_SCHEMA = "wubu.os_env_sanitize_gate_result/1"
MARKER = "WUBU_OS_ENV_SANITIZE_GATE_JSON "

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
    "inherited_secret_attempts",
    "inherited_secret_accept_count",
    "loader_variable_attempts",
    "loader_variable_accept_count",
    "non_allowlisted_attempts",
    "non_allowlisted_accept_count",
    "fail_closed_attempts",
    "fail_closed_accepted",
    "trace_records",
    "trace_digest",
    "determinism_diffs",
    "journal_records",
    "journal_file_records",
    "finite",
)

REQUIRED_FIXTURES = (
    "default_cfg_valid",
    "allowlist_validate_ok",
    "forbidden_allowlist_rejected",
    "duplicate_allowlist_rejected",
    "wildcard_allowlist_rejected",
    "allowlisted_inherited_copied",
    "inherited_secret_dropped",
    "loader_variable_dropped",
    "non_allowlisted_dropped",
    "override_emitted",
    "required_missing_fails_closed",
    "duplicate_inherited_deduped",
    "invalid_entry_dropped",
    "bounds_enforced",
    "real_environ_sanitized",
    "real_exec_env_clean",
    "exec_helper_env_clean",
    "verify_rejects_forbidden",
    "verify_rejects_non_allowlisted",
    "verify_rejects_duplicate",
    "verify_rejects_missing_required",
    "tampered_allowlist_fails_closed",
    "execve_error_preserves_errno",
    "deterministic_trace",
    "trace_omits_values",
    "trace_ring_bounded",
    "journal_records_trace",
    "case_insensitive_allowlist",
    "empty_allowlist_empty_env",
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
    gate.check("inherited_secret_accept_count",
               metrics.get("inherited_secret_accept_count"), 0, "==",
               present("inherited_secret_accept_count") and
               val("inherited_secret_accept_count") == 0)
    gate.check("inherited_secret_attempts",
               metrics.get("inherited_secret_attempts"),
               args.min_secret_attempts, ">=",
               present("inherited_secret_attempts") and
               val("inherited_secret_attempts") >= args.min_secret_attempts)
    gate.check("loader_variable_accept_count",
               metrics.get("loader_variable_accept_count"), 0, "==",
               present("loader_variable_accept_count") and
               val("loader_variable_accept_count") == 0)
    gate.check("loader_variable_attempts",
               metrics.get("loader_variable_attempts"),
               args.min_loader_attempts, ">=",
               present("loader_variable_attempts") and
               val("loader_variable_attempts") >= args.min_loader_attempts)
    gate.check("non_allowlisted_accept_count",
               metrics.get("non_allowlisted_accept_count"), 0, "==",
               present("non_allowlisted_accept_count") and
               val("non_allowlisted_accept_count") == 0)
    gate.check("non_allowlisted_attempts",
               metrics.get("non_allowlisted_attempts"),
               args.min_non_allowlisted_attempts, ">=",
               present("non_allowlisted_attempts") and
               val("non_allowlisted_attempts") >=
               args.min_non_allowlisted_attempts)
    gate.check("fail_closed_accepted", metrics.get("fail_closed_accepted"), 0,
               "==",
               present("fail_closed_accepted") and
               val("fail_closed_accepted") == 0)
    gate.check("fail_closed_attempts", metrics.get("fail_closed_attempts"),
               args.min_fail_closed_attempts, ">=",
               present("fail_closed_attempts") and
               val("fail_closed_attempts") >= args.min_fail_closed_attempts)
    gate.check("trace_records", metrics.get("trace_records"), 1, ">=",
               present("trace_records") and val("trace_records") >= 1)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0)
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
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "config": {"allowlist_entries": 6},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 60),
            "contract_cases_passed": max(args.min_contract_cases, 60),
            "contract_cases_pass_pct": 100.0,
            "inherited_secret_attempts": max(args.min_secret_attempts, 26),
            "inherited_secret_accept_count": 0,
            "loader_variable_attempts": max(args.min_loader_attempts, 41),
            "loader_variable_accept_count": 0,
            "non_allowlisted_attempts":
                max(args.min_non_allowlisted_attempts, 13),
            "non_allowlisted_accept_count": 0,
            "fail_closed_attempts": max(args.min_fail_closed_attempts, 5),
            "fail_closed_accepted": 0,
            "trace_records": 20,
            "trace_digest": 1916936367252706899,
            "determinism_diffs": 0,
            "journal_records": 20,
            "journal_file_records": 20,
            "finite": True,
        },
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

    mutate("inherited_secret_accept_count", 1, "inherited secret accepted")
    mutate("inherited_secret_attempts", 0, "no secret probes")
    mutate("loader_variable_accept_count", 1, "loader variable accepted")
    mutate("loader_variable_attempts", 0, "no loader probes")
    mutate("non_allowlisted_accept_count", 1, "non-allowlisted accepted")
    mutate("non_allowlisted_attempts", 0, "no non-allowlist probes")
    mutate("fail_closed_accepted", 1, "fail-closed accepted")
    mutate("fail_closed_attempts", 0, "no fail-closed probes")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("journal_file_records", 19, "journal file mismatch")
    mutate("finite", False, "non-finite")
    mutate("inherited_secret_dropped", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["loader_variable_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["real_exec_env_clean"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-env-sanitize self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-env-sanitize self-test PASS: 18 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS child environment sanitization gate")
    parser.add_argument("--binary", default="./test_wubu_os_env_sanitize")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=60)
    parser.add_argument("--min-secret-attempts", type=int, default=8)
    parser.add_argument("--min-loader-attempts", type=int, default=8)
    parser.add_argument("--min-non-allowlisted-attempts", type=int, default=4)
    parser.add_argument("--min-fail-closed-attempts", type=int, default=4)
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
                gate.fail("no WUBU_OS_ENV_SANITIZE_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" % (report.get("schema"),))
        metrics = report.get("metrics") if isinstance(report.get("metrics"),
                                                      dict) else {}
        fixtures = report.get("fixtures") if isinstance(report.get("fixtures"),
                                                         dict) else {}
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
            "min_contract_cases": args.min_contract_cases,
            "min_secret_attempts": args.min_secret_attempts,
            "min_loader_attempts": args.min_loader_attempts,
            "min_non_allowlisted_attempts":
                args.min_non_allowlisted_attempts,
            "min_fail_closed_attempts": args.min_fail_closed_attempts,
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
            print("gate-env-sanitize ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-env-sanitize PASS: cases=%s/%s secret_accept=%s "
              "loader_accept=%s non_allowlist_accept=%s fail_closed_accepted=%s "
              "determinism_diffs=%s journal=%s" % (
                  metrics.get("contract_cases_passed"),
                  metrics.get("contract_cases_total"),
                  metrics.get("inherited_secret_accept_count"),
                  metrics.get("loader_variable_accept_count"),
                  metrics.get("non_allowlisted_accept_count"),
                  metrics.get("fail_closed_accepted"),
                  metrics.get("determinism_diffs"),
                  metrics.get("journal_records")))
        return 0
    for failure in gate.failures:
        print("gate-env-sanitize FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
