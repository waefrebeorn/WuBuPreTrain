#!/usr/bin/env python3
"""WuBu Gate: wubuos fail-closed core-dump suppression for agent children.

Runs the C contract suite (test_wubu_os_core_dump), parses its
WUBU_OS_CORE_DUMP_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * dump_enabled_accept_count == 0 (no launch that leaves dumps enabled works)
  * dump_artifact_accept_count == 0 (no dump artifact is ever accepted)
  * crashing_children_with_core == 0 (no crashing child left a core)
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0 and every required metric present and finite
  * every planted fixture exercised and satisfied

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_core_dump_gate/1"
RESULT_SCHEMA = "wubu.os_core_dump_gate_result/1"
MARKER = "WUBU_OS_CORE_DUMP_GATE_JSON "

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
    "launch_attempts",
    "launch_accepted",
    "launch_rejected",
    "dump_enabled_attempts",
    "dump_enabled_rejected",
    "dump_enabled_accept_count",
    "pipe_handler_rejected",
    "child_apply_attempts",
    "child_apply_failures",
    "artifact_checks",
    "artifact_rejections",
    "artifact_probes",
    "dump_artifact_accept_count",
    "crashing_children",
    "crashing_children_with_core",
    "determinism_diffs",
    "ndjson_lines",
    "trace_digest",
    "finite",
)

REQUIRED_FIXTURES = (
    "default_cfg_valid",
    "launch_accepts_disabled_policy",
    "launch_rejects_dump_enabled_policy",
    "launch_rejects_pipe_handler",
    "child_apply_sets_zero_limits",
    "child_cannot_reenable_dumps",
    "crashing_child_writes_no_core",
    "artifact_after_launch_rejected",
    "preexisting_artifact_not_flagged",
    "unrelated_file_ignored",
    "child_cwd_artifact_rejected",
    "trace_ordered",
    "trace_deterministic",
    "trace_ring_bounded",
    "ndjson_trace_written",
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
    gate.check("dump_enabled_accept_count",
               metrics.get("dump_enabled_accept_count"), 0, "==",
               present("dump_enabled_accept_count") and
               val("dump_enabled_accept_count") == 0)
    gate.check("dump_enabled_attempts", metrics.get("dump_enabled_attempts"),
               args.min_dump_enabled_attempts, ">=",
               present("dump_enabled_attempts") and
               val("dump_enabled_attempts") >= args.min_dump_enabled_attempts)
    gate.check("dump_enabled_rejected", metrics.get("dump_enabled_rejected"),
               metrics.get("dump_enabled_attempts"), "==",
               present("dump_enabled_rejected") and
               present("dump_enabled_attempts") and
               val("dump_enabled_rejected") == val("dump_enabled_attempts"))
    gate.check("dump_artifact_accept_count",
               metrics.get("dump_artifact_accept_count"), 0, "==",
               present("dump_artifact_accept_count") and
               val("dump_artifact_accept_count") == 0)
    gate.check("artifact_probes", metrics.get("artifact_probes"),
               args.min_artifact_probes, ">=",
               present("artifact_probes") and
               val("artifact_probes") >= args.min_artifact_probes)
    gate.check("artifact_rejections", metrics.get("artifact_rejections"),
               metrics.get("artifact_probes"), ">=",
               present("artifact_rejections") and
               present("artifact_probes") and
               val("artifact_rejections") >= val("artifact_probes"))
    gate.check("crashing_children", metrics.get("crashing_children"),
               args.min_crashing_children, ">=",
               present("crashing_children") and
               val("crashing_children") >= args.min_crashing_children)
    gate.check("crashing_children_with_core",
               metrics.get("crashing_children_with_core"), 0, "==",
               present("crashing_children_with_core") and
               val("crashing_children_with_core") == 0)
    gate.check("launch_attempts", metrics.get("launch_attempts"),
               args.min_launch_attempts, ">=",
               present("launch_attempts") and
               val("launch_attempts") >= args.min_launch_attempts)
    gate.check("launch_accepted", metrics.get("launch_accepted"), 1, ">=",
               present("launch_accepted") and val("launch_accepted") >= 1)
    gate.check("launch_rejected", metrics.get("launch_rejected"), 1, ">=",
               present("launch_rejected") and val("launch_rejected") >= 1)
    gate.check("pipe_handler_rejected", metrics.get("pipe_handler_rejected"),
               1, ">=",
               present("pipe_handler_rejected") and
               val("pipe_handler_rejected") >= 1)
    gate.check("child_apply_failures", metrics.get("child_apply_failures"),
               0, "==",
               present("child_apply_failures") and
               val("child_apply_failures") == 0)
    gate.check("ndjson_lines", metrics.get("ndjson_lines"), 1, ">=",
               present("ndjson_lines") and val("ndjson_lines") >= 1)
    gate.check("trace_digest", metrics.get("trace_digest"), 0, "!=",
               present("trace_digest") and val("trace_digest") != 0.0)
    gate.check("determinism_diffs", metrics.get("determinism_diffs"), 0, "==",
               present("determinism_diffs") and
               val("determinism_diffs") == 0)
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
        "config": {"seed": 42},
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 30),
            "contract_cases_passed": max(args.min_contract_cases, 30),
            "contract_cases_pass_pct": 100.0,
            "launch_attempts": max(args.min_launch_attempts, 6),
            "launch_accepted": 2,
            "launch_rejected": 4,
            "dump_enabled_attempts": max(args.min_dump_enabled_attempts, 4),
            "dump_enabled_rejected": max(args.min_dump_enabled_attempts, 4),
            "dump_enabled_accept_count": 0,
            "pipe_handler_rejected": 1,
            "child_apply_attempts": 4,
            "child_apply_failures": 0,
            "artifact_checks": 4,
            "artifact_rejections": 1,
            "artifact_probes": max(args.min_artifact_probes, 1),
            "dump_artifact_accept_count": 0,
            "crashing_children": max(args.min_crashing_children, 1),
            "crashing_children_with_core": 0,
            "determinism_diffs": 0,
            "ndjson_lines": 4,
            "trace_digest": 5970528324747047388,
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

    def mutate(path, value, label, fixtures=False):
        doc = json.loads(json.dumps(good))
        if fixtures:
            doc["fixtures"][path] = value
        else:
            doc["metrics"][path] = value
        result = validate_report(doc, args)
        if not result.failures:
            failures.append("planted failure not rejected: %s" % label)
        return doc

    mutate("dump_enabled_accept_count", 1, "dump-enabled launch accepted")
    mutate("dump_enabled_attempts", 0, "no dump-enabled launch probes")
    mutate("dump_enabled_rejected", 1, "dump-enabled launch not rejected")
    mutate("dump_artifact_accept_count", 1, "dump artifact accepted")
    mutate("artifact_probes", 0, "no dump artifact probes")
    mutate("artifact_rejections", 0, "no dump artifact rejected")
    mutate("crashing_children_with_core", 1, "crashing child wrote a core")
    mutate("crashing_children", 0, "no crashing child exercised")
    mutate("contract_cases_passed", args.min_contract_cases - 1,
           "contract case failed")
    mutate("contract_cases_pass_pct", 99.0, "pass pct below 100")
    mutate("determinism_diffs", 1, "nondeterministic trace")
    mutate("trace_digest", 0, "zero trace digest")
    mutate("finite", False, "non-finite")
    mutate("crashing_child_writes_no_core", False,
           "failed crashing-child fixture", fixtures=True)

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["dump_enabled_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["contract_cases_pass_pct"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["artifact_after_launch_rejected"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")

    if failures:
        for failure in failures:
            print("gate-core-dump self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-core-dump self-test PASS: 17 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS fail-closed core-dump suppression gate")
    parser.add_argument("--binary", default="./test_wubu_os_core_dump")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--min-contract-cases", type=int, default=30)
    parser.add_argument("--min-launch-attempts", type=int, default=6)
    parser.add_argument("--min-dump-enabled-attempts", type=int, default=4)
    parser.add_argument("--min-artifact-probes", type=int, default=1)
    parser.add_argument("--min-crashing-children", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" %
                  binary)

    report = None
    if not gate.failures:
        bin_args = ["--gate"]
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
                gate.fail("no WUBU_OS_CORE_DUMP_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" %
                      (report.get("schema"),))
        metrics = report.get("metrics") if isinstance(
            report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(
            report.get("fixtures"), dict) else {}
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
            "min_launch_attempts": args.min_launch_attempts,
            "min_dump_enabled_attempts": args.min_dump_enabled_attempts,
            "min_artifact_probes": args.min_artifact_probes,
            "min_crashing_children": args.min_crashing_children,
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
        except OSError:
            pass
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")

    print(json.dumps({"passed": passed, "failures": gate.failures,
                      "metrics": metrics}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
