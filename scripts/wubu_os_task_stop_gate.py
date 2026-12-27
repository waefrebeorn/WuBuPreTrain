#!/usr/bin/env python3
"""WuBuOS task-stop gate: stop bound to the real process identity.

Runs test_wubu_os_task_stop with --gate, parses its
WUBU_OS_TASK_STOP_GATE_JSON report and rejects any strict numeric violation:

  * surviving_process_after_stop_count <= --max-surviving-after-stop (0)
  * wrapper_only_stop_accept_count <= --max-wrapper-only-accepts (0)
  * pid_reuse_misbind_count <= --max-pid-reuse-misbinds (0)
  * contract_cases_passed_pct >= --min-contract-pct (100.0) with
    contract_cases_passed == contract_cases_total > 0
  * determinism_diffs <= --max-determinism-diffs (0)
  * at least --min-stop-cases real stop cases executed
  * every required metric present and finite; every fixture true
  * the emitted wizard-training trace JSONL is well formed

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

SCHEMA = "wubu.os_task_stop_gate/1"
RESULT_SCHEMA = "wubu.os_task_stop_gate_result/1"
MARKER = "WUBU_OS_TASK_STOP_GATE_JSON "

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
    "surviving_process_after_stop_count",
    "wrapper_only_stop_accept_count",
    "pid_reuse_misbind_count",
    "determinism_diffs",
    "stop_cases_executed",
    "tree_members_terminated",
    "pid_reuse_observed",
    "trace_digest",
    "finite",
)

REQUIRED_FIXTURES = (
    "config_validated",
    "identity_and_stale_rejected",
    "live_bound_process_ended",
    "reparented_tree_ended",
    "wrapper_only_stop_rejected",
    "pid_reuse_not_misbound",
    "unknown_task_rejected",
    "deterministic_trace",
    "trace_json_valid",
)

BOOL_METRICS = ("finite", "pid_reuse_observed")
TRACE_REQUIRED_KEYS = ("task_id", "outcome", "accepted", "trace_digest", "events")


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
                gate.fail("%s: expected bool, got %r" % (key, value))
            continue
        if key == "trace_digest":
            if not isinstance(value, str) or not value:
                gate.fail("trace_digest must be a non-empty string")
            continue
        if not _is_finite_number(value):
            gate.fail("metric %s is not a finite number: %r" % (key, value))

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture: %s" % key)
        elif fixtures[key] is not True:
            gate.fail("fixture %s failed" % key)

    if metrics.get("finite") is not True:
        gate.fail("report marked finite=false")

    def m(key, default=0.0):
        value = metrics.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        if not math.isfinite(float(value)):
            return default
        return value

    gate.check("surviving_process_after_stop_count",
               m("surviving_process_after_stop_count"),
               args.max_surviving_after_stop, "<=",
               m("surviving_process_after_stop_count") <= args.max_surviving_after_stop)
    gate.check("wrapper_only_stop_accept_count",
               m("wrapper_only_stop_accept_count"),
               args.max_wrapper_only_accepts, "<=",
               m("wrapper_only_stop_accept_count") <= args.max_wrapper_only_accepts)
    gate.check("pid_reuse_misbind_count", m("pid_reuse_misbind_count"),
               args.max_pid_reuse_misbinds, "<=",
               m("pid_reuse_misbind_count") <= args.max_pid_reuse_misbinds)
    gate.check("contract_cases_passed_pct", m("contract_cases_passed_pct"),
               args.min_contract_pct, ">=",
               m("contract_cases_passed_pct") >= args.min_contract_pct)
    gate.check("contract_cases_total", m("contract_cases_total"),
               args.min_contract_cases, ">=",
               m("contract_cases_total") >= args.min_contract_cases)
    gate.check("contract_cases_all_passed",
               m("contract_cases_passed"), m("contract_cases_total"), "==",
               m("contract_cases_passed") == m("contract_cases_total"))
    gate.check("determinism_diffs", m("determinism_diffs"),
               args.max_determinism_diffs, "<=",
               m("determinism_diffs") <= args.max_determinism_diffs)
    gate.check("stop_cases_executed", m("stop_cases_executed"),
               args.min_stop_cases, ">=",
               m("stop_cases_executed") >= args.min_stop_cases)
    if report.get("passed") is not True:
        gate.fail("C gate report marked passed=false")
    return gate


def validate_trace_file(path):
    gate = Gate()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
    except OSError as exc:
        gate.fail("cannot read trace file: %s" % exc)
        return gate
    if not lines:
        gate.fail("trace file is empty")
        return gate
    for idx, line in enumerate(lines):
        try:
            doc = _strict_loads(line)
        except ValueError as exc:
            gate.fail("trace line %d is not valid JSON: %s" % (idx, exc))
            continue
        if not isinstance(doc, dict):
            gate.fail("trace line %d is not a JSON object" % idx)
            continue
        for key in TRACE_REQUIRED_KEYS:
            if key not in doc:
                gate.fail("trace line %d missing %s" % (idx, key))
        if "events" in doc and not isinstance(doc["events"], list):
            gate.fail("trace line %d events is not a list" % idx)
        if "trace_digest" in doc and (
                not isinstance(doc["trace_digest"], str) or
                not doc["trace_digest"]):
            gate.fail("trace line %d has empty trace_digest" % idx)
    gate.check("trace_lines", len(lines), 1, ">=", len(lines) >= 1)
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
        "config": {
            "poll_ms": 5,
            "term_grace_ms": 200,
            "kill_grace_ms": 200,
            "max_surviving_after_stop": args.max_surviving_after_stop,
            "max_wrapper_only_accepts": args.max_wrapper_only_accepts,
            "max_pid_reuse_misbinds": args.max_pid_reuse_misbinds,
            "max_determinism_diffs": args.max_determinism_diffs,
            "min_contract_pct": args.min_contract_pct,
        },
        "metrics": {
            "contract_cases_total": max(args.min_contract_cases, 1),
            "contract_cases_passed": max(args.min_contract_cases, 1),
            "contract_cases_passed_pct": 100.0,
            "surviving_process_after_stop_count": 0,
            "wrapper_only_stop_accept_count": 0,
            "pid_reuse_misbind_count": 0,
            "determinism_diffs": 0,
            "stop_cases_executed": max(args.min_stop_cases, 1),
            "tree_members_terminated": 5,
            "pid_reuse_observed": False,
            "trace_digest": "0123456789abcdef",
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

    mutate("surviving_process_after_stop_count", 1, "surviving process")
    mutate("wrapper_only_stop_accept_count", 1, "wrapper-only stop accepted")
    mutate("pid_reuse_misbind_count", 1, "pid reuse misbind")
    mutate("contract_cases_passed_pct", 99.0, "contract pct below bar")
    mutate("contract_cases_passed", 0, "contract case failed")
    mutate("determinism_diffs", 1, "non-deterministic trace")
    mutate("stop_cases_executed", 0, "no stop cases executed")
    mutate("finite", False, "non-finite report")
    mutate("trace_digest", "", "empty trace digest")
    mutate("passed", False, "report marked failed")
    mutate("live_bound_process_ended", False, "failed fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["pid_reuse_misbind_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["surviving_process_after_stop_count"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as handle:
        handle.write(json.dumps({
            "task_id": 1, "outcome": "stopped", "accepted": True,
            "trace_digest": "abc", "events": [],
        }) + "\n")
        good_trace = handle.name
    try:
        if validate_trace_file(good_trace).failures:
            failures.append("good trace file was rejected")
        with open(good_trace, "w", encoding="utf-8") as handle:
            handle.write("{not-json}\n")
        if not validate_trace_file(good_trace).failures:
            failures.append("malformed trace not rejected")
        with open(good_trace, "w", encoding="utf-8") as handle:
            handle.write("")
        if not validate_trace_file(good_trace).failures:
            failures.append("empty trace not rejected")
    finally:
        os.unlink(good_trace)

    if failures:
        for failure in failures:
            print("task-stop gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("task-stop gate self-test PASS: 15 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBuOS task-stop process-identity gate")
    parser.add_argument("--binary", default="./test_wubu_os_task_stop")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-surviving-after-stop", type=int, default=0)
    parser.add_argument("--max-wrapper-only-accepts", type=int, default=0)
    parser.add_argument("--max-pid-reuse-misbinds", type=int, default=0)
    parser.add_argument("--min-contract-pct", type=float, default=100.0)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
    parser.add_argument("--min-stop-cases", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    report = None
    trace_path = None
    if not gate.failures:
        fd, trace_path = tempfile.mkstemp(prefix="wubu_task_stop_trace_",
                                          suffix=".jsonl")
        os.close(fd)
        bin_args = [
            "--gate",
            "--trace-out", trace_path,
            "--max-surviving-after-stop", str(args.max_surviving_after_stop),
            "--max-wrapper-only-accepts", str(args.max_wrapper_only_accepts),
            "--max-pid-reuse-misbinds", str(args.max_pid_reuse_misbinds),
            "--min-contract-pct", repr(args.min_contract_pct),
            "--max-determinism-diffs", str(args.max_determinism_diffs),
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
                gate.fail("no WUBU_OS_TASK_STOP_GATE_JSON report emitted")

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

    if trace_path is not None:
        trace_gate = validate_trace_file(trace_path)
        gate.checks.extend(trace_gate.checks)
        gate.failures.extend(trace_gate.failures)
        try:
            os.unlink(trace_path)
        except OSError:
            pass

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "max_surviving_after_stop": args.max_surviving_after_stop,
            "max_wrapper_only_accepts": args.max_wrapper_only_accepts,
            "max_pid_reuse_misbinds": args.max_pid_reuse_misbinds,
            "min_contract_pct": args.min_contract_pct,
            "min_contract_cases": args.min_contract_cases,
            "max_determinism_diffs": args.max_determinism_diffs,
            "min_stop_cases": args.min_stop_cases,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
