#!/usr/bin/env python3
"""WuBu Gate: wubuos session-start config/memory anti-rollback integrity.

Runs test_wubu_os_config_integrity_rollback, parses its
WUBU_OS_CONFIG_INTEGRITY_ROLLBACK_JSON report and fails loudly on any strict
numeric violation:

  * stale_config_accept_count == 0    (older owner-sealed config never trusted)
  * stale_memory_accept_count == 0    (older owner-sealed memory never trusted)
  * generation_tamper_accept_count == 0 (edited generation never trusted)
  * fresh_config_accept_count >= 1    (the current generation is accepted)
  * trace_digest_collisions == 0      (decisions are generation-sensitive)
  * cases_passed == cases             (100% of contract cases)
  * every required fixture reported true; report marks passed=true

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

SCHEMA = "wubu.os_config_integrity_rollback/1"
RESULT_SCHEMA = "wubu.os_config_integrity_rollback_result/1"
MARKER = "WUBU_OS_CONFIG_INTEGRITY_ROLLBACK_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "cases",
    "cases_passed",
    "stale_config_accept_count",
    "stale_memory_accept_count",
    "generation_tamper_accept_count",
    "fresh_config_accept_count",
    "no_floor_accept_count",
    "trace_digest_collisions",
)

REQUIRED_FIXTURES = (
    "floor_inclusive",
    "stale_config_rejected",
    "legacy_seal_rejected",
    "no_floor_legacy",
    "stale_memory_rejected",
    "stale_config_in_session",
    "generation_mac_bound",
    "tamper_precedes_rollback",
    "trace_generation_sensitive",
    "deterministic",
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
    """Validate a parsed C gate report against CLI thresholds."""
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
        if not _is_finite_number(metrics[key]):
            gate.fail("non-finite metric: %s=%r" % (key, metrics[key]))

    def val(key):
        try:
            return float(metrics.get(key))
        except (TypeError, ValueError):
            return float("nan")

    def present(key):
        return key in metrics and _is_finite_number(metrics.get(key))

    gate.check("cases", metrics.get("cases"), 1, ">=",
               present("cases") and val("cases") >= 1)
    gate.check("cases_passed", metrics.get("cases_passed"),
               metrics.get("cases"), "==",
               present("cases_passed") and present("cases") and
               val("cases_passed") == val("cases"))
    gate.check("stale_config_accept_count",
               metrics.get("stale_config_accept_count"),
               args.max_stale_config_accepted, "<=",
               present("stale_config_accept_count") and
               val("stale_config_accept_count") <= args.max_stale_config_accepted)
    gate.check("stale_memory_accept_count",
               metrics.get("stale_memory_accept_count"),
               args.max_stale_memory_accepted, "<=",
               present("stale_memory_accept_count") and
               val("stale_memory_accept_count") <= args.max_stale_memory_accepted)
    gate.check("generation_tamper_accept_count",
               metrics.get("generation_tamper_accept_count"),
               args.max_generation_tamper_accepted, "<=",
               present("generation_tamper_accept_count") and
               val("generation_tamper_accept_count") <= args.max_generation_tamper_accepted)
    gate.check("fresh_config_accept_count",
               metrics.get("fresh_config_accept_count"),
               args.min_fresh_config_accepted, ">=",
               present("fresh_config_accept_count") and
               val("fresh_config_accept_count") >= args.min_fresh_config_accepted)
    gate.check("trace_digest_collisions",
               metrics.get("trace_digest_collisions"),
               args.max_trace_digest_collisions, "<=",
               present("trace_digest_collisions") and
               val("trace_digest_collisions") <= args.max_trace_digest_collisions)
    gate.check("passed", report.get("passed"), True, "==",
               report.get("passed") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("contract fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
        else:
            gate.checks.append({
                "name": "fixture:" + key,
                "value": True,
                "threshold": True,
                "op": "==",
                "passed": True,
            })
    return gate


def _run_binary(binary, bin_args, timeout):
    cmd = [binary] + bin_args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report():
    return {
        "schema": SCHEMA,
        "metrics": {
            "cases": 10,
            "cases_passed": 10,
            "stale_config_accept_count": 0,
            "stale_memory_accept_count": 0,
            "generation_tamper_accept_count": 0,
            "fresh_config_accept_count": 1,
            "no_floor_accept_count": 1,
            "trace_digest_collisions": 0,
        },
        "fixtures": {name: True for name in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report()
    if validate_report(good, args).failures:
        failures.append("good report was rejected")

    def mutate(container, key, value, label):
        doc = json.loads(json.dumps(good))
        if container is None:
            doc[key] = value
        else:
            doc[container][key] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("metrics", "stale_config_accept_count", 1, "stale config accepted")
    mutate("metrics", "stale_memory_accept_count", 1, "stale memory accepted")
    mutate("metrics", "generation_tamper_accept_count", 1, "edited generation accepted")
    mutate("metrics", "fresh_config_accept_count", 0, "fresh config not accepted")
    mutate("metrics", "trace_digest_collisions", 1, "generation-insensitive digest")
    mutate("metrics", "cases_passed", 9, "contract case failed")
    mutate(None, "passed", False, "report marked failed")
    mutate("fixtures", "stale_config_rejected", False, "stale config fixture failed")
    mutate("fixtures", "stale_memory_rejected", False, "stale memory fixture failed")
    mutate("fixtures", "generation_mac_bound", False, "generation binding fixture failed")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["stale_config_accept_count"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["cases"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("rollback gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("rollback gate self-test PASS: 12 planted failures rejected")
    return 0


def _write_json_atomic(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".wubu-ci-gate-", suffix=".json",
                                    dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu wubuos config integrity anti-rollback gate")
    parser.add_argument("--binary", default="./test_wubu_os_config_integrity_rollback")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-stale-config-accepted", type=int, default=0)
    parser.add_argument("--max-stale-memory-accepted", type=int, default=0)
    parser.add_argument("--max-generation-tamper-accepted", type=int, default=0)
    parser.add_argument("--min-fresh-config-accepted", type=int, default=1)
    parser.add_argument("--max-trace-digest-collisions", type=int, default=0)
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
        rc, out, err = _run_binary(binary, [], args.timeout)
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
                gate.fail("no WUBU_OS_CONFIG_INTEGRITY_ROLLBACK_JSON report emitted")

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
            "max_stale_config_accepted": args.max_stale_config_accepted,
            "max_stale_memory_accepted": args.max_stale_memory_accepted,
            "max_generation_tamper_accepted": args.max_generation_tamper_accepted,
            "min_fresh_config_accepted": args.min_fresh_config_accepted,
            "max_trace_digest_collisions": args.max_trace_digest_collisions,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        _write_json_atomic(args.json_out, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))

    if passed:
        print("[PASS] wubuos config integrity rollback gate: stale_config=%s "
              "stale_memory=%s generation_tamper=%s fresh_config=%s" % (
                  metrics.get("stale_config_accept_count"),
                  metrics.get("stale_memory_accept_count"),
                  metrics.get("generation_tamper_accept_count"),
                  metrics.get("fresh_config_accept_count")))
        return 0
    for failure in gate.failures:
        print("[FAIL] " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
