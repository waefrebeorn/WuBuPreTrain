#!/usr/bin/env python3
"""WuBu Gate AD: wubuos persistent agentic filesystem KV-cache & multi-turn tools.

Runs the C test binary (test_wubu_os_agent), parses its
WUBU_OS_AGENT_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * continuation-file round-trip across >= --min-resets context resets loses
    exactly 0 bytes (byte-exact SHA-256 equality)
  * long-context needle recall >= --min-recall at --needle-tokens
  * >= --min-turns multi-turn tool executions with schema failure rate 0.0%
    and zero unsafe expressions accepted (every planted unsafe rejected)
  * storage amplification <= --max-amplification x input tokens
  * crash recovery restores the committed prefix bit-exactly (0 lost committed
    bytes, 0 torn reads), and committed-record corruption is rejected
  * recorder-authored audit chain: allow/deny verdicts appended per turn,
    chain verified and head stable across recovery, and tampered, truncated,
    reordered, count-mismatched or in-workspace audit configs rejected
  * max_bn2 <= --bn2-max
  * every metric present and finite; planted fixtures all report success

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_agent_gate/1"
RESULT_SCHEMA = "wubu.os_agent_gate_result/1"
MARKER = "WUBU_OS_AGENT_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "context_resets",
    "continuation_bytes_lost",
    "continuation_sha_match",
    "needle_tokens",
    "needle_recall",
    "turns",
    "schema_failure_rate",
    "unsafe_planted",
    "unsafe_accepted",
    "tool_rejected",
    "input_tokens",
    "storage_bytes",
    "storage_amplification",
    "recovery_lost_committed_bytes",
    "recovery_torn_reads",
    "recovery_committed_replayed",
    "corruption_rejected",
    "audit_records",
    "audit_verdicts",
    "audit_recovery",
    "audit_head_stable",
    "audit_tamper_rejected",
    "audit_truncation_rejected",
    "audit_reorder_rejected",
    "audit_count_mismatch_rejected",
    "audit_path_guard_rejected",
    "audit_disabled_ok",
    "max_bn2",
    "finite",
)

REQUIRED_FIXTURES = (
    "continuation_roundtrip",
    "needle_recall",
    "multi_turn_tools",
    "unsafe_rejected",
    "storage_amplification",
    "crash_recovery",
    "corruption_rejected",
    "audit_verdicts",
    "audit_recovery",
    "audit_tamper_rejected",
    "audit_count_mismatch_rejected",
    "audit_path_guard",
    "audit_disabled",
    "planted_rejections",
    "schema_zero_failures",
)

BOOL_METRICS = (
    "continuation_sha_match",
    "corruption_rejected",
    "audit_verdicts",
    "audit_recovery",
    "audit_head_stable",
    "audit_tamper_rejected",
    "audit_truncation_rejected",
    "audit_reorder_rejected",
    "audit_count_mismatch_rejected",
    "audit_path_guard_rejected",
    "audit_disabled_ok",
    "finite",
)

AUDIT_HEAD_HEX_BYTES = 32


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
    """Validate a parsed C gate report against CLI thresholds.

    Returns a Gate with .checks and .failures populated.
    """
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

    audit_head = metrics.get("audit_head")
    if not isinstance(audit_head, str) or \
            len(audit_head) != AUDIT_HEAD_HEX_BYTES * 2:
        gate.fail("metric audit_head must be a %d-char hex string, got %r" %
                  (AUDIT_HEAD_HEX_BYTES * 2, audit_head))
    else:
        try:
            int(audit_head, 16)
        except ValueError:
            gate.fail("metric audit_head is not hex: %r" % (audit_head,))

    def val(key):
        try:
            return float(metrics.get(key))
        except (TypeError, ValueError):
            return float("nan")

    def present(key):
        return key in metrics and _is_finite_number(metrics.get(key))

    gate.check("context_resets", metrics.get("context_resets"), args.min_resets, ">=",
               present("context_resets") and val("context_resets") >= args.min_resets)
    gate.check("continuation_bytes_lost", metrics.get("continuation_bytes_lost"), 0, "==",
               present("continuation_bytes_lost") and
               val("continuation_bytes_lost") == 0)
    gate.check("continuation_sha_match", metrics.get("continuation_sha_match"), True, "==",
               metrics.get("continuation_sha_match") is True)
    gate.check("needle_tokens", metrics.get("needle_tokens"), args.needle_tokens, "==",
               present("needle_tokens") and
               int(val("needle_tokens")) == int(args.needle_tokens))
    gate.check("needle_recall", metrics.get("needle_recall"), args.min_recall, ">=",
               present("needle_recall") and val("needle_recall") >= args.min_recall)
    gate.check("turns", metrics.get("turns"), args.min_turns, ">=",
               present("turns") and val("turns") >= args.min_turns)
    gate.check("schema_failure_rate", metrics.get("schema_failure_rate"), 0.0, "==",
               present("schema_failure_rate") and val("schema_failure_rate") == 0.0)
    gate.check("unsafe_accepted", metrics.get("unsafe_accepted"), 0, "==",
               present("unsafe_accepted") and val("unsafe_accepted") == 0)
    gate.check("unsafe_planted", metrics.get("unsafe_planted"), 1, ">=",
               present("unsafe_planted") and val("unsafe_planted") >= 1)
    gate.check("tool_rejected_vs_planted", metrics.get("tool_rejected"),
               metrics.get("unsafe_planted"), ">=",
               present("tool_rejected") and present("unsafe_planted") and
               val("tool_rejected") >= val("unsafe_planted"))
    gate.check("storage_amplification", metrics.get("storage_amplification"),
               args.max_amplification, "<=",
               present("storage_amplification") and
               val("storage_amplification") <= args.max_amplification)
    gate.check("recovery_lost_committed_bytes",
               metrics.get("recovery_lost_committed_bytes"), 0, "==",
               present("recovery_lost_committed_bytes") and
               val("recovery_lost_committed_bytes") == 0)
    gate.check("recovery_torn_reads", metrics.get("recovery_torn_reads"), 0, "==",
               present("recovery_torn_reads") and val("recovery_torn_reads") == 0)
    gate.check("recovery_committed_replayed",
               metrics.get("recovery_committed_replayed"), 1, ">=",
               present("recovery_committed_replayed") and
               val("recovery_committed_replayed") >= 1)
    gate.check("corruption_rejected", metrics.get("corruption_rejected"), True, "==",
               metrics.get("corruption_rejected") is True)
    gate.check("audit_records", metrics.get("audit_records"), 1, ">=",
               present("audit_records") and val("audit_records") >= 1)
    for key in (
            "audit_verdicts",
            "audit_recovery",
            "audit_head_stable",
            "audit_tamper_rejected",
            "audit_truncation_rejected",
            "audit_reorder_rejected",
            "audit_count_mismatch_rejected",
            "audit_path_guard_rejected",
            "audit_disabled_ok"):
        gate.check(key, metrics.get(key), True, "==", metrics.get(key) is True)
    gate.check("audit_head", metrics.get("audit_head"),
               AUDIT_HEAD_HEX_BYTES * 2, "len==",
               isinstance(audit_head, str) and
               len(audit_head) == AUDIT_HEAD_HEX_BYTES * 2)
    gate.check("max_bn2", metrics.get("max_bn2"), args.bn2_max, "<=",
               present("max_bn2") and val("max_bn2") <= args.bn2_max)
    gate.check("finite", metrics.get("finite"), True, "==",
               metrics.get("finite") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("planted fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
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
    return {
        "schema": SCHEMA,
        "config": {
            "turns": args.min_turns,
            "resets": args.min_resets,
            "min_turns": args.min_turns,
            "min_resets": args.min_resets,
            "needle_tokens": args.needle_tokens,
            "min_recall": args.min_recall,
            "max_amplification": args.max_amplification,
            "bn2_max": args.bn2_max,
            "seed": args.seed,
        },
        "metrics": {
            "context_resets": args.min_resets,
            "continuation_bytes_lost": 0,
            "continuation_sha_match": True,
            "needle_tokens": args.needle_tokens,
            "needle_recall": max(args.min_recall, 0.95),
            "turns": args.min_turns,
            "schema_failure_rate": 0.0,
            "unsafe_planted": 10,
            "unsafe_accepted": 0,
            "tool_rejected": 10,
            "input_tokens": 102400,
            "storage_bytes": 20480,
            "storage_amplification": 0.2,
            "recovery_lost_committed_bytes": 0,
            "recovery_torn_reads": 0,
            "recovery_committed_replayed": 9,
            "corruption_rejected": True,
            "audit_records": 3,
            "audit_verdicts": True,
            "audit_recovery": True,
            "audit_head_stable": True,
            "audit_tamper_rejected": True,
            "audit_truncation_rejected": True,
            "audit_reorder_rejected": True,
            "audit_count_mismatch_rejected": True,
            "audit_path_guard_rejected": True,
            "audit_disabled_ok": True,
            "audit_head": "ab" * AUDIT_HEAD_HEX_BYTES,
            "max_bn2": min(args.bn2_max, 0.5),
            "finite": True,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    """Plant failing fixtures and verify the validator rejects each one."""
    failures = []
    planted = 0
    good = _good_report(args)
    g = validate_report(good, args)
    if g.failures:
        failures.append("good report unexpectedly failed: %s" % g.failures)

    def mutate(path, value, label):
        nonlocal planted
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
        else:
            planted += 1
        return doc

    mutate("continuation_bytes_lost", 1, "nonzero continuation loss")
    mutate("needle_recall", 0.0, "low needle recall")
    mutate("turns", 1, "too few turns")
    mutate("schema_failure_rate", 0.01, "schema failure rate")
    mutate("unsafe_accepted", 1, "unsafe expression accepted")
    mutate("tool_rejected", 0, "unsafe expressions not rejected")
    mutate("storage_amplification", args.max_amplification * 1.5, "storage amplification")
    mutate("recovery_lost_committed_bytes", 1, "lost committed bytes")
    mutate("recovery_torn_reads", 1, "torn read")
    mutate("corruption_rejected", False, "corruption tolerated")
    mutate("max_bn2", args.bn2_max + 0.1, "bn2 above gate")
    mutate("continuation_sha_match", False, "sha mismatch")
    mutate("audit_records", 0, "no audit records")
    mutate("audit_verdicts", False, "audit verdicts not recorded")
    mutate("audit_recovery", False, "audit recovery not verified")
    mutate("audit_head_stable", False, "audit head not stable")
    mutate("audit_tamper_rejected", False, "tampered audit tail accepted")
    mutate("audit_truncation_rejected", False, "truncated audit accepted")
    mutate("audit_reorder_rejected", False, "reordered audit accepted")
    mutate("audit_count_mismatch_rejected", False, "audit count mismatch tolerated")
    mutate("audit_path_guard_rejected", False, "audit log inside workspace accepted")
    mutate("audit_disabled_ok", False, "audit-disabled behavior drifted")
    mutate("audit_head", "", "empty audit head")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["needle_recall"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    else:
        planted += 1
    doc = json.loads(json.dumps(good))
    doc["metrics"]["needle_recall"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")
    else:
        planted += 1
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["crash_recovery"] = False
    if not validate_report(doc, args).failures:
        failures.append("failed fixture not rejected")
    else:
        planted += 1
    doc = json.loads(json.dumps(good))
    doc["fixtures"]["audit_tamper_rejected"] = False
    if not validate_report(doc, args).failures:
        failures.append("tampered audit fixture not rejected")
    else:
        planted += 1

    if failures:
        for failure in failures:
            print("gate-ad self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-ad self-test PASS: %d planted failures rejected" % planted)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate AD wubuos agentic gate")
    parser.add_argument("--binary", default="./test_wubu_os_agent")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--min-resets", type=int, default=3)
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument("--needle-tokens", type=int, default=1048576)
    parser.add_argument("--min-turns", type=int, default=50)
    parser.add_argument("--max-amplification", type=float, default=1.1)
    parser.add_argument("--bn2-max", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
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
        bin_args = [
            "--gate",
            "--turns", str(args.min_turns),
            "--resets", str(args.min_resets),
            "--min-turns", str(args.min_turns),
            "--min-resets", str(args.min_resets),
            "--needle-tokens", str(args.needle_tokens),
            "--min-recall", repr(args.min_recall),
            "--max-amplification", repr(args.max_amplification),
            "--bn2-max", repr(args.bn2_max),
            "--seed", str(args.seed),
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
                gate.fail("no WUBU_OS_AGENT_GATE_JSON report emitted")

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
        for check in validated.checks:
            if not check["passed"] and not any(
                    check["name"] in failure for failure in gate.failures):
                gate.failures.append("%s: value=%s op=%s threshold=%s" %
                                     (check["name"], check["value"],
                                      check["op"], check["threshold"]))
        if report.get("passed") is not True:
            gate.fail("C gate report marked passed=false")

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_resets": args.min_resets,
            "min_recall": args.min_recall,
            "needle_tokens": args.needle_tokens,
            "min_turns": args.min_turns,
            "max_amplification": args.max_amplification,
            "bn2_max": args.bn2_max,
            "seed": args.seed,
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
            print("gate-ad ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-ad PASS: resets=%s lost=%s recall=%.4f turns=%s "
              "schema_fail=%.4f unsafe_accepted=%s amp=%.4f "
              "audit_records=%s audit_head=%s bn2=%.4f" % (
                  metrics.get("context_resets"),
                  metrics.get("continuation_bytes_lost"),
                  float(metrics.get("needle_recall", float("nan"))),
                  metrics.get("turns"),
                  float(metrics.get("schema_failure_rate", float("nan"))),
                  metrics.get("unsafe_accepted"),
                  float(metrics.get("storage_amplification", float("nan"))),
                  metrics.get("audit_records"),
                  metrics.get("audit_head"),
                  float(metrics.get("max_bn2", float("nan")))))
        return 0
    for failure in gate.failures:
        print("gate-ad FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
