#!/usr/bin/env python3
"""Gate: verified wizard-trace export from live wubuos agent turns.

Two layers are checked and both fail closed:

  1. `test_wubu_os_agent_trace --gate` reports a JSON summary of the C-level
     round trip (journal -> trace -> ingest), determinism, tamper/truncation
     rejection, legacy 24-byte journal replay, and bounded escaping.
  2. The live `wubuos` CLI is exercised end to end: `--agent-turn EXPR
     --agent-trace-out PATH` must write a trace that
     `--wizard-trace-ingest` accepts with zero rejections, a missing trace
     must not produce a corpus, and an unwritable path must fail closed.

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_agent_trace_gate/1"
RESULT_SCHEMA = "wubu.os_agent_trace_gate_result/1"
MARKER = "WUBU_OS_AGENT_TRACE_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "records",
    "accepted",
    "rejected",
    "allow_records",
    "deny_records",
    "chain_head",
    "corpus_sha256",
)

REQUIRED_FIXTURES = (
    "deterministic_export",
    "file_deterministic",
    "tamper_rejected",
    "truncate_rejected",
    "clean_drop_rejected",
    "absent_chain_rejected",
    "old_journal_replay_ok",
    "old_journal_reset_ok",
    "old_journal_no_trace",
    "new_journal_recover_ok",
    "new_journal_reset_ok",
    "deny_outcome_ok",
    "empty_turn_bounded",
    "overlong_bounded",
    "config_validation_ok",
)

HEX_FIELDS = ("chain_head", "corpus_sha256")


def _is_hex(value, length):
    if not isinstance(value, str) or len(value) != length:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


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


def _parse_marker(text, marker):
    for line in text.splitlines():
        idx = line.find(marker)
        if idx < 0:
            continue
        payload = line[idx + len(marker):].strip()
        try:
            return json.loads(payload)
        except ValueError:
            continue
    return None


def _parse_last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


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
        elif key in HEX_FIELDS:
            if not _is_hex(metrics[key], 64):
                gate.fail("metric %s must be 64 lowercase hex chars: %r" %
                          (key, metrics[key]))
        elif isinstance(metrics[key], bool) or not isinstance(metrics[key], int):
            gate.fail("metric %s must be an integer: %r" % (key, metrics[key]))

    def val(key):
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    gate.check("accepted", metrics.get("accepted"), args.min_records, ">=",
               val("accepted") is not None and val("accepted") >= args.min_records)
    gate.check("rejected", metrics.get("rejected"), 0, "==",
               val("rejected") == 0)
    gate.check("records", metrics.get("records"), val("accepted"), "==",
               val("records") is not None and val("records") == val("accepted"))
    gate.check("allow_records", metrics.get("allow_records"), 1, ">=",
               val("allow_records") is not None and val("allow_records") >= 1)
    gate.check("deny_records", metrics.get("deny_records"), 1, ">=",
               val("deny_records") is not None and val("deny_records") >= 1)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
        else:
            gate.checks.append({
                "name": "fixture:" + key,
                "value": True,
                "threshold": True,
                "op": "==",
                "passed": True,
            })
    if report.get("passed") is not True:
        gate.fail("C gate report marked passed=false")
    return gate


def _run(cmd, timeout):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def run_cli_checks(cli, args):
    gate = Gate()
    if not os.path.isfile(cli) or not os.access(cli, os.X_OK):
        gate.fail("wubuos CLI missing or not executable: %s" % cli)
        return gate

    with tempfile.TemporaryDirectory(prefix="wubuos_agent_trace_gate_") as tmp:
        trace_ok = os.path.join(tmp, "agent_trace.jsonl")
        corpus_ok = os.path.join(tmp, "agent_corpus.txt")
        trace_deny = os.path.join(tmp, "agent_trace_deny.jsonl")
        corpus_deny = os.path.join(tmp, "agent_corpus_deny.txt")
        corpus_missing = os.path.join(tmp, "missing_corpus.txt")
        trace_bad_path = os.path.join(tmp, "missing_dir", "trace.jsonl")

        # 1. Valid agent turn writes a trace.
        rc, out, err = _run([
            cli, "--agent-turn", "2+3*4",
            "--agent-trace-out", trace_ok,
            "--agent-trace-owner", "wubuos-cli",
            "--agent-trace-task", "agent-turn",
        ], args.timeout)
        hit = _sanitizer_hit(out + "\n" + err)
        if hit:
            gate.fail("sanitizer finding (%s) in agent-turn" % hit)
        turn_report = _parse_last_json(out) if rc is not None else None
        trace_exists = os.path.isfile(trace_ok) and os.path.getsize(trace_ok) > 0
        gate.check("cli_agent_turn_rc", rc, 0, "==", rc == 0)
        gate.check("cli_trace_written", trace_exists, True, "==", trace_exists)
        gate.check("cli_trace_written_flag",
                   (turn_report or {}).get("trace_written"),
                   True, "==", isinstance(turn_report, dict) and
                   turn_report.get("trace_written") is True)
        trace_head = (turn_report or {}).get("trace_head", "")

        # 2. Ingest the trace and confirm zero rejections + matching head.
        if trace_exists:
            rc2, out2, err2 = _run([
                cli, "--wizard-trace-ingest", trace_ok,
                "--wizard-trace-out", corpus_ok,
                "--wizard-trace-owner", "wubuos-cli",
                "--wizard-trace-task", "agent-turn",
            ], args.timeout)
            contam = _sanitizer_hit(out2 + "\n" + err2)
            if contam:
                gate.fail("sanitizer finding (%s) in ingest" % contam)
            ingest = _parse_last_json(out2) if rc2 is not None else None
            corpus_written = os.path.isfile(corpus_ok) and \
                os.path.getsize(corpus_ok) > 0
            gate.check("cli_ingest_rc", rc2, 0, "==", rc2 == 0)
            gate.check("cli_ingest_ok",
                       isinstance(ingest, dict) and ingest.get("ok") is True,
                       True, "==", isinstance(ingest, dict) and
                       ingest.get("ok") is True)
            gate.check("cli_ingest_rejected",
                       (ingest or {}).get("rejected"), 0, "==",
                       isinstance(ingest, dict) and
                       ingest.get("rejected") == 0)
            gate.check("cli_ingest_accepted",
                       (ingest or {}).get("accepted"), 1, ">=",
                       isinstance(ingest, dict) and
                       isinstance(ingest.get("accepted"), int) and
                       ingest.get("accepted") >= 1)
            gate.check("cli_corpus_written", corpus_written, True, "==",
                       corpus_written)
            gate.check("cli_chain_head_match",
                       (ingest or {}).get("chain_head"), trace_head, "==",
                       isinstance(ingest, dict) and
                       ingest.get("chain_head") == trace_head)
            if corpus_written:
                with open(corpus_ok, "rb") as handle:
                    actual = hashlib.sha256(handle.read()).hexdigest()
                gate.check("cli_corpus_sha256",
                           (ingest or {}).get("corpus_sha256"), actual, "==",
                           isinstance(ingest, dict) and
                           ingest.get("corpus_sha256") == actual)
        else:
            gate.fail("skipping CLI ingest: trace was not written")

        # 3. Rejected expression still exports a deny trace that chains.
        rc3, out3, err3 = _run([
            cli, "--agent-turn", "1; rm -rf /",
            "--agent-trace-out", trace_deny,
            "--agent-trace-owner", "wubuos-cli",
            "--agent-trace-task", "agent-turn",
        ], args.timeout)
        deny_exists = os.path.isfile(trace_deny) and \
            os.path.getsize(trace_deny) > 0
        gate.check("cli_rejected_turn_writes_trace", deny_exists, True, "==",
                   deny_exists)
        if deny_exists:
            rc4, out4, err4 = _run([
                cli, "--wizard-trace-ingest", trace_deny,
                "--wizard-trace-out", corpus_deny,
                "--wizard-trace-owner", "wubuos-cli",
                "--wizard-trace-task", "agent-turn",
            ], args.timeout)
            deny_ingest = _parse_last_json(out4) if rc4 is not None else None
            gate.check("cli_deny_ingest_rc", rc4, 0, "==", rc4 == 0)
            gate.check("cli_deny_ingest_deny_count",
                       (deny_ingest or {}).get("deny"), 1, ">=",
                       isinstance(deny_ingest, dict) and
                       isinstance(deny_ingest.get("deny"), int) and
                       deny_ingest.get("deny") >= 1)
            gate.check("cli_deny_ingest_rejected",
                       (deny_ingest or {}).get("rejected"), 0, "==",
                       isinstance(deny_ingest, dict) and
                       deny_ingest.get("rejected") == 0)

        # 4. Missing trace fails closed and writes no corpus.
        missing_path = os.path.join(tmp, "does_not_exist.jsonl")
        rc5, out5, _err5 = _run([
            cli, "--wizard-trace-ingest", missing_path,
            "--wizard-trace-out", corpus_missing,
        ], args.timeout)
        gate.check("cli_missing_trace_rejected", rc5, 0, "!=",
                   rc5 is not None and rc5 != 0)
        gate.check("cli_missing_trace_no_corpus",
                   os.path.exists(corpus_missing), False, "==",
                   not os.path.exists(corpus_missing))

        # 5. Unwritable trace path fails closed.
        rc6, out6, _err6 = _run([
            cli, "--agent-turn", "2+3*4",
            "--agent-trace-out", trace_bad_path,
        ], args.timeout)
        gate.check("cli_unwritable_trace_rejected", rc6, 0, "!=",
                   rc6 is not None and rc6 != 0)
        gate.check("cli_unwritable_trace_not_created",
                   os.path.exists(trace_bad_path), False, "==",
                   not os.path.exists(trace_bad_path))

    return gate


def _good_report(args):
    return {
        "schema": SCHEMA,
        "metrics": {
            "records": max(args.min_records, 3),
            "accepted": max(args.min_records, 3),
            "rejected": 0,
            "allow_records": 2,
            "deny_records": 1,
            "chain_head": "0" * 64,
            "corpus_sha256": "1" * 64,
        },
        "fixtures": {key: True for key in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args).failures:
        failures.append("good report unexpectedly failed")

    def mutate_metric(key, value, label):
        doc = json.loads(json.dumps(good))
        doc["metrics"][key] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: " + label)

    def mutate_fixture(key):
        doc = json.loads(json.dumps(good))
        doc["fixtures"][key] = False
        if not validate_report(doc, args).failures:
            failures.append("planted fixture failure not rejected: " + key)

    mutate_metric("rejected", 1, "nonzero rejected")
    mutate_metric("accepted", 0, "zero accepted")
    mutate_metric("allow_records", 0, "no allow records")
    mutate_metric("deny_records", 0, "no deny records")
    mutate_metric("chain_head", "zz", "bad chain head")
    mutate_metric("corpus_sha256", "0" * 63, "short corpus digest")
    mutate_metric("records", 0, "record count mismatch")
    for key in REQUIRED_FIXTURES:
        mutate_fixture(key)

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["corpus_sha256"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["passed"] = False
    if not validate_report(doc, args).failures:
        failures.append("passed=false not rejected")

    if failures:
        for failure in failures:
            print("gate-agent-trace self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-agent-trace self-test PASS: %d planted failures rejected" %
          (8 + len(REQUIRED_FIXTURES) + 2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu verified agent-trace gate")
    parser.add_argument("--binary", default="./test_wubu_os_agent_trace")
    parser.add_argument("--cli", default="./wubuos")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--min-records", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    report = None
    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        gate.fail("C gate harness binary missing or not executable: %s" %
                  args.binary)
    else:
        rc, out, err = _run([args.binary, "--gate"], args.timeout)
        if rc is None:
            gate.fail("failed to execute %s: %s" % (args.binary, err))
        else:
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in C gate harness" % hit)
            if rc != 0:
                gate.fail("C gate harness exited with rc=%d" % rc)
            report = _parse_marker(out, MARKER)
            if report is None:
                gate.fail("no WUBU_OS_AGENT_TRACE_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)
        metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(report.get("fixtures"), dict) else {}

    cli_gate = run_cli_checks(args.cli, args)
    gate.checks.extend(cli_gate.checks)
    gate.failures.extend(cli_gate.failures)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "min_records": args.min_records,
            "binary": args.binary,
            "cli": args.cli,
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
            print("gate-agent-trace ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-agent-trace PASS: records=%s accepted=%s rejected=%s "
              "deny=%s chain_head=%s corpus_sha256=%s" % (
                  metrics.get("records"), metrics.get("accepted"),
                  metrics.get("rejected"), metrics.get("deny_records"),
                  metrics.get("chain_head"), metrics.get("corpus_sha256")))
        return 0
    for failure in gate.failures:
        print("gate-agent-trace FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
