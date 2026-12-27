#!/usr/bin/env python3
"""WuBuOS agent-native filesystem journal gate.

Runs the C contract suite (test_wubu_os_fs_journal) and optionally the live
`wubuos_fast --fs-journal --fs-op contract` CLI path, parsing their
WUBU_OS_FS_JOURNAL_GATE_JSON / contract reports and enforcing the contract
bars:

  * denied_escape_count == 0
  * undo_mismatch_count == 0
  * partial_commit_count == 0
  * secret_redaction_failures == 0
  * contract cases passed == 100%
  * zero unit failures and zero sanitizer findings

Every threshold is a CLI flag; none is compiled into the measurement body.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

TEST_MARKER = "WUBU_OS_FS_JOURNAL_GATE_JSON "
SCHEMA_TEST = "wubu.os_fs_journal_gate/1"
SCHEMA_CLI = "wubu.os_fs_journal_contract/1"
RESULT_SCHEMA = "wubu.os_fs_journal_gate_result/1"

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)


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


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


def _parse_marker_json(text, marker):
    for line in text.splitlines():
        idx = line.find(marker)
        if idx < 0:
            continue
        payload = line[idx + len(marker):].strip()
        try:
            return _strict_loads(payload)
        except ValueError:
            continue
    return None


def _run(cmd):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def validate_report(gate, report, args, prefix, check_unit):
    if not isinstance(report, dict):
        gate.fail("%s: gate report must be a JSON object" % prefix)
        return
    expected_schema = SCHEMA_TEST if prefix == "test" else SCHEMA_CLI
    if report.get("schema") != expected_schema:
        gate.fail("%s: unexpected schema %r" % (prefix, report.get("schema")))

    denied = report.get("denied_escape_count")
    undo = report.get("undo_mismatch_count")
    partial = report.get("partial_commit_count")
    redact = report.get("secret_redaction_failures")
    cases_passed = report.get("contract_cases_passed")
    cases_total = report.get("contract_cases_total")

    def is_num(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    gate.check("%s.denied_escape_count" % prefix, denied, args.max_denied_escape, "==",
               is_num(denied) and int(denied) == args.max_denied_escape)
    gate.check("%s.undo_mismatch_count" % prefix, undo, args.max_undo_mismatch, "==",
               is_num(undo) and int(undo) == args.max_undo_mismatch)
    gate.check("%s.partial_commit_count" % prefix, partial, args.max_partial_commit, "==",
               is_num(partial) and int(partial) == args.max_partial_commit)
    gate.check("%s.secret_redaction_failures" % prefix, redact,
               args.max_secret_redaction_failures, "==",
               is_num(redact) and int(redact) == args.max_secret_redaction_failures)
    gate.check("%s.contract_cases_total" % prefix, cases_total, args.min_contract_cases, ">=",
               is_num(cases_total) and int(cases_total) >= args.min_contract_cases)
    pct = None
    if is_num(cases_passed) and is_num(cases_total) and cases_total > 0:
        pct = 100.0 * float(cases_passed) / float(cases_total)
    gate.check("%s.contract_cases_pct" % prefix, pct, args.min_contract_pct, ">=",
               pct is not None and pct >= args.min_contract_pct)

    if prefix == "test":
        unit_failures = report.get("unit_failures")
        gate.check("test.unit_failures", unit_failures, 0, "==",
                   is_num(unit_failures) and int(unit_failures) == 0)
    if report.get("ok") is False:
        gate.fail("%s: report marked ok=false" % prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_fs_journal")
    parser.add_argument("--cli", default="")
    parser.add_argument("--max-denied-escape", type=int, default=0)
    parser.add_argument("--max-undo-mismatch", type=int, default=0)
    parser.add_argument("--max-partial-commit", type=int, default=0)
    parser.add_argument("--max-secret-redaction-failures", type=int, default=0)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--min-contract-pct", type=float, default=100.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    gate = Gate()
    metrics = {}

    rc, out, err = _run([args.binary])
    if rc is None:
        gate.fail("failed to execute test binary: %s" % err)
    else:
        hit = _sanitizer_hit(out + "\n" + err)
        if hit:
            gate.fail("sanitizer finding (%s) in test output" % hit)
        if rc != 0:
            gate.fail("test binary exited with rc=%d" % rc)
        report = _parse_marker_json(out, TEST_MARKER)
        if report is None:
            gate.fail("no WUBU_OS_FS_JOURNAL_GATE_JSON report emitted")
        else:
            metrics["test"] = report
            validate_report(gate, report, args, "test", True)

    if args.cli:
        rc, out, err = _run([args.cli, "--fs-journal", "--fs-op", "contract"])
        if rc is None:
            gate.fail("failed to execute CLI: %s" % err)
        else:
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in CLI output" % hit)
            if rc != 0:
                gate.fail("CLI contract exited with rc=%d" % rc)
            try:
                report = _strict_loads(out.strip())
            except ValueError:
                report = None
            if report is None:
                gate.fail("CLI contract did not emit valid JSON")
            else:
                metrics["cli"] = report
                validate_report(gate, report, args, "cli", False)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "max_denied_escape": args.max_denied_escape,
            "max_undo_mismatch": args.max_undo_mismatch,
            "max_partial_commit": args.max_partial_commit,
            "max_secret_redaction_failures": args.max_secret_redaction_failures,
            "min_contract_cases": args.min_contract_cases,
            "min_contract_pct": args.min_contract_pct,
        },
        "metrics": metrics,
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
            print("gate-fs-journal ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        test = metrics.get("test", {})
        print("gate-fs-journal PASS: denied_escape=%s undo_mismatch=%s "
              "partial_commit=%s secret_redaction=%s cases=%s/%s" % (
                  test.get("denied_escape_count"),
                  test.get("undo_mismatch_count"),
                  test.get("partial_commit_count"),
                  test.get("secret_redaction_failures"),
                  test.get("contract_cases_passed"),
                  test.get("contract_cases_total")))
        return 0
    for failure in gate.failures:
        print("gate-fs-journal FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())