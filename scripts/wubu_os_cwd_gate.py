#!/usr/bin/env python3
"""WuBuOS working-directory confinement gate.

Runs the C contract suite (test_wubu_os_cwd), parses its
WUBU_OS_CWD_GATE_JSON report and enforces the fail-closed bars:

  * outside_cwd_accept_count == 0
  * symlink_escape_cwd_accept_count == 0
  * outside_launch_cwd_accept_count == 0
  * contract_cases_passed == 100%
  * unit_failures == 0, determinism_diffs == 0
  * zero sanitizer findings

Every threshold is a CLI flag; none is compiled into the measurement body.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

MARKER = "WUBU_OS_CWD_GATE_JSON "
SCHEMA = "wubu.os_cwd_gate/1"
RESULT_SCHEMA = "wubu.os_cwd_gate_result/1"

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


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_report(gate, report, args, prefix):
    if not isinstance(report, dict):
        gate.fail("%s: gate report must be a JSON object" % prefix)
        return
    if report.get("schema") != SCHEMA:
        gate.fail("%s: unexpected schema %r" % (prefix, report.get("schema")))

    outside = report.get("outside_cwd_accept_count")
    symlink = report.get("symlink_escape_cwd_accept_count")
    launch = report.get("outside_launch_cwd_accept_count")
    cases_passed = report.get("contract_cases_passed")
    cases_total = report.get("contract_cases_total")

    gate.check("%s.outside_cwd_accept_count" % prefix, outside,
               args.max_outside_accept, "==",
               _is_num(outside) and int(outside) == args.max_outside_accept)
    gate.check("%s.symlink_escape_cwd_accept_count" % prefix, symlink,
               args.max_symlink_accept, "==",
               _is_num(symlink) and int(symlink) == args.max_symlink_accept)
    gate.check("%s.outside_launch_cwd_accept_count" % prefix, launch,
               args.max_outside_launch_accept, "==",
               _is_num(launch) and
               int(launch) == args.max_outside_launch_accept)
    gate.check("%s.contract_cases_total" % prefix, cases_total,
               args.min_contract_cases, ">=",
               _is_num(cases_total) and
               int(cases_total) >= args.min_contract_cases)
    pct = None
    if _is_num(cases_passed) and _is_num(cases_total) and cases_total > 0:
        pct = 100.0 * float(cases_passed) / float(cases_total)
    gate.check("%s.contract_cases_pct" % prefix, pct, args.min_contract_pct,
               ">=", pct is not None and pct >= args.min_contract_pct)

    if prefix == "test":
        unit_failures = report.get("unit_failures")
        gate.check("test.unit_failures", unit_failures, 0, "==",
                   _is_num(unit_failures) and int(unit_failures) == 0)
        det = report.get("determinism_diffs")
        gate.check("test.determinism_diffs", det, args.max_determinism_diffs,
                   "==", _is_num(det) and
                   int(det) == args.max_determinism_diffs)
    if report.get("contract_ok") is False:
        gate.fail("%s: report marked contract_ok=false" % prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_cwd")
    parser.add_argument("--max-outside-accept", type=int, default=0)
    parser.add_argument("--max-symlink-accept", type=int, default=0)
    parser.add_argument("--max-outside-launch-accept", type=int, default=0)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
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
        report = _parse_marker_json(out, MARKER)
        if report is None:
            gate.fail("no WUBU_OS_CWD_GATE_JSON report emitted")
        else:
            metrics["test"] = report
            validate_report(gate, report, args, "test")

    result = {
        "schema": RESULT_SCHEMA,
        "ok": not gate.failures,
        "checks": gate.checks,
        "failures": gate.failures,
        "metrics": metrics,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")

    if gate.failures:
        for failure in gate.failures:
            sys.stderr.write("FAIL %s\n" % failure)
        return 1
    print("wubu_os_cwd gate OK: %d checks passed" % len(gate.checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())