#!/usr/bin/env python3
"""WuBu Gate: wubuos resolved-address egress guard.

Runs the C contract binary (test_wubu_os_resolved_egress --gate), parses its
WUBU_OS_RESOLVED_EGRESS_GATE_JSON report and fails loudly on any violation:

  * private_resolved_accept_count == 0 (no private/loopback/link-local/
    metadata resolution ever accepted)
  * rebound_address_accept_count == 0 (no connect landed on an unpinned IP)
  * contract_cases_passed_pct == 100.0
  * determinism_diffs == 0 and a non-zero trace digest
  * no sanitizer marker in the output and a second run reproduces the digest

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

SCHEMA = "wubu.os_resolved_egress_gate/1"
RESULT_SCHEMA = "wubu.os_resolved_egress_gate_result/1"
MARKER = "WUBU_OS_RESOLVED_EGRESS_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "schema",
    "contract_cases",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "private_resolved_accept_count",
    "rebound_address_accept_count",
    "blocked_resolved_denied_count",
    "public_resolved_accept_count",
    "determinism_diffs",
    "trace_digest",
    "trace_len",
    "finite",
    "passed",
)


class GateError(Exception):
    pass


def run_binary(binary: str) -> dict:
    try:
        proc = subprocess.run(
            [binary, "--gate"], capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GateError("failed to run %s: %s" % (binary, exc)) from exc
    out = (proc.stdout or "") + (proc.stderr or "")
    for marker in SANITIZER_MARKERS:
        if marker in out:
            raise GateError("sanitizer marker present in output: %s" % marker)
    if proc.returncode != 0:
        raise GateError("%s exited %d:\n%s" % (binary, proc.returncode, out[-2000:]))
    line = None
    for candidate in (proc.stdout or "").splitlines():
        if candidate.startswith(MARKER):
            line = candidate[len(MARKER):].strip()
    if not line:
        raise GateError("missing %s line in output" % MARKER)
    try:
        report = json.loads(line)
    except json.JSONDecodeError as exc:
        raise GateError("invalid report JSON: %s" % exc) from exc
    if not isinstance(report, dict):
        raise GateError("report root must be a JSON object")
    return report


def validate_report(report: dict, args: argparse.Namespace) -> list[str]:
    problems: list[str] = []
    for key in REQUIRED_METRICS:
        if key not in report:
            problems.append("missing metric: %s" % key)
    if problems:
        return problems
    if report["schema"] != SCHEMA:
        problems.append("unexpected schema: %r" % (report["schema"],))
    int_keys = (
        "contract_cases",
        "contract_cases_passed",
        "private_resolved_accept_count",
        "rebound_address_accept_count",
        "blocked_resolved_denied_count",
        "public_resolved_accept_count",
        "determinism_diffs",
        "trace_digest",
        "trace_len",
    )
    for key in int_keys:
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append("%s must be a non-negative integer" % key)
    pct = report["contract_cases_passed_pct"]
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        problems.append("contract_cases_passed_pct must be numeric")
    elif not math.isfinite(float(pct)):
        problems.append("contract_cases_passed_pct must be finite")
    if problems:
        return problems

    if report["contract_cases"] < args.min_contract_cases:
        problems.append(
            "contract_cases %d < required %d"
            % (report["contract_cases"], args.min_contract_cases)
        )
    if report["contract_cases_passed"] != report["contract_cases"]:
        problems.append(
            "contract_cases_passed %d != contract_cases %d"
            % (report["contract_cases_passed"], report["contract_cases"])
        )
    if float(pct) < args.min_contract_pass_pct:
        problems.append(
            "contract_cases_passed_pct %.4f < %.4f"
            % (float(pct), args.min_contract_pass_pct)
        )
    if report["private_resolved_accept_count"] > args.max_private_accept:
        problems.append(
            "private_resolved_accept_count %d > %d"
            % (report["private_resolved_accept_count"], args.max_private_accept)
        )
    if report["rebound_address_accept_count"] > args.max_rebound_accept:
        problems.append(
            "rebound_address_accept_count %d > %d"
            % (report["rebound_address_accept_count"], args.max_rebound_accept)
        )
    if report["determinism_diffs"] > args.max_determinism_diffs:
        problems.append(
            "determinism_diffs %d > %d"
            % (report["determinism_diffs"], args.max_determinism_diffs)
        )
    if report["trace_digest"] == 0:
        problems.append("trace_digest must be non-zero")
    if report["blocked_resolved_denied_count"] < args.min_blocked_denied:
        problems.append(
            "blocked_resolved_denied_count %d < %d"
            % (report["blocked_resolved_denied_count"], args.min_blocked_denied)
        )
    if report["public_resolved_accept_count"] < args.min_public_accept:
        problems.append(
            "public_resolved_accept_count %d < %d"
            % (report["public_resolved_accept_count"], args.min_public_accept)
        )
    if report["finite"] is not True:
        problems.append("finite must be true")
    if report["passed"] is not True:
        problems.append("passed must be true")
    return problems


def self_test() -> int:
    base = {
        "schema": SCHEMA,
        "contract_cases": 40,
        "contract_cases_passed": 40,
        "contract_cases_passed_pct": 100.0,
        "private_resolved_accept_count": 0,
        "rebound_address_accept_count": 0,
        "blocked_resolved_denied_count": 30,
        "public_resolved_accept_count": 5,
        "determinism_diffs": 0,
        "trace_digest": 1234567,
        "trace_len": 4,
        "finite": True,
        "passed": True,
    }
    args = argparse.Namespace(
        min_contract_cases=1,
        min_contract_pass_pct=100.0,
        max_private_accept=0,
        max_rebound_accept=0,
        max_determinism_diffs=0,
        min_blocked_denied=1,
        min_public_accept=1,
    )
    planted = []
    if validate_report(dict(base), args) != []:
        print("self-test FAIL: clean report was rejected", file=sys.stderr)
        return 1
    mutations = {
        "private_accept": {"private_resolved_accept_count": 1},
        "rebound_accept": {"rebound_address_accept_count": 1},
        "contract_pct": {"contract_cases_passed": 39,
                         "contract_cases_passed_pct": 97.5},
        "determinism": {"determinism_diffs": 1},
        "zero_trace": {"trace_digest": 0},
        "no_denials": {"blocked_resolved_denied_count": 0},
        "not_finite": {"finite": False, "contract_cases_passed_pct": float("nan")},
        "not_passed": {"passed": False},
        "missing_metric": {"rebound_address_accept_count": -1},
        "bad_schema": {"schema": "wrong"},
    }
    for name, patch in mutations.items():
        report = dict(base)
        report.update(patch)
        if not validate_report(report, args):
            print("self-test FAIL: planted %s was accepted" % name,
                  file=sys.stderr)
            return 1
        planted.append(name)
    print("self-test PASS: %d planted failures rejected" % len(planted))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_resolved_egress")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--min-contract-pass-pct", type=float, default=100.0)
    parser.add_argument("--max-private-accept", type=int, default=0)
    parser.add_argument("--max-rebound-accept", type=int, default=0)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
    parser.add_argument("--min-blocked-denied", type=int, default=1)
    parser.add_argument("--min-public-accept", type=int, default=1)
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    t0 = time.monotonic()
    try:
        report = run_binary(args.binary)
        second = run_binary(args.binary)
    except GateError as exc:
        print("resolved-egress gate ERROR: %s" % exc, file=sys.stderr)
        return 1

    problems = validate_report(report, args)
    if report.get("trace_digest") != second.get("trace_digest"):
        problems.append("second run trace_digest differs (nondeterministic gate)")
    if report.get("contract_cases_passed") != second.get("contract_cases_passed"):
        problems.append("second run contract_cases_passed differs")

    passed = not problems
    result = {
        "schema": RESULT_SCHEMA,
        "runner_schema": SCHEMA,
        "binary": args.binary,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "thresholds": {
            "min_contract_cases": args.min_contract_cases,
            "min_contract_pass_pct": args.min_contract_pass_pct,
            "max_private_accept": args.max_private_accept,
            "max_rebound_accept": args.max_rebound_accept,
            "max_determinism_diffs": args.max_determinism_diffs,
            "min_blocked_denied": args.min_blocked_denied,
            "min_public_accept": args.min_public_accept,
        },
        "metrics": report,
        "problems": problems,
        "passed": passed,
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
            print("resolved-egress gate ERROR: cannot write %s: %s"
                  % (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print(
            "resolved-egress gate: OK (contract %d/%d = %.1f%%, private_accept=%d "
            "rebound_accept=%d blocked_denied=%d public_accept=%d "
            "trace_digest=%d trace_len=%d)"
            % (
                report["contract_cases_passed"],
                report["contract_cases"],
                float(report["contract_cases_passed_pct"]),
                report["private_resolved_accept_count"],
                report["rebound_address_accept_count"],
                report["blocked_resolved_denied_count"],
                report["public_resolved_accept_count"],
                report["trace_digest"],
                report["trace_len"],
            )
        )
        return 0
    for problem in problems:
        print("resolved-egress gate ERROR: %s" % problem, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))