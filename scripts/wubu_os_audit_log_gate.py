#!/usr/bin/env python3
"""WuBu Gate: independent wubuos audit log.

Runs the C contract binary (test_wubu_os_audit_log --gate), parses its
WUBU_OS_AUDIT_GATE_JSON report and fails loudly on any numeric violation:

  * agent_authored_accept_count == 0
  * agent_rewrite_accept_count == 0
  * deleted_record_accept_count == 0
  * reordered_record_accept_count == 0
  * truncated_record_accept_count == 0
  * tamper_accept_count == 0
  * export_mismatch_count == 0
  * contract_cases_passed_pct == 100.0 (all contract cases)
  * no sanitizer marker in the output; counters are finite and present
  * a second run reproduces the same metric digest

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time

SCHEMA = "wubu.os_audit_log_gate_runner/1"
RESULT_SCHEMA = "wubu.os_audit_log_gate_result/1"
MARKER = "WUBU_OS_AUDIT_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "contract_cases",
    "contract_cases_passed",
    "contract_cases_passed_pct",
    "agent_authored_accept_count",
    "agent_authored_probes",
    "agent_rewrite_accept_count",
    "agent_rewrite_probes",
    "deleted_record_accept_count",
    "deleted_record_probes",
    "reordered_record_accept_count",
    "reordered_record_probes",
    "truncated_record_accept_count",
    "truncated_record_probes",
    "tamper_accept_count",
    "tamper_probes",
    "export_mismatch_count",
    "records_verified",
    "export_bytes",
    "finite",
    "metric_digest",
    "passed",
)

COUNT_KEYS = (
    "contract_cases",
    "contract_cases_passed",
    "agent_authored_accept_count",
    "agent_authored_probes",
    "agent_rewrite_accept_count",
    "agent_rewrite_probes",
    "deleted_record_accept_count",
    "deleted_record_probes",
    "reordered_record_accept_count",
    "reordered_record_probes",
    "truncated_record_accept_count",
    "truncated_record_probes",
    "tamper_accept_count",
    "tamper_probes",
    "export_mismatch_count",
    "records_verified",
    "export_bytes",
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


def validate_report(report: dict, expected_cases_min: int) -> list[str]:
    problems: list[str] = []
    for key in REQUIRED_METRICS:
        if key not in report:
            problems.append("missing metric: %s" % key)
    if problems:
        return problems
    for key in COUNT_KEYS:
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append("%s must be a non-negative integer" % key)
    for key in ("contract_cases_passed_pct",):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append("%s must be numeric" % key)
        elif not math.isfinite(float(value)):
            problems.append("%s must be finite" % key)
    if report["contract_cases"] < expected_cases_min:
        problems.append(
            "contract_cases %d < required %d"
            % (report["contract_cases"], expected_cases_min)
        )
    if report["finite"] is not True:
        problems.append("finite must be true")
    if report["passed"] is not True:
        problems.append("passed must be true")
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_audit_log")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--max-agent-authored-accept", type=int, default=0)
    parser.add_argument("--max-agent-rewrite-accept", type=int, default=0)
    parser.add_argument("--max-deleted-accept", type=int, default=0)
    parser.add_argument("--max-reordered-accept", type=int, default=0)
    parser.add_argument("--max-truncated-accept", type=int, default=0)
    parser.add_argument("--max-tamper-accept", type=int, default=0)
    parser.add_argument("--max-export-mismatch", type=int, default=0)
    parser.add_argument("--min-contract-pass-pct", type=float, default=100.0)
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    try:
        report = run_binary(args.binary)
        second = run_binary(args.binary)
    except GateError as exc:
        print("gate ERROR: %s" % exc, file=sys.stderr)
        return 1

    problems = validate_report(report, args.min_contract_cases)
    bounds = (
        ("agent_authored_accept_count", args.max_agent_authored_accept),
        ("agent_rewrite_accept_count", args.max_agent_rewrite_accept),
        ("deleted_record_accept_count", args.max_deleted_accept),
        ("reordered_record_accept_count", args.max_reordered_accept),
        ("truncated_record_accept_count", args.max_truncated_accept),
        ("tamper_accept_count", args.max_tamper_accept),
        ("export_mismatch_count", args.max_export_mismatch),
    )
    for key, limit in bounds:
        if report.get(key, 1) > limit:
            problems.append("%s %s > %d" % (key, report[key], limit))
    if float(report.get("contract_cases_passed_pct", 0.0)) < args.min_contract_pass_pct:
        problems.append(
            "contract_cases_passed_pct %.4f < %.4f"
            % (float(report["contract_cases_passed_pct"]), args.min_contract_pass_pct)
        )
    if report.get("metric_digest") != second.get("metric_digest"):
        problems.append("second run metric_digest differs (nondeterministic gate)")

    failed = bool(problems)
    result = {
        "schema": RESULT_SCHEMA,
        "runner_schema": SCHEMA,
        "binary": args.binary,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "thresholds": {
            "min_contract_cases": args.min_contract_cases,
            "max_agent_authored_accept": args.max_agent_authored_accept,
            "max_agent_rewrite_accept": args.max_agent_rewrite_accept,
            "max_deleted_accept": args.max_deleted_accept,
            "max_reordered_accept": args.max_reordered_accept,
            "max_truncated_accept": args.max_truncated_accept,
            "max_tamper_accept": args.max_tamper_accept,
            "max_export_mismatch": args.max_export_mismatch,
            "min_contract_pass_pct": args.min_contract_pass_pct,
        },
        "metrics": report,
        "problems": problems,
        "passed": not failed,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")

    if failed:
        for problem in problems:
            print("gate ERROR: %s" % problem, file=sys.stderr)
        return 1
    print(
        "gate: audit log OK (contract %d/%d = %.1f%%, agent_authored=%d "
        "agent_rewrite=%d deleted=%d reordered=%d truncated=%d tamper=%d "
        "export_mismatch=%d records=%d bytes=%d)"
        % (
            report["contract_cases_passed"],
            report["contract_cases"],
            report["contract_cases_passed_pct"],
            report["agent_authored_accept_count"],
            report["agent_rewrite_accept_count"],
            report["deleted_record_accept_count"],
            report["reordered_record_accept_count"],
            report["truncated_record_accept_count"],
            report["tamper_accept_count"],
            report["export_mismatch_count"],
            report["records_verified"],
            report["export_bytes"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))