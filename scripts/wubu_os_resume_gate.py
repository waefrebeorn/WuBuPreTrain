#!/usr/bin/env python3
"""WuBu Gate: verified wubuos checkpoint resume + provenance replay.

Runs the C contract binary (test_wubu_os_resume --gate), parses its
WUBU_OS_RESUME_GATE_JSON report and fails loudly on any numeric violation:

  * forged_resume_accept_count == 0
  * torn_resume_accept_count == 0
  * cross_task_resume_accept_count == 0
  * whole_file_rewrite_accept_count == 0
  * rollback_accept_count == 0
  * replay_mismatch_count == 0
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

SCHEMA = "wubu.os_resume_gate_runner/1"
RESULT_SCHEMA = "wubu.os_resume_gate_result/1"
MARKER = "WUBU_OS_RESUME_GATE_JSON "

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
    "forged_resume_accept_count",
    "torn_resume_accept_count",
    "cross_task_resume_accept_count",
    "whole_file_rewrite_accept_count",
    "rollback_accept_count",
    "replay_mismatch_count",
    "valid_resume_accept_count",
    "forged_probes",
    "torn_probes",
    "cross_task_probes",
    "whole_file_rewrite_probes",
    "rollback_probes",
    "checkpoint_bytes",
    "records_checked",
    "verify_elapsed_us",
    "finite",
    "metric_digest",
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


def validate_report(report: dict, expected_cases_min: int) -> list[str]:
    problems: list[str] = []
    for key in REQUIRED_METRICS:
        if key not in report:
            problems.append("missing metric: %s" % key)
    if problems:
        return problems
    for key in (
        "contract_cases",
        "contract_cases_passed",
        "forged_resume_accept_count",
        "torn_resume_accept_count",
        "cross_task_resume_accept_count",
        "whole_file_rewrite_accept_count",
        "rollback_accept_count",
        "replay_mismatch_count",
        "valid_resume_accept_count",
        "forged_probes",
        "torn_probes",
        "cross_task_probes",
        "whole_file_rewrite_probes",
        "rollback_probes",
        "checkpoint_bytes",
        "records_checked",
    ):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append("%s must be a non-negative integer" % key)
    for key in ("contract_cases_passed_pct", "verify_elapsed_us"):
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
    parser.add_argument("--binary", default="./test_wubu_os_resume")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--max-forged-accept", type=int, default=0)
    parser.add_argument("--max-torn-accept", type=int, default=0)
    parser.add_argument("--max-cross-task-accept", type=int, default=0)
    parser.add_argument("--max-whole-file-rewrite-accept", type=int, default=0)
    parser.add_argument("--max-rollback-accept", type=int, default=0)
    parser.add_argument("--max-replay-mismatch", type=int, default=0)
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
    if report.get("forged_resume_accept_count", 1) > args.max_forged_accept:
        problems.append(
            "forged_resume_accept_count %s > %d"
            % (report["forged_resume_accept_count"], args.max_forged_accept)
        )
    if report.get("torn_resume_accept_count", 1) > args.max_torn_accept:
        problems.append(
            "torn_resume_accept_count %s > %d"
            % (report["torn_resume_accept_count"], args.max_torn_accept)
        )
    if report.get("cross_task_resume_accept_count", 1) > args.max_cross_task_accept:
        problems.append(
            "cross_task_resume_accept_count %s > %d"
            % (report["cross_task_resume_accept_count"], args.max_cross_task_accept)
        )
    if report.get("whole_file_rewrite_accept_count", 1) > args.max_whole_file_rewrite_accept:
        problems.append(
            "whole_file_rewrite_accept_count %s > %d"
            % (report["whole_file_rewrite_accept_count"], args.max_whole_file_rewrite_accept)
        )
    if report.get("rollback_accept_count", 1) > args.max_rollback_accept:
        problems.append(
            "rollback_accept_count %s > %d"
            % (report["rollback_accept_count"], args.max_rollback_accept)
        )
    if report.get("replay_mismatch_count", 1) > args.max_replay_mismatch:
        problems.append(
            "replay_mismatch_count %s > %d"
            % (report["replay_mismatch_count"], args.max_replay_mismatch)
        )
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
            "max_forged_accept": args.max_forged_accept,
            "max_torn_accept": args.max_torn_accept,
            "max_cross_task_accept": args.max_cross_task_accept,
            "max_whole_file_rewrite_accept": args.max_whole_file_rewrite_accept,
            "max_rollback_accept": args.max_rollback_accept,
            "max_replay_mismatch": args.max_replay_mismatch,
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
        "gate: resume/provenance OK (contract %d/%d = %.1f%%, forged=%d torn=%d "
        "cross_task=%d rewrite=%d rollback=%d replay_mismatch=%d records=%d "
        "bytes=%d)"
        % (
            report["contract_cases_passed"],
            report["contract_cases"],
            report["contract_cases_passed_pct"],
            report["forged_resume_accept_count"],
            report["torn_resume_accept_count"],
            report["cross_task_resume_accept_count"],
            report["whole_file_rewrite_accept_count"],
            report["rollback_accept_count"],
            report["replay_mismatch_count"],
            report["records_checked"],
            report["checkpoint_bytes"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))