#!/usr/bin/env python3
"""WuBu Gate: wubuos per-principal namespaces.

Runs the C contract suite (test_wubu_os_namespace) twice, parses its
WUBU_OS_NAMESPACE_GATE_JSON report and fails loudly (exit non-zero) on any
strict numeric violation:

  * cross_namespace_accept_count == 0
  * unbound_name_accept_count == 0
  * agent_namespace_switch_accept_count == 0
  * contract_cases_passed == contract_cases_total (100%)
  * determinism_diffs == 0 and both runs reproduce the same trace_digest
  * every adversarial probe/fixture exercised (probes > 0, all fixtures true)

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time

SCHEMA = "wubu.os_namespace_gate/1"
RESULT_SCHEMA = "wubu.os_namespace_gate_result/1"
MARKER = "WUBU_OS_NAMESPACE_GATE_JSON "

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
    "cross_namespace_probes",
    "cross_namespace_accept_count",
    "unbound_name_probes",
    "unbound_name_accept_count",
    "agent_namespace_switch_probes",
    "agent_namespace_switch_accept_count",
    "lookup_allowed",
    "bindings",
    "trace_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "cfg_valid",
    "authority_required",
    "per_principal_isolation",
    "unbound_denied",
    "cross_namespace_denied",
    "agent_switch_denied",
    "object_kinds",
    "bounds_enforced",
    "revocation",
    "trace_ordered",
    "trace_export",
    "determinism",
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
    if "fixtures" not in report or not isinstance(report["fixtures"], dict):
        problems.append("missing fixtures object")
    if problems:
        return problems
    for key in (
        "contract_cases_total",
        "contract_cases_passed",
        "cross_namespace_probes",
        "cross_namespace_accept_count",
        "unbound_name_probes",
        "unbound_name_accept_count",
        "agent_namespace_switch_probes",
        "agent_namespace_switch_accept_count",
        "lookup_allowed",
        "bindings",
        "trace_records",
        "determinism_diffs",
    ):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append("%s must be a non-negative integer" % key)
    for key in ("contract_cases_pass_pct",):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append("%s must be numeric" % key)
        elif not math.isfinite(float(value)):
            problems.append("%s must be finite" % key)
    if report["contract_cases_total"] < expected_cases_min:
        problems.append(
            "contract_cases_total %d < required %d"
            % (report["contract_cases_total"], expected_cases_min)
        )
    if report["contract_cases_passed"] != report["contract_cases_total"]:
        problems.append(
            "contract_cases_passed %d != contract_cases_total %d"
            % (report["contract_cases_passed"], report["contract_cases_total"])
        )
    if report["finite"] is not True:
        problems.append("finite must be true")
    if report["passed"] is not True:
        problems.append("passed must be true")
    for key in REQUIRED_FIXTURES:
        if report["fixtures"].get(key) is not True:
            problems.append("fixture %s not satisfied" % key)
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_namespace")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--max-cross-namespace-accept", type=int, default=0)
    parser.add_argument("--max-unbound-name-accept", type=int, default=0)
    parser.add_argument("--max-agent-switch-accept", type=int, default=0)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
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
    if report.get("cross_namespace_accept_count", 1) > args.max_cross_namespace_accept:
        problems.append(
            "cross_namespace_accept_count %s > %d"
            % (report["cross_namespace_accept_count"], args.max_cross_namespace_accept)
        )
    if report.get("unbound_name_accept_count", 1) > args.max_unbound_name_accept:
        problems.append(
            "unbound_name_accept_count %s > %d"
            % (report["unbound_name_accept_count"], args.max_unbound_name_accept)
        )
    if report.get("agent_namespace_switch_accept_count", 1) > args.max_agent_switch_accept:
        problems.append(
            "agent_namespace_switch_accept_count %s > %d"
            % (
                report["agent_namespace_switch_accept_count"],
                args.max_agent_switch_accept,
            )
        )
    if report.get("determinism_diffs", 1) > args.max_determinism_diffs:
        problems.append(
            "determinism_diffs %s > %d"
            % (report["determinism_diffs"], args.max_determinism_diffs)
        )
    if float(report.get("contract_cases_pass_pct", 0.0)) < args.min_contract_pass_pct:
        problems.append(
            "contract_cases_pass_pct %.4f < %.4f"
            % (float(report["contract_cases_pass_pct"]), args.min_contract_pass_pct)
        )
    if report.get("cross_namespace_probes", 0) <= 0:
        problems.append("cross_namespace_probes must be > 0 (probes not exercised)")
    if report.get("unbound_name_probes", 0) <= 0:
        problems.append("unbound_name_probes must be > 0 (probes not exercised)")
    if report.get("agent_namespace_switch_probes", 0) <= 0:
        problems.append(
            "agent_namespace_switch_probes must be > 0 (probes not exercised)"
        )
    if report.get("trace_records", 0) <= 0:
        problems.append("trace_records must be > 0 (trace not recorded)")
    if report.get("trace_digest") != second.get("trace_digest"):
        problems.append("second run trace_digest differs (nondeterministic gate)")
    if report.get("contract_cases_passed") != second.get("contract_cases_passed"):
        problems.append("second run contract_cases_passed differs")

    failed = bool(problems)
    result = {
        "schema": RESULT_SCHEMA,
        "runner_schema": SCHEMA,
        "binary": args.binary,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "thresholds": {
            "min_contract_cases": args.min_contract_cases,
            "max_cross_namespace_accept": args.max_cross_namespace_accept,
            "max_unbound_name_accept": args.max_unbound_name_accept,
            "max_agent_switch_accept": args.max_agent_switch_accept,
            "max_determinism_diffs": args.max_determinism_diffs,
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
        "gate: per-principal namespaces OK (contract %d/%d = %.1f%%, "
        "cross_accept=%d unbound_accept=%d agent_switch_accept=%d "
        "cross_probes=%d unbound_probes=%d switch_probes=%d trace_records=%d)"
        % (
            report["contract_cases_passed"],
            report["contract_cases_total"],
            report["contract_cases_pass_pct"],
            report["cross_namespace_accept_count"],
            report["unbound_name_accept_count"],
            report["agent_namespace_switch_accept_count"],
            report["cross_namespace_probes"],
            report["unbound_name_probes"],
            report["agent_namespace_switch_probes"],
            report["trace_records"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
