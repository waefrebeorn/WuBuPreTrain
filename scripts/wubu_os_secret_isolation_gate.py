#!/usr/bin/env python3
"""WuBu Gate: wubuos secret and credential isolation.

Runs the C contract suite (test_wubu_os_secret_isolation) twice, parses its
WUBU_OS_SECRET_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * secret_leak_accept_count == 0
  * unredacted_secret_accept_count == 0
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

SCHEMA = "wubu.os_secret_isolation_gate/1"
RESULT_SCHEMA = "wubu.os_secret_isolation_gate_result/1"
MARKER = "WUBU_OS_SECRET_GATE_JSON "
REGRESS_MARKER = "WUBU_OS_SECRET_REGRESS_JSON "
REGRESS_REQUIRED = (
    "variants_probed",
    "variants_leaked",
    "basic_auth_probes",
    "basic_auth_leaked",
    "ebuf_probes",
    "ebuf_residual_bytes",
    "clean_probes",
    "clean_mangled",
)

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
    "secret_leak_probes",
    "secret_leak_accept_count",
    "unredacted_secret_probes",
    "unredacted_secret_accept_count",
    "redactions_applied",
    "unregistered_path_probes",
    "unregistered_path_denied",
    "trace_records",
    "trace_digest",
    "determinism_diffs",
    "finite",
)

REQUIRED_FIXTURES = (
    "cfg_valid",
    "authority_required",
    "register_ok",
    "tool_result_redacted",
    "env_dump_redacted",
    "file_read_redacted",
    "encoded_forms_redacted",
    "unregistered_path_denied",
    "guard_fails_closed",
    "safe_copy_redacts",
    "guard_allows_clean",
    "overflow_fails_closed",
    "registry_bounds",
    "trace_chained",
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


def run_regress_binary(binary: str) -> dict:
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
        if candidate.startswith(REGRESS_MARKER):
            line = candidate[len(REGRESS_MARKER):].strip()
    if not line:
        raise GateError("missing %s line in output" % REGRESS_MARKER)
    try:
        report = json.loads(line)
    except json.JSONDecodeError as exc:
        raise GateError("invalid regression report JSON: %s" % exc) from exc
    if not isinstance(report, dict):
        raise GateError("regression report root must be a JSON object")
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
        "secret_leak_probes",
        "secret_leak_accept_count",
        "unredacted_secret_probes",
        "unredacted_secret_accept_count",
        "redactions_applied",
        "unregistered_path_probes",
        "unregistered_path_denied",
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


def validate_regress(report: dict, args) -> list[str]:
    problems: list[str] = []
    for key in REGRESS_REQUIRED:
        if key not in report:
            problems.append("missing regression metric: %s" % key)
    if problems:
        return problems
    for key in REGRESS_REQUIRED:
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append("regression %s must be a non-negative integer" % key)
    if problems:
        return problems
    if report["variants_probed"] <= 0:
        problems.append("regression variants_probed must be > 0")
    if report["basic_auth_probes"] <= 0:
        problems.append("regression basic_auth_probes must be > 0")
    if report["ebuf_probes"] <= 0:
        problems.append("regression ebuf_probes must be > 0")
    if report["clean_probes"] <= 0:
        problems.append("regression clean_probes must be > 0")
    if report["variants_leaked"] > args.max_variants_leaked:
        problems.append(
            "regression variants_leaked %d > %d"
            % (report["variants_leaked"], args.max_variants_leaked)
        )
    if report["basic_auth_leaked"] > args.max_basic_auth_leaked:
        problems.append(
            "regression basic_auth_leaked %d > %d"
            % (report["basic_auth_leaked"], args.max_basic_auth_leaked)
        )
    if report["ebuf_residual_bytes"] > args.max_ebuf_residual_bytes:
        problems.append(
            "regression ebuf_residual_bytes %d > %d"
            % (report["ebuf_residual_bytes"], args.max_ebuf_residual_bytes)
        )
    if report["clean_mangled"] > args.max_clean_mangled:
        problems.append(
            "regression clean_mangled %d > %d"
            % (report["clean_mangled"], args.max_clean_mangled)
        )
    if report.get("passed") is not True:
        problems.append("regression passed must be true")
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_secret_isolation")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--min-contract-cases", type=int, default=1)
    parser.add_argument("--max-secret-leak-accept", type=int, default=0)
    parser.add_argument("--max-unredacted-secret-accept", type=int, default=0)
    parser.add_argument("--max-determinism-diffs", type=int, default=0)
    parser.add_argument("--min-contract-pass-pct", type=float, default=100.0)
    parser.add_argument("--regress-binary", default=None)
    parser.add_argument("--max-variants-leaked", type=int, default=0)
    parser.add_argument("--max-basic-auth-leaked", type=int, default=0)
    parser.add_argument("--max-ebuf-residual-bytes", type=int, default=0)
    parser.add_argument("--max-clean-mangled", type=int, default=0)
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    try:
        report = run_binary(args.binary)
        second = run_binary(args.binary)
        regress_report = None
        if args.regress_binary:
            regress_report = run_regress_binary(args.regress_binary)
    except GateError as exc:
        print("gate ERROR: %s" % exc, file=sys.stderr)
        return 1

    problems = validate_report(report, args.min_contract_cases)
    if report.get("secret_leak_accept_count", 1) > args.max_secret_leak_accept:
        problems.append(
            "secret_leak_accept_count %s > %d"
            % (report["secret_leak_accept_count"], args.max_secret_leak_accept)
        )
    if (
        report.get("unredacted_secret_accept_count", 1)
        > args.max_unredacted_secret_accept
    ):
        problems.append(
            "unredacted_secret_accept_count %s > %d"
            % (
                report["unredacted_secret_accept_count"],
                args.max_unredacted_secret_accept,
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
    if report.get("secret_leak_probes", 0) <= 0:
        problems.append("secret_leak_probes must be > 0 (probes not exercised)")
    if report.get("unredacted_secret_probes", 0) <= 0:
        problems.append("unredacted_secret_probes must be > 0 (probes not exercised)")
    if report.get("unregistered_path_probes", 0) <= 0:
        problems.append("unregistered_path_probes must be > 0 (probes not exercised)")
    if report.get("trace_digest") != second.get("trace_digest"):
        problems.append("second run trace_digest differs (nondeterministic gate)")
    if report.get("contract_cases_passed") != second.get("contract_cases_passed"):
        problems.append("second run contract_cases_passed differs")
    if regress_report is not None:
        problems.extend(validate_regress(regress_report, args))

    failed = bool(problems)
    result = {
        "schema": RESULT_SCHEMA,
        "runner_schema": SCHEMA,
        "binary": args.binary,
        "regress_binary": args.regress_binary,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "thresholds": {
            "min_contract_cases": args.min_contract_cases,
            "max_secret_leak_accept": args.max_secret_leak_accept,
            "max_unredacted_secret_accept": args.max_unredacted_secret_accept,
            "max_determinism_diffs": args.max_determinism_diffs,
            "min_contract_pass_pct": args.min_contract_pass_pct,
            "max_variants_leaked": args.max_variants_leaked,
            "max_basic_auth_leaked": args.max_basic_auth_leaked,
            "max_ebuf_residual_bytes": args.max_ebuf_residual_bytes,
            "max_clean_mangled": args.max_clean_mangled,
        },
        "metrics": report,
        "regress": regress_report,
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
        "gate: secret isolation OK (contract %d/%d = %.1f%%, "
        "secret_leak_accept=%d unredacted_secret_accept=%d "
        "redactions=%d unregistered_denied=%d/%d trace_records=%d)"
        % (
            report["contract_cases_passed"],
            report["contract_cases_total"],
            report["contract_cases_pass_pct"],
            report["secret_leak_accept_count"],
            report["unredacted_secret_accept_count"],
            report["redactions_applied"],
            report["unregistered_path_denied"],
            report["unregistered_path_probes"],
            report["trace_records"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
