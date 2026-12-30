#!/usr/bin/env python3
"""Targeted gate: WuBuOS note provenance derivation-ancestry contract.

Runs test_wubu_os_note_prov_ancestry and fails on any violated numeric bar:

  * contract_cases_passed == 100%
  * ancestry_blocks >= 1               (blocked approvals/loads observed)
  * unapproved_before == 1             (audit saw the staged dangling child)
  * unapproved_after == 0              (audit clean once the chain is reviewed)
  * every planted fixture true         (quarantined, rejected, revoked
                                        derivation, tampered ancestor, reviewed
                                        chain load, audit tracking)
  * finite == true
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_note_prov_ancestry_gate"
RESULT_SCHEMA = "wubu.os_note_prov_ancestry_gate_result"

FIXTURES = (
    "quarantined_ancestor_blocked",
    "rejected_ancestor_blocked",
    "revoked_derivation_refused",
    "tampered_ancestor_blocked",
    "reviewed_chain_loads",
    "audit_tracks_unapproved",
)

REQUIRED_METRICS = (
    "contract_cases_passed",
    "ancestry_blocks",
    "unapproved_before",
    "unapproved_after",
    "finite",
)

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "runtime error:",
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
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            doc = _strict_loads(stripped)
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("schema") == SCHEMA:
            return doc
    return None


def validate_report(report, args):
    failures = []
    checks = []
    if not isinstance(report, dict):
        return ["gate report must be a JSON object"], checks
    if report.get("schema") != SCHEMA:
        failures.append("unexpected schema: %r" % (report.get("schema"),))
    metrics = report.get("metrics")
    fixtures = report.get("fixtures")
    if not isinstance(metrics, dict):
        failures.append("missing metrics")
        metrics = {}
    if not isinstance(fixtures, dict):
        failures.append("missing fixtures")
        fixtures = {}

    for key in REQUIRED_METRICS:
        if key not in metrics:
            failures.append("missing metric: %s" % key)
        elif key == "finite":
            if metrics[key] is not True:
                failures.append("finite metric must be true")
        elif not _is_finite_number(metrics[key]):
            failures.append("non-finite metric: %s=%r" % (key, metrics[key]))

    if _is_finite_number(metrics.get("contract_cases_passed")):
        passed = float(metrics["contract_cases_passed"]) >= args.min_contract_pct
        checks.append(("contract_cases_passed", metrics["contract_cases_passed"],
                       args.min_contract_pct, ">=", passed))
        if not passed:
            failures.append("contract cases below threshold")
    if _is_finite_number(metrics.get("ancestry_blocks")):
        passed = float(metrics["ancestry_blocks"]) >= args.min_ancestry_blocks
        checks.append(("ancestry_blocks", metrics["ancestry_blocks"],
                       args.min_ancestry_blocks, ">=", passed))
        if not passed:
            failures.append("no ancestry block observed")
    if _is_finite_number(metrics.get("unapproved_before")):
        passed = float(metrics["unapproved_before"]) >= args.min_unapproved_before
        checks.append(("unapproved_before", metrics["unapproved_before"],
                       args.min_unapproved_before, ">=", passed))
        if not passed:
            failures.append("audit did not count the dangling derived note")
    if _is_finite_number(metrics.get("unapproved_after")):
        passed = float(metrics["unapproved_after"]) <= args.max_unapproved_after
        checks.append(("unapproved_after", metrics["unapproved_after"],
                       args.max_unapproved_after, "<=", passed))
        if not passed:
            failures.append("audit still reports unreviewed ancestry after review")

    for key in FIXTURES:
        if key not in fixtures:
            failures.append("missing fixture: %s" % key)
        elif fixtures[key] is not True:
            failures.append("fixture not satisfied: %s=%r" % (key, fixtures[key]))
        else:
            checks.append(("fixture:" + key, True, True, "==", True))
    return failures, checks


def _good_report(args):
    return {
        "schema": SCHEMA,
        "metrics": {
            "contract_cases_passed": max(args.min_contract_pct, 100.0),
            "ancestry_blocks": max(args.min_ancestry_blocks, 1),
            "unapproved_before": max(args.min_unapproved_before, 1),
            "unapproved_after": 0,
            "finite": True,
        },
        "fixtures": {key: True for key in FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args)[0]:
        failures.append("good report unexpectedly failed")

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["metrics"]:
            doc["metrics"][path] = value
        else:
            doc["fixtures"][path] = value
        if not validate_report(doc, args)[0]:
            failures.append("planted failure not rejected: %s" % label)

    mutate("contract_cases_passed", args.min_contract_pct - 1.0, "contract cases")
    mutate("ancestry_blocks", 0, "no ancestry block")
    mutate("unapproved_before", 0, "dangling child not counted")
    mutate("unapproved_after", 1, "dangling child remains after review")
    mutate("finite", False, "non-finite report")
    mutate("quarantined_ancestor_blocked", False, "quarantine fixture")
    mutate("rejected_ancestor_blocked", False, "rejected fixture")
    mutate("revoked_derivation_refused", False, "revoked derivation fixture")
    mutate("tampered_ancestor_blocked", False, "tampered ancestor fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["ancestry_blocks"]
    if not validate_report(doc, args)[0]:
        failures.append("missing metric not rejected")

    if failures:
        for failure in failures:
            print("note-prov-ancestry gate self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("note-prov-ancestry gate self-test PASS: 10 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_os_note_prov_ancestry")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-contract-pct", type=float, default=100.0)
    parser.add_argument("--min-ancestry-blocks", type=float, default=1.0)
    parser.add_argument("--min-unapproved-before", type=float, default=1.0)
    parser.add_argument("--max-unapproved-after", type=float, default=0.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    failures = []
    metrics = {}
    fixtures = {}
    checks = []
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        failures.append("binary missing or not executable: %s" % binary)
    else:
        try:
            proc = subprocess.run([binary], capture_output=True, text=True,
                                  timeout=args.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            failures.append("failed to execute %s: %s" % (binary, exc))
        else:
            combined = proc.stdout + "\n" + proc.stderr
            for marker in SANITIZER_MARKERS:
                if marker in combined:
                    failures.append("sanitizer finding: %s" % marker)
            if proc.returncode != 0:
                failures.append("harness exited rc=%d" % proc.returncode)
            report = _parse_report(proc.stdout)
            if report is None:
                failures.append("no %s JSON report emitted" % SCHEMA)
            else:
                vfail, vchecks = validate_report(report, args)
                failures.extend(vfail)
                checks.extend(vchecks)
                metrics = report.get("metrics", {})
                fixtures = report.get("fixtures", {})
                if report.get("passed") is not True:
                    failures.append("report passed=false")

    passed = not failures
    if args.json_out:
        result = {
            "schema": RESULT_SCHEMA,
            "passed": passed,
            "metrics": metrics,
            "fixtures": fixtures,
            "checks": [list(c) for c in checks],
            "failures": failures,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
            handle.write("\n")

    if passed:
        print("note-prov-ancestry gate PASS: contract=%.2f%% blocks=%s "
              "unapproved_before=%s unapproved_after=%s" % (
                  float(metrics.get("contract_cases_passed", float("nan"))),
                  metrics.get("ancestry_blocks"),
                  metrics.get("unapproved_before"),
                  metrics.get("unapproved_after")))
        return 0
    for failure in failures:
        print("note-prov-ancestry gate FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
