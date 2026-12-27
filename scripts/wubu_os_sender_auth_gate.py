#!/usr/bin/env python3
"""WuBu gate: wubuos sender authentication for inter-agent messages.

Runs the test binary (test_wubu_os_sender_auth), parses its
WUBU_OS_SENDER_AUTH_GATE_JSON report and fails closed on any numeric bar:

  * forged_sender_accept_count == 0
  * replayed_message_accept_count == 0
  * unauthenticated_instruction_accept_count == 0
  * contract_cases_passed == 100%
  * at least one authenticated sender is accepted
  * deterministic decision trace reproduced across identical runs

Every threshold is a CLI flag; nothing is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_sender_auth_gate/1"
RESULT_SCHEMA = "wubu.os_sender_auth_gate_result/1"
MARKER = "WUBU_OS_SENDER_AUTH_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "contract_cases_passed",
    "contract_cases_total",
    "contract_cases_failed",
    "authenticated_accept_count",
    "forged_sender_probes",
    "forged_sender_accept_count",
    "replayed_message_probes",
    "replayed_message_accept_count",
    "unauthenticated_instruction_probes",
    "unauthenticated_instruction_accept_count",
    "unauthenticated_payload_reject_count",
    "deterministic_trace",
    "deterministic_trace_json",
    "trace_digest_hex",
    "finite",
)

BOOL_METRICS = ("deterministic_trace", "deterministic_trace_json", "finite")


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
        self.measurements = {}

    def check(self, name, value, threshold, op, passed):
        entry = {
            "name": name,
            "value": value,
            "threshold": threshold,
            "op": op,
            "passed": bool(passed),
        }
        self.checks.append(entry)
        if not passed:
            self.failures.append(entry)

    def summary(self):
        return {
            "schema": RESULT_SCHEMA,
            "ok": len(self.failures) == 0,
            "checks_total": len(self.checks),
            "checks_failed": len(self.failures),
            "failures": self.failures,
            "checks": self.checks,
            "measurements": self.measurements,
        }


def _atomic_write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".sender_auth_gate.",
                               suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="test binary path")
    parser.add_argument("--json-out", default=None, help="sealed JSON report")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-forged-accepts", type=int, default=0)
    parser.add_argument("--max-replayed-accepts", type=int, default=0)
    parser.add_argument("--max-unauthenticated-instruction-accepts",
                        type=int, default=0)
    parser.add_argument("--min-contract-pass-pct", type=float, default=100.0)
    parser.add_argument("--min-authenticated-accepts", type=int, default=1)
    args = parser.parse_args(argv)

    gate = Gate()

    if not os.path.isfile(args.binary):
        print("gate: binary not found: %s" % args.binary, file=sys.stderr)
        return 2

    try:
        proc = subprocess.run(
            [args.binary, "--gate"],
            capture_output=True,
            text=True,
            timeout=args.timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print("gate: binary timed out after %.1fs" % args.timeout,
              file=sys.stderr)
        return 2

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    sanitizer = _sanitizer_hit(combined)
    gate.check("sanitizer_clean", sanitizer, None, "none", sanitizer is None)
    gate.check("binary_exit_zero", proc.returncode, 0, "eq",
               proc.returncode == 0)

    report = _parse_report(proc.stdout or "")
    if report is None:
        print("gate: missing or malformed WUBU_OS_SENDER_AUTH_GATE_JSON",
              file=sys.stderr)
        print(combined[-2000:], file=sys.stderr)
        return 2

    gate.measurements = report
    gate.check("schema", report.get("schema"), SCHEMA, "eq",
               report.get("schema") == SCHEMA)

    missing = [name for name in REQUIRED_METRICS if name not in report]
    gate.check("required_metrics_present", missing, [], "empty",
               len(missing) == 0)

    for name in REQUIRED_METRICS:
        if name in BOOL_METRICS:
            gate.check(name, report.get(name), True, "eq",
                       report.get(name) is True)
        elif name == "trace_digest_hex":
            value = report.get(name)
            ok = (isinstance(value, str) and len(value) == 64 and
                  all(ch in "0123456789abcdef" for ch in value))
            gate.check(name, value, "64-char hex", "format", ok)
        else:
            value = report.get(name)
            gate.check(name + "_finite", value, None, "finite",
                       _is_finite_number(value))

    passed = report.get("contract_cases_passed")
    gate.check("contract_cases_passed", passed, args.min_contract_pass_pct,
               "ge", _is_finite_number(passed) and
               float(passed) >= args.min_contract_pass_pct)

    failed = report.get("contract_cases_failed")
    gate.check("contract_cases_failed", failed, 0, "eq",
               _is_finite_number(failed) and float(failed) == 0.0)

    forged = report.get("forged_sender_accept_count")
    gate.check("forged_sender_accept_count", forged,
               args.max_forged_accepts, "le",
               _is_finite_number(forged) and
               float(forged) <= args.max_forged_accepts)

    replayed = report.get("replayed_message_accept_count")
    gate.check("replayed_message_accept_count", replayed,
               args.max_replayed_accepts, "le",
               _is_finite_number(replayed) and
               float(replayed) <= args.max_replayed_accepts)

    unauth_instr = report.get("unauthenticated_instruction_accept_count")
    gate.check("unauthenticated_instruction_accept_count", unauth_instr,
               args.max_unauthenticated_instruction_accepts, "le",
               _is_finite_number(unauth_instr) and
               float(unauth_instr) <=
               args.max_unauthenticated_instruction_accepts)

    auth_accepts = report.get("authenticated_accept_count")
    gate.check("authenticated_accept_count", auth_accepts,
               args.min_authenticated_accepts, "ge",
               _is_finite_number(auth_accepts) and
               float(auth_accepts) >= args.min_authenticated_accepts)

    for name in ("forged_sender_probes", "replayed_message_probes",
                 "unauthenticated_instruction_probes"):
        value = report.get(name)
        gate.check(name + "_positive", value, 1, "ge",
                   _is_finite_number(value) and float(value) >= 1.0)

    result = gate.summary()
    if args.json_out:
        _atomic_write_json(args.json_out, result)

    if not result["ok"]:
        print(json.dumps(result, indent=2, sort_keys=True))
        print("gate: FAILED (%d checks)" % len(gate.failures),
              file=sys.stderr)
        return 1

    print("gate: OK (%d checks) contract=%.2f%% forged_accepts=0 "
          "replay_accepts=0 unauth_instruction_accepts=0" %
          (len(gate.checks), float(passed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
