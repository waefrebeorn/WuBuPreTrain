#!/usr/bin/env python3
"""WuBu wizard teacher-shard validation gate.

Creates temporary safetensors shards (one clean control plus planted malformed
manifests/value payloads), drives `./test_wizard_shard --validate` for each,
and fails closed unless:

  * the clean control is accepted (structural + streaming finite scan), and
  * every planted bad case is rejected with the expected validation counter
    (duplicate_names, overlapping_spans, out_of_bounds_spans, nan_values,
    inf_values, or malformed manifest rejection).

The test binary's own full regression run is also executed and its JSON
summary must report zero failures.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

SCHEMA = "wubu.wizard_shard_gate"
VALIDATE_MARKER = "WUBU_WIZARD_SHARD_VALIDATE_JSON "
UNIT_MARKER = "WUBU_WIZARD_SHARD_GATE_JSON "
SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)


def fail(message: str) -> "NoReturn":
    sys.stderr.write("wubu_wizard_shard_gate: FAIL: %s\n" % message)
    raise SystemExit(1)


def _reject_constant(token: str):
    raise ValueError("non-finite JSON constant: " + token)


def strict_loads(payload: str):
    return json.loads(payload, parse_constant=_reject_constant)


def parse_marker(output: str, marker: str):
    for line in output.splitlines():
        index = line.find(marker)
        if index < 0:
            continue
        try:
            return strict_loads(line[index + len(marker):].strip())
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def sanitizer_hit(text: str):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def write_raw_shard(path: str, header: str, payload: bytes) -> int:
    raw_header = header.encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw_header)))
        handle.write(raw_header)
        handle.write(payload)
    return len(raw_header)


def write_shard(path: str, tensor_name: str, dtype: str, shape,
                offsets, payload: bytes) -> int:
    entry = {
        "dtype": dtype,
        "shape": list(shape),
        "data_offsets": list(offsets),
    }
    header = json.dumps({tensor_name: entry}, separators=(",", ":"))
    return write_raw_shard(path, header, payload)


def f32_bytes(values) -> bytes:
    return struct.pack("<%df" % len(values), *values)


def run_validate(binary: str, path: str, extra_args):
    cmd = [binary, "--validate", path] + list(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    hit = sanitizer_hit(proc.stdout + proc.stderr)
    if hit:
        fail("sanitizer marker %r while validating %s" % (hit, path))
    report = parse_marker(proc.stdout, VALIDATE_MARKER)
    if report is None:
        fail("missing validation JSON for %s (rc=%d, stderr=%s)"
             % (path, proc.returncode, proc.stderr.strip()))
    if report.get("schema") != "wubu.wizard_shard.validate":
        fail("unexpected validation schema for %s: %r" % (path, report.get("schema")))
    for key in ("tensors_checked", "duplicate_names", "overlapping_spans",
                "out_of_bounds_spans", "values_scanned", "nan_values",
                "inf_values", "header_bytes"):
        if not is_int(report.get(key)) or report[key] < 0:
            fail("invalid counter %s=%r for %s" % (key, report.get(key), path))
    if not isinstance(report.get("accepted"), bool) or not isinstance(report.get("ok"), bool):
        fail("non-boolean accepted/ok for %s" % path)
    accepted = proc.returncode == 0 and report["accepted"] is True
    return accepted, proc.returncode, report


def build_cases(workdir: str):
    cases = []

    clean_payload = f32_bytes([1.0, 2.0, 3.0, 4.0])
    clean_path = os.path.join(workdir, "clean.safetensors")
    clean_header_len = write_shard(
        clean_path, "a", "F32", [4], [0, 16], clean_payload)
    cases.append({
        "name": "clean_control",
        "path": clean_path,
        "extra_args": ["--require-finite"],
        "expect_accept": True,
        "counter": None,
    })

    dup_header = (
        '{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},'
        '"a":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}'
    )
    dup_path = os.path.join(workdir, "duplicate_names.safetensors")
    write_raw_shard(dup_path, dup_header, b"\x00" * 32)
    cases.append({
        "name": "duplicate_names",
        "path": dup_path,
        "extra_args": [],
        "expect_accept": False,
        "counter": "duplicate_names",
    })

    overlap_header = (
        '{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},'
        '"b":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}'
    )
    overlap_path = os.path.join(workdir, "overlapping_spans.safetensors")
    write_raw_shard(overlap_path, overlap_header, b"\x00" * 16)
    cases.append({
        "name": "overlapping_spans",
        "path": overlap_path,
        "extra_args": [],
        "expect_accept": False,
        "counter": "overlapping_spans",
    })

    truncated_path = os.path.join(workdir, "truncated_payload.safetensors")
    write_shard(truncated_path, "a", "F32", [4], [0, 16], b"\x00" * 8)
    cases.append({
        "name": "truncated_payload",
        "path": truncated_path,
        "extra_args": [],
        "expect_accept": False,
        "counter": "out_of_bounds_spans",
    })

    cases.append({
        "name": "oversized_header",
        "path": clean_path,
        "extra_args": ["--max-header-bytes", str(max(0, clean_header_len - 1))],
        "expect_accept": False,
        "counter": None,
    })

    for name, value, counter in (
        ("nan_value", float("nan"), "nan_values"),
        ("posinf_value", float("inf"), "inf_values"),
        ("neginf_value", float("-inf"), "inf_values"),
    ):
        path = os.path.join(workdir, name + ".safetensors")
        write_shard(path, "a", "F32", [4], [0, 16],
                    f32_bytes([1.0, value, 3.0, 4.0]))
        cases.append({
            "name": name,
            "path": path,
            "extra_args": ["--require-finite"],
            "expect_accept": False,
            "counter": counter,
        })

    bad_dtype_path = os.path.join(workdir, "bad_dtype_size.safetensors")
    write_shard(bad_dtype_path, "a", "BF16", [3], [0, 4], b"\x00" * 4)
    cases.append({
        "name": "bad_dtype_size",
        "path": bad_dtype_path,
        "extra_args": [],
        "expect_accept": False,
        "counter": None,
    })

    overflow_path = os.path.join(workdir, "shape_overflow.safetensors")
    write_raw_shard(
        overflow_path,
        '{"a":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}}',
        b"",
    )
    cases.append({
        "name": "shape_offset_overflow",
        "path": overflow_path,
        "extra_args": [],
        "expect_accept": False,
        "counter": None,
    })

    return cases


def run_unit_binary(binary: str):
    proc = subprocess.run([binary], capture_output=True, text=True)
    hit = sanitizer_hit(proc.stdout + proc.stderr)
    if hit:
        fail("sanitizer marker %r in unit run" % hit)
    summary = parse_marker(proc.stdout, UNIT_MARKER)
    if summary is None:
        fail("missing unit-test JSON (rc=%d, stderr=%s)"
             % (proc.returncode, proc.stderr.strip()))
    if summary.get("schema") != "wubu.wizard_shard_gate":
        fail("unexpected unit-test schema: %r" % (summary.get("schema"),))
    if proc.returncode != 0 or summary.get("checks_failed") != 0:
        fail("unit test run failed: %r" % (summary,))
    for key in ("clean_roundtrip_ok", "duplicate_names_rejected",
                "overlapping_spans_rejected", "truncated_payload_rejected",
                "oversized_header_rejected", "nonfinite_values_rejected",
                "malformed_arithmetic_rejected"):
        if summary.get(key) is not True:
            fail("unit test section %s did not pass" % key)
    return summary


def validate_result_for_case(case, accepted, report):
    if accepted != case["expect_accept"]:
        fail("%s: accepted=%s expected=%s (report=%r)"
             % (case["name"], accepted, case["expect_accept"], report))
    if not case["expect_accept"]:
        if report.get("accepted") is not False or report.get("ok") is not False:
            fail("%s: rejection must set accepted=false and ok=false" % case["name"])
    counter = case.get("counter")
    if counter is not None and report.get(counter, 0) < 1:
        fail("%s: expected %s >= 1, got %r"
             % (case["name"], counter, report.get(counter)))
    if case["name"] == "clean_control":
        if report.get("values_scanned") != 4:
            fail("clean control did not scan all values: %r"
                 % report.get("values_scanned"))
        if report.get("nan_values") != 0 or report.get("inf_values") != 0:
            fail("clean control reported non-finite values")
        if report.get("duplicate_names") != 0 or report.get("overlapping_spans") != 0:
            fail("clean control reported structural violations")
        if report.get("out_of_bounds_spans") != 0:
            fail("clean control reported out-of-bounds spans")


def run_gate(args):
    if not os.path.isfile(args.binary):
        fail("missing test binary %s (build with `make test_wizard_shard`)" % args.binary)

    unit_summary = run_unit_binary(args.binary)
    rows = []
    with tempfile.TemporaryDirectory(prefix="wubu_wizard_shard_gate_") as workdir:
        cases = build_cases(workdir)
        for case in cases:
            accepted, rc, report = run_validate(
                args.binary, case["path"], case["extra_args"])
            validate_result_for_case(case, accepted, report)
            rows.append({
                "name": case["name"],
                "expect_accept": case["expect_accept"],
                "accepted": accepted,
                "exit_code": rc,
                "report": report,
            })

    aggregate = {
        "duplicate_names": sum(r["report"]["duplicate_names"] for r in rows),
        "overlapping_spans": sum(r["report"]["overlapping_spans"] for r in rows),
        "out_of_bounds_spans": sum(r["report"]["out_of_bounds_spans"] for r in rows),
        "values_scanned": sum(r["report"]["values_scanned"] for r in rows),
        "nan_values": sum(r["report"]["nan_values"] for r in rows),
        "inf_values": sum(r["report"]["inf_values"] for r in rows),
    }
    result = {
        "schema": SCHEMA,
        "passed": True,
        "binary": args.binary,
        "unit_checks_total": unit_summary.get("checks_total"),
        "unit_checks_passed": unit_summary.get("checks_passed"),
        "cases_total": len(rows),
        "cases_ok": len(rows),
        "aggregate": aggregate,
        "cases": rows,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(result, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="run the planted-shard self-test gate")
    parser.add_argument("--binary", default="./test_wizard_shard",
                        help="path to the compiled test_wizard_shard binary")
    parser.add_argument("--json-out", default=None,
                        help="optional path for the full JSON result")
    args = parser.parse_args()
    if not args.self_test:
        parser.print_usage(sys.stderr)
        sys.stderr.write("wubu_wizard_shard_gate: pass --self-test\n")
        return 2
    return run_gate(args)


if __name__ == "__main__":
    raise SystemExit(main())