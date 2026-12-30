#!/usr/bin/env python3
"""Host parity gate for the pure device math shared by the CUDA/HIP kernels.

This gate never launches a CUDA or HIP kernel. It runs the host parity binary
that links src/wubu_gpu_kernel_math.h (the exact arithmetic the .cu/.hip
kernels call) against the CPU reference in src/wubu_gpu_backend.c, and it also
checks the source contract:

  * both device sources include the shared header and call its helpers,
  * the device sources are not part of the host build, so nothing here claims
    a nvcc/hipcc compile or device execution happened.

Thresholds are CLI-overridable (defaults: max_abs < 1e-6, SNR >= 60 dB) and
match tests/test_wubu_gpu_backend.c. Emits one strict JSON document.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = "wubu.gpu_kernel_parity_gate/1"
PARITY_LINE_RE = re.compile(
    r"^\[parity\]\s+(?P<name>.+?)\s+max_abs=(?P<max_abs>\S+)\s+snr=(?P<snr>\S+)\s+dB\s*$"
)
SUMMARY_RE = re.compile(
    r"^\[parity\]\s+summary\s+cases=(?P<cases>\d+)\s+worst_max_abs=(?P<worst_abs>\S+)\s+"
    r"worst_snr=(?P<worst_snr>\S+)\s+dB"
)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _parse_float(token):
    if token.lower() in ("inf", "infinity"):
        return math.inf
    return float(token)


def _run(cmd, timeout):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


HOST_SOURCE_VARS = ("SRCS", "TEST_EXTRA_SRCS", "WUBU_HOST_SRCS")
DEVICE_SOURCES = ("wubu_gpu_kernels.cu", "wubu_gpu_kernels.hip")
HOST_COMPILER_RE = re.compile(r"^(?:\$\((?:CC|CXX)\)|\$\(FASTCC\)|gcc|g\+\+|cc|clang|clang\+\+)(?:\s|$)")
NVCC_COMPILER_RE = re.compile(r"^\$\(WUBU_NVCC\)(?:\s|$)")


def _logical_makefile_lines(lines):
    out, cur = [], ""
    for raw in lines:
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            cur += stripped[:-1] + " "
        else:
            out.append(cur + stripped)
            cur = ""
    if cur:
        out.append(cur)
    return out


def _device_source_contract(makefile: str):
    """The device sources must never be compiled by the host C toolchain.

    The Makefile legitimately names `src/wubu_gpu_kernels.cu` as the target of
    the `$(WUBU_NVCC)` rule, and `wubu_gpu_kernels` appears inside
    `WUBU_CUDA_KERNEL_OBJ`. What must not happen is the device source landing
    in a host source list (`SRCS`, `TEST_EXTRA_SRCS`) or being compiled by
    `$(CC)`/`gcc`, which would silently build the kernels without nvcc.
    """
    lines = makefile.splitlines()
    logical = _logical_makefile_lines(lines)

    host_var_hits = []
    for line in logical:
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:+?]?=\s*(.*)$", line)
        if not m:
            continue
        var, rhs = m.group(1), m.group(2)
        if var not in HOST_SOURCE_VARS:
            continue
        for src in DEVICE_SOURCES:
            if src in rhs:
                host_var_hits.append("%s:=%s" % (var, rhs.strip()))

    cc_device_builds = []
    nvcc_device_builds = []
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not any(src in stripped for src in DEVICE_SOURCES):
            continue
        if raw.startswith("\t"):
            if HOST_COMPILER_RE.match(stripped):
                cc_device_builds.append(stripped)
            elif NVCC_COMPILER_RE.match(stripped):
                nvcc_device_builds.append(stripped)
            continue
        m = re.match(r"^([^:=]+):(?!=)(.*)$", stripped)
        if not m or not any(src in m.group(2) for src in DEVICE_SOURCES):
            continue
        j = idx + 1
        while j < len(lines) and (not lines[j].strip() or lines[j].startswith("\t")):
            recipe = lines[j].strip()
            if recipe and not recipe.startswith("#"):
                if HOST_COMPILER_RE.match(recipe):
                    cc_device_builds.append(recipe)
                elif NVCC_COMPILER_RE.match(recipe):
                    nvcc_device_builds.append(recipe)
            j += 1

    ok = (not host_var_hits) and (not cc_device_builds) and bool(nvcc_device_builds)
    return {
        "ok": ok,
        "host_source_lists": host_var_hits,
        "host_compiler_builds": cc_device_builds,
        "nvcc_builds": nvcc_device_builds,
    }


def _source_contract(root: Path):
    checks = []

    header = root / "src" / "wubu_gpu_kernel_math.h"
    checks.append({"id": "shared_header_exists", "ok": header.is_file()})

    for name in ("wubu_gpu_kernels.cu", "wubu_gpu_kernels.hip"):
        path = root / "src" / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        includes = '#include "wubu_gpu_kernel_math.h"' in text
        calls = len(re.findall(r"wubu_kmath_[A-Za-z0-9_]+", text))
        checks.append({
            "id": "kernel_includes_shared_math:" + name,
            "ok": bool(includes and calls >= 10),
            "calls": calls,
        })

    makefile = (root / "Makefile").read_text(encoding="utf-8")
    checks.append({
        "id": "device_sources_not_in_host_build",
        **_device_source_contract(makefile),
    })

    for rel in ("src/wubu_gpu_kernel_math.h", "tests/test_wubu_gpu_kernel_parity.c",
                "scripts/wubu_gpu_kernel_parity_gate.py", "docs/GPU_KERNEL_PARITY.md"):
        stem = Path(rel).name
        checks.append({
            "id": "timeless_name:" + rel,
            "ok": re.search(r"(?:^|[._-])v\d+(?:[._-]|$)", stem) is None
                  and re.search(r"\d+\.\d+", stem) is None,
        })

    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wubu_gpu_kernel_parity")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--max-abs", type=float, default=1e-6)
    parser.add_argument("--min-snr-db", type=float, default=60.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    binary = args.binary
    if not os.path.isabs(binary):
        binary = str(root / binary)

    checks = []
    failures = []
    entries = []
    summary = None
    stdout = ""
    stderr = ""
    rc = None

    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        failures.append("parity binary missing or not executable: %s" % binary)
    else:
        rc, stdout, stderr = _run([binary], args.timeout)
        if rc is None:
            failures.append("parity binary failed to run: %s" % stderr)
        else:
            checks.append({"id": "binary_exit_zero", "ok": rc == 0, "rc": rc})
            if rc != 0:
                failures.append("parity binary exited rc=%s" % rc)

    for line in stdout.splitlines():
        m = PARITY_LINE_RE.match(line.strip())
        if m:
            try:
                max_abs = _parse_float(m.group("max_abs"))
                snr = _parse_float(m.group("snr"))
            except ValueError:
                failures.append("unparseable parity line: %s" % line)
                continue
            ok = (max_abs < args.max_abs) and (snr >= args.min_snr_db)
            entries.append({
                "name": m.group("name"),
                "max_abs": None if math.isinf(max_abs) else max_abs,
                "snr_db": None if math.isinf(snr) else snr,
                "ok": ok,
            })
            if not ok:
                failures.append(
                    "case %s missed gate (max_abs=%s, snr=%s dB)"
                    % (m.group("name"), m.group("max_abs"), m.group("snr"))
                )
            continue
        s = SUMMARY_RE.match(line.strip())
        if s:
            summary = {
                "cases": int(s.group("cases")),
                "worst_max_abs": _parse_float(s.group("worst_abs")),
                "worst_snr_db": _parse_float(s.group("worst_snr")),
            }

    if not entries:
        failures.append("no [parity] result lines parsed from binary output")
    if summary is None:
        failures.append("no [parity] summary line parsed from binary output")
    elif summary["cases"] != len(entries):
        failures.append(
            "summary case count %d != parsed %d" % (summary["cases"], len(entries))
        )

    for check in _source_contract(root):
        checks.append(check)
        if not check["ok"]:
            failures.append("source contract failed: %s" % check["id"])

    result = {
        "schema": SCHEMA,
        "ok": not failures,
        "binary": binary,
        "gates": {"max_abs_lt": args.max_abs, "min_snr_db": args.min_snr_db},
        "summary": {
            "cases": summary["cases"] if summary else 0,
            "worst_max_abs": (None if (summary is None or math.isinf(summary["worst_max_abs"]))
                              else summary["worst_max_abs"]),
            "worst_snr_db": (None if (summary is None or math.isinf(summary["worst_snr_db"]))
                             else summary["worst_snr_db"]),
        },
        "entries": entries,
        "checks": checks,
        "failures": failures,
        "device_execution_performed": False,
    }

    payload = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")

    print(payload)
    if not result["ok"]:
        for failure in failures:
            sys.stderr.write("[FAIL] %s\n" % failure)
        return 1
    worst_max_abs = result["summary"]["worst_max_abs"]
    worst_snr = result["summary"]["worst_snr_db"]
    print("[PASS] GPU kernel math host parity: %d cases, max_abs=%s, snr=%s dB" % (
        result["summary"]["cases"],
        "0.000e+00" if worst_max_abs is None else "%.3e" % worst_max_abs,
        "inf" if worst_snr is None else "%.2f" % worst_snr,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
