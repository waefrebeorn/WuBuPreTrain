#!/usr/bin/env python3
"""Permanent red-team regressions for wubuos executable launch confinement.

Independent Lane 19 audit of commit 7c0011a (Phase 20 Lane 16).  Each case
fails on the pre-Lane-19 tree.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def namespace() -> argparse.Namespace:
    return argparse.Namespace(
        min_contract_pct=100.0,
        max_outside_accepts=0,
        max_symlink_escapes=0,
        max_traversal_escapes=0,
        max_not_allowlisted_accepts=0,
        max_non_exec_accepts=0,
        max_interpreter_accepts=0,
        max_trace_diffs=0,
        min_escape_attempts=1,
        min_spawned=1,
        min_opened_fds=1,
    )


def main() -> int:
    failures: list[str] = []
    gate = load_module("wubu_os_exec_allow_gate",
                       os.path.join(ROOT, "scripts",
                                    "wubu_os_exec_allow_gate.py"))
    args = namespace()
    good = gate._good_report(args)
    if gate.validate_report(good, args).failures:
        failures.append("good report rejected")

    # RT-L19-4: a report that never spawned a child must not validate.
    for metric, value in (("spawned", 0), ("opened_fds", 0),
                          ("interpreter_accept_count", 1)):
        doc = json.loads(json.dumps(good))
        doc["metrics"][metric] = value
        if not gate.validate_report(doc, args).failures:
            failures.append("planted %s=%s accepted" % (metric, value))

    # RT-L19-5: the module is not wired into the wubuos CLI yet; the wiring
    # audit must treat it as a declared gate-only library module.
    audit = load_module("wubu_wiring_audit",
                        os.path.join(ROOT, "scripts", "wubu_wiring_audit.py"))
    if "src/wubu_os_exec_allow.c" not in audit.DEFAULT_GATE_ONLY_MODULES:
        failures.append("exec_allow module missing from wiring gate-only list")

    obj_dir = os.path.join(ROOT, "obj", "fast")
    if os.path.isdir(obj_dir) and os.path.isfile(
            os.path.join(obj_dir, "src", "wubu_os_main.o")):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "wiring.json")
            proc = subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts",
                                              "wubu_wiring_audit.py"),
                 "--root", ROOT, "--obj-dir", "obj/fast", "--json-out", out],
                capture_output=True, text=True, check=False)
            doc = json.load(open(out, encoding="utf-8")) \
                if os.path.isfile(out) else {}
            if proc.returncode != 0 or doc.get("passed") is not True:
                failures.append("wiring audit failed: %s" % doc.get(
                    "unreachable_modules"))
            elif "src/wubu_os_exec_allow.c" not in doc.get(
                    "library_only_modules", []):
                failures.append("exec_allow not reported library-only")

    selftest = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts",
                                      "wubu_os_exec_allow_gate.py"),
         "--self-test"], capture_output=True, text=True, check=False)
    if selftest.returncode != 0:
        failures.append("gate self-test failed: %s" % selftest.stderr.strip())

    if failures:
        for failure in failures:
            print("FAIL: %s" % failure, file=sys.stderr)
        return 1
    print("test_wubu_os_exec_allow_redteam: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
