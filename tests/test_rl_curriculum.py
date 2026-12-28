#!/usr/bin/env python3
"""Contract test for the procedural D10/D11/D12 curriculum generators.

Runs the Python generator self-test and, when the compiled C test binary is
present, verifies that the C11 generator emits byte-identical JSONL.

Also guards the exhaustion contract: when the finite prompt space cannot
satisfy ``n_items`` the Python mirror must fail closed (raise / non-zero exit)
exactly like the C11 generator, never silently emit a truncated curriculum.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "wubu_rl_curriculum.py"
BINARY = ROOT / "test_rl_curriculum"
EXHAUSTION_ARGS = ["--seed", "0", "--n-items", "32", "--value-max", "1",
                   "--families", "1"]


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        print("FAIL: %s" % " ".join(cmd))
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        return False
    print(proc.stdout.strip())
    return True


def run_expect_fail(cmd, needle):
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    combined = proc.stdout + proc.stderr
    if proc.returncode == 0:
        print("FAIL: expected non-zero exit (silent truncation): %s"
              % " ".join(cmd))
        print(proc.stdout)
        return False
    if needle and needle not in combined:
        print("FAIL: missing %r in failure output: %s" % (needle, combined))
        return False
    print("exhaustion contract OK (%s)" % (needle or "non-zero"))
    return True


def exhaustion_contract() -> bool:
    ok = run_expect_fail(
        [sys.executable, str(SCRIPT), "generate"] + EXHAUSTION_ARGS,
        "exhausted")
    if BINARY.is_file():
        out_path = ROOT / "obj" / "rl_curriculum_exhaustion.jsonl"
        if out_path.exists():
            out_path.unlink()
        ok = run_expect_fail(
            [str(BINARY), "--emit-jsonl", str(out_path)] + EXHAUSTION_ARGS,
            "") and ok
        if out_path.exists():
            print("FAIL: C generator wrote a truncated JSONL on exhaustion")
            return False
    return ok


def main() -> int:
    ok = run([sys.executable, str(SCRIPT), "self-test"])
    if BINARY.is_file():
        ok = run([sys.executable, str(SCRIPT), "contract",
                  "--binary", str(BINARY)]) and ok
    else:
        print("SKIP: %s not built (run make test_rl_curriculum)" % BINARY)
    ok = exhaustion_contract() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())