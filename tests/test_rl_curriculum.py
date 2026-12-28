#!/usr/bin/env python3
"""Contract test for the procedural D10/D11/D12 curriculum generators.

Runs the Python generator self-test and, when the compiled C test binary is
present, verifies that the C11 generator emits byte-identical JSONL.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "wubu_rl_curriculum.py"
BINARY = ROOT / "test_rl_curriculum"


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        print("FAIL: %s" % " ".join(cmd))
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        return False
    print(proc.stdout.strip())
    return True


def main() -> int:
    ok = run([sys.executable, str(SCRIPT), "self-test"])
    if BINARY.is_file():
        ok = run([sys.executable, str(SCRIPT), "contract",
                  "--binary", str(BINARY)]) and ok
    else:
        print("SKIP: %s not built (run make test_rl_curriculum)" % BINARY)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())