#!/usr/bin/env python3
"""Regression tests for scripts/wubu_dory_ripper.py self-test hygiene.

Confirmed weakness (Phase 20 Lane 7): the offline self-test left the
``<out>.journal`` sidecar (and therefore the created parent directory) behind,
modifying the working tree.  It must clean up everything it created while
leaving a pre-existing output untouched.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "wubu_dory_ripper.py"
DEFAULT_BIN = ROOT / "wubu_fast"


def _run_self_test(binary: Path, out_path: Path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--offline-self-test",
         "--wubu-bin", str(binary), "--out", str(out_path)],
        capture_output=True, text=True, cwd=ROOT, timeout=300)


def test_cleans_up_created_artifacts(binary: Path) -> bool:
    parent = Path(tempfile.mkdtemp(prefix="wubu_dory_reg_"))
    try:
        target = parent / "nested" / "ckpt.wubu"
        proc = _run_self_test(binary, target)
        if proc.returncode != 0 or "status=PASS" not in proc.stdout:
            print("FAIL: self-test did not pass\n%s\n%s" %
                  (proc.stdout, proc.stderr))
            return False
        leftovers = sorted(p.name for p in parent.rglob("*"))
        if leftovers:
            print("FAIL: self-test left artifacts behind: %s" % leftovers)
            return False
        print("dory ripper self-test cleanup OK")
        return True
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def test_preserves_preexisting_output(binary: Path) -> bool:
    parent = Path(tempfile.mkdtemp(prefix="wubu_dory_reg_"))
    try:
        target = parent / "ckpt.wubu"
        target.write_bytes(b"preexisting-sentinel")
        proc = _run_self_test(binary, target)
        if proc.returncode != 0:
            print("FAIL: self-test failed with pre-existing out\n%s" % proc.stderr)
            return False
        if not target.exists() or target.stat().st_size == 0:
            print("FAIL: self-test deleted a pre-existing output file")
            return False
        print("dory ripper self-test preserves pre-existing output OK")
        return True
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def main() -> int:
    binary = DEFAULT_BIN
    if not binary.is_file():
        print("SKIP: %s not built (run make wubu_fast)" % binary)
        return 0
    ok = test_cleans_up_created_artifacts(binary)
    ok = test_preserves_preexisting_output(binary) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())