#!/usr/bin/env python3
"""Regression checks for the Arm-8 async training gate.

Covers the defects found in the first gate revision:
  * the EF banner check must require ef=on, not just the generic [WuBu ASYNC] tag;
  * --async-stale-decay and --async-grad-clip must be exercised and verified;
  * staleness dropping must not pass when every update is dropped;
  * BPC deltas are part of the tolerance check.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE = REPO_ROOT / "scripts" / "wubu_async_train_gate.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("wubu_async_train_gate", GATE)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class AsyncTrainGateTest(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(GATE), *args],
            capture_output=True, text=True, check=False,
        )

    def _good_stub(self, directory: Path) -> Path:
        stub = directory / "stub_good.py"
        stub.write_text(_load_gate().STUB_TEMPLATE.replace("__DEFECT__", repr("good")))
        stub.chmod(0o755)
        return stub

    def test_self_test_rejects_planted_defects(self) -> None:
        completed = self._run("--self-test")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("ASYNC_GATE_SELFTEST pass=6/6", completed.stdout)
        for defect in ("ef", "dropall", "decay", "clip", "bpc"):
            self.assertNotIn(f"self-test case {defect} failed", completed.stderr)

    def test_gate_result_document_has_explicit_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stub = self._good_stub(Path(td))
            completed = self._run("--binary", str(stub), "--steps", "5")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        data = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertTrue(data["passed"])
        for key in (
            "async_banner_ef_off",
            "async_ef_banner_on",
            "staleness_discard_active",
            "stale_decay_active",
            "grad_clip_active",
            "bpc_within_tolerance",
            "train_within_tolerance",
        ):
            self.assertIn(key, data["checks"])
        self.assertEqual(data["stale_delay2_max1_dropped"], 1)
        self.assertEqual(data["stale_delay2_max1_steps_applied"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
