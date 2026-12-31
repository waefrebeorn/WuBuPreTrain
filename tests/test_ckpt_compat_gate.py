#!/usr/bin/env python3
"""Regression tests for the Gate FH checkpoint-compatibility gate.

The reviewer found four defects in the original Gate FH:
1. its live/archive paths were host-specific and absence made it pass (skip),
2. the load predicate accepted partial loads (112/114 matched `0 newly initialized`),
3. README claimed a non-existent `smoke.sh` fail-closed gate,
4. the committed gate never asserted the Lorentz-on round trip.

These tests fail on the pre-fix tree and pin the fixes.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_predicate():
    spec = importlib.util.spec_from_file_location(
        "wubu_ckpt_load_predicate",
        REPO_ROOT / "scripts" / "wubu_ckpt_load_predicate.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREDICATE = load_predicate()


def gate_fh_body() -> str:
    script = (REPO_ROOT / "scripts" / "wubu_regression_eval.sh").read_text(encoding="utf-8")
    start = script.index("gate_FH() {")
    end = script.index("\ngate_EA() {", start)
    return script[start:end]


class CheckpointLoadPredicateTests(unittest.TestCase):
    def test_accepts_full_load(self):
        ok, message = PREDICATE.evaluate(
            "[wubu_load] /tmp/a.wubu: loaded 112/112 tensors, 0 newly initialized\n"
        )
        self.assertTrue(ok, message)

    def test_rejects_partial_load_with_zero_newly_initialized(self):
        ok, message = PREDICATE.evaluate(
            "[wubu_load] /tmp/a.wubu: loaded 112/114 tensors, 0 newly initialized, 2 skipped\n"
        )
        self.assertFalse(ok, "partial load must not pass Gate FH")
        self.assertIn("partial", message)

    def test_rejects_newly_initialized_tensors(self):
        ok, message = PREDICATE.evaluate(
            "[wubu_load] /tmp/a.wubu: loaded 112/112 tensors, 2 newly initialized\n"
        )
        self.assertFalse(ok)
        self.assertIn("newly_initialized", message)

    def test_rejects_skipped_tensors(self):
        ok, message = PREDICATE.evaluate(
            "[wubu_load] /tmp/a.wubu: loaded 112/112 tensors, 0 newly initialized, 2 skipped\n"
        )
        self.assertFalse(ok)
        self.assertIn("skipped", message)

    def test_rejects_missing_load_line(self):
        ok, _ = PREDICATE.evaluate("[WuBu] no load output here\n")
        self.assertFalse(ok)


class GateFHSourceTests(unittest.TestCase):
    def test_gate_is_hermetic_and_never_skips(self):
        body = gate_fh_body()
        self.assertNotIn("gate_skip", body, "Gate FH must not pass vacuously when paths are absent")
        self.assertIn("wubu_ckpt_load_predicate.py", body)
        self.assertIn("test_ckpt_compat_gate.py", body)

    def test_gate_asserts_lorentz_on_round_trip(self):
        body = gate_fh_body()
        self.assertIn("--lorentz-readout", body)
        self.assertIn("loaded=18/18", body)

    def test_readme_does_not_claim_missing_smoke_script(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        if "`smoke.sh`" in readme:
            self.fail("README claims `smoke.sh` fails closed but scripts/smoke.sh does not exist")


class StrictLoadCheckScriptTests(unittest.TestCase):
    """scripts/wubu_ckpt_load_check.sh is the smoke.sh / trunk load gate.

    It must pass load logs through the fail-closed predicate rather than
    trusting the `--eval` exit status, because the loader returns 0 even when
    tensors are partially loaded or newly initialized.
    """

    SCRIPT = REPO_ROOT / "scripts" / "wubu_ckpt_load_check.sh"

    def test_script_uses_strict_predicate(self):
        self.assertTrue(self.SCRIPT.is_file(), "strict checkpoint load check script missing")
        text = self.SCRIPT.read_text(encoding="utf-8")
        self.assertIn("wubu_ckpt_load_predicate.py", text)
        self.assertIn("ckpt_load:", text)

    @unittest.skipUnless((REPO_ROOT / "wubu_fast").is_file(), "wubu_fast not built")
    def test_reports_unreadable_checkpoint(self):
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "not_a_checkpoint.wubu"
            bad.write_bytes(b"not a wubu checkpoint")
            proc = subprocess.run(
                ["bash", str(self.SCRIPT), str(bad)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=180,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ckpt_load:not_a_checkpoint.wubu", proc.stdout)

    @unittest.skipUnless((REPO_ROOT / "wubu_fast").is_file(), "wubu_fast not built")
    def test_external_checkpoints_full_load_if_present(self):
        import subprocess

        candidates = [Path("/workspace/wubu-live/checkpoints/wubu.wubu")]
        archive = Path("/home/box/wubu_swarm_ctl/live/archive")
        if archive.is_dir():
            candidates.extend(sorted(archive.glob("*.wubu")))
        present = [c for c in candidates if c.is_file()]
        if not present:
            self.skipTest("no live/archived checkpoints on this host")
        proc = subprocess.run(
            ["bash", str(self.SCRIPT), *[str(c) for c in present]],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("ckpt_load:", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
