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
import struct
import subprocess
import tempfile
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


class LegacyGeodesicLayoutTests(unittest.TestCase):
    BINARY = REPO_ROOT / "wubu_fast"

    @classmethod
    def setUpClass(cls):
        if not cls.BINARY.is_file():
            raise unittest.SkipTest("wubu_fast not built")

    def test_strips_geodesic_kv_and_infers_layout_from_tensors(self):
        spec = importlib.util.spec_from_file_location(
            "wubu_ckpt_tool",
            REPO_ROOT / "scripts" / "wubu_ckpt_tool.py",
        )
        ckpt_tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ckpt_tool)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train = tmp_path / "tiny.txt"
            train.write_text(
                "legacy geodesic checkpoint fixture line one\n"
                "legacy geodesic checkpoint fixture line two\n"
                "legacy geodesic checkpoint fixture line three\n",
                encoding="utf-8",
            )
            ckpt = tmp_path / "geodesic.wubu"
            proc = subprocess.run(
                [
                    str(self.BINARY),
                    "--train", str(train),
                    "--steps", "1",
                    "--batch", "2",
                    "--workers", "1",
                    "--d-model", "16",
                    "--n-layers", "1",
                    "--n-heads", "2",
                    "--ff", "32",
                    "--ctx-len", "64",
                    "--vocab-size", "256",
                    "--seed", "1",
                    "--lr", "0.0008",
                    "--geodesic-decode",
                    "--save", str(ckpt),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))

            raw = bytearray(ckpt.read_bytes())
            old_key = b"geodesic_decode"
            new_key = b"legacy_unmarked"
            self.assertEqual(len(old_key), len(new_key))
            self.assertEqual(raw.count(old_key), 1)
            raw = bytearray(bytes(raw).replace(old_key, new_key, 1))

            file_size_key = b"file_size_bytes"
            file_size_off = raw.find(file_size_key)
            self.assertNotEqual(file_size_off, -1)
            file_size_value_off = file_size_off + len(file_size_key) + 8
            struct.pack_into("<Q", raw, file_size_value_off, len(raw) + 1)

            header_zero = bytearray(raw)
            header_zero[48:56] = b"\0" * 8
            checksum = ckpt_tool.fnv1a_64_update(
                ckpt_tool.FNV_OFFSET, header_zero
            )
            header_zero[48:56] = struct.pack("<Q", checksum)
            patched = tmp_path / "legacy_geodesic.wubu"
            patched.write_bytes(header_zero)

            proc = subprocess.run(
                [str(self.BINARY), "--eval", str(patched)],
                cwd=REPO_ROOT,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
            ok, message = PREDICATE.evaluate(proc.stderr.decode("utf-8", "replace"))
            self.assertTrue(ok, message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
