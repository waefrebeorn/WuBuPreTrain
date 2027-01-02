#!/usr/bin/env python3
"""Regression gate: current and legacy checkpoints load with nothing newly initialised.

Commit d7b17ed1 started persisting the mobius_proj [D] readout translation.
Checkpoints saved before it carry mobius_proj=1 in their KV metadata but no
mobius_proj tensor, so the tip loader counted it newly initialised and the
strict checkpoint smoke check failed on main, jamming every trunk merge.

These tests save a freshly initialised model (no training), reload it, and
load a legacy copy of it with the mobius_proj tensor removed.  Both must pass
the unchanged strict predicate.  A copy with a real weight tensor (lm_bias)
removed must still be rejected, so the legacy path cannot hide partial loads.
"""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BINARY = REPO_ROOT / "wubu_fast"
SAVER = REPO_ROOT / "test_ckpt_legacy_mobius"
STRIP = REPO_ROOT / "tests" / "wubu_ckpt_strip_tensor.py"


def load_predicate():
    spec = importlib.util.spec_from_file_location(
        "wubu_ckpt_load_predicate",
        REPO_ROOT / "scripts" / "wubu_ckpt_load_predicate.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREDICATE = load_predicate()


def eval_log(path: Path) -> str:
    proc = subprocess.run(
        [str(BINARY), "--eval", str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=300,
    )
    return proc.stderr.decode("utf-8", "replace") + proc.stdout.decode("utf-8", "replace")


def strip(src: Path, dst: Path, *names: str) -> None:
    proc = subprocess.run(
        ["python3", str(STRIP), str(src), str(dst), *names],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(proc.stdout + proc.stderr)


@unittest.skipUnless(BINARY.is_file(), "wubu_fast not built")
class LegacyCheckpointLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.fresh = cls.dir / "fresh.wubu"
        build = subprocess.run(
            ["make", "-s", "test_ckpt_legacy_mobius"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if build.returncode != 0 or not SAVER.is_file():
            raise AssertionError("cannot build test_ckpt_legacy_mobius: " + build.stderr[-2000:])
        legacy_placeholder = cls.dir / "placeholder.wubu"
        proc = subprocess.run(
            [str(SAVER), str(cls.fresh), str(cls.fresh)],
            cwd=REPO_ROOT,
            capture_output=True,
            timeout=300,
        )
        del legacy_placeholder
        if proc.returncode != 0 or not cls.fresh.is_file():
            raise AssertionError(proc.stderr.decode("utf-8", "replace"))
        cls.saver_log = proc.stdout.decode("utf-8", "replace")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_current_model_save_reload(self):
        log = eval_log(self.fresh)
        ok, message = PREDICATE.evaluate(log)
        self.assertTrue(ok, message + "\n" + log)
        self.assertIn("fresh-roundtrip", self.saver_log)

    def test_legacy_checkpoint_without_mobius_proj_loads(self):
        legacy = self.dir / "legacy_no_mobius.wubu"
        strip(self.fresh, legacy, "mobius_proj")
        log = eval_log(legacy)
        ok, message = PREDICATE.evaluate(log)
        self.assertTrue(ok, message + "\n" + log)
        self.assertIn("legacy checkpoint lacks mobius_proj tensor", log)
        proc = subprocess.run(
            [str(SAVER), "-", str(legacy)],
            cwd=REPO_ROOT,
            capture_output=True,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))

    def test_missing_real_weight_is_still_rejected(self):
        partial = self.dir / "partial_no_lm_bias.wubu"
        strip(self.fresh, partial, "lm_bias")
        log = eval_log(partial)
        ok, _ = PREDICATE.evaluate(log)
        self.assertFalse(ok, "a checkpoint missing lm_bias must stay rejected\n" + log)

    def test_host_legacy_checkpoints_if_present(self):
        candidates = [Path("/workspace/wubu-live/checkpoints/wubu.wubu")]
        archive = Path("/home/box/wubu_swarm_ctl/live/archive")
        if archive.is_dir():
            candidates.extend(sorted(archive.glob("*.wubu")))
        present = [c for c in candidates if c.is_file()]
        if not present:
            self.skipTest("no live/archived checkpoints on this host")
        for ckpt in present:
            log = eval_log(ckpt)
            ok, message = PREDICATE.evaluate(log)
            self.assertTrue(ok, f"{ckpt.name}: {message}\n{log}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
