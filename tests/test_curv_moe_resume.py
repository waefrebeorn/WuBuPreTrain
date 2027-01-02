#!/usr/bin/env python3
"""Regression tests for the curv-MoE per-expert width (curv_moe_hidden)
resume paths.

Reviewer defects pinned here:
  * resuming a checkpoint saved with curv_moe_hidden>0 and a CLI `--ff`
    override left curv_moe_hidden stale, so d_ff != E*hidden and the resume
    died in wubu_validate_config;
  * the all-designs resume migration forced curv_moe_experts back to 2, which
    broke any checkpoint saved with another expert count;
  * an implied-width layout (hidden==0) with d_ff % E != 0 was only caught
    later in wubu_init instead of in wubu_validate_config.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BINARY = REPO_ROOT / "wubu_fast"

TINY_ARGS = [
    "--steps", "1", "--batch", "1", "--workers", "1",
    "--d-model", "16", "--n-layers", "1", "--n-heads", "2",
    "--ctx-len", "64", "--vocab-size", "256", "--seed", "1",
]


class CurvMoeResumeTests(unittest.TestCase):
    def setUp(self):
        if not BINARY.is_file():
            raise unittest.SkipTest("wubu_fast not built")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.train = self.dir / "tiny.bin"
        self.train.write_bytes(bytes((i * 37 + 11) % 251 for i in range(4096)))

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        return subprocess.run(
            [str(BINARY), *args], capture_output=True, text=True, timeout=300
        )

    def save_hidden_checkpoint(self):
        ckpt = self.dir / "hidden.wubu"
        proc = self.run_cli(
            "--train", str(self.train), *TINY_ARGS,
            "--ff", "32", "--curv-moe-experts", "4", "--curv-moe-topk", "2",
            "--curv-moe-hidden", "8", "--save", str(ckpt),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return ckpt

    def test_resume_without_override_preserves_layout(self):
        ckpt = self.save_hidden_checkpoint()
        proc = self.run_cli(
            "--resume", str(ckpt), "--train", str(self.train),
            "--steps", "2", "--batch", "1", "--workers", "1",
            "--save", str(self.dir / "r1.wubu"),
        )
        self.assertEqual(
            proc.returncode, 0,
            f"resume of curv_moe_hidden checkpoint failed: {proc.stderr[-2000:]}",
        )

    def test_ff_override_rederives_hidden_width(self):
        ckpt = self.save_hidden_checkpoint()
        proc = self.run_cli(
            "--resume", str(ckpt), "--train", str(self.train),
            "--steps", "2", "--batch", "1", "--workers", "1",
            "--ff", "64", "--save", str(self.dir / "r_ff.wubu"),
        )
        self.assertEqual(
            proc.returncode, 0,
            f"--ff resume left curv_moe_hidden stale: {proc.stderr[-2000:]}",
        )
        after = self.dir / "r_ff.wubu"
        self.assertTrue(after.is_file())
        # The re-derived width (64/4 = 16) must itself resume cleanly.
        proc = self.run_cli(
            "--resume", str(after), "--train", str(self.train),
            "--steps", "2", "--batch", "1", "--workers", "1",
            "--save", str(self.dir / "r_ff2.wubu"),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])

    def test_ff_override_not_divisible_by_experts_fails_validation(self):
        ckpt = self.dir / "hidden_e3.wubu"
        proc = self.run_cli(
            "--train", str(self.train), *TINY_ARGS,
            "--ff", "24", "--curv-moe-experts", "3", "--curv-moe-topk", "2",
            "--curv-moe-hidden", "8", "--save", str(ckpt),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        proc = self.run_cli(
            "--resume", str(ckpt), "--train", str(self.train),
            "--steps", "1", "--batch", "1", "--workers", "1",
            "--ff", "32", "--save", str(self.dir / "r_bad.wubu"),
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("resume", proc.stderr)


if __name__ == "__main__":
    unittest.main()
