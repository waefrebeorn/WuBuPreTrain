#!/usr/bin/env python3
"""Regression check for the compute-matched BLT budget gate.

Covers the three historical failure modes:
  * the old mismatched raw window (64 vs 256 bytes) is detected;
  * a matched raw control (same window, steps and tokens) passes;
  * a lower entropy BPC cannot bypass byte/step parity to claim BPC_WIN.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HELPER = REPO_ROOT / "scripts" / "wubu_blt_budget_gate.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import wubu_blt_budget_gate as gate  # noqa: E402


def _train_log(ctx: int, steps: int, tokens: int, wall: float, tps: float) -> str:
    return (
        f"[WuBu NESTED-POINCARE] Training 1000 params (4L, d=64, H=8 x B_c^8, ff=128, ctx={ctx}) "
        f"| Hive W=2, B=4 ({ctx * 4} tok/step)\n"
        f"  step {steps:5d} | tok {tokens:8d} | lr 1.00e-03 | tr 1.0000 | val 2.0000 (2.0000 BPC, PPL 4.00)\n"
        f"[WuBu] Done! steps={steps} tokens={tokens} time={wall:.2f}s ({tps:.1f} tok/s)\n"
    )


def _eval_log(bpc: float) -> str:
    return f"  OVERALL val (15936 tok): loss=2.0000  BPC={bpc:.4f}  PPL=4.00  max_bn2=0.50000\n"


class BltBudgetGateTest(unittest.TestCase):
    def _run_helper(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(HELPER), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_self_test_passes(self) -> None:
        completed = self._run_helper("--self-test")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("BLT_BUDGET_SELFTEST pass=15/15", completed.stdout)

    def test_old_mismatched_window_is_detected(self) -> None:
        raw = gate.parse_train_log(_train_log(64, 1565, 400640, 10.0, 40064.0))
        ent = gate.parse_train_log(_train_log(256, 713, 730112, 10.0, 73011.2))
        matched, pairs = gate.budget_pairs([raw], [ent], 0.0, 0.01, 0.0)
        self.assertFalse(matched)
        self.assertFalse(pairs[0]["matched"])
        self.assertGreater(pairs[0]["ctx_diff"], 0.0)
        self.assertEqual(gate.quality_verdict(4.8397, 6.4179, matched, 0.0), "UNMATCHED")
        # Even a lower entropy BPC cannot claim a win from a mismatched control.
        self.assertEqual(gate.quality_verdict(5.5000, 4.0000, matched, 0.0), "UNMATCHED")

    def test_matched_raw_control_passes(self) -> None:
        raw = gate.parse_train_log(_train_log(256, 100, 102400, 4.0, 25600.0))
        ent = gate.parse_train_log(_train_log(256, 100, 102400, 3.0, 34133.3))
        matched, pairs = gate.budget_pairs([raw], [ent], 0.0, 0.01, 0.0)
        self.assertTrue(matched)
        self.assertTrue(pairs[0]["matched"])
        self.assertEqual(gate.quality_verdict(5.0, 4.5, matched, 0.0), "BPC_WIN")
        self.assertEqual(
            gate.quality_verdict(4.5, 5.0, matched, 0.0), "CONFIRMED_WEAKNESS"
        )

    def test_quality_claim_cannot_bypass_step_parity(self) -> None:
        raw = gate.parse_train_log(_train_log(256, 1565, 400640, 10.0, 40064.0))
        ent = gate.parse_train_log(_train_log(256, 713, 730112, 10.0, 73011.2))
        matched, _ = gate.budget_pairs([raw], [ent], 0.0, 0.01, 0.0)
        self.assertFalse(matched)

        with tempfile.TemporaryDirectory() as tmp:
            raw_train = Path(tmp) / "raw.log"
            ent_train = Path(tmp) / "ent.log"
            raw_eval = Path(tmp) / "raw.eval"
            ent_eval = Path(tmp) / "ent.eval"
            raw_train.write_text(_train_log(256, 1565, 400640, 10.0, 40064.0))
            ent_train.write_text(_train_log(256, 713, 730112, 10.0, 73011.2))
            raw_eval.write_text(_eval_log(5.5))
            ent_eval.write_text(_eval_log(4.0))
            # Entropy BPC is lower, but step/token parity fails: fail closed.
            completed = self._run_helper(
                "compare", "--require-budget-match",
                "--raw-train", str(raw_train), "--ent-train", str(ent_train),
                "--raw-eval", str(raw_eval), "--ent-eval", str(ent_eval),
            )
            self.assertEqual(completed.returncode, gate.EXIT_UNMATCHED, completed.stderr)
            self.assertIn("quality=UNMATCHED", completed.stdout)
            self.assertNotIn("quality=BPC_WIN", completed.stdout)
            self.assertIn("BLT_QUALITY=UNMATCHED", completed.stderr)

    def test_cli_matched_budget_reports_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_train = Path(tmp) / "raw.log"
            ent_train = Path(tmp) / "ent.log"
            raw_eval = Path(tmp) / "raw.eval"
            ent_eval = Path(tmp) / "ent.eval"
            raw_train.write_text(_train_log(256, 100, 102400, 4.0, 25600.0))
            ent_train.write_text(_train_log(256, 100, 102400, 3.0, 34133.3))
            raw_eval.write_text(_eval_log(5.0))
            ent_eval.write_text(_eval_log(4.5))
            completed = self._run_helper(
                "compare", "--require-budget-match",
                "--raw-train", str(raw_train), "--ent-train", str(ent_train),
                "--raw-eval", str(raw_eval), "--ent-eval", str(ent_eval),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("budget=MATCHED", completed.stdout)
            self.assertIn("quality=BPC_WIN", completed.stdout)
            self.assertIn("tokens_ratio=1.0000", completed.stdout)

            ent_eval.write_text(_eval_log(5.5))
            completed = self._run_helper(
                "compare", "--require-budget-match",
                "--raw-train", str(raw_train), "--ent-train", str(ent_train),
                "--raw-eval", str(raw_eval), "--ent-eval", str(ent_eval),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("quality=CONFIRMED_WEAKNESS", completed.stdout)
            self.assertIn("BLT_QUALITY=CONFIRMED_WEAKNESS", completed.stderr)

    def _write_case(
        self,
        tmp: str,
        *,
        raw_ctx: int = 256,
        raw_steps: int = 100,
        raw_tokens: int = 102400,
        ent_ctx: int = 256,
        ent_steps: int = 100,
        ent_tokens: int = 102400,
        raw_bpc: float = 5.0,
        ent_bpc: float = 4.5,
    ) -> tuple[Path, Path, Path, Path]:
        raw_train = Path(tmp) / "raw.log"
        ent_train = Path(tmp) / "ent.log"
        raw_eval = Path(tmp) / "raw.eval"
        ent_eval = Path(tmp) / "ent.eval"
        raw_train.write_text(_train_log(raw_ctx, raw_steps, raw_tokens, 4.0, 25600.0))
        ent_train.write_text(_train_log(ent_ctx, ent_steps, ent_tokens, 3.0, 34133.3))
        raw_eval.write_text(_eval_log(raw_bpc))
        ent_eval.write_text(_eval_log(ent_bpc))
        return raw_train, ent_train, raw_eval, ent_eval

    def _compare(
        self,
        raw_train: Path,
        ent_train: Path,
        raw_eval: Path,
        ent_eval: Path,
        *extra: str,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess:
        run_env = dict(os.environ)
        if env:
            run_env.update(env)
        return subprocess.run(
            [
                sys.executable, str(HELPER), "compare",
                "--raw-train", str(raw_train), "--ent-train", str(ent_train),
                "--raw-eval", str(raw_eval), "--ent-eval", str(ent_eval),
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
            env=run_env,
        )

    def test_strict_quality_fails_matched_negative_bpc_gain(self) -> None:
        # Planted matched-budget regression: entropy BPC is worse (positive delta).
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_case(tmp, raw_bpc=5.0, ent_bpc=5.5)
            default = self._compare(*paths, "--require-budget-match")
            self.assertEqual(default.returncode, 0, default.stderr)
            self.assertIn("quality=CONFIRMED_WEAKNESS", default.stdout)
            self.assertIn("BLT_QUALITY=CONFIRMED_WEAKNESS", default.stderr)

            strict = self._compare(*paths, "--require-budget-match", "--strict-quality")
            self.assertEqual(strict.returncode, gate.EXIT_QUALITY, strict.stderr)
            self.assertIn("quality=CONFIRMED_WEAKNESS", strict.stdout)
            self.assertIn("BLT_QUALITY_STRICT_FAIL", strict.stderr)

    def test_strict_quality_passes_matched_bpc_win(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_case(tmp, raw_bpc=5.0, ent_bpc=4.5)
            strict = self._compare(*paths, "--require-budget-match", "--strict-quality")
            self.assertEqual(strict.returncode, 0, strict.stderr)
            self.assertIn("quality=BPC_WIN", strict.stdout)

    def test_strict_quality_fails_regression_within_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_case(tmp, raw_bpc=5.0, ent_bpc=5.2)
            default = self._compare(
                *paths, "--require-budget-match", "--max-bpc-regression", "0.5"
            )
            self.assertEqual(default.returncode, 0, default.stderr)
            self.assertIn("quality=BPC_REGRESSION_WITHIN_TOLERANCE", default.stdout)

            strict = self._compare(
                *paths, "--require-budget-match", "--strict-quality",
                "--max-bpc-regression", "0.5",
            )
            self.assertEqual(strict.returncode, gate.EXIT_QUALITY, strict.stderr)
            self.assertIn("BLT_QUALITY_STRICT_FAIL", strict.stderr)

    def test_strict_quality_fails_unmatched_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_case(
                tmp, raw_steps=1565, raw_tokens=400640, ent_steps=713, ent_tokens=730112,
                raw_bpc=5.5, ent_bpc=4.0,
            )
            strict = self._compare(*paths, "--strict-quality")
            self.assertEqual(strict.returncode, gate.EXIT_QUALITY, strict.stderr)
            self.assertIn("quality=UNMATCHED", strict.stdout)
            self.assertIn("BLT_QUALITY_STRICT_FAIL", strict.stderr)

            strict_parity = self._compare(
                *paths, "--require-budget-match", "--strict-quality"
            )
            self.assertEqual(strict_parity.returncode, gate.EXIT_UNMATCHED, strict_parity.stderr)
            self.assertIn("quality=UNMATCHED", strict_parity.stdout)

    def test_max_bpc_regression_env_rejects_nan_inf_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_case(tmp, raw_bpc=5.0, ent_bpc=4.5)
            for bad in ("nan", "inf", "-0.1", "-inf"):
                with self.subTest(env_value=bad):
                    completed = self._compare(
                        *paths,
                        "--require-budget-match",
                        env={"WUBU_BLT_MAX_BPC_REGRESSION": bad},
                    )
                    self.assertEqual(completed.returncode, gate.EXIT_INPUT, completed.stderr)
                    self.assertIn("BLT_BUDGET_ERROR", completed.stderr)
                    self.assertNotIn("quality=BPC_WIN", completed.stdout)

                    cli = self._compare(
                        *paths,
                        "--require-budget-match",
                        f"--max-bpc-regression={bad}",
                    )
                    self.assertEqual(cli.returncode, gate.EXIT_INPUT, cli.stderr)
                    self.assertIn("BLT_BUDGET_ERROR", cli.stderr)

    def test_parse_ctx_reads_effective_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "ent.log"
            log.write_text(_train_log(256, 12, 12288, 1.0, 12288.0))
            completed = self._run_helper("parse-ctx", str(log))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stdout.strip(), "256")


if __name__ == "__main__":
    unittest.main(verbosity=2)
