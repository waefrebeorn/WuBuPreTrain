#!/usr/bin/env python3
"""Strict tests for the WuBu efficiency/Pareto harness.

Covers: matched-budget refusal, dominance + WIN/NOT-A-WIN classification,
the >2-sigma outlier filter, honest estimate labelling for energy and
pinning/governor controls, and a live run on a tiny checkpoint trained in a
temp dir with the real ``wubu_fast`` binary.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "wubu_efficiency_pareto.py"
FAST_BIN = REPO_ROOT / "wubu_fast"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wubu_efficiency_pareto as eff  # noqa: E402


def _ensure_fast_binary() -> None:
    if FAST_BIN.is_file() and os.access(FAST_BIN, os.X_OK):
        return
    completed = subprocess.run(
        ["make", "-j2", "wubu-fast"],
        cwd=REPO_ROOT,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0 or not FAST_BIN.is_file():
        raise RuntimeError("failed to build wubu_fast: " + (completed.stderr or completed.stdout))


def _train_checkpoint(directory: Path, steps: int = 2) -> Path:
    rng = random.Random(20261230)
    vocab = ["wubu", "ball", "norm", "curvature", "tangent", "layer", "token", "train"]
    lines = [" ".join(rng.choice(vocab) for _ in range(10)) for _ in range(120)]
    corpus = directory / "train.txt"
    corpus.write_text("\n".join(lines), encoding="utf-8")
    checkpoint = directory / "trained.wubu"
    completed = subprocess.run(
        [
            str(FAST_BIN), "--train", str(corpus), "--scale", "tiny",
            "--steps", str(steps), "--batch", "2", "--workers", "1",
            "--seed", "42", "--save", str(checkpoint),
        ],
        cwd=REPO_ROOT,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0 or not checkpoint.is_file():
        raise RuntimeError("checkpoint training failed: " + (completed.stderr or completed.stdout))
    return checkpoint


def _synthetic_record(label: str, val_bpc: float, energy: float, latency: float,
                      resident: int, seed: int = 42, tokens: int = 16) -> dict:
    return {
        "schema": eff.SCHEMA_RECORD,
        "label": label,
        "budget": {
            "seed": seed,
            "tokens": tokens,
            "params_budget": None,
            "prefill_tokens": 16,
            "decode_tokens": tokens,
            "warmups": 10,
            "trials": 50,
        },
        "val_bpc": val_bpc,
        "energy_per_token": energy,
        "latency_per_token": latency,
        "resident_bytes": resident,
    }


class OutlierFilterTests(unittest.TestCase):
    def test_sigma_filter_drops_single_outlier(self) -> None:
        samples = [1.0, 1.01, 0.99, 1.0, 1.02, 0.98, 50.0]
        median, kept, dropped = eff.filtered_median(samples, sigma=2.0)
        self.assertEqual(dropped, 1)
        self.assertEqual(kept, 6)
        self.assertAlmostEqual(median, 1.0, places=4)

    def test_sigma_filter_keeps_clean_samples(self) -> None:
        samples = [2.0, 2.1, 1.9, 2.05, 1.95]
        median, kept, dropped = eff.filtered_median(samples, sigma=2.0)
        self.assertEqual(dropped, 0)
        self.assertEqual(kept, len(samples))
        self.assertAlmostEqual(median, 2.0, places=3)

    def test_sigma_filter_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            eff.filtered_median([float("nan"), float("inf")])


class DominanceTests(unittest.TestCase):
    def test_dominance_is_strictly_better_on_one_dim(self) -> None:
        a = _synthetic_record("a", 1.0, 0.01, 1.0, 100)
        b = _synthetic_record("b", 1.0, 0.02, 1.0, 100)
        c = _synthetic_record("c", 1.0, 0.01, 1.0, 100)
        self.assertTrue(eff.dominates(a, b))
        self.assertFalse(eff.dominates(b, a))
        self.assertFalse(eff.dominates(a, c))  # equal is not dominance

    def test_win_requires_pareto_dominance(self) -> None:
        base = _synthetic_record("base", 1.0, 0.02, 1.0, 100)
        better = _synthetic_record("better", 0.9, 0.01, 0.9, 90)
        report = eff.compare_records([base, better])
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["better"]["status"], "WIN")
        self.assertEqual(verdicts["base"]["status"], "NOT A WIN")
        self.assertIn("dominated", verdicts["base"]["reason"])

    def test_accuracy_only_is_not_a_win(self) -> None:
        base = _synthetic_record("base", 1.0, 0.02, 1.0, 100)
        acc_only = _synthetic_record("acc-only", 0.8, 0.03, 1.2, 120)
        report = eff.compare_records([base, acc_only])
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["acc-only"]["status"], "NOT A WIN")
        self.assertIn("accuracy-only", verdicts["acc-only"]["reason"])

    def test_efficiency_only_is_not_a_win(self) -> None:
        base = _synthetic_record("base", 1.0, 0.02, 1.0, 100)
        eff_only = _synthetic_record("eff-only", 1.2, 0.01, 0.8, 80)
        report = eff.compare_records([base, eff_only])
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["eff-only"]["status"], "NOT A WIN")
        self.assertIn("efficiency-only", verdicts["eff-only"]["reason"])

    def test_matched_budget_refusal(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, seed=42)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, seed=43)
        with self.assertRaises(eff.BudgetMismatch):
            eff.compare_records([a, b])
        c = _synthetic_record("c", 0.9, 0.01, 0.9, 90, seed=42, tokens=32)
        with self.assertRaises(eff.BudgetMismatch):
            eff.compare_records([a, c])

    def test_compare_cli_refuses_mismatched_budget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_eff_budget_") as tmp:
            tmp_path = Path(tmp)
            a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, seed=42)
            b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, seed=99)
            pa, pb = tmp_path / "a.json", tmp_path / "b.json"
            pa.write_text(json.dumps(a), encoding="utf-8")
            pb.write_text(json.dumps(b), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "compare", str(pa), str(pb)],
                cwd=REPO_ROOT, encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("budget mismatch", proc.stderr)


class LiveMeasureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_fast_binary()
        cls._tmp_handle = tempfile.TemporaryDirectory(prefix="wubu_eff_live_")
        cls.tmp = Path(cls._tmp_handle.name)
        cls.checkpoint = _train_checkpoint(cls.tmp)
        cls.val = cls.tmp / "val.txt"
        cls.val.write_bytes(b"wubu ball norm curvature tangent layer token train\n" * 12)
        cls.record_path = cls.tmp / "record.json"
        cls.proc = subprocess.run(
            [
                sys.executable, str(SCRIPT), "measure",
                "--checkpoint", str(cls.checkpoint),
                "--bin", str(FAST_BIN),
                "--val", str(cls.val),
                "--seed", "1234",
                "--tokens", "8",
                "--prefill-tokens", "8",
                "--warmups", "1",
                "--trials", "3",
                "--watts-per-core", "12.5",
                "--out", str(cls.record_path),
            ],
            cwd=REPO_ROOT, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        cls.record = None
        if cls.record_path.is_file():
            cls.record = json.loads(cls.record_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_handle.cleanup()

    def test_measure_emits_complete_record(self) -> None:
        self.assertEqual(self.proc.returncode, 0,
                         "measure failed: " + (self.proc.stderr or self.proc.stdout))
        self.assertIsNotNone(self.record)
        r = self.record
        self.assertEqual(r["schema"], eff.SCHEMA_RECORD)
        self.assertEqual(r["budget"]["seed"], 1234)
        self.assertEqual(r["budget"]["tokens"], 8)
        self.assertGreater(r["params"], 0)
        self.assertEqual(r["checkpoint"]["bytes"], self.checkpoint.stat().st_size)
        self.assertEqual(r["checkpoint"]["sha256"], eff.sha256_file(self.checkpoint))
        self.assertTrue(r["checkpoint"]["read_only_copy"])
        self.assertGreater(r["resident_bytes"], 0)
        self.assertGreater(r["disk_footprint_bytes"], r["checkpoint"]["bytes"])
        self.assertTrue(math.isfinite(r["val_bpc"]) and r["val_bpc"] > 0.0)
        self.assertGreater(r["latency_per_token"], 0.0)
        self.assertGreater(r["prefill_latency_per_token"], 0.0)
        self.assertGreater(r["throughput_tokens_per_sec"], 0.0)
        self.assertGreater(r["cpu_seconds_per_token"], 0.0)
        self.assertGreater(r["energy_per_token"], 0.0)
        self.assertEqual(r["latency"]["trials"], 3)
        self.assertEqual(r["latency"]["warmups"], 1)
        self.assertEqual(len(r["latency"]["decode_ms_per_token_raw"]), 3)
        self.assertEqual(len(r["latency"]["prefill_ms_per_token_raw"]), 3)

        git_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, encoding="utf-8",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        ).stdout.strip()
        self.assertEqual(r["git"]["commit"], git_head)

    def test_energy_estimate_is_labelled_honestly(self) -> None:
        self.assertIsNotNone(self.record)
        r = self.record
        self.assertIn(r["energy_source"], ("estimate", "rapl"))
        if r["energy_source"] == "estimate":
            self.assertAlmostEqual(
                r["energy_per_token"],
                r["cpu_seconds_per_token"] * r["energy_watts_per_core"],
                places=12,
            )
            self.assertEqual(r["energy_watts_per_core"], 12.5)
            self.assertIsNone(r["energy_rapl_files"])
        else:
            self.assertIsNone(r["energy_watts_per_core"])
            self.assertTrue(r["energy_rapl_files"])

    def test_pinning_and_governor_never_overclaimed(self) -> None:
        self.assertIsNotNone(self.record)
        pin = self.record["pinning"]
        self.assertIsInstance(pin["applied"], bool)
        if pin["applied"]:
            self.assertTrue(pin["cores"])
            self.assertTrue(pin["smt_siblings_excluded"])
        else:
            self.assertTrue(pin["reason"], "unapplied pinning must record a reason")
        gov = self.record["governor"]
        self.assertIsInstance(gov["applied"], bool)
        self.assertFalse(gov["applied"])  # no --governor requested
        self.assertIsInstance(gov["readable"], bool)

    def test_compare_identical_records_prints_not_a_win(self) -> None:
        self.assertIsNotNone(self.record)
        dup = copy.deepcopy(self.record)
        dup["label"] = "duplicate"
        dup_path = self.tmp / "dup.json"
        dup_path.write_text(json.dumps(dup), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "compare", str(self.record_path), str(dup_path)],
            cwd=REPO_ROOT, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("NOT A WIN", proc.stdout)
        self.assertIn("no measurable difference", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
