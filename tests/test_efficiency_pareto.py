#!/usr/bin/env python3
"""Strict tests for the WuBu efficiency/Pareto harness.

Covers: matched-budget refusal (including the checkpoint's actual
``tokens_seen``/recorded training seed and validation file digest), baseline-
only Pareto dominance + WIN/NOT-A-WIN classification, trial-spread noise
tolerance for reruns, the >2-sigma outlier filter, honest estimate labelling
for energy, honest sequential-prefill labelling, pinning/governor controls,
and a live run on a tiny checkpoint trained in a temp dir with the real
``wubu_fast`` binary.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import struct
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
                      resident: int, seed: int = 42, tokens: int = 16,
                      tokens_seen: int = 1024, train_seed: int | None = None,
                      val_sha: str = "a" * 64, decode_raw: list | None = None,
                      prefill_raw: list | None = None,
                      binary_sha: str = "b" * 64,
                      energy_source: str = "rapl",
                      pinned: bool = True, governor_applied: bool = False,
                      governor_requested: str | None = None,
                      outlier_sigma: float = 2.0,
                      prefill_mode: str = "sequential_single_token") -> dict:
    latency_block = {
        "units": "ms_per_token",
        "outlier_sigma": outlier_sigma,
    }
    if decode_raw is not None or prefill_raw is not None:
        latency_block["decode_ms_per_token_raw"] = (
            decode_raw if decode_raw is not None else [latency] * 5)
        latency_block["prefill_ms_per_token_raw"] = (
            prefill_raw if prefill_raw is not None else [latency] * 5)
    record = {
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
            "tokens_seen": tokens_seen,
            "train_seed": train_seed,
        },
        "val": {"sha256": val_sha, "bytes": 1024},
        "val_bpc": val_bpc,
        "energy_per_token": energy,
        "energy_source": energy_source,
        "energy_watts_per_core": 15.0 if energy_source == "estimate" else None,
        "latency_per_token": latency,
        "latency": latency_block,
        "resident_bytes": resident,
        "binary": {"sha256": binary_sha, "bytes": 4096, "path": "wubu_fast"},
        "pinning": {
            "applied": pinned,
            "cores": [0] if pinned else [],
            "smt_siblings_excluded": pinned,
        },
        "governor": {
            "applied": governor_applied,
            "requested": governor_requested,
        },
        "prefill": {
            "mode": prefill_mode,
            "batched": prefill_mode == "batched_forward",
        },
    }
    return record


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


class BaselineWinTests(unittest.TestCase):
    def test_third_arm_dominance_is_not_a_win(self) -> None:
        base = _synthetic_record("base", 1.0, 0.02, 1.0, 100)
        cand = _synthetic_record("cand", 0.9, 0.03, 1.0, 100)
        third = _synthetic_record("third", 1.1, 0.04, 1.2, 120)
        report = eff.compare_records([base, cand, third])
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["cand"]["status"], "NOT A WIN")
        self.assertIn("third", verdicts["cand"]["dominates"])
        self.assertEqual(verdicts["base"]["status"], "NOT A WIN")

    def test_baseline_is_never_a_win_even_when_dominating(self) -> None:
        base = _synthetic_record("base", 0.8, 0.01, 0.5, 50)
        cand = _synthetic_record("cand", 1.0, 0.02, 1.0, 100)
        report = eff.compare_records([base, cand])
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["base"]["status"], "NOT A WIN")
        self.assertIn("baseline", verdicts["base"]["reason"])
        self.assertEqual(verdicts["cand"]["status"], "NOT A WIN")
        self.assertIn("dominated by baseline", verdicts["cand"]["reason"])

    def test_explicit_baseline_index_controls_win(self) -> None:
        strong = _synthetic_record("strong", 0.8, 0.01, 0.5, 50)
        weak = _synthetic_record("weak", 1.0, 0.02, 1.0, 100)
        report = eff.compare_records([strong, weak], baseline_index=1)
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["weak"]["status"], "NOT A WIN")
        self.assertEqual(verdicts["strong"]["status"], "WIN")
        self.assertIn("dominates baseline", verdicts["strong"]["reason"])


class NoiseToleranceTests(unittest.TestCase):
    @staticmethod
    def _rerun_pair() -> tuple[dict, dict]:
        base_raw = [1.0, 1.01, 0.99, 1.0, 1.02, 0.98, 1.0, 1.005]
        cand_raw = [0.999, 1.009, 0.989, 0.999, 1.019, 0.979, 0.999, 1.004]
        base = _synthetic_record("base", 1.2, 0.01, 1.0, 1000,
                                 decode_raw=base_raw, prefill_raw=base_raw)
        cand = _synthetic_record("base-rerun", 1.2, 0.01, 0.999, 1000,
                                 decode_raw=cand_raw, prefill_raw=cand_raw)
        return base, cand

    def test_trial_spread_suppresses_spurious_rerun_win(self) -> None:
        base, cand = self._rerun_pair()
        strict = eff.compare_records([base, cand], noise_sigma=0.0)
        verdicts = {r["label"]: r for r in strict["results"]}
        self.assertEqual(verdicts["base-rerun"]["status"], "WIN")

        tolerant = eff.compare_records([base, cand], noise_sigma=2.0)
        verdicts = {r["label"]: r for r in tolerant["results"]}
        self.assertEqual(verdicts["base-rerun"]["status"], "NOT A WIN")
        self.assertIn("noise", verdicts["base-rerun"]["reason"])
        self.assertEqual(verdicts["base-rerun"]["dominated_by"], [])

    def test_trial_spread_suppresses_spurious_loss(self) -> None:
        base, cand = self._rerun_pair()
        report = eff.compare_records([cand, base], noise_sigma=2.0)
        verdicts = {r["label"]: r for r in report["results"]}
        self.assertEqual(verdicts["base"]["status"], "NOT A WIN")
        self.assertEqual(verdicts["base"]["dominated_by"], [])
        self.assertIn("noise", verdicts["base"]["reason"])

    def test_noise_sigma_is_configurable_via_cli(self) -> None:
        base, cand = self._rerun_pair()
        with tempfile.TemporaryDirectory(prefix="wubu_eff_noise_") as tmp:
            tmp_path = Path(tmp)
            pb, pc = tmp_path / "base.json", tmp_path / "cand.json"
            pb.write_text(json.dumps(base), encoding="utf-8")
            pc.write_text(json.dumps(cand), encoding="utf-8")
            cmd = [sys.executable, str(SCRIPT), "compare", str(pb), str(pc)]
            strict = subprocess.run(
                cmd + ["--noise-sigma", "0"], cwd=REPO_ROOT, encoding="utf-8",
                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            tolerant = subprocess.run(
                cmd, cwd=REPO_ROOT, encoding="utf-8",
                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            self.assertEqual(strict.returncode, 0, strict.stderr)
            self.assertEqual(tolerant.returncode, 0, tolerant.stderr)
            self.assertIn("WIN: dominates baseline", strict.stdout)
            self.assertIn("within noise tolerance", tolerant.stdout)

    def test_robust_relative_spread_is_mad_over_median(self) -> None:
        spread = eff.robust_relative_spread([1.0, 1.01, 0.99, 1.0, 1.02, 0.98])
        self.assertGreater(spread, 0.0)
        self.assertEqual(eff.robust_relative_spread([1.0, 1.0, 1.0]), 0.0)
        self.assertEqual(eff.robust_relative_spread([]), 0.0)


class BudgetProvenanceTests(unittest.TestCase):
    def test_tokens_seen_mismatch_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, tokens_seen=1024)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, tokens_seen=2048)
        with self.assertRaises(eff.BudgetMismatch) as ctx:
            eff.compare_records([a, b])
        self.assertIn("tokens_seen", str(ctx.exception))

    def test_train_seed_mismatch_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, train_seed=7)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, train_seed=8)
        with self.assertRaises(eff.BudgetMismatch) as ctx:
            eff.compare_records([a, b])
        self.assertIn("train_seed", str(ctx.exception))

    def test_train_seed_present_on_only_one_record_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, train_seed=7)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, train_seed=None)
        with self.assertRaises(eff.BudgetMismatch):
            eff.compare_records([a, b])

    def test_missing_budget_field_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90)
        del a["budget"]["trials"]
        with self.assertRaises(eff.BudgetMismatch) as ctx:
            eff.compare_records([a, b])
        self.assertIn("trials", str(ctx.exception))

    def test_null_tokens_seen_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, tokens_seen=None)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, tokens_seen=None)
        with self.assertRaises(eff.BudgetMismatch) as ctx:
            eff.compare_records([a, b])
        self.assertIn("tokens_seen", str(ctx.exception))

    def test_validation_file_mismatch_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100, val_sha="a" * 64)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90, val_sha="b" * 64)
        with self.assertRaises(eff.BudgetMismatch) as ctx:
            eff.compare_records([a, b])
        self.assertIn("validation file differs", str(ctx.exception))

    def test_missing_validation_digest_refused(self) -> None:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90)
        del b["val"]
        with self.assertRaises(eff.BudgetMismatch):
            eff.compare_records([a, b])

    def _refuse_pair(self, mutate) -> str:
        a = _synthetic_record("a", 1.0, 0.02, 1.0, 100)
        b = _synthetic_record("b", 0.9, 0.01, 0.9, 90)
        mutate(b)
        with self.assertRaises(eff.BudgetMismatch) as ctx:
            eff.compare_records([a, b])
        return str(ctx.exception)

    def test_energy_source_mismatch_refused(self) -> None:
        message = self._refuse_pair(lambda b: b.__setitem__("energy_source", "estimate"))
        self.assertIn("energy_source", message)

    def test_missing_energy_source_refused(self) -> None:
        message = self._refuse_pair(lambda b: b.pop("energy_source"))
        self.assertIn("energy_source", message)

    def test_binary_digest_mismatch_refused(self) -> None:
        def mutate(b):
            b["binary"]["sha256"] = "c" * 64
        message = self._refuse_pair(mutate)
        self.assertIn("binary.sha256", message)

    def test_missing_binary_digest_refused(self) -> None:
        message = self._refuse_pair(lambda b: b.pop("binary"))
        self.assertIn("binary.sha256", message)

    def test_pinning_mismatch_refused(self) -> None:
        def mutate(b):
            b["pinning"]["applied"] = False
        message = self._refuse_pair(mutate)
        self.assertIn("pinning.applied", message)

    def test_governor_mismatch_refused(self) -> None:
        def mutate(b):
            b["governor"]["applied"] = True
            b["governor"]["requested"] = "performance"
        message = self._refuse_pair(mutate)
        self.assertIn("governor", message)

    def test_outlier_sigma_mismatch_refused(self) -> None:
        def mutate(b):
            b["latency"]["outlier_sigma"] = 3.0
        message = self._refuse_pair(mutate)
        self.assertIn("outlier_sigma", message)

    def test_prefill_mode_mismatch_refused(self) -> None:
        def mutate(b):
            b["prefill"]["mode"] = "batched_forward"
            b["prefill"]["batched"] = True
        message = self._refuse_pair(mutate)
        self.assertIn("prefill", message)


class CheckpointMetadataTests(unittest.TestCase):
    def test_stage_checkpoint_copies_meta_sidecar(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_eff_sidecar_") as tmp:
            root = Path(tmp)
            ckpt = root / "model.wubu"
            ckpt.write_bytes(b"short-no-header")
            sidecar = Path(str(ckpt) + ".meta.json")
            sidecar.write_text(json.dumps({"tokens_seen": 4096, "train_seed": 77}),
                               encoding="utf-8")
            workdir = root / "stage"
            workdir.mkdir()
            staged, _sha, _nbytes = eff._stage_checkpoint(ckpt, workdir)
            self.assertTrue(Path(str(staged) + ".meta.json").is_file())
            meta = eff.read_checkpoint_metadata(staged)
            self.assertEqual(meta["tokens_seen"], 4096)
            self.assertEqual(meta["train_seed"], 77)
            self.assertEqual(meta["source"], "sidecar")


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

    def test_checkpoint_provenance_comes_from_checkpoint(self) -> None:
        self.assertIsNotNone(self.record)
        raw = self.checkpoint.read_bytes()[:eff.WUBU_CKPT_HEADER_SIZE]
        self.assertEqual(raw[:8], b"WUBUWUBU")
        # Independent unpack of the documented header offsets:
        # magic(8) n_kv(4) n_tensors(4) step(8) tokens_seen(8).
        tokens_seen = struct.unpack_from("<Q", raw, 24)[0]
        self.assertGreater(tokens_seen, 0)
        self.assertEqual(self.record["budget"]["tokens_seen"], tokens_seen)
        self.assertEqual(self.record["checkpoint_meta"]["tokens_seen"], tokens_seen)
        self.assertEqual(self.record["checkpoint_meta"]["source"], "wubu_header_kv")
        self.assertTrue(self.record["checkpoint"]["read_only_copy"])

    def test_prefill_is_labelled_sequential_single_token(self) -> None:
        self.assertIsNotNone(self.record)
        prefill = self.record["prefill"]
        self.assertEqual(prefill["mode"], "sequential_single_token")
        self.assertFalse(prefill["batched"])
        self.assertIn("sequential", prefill["note"])

    def test_noise_block_reflects_trial_spread(self) -> None:
        self.assertIsNotNone(self.record)
        noise = self.record["noise"]
        self.assertIn("MAD", noise["method"])
        rel = noise["relative"]
        self.assertEqual(rel["val_bpc"], 0.0)
        self.assertEqual(rel["resident_bytes"], 0.0)
        self.assertGreaterEqual(rel["latency_per_token"], 0.0)
        self.assertAlmostEqual(
            rel["energy_per_token"],
            max(noise["decode_rel_spread"], noise["prefill_rel_spread"]),
        )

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
