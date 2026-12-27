#!/usr/bin/env python3
"""End-to-end and negative tests for the WuBu live leaderboard harness.

The end-to-end test trains a real tiny checkpoint with the real ``wubu_fast``
binary, runs the full harness against it, and independently recomputes the
held-out BPC through a direct ``wubu_fast --eval-logprobs`` call. No suite score
is mocked. A planted corrupt checkpoint must fail loudly and emit no scorecard.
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
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "wubu_leaderboard_eval.py"
TARGETS_PATH = REPO_ROOT / "research" / "leaderboard_targets.json"
FAST_BIN = REPO_ROOT / "wubu_fast"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wubu_leaderboard_eval as leaderboard  # noqa: E402


def _ensure_fast_binary() -> None:
    if FAST_BIN.is_file() and os.access(FAST_BIN, os.X_OK):
        return
    completed = subprocess.run(
        ["make", "-j4", "wubu-fast"],
        cwd=REPO_ROOT,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0 or not FAST_BIN.is_file():
        raise RuntimeError("failed to build wubu_fast: " + (completed.stderr or completed.stdout))


def _train_checkpoint(directory: Path, steps: int = 8) -> Path:
    rng = random.Random(20261226)
    vocab = ["wubu", "ball", "norm", "curvature", "tangent", "layer", "token", "train"]
    lines = [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(200)]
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


class LeaderboardEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_fast_binary()
        cls._tmp_handle = tempfile.TemporaryDirectory(prefix="wubu_leaderboard_test_")
        cls.tmp = Path(cls._tmp_handle.name)
        cls.checkpoint = _train_checkpoint(cls.tmp)
        cls.checkpoint_sha = leaderboard._sha256_file(cls.checkpoint)
        cls.out_json = cls.tmp / "scorecard.json"
        cls.out_md = cls.tmp / "scorecard.md"
        cls.eval_result = subprocess.run(
            [
                sys.executable, str(SCRIPT),
                "--bin", str(FAST_BIN),
                "--checkpoint", str(cls.checkpoint),
                "--targets", str(TARGETS_PATH),
                "--out-json", str(cls.out_json),
                "--out-md", str(cls.out_md),
                "--seed", "20261226",
                "--n-arithmetic", "4",
                "--n-code", "4",
                "--n-mc", "4",
                "--niah-seeds", "1",
                "--niah-resident-chars", "512",
                "--evict-window-chars", "128",
                "--native-needle-bytes", "256",
                "--gate-o-steps", "4",
                "--hot-resume-path", str(cls.tmp / "absent_hot_resume.wubu"),
            ],
            cwd=REPO_ROOT,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=600,
            check=False,
        )
        cls.document = None
        if cls.out_json.is_file():
            cls.document = json.loads(cls.out_json.read_text(encoding="utf-8"))
        cls.targets = leaderboard.load_targets(TARGETS_PATH)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_handle.cleanup()

    def test_end_to_end_live_scorecard(self) -> None:
        self.assertEqual(
            self.eval_result.returncode, 0,
            "leaderboard harness failed: " + (self.eval_result.stderr or self.eval_result.stdout),
        )
        self.assertIsNotNone(self.document, "scorecard JSON was not written")
        document = self.document
        self.assertEqual(document["schema"], leaderboard.SCHEMA)
        self.assertTrue(document["live_model_scored"])
        self.assertTrue(self.out_md.is_file())
        markdown = self.out_md.read_text(encoding="utf-8")
        self.assertIn("# WuBu Live Leaderboard Scorecard", markdown)
        self.assertIn("live_model_scored", markdown)

        self.assertEqual(document["checkpoint"]["sha256"], self.checkpoint_sha)
        self.assertTrue(document["checkpoint"]["non_destructive"]["unchanged"])
        self.assertTrue(document["checkpoint"]["non_destructive"]["read_only_copy"])
        self.assertTrue(document["checkpoint"]["load_probe"]["compatible"])
        self.assertTrue(document["checkpoint"]["hot_resume"]["compatible"])
        self.assertFalse(document["checkpoints"]["persistent_hot_resume"]["present"])
        self.assertTrue(document["checkpoints"]["gate_o_fresh"]["compatible"])
        self.assertTrue(document["checkpoints"]["gate_o_fresh"]["hot_resume"]["compatible"])

        suites = document["suites"]
        for name in leaderboard.REQUIRED_SUITES:
            self.assertIn(name, suites)
            self.assertTrue(suites[name]["live_model_scored"], name)
        self.assertGreater(suites["heldout_byte_bpc"]["bpc"], 0.0)
        self.assertTrue(math.isfinite(suites["heldout_byte_bpc"]["perplexity"]))
        self.assertGreater(suites["heldout_byte_bpc"]["n_bytes"], 0)
        self.assertGreaterEqual(suites["procedural_arithmetic"]["n_items"], 1)
        self.assertGreaterEqual(suites["code_completion"]["n_items"], 1)
        self.assertGreaterEqual(suites["multiple_choice_reasoning"]["n_items"], 1)
        self.assertGreaterEqual(suites["long_context_niah"]["n_probes"], 2)
        self.assertGreater(suites["long_context_niah"]["peak_rss_kb"], 0)
        self.assertGreaterEqual(suites["live_sniff_d10_d11_d12"]["n_items"], 1)
        for key in ("d10", "d11", "d12"):
            self.assertTrue(suites["live_sniff_d10_d11_d12"][key]["live_model_scored"])

        self.assertEqual(document["reference_targets"], self.targets["models"])
        self.assertEqual(document["reference_integrity"]["fabricated_numbers"], 0)
        self.assertEqual(
            document["reference_integrity"]["checked_numbers"],
            leaderboard.count_reference_numbers(self.targets),
        )
        self.assertTrue(document["schema_validation"]["passed"])
        self.assertEqual(leaderboard.validate_scorecard(document, self.targets), [])

    def test_heldout_bpc_is_reproduced_by_direct_live_scoring(self) -> None:
        self.assertIsNotNone(self.document)
        context_chars = 256
        eval_chars = 768
        text, _meta = leaderboard._load_heldout_text("", 0, context_chars + eval_chars)
        records, _elapsed, _rss = leaderboard._score_requests(
            FAST_BIN,
            self.checkpoint,
            [{
                "prompt": text[:context_chars],
                "continuation": text[context_chars:context_chars + eval_chars],
            }],
        )
        expected_bpc = (-records[0]["sum_logp"] / float(records[0]["n_bytes"])) / math.log(2.0)
        self.assertAlmostEqual(
            expected_bpc,
            self.document["suites"]["heldout_byte_bpc"]["bpc"],
            places=5,
        )

    def test_planted_corrupt_checkpoint_fails_loudly(self) -> None:
        corrupt = self.tmp / "planted_corrupt.wubu"
        original = self.checkpoint.read_bytes()
        corrupt.write_bytes(b"WUBU_CORRUPT" + original[12:64])
        out_json = self.tmp / "corrupt_scorecard.json"
        out_md = self.tmp / "corrupt_scorecard.md"
        completed = subprocess.run(
            [
                sys.executable, str(SCRIPT),
                "--bin", str(FAST_BIN),
                "--checkpoint", str(corrupt),
                "--targets", str(TARGETS_PATH),
                "--out-json", str(out_json),
                "--out-md", str(out_md),
                "--n-arithmetic", "2",
                "--n-code", "2",
                "--n-mc", "2",
                "--niah-seeds", "1",
                "--gate-o-steps", "2",
                "--hot-resume-path", str(self.tmp / "absent_hot_resume.wubu"),
            ],
            cwd=REPO_ROOT,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=300,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0, "corrupt checkpoint must not pass")
        message = (completed.stderr + completed.stdout).lower()
        self.assertIn("error", message)
        self.assertIn("load", message)
        self.assertFalse(out_json.exists(), "corrupt checkpoint must not emit a live scorecard")
        self.assertFalse(out_md.exists())

    def test_schema_validator_rejects_fabrication_and_nonfinite_values(self) -> None:
        self.assertIsNotNone(self.document)
        self.assertEqual(leaderboard.validate_scorecard(self.document, self.targets), [])

        nonfinite = copy.deepcopy(self.document)
        nonfinite["suites"]["heldout_byte_bpc"]["bpc"] = float("nan")
        problems = leaderboard.validate_scorecard(nonfinite, self.targets)
        self.assertTrue(any("heldout_byte_bpc" in p and "finite" in p for p in problems))

        not_live = copy.deepcopy(self.document)
        not_live["live_model_scored"] = False
        problems = leaderboard.validate_scorecard(not_live, self.targets)
        self.assertTrue(any("live_model_scored" in p for p in problems))

        fabricated = copy.deepcopy(self.document)
        fabricated["reference_targets"]["Qwen3-0.6B"]["metrics"]["mmlu"]["value"] = 99.99
        problems = leaderboard.validate_scorecard(fabricated, self.targets)
        self.assertTrue(any("reference_targets" in p for p in problems))

        empty = copy.deepcopy(self.document)
        empty["suites"]["procedural_arithmetic"]["n_items"] = 0
        problems = leaderboard.validate_scorecard(empty, self.targets)
        self.assertTrue(any("procedural_arithmetic" in p for p in problems))

    def test_targets_are_sourced_and_unavailable_metrics_are_null(self) -> None:
        self.assertEqual(self.targets["schema"], leaderboard.TARGETS_SCHEMA)
        self.assertEqual(leaderboard.validate_targets(self.targets), [])
        models = self.targets["models"]
        for name in ("Qwen2.5-0.5B", "Qwen3-0.6B", "Gemma-4-E4B"):
            self.assertIn(name, models)
            model = models[name]
            self.assertIn("sources", model)
            for metric_name, metric in model["metrics"].items():
                if metric["value"] is None:
                    self.assertTrue(metric.get("note"), "%s.%s null without note" % (name, metric_name))
                else:
                    self.assertIn(metric["source"], model["sources"])
                    self.assertTrue(model["sources"][metric["source"]]["url"].startswith("https://"))
        self.assertIsNone(models["Qwen3-0.6B"]["metrics"]["heldout_byte_bpc"]["value"])
        self.assertIsNone(models["Gemma-4-E4B"]["metrics"]["gsm8k"]["value"])
        self.assertIsNone(models["Gemma-4-E4B"]["metrics"]["humaneval"]["value"])
        for model in models.values():
            self.assertIsNone(model["metrics"]["live_sniff_d10_d11_d12"]["value"])

    def test_hot_resume_read_only_probe_and_make_target(self) -> None:
        probe_dir = self.tmp / "probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        readonly = probe_dir / "read_only_copy.wubu"
        copy_sha = leaderboard._copy_readonly(self.checkpoint, readonly)
        self.assertEqual(copy_sha, self.checkpoint_sha)
        self.assertEqual(readonly.stat().st_mode & 0o222, 0)
        probe = leaderboard._probe_checkpoint_eval(FAST_BIN, readonly, 120.0)
        self.assertTrue(probe["compatible"])
        corpus = leaderboard._gate_o_corpus(probe_dir, 20261226)
        resumed = leaderboard._hot_resume_probe(FAST_BIN, readonly, corpus, probe_dir, 20261226, 120.0)
        self.assertTrue(resumed["compatible"])
        self.assertTrue(resumed["resumed"])

        missing_args = SimpleNamespace(
            checkpoint=str(self.checkpoint),
            hot_resume_path=str(probe_dir / "absent.wubu"),
            auto_checkpoint=False,
            bin=str(FAST_BIN),
            seed=20261226,
            gate_o_steps=2,
            gate_o_batch=1,
            gate_o_workers=1,
            timeout=120.0,
        )
        resolved, source = leaderboard._resolve_primary_checkpoint(missing_args, FAST_BIN, probe_dir)
        self.assertEqual(source, "explicit")
        self.assertEqual(resolved, Path(self.checkpoint))
        missing_args.checkpoint = ""
        missing_args.hot_resume_path = str(readonly)
        resolved, source = leaderboard._resolve_primary_checkpoint(missing_args, FAST_BIN, probe_dir)
        self.assertEqual(source, "persistent_hot_resume")
        self.assertEqual(resolved, readonly)

        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("eval-leaderboard:", makefile)
        self.assertIn(".PHONY: eval-leaderboard", makefile)


if __name__ == "__main__":
    unittest.main(verbosity=2)
