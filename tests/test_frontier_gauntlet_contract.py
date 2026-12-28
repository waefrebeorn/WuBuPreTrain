#!/usr/bin/env python3
"""Contract tests for the frontier gauntlet and Qwen scorecard adapters.

Covers exact Wilson intervals, fail-closed planted random/constant controls,
sealed checkpoint manifest verification, and deterministic JSONL scorecards.
"""

import hashlib
import importlib.util
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, relative_path):
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GAUNTLET = _load_module("wubu_frontier_gauntlet", "scripts/wubu_frontier_gauntlet.py")
QWEN = _load_module("wubu_qwen_eval", "scripts/wubu_qwen_eval.py")


class FrontierGauntletContractTest(unittest.TestCase):
    def test_exact_wilson_bounds_match_both_harnesses(self):
        left = GAUNTLET.wilson_ci95(50, 200)
        right = QWEN.wilson_ci95_bounds(50, 200)
        self.assertEqual(left["method"], "wilson_score")
        self.assertEqual(right["method"], "wilson_score")
        self.assertAlmostEqual(left["lower_pct"], right["lower"], places=4)
        self.assertAlmostEqual(left["upper_pct"], right["upper"], places=4)
        self.assertLess(left["lower_pct"], 25.0)
        self.assertGreater(left["upper_pct"], 25.0)

    def test_upstream_artifact_counts_become_exact_intervals(self):
        document = {
            "results": {
                "mmlu_pro": {
                    "acc,none": 0.75,
                    "correct": 75,
                    "n": 100,
                }
            }
        }
        record = GAUNTLET.parse_lm_eval_records(document, ["mmlu_pro"])["mmlu_pro"]
        self.assertEqual(record["value"], 75.0)
        self.assertEqual(record["ci95"]["correct"], 75)
        self.assertEqual(record["ci95"]["n"], 100)
        self.assertLess(record["ci95"]["lower_pct"], 75.0)
        self.assertGreater(record["ci95"]["upper_pct"], 75.0)
        self.assertTrue(record["planted_failure"]["gate_passed"])

        no_counts = {
            "results": {"mmlu_pro": {"acc,none": 0.75}}
        }
        missing = GAUNTLET.parse_lm_eval_records(no_counts, ["mmlu_pro"])["mmlu_pro"]
        self.assertIsNone(missing["ci95"])

    def test_random_and_constant_baselines_are_rejected(self):
        gauntlet_bad = GAUNTLET.metric_record(
            25.0, 25, 100, 25.0, 25.0, "contract"
        )
        self.assertFalse(gauntlet_bad["planted_failure"]["gate_passed"])
        self.assertTrue(gauntlet_bad["planted_failure"]["rejected_as_planted"])

        qwen_bad = QWEN.planted_failure_check(25, 100, 25.0, 25.0)
        self.assertFalse(qwen_bad["gate_passed"])
        self.assertTrue(qwen_bad["rejected_as_planted"])

        constant_bad = QWEN.planted_failure_check(30, 100, 10.0, 30.0)
        self.assertFalse(constant_bad["gate_passed"])
        self.assertTrue(constant_bad["rejected_as_planted"])

        good = QWEN.planted_failure_check(75, 100, 25.0, 25.0)
        self.assertTrue(good["gate_passed"])
        self.assertFalse(good["rejected_as_planted"])

    def test_sealed_checkpoint_and_manifest_tamper_detection(self):
        with tempfile.TemporaryDirectory(prefix="wubu_contract_seal_") as tmp_name:
            tmp = Path(tmp_name)
            checkpoint = tmp / "model.wubu"
            original = b"WUBU-CONTRACT-SEALED-CHECKPOINT" * 32
            checkpoint.write_bytes(original)

            sealed = GAUNTLET.seal_checkpoint(checkpoint, tmp / "sealed")
            copy_path = Path(sealed["sealed_copy_path"])
            self.assertEqual(sealed["sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(copy_path.read_bytes(), original)
            self.assertEqual(stat.S_IMODE(copy_path.stat().st_mode) & 0o222, 0)
            self.assertTrue(GAUNTLET.verify_sealed(sealed)["unchanged"])

            copy_path.chmod(0o644)
            copy_path.write_bytes(b"tampered")
            with self.assertRaises(GAUNTLET.GauntletError) as raised:
                GAUNTLET.verify_sealed(sealed)
            self.assertEqual(raised.exception.code, GAUNTLET.EXIT_CHECKPOINT)

            fake_wubuos = tmp / "wubuos"
            fake_smoke = tmp / "smoke.sh"
            fake_wubuos.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_smoke.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_wubuos.chmod(0o755)
            fake_smoke.chmod(0o755)
            parser = GAUNTLET.build_parser()
            cfg = GAUNTLET.normalize_config(parser.parse_args([
                "--checkpoint", str(checkpoint),
                "--suites", "wubuos",
                "--wubuos-bin", str(fake_wubuos),
                "--wubuos-smoke-script", str(fake_smoke),
                "--artifact-dir", str(tmp / "artifacts"),
                "--scorecard-jsonl", str(tmp / "scorecard.jsonl"),
            ]))
            report = GAUNTLET.run_live(
                cfg, REPO_ROOT / "research/frontier_gauntlet_targets.json"
            )
            self.assertTrue(report["validation"]["passed"], report["validation"]["problems"])
            self.assertEqual(report["checkpoint"]["sha256"], sealed["sha256"])
            self.assertEqual(report["manifest"]["checkpoint"]["sha256"], sealed["sha256"])
            self.assertTrue(report["manifest"]["checkpoint"]["verification"]["unchanged"])
            self.assertEqual(
                report["manifest"]["manifest_sha256"], report["manifest_sha256"]
            )

            tampered = json.loads(json.dumps(report))
            tampered["manifest"]["checkpoint"]["sha256"] = "0" * 64
            problems = GAUNTLET.validate_report(
                tampered, cfg, check_validation_block=False
            )
            self.assertTrue(any("manifest" in problem for problem in problems))

    def test_deterministic_jsonl_scorecard(self):
        with tempfile.TemporaryDirectory(prefix="wubu_contract_scorecard_") as tmp_name:
            tmp = Path(tmp_name)
            checkpoint = tmp / "model.wubu"
            checkpoint.write_bytes(b"WUBU-CONTRACT-SCORECARD" * 32)
            fake_wubuos = tmp / "wubuos"
            fake_smoke = tmp / "smoke.sh"
            fake_wubuos.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_smoke.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_wubuos.chmod(0o755)
            fake_smoke.chmod(0o755)
            parser = GAUNTLET.build_parser()
            cfg = GAUNTLET.normalize_config(parser.parse_args([
                "--checkpoint", str(checkpoint),
                "--suites", "lm_eval",
                "--artifact-dir", str(tmp / "artifacts"),
            ]))
            report = GAUNTLET.run_live(
                cfg, REPO_ROOT / "research/frontier_gauntlet_targets.json"
            )
            detail = GAUNTLET.metric_record(
                75.0, 75, 100, 25.0, 25.0, "lm_eval"
            )
            report["suites"]["lm_eval"] = {
                "suite": "lm_eval",
                "status": "passed",
                "steps": [],
                "metrics": {"mmlu_pro": detail["value"]},
                "metric_details": {"mmlu_pro": detail},
                "error": None,
            }
            first = GAUNTLET.serialize_scorecard_jsonl(report)
            second = GAUNTLET.serialize_scorecard_jsonl(report)
            self.assertEqual(first, second)
            rows = [json.loads(line) for line in first.decode("utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["metric"], "mmlu_pro")
            self.assertEqual(row["score_pct"], 75.0)
            self.assertLess(row["ci95_lower_pct"], 75.0)
            self.assertGreater(row["ci95_upper_pct"], 75.0)
            self.assertEqual(row["checkpoint_sha256"], report["checkpoint"]["sha256"])
            self.assertEqual(row["manifest_sha256"], report["manifest_sha256"])

            qwen_report = QWEN.synthetic_report(tasks=["mmlu_pro", "aime24"], n=8)
            qwen_config = QWEN.QwenEvalConfig()
            report_bytes = (json.dumps(qwen_report, indent=2, sort_keys=True) + "\n").encode(
                "utf-8"
            )
            records, jsonl_a, digest_a, _hit = QWEN.emit_render_outputs(
                qwen_report, report_bytes, tmp / "qwen.json", qwen_config
            )
            _records, jsonl_b, digest_b, _hit = QWEN.emit_render_outputs(
                qwen_report, report_bytes, tmp / "qwen.json", qwen_config
            )
            self.assertEqual(jsonl_a, jsonl_b)
            self.assertEqual(digest_a, digest_b)
            self.assertEqual(digest_a, hashlib.sha256(jsonl_a).hexdigest())
            self.assertTrue(records)
            self.assertTrue(all("ci95_lower_pct" in row for row in records))
            self.assertTrue(all("planted_gate_passed" in row for row in records))


if __name__ == "__main__":
    unittest.main(verbosity=2)
