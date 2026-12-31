#!/usr/bin/env python3
"""Unit tests for scripts/wubu_gap_ledger.py and the round-1 research cards."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_module():
    path = ROOT / "scripts" / "wubu_gap_ledger.py"
    spec = importlib.util.spec_from_file_location("wubu_gap_ledger", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class GapLedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_normalized_distance_operators(self):
        d = self.mod.normalized_distance
        self.assertAlmostEqual(d(128, 1024, ">="), (1024 - 128) / 1024)
        self.assertEqual(d(2048, 1024, ">="), 0.0)
        self.assertEqual(d(None, 1024, ">="), 1.0)
        self.assertAlmostEqual(d(0.15, 0.10, "<="), 0.5)
        self.assertEqual(d(0.05, 0.05, "<="), 0.0)
        self.assertEqual(d(1, 1, "=="), 0.0)
        self.assertEqual(d(0, 1, "=="), 1.0)

    def test_make_gap_priority_and_status(self):
        gap = self.mod.make_gap(
            "x", "usable_scorecard", "G7", "metric", 128, 1024, ">=",
            unit="tokens", required=True)
        self.assertEqual(gap["status"], "fail")
        self.assertAlmostEqual(gap["distance"], (1024 - 128) / 1024, places=5)
        self.assertAlmostEqual(gap["priority"], gap["distance"] * 1.5, places=5)
        unmeasured = self.mod.make_gap(
            "y", "usable_scorecard", "G7", "metric", None, 1, ">=")
        self.assertEqual(unmeasured["status"], "unmeasured")
        self.assertEqual(unmeasured["distance"], 1.0)

    def test_fixture_ledger_ranking_trend_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in ("config", "data/atlas", "data/val", "research",
                        "docs/math", "scripts", "obj/gate", "checkpoints"):
                (root / rel).mkdir(parents=True, exist_ok=True)
            (root / "config" / "usable_targets.json").write_text(json.dumps({
                "goal": "G7",
                "targets": [
                    {"id": "context.native_window_tokens", "area": "context",
                     "title": "native context", "unit": "tokens",
                     "comparator": ">=", "target": 1000, "required": True},
                    {"id": "output.max_generation_tokens", "area": "output",
                     "title": "max gen", "unit": "tokens",
                     "comparator": ">=", "target": 100, "required": True},
                ],
            }), encoding="utf-8")
            (root / "obj/gate/usable_scorecard.json").write_text(json.dumps({
                "targets": [
                    {"id": "context.native_window_tokens", "current": 128,
                     "status": "fail"},
                    {"id": "output.max_generation_tokens", "current": 500,
                     "status": "pass"},
                ],
            }), encoding="utf-8")
            (root / "data/atlas/atlas.json").write_text(json.dumps({
                "domains": {"web_edu": {}, "code": {}},
                "val": {"web_edu": {"path": "data/val/atlas_web_edu.txt"},
                        "code": {"path": "data/val/atlas_code.txt"}},
            }), encoding="utf-8")
            (root / "data/val/atlas_web_edu.txt").write_text("x", encoding="utf-8")
            (root / "research/devils_advocacy_docket.json").write_text(json.dumps({
                "board": "test", "n_charges": 2,
                "verdict_counts": {"CONFIRMED_WEAKNESS": 1},
                "charges": [{"id": "D10", "category": "sycophancy",
                             "critic_charge": "x",
                             "judge_verdict": "CONFIRMED_WEAKNESS",
                             "recommended_fix": "y"}],
            }), encoding="utf-8")
            (root / "docs/math/MATH_INVENTORY.md").write_text(
                "WIRED PARTIAL PRESENT-UNWIRED MISSING MISSING\n", encoding="utf-8")
            (root / "scripts/wubu_qwen_eval.py").write_text(
                'QWEN3_0_6B_BASE = {\n    "mmlu": 52.81,\n}\n', encoding="utf-8")
            (root / "config/data_paths.json").write_text(json.dumps({
                "targets": {"a": {"covered": True}, "b": {"covered": False}},
                "uncovered": ["b"],
            }), encoding="utf-8")
            prev = {"scorecard.context.native_window_tokens": {
                "current": 64, "distance": 0.936, "status": "fail"}}
            payload, markdown = self.mod.build(
                root, root / "obj/gate/usable_scorecard.json",
                root / "obj/gate/domain_bpc.json", prev)
            by_id = {g["id"]: g for g in payload["gaps"]}
            ctx = by_id["scorecard.context.native_window_tokens"]
            self.assertEqual(ctx["status"], "fail")
            self.assertAlmostEqual(ctx["distance"], 0.872, places=3)
            self.assertEqual(ctx["trend"], "improved")
            self.assertEqual(by_id["scorecard.output.max_generation_tokens"]["status"], "pass")
            self.assertEqual(by_id["data_atlas.val_shards_present"]["current"], 1)
            self.assertEqual(by_id["data.uncovered_targets"]["current"], 1)
            self.assertIn("Round history", markdown)
            self.assertIn("scorecard.context.native_window_tokens", markdown)
            self.assertIn("weakness.niah_live_recall", payload["top_gaps"])

    def test_round1_cards_cover_gaps_and_state_training_or_data(self):
        cards = json.loads(
            (ROOT / "research" / "math_cards_gaps_1.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cards), 5)
        self.assertLessEqual(len(cards), 10)
        ids = set()
        for card in cards:
            for key in ("id", "goal", "gap", "title", "task", "win_threshold", "sources"):
                self.assertIn(key, card, "card missing %s: %s" % (key, card.get("id")))
            self.assertTrue(card["sources"])
            text = (card["win_threshold"] or "") + (card["task"] or "")
            self.assertIn("3 seeds", text)
            self.assertIn("BPC", text)
            self.assertNotIn(card["id"], ids)
            ids.add(card["id"])
        covered = self.mod.covered_gap_ids(ROOT)
        for card in cards:
            self.assertIn(card["gap"], covered)

    def test_generated_ledger_artifact_is_fresh_json(self):
        from pathlib import Path as _P
        ledger_json = ROOT / "obj" / "gate" / "gap_ledger.json"
        if not ledger_json.is_file():
            self.skipTest("obj/gate/gap_ledger.json not generated in this tree")
        payload = json.loads(ledger_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "wubu.gap_ledger/1")
        self.assertGreater(payload["counts"]["total"], 0)
        self.assertTrue(payload["top_gaps"])


if __name__ == "__main__":
    unittest.main()
