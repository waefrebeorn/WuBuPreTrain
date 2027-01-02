#!/usr/bin/env python3
"""Unit tests for scripts/wubu_gap_ledger.py and the round-1 research cards."""
from __future__ import annotations

import importlib.util
import json
import re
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
            self.assertIn("weakness.niah_live_recall", payload["measure_first"])
            self.assertNotIn("weakness.niah_live_recall", payload["top_gaps"])
            self.assertIn("MEASURE_FIRST queue", markdown)

    def _tree(self, tmp):
        root = Path(tmp)
        for rel in ("config", "data/atlas", "data/val", "research",
                    "docs/math", "scripts", "obj/gate", "checkpoints"):
            (root / rel).mkdir(parents=True, exist_ok=True)
        return root

    def test_summary_counts_partition_ledger_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            (root / "config/usable_targets.json").write_text(
                json.dumps({"goal": "G7", "targets": []}), encoding="utf-8")
            (root / "data/atlas/atlas.json").write_text(
                json.dumps({"domains": {"web_edu": {}}}), encoding="utf-8")
            (root / "obj/gate/domain_bpc.json").write_text(
                json.dumps({"domains": {"web_edu": {"bpc": 2.5}}}), encoding="utf-8")
            (root / "docs/NOW.md").write_text("CUDA 100 tok/s\n", encoding="utf-8")
            payload, markdown = self.mod.build(
                root, root / "obj/gate/usable_scorecard.json",
                root / "obj/gate/domain_bpc.json", {})
            counts = payload["counts"]
            self.assertIn("measured", counts)
            self.assertEqual(counts["total"], len(payload["gaps"]))
            self.assertEqual(
                counts["total"],
                counts["fail"] + counts["unmeasured"] + counts["pass"] +
                counts["measured"])
            self.assertGreaterEqual(counts["measured"], 2)
            for gap in payload["gaps"]:
                self.assertIn(gap["status"], counts)
            self.assertIn("%d measured" % counts["measured"], markdown)

    def test_gpu_parity_requires_positive_device_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            (root / "docs/GPU_KERNEL_PARITY.md").write_text(
                "Host math parity only; device parity not measured here.\n",
                encoding="utf-8")
            gaps = {g["id"]: g for g in self.mod.collect_gpu(root)}
            self.assertNotEqual(gaps["gpu.device_parity_documented"]["status"], "pass")
            artifact = root / "obj/gate/gpu_device_parity.json"
            artifact.write_text(json.dumps(
                {"device_executed": True, "passed": True}), encoding="utf-8")
            gaps = {g["id"]: g for g in self.mod.collect_gpu(root)}
            self.assertEqual(gaps["gpu.device_parity_documented"]["status"], "pass")
            artifact.write_text(json.dumps(
                {"device_executed": True, "passed": False}), encoding="utf-8")
            gaps = {g["id"]: g for g in self.mod.collect_gpu(root)}
            self.assertEqual(gaps["gpu.device_parity_documented"]["status"], "fail")

    def test_recorded_tok_s_reads_throughput_not_bpc(self):
        text = ("valBPC5.4189 tok/s2344\n"
                "train 3890 tok/s\n"
                "valBPC6.2144 tok/s2348\n")
        self.assertEqual(self.mod._last_tok_s(text), 2348.0)
        self.assertIsNone(self.mod._last_tok_s("valBPC5.4189 only\n"))

    def test_math_gaps_count_inventory_rows_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            (root / "docs/math/MATH_INVENTORY.md").write_text(
                "Status legend: PRESENT-UNWIRED MISSING MISSING\n"
                "- WIRED: 1 | PARTIAL: 2 | PRESENT-UNWIRED: 9 | MISSING: 9\n"
                "\n"
                "| Construct | Status | Effect |\n"
                "|---|---|---|\n"
                "| `a` | **PRESENT-UNWIRED** | BPC |\n"
                "| `b` | **MISSING** | BPC |\n"
                "| `c` | **WIRED** | BPC |\n", encoding="utf-8")
            gaps = {g["id"]: g for g in self.mod.collect_math_gaps(root)}
            self.assertEqual(
                gaps["math.unwired_or_missing_constructs"]["current"], 2)

    def test_niah_status_follows_parsed_recall_and_p_scoping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            (root / "research/devils_advocacy_docket.json").write_text(
                json.dumps({"charges": []}), encoding="utf-8")
            (root / "docs/NOW.md").write_text(
                "other benchmark p = 0.42\n", encoding="utf-8")
            (root / "README.md").write_text(
                "unrelated result p = 0.9\n"
                "Live long-context NIAH recall 19/20 = 95.0%.\n",
                encoding="utf-8")
            gaps = {g["id"]: g for g in self.mod.collect_confirmed_weakness(root)}
            self.assertAlmostEqual(gaps["weakness.niah_live_recall"]["current"], 0.95)
            self.assertEqual(gaps["weakness.niah_live_recall"]["status"], "pass")
            sig = gaps["weakness.niah_live_significance"]
            self.assertIsNone(sig["current"])
            self.assertEqual(sig["status"], "unmeasured")
            (root / "README.md").write_text(
                "Live NIAH 2/4 = 50%, one-sided p = 0.2617\n", encoding="utf-8")
            gaps = {g["id"]: g for g in self.mod.collect_confirmed_weakness(root)}
            self.assertEqual(gaps["weakness.niah_live_recall"]["status"], "fail")
            self.assertEqual(gaps["weakness.niah_live_significance"]["current"], 0.2617)
            self.assertEqual(gaps["weakness.niah_live_significance"]["status"], "fail")

    def _card_round(self, path):
        match = re.search(r"math_cards_gaps_(\d+)\.json$", path.name)
        return int(match.group(1)) if match else -1

    def test_gap_card_files_sort_by_numeric_round_descending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            for rnd in (1, 2, 10):
                (root / "research" / ("math_cards_gaps_%d.json" % rnd)).write_text(
                    json.dumps([{"id": "card-%d" % rnd, "gap": "gap-%d" % rnd}]),
                    encoding="utf-8")
            names = [name for name, _ in self.mod.load_gap_cards(root)]
            self.assertEqual(
                names,
                ["math_cards_gaps_10.json", "math_cards_gaps_2.json",
                 "math_cards_gaps_1.json"])

    def test_round_history_accounts_for_measured_failed_atlas_target(self):
        rounds = json.loads(
            (ROOT / "research" / "gap_ledger_rounds.json").read_text(encoding="utf-8"))
        payload, _ = self.mod.build(
            ROOT, ROOT / "obj" / "gate" / "usable_scorecard.json",
            ROOT / "obj" / "gate" / "domain_bpc.json", {})
        status = {gap["id"]: gap["status"] for gap in payload["gaps"]}
        self.assertEqual(status.get("domain_bpc.measured_domains"), "fail")
        round_two = next(r for r in rounds if r.get("round") == 2)
        summary = round_two["summary"]
        self.assertNotIn("10/10 unmeasured", summary)
        self.assertIn("matched-token A/B", summary)
        self.assertIn("domain_bpc.measured_domains", summary)

    def test_gap_cards_cover_gaps_and_state_training_or_data(self):
        card_paths = list((ROOT / "research").glob("math_cards_gaps_*.json"))
        self.assertGreaterEqual(len(card_paths), 2)
        payload, _ = self.mod.build(
            ROOT, ROOT / "obj" / "gate" / "usable_scorecard.json",
            ROOT / "obj" / "gate" / "domain_bpc.json", {})
        ledger = {gap["id"]: gap for gap in payload["gaps"]}
        covered = self.mod.covered_gap_ids(ROOT)
        self.assertTrue(set(covered) <= set(ledger))
        rounds = {}
        for path in card_paths:
            rounds[self._card_round(path)] = json.loads(path.read_text(encoding="utf-8"))
        ids = set()
        gaps_seen = set()
        for rnd in sorted(rounds):
            cards = rounds[rnd]
            self.assertGreaterEqual(len(cards), 5, "round %d" % rnd)
            self.assertLessEqual(len(cards), 10, "round %d" % rnd)
            for card in cards:
                for key in ("id", "goal", "gap", "title", "task", "win_threshold", "sources"):
                    self.assertIn(key, card, "card missing %s: %s" % (key, card.get("id")))
                self.assertTrue(card["sources"])
                for source in card["sources"]:
                    self.assertIsInstance(source, dict, "source must be a dict: %s" % card["id"])
                    self.assertRegex(source.get("url", ""), r"^https?://",
                                     "source url must be http(s): %s" % card["id"])
                    self.assertTrue(str(source.get("title", "")).strip(),
                                    "source title missing: %s" % card["id"])
                    self.assertTrue(str(source.get("hop", "")).strip(),
                                    "source hop missing: %s" % card["id"])
                text = (card["win_threshold"] or "") + (card["task"] or "")
                self.assertIn("3 seeds", text)
                self.assertIn("BPC", text)
                self.assertNotIn(card["id"], ids,
                                 "duplicate card id across rounds: %s" % card["id"])
                ids.add(card["id"])
                self.assertIn(card["gap"], ledger,
                              "card gap %s is not a real ledger gap" % card["gap"])
                self.assertEqual(
                    card["goal"], ledger[card["gap"]]["goal"],
                    "card %s goal %s does not match ledger goal %s for gap %s" % (
                        card["id"], card["goal"], ledger[card["gap"]]["goal"],
                        card["gap"]))
                self.assertNotIn(
                    card["gap"], gaps_seen,
                    "round %d re-covers already-covered gap %s" % (rnd, card["gap"]))
            for card in cards:
                cover_ids = [card["gap"]] + [
                    str(extra) for extra in (card.get("also_fixes") or []) if extra]
                seen_in_round = set()
                for gid in cover_ids:
                    self.assertIn(
                        gid, ledger,
                        "card %s also_fixes/gap %s is not a real ledger gap" % (
                            card["id"], gid))
                    self.assertNotIn(
                        gid, seen_in_round,
                        "card %s repeats covered gap %s within the card" % (
                            card["id"], gid))
                    self.assertNotIn(
                        gid, gaps_seen,
                        "round %d re-covers already-covered gap %s (via %s)" % (
                            rnd, gid, card["id"]))
                    seen_in_round.add(gid)
            for card in cards:
                gaps_seen.add(card["gap"])
                for extra in (card.get("also_fixes") or []):
                    if extra:
                        gaps_seen.add(str(extra))

        newest = max(rounds)
        newest_file = next(p for p in card_paths if self._card_round(p) == newest)
        prior_covered = set()
        for path in (ROOT / "research").glob("math_cards*.json"):
            if path == newest_file:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, list):
                continue
            for card in data:
                if isinstance(card, dict):
                    for key in ("gap", "gap_id"):
                        if card.get(key):
                            prior_covered.add(card[key])
                    extra = card.get("also_fixes")
                    if isinstance(extra, list):
                        prior_covered.update(str(item) for item in extra if item)
        area_order = {"context": 0, "output": 1, "agentic": 2, "knowledge": 3,
                      "modality": 4, "capacity": 5}

        def oracle_key(gap):
            return (-gap["priority"], -int(bool(gap["required"])),
                    area_order.get(gap.get("area", ""), 9), gap["id"])

        oracle_top = [
            gap["id"] for gap in sorted(payload["gaps"], key=oracle_key)
            if gap["status"] in ("fail", "measured")
            and gap["id"] not in prior_covered
            and gap["distance"] > 0.0
        ][:5]
        expected_top = [gap["id"] for gap in self.mod.top_uncovered_gaps(
            payload["gaps"], prior_covered, limit=5)]
        self.assertEqual(expected_top, oracle_top,
                         "top_uncovered_gaps disagrees with the measured-only oracle")
        self.assertEqual(len(expected_top), 5)
        newest_gaps = {card["gap"] for card in rounds[newest]}
        missing = set(expected_top) - newest_gaps
        self.assertFalse(
            missing,
            "newest round %d does not cover the advertised top 5 uncovered gaps: %s" % (
                newest, sorted(missing)))

    def test_measure_first_keeps_unmeasured_gaps_covered_by_cards(self):
        payload, _ = self.mod.build(
            ROOT, ROOT / "obj" / "gate" / "usable_scorecard.json",
            ROOT / "obj" / "gate" / "domain_bpc.json", {})
        covered = self.mod.covered_gap_ids(ROOT)
        by_id = {gap["id"]: gap for gap in payload["gaps"]}
        for gid in ("scorecard.context.ruler_13task_avg_1m",
                    "scorecard.modality.grokking_sustained"):
            self.assertIn(gid, covered, "round-4 card must cover %s" % gid)
            self.assertEqual(by_id[gid]["status"], "unmeasured")
            self.assertIn(gid, payload["measure_first"],
                          "unmeasured covered gap %s dropped from MEASURE_FIRST" % gid)
        gaps = [self.mod.make_gap(
            "unit.unmeasured", "usable_scorecard", "G7", "metric", None, 1, ">=")]
        queued = self.mod.measure_first_gaps(gaps, {"unit.unmeasured": "card"})
        self.assertIn("unit.unmeasured", [gap["id"] for gap in queued])

    def test_covered_gap_ids_honours_also_fixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            (root / "research" / "math_cards_gaps_1.json").write_text(
                json.dumps([{"id": "c1", "gap": "gap.a",
                             "also_fixes": ["gap.b"]}]), encoding="utf-8")
            covered = self.mod.covered_gap_ids(root)
            self.assertIn("gap.a", covered)
            self.assertIn("gap.b", covered)
            gaps = [
                self.mod.make_gap("gap.a", "t", "G7", "m", 0, 1, ">="),
                self.mod.make_gap("gap.b", "t", "G7", "m", 0, 1, ">="),
                self.mod.make_gap("gap.c", "t", "G7", "m", 0, 1, ">="),
            ]
            top = [gap["id"] for gap in self.mod.top_uncovered_gaps(
                gaps, covered, limit=5)]
            self.assertEqual(top, ["gap.c"])
        real_covered = self.mod.covered_gap_ids(ROOT)
        self.assertIn("weakness.niah_live_recall", real_covered)
        payload, _ = self.mod.build(
            ROOT, ROOT / "obj" / "gate" / "usable_scorecard.json",
            ROOT / "obj" / "gate" / "domain_bpc.json", {})
        self.assertNotIn("weakness.niah_live_recall", payload["top_gaps"])

    def test_eval_only_cards_do_not_claim_unmatched_ab_and_ruler_requires_target(self):
        cards = {}
        for path in (ROOT / "research").glob("math_cards_gaps_*.json"):
            for card in json.loads(path.read_text(encoding="utf-8")):
                cards[card["id"]] = card
        for cid in ("atlas-val-shards-materialized",
                    "qwen-eval-live-checkpoint-runner"):
            threshold = cards[cid]["win_threshold"].lower()
            self.assertNotIn("paired delta", threshold,
                             "%s requires an arm/control delta without a control" % cid)
            self.assertIn("bpc", threshold)
        ruler = cards["ruler-13task-harness-live"]["win_threshold"]
        self.assertRegex(
            ruler, r"(?i)ruler.*(>=|at least)\s*0?\.8",
            "RULER threshold must require the ledger target >= 0.8, not just measurement")

    def test_committed_ledger_artifacts_are_fresh(self):
        state_path = ROOT / "research" / "gap_ledger_state.json"
        self.assertTrue(state_path.is_file(),
                        "research/gap_ledger_state.json must be committed")
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        payload, markdown = self.mod.build(
            ROOT, ROOT / "obj" / "gate" / "usable_scorecard.json",
            ROOT / "obj" / "gate" / "domain_bpc.json", prev)
        stale_md = ROOT / "docs" / "GAP_LEDGER.md"
        self.assertTrue(stale_md.is_file(), "docs/GAP_LEDGER.md must be committed")

        def strip_timestamp(text):
            return re.sub(r"_Generated [^ ]+ by", "_Generated TIMESTAMP by", text)

        self.assertEqual(
            strip_timestamp(stale_md.read_text(encoding="utf-8")).strip(),
            strip_timestamp(markdown).strip(),
            "docs/GAP_LEDGER.md is stale; rerun scripts/wubu_gap_ledger.py")
        self.assertEqual(
            json.loads(state_path.read_text(encoding="utf-8")),
            self.mod._state_from_payload(payload),
            "research/gap_ledger_state.json is stale; rerun scripts/wubu_gap_ledger.py")
        summary = "- gaps: %d total, %d fail, %d unmeasured, %d pass, %d measured" % (
            payload["counts"]["total"], payload["counts"]["fail"],
            payload["counts"]["unmeasured"], payload["counts"]["pass"],
            payload["counts"]["measured"])
        self.assertIn(summary, markdown)


if __name__ == "__main__":
    unittest.main()
