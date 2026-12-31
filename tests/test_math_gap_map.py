import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class MathGapMapContractTest(unittest.TestCase):
    def test_inventory_document_has_statuses_and_ranking(self):
        text = (ROOT / "docs" / "MATH_GAP_MAP.md").read_text()
        for status in ("WIRED", "PARTIAL", "PRESENT-UNWIRED", "MISSING"):
            self.assertIn(status, text)
        self.assertIn("## Inventory", text)
        self.assertIn("## Ranked experiments", text)
        self.assertIn("No BPC delta is claimed here", text)
        self.assertGreaterEqual(text.count("**MISSING**"), 4)

    def test_cards_are_concrete_matched_gpu_ab_tasks(self):
        cards = json.loads((ROOT / "research" / "math_cards.json").read_text())
        self.assertGreaterEqual(len(cards), 8)
        self.assertLessEqual(len(cards), 12)
        seen = set()
        for card in cards:
            self.assertEqual(set(card), {"id", "goal", "title", "task"})
            self.assertRegex(card["id"], r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
            self.assertRegex(card["goal"], r"^G[1-7]$")
            self.assertNotIn(card["id"], seen)
            seen.add(card["id"])
            task = card["task"]
            lowered = task.lower()
            for required in (
                "gpu",
                "matched",
                "held-out",
                "bpc",
                "win threshold",
                "per-domain",
                "scripts/wubu_efficiency_pareto.py",
            ):
                self.assertIn(required, lowered)
            self.assertTrue(re.search(r"<= -\d+\.\d+", task))


if __name__ == "__main__":
    unittest.main()
