"""Own tests for the G1-G7 roadmap and next-card backlog artifacts.

Verifies every roadmap card is unique against the existing research queues and
that the scheduler priority list is exactly the ordered set of roadmap ids.
"""

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROADMAP_DOC = ROOT / "docs" / "ROADMAP.md"
ROADMAP_CARDS = ROOT / "research" / "math_cards_roadmap.json"
PRIORITY = ROOT / "research" / "backlog_priority.json"


def load_json(path):
    with path.open() as handle:
        return json.load(handle)


class RoadmapBacklogTest(unittest.TestCase):
    def test_roadmap_doc_covers_lily_pad_and_risks(self):
        text = ROADMAP_DOC.read_text()
        for needle in ("Lily Pad", "Mixture-of-agents", "Top risks", "backlog_priority.json"):
            self.assertIn(needle.lower(), text.lower())

    def test_cards_unique_against_existing_queues(self):
        existing = set()
        for path in sorted((ROOT / "research").glob("math_cards*.json")):
            if path.name == ROADMAP_CARDS.name:
                continue
            try:
                data = load_json(path)
            except json.JSONDecodeError:
                text = path.read_text()
                for match in re.finditer(r'"id"\s*:\s*"([^"]+)"', text):
                    existing.add(match.group(1))
                continue
            if isinstance(data, list):
                for card in data:
                    if isinstance(card, dict) and "id" in card:
                        existing.add(card["id"])
        cards = load_json(ROADMAP_CARDS)
        self.assertEqual(len(cards), 10)
        ids = [card["id"] for card in cards]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(existing.isdisjoint(ids))
        for card in cards:
            for field in ("id", "goal", "title", "metric", "before", "task", "win_threshold"):
                self.assertTrue(card.get(field), f"{card.get('id')} missing {field}")

    def test_priority_is_exact_ordered_card_list(self):
        cards = load_json(ROADMAP_CARDS)
        priority = load_json(PRIORITY)
        self.assertEqual(priority["schema"], "wubu.backlog_priority/1")
        self.assertEqual(priority["priority"], [card["id"] for card in cards])


if __name__ == "__main__":
    unittest.main()
