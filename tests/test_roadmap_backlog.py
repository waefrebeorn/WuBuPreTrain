"""Own tests for the G1-G7 roadmap and next-card backlog artifacts.

The tests parse the schedule from the card dependency graph instead of
accepting the authored order on faith: the priority list must be a valid
topological order produced by ``scripts/wubu_roadmap_scheduler.py``, every
pad must be covered or declared deferred, and every card gate must carry a
concrete numeric threshold.
"""

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROADMAP_DOC = ROOT / "docs" / "ROADMAP.md"
ROADMAP_CARDS = ROOT / "research" / "math_cards_roadmap.json"
PRIORITY = ROOT / "research" / "backlog_priority.json"
SCHEDULER = ROOT / "scripts" / "wubu_roadmap_scheduler.py"
MAKEFILE = ROOT / "Makefile"


def load_json(path):
    with path.open() as handle:
        return json.load(handle)


def load_scheduler():
    spec = importlib.util.spec_from_file_location("wubu_roadmap_scheduler", SCHEDULER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def run_scheduler(*args):
    return subprocess.run(
        [sys.executable, str(SCHEDULER), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def write_temp_plan(testcase, cards, backlog):
    tmpdir = tempfile.TemporaryDirectory()
    testcase.addCleanup(tmpdir.cleanup)
    tmp = Path(tmpdir.name)
    cards_path = tmp / "math_cards_roadmap.json"
    priority_path = tmp / "backlog_priority.json"
    cards_path.write_text(json.dumps(cards), encoding="utf-8")
    priority_path.write_text(json.dumps(backlog), encoding="utf-8")
    return cards_path, priority_path


class RoadmapBacklogTest(unittest.TestCase):
    def test_roadmap_doc_has_full_pad_sequence_and_risk_tests(self):
        text = ROADMAP_DOC.read_text()
        self.assertIn("Lily Pad", text)
        self.assertIn("Mixture-of-agents", text)
        self.assertIn("Top risks", text)
        self.assertIn("backlog_priority.json", text)

        rows = []
        for line in text.splitlines():
            match = re.match(r"^\|\s*\*\*L([0-8])\*\*\s*\|(.*)\|\s*$", line)
            if match:
                rows.append((int(match.group(1)), [cell.strip() for cell in match.group(2).split("|")]))
        self.assertEqual([pad for pad, _ in rows], list(range(9)))
        for pad, cells in rows:
            self.assertEqual(len(cells), 4, f"L{pad} must have leap/gate/compute/lane")
            self.assertTrue(all(cells), f"L{pad} has an empty cell")
            self.assertRegex(cells[1], r"\d", f"L{pad} gate has no numeric threshold")

        risk_section = text.split("## 3. Top risks", 1)[1].split("\n## ", 1)[0]
        risk_rows = [line for line in risk_section.splitlines() if line.startswith("|")]
        self.assertGreaterEqual(len(risk_rows), 4, "risk table missing")
        for row in risk_rows[2:]:
            cells = [c.strip() for c in row.strip("|").split("|")]
            self.assertEqual(len(cells), 2, f"bad risk row: {row}")
            refs = re.findall(r"`([^`]+)`", cells[1])
            paths = []
            for ref in refs:
                token = ref.strip().split()[0].strip("(),.").split("#", 1)[0]
                if "/" in token or "." in token:
                    paths.append(token)
            self.assertTrue(
                any((ROOT / path).exists() for path in paths),
                f"retirement test has no existing repo reference: {cells[1]}",
            )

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

    def test_cards_are_schedulable_with_concrete_numeric_gates(self):
        cards = load_json(ROADMAP_CARDS)
        backlog = load_json(PRIORITY)
        self.assertEqual(backlog["schema"], "wubu.backlog_priority/1")
        for card in cards:
            self.assertRegex(card.get("pad", ""), r"^L[0-8]$", card["id"])
            self.assertIsInstance(card.get("depends_on"), list, card["id"])
            threshold = card["win_threshold"]
            self.assertRegex(threshold, r"(>=|<=|>|<|p<0\.05|\b[0-9]+(\.[0-9]+)?\b)", card["id"])
            for vague in ("bounded RSS", "configured limit", "documented target", "within tolerance"):
                self.assertNotIn(vague.lower(), threshold.lower(), f"{card['id']} still vague: {vague}")
        self.assertIn("L7", backlog.get("deferred_pads", {}))

        longctx = next(c for c in cards if c["id"] == "longctx-cuda-state-carry")
        self.assertNotIn("needle", longctx["win_threshold"].lower(),
                         "trained needle recall belongs to the context-training card")
        self.assertIn("1e-3", longctx["win_threshold"])
        train = next(c for c in cards if c["id"] == "context-extension-train-schedule")
        self.assertIn("needle", train["win_threshold"].lower())
        longout = next(c for c in cards if c["id"] == "long-output-coherence-live")
        for value in ("0.05", "0.80", "262,144"):
            self.assertIn(value, longout["win_threshold"])
        hive = next(c for c in cards if c["id"] == "hive-outage-resume-gate")
        self.assertIn("1e-4", hive["win_threshold"])
        self.assertIn("0.5%", hive["win_threshold"])

        baseline = next(c for c in cards if c["id"] == "g7-usable-live-baseline")
        self.assertIn("obj/gate/usable_scorecard.json", baseline["task"])
        self.assertNotIn("usable_measurements.json", baseline["task"])
        makefile = MAKEFILE.read_text()
        self.assertIn("usable_scorecard.json", makefile)

    def test_plan_passes_scheduler_validation(self):
        self.assertTrue(SCHEDULER.is_file(), "scheduler consumer is missing")
        proc = run_scheduler("--validate")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("valid", proc.stdout.lower())

    def test_scheduler_rejects_dependency_reversal(self):
        cards = load_json(ROADMAP_CARDS)
        backlog = load_json(PRIORITY)
        priority = list(backlog["priority"])
        scale = priority.index("scale-rung-ten-million")
        subword = priority.index("subword-vocab-rung")
        self.assertLess(subword, scale)
        priority[subword], priority[scale] = priority[scale], priority[subword]
        backlog["priority"] = priority
        cards_path, priority_path = write_temp_plan(self, cards, backlog)
        proc = run_scheduler("--validate", "--cards", str(cards_path), "--priority", str(priority_path))
        self.assertNotEqual(proc.returncode, 0, "reversed dependency order was accepted")
        self.assertIn("dependency", (proc.stdout + proc.stderr).lower())

    def test_scheduler_rejects_skipped_pad(self):
        cards = load_json(ROADMAP_CARDS)
        backlog = load_json(PRIORITY)
        for card in cards:
            if card["pad"] == "L1":
                card["pad"] = "L0"
        cards_path, priority_path = write_temp_plan(self, cards, backlog)
        proc = run_scheduler("--validate", "--cards", str(cards_path), "--priority", str(priority_path))
        self.assertNotEqual(proc.returncode, 0, "skipped L1 pad was accepted")
        self.assertIn("L1", proc.stdout + proc.stderr)

    def test_scheduler_next_ready_consumer(self):
        proc = run_scheduler("--next")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "g7-usable-live-baseline")
        proc = run_scheduler("--next", "--done", "g7-usable-live-baseline")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "ckpt-config-capacity-lift")
        proc = run_scheduler("--next", "--done", "g7-usable-live-baseline,ckpt-config-capacity-lift")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "longctx-cuda-state-carry")

    def test_scheduler_validation_core_is_not_tautological(self):
        scheduler = load_scheduler()
        cards = load_json(ROADMAP_CARDS)
        backlog = load_json(PRIORITY)
        self.assertEqual(scheduler.validate_plan(cards, backlog), [])
        bad = json.loads(json.dumps(backlog))
        bad["priority"] = [cid for cid in bad["priority"] if cid != "longctx-cuda-state-carry"]
        errors = scheduler.validate_plan(cards, bad)
        self.assertTrue(any("missing" in e.lower() or "priority" in e.lower() for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
