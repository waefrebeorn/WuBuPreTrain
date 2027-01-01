import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs" / "math" / "THEORY_INVENTORY.md"
CARDS = ROOT / "research" / "math_cards_theory.json"
BASE_COMMIT = "ea7cc84"
STATUSES = ("WIRED", "PARTIAL", "PRESENT-UNWIRED", "MISSING")


def table_counts(text):
    counts = {status: 0 for status in STATUSES}
    for line in text.splitlines():
        if not re.match(r"^\| \d+ \|", line):
            continue
        match = re.search(r"\*\*(WIRED|PARTIAL|PRESENT-UNWIRED|MISSING)\*\*", line)
        if match:
            counts[match.group(1)] += 1
    return counts


def git_show(rev, path):
    result = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{rev}:{path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def row(text, number):
    for line in text.splitlines():
        if line.startswith(f"| {number} |"):
            return line
    raise AssertionError(f"row {number} not found")


class TheoryInventoryTest(unittest.TestCase):
    def test_summary_counts_match_inventory_table(self):
        text = INVENTORY.read_text()
        table = table_counts(text)
        summary = {
            match.group(1): int(match.group(2))
            for match in re.finditer(
                r"^- \*\*(WIRED|PARTIAL|PRESENT-UNWIRED|MISSING)\*\*: (\d+)",
                text,
                re.MULTILINE,
            )
        }
        self.assertEqual(summary, table)
        self.assertEqual(table, {
            "WIRED": 9,
            "PARTIAL": 14,
            "PRESENT-UNWIRED": 11,
            "MISSING": 26,
        })

    def test_conformal_clip_row_cites_live_call(self):
        self.assertIn("src/wubu_model.c:10111", row(INVENTORY.read_text(), 53))

    def test_confidence_loss_row_cites_confidence_term(self):
        line = row(INVENTORY.read_text(), 2)
        self.assertIn("6146-6214", line)
        self.assertIn("3268-3325", line)
        self.assertNotIn("8308", line)

    def test_code_citations_are_base_commit_relative(self):
        text = INVENTORY.read_text()
        self.assertIn(f"base-commit-relative to `{BASE_COMMIT}`", text)

    def test_base_commit_citations_point_at_expected_code(self):
        source = git_show(BASE_COMMIT, "src/wubu_model.c")
        if source is None:
            self.skipTest(f"{BASE_COMMIT} is not available in this checkout")
        lines = source.splitlines()
        self.assertIn("wubu_hclip_tangent", lines[10110])
        confidence = "\n".join(lines[6145:6214])
        self.assertIn("conf_reg_loss", confidence)
        self.assertNotIn("emb_norm_on", confidence)
        geodesic = "\n".join(lines[3267:3325])
        self.assertIn("wubu_geo", geodesic)

    def test_boundary_control_is_capacity_matched(self):
        cards = json.loads(CARDS.read_text())
        card = next(card for card in cards if card["id"] == "nest-boundary-relative")
        task = card["task"].lower()
        self.assertIn("matched-capacity control", task)
        self.assertIn("dummy", task)
        self.assertIn("unused", task)
        self.assertNotIn("boundary count k=0", task)


if __name__ == "__main__":
    unittest.main()
