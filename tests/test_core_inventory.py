import json
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "math" / "CORE_INVENTORY.md"
CARDS = ROOT / "research" / "math_cards_core.json"


def git_show(commit, path):
    result = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{commit}:{path}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


class CoreInventoryEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DOC.read_text()

    def verified_tree(self):
        match = re.search(r"verified against tree\s+`([0-9a-f]{40})`", self.text)
        self.assertIsNotNone(match, "CORE_INVENTORY.md must record the tree it was verified against")
        return match.group(1)

    def test_drop_speed_ratio_matches_quoted_measurements(self):
        self.assertNotIn("measured 257x", self.text)
        self.assertIn("25.6x", self.text)
        quoted = re.search(r"(\d+(?:\.\d+)?) ns vs (\d+(?:\.\d+)?) ns", self.text)
        self.assertIsNotNone(quoted)
        ratio = float(quoted.group(2)) / float(quoted.group(1))
        self.assertAlmostEqual(ratio, 25.6, delta=0.1)

    def test_live_citations_resolve_on_verified_tree(self):
        tree = self.verified_tree()

        match = re.search(r"loss-spike rollback at `src/wubu_model\.c:(\d+)-(\d+)`", self.text)
        self.assertIsNotNone(match)
        lines = git_show(tree, "src/wubu_model.c")
        segment = "\n".join(lines[int(match.group(1)) - 1 : int(match.group(2))])
        self.assertIn("spike_rollback_mult", segment)

        match = re.search(r"training loop \(`src/wubu_model\.c:(\d+)`\)", self.text)
        self.assertIsNotNone(match)
        line = lines[int(match.group(1)) - 1]
        self.assertIn("wubu_compute_hive_init", line)

        match = re.search(r"`wubu_generate_speculative` \(`src/wubu_model\.c:(\d+)`\)", self.text)
        self.assertIsNotNone(match)
        line = lines[int(match.group(1)) - 1]
        self.assertIn("wubu_generate_speculative", line)

        match = re.search(r"`--nemo-curate` CLI \(`src/wubu_main\.c:(\d+),(\d+)`\)", self.text)
        self.assertIsNotNone(match)
        main_lines = git_show(tree, "src/wubu_main.c")
        self.assertIn("--nemo-curate", main_lines[int(match.group(1)) - 1])
        self.assertIn("--nemo-curate", main_lines[int(match.group(2)) - 1])

    def test_sha256_row_records_existing_shared_helper(self):
        self.assertNotIn("No shared C11 SHA-256 in the model path", self.text)
        self.assertIn("wubu_os_resume_sha256", self.text)
        self.assertIn("src/wubu_os_resume.c:175", self.text)

    def test_cards_decline_gate_citation_matches_doc(self):
        doc_match = re.search(r"loss-spike rollback at `src/wubu_model\.c:(\d+-\d+)`", self.text)
        self.assertIsNotNone(doc_match)
        cards = json.loads(CARDS.read_text())
        card = next(c for c in cards if c["id"] == "core-decline-gate-loss")
        self.assertIn(f"src/wubu_model.c:{doc_match.group(1)}", card["task"])


if __name__ == "__main__":
    unittest.main()
