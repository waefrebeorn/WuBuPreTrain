"""Regression gate for docs/math/SIGNAL_INVENTORY.md and research/math_cards_signal.json.

Checks that live file:line citations resolve to real lines containing the named
construct, that statuses/counts match the tables, and that every signal card
carries a CUDA implementation requirement and a matched-token GPU A/B.
"""

import json
import re
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "math" / "SIGNAL_INVENTORY.md"
CARDS = ROOT / "research" / "math_cards_signal.json"

STATUS_RE = re.compile(r"\*\*(WIRED|PARTIAL|PRESENT-UNWIRED|MISSING)\*\*")
LIVE_REF_RE = re.compile(r"`((?:src|include)/[A-Za-z0-9_./-]+):(\d+)(?:-(\d+))?`")
SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")


def table_rows(text):
    rows = []
    section = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].split(".", 1)[0].strip()
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 5 or set(cells[0]) <= set("-: "):
            continue
        if cells[0].startswith("Construct") or cells[0].startswith("Function"):
            continue
        status_match = STATUS_RE.search(cells[3])
        rows.append({
            "section": section,
            "construct": cells[0],
            "source": cells[1],
            "live": cells[2],
            "status": status_match.group(1) if status_match else cells[3],
        })
    return rows


class SignalInventoryContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DOC.read_text()
        cls.rows = table_rows(cls.text)

    def test_live_cells_cite_file_line_numbers(self):
        for row in self.rows:
            live = row["live"]
            if live.startswith("n/a") or live.startswith("none"):
                continue
            if "src/" in live or "include/" in live:
                self.assertTrue(
                    LIVE_REF_RE.search(live),
                    "live cell lacks file:line: %s" % row["construct"],
                )

    def test_live_citations_resolve_inside_files(self):
        for row in self.rows:
            windows = []
            for match in LIVE_REF_RE.finditer(row["live"]):
                path, start, end = match.group(1), int(match.group(2)), match.group(3)
                target = ROOT / path
                self.assertTrue(target.is_file(), "missing live file %s" % path)
                lines = target.read_text(errors="replace").splitlines()
                stop = int(end) if end else start
                self.assertLessEqual(start, len(lines), "%s:%d out of range" % (path, start))
                self.assertLessEqual(stop, len(lines), "%s:%d out of range" % (path, stop))
                windows.append((path, start, stop, "\n".join(lines[start - 1:stop])))
            for symbol in SYMBOL_RE.findall(row["live"]):
                if symbol in ("src", "include") or "/" in symbol:
                    continue
                self.assertTrue(
                    any(symbol in window for _, _, _, window in windows),
                    "%s does not appear in any cited range of the live cell: %s"
                    % (symbol, row["construct"]),
                )

    def test_hann_window_cites_the_hann_helper(self):
        rows = [r for r in self.rows if "Hann window" in r["construct"]]
        self.assertEqual(len(rows), 1)
        match = LIVE_REF_RE.search(rows[0]["live"])
        self.assertIsNotNone(match, rows[0]["live"])
        lines = (ROOT / match.group(1)).read_text().splitlines()
        line = lines[int(match.group(2)) - 1]
        self.assertIn("zephyr_hann", line)

    def test_poincare_gqa_cites_ball_attention_not_a_head_loop(self):
        rows = [r for r in self.rows if r["construct"].startswith("Poincare GQA:")]
        self.assertEqual(len(rows), 1)
        live = rows[0]["live"]
        self.assertIn("wubu_ball_attn_forward", live)
        self.assertNotIn("wubu_model.c:6361", live)

    def test_defined_but_uncalled_cost_is_present_unwired(self):
        rows = [r for r in self.rows if "wubu_register_stacking_cost" in r["construct"]]
        if not rows:
            rows = [r for r in self.rows if "16-cell slot census" in r["construct"]]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "PRESENT-UNWIRED")
        src_text = "\n".join(
            p.read_text(errors="replace")
            for p in (ROOT / "src").glob("*.c")
        )
        self.assertEqual(
            len(re.findall(r"\bwubu_register_stacking_cost\s*\(", src_text)),
            1,
            "wubu_register_stacking_cost gained a live caller; status must be re-audited",
        )

    def test_nested_kball_status_is_honest(self):
        rows = [r for r in self.rows if "nested Poincare balls" in r["construct"]]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "WIRED")
        self.assertIn("wubu_ball_ssm_nested_forward", rows[0]["live"])
        backward = [r for r in self.rows if "Nested SSM analytic backward" in r["construct"]]
        self.assertEqual(len(backward), 1)
        self.assertEqual(backward[0]["status"], "WIRED")
        self.assertIn("wubu_ball_ssm_nested_backward_full", backward[0]["live"])
        for row, symbol in (
            (rows[0], "wubu_ball_ssm_nested_forward"),
            (backward[0], "wubu_ball_ssm_nested_backward_full"),
        ):
            match = re.search(
                r"live call at\s*`((?:src|include)/[A-Za-z0-9_./-]+):(\d+)`",
                row["live"],
            )
            self.assertIsNotNone(match, row["live"])
            lines = (ROOT / match.group(1)).read_text(errors="replace").splitlines()
            line_no = int(match.group(2))
            self.assertLessEqual(line_no, len(lines), "%s:%d out of range" % (match.group(1), line_no))
            self.assertIn(symbol, lines[line_no - 1])

    def test_live_call_refs_point_at_named_symbol(self):
        patterns = (
            r"(?:live call at|called at|serialize at|primitives at)\s*"
            r"`((?:src|include)/[A-Za-z0-9_./-]+):(\d+)`"
        )
        for row in self.rows:
            live = row["live"]
            symbols = re.findall(r"`((?:wubu|fast)_[A-Za-z0-9_]+)`", live)
            for match in re.finditer(patterns, live):
                path, line_no = match.group(1), int(match.group(2))
                lines = (ROOT / path).read_text(errors="replace").splitlines()
                self.assertLessEqual(line_no, len(lines), "%s:%d out of range" % (path, line_no))
                window = lines[line_no - 1]
                self.assertTrue(
                    any(symbol in window for symbol in symbols),
                    "%s:%d does not contain a named live symbol (%s): %s"
                    % (path, line_no, ",".join(symbols), row["construct"]),
                )

    def test_summary_counts_match_tables(self):
        counts = Counter(r["status"] for r in self.rows)
        sections = Counter(r["section"] for r in self.rows)
        self.assertEqual(sections.get("B", 0), 23)
        self.assertEqual(sections.get("E", 0), 14)
        self.assertEqual(counts.get("PRESENT-UNWIRED", 0), 45)
        self.assertEqual(sum(sections.values()), 75)
        summary = re.search(r"Table row counts:([^\n]+)", self.text)
        self.assertIsNotNone(summary, "missing table row counts summary")
        text = summary.group(1)
        self.assertIn("audio 23", text)
        self.assertIn("nesting 14", text)
        self.assertIn("PRESENT-UNWIRED 45", text)

    def test_no_duplicated_non_claims_paragraph(self):
        non_claims = self.text.split("## Non-claims", 1)[1]
        normalized = " ".join(non_claims.split())
        self.assertEqual(normalized.count("No BPC, speed or capacity delta is claimed here."), 1)

    def test_every_card_requires_cuda_and_matched_gpu_ab(self):
        cards = json.loads(CARDS.read_text())
        self.assertGreaterEqual(len(cards), 10)
        for card in cards:
            task = card["task"].lower()
            valid = (
                set(card) == {"id", "goal", "title", "task"}
                and re.fullmatch(r"^[a-z0-9]+(?:-[a-z0-9]+)*$", card["id"])
                and re.fullmatch(r"^G[1-7]$", card["goal"])
            )
            self.assertTrue(valid, card.get("id"))
            for required in (
                "cuda",
                "gpu a/b",
                "matched",
                "held-out",
                "bpc",
                "per-domain",
                "win threshold",
                "scripts/wubu_efficiency_pareto.py",
            ):
                self.assertIn(required, task, "%s missing %r" % (card["id"], required))
            self.assertRegex(card["task"], r"[<>]=?\s*[-+]?\d")

    def test_duplicate_paragraphs_absent(self):
        paragraphs = [p.strip() for p in self.text.split("\n\n") if p.strip()]
        self.assertEqual(len(paragraphs), len(set(paragraphs)))


if __name__ == "__main__":
    unittest.main()
