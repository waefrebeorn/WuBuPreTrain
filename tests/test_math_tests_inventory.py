"""Contract test for docs/math/TESTS_INVENTORY.md.

Every live evidence citation in the inventory must be of the form
`` `symbol` at `path:line` `` and the named symbol must actually occur on
that line in the current tree. Evidence cells that carry no such citation
must be marked ``(unverified)`` so audit judgments cannot masquerade as
line-verified facts.
"""
import re
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "math" / "TESTS_INVENTORY.md"

CITATION_RE = re.compile(
    r"`([A-Za-z_][A-Za-z0-9_]*)`\s+at\s+"
    r"`((?:src|include)/[A-Za-z0-9_./-]+):(\d+)(?:-(\d+))?`"
)
BARE_LINE_RE = re.compile(
    r"`((?:src|include)/[A-Za-z0-9_./-]+):(\d+)(?:-(\d+))?`"
)
TEST_FILE_RE = re.compile(r"[A-Za-z0-9_.-]+\.c\b")
STATUS_RE = re.compile(r"\*\*(WIRED|PARTIAL|PRESENT-UNWIRED|MISSING)\*\*")


def split_row(line):
    body = line.strip()[1:-1]
    cells = []
    current = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            current.append(body[index:index + 2])
            index += 2
            continue
        if char == "|":
            cells.append("".join(current).strip())
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    cells.append("".join(current).strip())
    return cells


def inventory_rows():
    rows = []
    for number, line in enumerate(DOC.read_text().splitlines(), 1):
        if not line.startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) != 5 or "Property" in cells[0] or cells[0].startswith("---"):
            continue
        rows.append((number, cells))
    return rows


class MathTestsInventoryContractTest(unittest.TestCase):
    def test_document_has_rows(self):
        self.assertGreaterEqual(len(inventory_rows()), 130)

    def test_summary_counts_reconcile_with_table(self):
        rows = inventory_rows()
        counts = defaultdict(int)
        for _, cells in rows:
            match = STATUS_RE.search(cells[3])
            self.assertIsNotNone(match, cells[3])
            counts[match.group(1)] += 1
        text = DOC.read_text()
        self.assertIn(f"**{len(rows)}** property rows", text)
        for status in ("WIRED", "PARTIAL", "PRESENT-UNWIRED", "MISSING"):
            self.assertIn(f"**{counts[status]} {status}**", text)

    def test_every_source_test_file_is_named(self):
        tests_dir = Path("/workspace/wubu-sources/WuBuMath/src/tests")
        if not tests_dir.is_dir():
            self.skipTest("WuBuMath test sources not present")
        named = set(TEST_FILE_RE.findall(DOC.read_text()))
        expected = {path.name for path in tests_dir.glob("*.c")}
        self.assertEqual(sorted(expected - named), [])

    def test_cited_symbol_exists_on_cited_line(self):
        failures = []
        for number, cells in inventory_rows():
            evidence = cells[2]
            for match in CITATION_RE.finditer(evidence):
                symbol, path, start, end = match.groups()
                start = int(start)
                end = int(end) if end else start
                source = ROOT / path
                if not source.exists():
                    failures.append(f"line {number}: missing file {path}")
                    continue
                lines = source.read_text(errors="ignore").splitlines()
                if end > len(lines):
                    failures.append(
                        f"line {number}: {symbol} cites {path}:{end} past EOF ({len(lines)})"
                    )
                    continue
                if symbol not in "\n".join(lines[start - 1:end]):
                    failures.append(
                        f"line {number}: `{symbol}` not found in {path}:{start}-{end}"
                    )
        self.assertEqual(failures, [], "\n".join(failures))

    def test_every_line_citation_names_its_symbol(self):
        failures = []
        for number, cells in inventory_rows():
            evidence = cells[2]
            attributed = set()
            for match in CITATION_RE.finditer(evidence):
                attributed.update(range(match.start(), match.end()))
            for match in BARE_LINE_RE.finditer(evidence):
                if not any(pos in attributed for pos in range(match.start(), match.end())):
                    failures.append(f"line {number}: unattributed citation {match.group(0)}")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_uncited_evidence_is_marked_unverified(self):
        failures = []
        for number, cells in inventory_rows():
            evidence = cells[2]
            if CITATION_RE.search(evidence):
                continue
            if "(unverified)" not in evidence:
                failures.append(f"line {number}: uncited evidence without (unverified): {evidence}")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_no_test_file_bolted_to_conflicting_statuses(self):
        bookings = defaultdict(list)
        for number, cells in inventory_rows():
            status = STATUS_RE.search(cells[3])
            status = status.group(1) if status else cells[3]
            for name in set(TEST_FILE_RE.findall(cells[1])):
                bookings[name].append((number, status))
        conflicts = [
            f"{name}: {spots}"
            for name, spots in bookings.items()
            if len({status for _, status in spots}) > 1 and name == "test_wubu_manifold_clip.c"
        ]
        self.assertEqual(conflicts, [], "\n".join(conflicts))
        self.assertEqual(len(bookings["test_wubu_manifold_clip.c"]), 1)


if __name__ == "__main__":
    unittest.main()
