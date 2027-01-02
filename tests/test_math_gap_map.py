import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NN_DOC = ROOT / "docs" / "math" / "NN_INVENTORY.md"
NN_CARDS = ROOT / "research" / "math_cards_nn.json"
WUBUMATH = Path("/workspace/wubu-sources/WuBuMath")

TOKEN_RE = re.compile(r"`([^`]+)`")
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
LIVE_REF_RE = re.compile(r"^((?:src|include)/[A-Za-z0-9_./-]+):(\d+)(?:-(\d+))?$")
SOURCE_REF_RE = re.compile(
    r"^(src/(?:nn|train|model|jax|entropy|io)/[A-Za-z0-9_./-]+):((?:\d+)(?:,\d+)*)$"
)
REQUIRED_CARD_PHRASES = (
    "gpu",
    "matched",
    "held-out",
    "bpc",
    "win threshold",
    "per-domain",
    "scripts/wubu_efficiency_pareto.py",
)


def split_row(line):
    body = line.strip()[1:-1]
    cells = []
    current = []
    index = 0
    in_code = False
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            current.append(body[index:index + 2])
            index += 2
            continue
        if char == "`":
            in_code = not in_code
        if char == "|" and not in_code:
            cells.append("".join(current).strip())
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    cells.append("".join(current).strip())
    return cells


def nn_table_rows():
    """Return (header_rows, separator_rows, data_rows) for NN_INVENTORY.md."""
    headers = 0
    separators = 0
    data = []
    for number, line in enumerate(NN_DOC.read_text().splitlines(), 1):
        if not line.startswith("|"):
            continue
        cells = split_row(line)
        if set("".join(cells)) <= set("-: "):
            separators += 1
            continue
        if cells[0].startswith("Function") or cells[0].startswith("Source"):
            headers += 1
            continue
        data.append((number, cells))
    return headers, separators, data


def live_citation_failures():
    _, _, rows = nn_table_rows()
    failures = []
    for number, cells in rows:
        if len(cells) != 5:
            continue
        live = cells[2]
        last_ident = None
        for match in TOKEN_RE.finditer(live):
            token = match.group(1)
            if IDENT_RE.match(token):
                last_ident = token
                continue
            ref = LIVE_REF_RE.match(token)
            if not ref:
                continue
            path, start, end = ref.group(1), int(ref.group(2)), ref.group(3)
            end = int(end) if end else start
            if last_ident is None:
                failures.append(f"line {number}: unattributed citation {token}")
                continue
            source = ROOT / path
            if not source.is_file():
                failures.append(f"line {number}: missing file {path}")
                continue
            lines = source.read_text(errors="ignore").splitlines()
            if end > len(lines):
                failures.append(
                    f"line {number}: `{last_ident}` cites {path}:{end} past EOF ({len(lines)})"
                )
                continue
            window = "\n".join(lines[start - 1:end])
            if last_ident not in window:
                failures.append(
                    f"line {number}: `{last_ident}` not found at {path}:{token.rsplit(':', 1)[1]}"
                )
    return failures



INVENTORY_CITE_RE = re.compile(
    r"`((?:src|include)/[A-Za-z0-9_./-]+):(\d+)(?:-(\d+))?`"
)
INVENTORY_TOKEN_RE = re.compile(r"`([^`]+)`")
INVENTORY_IDENT_RE = re.compile(r"^(?:--[a-z0-9-]+|[A-Za-z_][A-Za-z0-9_]*)$")
STATUS_LABELS = ("WIRED", "WIRED-DEFAULT-OFF", "PARTIAL", "PRESENT-UNWIRED", "MISSING")
EXPECTED_INVENTORY_ROWS = 33
EXPECTED_CARD_IDS = (
    "product-head-split-ab",
    "riemannian-readout-adam",
    "geodesic-shared-decoding",
    "hyperbolic-rmsnorm-rope",
    "lorentz-readout-branch",
    "layer-parallel-transport",
    "curvature-token-router",
    "curvature-moe",
    "hyperbolic-mlr-head",
    "busemann-klein-head",
    "quaternion-shell-transition",
)
PROTOCOL_INPUT = "research/protocol/wubu_val.txt"


def inventory_rows():
    """Return [(line_number, cells)] for the ## Inventory table only."""
    lines = (ROOT / "docs" / "MATH_GAP_MAP.md").read_text().splitlines()
    inside = False
    rows = []
    for number, line in enumerate(lines, 1):
        if line.startswith("## "):
            inside = line.strip() == "## Inventory"
            continue
        if not inside or not line.startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) != 4:
            continue
        if cells[0] == "Construct" or set("".join(cells)) <= set("-: "):
            continue
        rows.append((number, cells))
    return rows


def status_label(cell):
    match = re.match(r"^\*\*([A-Z-]+)(?: \(.*\))?\*\*$", cell.strip())
    return match.group(1) if match else None


def inventory_citation_failures():
    failures = []
    for number, cells in inventory_rows():
        live = cells[3]
        for match in INVENTORY_CITE_RE.finditer(live):
            path = match.group(1)
            start = int(match.group(2))
            end = int(match.group(3)) if match.group(3) else start
            before = live[: match.start()]
            idents = [
                token
                for token in INVENTORY_TOKEN_RE.findall(before)
                if INVENTORY_IDENT_RE.match(token)
            ]
            if not idents:
                failures.append(
                    f"line {number}: unattributed citation {match.group(0)}"
                )
                continue
            anchor = idents[-1]
            source = ROOT / path
            if not source.is_file():
                failures.append(f"line {number}: missing file {path}")
                continue
            lines = source.read_text(errors="ignore").splitlines()
            if end > len(lines):
                failures.append(
                    f"line {number}: citation {path}:{start}-{end} past EOF ({len(lines)})"
                )
                continue
            window = "\n".join(lines[start - 1:end])
            if not window.strip():
                failures.append(f"line {number}: citation {path}:{start}-{end} is blank")
                continue
            if anchor not in window:
                failures.append(
                    f"line {number}: `{anchor}` not found at {path}:{start}-{end}"
                )
    return failures


def cli_flag_failures():
    failures = []
    for number, cells in inventory_rows():
        row = " | ".join(cells)
        flags = [t for t in INVENTORY_TOKEN_RE.findall(row) if t.startswith("--")]
        if not flags:
            continue
        windows = []
        for match in INVENTORY_CITE_RE.finditer(cells[3]):
            if not match.group(1).endswith("src/wubu_main.c"):
                continue
            source = ROOT / match.group(1)
            if not source.is_file():
                continue
            start = int(match.group(2))
            end = int(match.group(3)) if match.group(3) else start
            lines = source.read_text(errors="ignore").splitlines()
            windows.append("\n".join(lines[start - 1:end]))
        if not windows:
            continue
        joined = "\n".join(windows)
        for flag in flags:
            if flag not in joined:
                failures.append(
                    f"line {number}: flag {flag} not in cited wubu_main.c window"
                )
    return failures


class MathGapMapContractTest(unittest.TestCase):
    def test_inventory_statuses_match_legend_and_are_not_duplicated(self):
        text = (ROOT / "docs" / "MATH_GAP_MAP.md").read_text()
        for status in ("WIRED", "PARTIAL", "PRESENT-UNWIRED", "MISSING"):
            self.assertIn(status, text)
        self.assertIn("## Inventory", text)
        self.assertIn("## Ranked experiments", text)
        self.assertIn("No BPC delta is claimed here", text)
        self.assertTrue(text.endswith("\n"), "MATH_GAP_MAP.md needs a trailing newline")
        rows = inventory_rows()
        self.assertEqual(len(rows), EXPECTED_INVENTORY_ROWS)
        names = [cells[0] for _, cells in rows]
        self.assertEqual(len(names), len(set(names)), "duplicate inventory rows")
        statuses = [status_label(cells[2]) for _, cells in rows]
        self.assertNotIn(None, statuses)
        for status in statuses:
            self.assertIn(status, STATUS_LABELS)
        self.assertNotIn("MISSING", statuses)  # all constructs have an implementation
        self.assertTrue(
            {"WIRED", "PARTIAL", "PRESENT-UNWIRED"}.issubset(set(statuses))
        )

    def test_inventory_citations_resolve_to_their_named_symbol(self):
        failures = inventory_citation_failures()
        self.assertEqual(failures, [], "\n".join(failures))
        self.assertTrue(inventory_rows())

    def test_cli_flags_are_parsed_in_the_cited_cli_window(self):
        failures = cli_flag_failures()
        self.assertEqual(failures, [], "\n".join(failures))

    def test_cards_are_concrete_matched_gpu_ab_tasks(self):
        cards = json.loads((ROOT / "research" / "math_cards.json").read_text())
        self.assertEqual(len(cards), len(EXPECTED_CARD_IDS))
        self.assertEqual(
            {card["id"] for card in cards}, set(EXPECTED_CARD_IDS)
        )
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
            self.assertIn(PROTOCOL_INPUT, task)
            self.assertTrue((ROOT / PROTOCOL_INPUT).is_file())

    def test_protocol_fixture_is_tracked_and_matches_manifest(self):
        fixture = ROOT / PROTOCOL_INPUT
        manifest = json.loads(
            (ROOT / "research" / "protocol" / "wubu_val.manifest.json").read_text()
        )
        data = fixture.read_bytes()
        self.assertEqual(manifest["path"], PROTOCOL_INPUT)
        self.assertEqual(manifest["bytes"], len(data))
        self.assertEqual(manifest["sha256"], hashlib.sha256(data).hexdigest())
        for source in manifest["derived_from"]:
            self.assertTrue((ROOT / source).is_file(), source)
        try:
            tracked = subprocess.run(
                ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", PROTOCOL_INPUT],
                capture_output=True,
                text=True,
            )
        except OSError:
            tracked = None
        if tracked is not None:
            self.assertEqual(tracked.returncode, 0, "protocol fixture must be tracked")

    def test_census_counts_match_the_source_census_script(self):
        census_doc = (ROOT / "docs" / "math" / "SOURCE_CENSUS.md").read_text()
        for needle in ("279", "148", "191", "14", "6", "74"):
            self.assertIn(needle, census_doc)
        sources = Path("/workspace/wubu-sources")
        if not sources.is_dir():
            self.skipTest("owner source tree not present")
        out = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "wubu_sources_census.py"),
                "--root",
                str(sources),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(out.stdout)
        expected = {
            "wubumath_headers": 279,
            "wubumath_src_math_files": 148,
            "wubumath_src_tests_files": 191,
            "wubumath_lean_files": 14,
            "wubumath_lean_wubuproofs_files": 8,
            "wubumath_docs_files": 74,
            "nesting_gift_lean_files": 6,
        }
        for key, value in expected.items():
            self.assertEqual(data.get(key), value, key)


class NnInventoryContractTest(unittest.TestCase):
    def test_row_counts_match_declared_totals(self):
        headers, separators, data = nn_table_rows()
        self.assertEqual(headers, 5)
        self.assertEqual(separators, 5)
        self.assertEqual(len(data), 94)
        text = NN_DOC.read_text()
        self.assertIn("94 data rows total", text)
        self.assertIn("5 header rows and 5 separator rows", text)

    def test_every_live_citation_resolves_to_its_named_symbol(self):
        failures = live_citation_failures()
        self.assertEqual(failures, [], "\n".join(failures))

    def test_moe_route_row_does_not_cite_unrelated_curv_router(self):
        text = NN_DOC.read_text()
        self.assertNotIn("wubu_curv_router.c:195", text)
        _, _, rows = nn_table_rows()
        rows_moe = [cells for _, cells in rows if "wubu_moe_route" in cells[0]]
        self.assertEqual(len(rows_moe), 1)
        self.assertNotIn("wubu_curv_router", rows_moe[0][2])
        self.assertIn("wubu_ball_moe_forward", rows_moe[0][2])

    def test_source_citations_resolve_in_wubumath_tree(self):
        if not WUBUMATH.is_dir():
            self.skipTest("WuBuMath sources not present")
        failures = []
        _, _, rows = nn_table_rows()
        for number, cells in rows:
            if len(cells) != 5:
                continue
            for match in TOKEN_RE.finditer(cells[1]):
                ref = SOURCE_REF_RE.match(match.group(1))
                if not ref:
                    continue
                path, numbers = ref.group(1), ref.group(2)
                source = WUBUMATH / path
                if not source.is_file():
                    failures.append(f"line {number}: missing WuBuMath file {path}")
                    continue
                lines = source.read_text(errors="ignore").splitlines()
                for value in numbers.split(","):
                    line_no = int(value)
                    if line_no > len(lines):
                        failures.append(
                            f"line {number}: {path}:{line_no} past EOF ({len(lines)})"
                        )
                    elif not lines[line_no - 1].strip():
                        failures.append(f"line {number}: {path}:{line_no} is blank")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_nn_cards_schema_and_unique_ids(self):
        cards = json.loads(NN_CARDS.read_text())
        self.assertGreaterEqual(len(cards), 10)
        seen = set()
        for card in cards:
            self.assertEqual(set(card), {"id", "goal", "title", "task"})
            self.assertRegex(card["id"], r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
            self.assertRegex(card["goal"], r"^G[1-7]$")
            self.assertNotIn(card["id"], seen)
            seen.add(card["id"])
            lowered = card["task"].lower()
            for required in REQUIRED_CARD_PHRASES:
                self.assertIn(required, lowered, f"{card['id']} missing {required!r}")
            if card["goal"] == "G1":
                self.assertRegex(card["task"], r"[<>]=?\s*[-+]?\d")
        self.assertEqual(len(seen), len(cards))


if __name__ == "__main__":
    unittest.main()
