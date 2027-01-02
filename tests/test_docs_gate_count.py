#!/usr/bin/env python3
"""README regression-gate count must match the header-gate manifest."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class DocsGateCountTests(unittest.TestCase):
    def test_readme_gate_count_matches_manifest(self) -> None:
        script = (REPO_ROOT / "scripts" / "check_all_headers.sh").read_text(encoding="utf-8")
        match = re.search(r'"regression_gates":\s*\[(.*?)\]', script, re.S)
        self.assertIsNotNone(match)
        gates = re.findall(r'"([A-Za-z0-9]+)"', match.group(1))
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        claims = re.findall(r"\*\*(\d+) passing gates\*\*", readme)
        self.assertTrue(claims, "README must state the passing gate count")
        for claim in claims:
            self.assertEqual(int(claim), len(gates))


if __name__ == "__main__":
    unittest.main(verbosity=2)
