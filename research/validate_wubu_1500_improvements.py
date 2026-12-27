#!/usr/bin/env python3
"""Validate the Phase 10 WuBu 1,500-improvement research catalog."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "research" / "WUBU_1500_IMPROVEMENTS.jsonl"
MD_PATH = ROOT / "research" / "WUBU_1500_IMPROVEMENTS.md"
README_PATH = ROOT / "README.md"

REQUIRED_FIELDS = {
    "id",
    "pillar",
    "title",
    "mechanism",
    "target_files",
    "metric_gate",
    "priority",
    "source",
}
PRIORITIES = {"P0", "P1", "P2"}
SOURCE_RE = re.compile(r"^https?://[^\s]+$")
SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+-]{16,}"),
]


def load_entries() -> list[dict]:
    entries = []
    with JSON_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise AssertionError(f"Blank line at JSONL line {line_number}")
            entries.append(json.loads(line))
    return entries


def is_empty(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list):
        return not value or any(is_empty(item) for item in value)
    return False


def main() -> None:
    entries = load_entries()
    assert len(entries) == 1500, f"Expected 1500 entries, found {len(entries)}"

    expected_ids = [f"WUBU-{number:04d}" for number in range(1, 1501)]
    actual_ids = [entry["id"] for entry in entries]
    assert actual_ids == expected_ids, "IDs must be unique and ordered WUBU-0001 through WUBU-1500"
    assert len(set(actual_ids)) == 1500, "Duplicate IDs found"

    titles = [entry["title"] for entry in entries]
    duplicate_titles = [title for title, count in Counter(titles).items() if count > 1]
    assert not duplicate_titles, f"Duplicate titles found: {duplicate_titles[:5]}"

    pillar_counts = Counter(entry["pillar"] for entry in entries)
    assert set(pillar_counts) == set(range(1, 16)), "Pillar IDs must be exactly 1 through 15"
    for pillar in range(1, 16):
        assert pillar_counts[pillar] == 100, f"Pillar {pillar} has {pillar_counts[pillar]} entries, expected 100"

    priority_counts = Counter(entry["priority"] for entry in entries)
    assert set(priority_counts) <= PRIORITIES, f"Invalid priorities: {set(priority_counts) - PRIORITIES}"
    assert priority_counts["P0"] == 50, f"Expected 50 P0 entries, found {priority_counts['P0']}"

    for entry in entries:
        assert set(entry) == REQUIRED_FIELDS, f"{entry.get('id')}: fields mismatch: {set(entry)}"
        for field in REQUIRED_FIELDS:
            assert not is_empty(entry[field]), f"{entry['id']}: empty field {field}"
        assert isinstance(entry["target_files"], list), f"{entry['id']}: target_files must be a list"
        assert all(isinstance(path, str) and path.strip() for path in entry["target_files"]), (
            f"{entry['id']}: every target path must be a non-empty string"
        )
        assert entry["priority"] in PRIORITIES, f"{entry['id']}: invalid priority {entry['priority']}"
        assert entry["source"] == "internal_code_audit" or SOURCE_RE.match(entry["source"]), (
            f"{entry['id']}: invalid source {entry['source']}"
        )
        assert any(marker in entry["metric_gate"] for marker in ("<=", ">=", "==", "true", "false")), (
            f"{entry['id']}: metric gate lacks an explicit assertion"
        )

    md_text = MD_PATH.read_text(encoding="utf-8")
    missing_ids = [entry_id for entry_id in expected_ids if entry_id not in md_text]
    assert not missing_ids, f"Markdown index is missing IDs: {missing_ids[:5]}"
    assert "## Executive Summary" in md_text, "Markdown is missing the executive summary"
    assert "## Top 50 P0 Action List" in md_text, "Markdown is missing the Top-50 P0 action list"
    assert "## Pillar Breakdown" in md_text, "Markdown is missing the pillar breakdown"
    assert "## Full Improvement Index" in md_text, "Markdown is missing the full index"
    for entry in entries:
        if entry["priority"] == "P0":
            top_section = md_text.split("## Pillar Breakdown", 1)[0]
            assert entry["id"] in top_section, f"P0 entry {entry['id']} missing from Top-50 section"

    readme_text = README_PATH.read_text(encoding="utf-8")
    assert "research/WUBU_1500_IMPROVEMENTS.md" in readme_text, "README is missing the catalog link"

    for path in (JSON_PATH, MD_PATH):
        text = path.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS:
            match = pattern.search(text)
            assert match is None, f"Possible secret pattern in {path.relative_to(ROOT)}: {match.group(0)[:24]}"

    print("VALIDATION PASSED")
    print(f"entries={len(entries)} unique_ids={len(set(actual_ids))} unique_titles={len(set(titles))}")
    print(f"pillars={len(pillar_counts)} per_pillar={sorted(set(pillar_counts.values()))}")
    print(f"priorities={dict(sorted(priority_counts.items()))}")
    print(f"markdown_ids_found={len(expected_ids)} secret_patterns=0")


if __name__ == "__main__":
    main()
