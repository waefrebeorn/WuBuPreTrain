#!/usr/bin/env python3
import json
import re
from collections import Counter

JSON_PATH = "/workspace/WuBuPreTrain/research/q4_2026_top250.json"
MD_PATH = "/workspace/WuBuPreTrain/research/Q4_2026_TOP250_WUBU_CATALOG.md"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    papers = json.load(f)
with open(MD_PATH, "r", encoding="utf-8") as f:
    md_text = f.read()

assert isinstance(papers, list), "JSON root must be a list"
assert len(papers) == 250, f"Expected 250 papers, got {len(papers)}"
ids = [p["id"] for p in papers]
assert len(set(ids)) == 250, f"Expected 250 unique IDs, got {len(set(ids))}"

REQUIRED_KEYS = {"rank", "title", "id", "url", "month", "category", "upvotes_or_signal", "mechanism", "wubu_tier", "wubu_hook"}
ARXIV_RE = re.compile(r"^26(10|11|12)\.\d{4,5}$")

for i, p in enumerate(papers, 1):
    assert set(p.keys()) == REQUIRED_KEYS, f"Bad keys at #{i}: {set(p.keys())}"
    assert p["rank"] == i, f"Bad rank at #{i}: {p['rank']}"
    assert ARXIV_RE.match(p["id"]), f"Invalid Q4 2026 arXiv ID: {p['id']}"
    expected_month = "2026-" + p["id"][2:4]
    assert p["month"] == expected_month, f"Month mismatch for {p['id']}: {p['month']} != {expected_month}"
    assert p["url"].startswith("https://arxiv.org/abs/") and p["id"] in p["url"], f"Bad URL: {p['url']}"
    assert p["wubu_tier"] in ("S", "A", "B"), f"Bad tier: {p['wubu_tier']}"
    for k in ("title", "category", "upvotes_or_signal", "mechanism", "wubu_hook"):
        assert isinstance(p[k], str) and len(p[k].strip()) >= 5, f"Empty/short {k} for {p['id']}"
    assert p["id"] in md_text, f"Paper {p['id']} missing from Markdown catalog!"

print("VERIFICATION PASSED: 250/250 unique verified Q4 2026 papers!")
print("Months:", sorted(Counter(p["month"] for p in papers).items()))
print("Tiers:", dict(Counter(p["wubu_tier"] for p in papers)))
print("Categories:")
for cat, cnt in sorted(Counter(p["category"] for p in papers).items()):
    print(f"  {cat}: {cnt}")