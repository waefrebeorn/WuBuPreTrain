#!/usr/bin/env python3
import glob
import json
from collections import Counter

with open("/workspace/WuBuPreTrain/research/selected_250_raw.json", "r", encoding="utf-8") as f:
    selected = json.load(f)

ann = {}
for path in sorted(glob.glob("/workspace/WuBuPreTrain/research/batches/batch_*.json")):
    with open(path, "r", encoding="utf-8") as f:
        arr = json.load(f)
    for item in arr:
        pid = str(item.get("id", "")).strip()
        if pid:
            ann[pid] = item

missing = [p["id"] for p in selected if p["id"] not in ann]
print(f"Annotated matched: {len(selected) - len(missing)}/250, missing: {len(missing)}")
if missing:
    print("Missing IDs:", missing[:20])

tiers = Counter()
s_papers = []
for p in selected:
    a = ann.get(p["id"], {})
    t = str(a.get("wubu_tier", "B")).strip().upper()
    if t not in ("S", "A", "B"):
        t = "B"
    tiers[t] += 1
    if t == "S":
        s_papers.append((p["rank"], p["id"], p["upvotes"], p["category"][:20], p["title"], a.get("wubu_hook", "")))

print("Tier distribution:", dict(tiers))
print(f"\nTop 35 S-tier papers (of {len(s_papers)}):")
for r, pid, up, cat, title, hook in s_papers[:35]:
    print(f"  #{r:3d} [{pid}] (up={up:3d}) {cat} | {title[:62]} || {hook[:70]}")
