#!/usr/bin/env python3
"""Materialise the tracked held-out validation slice for pre-registered A/B cards.

The slice is derived deterministically from tracked repository documents so an
A/B card in research/math_cards.json can run from the commit alone. The
canonical corpus-level `data/wubu_val.txt` (built by scripts/fetch_corpus.sh)
remains the production target when the corpus is present.

Usage:
    python3 scripts/wubu_protocol_val.py [--write]
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "protocol" / "wubu_val.txt"
MANIFEST = ROOT / "research" / "protocol" / "wubu_val.manifest.json"
SOURCES = (
    "docs/TRAINING_DIVERSIFICATION_DESIGN.md",
    "docs/ALL_DESIGNS_ON.md",
    "docs/USABLE_MODEL_DESIGN.md",
)
MAX_BYTES = 32768


def build():
    chunks = []
    used = []
    remaining = MAX_BYTES
    for rel in SOURCES:
        path = ROOT / rel
        if not path.is_file():
            continue
        raw = path.read_bytes()
        take = raw[:remaining]
        if not take:
            continue
        chunks.append(take)
        used.append(rel)
        remaining -= len(take)
        if remaining <= 0:
            break
    data = b"\n".join(chunks)
    return data, used


def manifest(data, used):
    return {
        "path": "research/protocol/wubu_val.txt",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "derived_from": list(used),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data, used = build()
    record = manifest(data, used)
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(data)
        MANIFEST.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
