#!/usr/bin/env python3
"""Collect real X-timeline ML dataset sauce via Keenable + fxread.

Runs targeted Keenable searches restricted to x.com for Hugging Face dataset
drops, resolves each X post with fxread to recover full (untruncated) URLs,
and extracts real `huggingface.co/datasets/<org>/<repo>` identifiers together
with the post URL and quote.

Usage:
  python3 scripts/collect_x_sauce.py --out research/x_sauce_seeds.json
  python3 scripts/collect_x_sauce.py --search-cache /tmp/xs --out research/x_sauce_seeds.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
import urllib.parse

KEENABLE = "/home/box/.cargo/bin/keenable"
FXREAD = "/home/box/.local/bin/fxread"

QUERIES = [
    'site:x.com "huggingface.co/datasets" pretrain',
    'site:x.com "huggingface.co/datasets" PleIAs SYNTH',
    'site:x.com "huggingface.co/datasets" FineWeb-Edu',
    'site:x.com "huggingface.co/datasets" DCLM',
    'site:x.com "huggingface.co/datasets" Nemotron',
    'site:x.com "huggingface.co/datasets" Cosmopedia',
    'site:x.com "huggingface.co/datasets" FineMath',
    'site:x.com "huggingface.co/datasets" OpenR1',
    'site:x.com "huggingface.co/datasets" SmolLM',
    'site:x.com "huggingface.co/datasets" StarCoder The-Stack',
    'site:x.com "huggingface.co/datasets" MegaMath',
    'site:x.com "huggingface.co/datasets" Dolma',
    'site:x.com "huggingface.co/datasets" UltraTextbooks',
    'site:x.com "huggingface.co/datasets" RedPajama',
    'site:x.com "huggingface.co/datasets" TxT360',
    'site:x.com "huggingface.co/datasets" OpenThoughts',
    'site:x.com "huggingface.co/datasets" Omni audio vision parquet',
    'site:x.com "huggingface.co/datasets" multimodal',
    'site:x.com "huggingface.co/datasets" reasoning dataset',
    'site:x.com "huggingface.co/datasets" math dataset',
    'site:x.com "huggingface.co/datasets" code dataset',
    'site:x.com "huggingface.co/datasets" agent dataset',
    'site:x.com "huggingface.co/datasets" RL dataset',
    'site:x.com "huggingface.co/datasets" preference dataset',
    'site:x.com "huggingface.co/datasets" multilingual',
    'site:x.com "huggingface.co/datasets" speech audio',
]

DATASET_RE = re.compile(r"huggingface\.co/datasets/([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)")


def run_cmd(cmd, timeout=60):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            return ""
        return proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def keenable_search(query, max_results=15):
    raw = run_cmd([KEENABLE, "search", query, "--json", "--max-results", str(max_results)])
    if not raw.strip():
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return payload.get("results", [])


def fxread_post(url):
    raw = run_cmd([FXREAD, url], timeout=45)
    if not raw.strip():
        return ""
    lines = raw.splitlines()
    body = []
    for line in lines:
        if line.strip() == "---":
            continue
        if line.startswith("URL:"):
            continue
        body.append(line)
    return "\n".join(body)


def extract_ids(text):
    ids = []
    for match in DATASET_RE.finditer(text or ""):
        ds = match.group(1).rstrip(".,;:)]}")
        if ds not in ids:
            ids.append(ds)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="research/x_sauce_seeds.json")
    ap.add_argument("--search-cache", default="")
    ap.add_argument("--max-results", type=int, default=15)
    ap.add_argument("--max-fetch", type=int, default=120)
    args = ap.parse_args()

    posts = {}
    if args.search_cache and os.path.isdir(args.search_cache):
        import glob
        for path in sorted(glob.glob(os.path.join(args.search_cache, "q*.json"))):
            try:
                payload = json.load(open(path, "r", encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            query = payload.get("query", "")
            for item in payload.get("results", []):
                url = item.get("url", "")
                if "x.com/" not in url and "twitter.com/" not in url:
                    continue
                if url not in posts:
                    posts[url] = {
                        "x_url": url,
                        "title": item.get("title", ""),
                        "snippet": item.get("snippet", ""),
                        "published_at": item.get("published_at", ""),
                    }
                posts[url].setdefault("queries", []).append(query)
    else:
        for query in QUERIES:
            for item in keenable_search(query, args.max_results):
                url = item.get("url", "")
                if "x.com/" not in url and "twitter.com/" not in url:
                    continue
                if url not in posts:
                    posts[url] = {
                        "x_url": url,
                        "title": item.get("title", ""),
                        "snippet": item.get("snippet", ""),
                        "published_at": item.get("published_at", ""),
                        "queries": [],
                    }
                posts[url]["queries"].append(query)
            time.sleep(0.15)

    urls = sorted(posts.keys())[: args.max_fetch]
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        bodies = list(pool.map(fxread_post, urls))

    for url, body in zip(urls, bodies):
        meta = posts[url]
        text = body.strip() or meta.get("snippet", "")
        dataset_ids = extract_ids(text)
        if not dataset_ids:
            dataset_ids = extract_ids(meta.get("snippet", ""))
        if not dataset_ids:
            continue
        records.append({
            "x_url": url,
            "author": meta.get("title", ""),
            "published_at": meta.get("published_at", ""),
            "quote": " ".join(text.split())[:600],
            "dataset_ids": dataset_ids,
        })

    payload = {
        "schema": "wubu.x_sauce_seeds",
        "source": "keenable_search+fxread",
        "queries": QUERIES,
        "x_posts_scanned": len(urls),
        "x_posts_with_datasets": len(records),
        "dataset_mentions": sum(len(r["dataset_ids"]) for r in records),
        "records": records,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
    print(json.dumps({k: payload[k] for k in ("x_posts_scanned", "x_posts_with_datasets", "dataset_mentions")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
