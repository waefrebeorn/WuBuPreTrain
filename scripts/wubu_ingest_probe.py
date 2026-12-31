#!/usr/bin/env python3
"""Ingest discovery probe: map any source to an adapter or file a kanban card.

Given a URL, a Hugging Face dataset id, a GitHub repo URL, a Kaggle/Zenodo/
Internet Archive dataset id, the probe sniffs the format (magic bytes from a
bounded HTTP Range read + URL suffix + HF datasets-server /info features) and
either:

  - maps it to an existing adapter (see ADAPTER_BY_FORMAT in
    wubu_ingest_schema.py), or
  - appends a "missing adapter" kanban card to research/math_cards_ingest.json.

Pure stdlib. Never prints or stores tokens; the HF token is read at runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import wubu_ingest_schema as schema

DEFAULT_CARDS = "research/math_cards_ingest.json"

# A URL suffix alone is not enough: sniff magic bytes where possible.
_URL_ADAPTER = {
    "parquet": "parquet-stream",
    "arrow": "arrow-ipc",
    "ipc": "arrow-ipc",
    "jsonl": "jsonl",
    "ndjson": "jsonl",
    "csv": "csv",
    "tsv": "csv",
    "json": "jsonl",
    "warc": "warc",
    "warc.gz": "warc",
    "wet": "wet",
    "html": "html",
    "htm": "html",
    "pdf": "pdf",
    "tex": "arxiv-latex",
    "tar": "webdataset-tar",
    "tar.gz": "webdataset-tar",
    "tgz": "webdataset-tar",
    "zip": "code-archive",
    "wav": "audio",
    "flac": "audio",
    "mp3": "audio",
    "opus": "audio",
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
    "webp": "image",
    "mp4": "video",
    "webm": "video",
}


def classify_url_kind(value: str) -> str:
    """Recognise the provider from a URL or dataset id."""
    low = (value or "").lower()
    if low.startswith("hf://"):
        return "hf"
    if re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", value or ""):
        return "hf"
    if "huggingface.co/datasets/" in low:
        return "hf"
    if "github.com/" in low:
        return "github"
    if "kaggle.com" in low:
        return "kaggle"
    if "zenodo.org" in low or re.match(r"^10\.5281/zenodo\.\d+$", value or ""):
        return "zenodo"
    if "archive.org" in low:
        return "internet-archive"
    if low.startswith(("http://", "https://")):
        return "url"
    return "path"


def suffix_of(value: str) -> str:
    path = urllib.parse.urlparse(value).path.lower() if "://" in value else value.lower()
    for ext in ("warc.gz", "tar.gz", "jsonl.gz", "jsonl.zst", "parquet", "arrow",
                "ipc", "jsonl", "ndjson", "csv", "tsv", "json", "warc", "wet",
                "html", "htm", "pdf", "tex", "tar", "tgz", "zip", "wav", "flac",
                "mp3", "opus", "png", "jpg", "jpeg", "webp", "mp4", "webm"):
        if path.endswith(ext):
            return ext
    return ""


def sniff_format(value: str, timeout: float = 20.0) -> dict:
    """Return {kind, suffix, magic, format, adapter} for a source."""
    kind = classify_url_kind(value)
    suffix = suffix_of(value)
    result = {"input": value, "kind": kind, "suffix": suffix,
              "magic": "", "format": "", "adapter": "", "detail": ""}
    if kind == "hf":
        dataset = value
        if value.startswith("hf://"):
            dataset = value[len("hf://"):]
        if "huggingface.co/datasets/" in value:
            dataset = value.split("huggingface.co/datasets/", 1)[1].split("/", 2)
            dataset = "/".join(dataset[:2])
        try:
            info = schema.fetch_info(dataset, timeout=timeout)
            dinfo = info.get("dataset_info") or {}
            cfg_name = next(iter(dinfo)) if dinfo else ""
            feats = dinfo.get(cfg_name, {}).get("features", {}) if cfg_name else {}
            cols = schema.classify_features(feats)
            result["format"] = "parquet"
            result["adapter"] = "parquet-stream"
            result["detail"] = f"datasets-server /info ({len(cols)} columns)"
            result["columns"] = [c["name"] for c in cols]
            return result
        except Exception as exc:
            result["detail"] = f"hf /info failed: {str(exc)[:120]}"
            # the Hub still serves parquet for most datasets
            result["format"] = "parquet"
            result["adapter"] = "parquet-stream"
            return result
    if kind in ("url", "path") and value.startswith(("http://", "https://")):
        try:
            status, headers, body = schema._get(
                value, headers={"Range": "bytes=0-511",
                                "Accept-Encoding": "identity"}, timeout=timeout)
            if status in (200, 206) and body:
                magic = schema.sniff_codec(body)
                result["magic"] = magic
                fmt = magic if magic not in ("utf-8", "empty", "gzip", "zstd") else suffix
                if not fmt:
                    fmt = suffix
                result["format"] = fmt
                result["adapter"] = _URL_ADAPTER.get(fmt) or \
                    schema.ADAPTER_BY_FORMAT.get(fmt, "")
                result["detail"] = "HTTP Range magic sniff"
                return result
        except Exception as exc:
            result["detail"] = f"range sniff failed: {str(exc)[:120]}"
    fmt = suffix or ""
    result["format"] = fmt
    result["adapter"] = _URL_ADAPTER.get(fmt) or \
        schema.ADAPTER_BY_FORMAT.get(fmt, "")
    return result


def card_id(value: str) -> str:
    import hashlib
    return "INGEST-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def file_card(path: str, probe: dict) -> dict:
    card = {
        "id": card_id(probe["input"]),
        "kind": "ingest_adapter",
        "status": "todo",
        "input": probe["input"],
        "source_kind": probe.get("kind", ""),
        "detected_format": probe.get("format", ""),
        "sniff": probe.get("magic", ""),
        "detail": probe.get("detail", ""),
        "ask": "Add a streaming adapter for this format and emit typed records "
               "{modality, bytes, metadata, provenance}",
    }
    cards: list = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, list):
                cards = payload
            elif isinstance(payload, dict) and isinstance(payload.get("cards"), list):
                cards = payload["cards"]
        except (OSError, ValueError):
            cards = []
    if not any(c.get("id") == card["id"] for c in cards if isinstance(c, dict)):
        cards.append(card)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(cards, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)
    return card


def probe(value: str, cards_path: str = DEFAULT_CARDS, timeout: float = 20.0) -> dict:
    result = sniff_format(value, timeout=timeout)
    if result.get("adapter"):
        result["action"] = "mapped"
    else:
        card = file_card(cards_path, result)
        result["action"] = "carded"
        result["card"] = card["id"]
    return result


def run_self_test() -> int:
    ok = True

    def check(cond: bool, label: str) -> None:
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {label}")
        if not cond:
            ok = False

    check(classify_url_kind("org/name") == "hf", "hf dataset id")
    check(classify_url_kind("https://github.com/a/b") == "github", "github url")
    check(classify_url_kind("https://zenodo.org/records/1") == "zenodo", "zenodo url")
    check(suffix_of("https://x/y/foo.jsonl") == "jsonl", "jsonl suffix")
    check(suffix_of("https://x/y/foo.warc.gz") == "warc.gz", "warc.gz suffix")
    # offline: an unknown suffix must card instead of guessing an adapter
    tmp = "/tmp/wubu_ingest_cards_test.json"
    if os.path.exists(tmp):
        os.remove(tmp)
    res = probe("https://example.invalid/data/foo.weirdsqlite", cards_path=tmp,
                timeout=1.0)
    check(res["action"] == "carded", "missing adapter files a card")
    check(os.path.exists(tmp), "cards file written")
    with open(tmp, "r", encoding="utf-8") as handle:
        cards = json.load(handle)
    check(len(cards) == 1 and cards[0]["status"] == "todo", "card has todo status")
    os.remove(tmp)
    print(f"[{'OK' if ok else 'FAIL'}] wubu_ingest_probe self-test")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?")
    ap.add_argument("--cards", default=DEFAULT_CARDS)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.source:
        ap.print_help()
        return 2
    result = probe(args.source, cards_path=args.cards, timeout=args.timeout)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
