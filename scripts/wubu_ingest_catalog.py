#!/usr/bin/env python3
"""Enrich the HF Parquet catalog with per-column ingest modality + codec (G6).

The 2,000-entry catalog (research/hf_parquet_mega_2000.json) started as one
text column per dataset.  Multimodal Parquet rows carry inline media, so every
catalog entry now records:

  - ``format``  : upstream container format ("parquet")
  - ``adapter`` : the ingest adapter that streams it ("parquet-stream")
  - ``columns`` : per-column {name, modality, role, codec, nested}
  - ``modalities`` / ``media_columns``
  - ``media_codecs``: sniffed codec per media column (png/jpeg/webp, wav/flac,
                      mp3/opus, mp4/webm), from a 64-byte Range read of a real
                      row's cached asset (never a full download).

Column types come from datasets-server /info features; formats come from the
Parquet footer.  Nothing here forks the adaptive mixture logic: this only adds
ingest metadata to the catalog.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.parse

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import wubu_ingest_schema as schema

MULTIMODAL_DOMAINS = ("audio_speech", "vision_rgb", "video_omni")


def _rows_url(dataset: str, config: str, split: str) -> str:
    return (f"{schema.DS_SERVER}/rows?dataset={urllib.parse.quote(dataset, safe='')}"
            f"&config={urllib.parse.quote(config, safe='')}"
            f"&split={urllib.parse.quote(split, safe='')}&offset=0&length=1")


def _find_asset_urls(value, out: list, depth: int = 0) -> None:
    if depth > 6 or value is None:
        return
    if isinstance(value, str):
        if value.startswith(("http://", "https://")):
            out.append(value)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _find_asset_urls(item, out, depth + 1)
        return
    if isinstance(value, dict):
        for key in ("src", "url", "path"):
            if isinstance(value.get(key), str) and value[key].startswith(
                    ("http://", "https://")):
                out.append(value[key])
                return
        for item in value.values():
            _find_asset_urls(item, out, depth + 1)


def sniff_dataset_media(dataset: str, config: str | None, split: str | None,
                        columns: list[dict], timeout: float = 20.0,
                        max_columns: int = 3) -> dict:
    """Sniff the real media codec for the first media column(s) of a dataset."""
    media_cols = [c for c in columns if c.get("modality") in ("image", "audio", "video")]
    if not media_cols:
        return {}
    status, _, body = schema._get(
        _rows_url(dataset, config or "default", split or "train"), timeout=timeout)
    if status != 200:
        return {}
    try:
        payload = json.loads(body.decode("utf-8"))
    except ValueError:
        return {}
    rows = payload.get("rows") or []
    if not rows:
        return {}
    row = rows[0].get("row", {}) if isinstance(rows[0], dict) else {}
    codecs: dict[str, str] = {}
    for col in media_cols[:max_columns]:
        name = col["name"]
        urls: list[str] = []
        _find_asset_urls(row.get(name), urls)
        if not urls:
            codecs[name] = col.get("codec", "auto")
            continue
        url = urls[0]
        headers = schema._auth_headers()
        headers["Range"] = "bytes=0-63"
        headers["Accept-Encoding"] = "identity"
        status2, _, sample = schema._get(url, headers=headers, timeout=timeout)
        if status2 in (200, 206) and sample:
            sniffed = schema.sniff_codec(sample)
            if sniffed != "utf-8":
                codecs[name] = sniffed
                col["codec"] = sniffed
            else:
                codecs[name] = col.get("codec", "auto")
        else:
            codecs[name] = col.get("codec", "auto")
    return codecs


def enrich_dataset(entry: dict, timeout: float = 20.0, footer: bool = False,
                   sniff: bool = True) -> dict:
    """Return the ingest metadata block for one catalog dataset entry."""
    dataset = entry["dataset_id"]
    config = entry.get("parquet_config") or entry.get("config") or None
    split = entry.get("parquet_split") or entry.get("split") or None
    block = {
        "format": "parquet",
        "adapter": "parquet-stream",
        "columns": [],
        "modalities": ["text"],
        "media_columns": [],
        "media_codecs": {},
        "schema_source": [],
    }
    try:
        classified = schema.classify_dataset(dataset, config, split,
                                             timeout=timeout, footer=footer)
        columns = classified.get("columns") or []
        block["schema_source"] = classified.get("source", [])
        if columns:
            block["columns"] = [
                {k: col[k] for k in
                 ("name", "modality", "role", "codec", "nested", "feature_type")
                 if k in col}
                for col in columns
            ]
            block["modalities"] = classified.get("modalities", [])
            block["media_columns"] = classified.get("media_columns", [])
            if sniff:
                codecs = sniff_dataset_media(dataset, config, split, columns,
                                             timeout=timeout)
                if codecs:
                    block["media_codecs"] = codecs
                    for col in block["columns"]:
                        if col["name"] in codecs and codecs[col["name"]] != "auto":
                            col["codec"] = codecs[col["name"]]
                    for media in block["media_columns"]:
                        name = media.get("column")
                        if name in codecs and codecs[name] != "auto":
                            media["codec"] = codecs[name]
        else:
            raise RuntimeError(classified.get("feature_error") or "no columns")
    except Exception as exc:
        # Fall back to the catalog's own text field so no entry is left bare.
        text_field = entry.get("text_column") or entry.get("field") or "text"
        tag_mods = []
        for tag in entry.get("tags", []):
            if isinstance(tag, str) and tag.startswith("modality:"):
                tag_mods.append(tag.split(":", 1)[1])
        modality = tag_mods[0] if tag_mods else "text"
        block["columns"] = [{"name": text_field, "modality": modality,
                             "role": "text", "codec": "utf-8" if modality == "text"
                             else "auto", "nested": False,
                             "feature_type": "catalog-fallback"}]
        block["modalities"] = [modality]
        block["schema_error"] = str(exc)[:160]
    return block


def enrich_catalog(path: str, out_path: str | None = None, domains=None,
                   workers: int = 8, limit: int = 0, sniff: bool = True,
                   footer: bool = False, timeout: float = 20.0) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    datasets = payload.get("datasets") or []
    targets = []
    for index, entry in enumerate(datasets):
        domain = entry.get("domain", "")
        if domains and domain not in domains:
            continue
        targets.append((index, entry))
    if limit > 0:
        targets = targets[:limit]
    started = time.perf_counter()
    results: dict[int, dict] = {}

    def work(item):
        index, entry = item
        return index, enrich_dataset(entry, timeout=timeout, footer=footer,
                                     sniff=sniff)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, item) for item in targets]
        for future in concurrent.futures.as_completed(futures):
            try:
                index, block = future.result()
                results[index] = block
            except Exception as exc:
                sys.stderr.write(f"[ingest_catalog] worker error: {exc}\n")
    for index, block in results.items():
        datasets[index].update(block)
    media_total = sum(1 for entry in datasets
                      if any(m in ("image", "audio", "video")
                             for m in entry.get("modalities", [])))
    summary = {
        "schema": "wubu.hf_parquet_mega.ingest",
        "catalog": path,
        "enriched": len(results),
        "multimodal_entries": media_total,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "sources": {
            "features": "datasets-server /info",
            "media_codec": "64-byte HTTP Range sniff of a real row asset",
        },
    }
    payload["ingest"] = summary
    dest = out_path or path
    tmp = dest + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, dest)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default="research/hf_parquet_mega_2000.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--domains", default="",
                    help="comma list; default all entries")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-sniff", action="store_true")
    ap.add_argument("--footer", action="store_true",
                    help="also decode parquet footers (slower)")
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args(argv)
    domains = [d for d in args.domains.split(",") if d] or None
    summary = enrich_catalog(args.catalog, args.out or None, domains=domains,
                             workers=args.workers, limit=args.limit,
                             sniff=not args.no_sniff, footer=args.footer,
                             timeout=args.timeout)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
