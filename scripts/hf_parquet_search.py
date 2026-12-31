#!/usr/bin/env python3
"""Re-runnable Hugging Face Parquet search, enrichment and decontamination crawler.

Pure Python stdlib.  Queries the HF Hub API with ``filter=format:parquet`` for
every WuBu domain/modality, enriches each candidate with license, gating,
rows, schema/text field, last-modified and live streamability, skips gated and
non-permissive entries, removes near-duplicate datasets and rejects candidates
whose live sample rows share any 13-gram with the held-out validation sets.

The HF token is read at runtime from ``/home/box/.huggingface/token`` (or
``--token-file``) and is never logged, printed or written to the output.

Usage:
  python3 scripts/hf_parquet_search.py \
      --out research/hf_parquet_search.json \
      --changelog docs/HF_PARQUET_CHANGELOG.md \
      --catalog research/hf_parquet_mega_2000.json \
      --val-dir data/val
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HF_API = "https://huggingface.co/api/datasets"
DS_PARQUET = "https://datasets-server.huggingface.co/parquet"
DS_ROWS = "https://datasets-server.huggingface.co/rows"
DS_INFO = "https://datasets-server.huggingface.co/info"
HF_PARQUET_URL = DS_PARQUET
HF_ROWS_URL = DS_ROWS
USER_AGENT = "WuBu-Data-Atlas/1.0 (live-hub-api-crawler)"
DEFAULT_TOKEN_FILE = "/home/box/.huggingface/token"
DEFAULT_VAL_DIR = "data/val"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
try:
    import parquet_media as media_schema
except Exception:  # pragma: no cover - keeps the crawler importable standalone
    media_schema = None

# Every WuBu domain/modality gets its own Hub search queries.
DOMAIN_QUERIES = {
    "text": ["fineweb-edu", "web pretraining corpus"],
    "code": ["code", "the-stack python"],
    "math": ["math", "finemath"],
    "reasoning_cot": ["chain-of-thought", "openthoughts reasoning"],
    "agent_tool": ["agent trajectories", "tool use function calling"],
    "long_context": ["long-context", "long context"],
    "multilingual": ["multilingual", "fineweb2 multilingual"],
    "speech_audio": ["speech asr", "tts emotion speech"],
    "image": ["image caption", "vision"],
    "video": ["video caption", "video-text"],
    "knowledge_qa": ["mmlu", "knowledge qa"],
}

# Permissive licences only.  Gated or unknown/non-commercial licences are skipped.
PERMISSIVE_LICENSE_RE = re.compile(
    r"^(?:apache-2\.0|mit|bsd(?:-[0-9.-]+)?|cc0(?:-[0-9.]+)?|cc-by(?:-sa)?(?:-[0-9.]+)?|"
    r"odc-by|cdla-sharing-1\.0|openrail(?:-[a-z0-9.-]+)?|openmdw(?:-[0-9.]+)?|"
    r"llama[0-9.]*|gemma|qwen[a-z0-9.-]*)$",
    re.IGNORECASE,
)

TEXT_FIELD_CANDIDATES = (
    "text", "content", "caption", "captions", "transcript", "sentence",
    "document", "markdown", "article", "body", "question", "prompt",
    "instruction", "problem", "messages", "conversations", "conversation",
    "code", "query", "answer", "response", "completion", "raw_text",
)


def read_token(token_file: str) -> tuple:
    """Read the HF token at runtime without ever logging its value."""
    path = token_file or os.environ.get("HF_TOKEN_FILE", "")
    if path and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                token = handle.read().strip()
            if token:
                return token, "token_file"
        except OSError:
            pass
    env = os.environ.get("HF_TOKEN", "").strip()
    if env:
        return env, "env"
    return "", "none"


def http_json(url: str, token: str = "", timeout: int = 20,
              headers: dict = None) -> tuple:
    """GET JSON with optional bearer auth, returning (payload, status, error)."""
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        req_headers["Authorization"] = "Bearer " + token
    if headers:
        req_headers.update(headers)
    request = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw.decode("utf-8", errors="replace")), int(response.status), ""
    except urllib.error.HTTPError as exc:
        return None, int(exc.code), "http_%d" % exc.code
    except Exception as exc:  # network/parse failure: caller skips candidate
        return None, 0, type(exc).__name__


def normalize_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")


def slug_tokens(text: str) -> set:
    return {part for part in re.split(r"[^a-z0-9]+", str(text or "").lower()) if part}


def license_is_permissive(license_value) -> bool:
    if isinstance(license_value, list):
        return bool(license_value) and all(license_is_permissive(v) for v in license_value)
    if not isinstance(license_value, str):
        return False
    parts = [p.strip() for p in re.split(r"[,;+]", license_value) if p.strip()]
    if not parts:
        return False
    return all(PERMISSIVE_LICENSE_RE.match(p) for p in parts)


def is_gated(value) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str) and value.strip().lower() in ("", "false", "none", "no"):
        return False
    return True


def extract_license(card: dict) -> str:
    card = card or {}
    raw = card.get("license")
    if isinstance(raw, list):
        return ", ".join(str(v) for v in raw if str(v).strip())
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    license_name = card.get("license_name")
    if isinstance(license_name, str) and license_name.strip():
        return license_name.strip()
    return ""


def extract_tags_license(tags) -> str:
    licenses = []
    for tag in tags or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            licenses.append(tag.split(":", 1)[1].strip())
    return ", ".join(dict.fromkeys(licenses))


def choose_text_field(features: list) -> str:
    names = []
    for feature in features or []:
        if not isinstance(feature, dict):
            continue
        name = str(feature.get("name") or "").strip()
        ftype = feature.get("type") or {}
        dtype = str(ftype.get("dtype") or ftype.get("_type") or "").lower()
        if not name:
            continue
        if dtype in ("string", "value"):
            names.append(name)
        elif dtype == "list" and "value" in json.dumps(ftype).lower():
            names.append(name)
    for candidate in TEXT_FIELD_CANDIDATES:
        for name in names:
            if name.lower() == candidate:
                return name
    for name in names:
        lower = name.lower()
        if any(key in lower for key in ("text", "content", "caption", "transcript", "sentence")):
            return name
    return names[0] if names else ""


def _sample_inline_media(value) -> bytes:
    """Best-effort inline bytes from a sample media cell (never network)."""
    if isinstance(value, dict):
        if isinstance(value.get("bytes"), str):
            try:
                return base64.b64decode(value["bytes"], validate=True)
            except Exception:
                return b""
        return b""
    if isinstance(value, str) and not value.lower().startswith(("http://", "https://")):
        try:
            return base64.b64decode(value, validate=True)
        except Exception:
            return b""
    return b""


def enrich_media_codecs(block: dict, rows: list) -> None:
    """Sniff actual media codecs from inline sample bytes when available."""
    if media_schema is None:
        return
    for column in block.get("columns") or []:
        if column.get("modality") not in media_schema.MEDIA_MODALITIES:
            continue
        name = column.get("name")
        for item in rows or []:
            row = item.get("row") if isinstance(item, dict) else None
            if not isinstance(row, dict):
                continue
            raw = _sample_inline_media(row.get(name))
            if raw:
                codec = media_schema.sniff_media_codec(raw)
                column["codec"] = codec
                column["codec_sniffed"] = True
                break


def probe_candidate(dataset_id: str, token: str, timeout: int,
                    max_rows: int, max_parquet_files: int) -> dict:
    """Probe /parquet (streamability), /rows (sample) and /info (full schema)."""
    out = {
        "streamable": False,
        "parquet_files": 0,
        "parquet_config": "",
        "parquet_split": "",
        "num_rows": 0,
        "text_field": "",
        "text_fields": [],
        "features": [],
        "sample_texts": [],
        "columns": [],
        "modalities": [],
        "media_columns": [],
        "media_codecs": [],
        "pairing": [],
        "has_media": False,
        "footer_schema": [],
        "probe_error": "",
    }
    query = urllib.parse.urlencode({"dataset": dataset_id})
    parquet, status, error = http_json(f"{DS_PARQUET}?{query}", token, timeout)
    parquet_files = []
    if isinstance(parquet, dict) and isinstance(parquet.get("parquet_files"), list):
        parquet_files = [f for f in parquet["parquet_files"] if isinstance(f, dict)]
        out["parquet_files"] = len(parquet_files)
        out["streamable"] = len(parquet_files) > 0
        if parquet_files:
            first = parquet_files[0]
            out["parquet_config"] = str(first.get("config") or "")
            out["parquet_split"] = str(first.get("split") or "")
            try:
                out["num_rows"] = int(first.get("num_rows") or 0)
            except (TypeError, ValueError):
                out["num_rows"] = 0
    else:
        out["probe_error"] = error or "parquet_unavailable"

    config = out["parquet_config"] or "default"
    split = out["parquet_split"] or "train"
    rows_query = urllib.parse.urlencode({
        "dataset": dataset_id, "config": config, "split": split,
        "offset": 0, "length": max(1, int(max_rows)),
    })
    rows_payload, status, error = http_json(f"{DS_ROWS}?{rows_query}", token, timeout)
    rows = []
    if isinstance(rows_payload, dict):
        out["features"] = rows_payload.get("features") or []
        rows = rows_payload.get("rows") or []
        out["text_field"] = choose_text_field(out["features"])
        try:
            out["num_rows"] = int(rows_payload.get("num_rows_total") or out["num_rows"] or 0)
        except (TypeError, ValueError):
            pass
    elif not out["probe_error"]:
        out["probe_error"] = error or "rows_unavailable"

    # /info carries the logical feature types (Image/Audio/Video/List/Struct)
    # even when /rows is truncated or unavailable for large row groups.
    info_query = urllib.parse.urlencode({"dataset": dataset_id})
    info_payload, _istatus, _ierror = http_json(f"{DS_INFO}?{info_query}", token, timeout)
    info_features = None
    if isinstance(info_payload, dict):
        dataset_info = info_payload.get("dataset_info") or {}
        config_info = dataset_info.get(config) if isinstance(dataset_info, dict) else None
        if isinstance(config_info, dict):
            info_features = config_info.get("features")
    features = info_features or out["features"]

    # Parquet footer for the first shard: physical column types over HTTP Range.
    leaf_columns = []
    if parquet_files and media_schema is not None and max_parquet_files > 0:
        shard_url = str(parquet_files[0].get("url") or "")
        if shard_url:
            footer = media_schema.read_parquet_footer_schema(shard_url, token, timeout)
            leaf_columns = footer.get("leaf_columns") or []
            out["footer_schema"] = [
                {"name": c.get("name"), "path": c.get("path"),
                 "physical_type": c.get("physical_type")}
                for c in leaf_columns[:64]
            ]
    if media_schema is not None:
        block = media_schema.classify_parquet_features(features, leaf_columns)
        enrich_media_codecs(block, rows)
        out.update({
            "columns": block["columns"],
            "modalities": block["modalities"],
            "media_columns": block["media_columns"],
            "media_codecs": block["media_codecs"],
            "pairing": block["pairing"],
            "has_media": block["has_media"],
        })
        text_names = [
            c["name"] for c in block["columns"]
            if c.get("modality") in ("text", "caption", "transcript")
        ]
        out["text_fields"] = text_names
        if out["text_field"] not in text_names and text_names:
            out["text_field"] = text_names[0]
    else:
        text_names = [out["text_field"]] if out["text_field"] else []
        out["text_fields"] = text_names

    for item in rows:
        row = item.get("row") if isinstance(item, dict) else None
        if not isinstance(row, dict):
            continue
        for field in out["text_fields"] or [out["text_field"]]:
            value = row.get(field) if field else None
            if isinstance(value, str) and value.strip():
                out["sample_texts"].append(value[:4000])
                break
    _, _, _ = max_parquet_files, status, timeout
    return out


def build_val_filter(val_dir: str) -> tuple:
    """Build a 13-gram decontamination filter from every held-out val set."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    try:
        from stream_parquet import BenchmarkDecontaminationFilter, MEGA_DEFAULT_DECONTAM_TEXTS
    except Exception:
        return None, 0
    texts = list(MEGA_DEFAULT_DECONTAM_TEXTS)
    files = []
    for root in (val_dir, "data"):
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for filename in sorted(filenames):
                if not filename.endswith(".txt") or "val" not in filename.lower():
                    continue
                path = os.path.join(dirpath, filename)
                if path in files:
                    continue
                files.append(path)
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                        texts.append(handle.read(262144))
                except OSError:
                    continue
    if not files:
        # Still filter against the built-in canonical benchmark seeds.
        return BenchmarkDecontaminationFilter.from_texts(texts), 0
    return BenchmarkDecontaminationFilter.from_texts(texts), len(files)


def search_domain(domain: str, queries: list, limit: int, token: str,
                  timeout: int) -> list:
    results = {}
    for query in queries:
        params = urllib.parse.urlencode({
            "filter": "format:parquet",
            "search": query,
            "limit": max(1, int(limit)),
            "sort": "downloads",
            "direction": "-1",
            "full": "true",
        })
        payload, _status, _error = http_json(f"{HF_API}?{params}", token, timeout)
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            dataset_id = str(entry.get("id") or "").strip()
            if not dataset_id or dataset_id in results:
                continue
            results[dataset_id] = {"entry": entry, "domain": domain, "query": query}
    return list(results.values())


def near_duplicate(existing: dict, candidate_tokens: set) -> str:
    cand_slug = normalize_slug(existing.get("dataset_id", ""))
    for known_id, known in existing.items():
        if cand_slug and cand_slug == known.get("slug"):
            return known_id
        known_tokens = known.get("tokens") or set()
        if candidate_tokens and known_tokens:
            inter = len(candidate_tokens & known_tokens)
            union = len(candidate_tokens | known_tokens)
            if union and inter / union >= 0.85:
                return known_id
    return ""


def crawl(args) -> dict:
    token, token_source = read_token(args.token_file)
    decontam, val_files = build_val_filter(args.val_dir)
    existing_catalog = {}
    if args.catalog and os.path.isfile(args.catalog):
        try:
            with open(args.catalog, "r", encoding="utf-8") as handle:
                catalog_payload = json.load(handle)
            for item in catalog_payload.get("datasets") or []:
                if isinstance(item, dict) and item.get("dataset_id"):
                    existing_catalog[str(item["dataset_id"])] = item
        except (OSError, json.JSONDecodeError):
            existing_catalog = {}

    domains = [d.strip() for d in (args.domains or "").split(",") if d.strip()]
    if not domains:
        domains = list(DOMAIN_QUERIES.keys())
    limit = max(1, int(args.limit_per_domain))

    raw_candidates = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(search_domain, domain, DOMAIN_QUERIES.get(domain, [domain]),
                        limit, token, args.timeout): domain
            for domain in domains
        }
        for future in concurrent.futures.as_completed(futures):
            domain = futures[future]
            try:
                raw_candidates.extend(future.result())
            except Exception as exc:
                sys.stderr.write(
                    f"[hf_parquet_search] search failed for {domain}: {type(exc).__name__}\n")

    stats = {
        "found": len(raw_candidates),
        "gated_skipped": 0,
        "license_skipped": 0,
        "duplicate_skipped": 0,
        "decontaminated": 0,
        "unstreamable": 0,
        "kept": 0,
        "media_kept": 0,
        "modality_counts": {},
    }
    accepted = []
    seen = {}
    for raw in sorted(raw_candidates, key=lambda r: (
            str(r["entry"].get("id") or "")).lower()):
        entry = raw["entry"]
        domain = raw["domain"]
        dataset_id = str(entry.get("id") or "").strip()
        card = entry.get("cardData") if isinstance(entry.get("cardData"), dict) else {}
        license_value = extract_license(card) or extract_tags_license(entry.get("tags"))
        gated_value = entry.get("gated", card.get("gated"))

        if is_gated(gated_value):
            stats["gated_skipped"] += 1
            continue
        if not license_is_permissive(license_value):
            stats["license_skipped"] += 1
            continue
        tokens = slug_tokens(normalize_slug(dataset_id) + " " + str(card.get("pretty_name") or ""))
        dup_of = near_duplicate(seen, tokens)
        if dup_of:
            stats["duplicate_skipped"] += 1
            continue

        probe = probe_candidate(dataset_id, token, args.timeout,
                                args.max_sample_rows, args.max_parquet_files)
        if not probe["streamable"]:
            stats["unstreamable"] += 1
            continue
        decontam_hits = 0
        if decontam is not None:
            for sample in probe["sample_texts"]:
                if decontam.is_contaminated(sample):
                    decontam_hits += 1
                    break
        if decontam_hits:
            stats["decontaminated"] += 1
            continue

        candidate = {
            "dataset_id": dataset_id,
            "url": f"https://huggingface.co/datasets/{dataset_id}",
            "domain": domain,
            "query": raw["query"],
            "license": license_value,
            "gated": False,
            "last_modified": entry.get("lastModified") or entry.get("last_modified") or "",
            "downloads": entry.get("downloads") or 0,
            "likes": entry.get("likes") or 0,
            "tags": entry.get("tags") or [],
            "parquet_config": probe["parquet_config"] or "default",
            "parquet_split": probe["parquet_split"] or "train",
            "parquet_files": probe["parquet_files"],
            "num_rows": probe["num_rows"],
            "schema": [f.get("name") for f in probe["features"] if isinstance(f, dict)],
            "text_field": probe["text_field"] or "text",
            "text_fields": probe.get("text_fields") or [],
            "columns": probe.get("columns") or [],
            "modalities": probe.get("modalities") or [],
            "media_columns": probe.get("media_columns") or [],
            "media_codecs": probe.get("media_codecs") or [],
            "pairing": probe.get("pairing") or [],
            "has_media": bool(probe.get("has_media")),
            "footer_schema": probe.get("footer_schema") or [],
            "streamable": True,
            "decontam_13gram_hits": 0,
            "in_existing_catalog": dataset_id in existing_catalog,
            "first_seen": datetime.date.today().isoformat(),
        }
        accepted.append(candidate)
        seen[dataset_id] = {
            "slug": normalize_slug(dataset_id),
            "tokens": tokens,
            "domain": domain,
        }
        stats["kept"] += 1
        if candidate["has_media"]:
            stats["media_kept"] += 1
        for modality in candidate["modalities"]:
            stats["modality_counts"][modality] = (
                stats["modality_counts"].get(modality, 0) + 1)

    new_arrivals = [c["dataset_id"] for c in accepted if not c["in_existing_catalog"]]
    payload = {
        "schema": "wubu.hf_parquet_search/1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": HF_API,
        "token_source": token_source,
        "query_filter": "format:parquet",
        "domains": domains,
        "stats": stats,
        "val_sets_scanned": val_files,
        "existing_catalog_count": len(existing_catalog),
        "new_arrivals": new_arrivals,
        "candidates": accepted,
    }
    return payload


def write_changelog(path: str, payload: dict, catalog_count: int) -> bool:
    """Append a dated changelog section only when something changed."""
    new_arrivals = payload.get("new_arrivals") or []
    stats = payload.get("stats") or {}
    summary = (
        f"kept={stats.get('kept', 0)} found={stats.get('found', 0)} "
        f"media_kept={stats.get('media_kept', 0)} "
        f"gated_skipped={stats.get('gated_skipped', 0)} "
        f"license_skipped={stats.get('license_skipped', 0)} "
        f"duplicate_skipped={stats.get('duplicate_skipped', 0)} "
        f"decontaminated={stats.get('decontaminated', 0)}"
    )
    existing = ""
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                existing = handle.read()
        except OSError:
            existing = ""
    if not new_arrivals and existing:
        return False
    lines = []
    if not existing:
        lines.append("# HF Parquet Changelog")
        lines.append("")
        lines.append("Append-only record of new arrivals from the weekly HF Parquet search crawl.")
        lines.append("")
    lines.append("## %s" % datetime.date.today().isoformat())
    lines.append("")
    lines.append(f"- Search summary: {summary}")
    lines.append(f"- Existing catalog entries: {catalog_count}")
    lines.append(f"- New arrivals: {len(new_arrivals)}")
    for dataset_id in new_arrivals[:50]:
        lines.append(f"  - `{dataset_id}`")
    if len(new_arrivals) > 50:
        lines.append(f"  - ... and {len(new_arrivals) - 50} more")
    lines.append("")
    text = existing.rstrip("\n") + "\n\n" + "\n".join(lines) if existing else "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="research/hf_parquet_search.json")
    parser.add_argument("--changelog", default="docs/HF_PARQUET_CHANGELOG.md")
    parser.add_argument("--catalog", default="research/hf_parquet_mega_2000.json")
    parser.add_argument("--val-dir", default=DEFAULT_VAL_DIR)
    parser.add_argument("--token-file", default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--domains", default="")
    parser.add_argument("--limit-per-domain", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--max-sample-rows", type=int, default=4)
    parser.add_argument("--max-parquet-files", type=int, default=1)
    args = parser.parse_args()

    payload = crawl(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")
    catalog_count = payload.get("existing_catalog_count", 0)
    changed = write_changelog(args.changelog, payload, catalog_count)
    print(json.dumps({
        "out": args.out,
        "changelog_updated": changed,
        "new_arrivals": len(payload.get("new_arrivals") or []),
        "stats": payload.get("stats") or {},
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
