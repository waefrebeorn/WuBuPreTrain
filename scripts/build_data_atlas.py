#!/usr/bin/env python3
"""Build the single-source-of-truth WuBu data atlas and data paths.

Compiles ``data/atlas/atlas.json`` (domain -> curriculum stage -> modality ->
datasets with field mapping, quality tier, licence and metadata), materialises
a small held-out validation shard per domain under ``data/val/atlas_<domain>.txt``,
writes ``config/data_paths.json`` for every goal G1-G7 and every usable target
in ``config/usable_targets.json``, and queues kanban cards in
``research/math_cards_data.json`` for any target without a train+eval path.

Usage:
  python3 scripts/build_data_atlas.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

try:
    from hf_parquet_search import license_is_permissive, read_token
except Exception:
    def license_is_permissive(_value) -> bool:
        return False

    def read_token(_path: str = "") -> tuple:
        return "", "none"

try:
    import parquet_media as media
except Exception:
    media = None

CATALOG_DOMAINS = [
    "web_edu", "code", "math", "synthetic_cot", "stem_books", "multilingual",
    "agent_tool", "sft_rlvr", "audio_speech", "vision_rgb", "video_omni",
    "long_context",
]
EXTRA_DOMAINS = ["knowledge_qa"]
ALL_DOMAINS = CATALOG_DOMAINS + EXTRA_DOMAINS

DOMAIN_MODALITY = {
    "web_edu": "text", "code": "code", "math": "math",
    "synthetic_cot": "reasoning_cot", "stem_books": "text",
    "multilingual": "text", "agent_tool": "agent_tool",
    "sft_rlvr": "text", "audio_speech": "audio", "vision_rgb": "image",
    "video_omni": "video", "long_context": "text",
    "knowledge_qa": "knowledge",
}

SEARCH_TO_ATLAS = {
    "text": "web_edu", "code": "code", "math": "math",
    "reasoning_cot": "synthetic_cot", "agent_tool": "agent_tool",
    "long_context": "long_context", "multilingual": "multilingual",
    "speech_audio": "audio_speech", "image": "vision_rgb",
    "video": "video_omni", "knowledge_qa": "knowledge_qa",
}

KNOWLEDGE_KEYWORDS = (
    "mmlu", "hotpot", "ai2_arc", "wikimedia/wikipedia", "triviaqa",
    "officeqa", "knowledge", "squad", "natural-questions", "global-mmlu",
    "mmlu-pro", "careerbuilder", "aqua", "scienceqa", "qasc", "openbookqa",
)

LIVE_BASELINE_MIX = [
    {"dataset": "HuggingFaceFW/fineweb-edu", "config": "default", "split": "train",
     "field": "text", "weight": 0.40, "domain": "web_edu"},
    {"dataset": "PleIAs/SYNTH", "config": "default", "split": "train",
     "field": "query+synthetic_reasoning+synthetic_answer", "weight": 0.25,
     "domain": "synthetic_cot"},
    {"dataset": "codeparrot/codeparrot-clean", "config": "default", "split": "train",
     "field": "content", "weight": 0.20, "domain": "code"},
    {"dataset": "open-r1/OpenR1-Math-220k", "config": "default", "split": "train",
     "field": "problem+solution+answer", "weight": 0.15, "domain": "math"},
]

LIVE_FIELD_OVERRIDES = {
    "PleIAs/SYNTH": "query+synthetic_reasoning+synthetic_answer",
    "open-r1/OpenR1-Math-220k": "problem+solution+answer",
}

# Public Parquet datasets that carry inline media columns (image bytes + captions,
# audio bytes + transcript, video bytes + label).  Their licences are resolved
# from the Hub at stream time and are never asserted by this seed list, so every
# seed is emitted with ``license: unknown`` and ``license_verified: false``.
VERIFIED_MEDIA_SEEDS = [
    {
        "dataset": "ai-enthusiasm-community/Flickr30k", "domain": "vision_rgb",
        "config": "default", "split": "train", "field": "caption_en",
        "tier": "S", "stage": "stage6_omni_align",
    },
    {
        "dataset": "PolyAI/minds14", "domain": "audio_speech",
        "config": "all", "split": "train", "field": "transcription",
        "tier": "S", "stage": "stage6_omni_align",
    },
    {
        "dataset": "nateraw/kinetics", "domain": "video_omni",
        "config": "default", "split": "train", "field": "",
        "tier": "S", "stage": "stage6_omni_align",
    },
]

GOAL_DOMAINS = {
    "G1": ["web_edu", "code", "math", "synthetic_cot", "stem_books",
           "knowledge_qa", "multilingual", "long_context"],
    "G2": ["web_edu", "code", "math", "synthetic_cot", "long_context"],
    "G3": ["web_edu", "code", "math", "synthetic_cot", "knowledge_qa"],
    "G4": ["web_edu", "code", "math", "synthetic_cot", "sft_rlvr",
           "agent_tool", "audio_speech", "vision_rgb", "video_omni"],
    "G5": ALL_DOMAINS,
    "G6": ["web_edu", "multilingual", "audio_speech", "vision_rgb",
           "video_omni", "knowledge_qa"],
    "G7": ["knowledge_qa", "agent_tool", "sft_rlvr", "long_context",
           "code", "math", "web_edu"],
}


def load_json(path: str, default=None):
    if not path or not os.path.isfile(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return default


def tier_rank(value: str) -> int:
    return {"S": 3, "A": 2, "B": 1}.get(str(value or "").upper(), 0)


def catalog_entry_to_atlas(entry: dict, domain: str) -> dict:
    dataset_id = str(entry.get("dataset_id") or "").strip()
    return {
        "dataset": dataset_id,
        "config": str(entry.get("parquet_config") or "default"),
        "split": str(entry.get("parquet_split") or "train"),
        "field": str(LIVE_FIELD_OVERRIDES.get(dataset_id) or entry.get("field") or "text"),
        "tier": str(entry.get("quality_tier") or "B").upper(),
        "license": str(entry.get("license") or ""),
        "rows": int(entry.get("num_rows") or 0),
        "downloads": int(entry.get("downloads") or 0),
        "last_modified": str(entry.get("last_modified") or ""),
        "stage": str(entry.get("curriculum_stage") or "stage1_base_pretrain"),
        "domain": domain,
        "modality": DOMAIN_MODALITY.get(domain, "text"),
        "role": "train",
    }


def candidate_to_atlas(entry: dict, domain: str) -> dict:
    return {
        "dataset": str(entry.get("dataset_id") or "").strip(),
        "config": str(entry.get("parquet_config") or "default"),
        "split": str(entry.get("parquet_split") or "train"),
        "field": str(entry.get("text_field") or "text"),
        "tier": "A",
        "license": str(entry.get("license") or ""),
        "rows": int(entry.get("num_rows") or 0),
        "downloads": int(entry.get("downloads") or 0),
        "last_modified": str(entry.get("last_modified") or ""),
        "stage": "stage1_base_pretrain",
        "domain": domain,
        "modality": DOMAIN_MODALITY.get(domain, "text"),
        "role": "train",
    }


def is_live_baseline(dataset_id: str) -> bool:
    return any(item["dataset"] == dataset_id for item in LIVE_BASELINE_MIX)


def add_verified_media_seeds(by_domain: dict) -> None:
    """Ensure each multimodal domain carries an inline-media seed dataset.

    The seed list only pins dataset coordinates; no licence is verified here,
    so entries carry ``license: unknown`` and ``license_verified: false``.
    """
    for seed in VERIFIED_MEDIA_SEEDS:
        domain = seed["domain"]
        existing = next(
            (r for r in by_domain.get(domain, []) if r.get("dataset") == seed["dataset"]),
            None)
        if existing is not None:
            existing["media_seed"] = True
            continue
        by_domain.setdefault(domain, []).append({
            "dataset": seed["dataset"],
            "config": seed["config"],
            "split": seed["split"],
            "field": seed["field"],
            "tier": seed["tier"],
            "license": "unknown",
            "license_verified": False,
            "rows": 0,
            "downloads": 0,
            "last_modified": "",
            "stage": seed["stage"],
            "domain": domain,
            "modality": DOMAIN_MODALITY.get(domain, "text"),
            "role": "train",
            "media_seed": True,
        })


def _http_json(url: str, token: str, timeout: int):
    headers = {"User-Agent": "WuBu-Data-Atlas/1.0", "Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def fetch_schema_block(dataset_id: str, config: str, split: str,
                       token: str, timeout: int) -> dict:
    """Fetch /info features + parquet footer schema and classify every column."""
    if media is None:
        return {}
    info_url = "https://datasets-server.huggingface.co/info?" + urllib.parse.urlencode(
        {"dataset": dataset_id})
    features = None
    actual_config = config
    try:
        info_payload = _http_json(info_url, token, timeout)
        dataset_info = info_payload.get("dataset_info") or {}
        if isinstance(dataset_info, dict) and dataset_info:
            if actual_config not in dataset_info:
                actual_config = next(iter(dataset_info.keys()))
            config_info = dataset_info.get(actual_config) or {}
            features = config_info.get("features")
    except Exception:
        features = None
    leaf_columns = []
    parquet_url = "https://datasets-server.huggingface.co/parquet?" + urllib.parse.urlencode(
        {"dataset": dataset_id})
    try:
        parquet_payload = _http_json(parquet_url, token, timeout)
        files = [f for f in (parquet_payload.get("parquet_files") or [])
                 if isinstance(f, dict) and f.get("url")]
        matching = [f for f in files if f.get("config") == actual_config
                    and f.get("split") == split]
        chosen = (matching or files or [None])[0]
        if chosen:
            footer = media.read_parquet_footer_schema(
                str(chosen["url"]), token, timeout)
            leaf_columns = footer.get("leaf_columns") or []
            actual_config = str(chosen.get("config") or actual_config)
    except Exception:
        leaf_columns = []
    return media.classify_parquet_features(features, leaf_columns)


def hydrate_schema(by_domain: dict, cache_path: str, timeout: int) -> dict:
    """Attach per-column modality + media codec to every atlas entry."""
    cache = load_json(cache_path, {}) or {}
    if not isinstance(cache, dict):
        cache = {}
    token, _source = read_token("")

    tasks = []
    seen = set()
    for domain in ALL_DOMAINS:
        for entry in by_domain.get(domain) or []:
            dataset_id = str(entry.get("dataset") or "")
            config = str(entry.get("config") or "default")
            key = f"{dataset_id}|{config}"
            if not dataset_id:
                continue
            entry["_schema_key"] = key
            if key in cache:
                continue
            if key in seen:
                continue
            seen.add(key)
            tasks.append((key, dataset_id, config, str(entry.get("split") or "train")))

    if tasks:
        workers = min(12, max(1, len(tasks)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(fetch_schema_block, dataset_id, config, split,
                            token, timeout): key
                for key, dataset_id, config, split in tasks
            }
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                try:
                    cache[key] = future.result()
                except Exception:
                    cache[key] = {}
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)) or ".", exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=1, sort_keys=True)
            handle.write("\n")

    for domain in ALL_DOMAINS:
        for entry in by_domain.get(domain) or []:
            block = cache.get(entry.pop("_schema_key", ""), {}) or {}
            columns = block.get("columns") or []
            entry["columns"] = columns
            entry["modalities"] = block.get("modalities") or []
            entry["media_columns"] = block.get("media_columns") or []
            entry["media_codecs"] = block.get("media_codecs") or []
            entry["pairing"] = block.get("pairing") or []
            entry["has_media"] = bool(block.get("has_media"))
            if domain in ("audio_speech", "vision_rgb", "video_omni"):
                expected = DOMAIN_MODALITY.get(domain)
                entry["media_verified"] = any(
                    c.get("modality") == expected for c in entry["media_columns"])
    return cache


def build_candidates(catalog: dict, search: dict, per_domain: int) -> dict:
    by_domain = {domain: [] for domain in ALL_DOMAINS}
    seen_global = set()
    catalog_datasets = catalog.get("datasets") or [] if isinstance(catalog, dict) else []

    for domain in CATALOG_DOMAINS:
        rows = []
        for entry in catalog_datasets:
            if not isinstance(entry, dict) or str(entry.get("domain")) != domain:
                continue
            dataset_id = str(entry.get("dataset_id") or "").strip()
            if not dataset_id or dataset_id in seen_global:
                continue
            if not license_is_permissive(entry.get("license")) and not is_live_baseline(dataset_id):
                continue
            rows.append(catalog_entry_to_atlas(entry, domain))
        rows.sort(key=lambda r: (not is_live_baseline(r["dataset"]),
                                 -tier_rank(r["tier"]), -r["downloads"], r["dataset"]))
        by_domain[domain].extend(rows[:per_domain])
        seen_global.update(r["dataset"] for r in rows[:per_domain])

    # knowledge/QA is derived from catalog knowledge datasets not already claimed.
    knowledge_rows = []
    for entry in catalog_datasets:
        if not isinstance(entry, dict):
            continue
        dataset_id = str(entry.get("dataset_id") or "").strip()
        if not dataset_id or dataset_id in seen_global:
            continue
        lower = dataset_id.lower()
        if not any(key in lower for key in KNOWLEDGE_KEYWORDS):
            continue
        if not license_is_permissive(entry.get("license")):
            continue
        knowledge_rows.append(catalog_entry_to_atlas(entry, "knowledge_qa"))
    knowledge_rows.sort(key=lambda r: (-tier_rank(r["tier"]), -r["downloads"], r["dataset"]))
    by_domain["knowledge_qa"].extend(knowledge_rows[:per_domain])
    seen_global.update(r["dataset"] for r in knowledge_rows[:per_domain])

    # Add crawl candidates into their mapped atlas domain.
    search_candidates = search.get("candidates") or [] if isinstance(search, dict) else []
    for entry in search_candidates:
        if not isinstance(entry, dict):
            continue
        domain = SEARCH_TO_ATLAS.get(str(entry.get("domain") or ""), "")
        dataset_id = str(entry.get("dataset_id") or "").strip()
        if not domain or not dataset_id or dataset_id in seen_global:
            continue
        item = candidate_to_atlas(entry, domain)
        if not item["dataset"]:
            continue
        by_domain[domain].append(item)
        seen_global.add(dataset_id)

    # Always include the current live baseline mix.
    for item in LIVE_BASELINE_MIX:
        domain = item["domain"]
        existing = next((r for r in by_domain[domain] if r["dataset"] == item["dataset"]), None)
        if existing is not None:
            existing["field"] = item["field"]
            existing["config"] = item["config"]
            existing["split"] = item["split"]
            existing["baseline"] = True
            existing["baseline_weight"] = item["weight"]
            continue
        entry = {
            "dataset": item["dataset"], "config": item["config"], "split": item["split"],
            "field": item["field"], "tier": "S", "license": "baseline",
            "rows": 0, "downloads": 0, "last_modified": "",
            "stage": "stage1_base_pretrain", "domain": domain,
            "modality": DOMAIN_MODALITY.get(domain, "text"), "role": "train",
            "baseline": True, "baseline_weight": item["weight"],
        }
        by_domain[domain].insert(0, entry)
        seen_global.add(item["dataset"])

    return by_domain


def val_offset_for(entry: dict) -> int:
    rows = int(entry.get("rows") or 0)
    if rows > 20000:
        return max(1000, rows - 2000)
    if rows > 2000:
        return max(1000, rows - 500)
    return 0


def fetch_val_shard(domain: str, candidates: list, val_dir: str, bytes_limit: int,
                    seed: int, timeout: int, refresh: bool) -> dict:
    os.makedirs(val_dir, exist_ok=True)
    path = os.path.join(val_dir, f"atlas_{domain}.txt")
    meta_path = os.path.join(val_dir, f"atlas_{domain}.json")
    if not refresh and os.path.isfile(path) and os.path.getsize(path) >= max(512, bytes_limit // 4):
        meta = load_json(meta_path, {}) or {}
        meta.setdefault("path", path)
        meta.setdefault("bytes", os.path.getsize(path))
        meta.setdefault("domain", domain)
        if "source_dataset" not in meta:
            meta["source_dataset"] = candidates[0]["dataset"] if candidates else ""
        return meta

    attempts = 0
    for entry in candidates[:6]:
        attempts += 1
        offset = val_offset_for(entry)
        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, "stream_parquet.py"),
            "--dataset", entry["dataset"],
            "--config", entry["config"],
            "--split", entry["split"],
            "--field", entry["field"],
            "--offset", str(offset),
            "--max-bytes", str(bytes_limit),
            "--seed", str(seed),
            "--out-file", path,
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=timeout)
        except Exception:
            continue
        if proc.returncode != 0:
            continue
        if os.path.isfile(path) and os.path.getsize(path) >= max(512, bytes_limit // 4):
            raw = open(path, "rb").read()
            meta = {
                "domain": domain,
                "path": path,
                "source_dataset": entry["dataset"],
                "config": entry["config"],
                "split": entry["split"],
                "field": entry["field"],
                "offset": offset,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "attempts": attempts,
            }
            with open(meta_path, "w", encoding="utf-8") as handle:
                json.dump(meta, handle, indent=1, sort_keys=True)
                handle.write("\n")
            return meta
    return {
        "domain": domain, "path": "", "source_dataset": "",
        "bytes": 0, "sha256": "", "attempts": attempts, "error": "no_streamable_val_dataset",
    }


def domain_datasets(atlas: dict, domain: str) -> list:
    out = []
    for stage, modalities in (atlas.get("domains", {}).get(domain) or {}).items():
        for modality, datasets in (modalities or {}).items():
            for entry in datasets or []:
                if entry.get("role", "train") == "train":
                    out.append(entry["dataset"])
    return out


def resolve_target_domains(target_id: str, area: str) -> list:
    lower = f"{target_id} {area}".lower()
    if "image" in lower and "cross_modal" not in lower:
        return ["vision_rgb"]
    if "video" in lower:
        return ["video_omni"]
    if "audio" in lower or "speech" in lower:
        return ["audio_speech"]
    if "cross_modal" in lower or "grokking" in lower:
        return ["vision_rgb", "video_omni", "audio_speech", "web_edu"]
    if "knowledge" in lower or "retrieval" in lower or "calibration" in lower:
        return ["knowledge_qa", "stem_books", "web_edu"]
    if "agentic" in lower or "tool" in lower:
        return ["agent_tool", "sft_rlvr", "code"]
    if "context" in lower or "output" in lower:
        return ["long_context"]
    if "capacity" in lower:
        return ["web_edu", "code", "math"]
    return ["web_edu", "code", "math", "synthetic_cot", "knowledge_qa"]


def build_data_paths(atlas: dict, targets_cfg: dict) -> tuple:
    goals = {}
    all_val = {domain: info.get("path", "") for domain, info in (atlas.get("val") or {}).items()
               if info.get("path")}
    for goal, domains in GOAL_DOMAINS.items():
        train = []
        for domain in domains:
            for ds in domain_datasets(atlas, domain):
                if ds not in train:
                    train.append(ds)
        eval_paths = [all_val[d] for d in domains if d in all_val]
        goals[goal] = {"domains": domains, "train": train, "eval": eval_paths,
                       "covered": bool(train and eval_paths)}

    target_paths = {}
    uncovered = []
    for target in (targets_cfg.get("targets") or []):
        if not isinstance(target, dict) or not target.get("id"):
            continue
        target_id = str(target["id"])
        area = str(target.get("area") or "")
        domains = resolve_target_domains(target_id, area)
        train = []
        for domain in domains:
            for ds in domain_datasets(atlas, domain):
                if ds not in train:
                    train.append(ds)
        eval_paths = [all_val[d] for d in domains if d in all_val]
        covered = bool(train and eval_paths)
        target_paths[target_id] = {
            "area": area, "domains": domains, "train": train, "eval": eval_paths,
            "covered": covered,
        }
        if not covered:
            uncovered.append(target_id)

    for goal, info in goals.items():
        if not info["covered"]:
            uncovered.append(goal)
    return {
        "schema": "wubu.data_paths/1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "atlas": "data/atlas/atlas.json",
        "goals": goals,
        "targets": target_paths,
        "uncovered": uncovered,
    }, uncovered


def queue_cards(uncovered: list, cards_path: str, targets_cfg: dict) -> int:
    cards = load_json(cards_path, [])
    if not isinstance(cards, list):
        cards = []
    existing_ids = {str(c.get("id")) for c in cards if isinstance(c, dict)}
    titles = {str(t.get("id")): str(t.get("title") or t.get("id"))
              for t in (targets_cfg.get("targets") or []) if isinstance(t, dict)}
    added = 0
    for item in uncovered:
        card_id = f"data-path-{item}"
        if card_id in existing_ids:
            continue
        cards.append({
            "id": card_id,
            "goal": item if item.startswith("G") and len(item) == 2 else "G1",
            "title": f"Wire train+eval data path for {item}: {titles.get(item, item)}",
            "task": (
                "Add training and held-out evaluation datasets to data/atlas/atlas.json, "
                "config/data_paths.json and a non-empty data/val/atlas_<domain>.txt shard "
                "so this goal/target has a measurable data path."
            ),
            "source": "scripts/build_data_atlas.py",
            "status": "open",
            "added": datetime.date.today().isoformat(),
        })
        existing_ids.add(card_id)
        added += 1
    os.makedirs(os.path.dirname(os.path.abspath(cards_path)) or ".", exist_ok=True)
    with open(cards_path, "w", encoding="utf-8") as handle:
        json.dump(cards, handle, indent=1)
        handle.write("\n")
    return added


def write_doc(path: str, atlas: dict, data_paths: dict, cards_added: int) -> None:
    lines = [
        "# WuBu Data Atlas",
        "",
        "`data/atlas/atlas.json` is the single source of truth: domain -> curriculum stage",
        "-> modality -> datasets with field mapping, quality tier and licence. "
        "`config/data_paths.json` maps every goal G1-G7 and every usable target in "
        "`config/usable_targets.json` to train and held-out evaluation data.",
        "",
        "## Domains",
        "",
        "| domain | modality | stages | datasets | media columns | val shard bytes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for domain in ALL_DOMAINS:
        stages = atlas.get("domains", {}).get(domain) or {}
        count = sum(len(v) for stage in stages.values() for v in stage.values())
        media_columns = sorted({
            f"{c.get('modality')}:{c.get('name')}"
            for stage in stages.values() for entries in stage.values()
            for entry in entries for c in (entry.get("media_columns") or [])
        })
        val = (atlas.get("val") or {}).get(domain) or {}
        lines.append(
            f"| {domain} | {DOMAIN_MODALITY.get(domain, 'text')} | {len(stages)} | "
            f"{count} | {', '.join(media_columns) or '-'} | {int(val.get('bytes') or 0)} |")
    lines.extend([
        "",
        "## Val shards",
        "",
        "Each domain has a real streamed held-out shard under `data/val/atlas_<domain>.txt` "
        "with provenance in the matching `.json` sidecar.",
        "",
        "## Multimodal columns",
        "",
        "Every atlas entry records a `columns` list (name, modality, role, nested, codec, "
        "sampling_rate, physical_type, paths) classified from the datasets-server `/info` "
        "features and the Parquet footer.  The footer is read over an HTTP Range request "
        "(`scripts/parquet_media.py`), so image/audio/video bytes stay inline and paired "
        "with captions, transcripts, emotion labels and timestamps in row order.",
        "",
        "`python3 scripts/stream_omni_parquet.py --atlas data/atlas/atlas.json "
        "--atlas-domains audio_speech,vision_rgb,video_omni --limit 3` streams the real "
        "media bytes as WBOF frames (MOD_IMAGE/MOD_RAW_AUDIO/MOD_VIDEO) through the "
        "shared encoder-decoder. Video shards need `--max-row-bytes` raised above the "
        "base64 row size. Text-only goals still use `stream_parquet.py --atlas`, which "
        "skips media-only entries.",
        "",
        "## Adaptive mixing (opt-in)",
        "",
        "`scripts/stream_parquet.py --atlas data/atlas/atlas.json --goal G1` reads the atlas "
        "and routes a floored per-domain mixture. Add `--atlas-mix-state data/atlas/mix_state.json` "
        "and `--atlas-feedback <feedback.jsonl>` to update weights from per-domain held-out loss "
        "improvement per token; per-dataset offsets stay resumable. The live daemon keeps its "
        "current four-dataset mix until a matched-token A/B wins overall held-out BPC.",
        "",
        "## Search crawl",
        "",
        "`python3 scripts/hf_parquet_search.py` re-runs the per-domain/parquet crawl, enriches "
        "candidates (licence, gating, rows, schema, text field, last-modified, streamability), "
        "skips gated/non-permissive rows, dedups near-duplicates, decontaminates 13-grams "
        "against every `data/val/` shard and appends new arrivals to "
        "`docs/HF_PARQUET_CHANGELOG.md`.",
        "",
        "## Code-cron",
        "",
        "`python3 scripts/data_cron.py --print-cron` prints the weekly crawl and daily BPC "
        "table entries. `--daily-bpc` appends measured per-domain BPC from "
        "`obj/gate/domain_bpc.json` into `docs/NOW.md` and never estimates missing values.",
        "",
        f"Uncovered data paths after this build: {len(data_paths.get('uncovered') or [])}. "
        f"Kanban cards added: {cards_added}.",
        "",
    ])
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="research/hf_parquet_mega_2000.json")
    parser.add_argument("--search", default="research/hf_parquet_search.json")
    parser.add_argument("--atlas", default="data/atlas/atlas.json")
    parser.add_argument("--data-paths", default="config/data_paths.json")
    parser.add_argument("--usable-targets", default="config/usable_targets.json")
    parser.add_argument("--val-dir", default="data/val")
    parser.add_argument("--val-bytes", type=int, default=8192)
    parser.add_argument("--val-seed", type=int, default=1729)
    parser.add_argument("--val-timeout", type=int, default=90)
    parser.add_argument("--refresh-val", action="store_true")
    parser.add_argument("--per-domain", type=int, default=8)
    parser.add_argument("--cards", default="research/math_cards_data.json")
    parser.add_argument("--doc", default="docs/DATA_ATLAS.md")
    parser.add_argument("--schema-cache", default="research/hf_parquet_schema_cache.json")
    parser.add_argument("--schema-timeout", type=int, default=12)
    parser.add_argument("--skip-schema", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    args = parser.parse_args()

    catalog = load_json(args.catalog, {}) or {}
    search = load_json(args.search, {}) or {}
    targets_cfg = load_json(args.usable_targets, {}) or {}
    by_domain = build_candidates(catalog, search, args.per_domain)
    add_verified_media_seeds(by_domain)
    if not args.skip_schema:
        hydrate_schema(by_domain, args.schema_cache, args.schema_timeout)

    atlas = {
        "schema": "wubu.data_atlas/1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "catalog_source": args.catalog,
        "search_source": args.search,
        "domains": {},
        "domain_modality": DOMAIN_MODALITY,
        "domain_floors": {domain: 0.02 for domain in ALL_DOMAINS},
        "baseline_mix": LIVE_BASELINE_MIX,
        "val": {},
    }

    total = 0
    for domain in ALL_DOMAINS:
        datasets = by_domain.get(domain) or []
        stages = {}
        for entry in datasets:
            stage = entry.get("stage") or "stage1_base_pretrain"
            modality = entry.get("modality") or DOMAIN_MODALITY.get(domain, "text")
            stages.setdefault(stage, {}).setdefault(modality, []).append(entry)
        atlas["domains"][domain] = stages
        total += len(datasets)

        if args.skip_val:
            val_meta = {"domain": domain, "path": "", "bytes": 0}
        else:
            val_meta = fetch_val_shard(domain, datasets, args.val_dir, args.val_bytes,
                                       args.val_seed, args.val_timeout, args.refresh_val)
        atlas["val"][domain] = val_meta
        if len(datasets) >= 2:
            print(f"[data_atlas] {domain}: {len(datasets)} datasets, val={val_meta.get('bytes', 0)}B",
                  file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.atlas)) or ".", exist_ok=True)
    with open(args.atlas, "w", encoding="utf-8") as handle:
        json.dump(atlas, handle, indent=1, sort_keys=True)
        handle.write("\n")

    data_paths, uncovered = build_data_paths(atlas, targets_cfg)
    os.makedirs(os.path.dirname(os.path.abspath(args.data_paths)) or ".", exist_ok=True)
    with open(args.data_paths, "w", encoding="utf-8") as handle:
        json.dump(data_paths, handle, indent=1, sort_keys=True)
        handle.write("\n")

    cards_added = queue_cards(uncovered, args.cards, targets_cfg)
    write_doc(args.doc, atlas, data_paths, cards_added)

    print(json.dumps({
        "atlas": args.atlas,
        "data_paths": args.data_paths,
        "domains": len(ALL_DOMAINS),
        "datasets": total,
        "val_shards": sum(1 for v in atlas["val"].values() if v.get("path")),
        "targets": len(data_paths["targets"]),
        "goals": len(data_paths["goals"]),
        "uncovered": len(uncovered),
        "cards_added": cards_added,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
