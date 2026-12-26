#!/usr/bin/env python3
"""
hf_omni_catalog.py -- WuBu Omni Hugging Face Parquet Streaming Basin Catalog.

Registry of live-verified, open, non-gated Hugging Face datasets streamed with
zero disk downloads. Two independent HTTP paths are exercised per basin:

  1. Raw Parquet HTTP Range reads against the resolved `datasets-server`
     Parquet URL (fetches only the PAR1 header window and footer window, never
     the full shard) -> measures real bytes/sec over the wire.
  2. `datasets-server` /rows JSON page stream -> decodes real rows, extracts
     text via the basin's schema-aware extractor.

Pure Python standard library: zero pip dependencies, zero local downloads,
zero API tokens, zero secrets.

Usage:
  python3 scripts/hf_omni_catalog.py --list
  python3 scripts/hf_omni_catalog.py --verify-basins
  python3 scripts/hf_omni_catalog.py --verify-basins --json /tmp/hf_omni_report.json
  python3 scripts/hf_omni_catalog.py --basin PleIAs/SYNTH --rows 8
  python3 scripts/hf_omni_catalog.py --basin PleIAs/SYNTH --rows 64 --text-only
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HF_API = "https://huggingface.co/api/datasets"

# Observable record of HTTP error-body read failures (never silently swallowed).
_HTTP_BODY_READ_FAILURES: list[dict] = []
DS_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = "WuBu-Omni-Catalog/1.0 (zero-download parquet range streamer)"

# ---------------------------------------------------------------------------
# Basin registry
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Basin:
    """One zero-download streaming basin on the Hugging Face Hub."""

    dataset: str
    config: str
    split: str
    domain: str
    weight: float
    quality: float = 1.0
    text_fields: tuple[str, ...] = ()
    messages_field: str = ""
    conversations_field: str = ""
    texts_field: str = ""
    responses_field: str = ""
    notes: str = ""


# Ordered broad-to-narrow: synthetic/reasoning, math, web, stem, code/agentic,
# alignment, multimodal, knowledge/eval.
BASINS: list[Basin] = [
    # ---- Synthetic & Reasoning / CoT / RL ---------------------------------
    Basin("PleIAs/SYNTH", "default", "train", "synthetic_reasoning", 1.6, 1.0,
          text_fields=("query", "synthetic_reasoning", "synthetic_answer"),
          notes="Pleias+AI-Alliance generalist synthetic reasoning corpus"),
    Basin("open-thoughts/OpenThoughts-114k", "default", "train", "reasoning_cot", 1.5, 1.0,
          conversations_field="conversations",
          notes="OpenThoughts long-CoT reasoning traces"),
    Basin("bespokelabs/Bespoke-Stratos-17k", "default", "train", "reasoning_cot", 1.5, 1.0,
          conversations_field="conversations",
          notes="Bespoke-Stratos distilled reasoning traces"),
    Basin("Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B", "default", "train",
          "reasoning_cot", 1.4, 1.0, text_fields=("instruction", "response"),
          notes="Magpie reasoning-v2 CoT from DeepSeek-R1 distills"),
    Basin("Magpie-Align/Magpie-Pro-300K-Filtered", "default", "train", "reasoning_cot", 1.2, 1.0,
          conversations_field="conversations",
          notes="Magpie-Pro filtered instruction+reasoning"),
    Basin("facebook/natural_reasoning", "default", "train", "reasoning_rl", 1.3, 1.0,
          text_fields=("question", "reference_answer"),
          responses_field="responses",
          notes="NaturalReasoning multi-model reasoning responses"),
    # ---- Math & STEM reasoning --------------------------------------------
    Basin("open-r1/OpenR1-Math-220k", "default", "train", "math_reasoning", 1.5, 1.0,
          text_fields=("problem", "solution", "answer"),
          notes="OpenR1 math 220k verified CoT"),
    Basin("open-r1/OpenR1-Math-Raw", "default", "train", "math_reasoning", 1.3, 1.0,
          text_fields=("problem", "solution"),
          notes="OpenR1 raw math generations"),
    Basin("project-numina/NuminaMath-CoT", "default", "train", "math_reasoning", 1.5, 1.0,
          text_fields=("problem", "solution"),
          notes="NuminaMath-CoT (renamed from AI-MO/NuminaMath-CoT)"),
    Basin("project-numina/NuminaMath-1.5", "default", "train", "math_reasoning", 1.5, 1.0,
          text_fields=("problem", "solution", "answer"),
          notes="NuminaMath 1.5"),
    Basin("agentica-org/DeepScaleR-Preview-Dataset", "default", "train", "math_reasoning", 1.4, 1.0,
          text_fields=("problem", "solution"),
          notes="DeepScaleR long-CoT math"),
    Basin("nvidia/OpenMathReasoning", "default", "cot", "math_reasoning", 1.4, 1.0,
          text_fields=("problem", "generated_solution"),
          notes="NVIDIA OpenMathReasoning CoT"),
    Basin("nvidia/OpenMathInstruct-2", "default", "train_1M", "math_reasoning", 1.4, 1.0,
          text_fields=("problem", "generated_solution"),
          notes="NVIDIA OpenMathInstruct-2 (1M)"),
    Basin("TIGER-Lab/MathInstruct", "default", "train", "math_reasoning", 1.2, 1.0,
          text_fields=("instruction", "output"),
          notes="TIGER-Lab MathInstruct"),
    Basin("TIGER-Lab/WebInstructSub", "default", "train", "math_reasoning", 1.2, 1.0,
          text_fields=("question", "answer"),
          notes="WebInstructSub web-mined STEM"),
    Basin("TIGER-Lab/WebInstruct-verified", "default", "train", "math_reasoning", 1.3, 1.0,
          text_fields=("question", "answer"),
          notes="WebInstruct verified subset"),
    Basin("meta-math/MetaMathQA", "default", "train", "math_reasoning", 1.1, 1.0,
          text_fields=("query", "response"),
          notes="MetaMathQA augmented math"),
    Basin("microsoft/orca-math-word-problems-200k", "default", "train", "math_reasoning", 1.2, 1.0,
          text_fields=("question", "answer"),
          notes="Orca-Math 200k word problems"),
    Basin("openai/gsm8k", "main", "train", "math_reasoning", 1.1, 1.0,
          text_fields=("question", "answer"),
          notes="GSM8K grade-school math"),
    Basin("HuggingFaceH4/MATH-500", "default", "test", "math_reasoning", 0.9, 1.0,
          text_fields=("problem", "solution"),
          notes="MATH-500 held-out evaluation"),
    # ---- Web & knowledge pretraining --------------------------------------
    Basin("HuggingFaceFW/fineweb-edu", "default", "train", "web_pretrain", 1.5, 1.0,
          text_fields=("text",),
          notes="FineWeb-Edu educational web pretraining"),
    Basin("HuggingFaceFW/fineweb-2", "deu_Latn", "train", "web_pretrain", 1.2, 1.0,
          text_fields=("text",),
          notes="FineWeb-2 multilingual web corpus (deu_Latn shard)"),
    Basin("HuggingFaceFW/finepdfs", "eng_Latn", "train", "web_pretrain", 1.1, 1.0,
          text_fields=("text",),
          notes="FinePDFs English PDF text"),
    Basin("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "web_pretrain", 1.2, 1.0,
          text_fields=("text",),
          notes="SmolLM-Corpus Cosmopedia-v2 synthetic textbooks"),
    Basin("HuggingFaceTB/cosmopedia", "auto_math_text", "train", "web_pretrain", 1.1, 1.0,
          text_fields=("text",),
          notes="Cosmopedia auto-math-text"),
    Basin("allenai/c4", "en", "train", "web_pretrain", 1.0, 1.0,
          text_fields=("text",),
          notes="C4 English cleaned web"),
    Basin("mlfoundations/dclm-baseline-1.0", "default", "train", "web_pretrain", 1.2, 1.0,
          text_fields=("text",),
          notes="DCLM baseline-1.0 web corpus"),
    Basin("DKYoon/SlimPajama-6B", "default", "train", "web_pretrain", 1.0, 1.0,
          text_fields=("text",),
          notes="SlimPajama 6B sample"),
    # ---- STEM -------------------------------------------------------------
    Basin("open-web-math/open-web-math", "default", "train", "stem", 1.3, 1.0,
          text_fields=("text",),
          notes="OpenWebMath CC math web text"),
    Basin("HuggingFaceTB/finemath", "finemath-3plus", "train", "stem", 1.3, 1.0,
          text_fields=("text",),
          notes="FineMath-3+ educational math web"),
    Basin("nvidia/OpenScience", "OS-Q2.5-32B-10", "train", "stem", 1.2, 1.0,
          text_fields=("input", "output"),
          notes="NVIDIA OpenScience synthetic STEM"),
    # ---- Code & Agentic / Tool-Use ----------------------------------------
    Basin("codeparrot/codeparrot-clean", "default", "train", "code_agentic", 1.2, 1.0,
          text_fields=("content",),
          notes="CodeParrot cleaned Python code"),
    Basin("openai/openai_humaneval", "openai_humaneval", "test", "code_agentic", 0.9, 1.0,
          text_fields=("prompt", "canonical_solution"),
          notes="HumanEval Python coding benchmark"),
    Basin("open-r1/codeforces-cots", "solutions", "train", "code_agentic", 1.3, 1.0,
          text_fields=("prompt", "generation"),
          notes="Codeforces long-CoT competitive programming"),
    Basin("SWE-bench/SWE-bench", "default", "test", "code_agentic", 1.1, 1.0,
          text_fields=("problem_statement", "patch"),
          notes="SWE-bench issue+patch"),
    Basin("SWE-bench/SWE-smith", "default", "train", "code_agentic", 1.2, 1.0,
          text_fields=("problem_statement", "patch"),
          notes="SWE-smith synthetic repo tasks"),
    Basin("SWE-Gym/SWE-Gym", "default", "train", "code_agentic", 1.2, 1.0,
          text_fields=("problem_statement", "patch"),
          notes="SWE-Gym agentic repo tasks"),
    Basin("glaiveai/glaive-function-calling-v2", "default", "train", "tool_use", 1.2, 1.0,
          text_fields=("system", "chat"),
          notes="Glaive function-calling v2"),
    Basin("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train",
          "tool_use", 1.2, 1.0, conversations_field="conversations",
          notes="Hermes function-calling v1"),
    # ---- Alignment / SFT / preference -------------------------------------
    Basin("HuggingFaceTB/smoltalk", "all", "train", "alignment", 1.2, 1.0,
          messages_field="messages",
          notes="SmolTalk SFT mixture"),
    Basin("HuggingFaceH4/ultrafeedback_binarized", "default", "train_prefs", "alignment", 1.1, 1.0,
          messages_field="messages",
          notes="UltraFeedback binarized preferences"),
    Basin("HuggingFaceH4/ultrachat_200k", "default", "train_sft", "alignment", 1.1, 1.0,
          messages_field="messages",
          notes="UltraChat 200k SFT"),
    # ---- Multimodal (text-bearing fields; images/audio addressed by URL) ---
    Basin("HuggingFaceM4/the_cauldron", "ai2d", "train", "multimodal", 1.1, 1.0,
          texts_field="texts",
          notes="The Cauldron AI2D diagram QA (cached image URLs)"),
    Basin("HuggingFaceM4/FineVision", "CoSyn_400k_chart", "train", "multimodal", 1.1, 1.0,
          texts_field="texts",
          notes="FineVision CoSyn chart reasoning (cached image URLs)"),
    Basin("lmms-lab/LLaVA-OneVision-Data", "CLEVR-Math(MathV360K)", "train", "multimodal", 1.0, 1.0,
          conversations_field="conversations",
          notes="LLaVA-OneVision CLEVR-Math visual QA"),
    Basin("PleIAs/SYNTH-OCR", "default", "train", "multimodal", 1.2, 1.0,
          text_fields=("text",),
          notes="SYNTH-OCR multilingual scanned-document OCR"),
    Basin("openslr/librispeech_asr", "all", "train.clean.100", "multimodal", 1.0, 1.0,
          text_fields=("text",),
          notes="LibriSpeech ASR transcripts (audio via cached URL)"),
    # ---- Knowledge / evaluation -------------------------------------------
    Basin("cais/mmlu", "abstract_algebra", "test", "knowledge_eval", 0.8, 1.0,
          text_fields=("question",),
          notes="MMLU abstract_algebra evaluation"),
    Basin("allenai/ai2_arc", "ARC-Challenge", "train", "knowledge_eval", 0.9, 1.0,
          text_fields=("question",),
          notes="AI2 ARC-Challenge science QA"),
    Basin("Salesforce/wikitext", "wikitext-103-raw-v1", "test", "knowledge_eval", 0.9, 1.0,
          text_fields=("text",),
          notes="WikiText-103 raw evaluation"),
]

BASINS_BY_ID = {b.dataset: b for b in BASINS}
REQUIRED_BASIN = "PleIAs/SYNTH"

# Weighted multi-basin streaming profiles consumed by wubu_daemon.sh.
# Every dataset here is a live-verified member of BASINS above.
STREAM_PROFILES: dict[str, tuple[tuple[str, float], ...]] = {
    "default": (
        ("HuggingFaceFW/fineweb-edu", 0.40),
        ("PleIAs/SYNTH", 0.25),
        ("codeparrot/codeparrot-clean", 0.20),
        ("open-r1/OpenR1-Math-220k", 0.15),
    ),
}


def stream_field(basin: Basin) -> str:
    """Pick the first text field that stream_parquet.py can resolve."""
    for name in basin.text_fields:
        if name in ("text", "content", "document", "markdown"):
            return name
    if basin.text_fields:
        return basin.text_fields[0]
    return "text"


def stream_profile_specs(profile: str = "default") -> list[dict]:
    """Return --mix-spec compatible source dicts for a catalog profile."""
    entries = STREAM_PROFILES.get(profile)
    if not entries:
        raise KeyError(f"unknown stream profile: {profile}")
    specs = []
    for dataset, weight in entries:
        basin = BASINS_BY_ID[dataset]
        specs.append({
            "dataset": basin.dataset,
            "config": basin.config,
            "split": basin.split,
            "field": stream_field(basin),
            "weight": weight,
            "domain": basin.domain,
        })
    return specs


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib, retry with backoff, Range-capable)
# ---------------------------------------------------------------------------
def _request(url: str, headers: dict | None = None, timeout: float = 30.0) -> tuple[int, dict, bytes]:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        body = b""
        try:
            body = exc.read()
        except (OSError, ValueError) as read_exc:
            _HTTP_BODY_READ_FAILURES.append(
                {"status": exc.code, "url": url, "error": repr(read_exc)})
            sys.stderr.write(
                "[hf_omni_catalog] HTTP %s body read failed for %s: %r\n"
                % (exc.code, url, read_exc)
            )
        return exc.code, dict(exc.headers.items()) if exc.headers else {}, body


def fetch_bytes(url: str, headers: dict | None = None, timeout: float = 30.0,
                max_retries: int = 4) -> tuple[bytes, dict, float]:
    """Fetch bytes with full-jitter exponential backoff on transient errors."""
    last: Exception | None = None
    for attempt in range(max_retries):
        started = time.perf_counter()
        try:
            status, resp_headers, body = _request(url, headers=headers, timeout=timeout)
            if status == 200 or status == 206:
                return body, resp_headers, time.perf_counter() - started
            if status in (429, 500, 502, 503, 504):
                last = RuntimeError(f"HTTP {status}")
            else:
                raise RuntimeError(f"HTTP {status}: {body[:200].decode('utf-8', 'replace')}")
        except RuntimeError:
            raise
        except Exception as exc:  # network / timeout
            last = exc
        if attempt + 1 < max_retries:
            delay = min(8.0, 0.35 * (2.0 ** attempt)) + 0.05 * ((attempt * 37) % 11) / 11.0
            time.sleep(delay)
    raise RuntimeError(f"request failed after {max_retries} retries: {last}")


def fetch_json(url: str, timeout: float = 30.0) -> dict:
    body, _, _ = fetch_bytes(url, timeout=timeout)
    return json.loads(body.decode("utf-8"))


# ---------------------------------------------------------------------------
# Schema-aware text extraction
# ---------------------------------------------------------------------------
def _iter_message_text(items) -> list[str]:
    out: list[str] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, str):
            if item.strip():
                out.append(item)
            continue
        if not isinstance(item, dict):
            continue
        role = item.get("role") or item.get("from") or item.get("author") or ""
        content = item.get("content")
        if content is None:
            content = item.get("value")
        if content is None:
            content = item.get("text")
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", "")) if isinstance(part, dict) else str(part)
                                for part in content)
        if isinstance(content, str) and content.strip():
            out.append(f"{role}: {content}" if role else content)
    return out


def _iter_texts_field(items) -> list[str]:
    out: list[str] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            for key in ("user", "assistant", "system", "content", "text"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    out.append(f"{key}: {val}")
    return out


def extract_text(row: dict, basin: Basin) -> str:
    """Extract a training text payload from a decoded row."""
    parts: list[str] = []
    for field in basin.text_fields:
        val = row.get(field)
        if isinstance(val, str) and val.strip():
            parts.append(val)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            parts.append(str(val))
    if basin.messages_field:
        parts.extend(_iter_message_text(row.get(basin.messages_field)))
    if basin.conversations_field:
        parts.extend(_iter_message_text(row.get(basin.conversations_field)))
    if basin.texts_field:
        parts.extend(_iter_texts_field(row.get(basin.texts_field)))
    if basin.responses_field:
        parts.extend(_iter_message_text([
            {"role": r.get("response_model", "response"), "content": r.get("response", "")}
            for r in (row.get(basin.responses_field) or []) if isinstance(r, dict)
        ]))
    return "\n\n".join(p for p in parts if p and p.strip())


# ---------------------------------------------------------------------------
# Zero-download Parquet streaming
# ---------------------------------------------------------------------------
_PARQUET_INDEX: dict[str, list[dict]] = {}
_PARQUET_LOCK = threading.Lock()


def resolve_parquet_files(dataset: str, config: str, split: str) -> list[dict]:
    """Resolve Parquet shard URLs via datasets-server. Cached per dataset."""
    with _PARQUET_LOCK:
        files = _PARQUET_INDEX.get(dataset)
    if files is None:
        payload = fetch_json(f"{DS_SERVER}/parquet?dataset={urllib.parse.quote(dataset, safe='')}")
        if "parquet_files" not in payload:
            raise RuntimeError(f"parquet index missing for {dataset}: {str(payload)[:200]}")
        files = payload["parquet_files"]
        with _PARQUET_LOCK:
            _PARQUET_INDEX[dataset] = files
    matched = [f for f in files if f.get("config") == config and f.get("split") == split]
    if not matched:
        raise RuntimeError(
            f"no parquet shards for {dataset} config={config} split={split} "
            f"(available={sorted({f.get('config') for f in files})[:5]})"
        )
    return matched


def range_read(url: str, offset: int, length: int, timeout: float = 30.0) -> tuple[bytes, dict, float]:
    """HTTP Range GET. Never downloads the full shard."""
    headers = {
        "Range": f"bytes={offset}-{offset + length - 1}",
        "Accept-Encoding": "identity",
    }
    return fetch_bytes(url, headers=headers, timeout=timeout)


def probe_parquet_range(url: str, size: int, range_bytes: int) -> dict:
    """Verify Parquet magic via header + footer range reads and measure throughput."""
    head_n = min(range_bytes, size)
    foot_n = min(65536, size - head_n) if size > head_n else 64
    t0 = time.perf_counter()
    head, head_resp, _ = range_read(url, 0, head_n)
    foot_offset = max(0, size - foot_n)
    foot, foot_resp, _ = range_read(url, foot_offset, foot_n)
    elapsed = time.perf_counter() - t0
    total_bytes = len(head) + len(foot)
    if not head.startswith(b"PAR1"):
        raise RuntimeError(f"parquet header magic invalid: {head[:4]!r}")
    if not foot.endswith(b"PAR1"):
        raise RuntimeError(f"parquet footer magic invalid: {foot[-4:]!r}")
    if head_resp.get("Content-Range", "").startswith("bytes "):
        if not head_resp.get("Content-Range", "").endswith(f"/{size}"):
            raise RuntimeError(f"unexpected Content-Range: {head_resp.get('Content-Range')}")
    return {
        "parquet_url": url,
        "parquet_size_bytes": size,
        "range_head_bytes": len(head),
        "range_footer_bytes": len(foot),
        "range_total_bytes": total_bytes,
        "range_seconds": round(elapsed, 6),
        "bytes_per_sec": round(total_bytes / elapsed, 1) if elapsed > 0 else 0.0,
        "header_magic": head[:4].decode("ascii", "replace"),
        "footer_magic": foot[-4:].decode("ascii", "replace"),
    }


def fetch_rows(dataset: str, config: str, split: str, offset: int = 0,
               length: int = 2, timeout: float = 40.0) -> dict:
    """Stream decoded rows from datasets-server (server-side Parquet reader)."""
    query = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    return fetch_json(f"{DS_SERVER}/rows?{query}", timeout=timeout)


def iter_basin_rows(basin: Basin, limit: int, offset: int = 0, page_size: int = 20):
    """Generator yielding (text, row_index) for a basin, zero disk writes."""
    emitted = 0
    cursor = offset
    while emitted < limit:
        page = min(page_size, limit - emitted)
        payload = fetch_rows(basin.dataset, basin.config, basin.split, cursor, page)
        rows = payload.get("rows", [])
        if not rows:
            break
        for entry in rows:
            row = entry.get("row", {})
            yield extract_text(row, basin), cursor + emitted
            emitted += 1
            if emitted >= limit:
                break
        cursor += len(rows)


# ---------------------------------------------------------------------------
# Live verification
# ---------------------------------------------------------------------------
def verify_basin(basin: Basin, rows: int, range_bytes: int, timeout: float) -> dict:
    result: dict = {
        "dataset": basin.dataset,
        "config": basin.config,
        "split": basin.split,
        "domain": basin.domain,
        "weight": basin.weight,
        "quality": basin.quality,
        "status": "ok",
    }
    try:
        files = resolve_parquet_files(basin.dataset, basin.config, basin.split)
        chosen = files[0]
        result["parquet_files"] = len(files)
        result["parquet_filename"] = chosen.get("filename")
        result.update(probe_parquet_range(chosen["url"], int(chosen["size"]), range_bytes))
        payload = fetch_rows(basin.dataset, basin.config, basin.split, 0, rows, timeout=timeout)
        entries = payload.get("rows", [])
        if not entries:
            raise RuntimeError("rows endpoint returned 0 rows")
        texts = [extract_text(e.get("row", {}), basin) for e in entries]
        non_empty = [t for t in texts if t.strip()]
        if not non_empty:
            raise RuntimeError("extractor produced 0 non-empty texts")
        result["rows_fetched"] = len(entries)
        result["rows_non_empty"] = len(non_empty)
        result["num_rows_total"] = payload.get("num_rows_total")
        result["text_chars"] = sum(len(t) for t in non_empty)
        result["text_chars_sample"] = len(non_empty[0])
        result["text_preview"] = " ".join(non_empty[0].split())[:160]
        result["columns"] = sorted(entries[0].get("row", {}).keys())
    except Exception as exc:  # recorded, verification fails hard below
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def verify_basins(basins: list[Basin], rows: int, range_bytes: int, timeout: float,
                  workers: int) -> list[dict]:
    results: list[dict] = []
    width = max(len(b.dataset) for b in basins)
    lock = threading.Lock()
    done = 0

    def run(basin: Basin) -> dict:
        nonlocal done
        res = verify_basin(basin, rows, range_bytes, timeout)
        with lock:
            done += 1
            if res["status"] == "ok":
                print(f"[OK]  {done:>3}/{len(basins)} {basin.dataset:<{width}} "
                      f"{res['domain']:<20} rows={res['rows_fetched']} "
                      f"chars={res['text_chars']} parquet={res['range_total_bytes']}B "
                      f"{res['bytes_per_sec']:,.0f} B/s", flush=True)
            else:
                print(f"[ERR] {done:>3}/{len(basins)} {basin.dataset:<{width}} {res['error']}", flush=True)
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for res in pool.map(run, basins):
            results.append(res)
    return results


def print_summary(results: list[dict]) -> None:
    ok = [r for r in results if r["status"] == "ok"]
    err = [r for r in results if r["status"] != "ok"]
    domains = collections.Counter(r["domain"] for r in ok)
    total_bytes = sum(r["range_total_bytes"] for r in ok)
    total_secs = sum(r["range_seconds"] for r in ok)
    total_rows = sum(r["rows_fetched"] for r in ok)
    print("\n=== HF Omni Catalog live verification ===")
    print(f"basins registered : {len(results)}")
    print(f"basins verified   : {len(ok)}")
    print(f"basins failed     : {len(err)}")
    print(f"domains covered   : {len(domains)} -> " +
          ", ".join(f"{d}={n}" for d, n in sorted(domains.items())))
    print(f"rows decoded live : {total_rows}")
    print(f"parquet bytes read: {total_bytes} (range-only, zero full downloads)")
    print(f"aggregate wire    : {(total_bytes / total_secs):,.1f} B/s over {total_secs:.3f}s")
    print(f"required basin    : {REQUIRED_BASIN} -> "
          f"{'VERIFIED' if any(r['dataset'] == REQUIRED_BASIN and r['status'] == 'ok' for r in ok) else 'MISSING'}")
    if err:
        for r in err:
            print(f"  FAILED {r['dataset']}: {r['error']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_list() -> int:
    print(f"{'dataset':<62} {'config':<20} {'split':<14} {'domain':<20} {'weight':>6} {'quality':>7}")
    print("-" * 138)
    for b in BASINS:
        print(f"{b.dataset:<62} {b.config:<20} {b.split:<14} {b.domain:<20} "
              f"{b.weight:>6.2f} {b.quality:>7.2f}")
    domains = collections.Counter(b.domain for b in BASINS)
    print(f"\nTotal basins: {len(BASINS)} across {len(domains)} domains")
    return 0


def cmd_stream(dataset: str, rows: int, offset: int, text_only: bool) -> int:
    basin = BASINS_BY_ID.get(dataset)
    if basin is None:
        print(f"unknown basin: {dataset} (use --list)", file=sys.stderr)
        return 2
    for idx, (text, row_index) in enumerate(iter_basin_rows(basin, rows, offset)):
        if text_only:
            sys.stdout.write(text + "\n")
        else:
            sys.stdout.write(f"[{row_index}] ({(text.split(chr(10))[0] or '')[:100]})\n")
        if (idx + 1) % 10 == 0:
            sys.stdout.flush()
    sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WuBu Omni HF Parquet streaming basin catalog")
    ap.add_argument("--list", action="store_true", help="list the verified basin registry")
    ap.add_argument("--verify-basins", action="store_true",
                    help="live-verify every basin (Parquet range bytes + decoded rows)")
    ap.add_argument("--basin", default="", help="stream one basin by dataset id")
    ap.add_argument("--rows", type=int, default=2, help="rows to decode per basin")
    ap.add_argument("--offset", type=int, default=0, help="row offset for streaming")
    ap.add_argument("--text-only", action="store_true", help="emit extracted text only")
    ap.add_argument("--range-bytes", type=int, default=65536,
                    help="Parquet header range window in bytes")
    ap.add_argument("--workers", type=int, default=4, help="concurrent verification workers")
    ap.add_argument("--timeout", type=float, default=30.0, help="per-request timeout in seconds")
    ap.add_argument("--json", default="", help="write the verification report as JSON to this path")
    ap.add_argument("--domain", default="", help="restrict --verify-basins to one domain")
    ap.add_argument("--mix-profile", default="",
                    help="emit the catalog-weighted mix as JSON for stream_parquet --mix-spec")
    args = ap.parse_args(argv)

    if args.mix_profile:
        try:
            print(json.dumps(stream_profile_specs(args.mix_profile)))
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    if args.list:
        return cmd_list()
    if args.basin:
        return cmd_stream(args.basin, args.rows, args.offset, args.text_only)
    if args.verify_basins:
        selected = [b for b in BASINS if not args.domain or b.domain == args.domain]
        if not selected:
            print(f"no basins for domain {args.domain!r}", file=sys.stderr)
            return 2
        print(f"Verifying {len(selected)} HF basins live (zero disk downloads mode)...", flush=True)
        results = verify_basins(selected, args.rows, args.range_bytes, args.timeout, args.workers)
        print_summary(results)
        if args.json:
            report = {
                "generated_at_unix": int(time.time()),
                "basins_registered": len(results),
                "basins_verified": sum(1 for r in results if r["status"] == "ok"),
                "basins_failed": sum(1 for r in results if r["status"] != "ok"),
                "required_basin": REQUIRED_BASIN,
                "required_basin_verified": any(
                    r["dataset"] == REQUIRED_BASIN and r["status"] == "ok" for r in results),
                "results": results,
            }
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            print(f"wrote {args.json}")
        failed = [r for r in results if r["status"] != "ok"]
        required_ok = any(r["dataset"] == REQUIRED_BASIN and r["status"] == "ok" for r in results)
        if failed or not required_ok:
            return 1
        if len([r for r in results if r["status"] == "ok"]) < 15:
            print("ERROR: fewer than 15 basins verified", file=sys.stderr)
            return 1
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
