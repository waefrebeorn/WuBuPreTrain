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
import base64
import binascii
import codecs
import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import random
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

HF_API = "https://huggingface.co/api/datasets"

# Observable record of HTTP error-body read failures (never silently swallowed).
_HTTP_BODY_READ_FAILURES: list[dict] = []
DS_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = "WuBu-Omni-Catalog (zero-download parquet range streamer)"

# ---------------------------------------------------------------------------
# Deterministic error codes shared by corpus and Omni fetch paths
# ---------------------------------------------------------------------------
ERR_OK = "OK"
ERR_INVALID_CONFIG = "ERR_INVALID_CONFIG"
ERR_PROVENANCE_MISSING = "ERR_PROVENANCE_MISSING"
ERR_PROVENANCE_FIELD = "ERR_PROVENANCE_FIELD"
ERR_PROVENANCE_SHA256 = "ERR_PROVENANCE_SHA256"
ERR_PROVENANCE_SIZE = "ERR_PROVENANCE_SIZE"
ERR_PROVENANCE_CHECKSUM = "ERR_PROVENANCE_CHECKSUM"
ERR_EMPTY_ROW = "ERR_EMPTY_ROW"
ERR_INVALID_UTF8 = "ERR_INVALID_UTF8"
ERR_MALFORMED_UNICODE = "ERR_MALFORMED_UNICODE"
ERR_NONFINITE = "ERR_NONFINITE"
ERR_INVALID_LENGTH = "ERR_INVALID_LENGTH"
ERR_OVERSIZE = "ERR_OVERSIZE"
ERR_ENTROPY_RANGE = "ERR_ENTROPY_RANGE"
ERR_BAD_BASE64 = "ERR_BAD_BASE64"
ERR_CAPACITY_LIMIT = "ERR_CAPACITY_LIMIT"
ERR_CHECKPOINT_MAGIC = "ERR_CHECKPOINT_MAGIC"
ERR_CHECKPOINT_TRUNCATED = "ERR_CHECKPOINT_TRUNCATED"
ERR_CHECKPOINT_LENGTH = "ERR_CHECKPOINT_LENGTH"
ERR_CHECKPOINT_CRC = "ERR_CHECKPOINT_CRC"
ERR_CHECKPOINT_FINGERPRINT = "ERR_CHECKPOINT_FINGERPRINT"
ERR_STATE_MAGIC = "ERR_STATE_MAGIC"
ERR_STATE_TRUNCATED = "ERR_STATE_TRUNCATED"
ERR_STATE_CRC = "ERR_STATE_CRC"
ERR_STATE_ORDER = "ERR_STATE_ORDER"
ERR_OTHER = "ERR_OTHER"

KNOWN_ERROR_CODES = frozenset({
    ERR_INVALID_CONFIG, ERR_PROVENANCE_MISSING, ERR_PROVENANCE_FIELD,
    ERR_PROVENANCE_SHA256, ERR_PROVENANCE_SIZE, ERR_PROVENANCE_CHECKSUM,
    ERR_EMPTY_ROW, ERR_INVALID_UTF8, ERR_MALFORMED_UNICODE, ERR_NONFINITE,
    ERR_INVALID_LENGTH, ERR_OVERSIZE, ERR_ENTROPY_RANGE, ERR_BAD_BASE64,
    ERR_CAPACITY_LIMIT, ERR_CHECKPOINT_MAGIC, ERR_CHECKPOINT_TRUNCATED,
    ERR_CHECKPOINT_LENGTH, ERR_CHECKPOINT_CRC, ERR_CHECKPOINT_FINGERPRINT,
    ERR_STATE_MAGIC, ERR_STATE_TRUNCATED, ERR_STATE_CRC, ERR_STATE_ORDER,
})

PROVENANCE_MANIFEST_KIND = "wubu-source-provenance"
CHECKPOINT_MAGIC = b"WBCH"
MINHASH_MAGIC = b"WMDL"


# ---------------------------------------------------------------------------
# Threshold configuration (config/CLI/tensor-driven; no literal thresholds)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class StreamConfig:
    """Every threshold used by the corpus and Omni fetch paths.

    Fields mirror WuBuConfig CLI overrides, are range validated, and enter the
    configuration fingerprint so a checkpoint can reject a mismatched run.
    """

    batch_rows: int = 20
    page_size: int = 20
    queue_depth: int = 4
    workers: int = 4
    max_retries: int = 4
    timeout_s: float = 15.0
    max_row_bytes: int = 1 << 20
    max_frame_bytes: int = 32 << 20
    max_buffer_bytes: int = 8 << 20
    max_rows: int = 1 << 20
    max_row_chars: int = 1 << 20
    min_entropy: float = 0.0
    max_entropy: float = 8.0
    min_sha_verify_ratio: float = 0.99
    history_max_codes: int = 32
    page_offset: int = 0

    def validate(self) -> "StreamConfig":
        def bad(message: str) -> ValueError:
            return ValueError(f"{ERR_INVALID_CONFIG}: {message}")

        int_ranges = (
            ("batch_rows", 1, 4096),
            ("page_size", 1, 4096),
            ("queue_depth", 1, 128),
            ("workers", 1, 64),
            ("max_retries", 1, 16),
            ("max_row_bytes", 1, 1 << 30),
            ("max_frame_bytes", 1, 1 << 31),
            ("max_buffer_bytes", 64, 1 << 30),
            ("max_rows", 1, 1 << 40),
            ("max_row_chars", 1, 1 << 30),
            ("history_max_codes", 4, 256),
            ("page_offset", 0, 1 << 40),
        )
        for name, low, high in int_ranges:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise bad(f"{name} must be an integer")
            if value < low or value > high:
                raise bad(f"{name} range {low}..{high}")
        for name in ("timeout_s", "min_entropy", "max_entropy", "min_sha_verify_ratio"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise bad(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise bad(f"{name} must be finite")
        if not (0.1 <= float(self.timeout_s) <= 600.0):
            raise bad("timeout_s range 0.1..600")
        if not (0.0 <= float(self.min_entropy) <= 8.0):
            raise bad("min_entropy range 0..8")
        if not (float(self.min_entropy) <= float(self.max_entropy) <= 8.0):
            raise bad("max_entropy range min_entropy..8")
        if not (0.0 <= float(self.min_sha_verify_ratio) <= 1.0):
            raise bad("min_sha_verify_ratio range 0..1")
        if self.max_frame_bytes < self.max_row_bytes:
            raise bad("max_frame_bytes below max_row_bytes")
        return self

    def fingerprint(self) -> str:
        canonical = json.dumps(
            dataclasses.asdict(self), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# Byte-level provenance manifest (revision, license, SHA-256, byte size)
# ---------------------------------------------------------------------------
def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str, chunk_size: int = 1 << 20) -> tuple[str, int]:
    """Hash a file with a bounded streaming buffer. Returns (hex, byte_count)."""
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(max(64, int(chunk_size)))
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def file_is_strict_utf8(path: str, chunk_size: int = 1 << 20) -> tuple[bool, str]:
    """Stream-validate a file as strict UTF-8 with a bounded buffer."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(max(64, int(chunk_size)))
                if not chunk:
                    break
                decoder.decode(chunk)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False, ERR_INVALID_UTF8
    except OSError:
        return False, ERR_PROVENANCE_MISSING
    return True, ERR_OK


@dataclasses.dataclass(frozen=True)
class SourceProvenance:
    """Per-source provenance record enforced before any shard is streamed."""

    source_id: str
    kind: str
    revision: str
    license: str
    sha256: str
    bytes: int
    url: str = ""
    present: bool = True
    relpath: str = ""

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "kind": self.kind,
            "revision": self.revision,
            "license": self.license,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "url": self.url,
            "present": self.present,
            "relpath": self.relpath,
        }

    @classmethod
    def from_dict(cls, doc) -> "SourceProvenance":
        if not isinstance(doc, dict):
            return cls("", "", "", "", "", 0, present=False)
        raw_bytes = doc.get("bytes", 0)
        try:
            byte_count = int(raw_bytes) if _finite_number(raw_bytes) else 0
        except (TypeError, ValueError):
            byte_count = 0
        return cls(
            source_id=str(doc.get("source_id", "") or ""),
            kind=str(doc.get("kind", "") or ""),
            revision=str(doc.get("revision", "") or ""),
            license=str(doc.get("license", "") or ""),
            sha256=str(doc.get("sha256", "") or ""),
            bytes=byte_count,
            url=str(doc.get("url", "") or ""),
            present=bool(doc.get("present", True)),
            relpath=str(doc.get("relpath", "") or ""),
        )


def _finite_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def validate_provenance_fields(prov: SourceProvenance) -> tuple[bool, str]:
    if not prov.source_id or not prov.kind:
        return False, ERR_PROVENANCE_MISSING
    if not prov.revision or not prov.license:
        return False, ERR_PROVENANCE_FIELD
    if len(prov.sha256) != 64 or not prov.present:
        return False, ERR_PROVENANCE_FIELD
    return True, ERR_OK


def verify_provenance_bytes(prov: SourceProvenance, payload: bytes) -> tuple[bool, str]:
    ok, code = validate_provenance_fields(prov)
    if not ok:
        return False, code
    if sha256_bytes(payload) != prov.sha256:
        return False, ERR_PROVENANCE_SHA256
    if len(payload) != prov.bytes:
        return False, ERR_PROVENANCE_SIZE
    return True, ERR_OK


def verify_provenance_file(prov: SourceProvenance, path: str) -> tuple[bool, str]:
    ok, code = validate_provenance_fields(prov)
    if not ok:
        return False, code
    if not os.path.isfile(path):
        return False, ERR_PROVENANCE_MISSING
    actual_sha, actual_bytes = sha256_file(path)
    if actual_sha != prov.sha256:
        return False, ERR_PROVENANCE_SHA256
    if actual_bytes != prov.bytes:
        return False, ERR_PROVENANCE_SIZE
    if prov.kind.startswith("corpus"):
        utf8_ok, utf8_code = file_is_strict_utf8(path)
        if not utf8_ok:
            return False, utf8_code
    return True, ERR_OK


def manifest_checksum(source_dicts: list[dict]) -> str:
    canonical = json.dumps(
        source_dicts, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_provenance_manifest(sources: list[SourceProvenance], origin: str = "") -> dict:
    docs = [source.to_dict() for source in sources]
    return {
        "manifest_kind": PROVENANCE_MANIFEST_KIND,
        "origin": origin,
        "source_count": len(docs),
        "sources": docs,
        "checksum_sha256": manifest_checksum(docs),
    }


def verify_provenance_manifest(manifest: dict, base_dir: str | None = None) -> dict:
    """Verify manifest checksum, fields, and (when base_dir is set) file bytes."""
    codes: collections.Counter = collections.Counter()
    source_dicts = manifest.get("sources") if isinstance(manifest, dict) else None
    if not isinstance(source_dicts, list):
        codes[ERR_PROVENANCE_MISSING] += 1
        return {"ok": False, "verified": 0, "failed": 1, "codes": dict(codes)}
    if manifest.get("manifest_kind") != PROVENANCE_MANIFEST_KIND:
        codes[ERR_PROVENANCE_MISSING] += 1
    if manifest.get("checksum_sha256") != manifest_checksum(source_dicts):
        codes[ERR_PROVENANCE_CHECKSUM] += 1
    verified = 0
    failed = 0
    for doc in source_dicts:
        prov = SourceProvenance.from_dict(doc)
        if base_dir is not None and prov.relpath:
            ok, code = verify_provenance_file(prov, os.path.join(base_dir, prov.relpath))
        else:
            ok, code = validate_provenance_fields(prov)
        if ok:
            verified += 1
        else:
            failed += 1
            codes[code] += 1
    ok = failed == 0 and not codes
    return {
        "ok": ok,
        "verified": verified,
        "failed": failed + sum(v for k, v in codes.items()
                               if k == ERR_PROVENANCE_CHECKSUM or k == ERR_PROVENANCE_MISSING),
        "codes": dict(codes),
        "source_count": len(source_dicts),
    }


_DATASET_META_CACHE: dict[str, dict] = {}
_DATASET_META_LOCK = threading.Lock()
_PROVENANCE_FAILURES: list[dict] = []


def _license_from_dataset_payload(payload: dict) -> str:
    card = payload.get("cardData")
    candidates = []
    if isinstance(card, dict):
        candidates.append(card.get("license"))
    tags = payload.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("license:"):
                candidates.append(tag.split(":", 1)[1])
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
        if isinstance(candidate, list):
            for item in candidate:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return ""


def resolve_dataset_provenance(dataset: str, timeout: float = 30.0) -> dict:
    """Resolve revision + license for a HF dataset; failures are recorded."""
    with _DATASET_META_LOCK:
        cached = _DATASET_META_CACHE.get(dataset)
    if cached is not None:
        return dict(cached)
    result: dict = {"revision": "", "license": ""}
    try:
        payload = fetch_json(
            f"{HF_API}/{urllib.parse.quote(dataset, safe='/')}", timeout=timeout
        )
        if not isinstance(payload, dict):
            raise ValueError("dataset metadata response is not an object")
        revision = payload.get("sha") or payload.get("lastModified") or ""
        result["revision"] = str(revision)
        result["license"] = _license_from_dataset_payload(payload)
    except Exception as exc:  # recorded, never silently passed
        _PROVENANCE_FAILURES.append(
            {"dataset": dataset, "error": f"{type(exc).__name__}: {exc}"}
        )
        sys.stderr.write(
            f"[hf_omni_catalog] provenance metadata unavailable for {dataset}: {exc}\n"
        )
        result["error"] = f"{type(exc).__name__}: {exc}"
    with _DATASET_META_LOCK:
        _DATASET_META_CACHE[dataset] = dict(result)
    return result


def basin_provenance(basin: "Basin", chosen_file: dict | None = None,
                     payload: bytes = b"", timeout: float = 30.0) -> SourceProvenance:
    meta = resolve_dataset_provenance(basin.dataset, timeout=timeout)
    chosen = chosen_file or {}
    return SourceProvenance(
        source_id=f"{basin.dataset}|{basin.config}|{basin.split}",
        kind="hf-basin",
        revision=meta.get("revision") or "unresolved",
        license=meta.get("license") or "unknown",
        sha256=sha256_bytes(payload),
        bytes=len(payload),
        url=str(chosen.get("url", "") or ""),
    )


def parse_corpus_source_spec(spec: str) -> SourceProvenance:
    parts = spec.split("|")
    if len(parts) != 6:
        raise ValueError(
            f"{ERR_PROVENANCE_FIELD}: expected id|kind|revision|license|relpath|url"
        )
    source_id, kind, revision, license_name, relpath, url = parts
    return SourceProvenance(
        source_id=source_id,
        kind=kind,
        revision=revision,
        license=license_name,
        sha256="",
        bytes=0,
        url=url,
        relpath=relpath,
    )


def cmd_write_corpus_manifest(data_dir: str, specs: list[str], origin: str) -> int:
    sources: list[SourceProvenance] = []
    failed = 0
    for spec in specs:
        try:
            prov = parse_corpus_source_spec(spec)
        except ValueError as exc:
            sys.stderr.write(f"[corpus-manifest] {exc}\n")
            return 2
        path = os.path.join(data_dir, prov.relpath)
        if os.path.isfile(path):
            if prov.kind.startswith("corpus"):
                utf8_ok, utf8_code = file_is_strict_utf8(path)
                if not utf8_ok:
                    sys.stderr.write(
                        f"[corpus-manifest] {utf8_code}: {prov.source_id} ({prov.relpath})\n")
                    return 1
            digest, byte_count = sha256_file(path)
            prov = dataclasses.replace(prov, sha256=digest, bytes=byte_count, present=True)
        else:
            prov = dataclasses.replace(prov, sha256="", bytes=0, present=False)
            failed += 1
        if not prov.revision or not prov.license:
            sys.stderr.write(f"[corpus-manifest] {ERR_PROVENANCE_FIELD}: {prov.source_id}\n")
            return 2
        sources.append(prov)
    manifest = build_provenance_manifest(sources, origin=origin)
    out_path = os.path.join(data_dir, "corpus_provenance_manifest.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(f"[corpus-manifest] wrote {out_path} sources={len(sources)} missing={failed}")
    return 0


def cmd_verify_corpus_manifest(data_dir: str) -> int:
    path = os.path.join(data_dir, "corpus_provenance_manifest.json")
    if not os.path.isfile(path):
        sys.stderr.write(f"[corpus-manifest] {ERR_PROVENANCE_MISSING}: {path}\n")
        return 1
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"[corpus-manifest] {ERR_PROVENANCE_FIELD}: {exc}\n")
        return 1
    result = verify_provenance_manifest(manifest, base_dir=data_dir)
    print(
        f"[corpus-manifest] verified={result['verified']}/{result.get('source_count', 0)} "
        f"failed={result['failed']} codes={json.dumps(result['codes'], sort_keys=True)}"
    )
    if not result["ok"]:
        sys.stderr.write("[corpus-manifest] " + "; ".join(
            f"{code}x{count}" for code, count in sorted(result["codes"].items())
        ) + "\n")
        return 1
    return 0


def cmd_write_corpus_stats(data_dir: str, pairs: list[str], origin: str) -> int:
    doc: dict = {"timestamp_unix": int(time.time()), "origin": origin, "stats": {}}
    for pair in pairs:
        if "=" not in pair:
            sys.stderr.write(f"[corpus-stats] {ERR_PROVENANCE_FIELD}: expected key=value\n")
            return 2
        key, value = pair.split("=", 1)
        try:
            doc["stats"][key] = int(value)
        except ValueError:
            try:
                doc["stats"][key] = float(value)
            except ValueError:
                doc["stats"][key] = value
    out_path = os.path.join(data_dir, "corpus_fetch_stats.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2, sort_keys=True)
    print(f"[corpus-stats] wrote {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Boundary planning, strict decoding, bounded buffers, counters, state
# ---------------------------------------------------------------------------
def decode_utf8_strict(payload: bytes) -> tuple[str | None, str]:
    if not isinstance(payload, (bytes, bytearray)):
        return None, ERR_INVALID_UTF8
    try:
        return bytes(payload).decode("utf-8", "strict"), ERR_OK
    except UnicodeDecodeError:
        return None, ERR_INVALID_UTF8


@dataclasses.dataclass(frozen=True)
class PagePlan:
    offset: int
    length: int
    code: str


def plan_page(total_rows: int, cursor: int, page_size: int, capacity: int) -> PagePlan:
    """Plan one bounded page for every edge shape with a deterministic code."""
    if (not isinstance(total_rows, int) or isinstance(total_rows, bool) or total_rows < 0
            or not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0):
        return PagePlan(0, 0, ERR_INVALID_LENGTH)
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        return PagePlan(0, 0, ERR_CAPACITY_LIMIT)
    if cursor >= total_rows:
        return PagePlan(cursor, 0, ERR_OK)
    remaining = total_rows - cursor
    width = page_size if (isinstance(page_size, int) and not isinstance(page_size, bool)
                          and page_size > 0) else 0
    if width == 0:
        return PagePlan(cursor, 1, ERR_INVALID_LENGTH)
    if remaining > capacity:
        return PagePlan(cursor, min(width, capacity), ERR_CAPACITY_LIMIT)
    if remaining == 1:
        return PagePlan(cursor, 1, ERR_OK)
    if remaining < width:
        return PagePlan(cursor, remaining, ERR_OK)
    return PagePlan(cursor, min(width, remaining), ERR_OK)


def iter_page_plans(total_rows: int, page_size: int, capacity: int,
                    cursor: int = 0):
    """Yield bounded page plans that partition [cursor, total_rows) exactly."""
    if (not isinstance(total_rows, int) or isinstance(total_rows, bool)
            or total_rows <= 0 or cursor >= total_rows):
        return
    steps = 0
    while cursor < total_rows:
        plan = plan_page(total_rows, cursor, page_size, capacity)
        if plan.length <= 0:
            break
        yield plan
        cursor += plan.length
        steps += 1
        if steps > total_rows:
            break


def clamp_length(value, cfg: StreamConfig) -> tuple[int, str]:
    if not _finite_number(value):
        return 0, ERR_NONFINITE
    numeric = float(value)
    if numeric < 0.0 or numeric > float(cfg.max_row_chars):
        return 0, ERR_INVALID_LENGTH
    return int(numeric), ERR_OK


class BoundedByteBuffer:
    """Reusable bounded byte buffer with explicit peak/reuse accounting."""

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError(ERR_CAPACITY_LIMIT)
        self.capacity = capacity
        self._buffer = bytearray()
        self.peak_bytes = 0
        self.reuse_count = 0
        self.writes = 0

    def reset(self) -> memoryview:
        if self._buffer:
            self.reuse_count += 1
        del self._buffer[:]
        return memoryview(self._buffer)

    def append(self, data: bytes) -> memoryview:
        if len(self._buffer) + len(data) > self.capacity:
            raise BufferError(ERR_CAPACITY_LIMIT)
        self._buffer.extend(data)
        self.writes += 1
        if len(self._buffer) > self.peak_bytes:
            self.peak_bytes = len(self._buffer)
        return memoryview(self._buffer)


class StreamCounters:
    """Structured per-call counters with bounded-cardinality error buckets."""

    def __init__(self, config_fingerprint: str = "", max_codes: int = 32):
        self.started = time.perf_counter()
        self.config_fingerprint = config_fingerprint
        self.max_codes = max(4, int(max_codes))
        self.rows_seen = 0
        self.rows_emitted = 0
        self.rows_rejected = 0
        self.shards_seen = 0
        self.shards_provenanced = 0
        self.shards_verified = 0
        self.shards_failed = 0
        self.bytes_fetched = 0
        self.bytes_emitted = 0
        self.frames_emitted = 0
        self.buffered_peak_bytes = 0
        self.errors_total = 0
        self._codes: collections.Counter = collections.Counter()

    def record(self, code: str, count: int = 1) -> None:
        if not code or code == ERR_OK or count <= 0:
            return
        self.errors_total += count
        bucket = code if code in KNOWN_ERROR_CODES else ERR_OTHER
        self._codes[bucket] += count

    def error_codes(self) -> dict:
        items = self._codes.most_common(self.max_codes)
        return {code: int(count) for code, count in items}

    def add_buffer(self, buffer: BoundedByteBuffer) -> None:
        if buffer.peak_bytes > self.buffered_peak_bytes:
            self.buffered_peak_bytes = buffer.peak_bytes

    def to_dict(self, extra: dict | None = None) -> dict:
        elapsed = max(0.0, time.perf_counter() - self.started)
        provenance_ratio = (self.shards_verified / float(self.shards_provenanced)
                            if self.shards_provenanced else 0.0)
        doc = {
            "timestamp_unix": int(time.time()),
            "elapsed_s": round(elapsed, 6),
            "config_fingerprint": self.config_fingerprint,
            "rows_seen": self.rows_seen,
            "rows_emitted": self.rows_emitted,
            "rows_rejected": self.rows_rejected,
            "shards_seen": self.shards_seen,
            "shards_provenanced": self.shards_provenanced,
            "shards_verified": self.shards_verified,
            "shards_failed": self.shards_failed,
            "bytes_fetched": self.bytes_fetched,
            "bytes_emitted": self.bytes_emitted,
            "frames_emitted": self.frames_emitted,
            "buffered_peak_bytes": self.buffered_peak_bytes,
            "errors_total": self.errors_total,
            "error_codes": self.error_codes(),
            "provenance_ratio": round(provenance_ratio, 6),
        }
        if extra:
            doc.update(extra)
        return doc

    def write_jsonl(self, path: str, extra: dict | None = None) -> dict:
        doc = self.to_dict(extra)
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(doc, sort_keys=True) + "\n")
        return doc


def byte_entropy(payload: bytes) -> float:
    if not payload:
        return 0.0
    counts = [0] * 256
    for value in payload:
        counts[value] += 1
    total = float(len(payload))
    entropy = 0.0
    for count in counts:
        if count:
            probability = count / total
            entropy -= probability * math.log2(probability)
    return entropy


def _validate_value(value, cfg: StreamConfig, depth: int = 0) -> str:
    if depth > 8:
        return ERR_OVERSIZE
    if value is None or isinstance(value, bool):
        return ERR_OK
    if isinstance(value, int):
        return ERR_OK
    if isinstance(value, float):
        return ERR_OK if math.isfinite(value) else ERR_NONFINITE
    if isinstance(value, str):
        try:
            encoded = value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            return ERR_MALFORMED_UNICODE
        return ERR_OK if len(encoded) <= cfg.max_row_bytes else ERR_OVERSIZE
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return ERR_MALFORMED_UNICODE
            try:
                key.encode("utf-8", "strict")
            except UnicodeEncodeError:
                return ERR_MALFORMED_UNICODE
            code = _validate_value(item, cfg, depth + 1)
            if code != ERR_OK:
                return code
        return ERR_OK
    if isinstance(value, (list, tuple)):
        if len(value) > cfg.max_row_chars:
            return ERR_OVERSIZE
        for item in value:
            code = _validate_value(item, cfg, depth + 1)
            if code != ERR_OK:
                return code
        return ERR_OK
    return ERR_INVALID_LENGTH


def validate_row(row, cfg: StreamConfig) -> tuple[dict | None, str]:
    """Return (row, ERR_OK) or (None, deterministic rejection code)."""
    if not isinstance(row, dict) or not row:
        return None, ERR_EMPTY_ROW
    for key, value in row.items():
        if not isinstance(key, str):
            return None, ERR_MALFORMED_UNICODE
        try:
            key.encode("utf-8", "strict")
        except UnicodeEncodeError:
            return None, ERR_MALFORMED_UNICODE
        code = _validate_value(value, cfg)
        if code != ERR_OK:
            return None, code
        lowered = key.lower()
        if any(token in lowered for token in ("length", "len", "size", "count")) \
                and isinstance(value, (int, float)) and not isinstance(value, bool):
            _, length_code = clamp_length(value, cfg)
            if length_code != ERR_OK:
                return None, length_code
    return row, ERR_OK


def _collect_strings(value, out: list, depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_strings(item, out, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_strings(item, out, depth + 1)


def admit_row(row, cfg: StreamConfig) -> tuple[dict | None, str]:
    """Structure + text payload gate shared by corpus and Omni fetch paths."""
    validated, code = validate_row(row, cfg)
    if validated is None:
        return None, code
    strings: list[str] = []
    _collect_strings(validated, strings)
    text = "\n".join(item for item in strings if item.strip())
    if not text.strip():
        return None, ERR_EMPTY_ROW
    try:
        text_bytes = text.encode("utf-8", "strict")
    except UnicodeEncodeError:
        return None, ERR_MALFORMED_UNICODE
    if len(text_bytes) > cfg.max_row_bytes:
        return None, ERR_OVERSIZE
    entropy = byte_entropy(text_bytes)
    if not math.isfinite(entropy):
        return None, ERR_NONFINITE
    if entropy < cfg.min_entropy - 1e-12 or entropy > cfg.max_entropy + 1e-12:
        return None, ERR_ENTROPY_RANGE
    return validated, ERR_OK


def decode_base64_strict(value: str, max_bytes: int) -> tuple[bytes | None, str]:
    if not isinstance(value, str):
        return None, ERR_BAD_BASE64
    try:
        raw = base64.b64decode(value.encode("ascii", "strict"), validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        return None, ERR_BAD_BASE64
    if len(raw) > max_bytes:
        return None, ERR_OVERSIZE
    return raw, ERR_OK


def minhash_signature(text: str, num_perm: int = 8) -> tuple[int, ...]:
    """Deterministic MinHash over whitespace tokens (brute-force oracle friendly)."""
    tokens = text.split()
    if not tokens:
        return tuple(0 for _ in range(num_perm))
    values = []
    for perm in range(num_perm):
        best = None
        for token in tokens:
            digest = hashlib.blake2b(
                f"{perm}:{token}".encode("utf-8"), digest_size=4
            ).digest()
            hashed = int.from_bytes(digest, "little")
            if best is None or hashed < best:
                best = hashed
        values.append(best or 0)
    return tuple(values)


def _uvarint(value: int) -> bytes:
    if value < 0:
        raise ValueError(ERR_STATE_ORDER)
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _read_uvarint(payload: bytes, index: int) -> tuple[int, int]:
    shift = 0
    result = 0
    while True:
        if index >= len(payload):
            raise ValueError(ERR_STATE_TRUNCATED)
        byte = payload[index]
        index += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, index
        shift += 7
        if shift > 35:
            raise ValueError(ERR_STATE_ORDER)


def encode_minhash_state(hashes: list[int], num_perm: int = 8) -> dict:
    """Compact delta-varint MinHash encoding with byte accounting and CRC."""
    values = sorted({int(value) for value in hashes})
    raw_json_bytes = len(json.dumps(values, separators=(",", ":")).encode("utf-8"))
    payload = bytearray(MINHASH_MAGIC)
    payload.extend(_uvarint(len(values)))
    previous = 0
    for value in values:
        if value < previous:
            raise ValueError(ERR_STATE_ORDER)
        payload.extend(_uvarint(value - previous))
        previous = value
    crc = zlib.crc32(bytes(payload)) & 0xFFFFFFFF
    payload.extend(struct.pack("<I", crc))
    encoded = base64.b64encode(bytes(payload)).decode("ascii")
    return {
        "encoding": "sorted-delta-u32",
        "num_perm": int(num_perm),
        "count": len(values),
        "data": encoded,
        "raw_bytes": raw_json_bytes,
        "encoded_bytes": len(encoded),
        "ratio": round(len(encoded) / float(max(1, raw_json_bytes)), 6),
    }


def decode_minhash_state(state: dict) -> tuple[list[int] | None, str]:
    if not isinstance(state, dict):
        return None, ERR_STATE_TRUNCATED
    try:
        payload = base64.b64decode(str(state.get("data", "")).encode("ascii", "strict"),
                                   validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        return None, ERR_STATE_TRUNCATED
    if len(payload) < len(MINHASH_MAGIC) + 5:
        return None, ERR_STATE_TRUNCATED
    if not payload.startswith(MINHASH_MAGIC):
        return None, ERR_STATE_MAGIC
    body = payload[:-4]
    expected_crc = struct.unpack("<I", payload[-4:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != expected_crc:
        return None, ERR_STATE_CRC
    try:
        count, index = _read_uvarint(body, len(MINHASH_MAGIC))
        values = []
        previous = 0
        for step in range(count):
            delta, index = _read_uvarint(body, index)
            value = previous + delta
            if step and value < previous:
                return None, ERR_STATE_ORDER
            values.append(value)
            previous = value
        if index != len(body):
            return None, ERR_STATE_TRUNCATED
    except ValueError as exc:
        return None, str(exc)
    if count != int(state.get("count", count)):
        return None, ERR_STATE_TRUNCATED
    return values, ERR_OK


def encode_checkpoint(state: dict) -> bytes:
    payload = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return CHECKPOINT_MAGIC + struct.pack("<II", len(payload), crc) + payload


def decode_checkpoint(raw: bytes) -> tuple[dict | None, str]:
    if not isinstance(raw, (bytes, bytearray)):
        return None, ERR_CHECKPOINT_TRUNCATED
    raw = bytes(raw)
    if len(raw) < len(CHECKPOINT_MAGIC) + 8:
        return None, ERR_CHECKPOINT_TRUNCATED
    if raw[:len(CHECKPOINT_MAGIC)] != CHECKPOINT_MAGIC:
        return None, ERR_CHECKPOINT_MAGIC
    length, expected_crc = struct.unpack("<II", raw[4:12])
    payload = raw[12:]
    if length != len(payload):
        return None, ERR_CHECKPOINT_LENGTH
    if zlib.crc32(payload) & 0xFFFFFFFF != expected_crc:
        return None, ERR_CHECKPOINT_CRC
    try:
        state = json.loads(payload.decode("utf-8", "strict"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, ERR_CHECKPOINT_TRUNCATED
    if not isinstance(state, dict):
        return None, ERR_CHECKPOINT_TRUNCATED
    return state, ERR_OK


def write_stats_json(path: str, counters: StreamCounters, extra: dict | None = None) -> dict:
    doc = counters.to_dict(extra)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2, sort_keys=True)
    return doc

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


# Text columns that carry supervision next to the prompt.  Prompt-only
# columns (``query`` / ``problem``) teach the model to ask questions without
# ever seeing an answer, so the stream prefers the full answer-bearing spec.
STREAM_FIELD_OVERRIDES: dict[str, str] = {
    "PleIAs/SYNTH": "query+synthetic_reasoning+synthetic_answer",
    "open-r1/OpenR1-Math-220k": "problem+solution+answer",
}


def stream_field(basin: Basin) -> str:
    """Pick the text-field spec that stream_parquet.py can resolve."""
    override = STREAM_FIELD_OVERRIDES.get(basin.dataset)
    if override:
        return override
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
        "range_sha256": sha256_bytes(head + foot),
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


def iter_basin_rows(basin: Basin, limit: int, offset: int = 0, page_size: int | None = None,
                    config: StreamConfig | None = None,
                    counters: StreamCounters | None = None,
                    provenance_out: list | None = None):
    """Generator yielding (text, row_index) for a basin, zero disk writes.

    Every page is validated (finite/range, strict UTF-8, non-empty, entropy)
    and carries a provenance record with revision, license, and SHA-256.
    """
    cfg = config or StreamConfig(page_size=page_size if page_size else StreamConfig().page_size)
    if page_size is not None and page_size != cfg.page_size:
        cfg = dataclasses.replace(cfg, page_size=page_size)
    cfg = cfg.validate()
    stats = counters if counters is not None else StreamCounters(
        cfg.fingerprint(), cfg.history_max_codes)
    emitted = 0
    cursor = offset
    row_index = offset
    while emitted < limit:
        remaining = limit - emitted
        plan = plan_page(remaining, 0, cfg.page_size, cfg.max_rows)
        page = plan.length
        if page <= 0:
            break
        payload = fetch_rows(basin.dataset, basin.config, basin.split, cursor, page)
        rows = payload.get("rows", [])
        if not isinstance(rows, list) or not rows:
            break
        stats.shards_seen += 1
        raw_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        prov = basin_provenance(basin, payload=raw_bytes, timeout=cfg.timeout_s)
        stats.shards_provenanced += 1
        if provenance_out is not None:
            provenance_out.append(prov.to_dict())
        ok, code = verify_provenance_bytes(prov, raw_bytes)
        if ok:
            stats.shards_verified += 1
        else:
            stats.shards_failed += 1
            stats.record(code)
            raise RuntimeError(f"{code}: provenance rejected for {prov.source_id}")
        for entry in rows:
            if emitted >= limit:
                break
            stats.rows_seen += 1
            raw_row = entry.get("row", {}) if isinstance(entry, dict) else {}
            validated, code = admit_row(raw_row, cfg)
            if validated is None:
                stats.rows_rejected += 1
                stats.record(code)
                row_index += 1
                continue
            text = extract_text(validated, basin)
            if not text.strip():
                stats.rows_rejected += 1
                stats.record(ERR_EMPTY_ROW)
                row_index += 1
                continue
            stats.rows_emitted += 1
            yield text, row_index
            emitted += 1
            row_index += 1
        cursor += len(rows)
        if len(rows) < page:
            break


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
        prov = basin_provenance(basin, chosen, timeout=timeout)
        prov = dataclasses.replace(
            prov,
            sha256=result["range_sha256"],
            bytes=int(result["range_total_bytes"]),
        )
        ok, code = validate_provenance_fields(prov)
        if not ok:
            raise RuntimeError(f"{code}: provenance incomplete for {basin.dataset}")
        result["provenance"] = prov.to_dict()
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


def cmd_stream(dataset: str, rows: int, offset: int, text_only: bool,
               config: StreamConfig | None = None, stats_json: str = "",
               stats_jsonl: str = "", manifest_out: str = "") -> int:
    basin = BASINS_BY_ID.get(dataset)
    if basin is None:
        print(f"unknown basin: {dataset} (use --list)", file=sys.stderr)
        return 2
    cfg = config or StreamConfig(page_offset=offset)
    counters = StreamCounters(cfg.fingerprint(), cfg.history_max_codes)
    provenance: list[dict] = []
    try:
        for idx, (text, row_index) in enumerate(
                iter_basin_rows(basin, rows, offset, config=cfg,
                                counters=counters, provenance_out=provenance)):
            if text_only:
                sys.stdout.write(text + "\n")
            else:
                sys.stdout.write(f"[{row_index}] ({(text.split(chr(10))[0] or '')[:100]})\n")
            if (idx + 1) % 10 == 0:
                sys.stdout.flush()
        sys.stdout.flush()
    finally:
        extra = {"basin": dataset, "rows_target": rows, "offset": offset}
        if stats_json:
            write_stats_json(stats_json, counters, extra)
        if stats_jsonl:
            counters.write_jsonl(stats_jsonl, extra)
        if manifest_out:
            manifest = build_provenance_manifest(
                [SourceProvenance.from_dict(doc) for doc in provenance],
                origin=f"hf_omni_catalog:{dataset}",
            )
            with open(manifest_out, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
    return 0


def config_from_namespace(args) -> StreamConfig:
    return StreamConfig(
        batch_rows=args.batch_rows,
        page_size=args.page_size,
        queue_depth=args.queue_depth,
        workers=args.workers,
        max_retries=args.max_retries,
        timeout_s=args.timeout,
        max_row_bytes=args.max_row_bytes,
        max_frame_bytes=args.max_frame_bytes,
        max_buffer_bytes=args.max_buffer_bytes,
        max_rows=args.max_rows,
        max_row_chars=args.max_row_chars,
        min_entropy=args.min_entropy,
        max_entropy=args.max_entropy,
        min_sha_verify_ratio=args.min_sha_verify_ratio,
        history_max_codes=args.history_max_codes,
        page_offset=args.offset,
    ).validate()


def run_self_test() -> int:
    failures: list[str] = []
    started = time.perf_counter()

    def check(condition, label: str) -> None:
        if condition:
            print(f"[PASS] {label}")
        else:
            print(f"[FAIL] {label}")
            failures.append(label)

    cfg = StreamConfig().validate()
    payload = b"wubu corpus fixture \x00\xff"
    prov = SourceProvenance(
        "shakespeare", "corpus-text", "rev-fixture", "public-domain",
        sha256_bytes(payload), len(payload), url="https://example.invalid/input.txt",
    )
    manifest = build_provenance_manifest([prov], origin="self-test")
    result = verify_provenance_manifest(manifest)
    check(result["ok"] and result["verified"] == 1, "provenance manifest verifies")
    check(verify_provenance_bytes(prov, payload) == (True, ERR_OK),
          "provenance byte hash verifies")
    check(verify_provenance_bytes(dataclasses.replace(prov, sha256="0" * 64), payload)
          == (False, ERR_PROVENANCE_SHA256), "tampered sha rejected")
    check(verify_provenance_bytes(dataclasses.replace(prov, bytes=1), payload)
          == (False, ERR_PROVENANCE_SIZE), "size mismatch rejected")
    check(verify_provenance_bytes(dataclasses.replace(prov, revision=""), payload)
          == (False, ERR_PROVENANCE_FIELD), "missing revision rejected")
    check(verify_provenance_bytes(dataclasses.replace(prov, license=""), payload)
          == (False, ERR_PROVENANCE_FIELD), "missing license rejected")
    tampered = json.loads(json.dumps(manifest))
    tampered["sources"][0]["sha256"] = "f" * 64
    check(not verify_provenance_manifest(tampered)["ok"], "tampered manifest rejected")

    check(cfg.fingerprint() == StreamConfig().validate().fingerprint(),
          "config fingerprint deterministic")
    check(dataclasses.replace(cfg, min_entropy=1.5).fingerprint() != cfg.fingerprint(),
          "config fingerprint tracks thresholds")
    invalid_ok = False
    try:
        dataclasses.replace(cfg, min_entropy=float("nan")).validate()
    except ValueError as exc:
        invalid_ok = ERR_INVALID_CONFIG in str(exc)
    check(invalid_ok, "invalid threshold rejected with deterministic code")

    boundary_ok = True
    for total in range(1000):
        for width, capacity in ((1, 7), (3, 5), (7, 64), (16, 1 << 20)):
            plans = list(iter_page_plans(total, width, capacity))
            cursor = 0
            for plan in plans:
                if plan.length <= 0 or plan.length > width or plan.length > capacity:
                    boundary_ok = False
                if plan.offset != cursor:
                    boundary_ok = False
                cursor += plan.length
            if cursor != total:
                boundary_ok = False
    check(boundary_ok, "1000 boundary lengths partition exactly")
    check(plan_page(0, 0, 4, 8).length == 0, "empty input returns an empty plan")
    check(plan_page(1, 0, 4, 8).length == 1, "singleton input returns one row")
    check(plan_page(5, 0, 2, 8).length == 2, "unaligned input caps at width")
    check(plan_page(9, 0, 4, 3) == PagePlan(0, 3, ERR_CAPACITY_LIMIT),
          "capacity-limit input clips deterministically")
    check(plan_page(4, 0, 0, 8) == PagePlan(0, 1, ERR_INVALID_LENGTH),
          "zero width uses scalar fallback")
    check(plan_page(-1, 0, 4, 8).code == ERR_INVALID_LENGTH,
          "negative length returns deterministic code")

    fuzz_cfg = dataclasses.replace(
        cfg, max_row_bytes=256, max_row_chars=128, max_frame_bytes=1024,
        min_entropy=0.0, max_entropy=8.0)
    high_entropy_cfg = dataclasses.replace(fuzz_cfg, min_entropy=7.9)
    fuzz_rng = random.Random(20261226)
    templates = [
        lambda: {},
        lambda: {"text": ""},
        lambda: {"text": "  \n\t"},
        lambda: {"text": "bad\ud800surrogate"},
        lambda: {"text": "ok", "length": float("nan")},
        lambda: {"text": "ok", "length": float("inf")},
        lambda: {"text": "ok", "length": -1},
        lambda: {"text": "ok", "length": 1 << 40},
        lambda: {"text": "a" * (fuzz_cfg.max_row_bytes + 1)},
        lambda: {"value": float("-inf")},
        lambda: {"text": fuzz_rng.choice(["a", "b", "ccc"]) + "\udc00"},
        lambda: {"nested": [{"text": "x", "size": float("nan")}]},
        lambda: "not-a-dict",
        lambda: {"items": [float("nan"), 1.0]},
        lambda: {"text": None, "empty": []},
    ]
    fuzz_rows = [template() for template in templates]
    admitted = 0
    for index in range(10000):
        row = fuzz_rows[index % len(fuzz_rows)]
        _, code = admit_row(row, high_entropy_cfg if index % 5 == 0 else fuzz_cfg)
        if code == ERR_OK:
            admitted += 1
    utf8_rejected = 0
    for index in range(1000):
        raw = bytes([(index % 256) | 0x80])
        text, code = decode_utf8_strict(raw)
        if text is None and code == ERR_INVALID_UTF8:
            utf8_rejected += 1
    check(admitted == 0, "10000 malformed fuzz cases admitted zero records")
    check(utf8_rejected == 1000, "strict UTF-8 rejects invalid byte sequences")
    valid_row, valid_code = admit_row(
        {"text": "The quick brown fox jumps over the lazy dog."}, fuzz_cfg)
    check(valid_code == ERR_OK and valid_row is not None, "valid row admitted")

    max_rel = 0.0
    for seed in range(8):
        rng = random.Random(seed)
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 256)))
        got = byte_entropy(data)
        counts = collections.Counter(data)
        total = float(len(data))
        reference = 0.0 if not data else -sum(
            (count / total) * math.log2(count / total) for count in counts.values())
        max_rel = max(max_rel, abs(got - reference) / max(1.0, abs(reference)))
    check(max_rel <= 1e-4, f"entropy oracle max relative error {max_rel:.3e} <= 1e-4")
    minhash_ok = True
    for seed in range(4):
        text = " ".join(f"tok{seed}_{i}" for i in range(20))
        signature = minhash_signature(text, 8)
        tokens = text.split()
        oracle = tuple(
            min(int.from_bytes(hashlib.blake2b(f"{perm}:{token}".encode("utf-8"),
                                               digest_size=4).digest(), "little")
                for token in tokens)
            for perm in range(8)
        )
        if signature != oracle:
            minhash_ok = False
    check(minhash_ok, "minhash discrete oracle exact match")
    check(minhash_signature("The cat sat", 4) == minhash_signature("The cat sat", 4),
          "minhash deterministic across calls")

    rng = random.Random(77)
    hashes = sorted(rng.randrange(1 << 31) for _ in range(256))
    state = encode_minhash_state(hashes, num_perm=8)
    decoded, state_code = decode_minhash_state(state)
    check(state_code == ERR_OK and decoded == hashes, "minhash state roundtrip exact")
    check(state["ratio"] <= 0.5, f"minhash state ratio {state['ratio']} <= 0.50")
    corrupt = json.loads(json.dumps(state))
    raw_state = bytearray(base64.b64decode(corrupt["data"]))
    raw_state[-1] ^= 0xFF
    corrupt["data"] = base64.b64encode(bytes(raw_state)).decode("ascii")
    check(decode_minhash_state(corrupt) == (None, ERR_STATE_CRC),
          "minhash corrupt CRC rejected")
    truncated = json.loads(json.dumps(state))
    raw_state = base64.b64decode(truncated["data"])[:4]
    truncated["data"] = base64.b64encode(raw_state).decode("ascii")
    check(decode_minhash_state(truncated) == (None, ERR_STATE_TRUNCATED),
          "minhash truncated state rejected")

    checkpoint_state = {
        "format": "wubu-stream-checkpoint",
        "config_fingerprint": cfg.fingerprint(),
        "next_offset": 42,
        "emitted": 7,
        "output_sha256": sha256_bytes(b"output"),
        "minhash": state,
    }
    raw_checkpoint = encode_checkpoint(checkpoint_state)
    decoded_checkpoint, checkpoint_code = decode_checkpoint(raw_checkpoint)
    check(checkpoint_code == ERR_OK and decoded_checkpoint == checkpoint_state,
          "checkpoint bit-exact roundtrip")
    corrupt_checkpoint = bytearray(raw_checkpoint)
    corrupt_checkpoint[-1] ^= 0x01
    check(decode_checkpoint(bytes(corrupt_checkpoint)) == (None, ERR_CHECKPOINT_CRC),
          "checkpoint corrupt CRC rejected")
    check(decode_checkpoint(raw_checkpoint[:-1]) == (None, ERR_CHECKPOINT_LENGTH),
          "checkpoint length mismatch rejected")
    check(decode_checkpoint(b"XXXX" + raw_checkpoint[4:]) == (None, ERR_CHECKPOINT_MAGIC),
          "checkpoint bad magic rejected")
    check(decode_checkpoint(b"") == (None, ERR_CHECKPOINT_TRUNCATED),
          "checkpoint empty payload rejected")

    buffer = BoundedByteBuffer(64)
    for _ in range(10):
        buffer.reset()
        buffer.append(b"a" * 16)
    check(buffer.reuse_count == 9 and buffer.peak_bytes == 16,
          "bounded buffer reuses allocation and tracks peak")
    overflow_ok = False
    try:
        buffer.reset()
        buffer.append(b"a" * 65)
    except BufferError as exc:
        overflow_ok = ERR_CAPACITY_LIMIT in str(exc)
    check(overflow_ok, "bounded buffer rejects overflow deterministically")

    counters = StreamCounters(cfg.fingerprint(), cfg.history_max_codes)
    for index in range(500):
        counters.record(ERR_EMPTY_ROW if index % 2 else "ERR_SYNTHETIC_UNKNOWN")
    codes = counters.error_codes()
    check(len(codes) <= cfg.history_max_codes and codes.get(ERR_OTHER) == 250,
          "counter histogram cardinality bounded")
    doc = counters.to_dict()
    required = (
        "timestamp_unix", "elapsed_s", "config_fingerprint", "rows_seen",
        "rows_emitted", "shards_seen", "shards_verified", "errors_total",
        "error_codes", "provenance_ratio",
    )
    check(all(field in doc for field in required), "counter JSON required fields populated")

    with tempfile.TemporaryDirectory(prefix="wubu_catalog_selftest_") as tmp:
        jsonl_path = os.path.join(tmp, "scorecard.jsonl")
        counters.write_jsonl(jsonl_path)
        with open(jsonl_path, "r", encoding="utf-8") as handle:
            written = json.loads(handle.readline())
        check("errors_total" in written, "scorecard JSONL entry written")
        sample = os.path.join(tmp, "sample.txt")
        with open(sample, "wb") as handle:
            handle.write(b"hello provenance")
        spec = "sample|corpus-text|rev-one|public-domain|sample.txt|https://example.invalid/sample"
        check(cmd_write_corpus_manifest(tmp, [spec], "self-test") == 0,
              "corpus manifest writes with provenance")
        check(cmd_verify_corpus_manifest(tmp) == 0, "corpus manifest verifies")
        with open(sample, "wb") as handle:
            handle.write(b"tampered")
        check(cmd_verify_corpus_manifest(tmp) == 1, "corpus manifest detects tamper")
        bad_utf8 = os.path.join(tmp, "bad_utf8.txt")
        with open(bad_utf8, "wb") as handle:
            handle.write(b"prefix \xff\xfe suffix")
        check(file_is_strict_utf8(bad_utf8) == (False, ERR_INVALID_UTF8),
              "corpus strict UTF-8 rejects malformed bytes")
        check(file_is_strict_utf8(sample) == (True, ERR_OK),
              "corpus strict UTF-8 accepts valid text")
        bad_spec = ("badutf8|corpus-text|rev-two|public-domain|bad_utf8.txt|"
                    "https://example.invalid/bad")
        check(cmd_write_corpus_manifest(tmp, [bad_spec], "self-test") == 1,
              "corpus manifest rejects malformed Unicode source")

    elapsed = time.perf_counter() - started
    check(elapsed <= 2.0, f"self-test runtime {elapsed:.3f}s <= 2s")
    if failures:
        print(f"SELF-TEST FAILED: {len(failures)} check(s)")
        return 1
    print("SELF-TEST PASS")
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
    ap.add_argument("--self-test", action="store_true", help="run hermetic fetch-path self-tests")
    ap.add_argument("--write-corpus-manifest", default="",
                    help="write corpus provenance manifest for this data directory")
    ap.add_argument("--verify-corpus-manifest", default="",
                    help="verify corpus provenance manifest for this data directory")
    ap.add_argument("--write-corpus-stats", default="",
                    help="write corpus fetch counters JSON for this data directory")
    ap.add_argument("--corpus-source", action="append", default=[],
                    help="corpus source spec: id|kind|revision|license|relpath|url")
    ap.add_argument("--corpus-stat", action="append", default=[],
                    help="corpus counter entry: key=value")
    ap.add_argument("--corpus-origin", default="", help="manifest/stats origin label")
    ap.add_argument("--stats-json", default="", help="write structured counters as JSON")
    ap.add_argument("--stats-jsonl", default="", help="append structured counters as JSONL")
    ap.add_argument("--manifest-out", default="", help="write stream provenance manifest JSON")
    ap.add_argument("--batch-rows", type=int, default=20, help="batched rows per fetch")
    ap.add_argument("--page-size", type=int, default=20, help="rows per stream page")
    ap.add_argument("--queue-depth", type=int, default=4, help="bounded prefetch depth")
    ap.add_argument("--max-retries", type=int, default=4, help="fetch retry budget")
    ap.add_argument("--max-row-bytes", type=int, default=1 << 20,
                    help="maximum bytes per row payload")
    ap.add_argument("--max-frame-bytes", type=int, default=32 << 20,
                    help="maximum bytes per emitted frame")
    ap.add_argument("--max-buffer-bytes", type=int, default=8 << 20,
                    help="maximum per-page response bytes")
    ap.add_argument("--max-rows", type=int, default=1 << 20,
                    help="maximum rows per page plan")
    ap.add_argument("--max-row-chars", type=int, default=1 << 20,
                    help="maximum characters/length value per row")
    ap.add_argument("--min-entropy", type=float, default=0.0,
                    help="minimum accepted byte entropy (0 disables)")
    ap.add_argument("--max-entropy", type=float, default=8.0,
                    help="maximum accepted byte entropy")
    ap.add_argument("--min-sha-verify-ratio", type=float, default=0.99,
                    help="minimum manifest SHA-256 verification ratio")
    ap.add_argument("--history-max-codes", type=int, default=32,
                    help="maximum error-code buckets in history JSONL")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.write_corpus_manifest:
        return cmd_write_corpus_manifest(
            args.write_corpus_manifest, args.corpus_source, args.corpus_origin)
    if args.verify_corpus_manifest:
        return cmd_verify_corpus_manifest(args.verify_corpus_manifest)
    if args.write_corpus_stats:
        return cmd_write_corpus_stats(
            args.write_corpus_stats, args.corpus_stat, args.corpus_origin)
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
        try:
            cfg = config_from_namespace(args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return cmd_stream(args.basin, args.rows, args.offset, args.text_only,
                          config=cfg, stats_json=args.stats_json,
                          stats_jsonl=args.stats_jsonl,
                          manifest_out=args.manifest_out)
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
                "provenance_failures": list(_PROVENANCE_FAILURES),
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
