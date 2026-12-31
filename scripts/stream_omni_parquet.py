#!/usr/bin/env python3
"""
Zero-download multimodal HF Parquet streamer (images, audio, video, text).
Pure Python stdlib (zero pip dependencies), clean SIGPIPE/BrokenPipe handling.
Emits WBOF binary length-prefixed Omni frames to stdout so ./wubu
can ingest interleaved text, RGB images, WAV/PCM audio, and video chunks.

Every fetched page carries provenance (source revision, license, byte-level
SHA-256) which can be exported with --manifest-out and enforced on replay with
--manifest-in. Malformed rows (empty, non-finite, NaN length, bad UTF-8,
malformed base64, oversize) are rejected with deterministic codes.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import random
import signal
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import hf_omni_catalog as catalog
import parquet_media as media
import wubu_ingest_schema as ingest_schema

WBOF_MAGIC = 0x464F4257  # 'W','B','O','F' little-endian
MOD_TEXT = 0
MOD_IMAGE = 1
MOD_ZEPHYR_AUDIO = 2
MOD_RAW_AUDIO = 3
MOD_VIDEO = 4

FLAG_ROW_START = 1
FLAG_ROW_END = 2
FLAG_MEDIA_FETCHED = 4
FLAG_INTERLEAVED = 8

_MODALITY_FRAME = {
    "text": MOD_TEXT,
    "image": MOD_IMAGE,
    "audio": MOD_RAW_AUDIO,
    "video": MOD_VIDEO,
    "zephyr_audio": MOD_ZEPHYR_AUDIO,
}


_HF_AUTH_DOMAINS = ("huggingface.co", "hf.co")


def _auth_allowed_for(url: str) -> bool:
    """Only send HF credentials to HTTPS Hugging Face hosts."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return any(host == domain or host.endswith("." + domain)
               for domain in _HF_AUTH_DOMAINS)


class MediaResolver:
    """Bounded-memory HTTP(S) media resolver for HF cached-asset URLs.

    Reads the HF token at runtime (never logged), honours ``max_bytes`` via an
    HTTP Range request, retries transient failures and reports counters so the
    streamer can account for fetched/failed media per source.
    """

    def __init__(self, cfg, max_bytes: int | None = None, allow_network: bool = True,
                 fetch_bytes=None):
        self.cfg = cfg
        self.max_bytes = int(max_bytes or cfg.max_frame_bytes)
        self.allow_network = allow_network
        self.fetch_bytes = fetch_bytes or catalog.fetch_bytes
        self.fetched = 0
        self.failed = 0
        self.bytes = 0
        self.skipped = 0

    def __call__(self, url: str, column: str = "", modality: str = ""):
        if not isinstance(url, str) or not url:
            self.skipped += 1
            return None
        if url.startswith("data:"):
            try:
                _, payload = url.split(",", 1)
                self.fetched += 1
                return base64.b64decode(payload, validate=True)
            except Exception:
                self.failed += 1
                return None
        if not url.startswith(("http://", "https://")):
            self.skipped += 1
            return None
        if not self.allow_network:
            self.skipped += 1
            return None
        headers = ingest_schema._auth_headers() if _auth_allowed_for(url) else {}
        headers["Range"] = f"bytes=0-{self.max_bytes - 1}"
        headers["Accept-Encoding"] = "identity"
        try:
            body, _resp, _elapsed = self.fetch_bytes(
                url, headers=headers, timeout=self.cfg.timeout_s,
                max_retries=self.cfg.max_retries)
        except Exception:
            self.failed += 1
            return None
        if not body:
            self.failed += 1
            return None
        self.fetched += 1
        self.bytes += len(body)
        return body[:self.max_bytes]


def _wav_from_array(samples, sampling_rate: int = 16000) -> bytes:
    """Encode a decoded audio array (ints or floats) as 16-bit PCM WAV."""
    import array as _array
    if not isinstance(samples, (list, tuple)) or not samples:
        return b""
    sr = int(sampling_rate or 16000)
    floats = [float(v) for v in samples if isinstance(v, (int, float))]
    if not floats:
        return b""
    peak = max(1.0, max(abs(v) for v in floats))
    scale = 32767.0 / peak if peak > 1.0 else 32767.0
    pcm = _array.array("h")
    for value in floats:
        clipped = max(-1.0, min(1.0, value * (scale / 32767.0 if peak > 1.0 else 1.0)))
        pcm.append(int(round(clipped * 32767.0)))
    raw = pcm.tobytes()
    n_channels = 1
    bits = 16
    byte_rate = sr * n_channels * bits // 8
    block_align = n_channels * bits // 8
    header = struct.pack("<4sI4s4sIHHIIHH4sI",
                         b"RIFF", 36 + len(raw), b"WAVE", b"fmt ",
                         16, 1, n_channels, sr, byte_rate, block_align,
                         bits, b"data", len(raw))
    return header + raw


def _encode_media_frame(data: bytes, col: dict, meta: dict, hint_modality: str = "") -> tuple:
    """Sniff the actual codec, pick the frame modality and fill metadata."""
    codec = ingest_schema.sniff_codec(data)
    modality = ingest_schema.modality_from_codec(codec)
    if modality == "text":
        modality = hint_modality or col.get("modality", "image")
    frame_modality = _MODALITY_FRAME.get(modality, MOD_IMAGE)
    frame_meta = dict(meta)
    frame_meta.setdefault("meta_sr", int(col.get("sampling_rate") or 0))
    frame_meta["codec"] = codec
    return frame_modality, data, frame_meta


def _decode_media_value(value, col: dict, cfg, resolver: MediaResolver | None,
                        meta: dict, depth: int = 0) -> list:
    """Decode one schema-typed media cell into frame tuples (order preserved)."""
    frames: list = []
    if value is None or depth > 6:
        return frames
    hint = col.get("modality", "image")
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            child_meta = dict(meta)
            child_meta["element"] = index
            if col.get("is_list"):
                child_meta["flags"] = child_meta.get("flags", 0) | FLAG_INTERLEAVED
            frames.extend(_decode_media_value(item, col, cfg, resolver,
                                              child_meta, depth + 1))
        return frames
    if isinstance(value, dict):
        if isinstance(value.get("bytes"), str) and value.get("bytes"):
            raw, code = catalog.decode_base64_strict(value["bytes"], cfg.max_frame_bytes)
            if raw is None:
                return frames
            frames.append(_encode_media_frame(raw, col, meta, hint))
            return frames
        if isinstance(value.get("src"), str):
            raw = resolver(value["src"], col.get("name", ""), hint) if resolver else None
            if raw:
                frame_meta = dict(meta)
                frame_meta["flags"] = frame_meta.get("flags", 0) | FLAG_MEDIA_FETCHED
                frames.append(_encode_media_frame(raw, col, frame_meta, hint))
            return frames
        if isinstance(value.get("path"), str) and value.get("path"):
            path = value["path"]
            if path.startswith(("http://", "https://")) and resolver:
                raw = resolver(path, col.get("name", ""), hint)
                if raw:
                    frame_meta = dict(meta)
                    frame_meta["flags"] = frame_meta.get("flags", 0) | FLAG_MEDIA_FETCHED
                    frames.append(_encode_media_frame(raw, col, frame_meta, hint))
            return frames
        if isinstance(value.get("array"), (list, tuple)):
            raw = _wav_from_array(value["array"], value.get("sampling_rate") or 16000)
            if raw:
                frame_meta = dict(meta)
                frame_meta["meta_sr"] = int(value.get("sampling_rate") or 16000)
                frames.append((MOD_RAW_AUDIO, raw, frame_meta))
            return frames
        if isinstance(value.get("data"), str):
            raw, _code = catalog.decode_base64_strict(value["data"], cfg.max_frame_bytes)
            if raw:
                frames.append(_encode_media_frame(raw, col, meta, hint))
            return frames
        if isinstance(value.get("url"), str) and resolver:
            raw = resolver(value["url"], col.get("name", ""), hint)
            if raw:
                frames.append(_encode_media_frame(raw, col, meta, hint))
            return frames
        for key in ("image", "audio", "video", "content", "value"):
            if key in value:
                frames.extend(_decode_media_value(value[key], col, cfg, resolver,
                                                  meta, depth + 1))
        return frames
    if isinstance(value, str) and value.strip():
        # Direct path or URL in a media-typed column.
        if value.startswith(("http://", "https://")) and resolver:
            raw = resolver(value, col.get("name", ""), hint)
            if raw:
                frame_meta = dict(meta)
                frame_meta["flags"] = frame_meta.get("flags", 0) | FLAG_MEDIA_FETCHED
                frames.append(_encode_media_frame(raw, col, frame_meta, hint))
            return frames
        codec = ingest_schema.codec_from_path(value)
        if codec != "unknown":
            return frames
        if len(value) > 64:
            raw, _code = catalog.decode_base64_strict(value, cfg.max_frame_bytes)
            if raw:
                frames.append(_encode_media_frame(raw, col, meta, hint))
        return frames
    return frames


def _decode_text_value(value, col: dict, meta: dict, depth: int = 0) -> list:
    """Extract ordered text frames from a text-typed column value."""
    frames: list = []
    if value is None or depth > 8:
        return frames
    role = col.get("role", "text")
    if isinstance(value, str):
        if value.strip():
            raw = value.encode("utf-8", "strict")
            frames.append((MOD_TEXT, raw, dict(meta)))
        return frames
    if isinstance(value, (list, tuple)):
        for item in value:
            frames.extend(_decode_text_value(item, col, meta, depth + 1))
        return frames
    if isinstance(value, dict):
        # Chat message dict: role/content or type/text.
        role_name = value.get("role") or value.get("from") or ""
        content = value.get("content")
        if content is None:
            content = value.get("value")
        if content is None:
            content = value.get("text")
        if isinstance(content, str):
            prefix = f"{role_name}: " if role_name else ""
            text = prefix + content
            if text.strip():
                frames.append((MOD_TEXT, text.encode("utf-8"), dict(meta)))
            return frames
        if isinstance(content, (list, tuple)):
            sub_meta = dict(meta)
            sub_meta["flags"] = sub_meta.get("flags", 0) | FLAG_INTERLEAVED
            frames.extend(_decode_interleaved(content, col, sub_meta, depth + 1))
            return frames
        for key in ("text", "sentence", "caption", "transcript"):
            if isinstance(value.get(key), str) and value[key].strip():
                frames.append((MOD_TEXT, value[key].encode("utf-8"), dict(meta)))
        # Chat turn dicts ({"user": ..., "assistant": ...}) keep their order.
        for key in ("system", "user", "assistant", "response", "prompt",
                    "answer", "source", "content"):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                prefix = f"{key}: " if key not in ("content",) else ""
                frames.append((MOD_TEXT, (prefix + item).encode("utf-8"),
                               dict(meta)))
        return frames
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        frames.append((MOD_TEXT, f"{role}: {value}".encode("utf-8"), dict(meta)))
    return frames


def _decode_interleaved(items, col: dict, meta: dict, depth: int = 0,
                        cfg=None, resolver=None) -> list:
    """Emit interleaved multimodal content parts in their original order."""
    frames: list = []
    if depth > 6 or not isinstance(items, (list, tuple)):
        return frames
    for index, item in enumerate(items):
        part_meta = dict(meta)
        part_meta["element"] = index
        part_meta["flags"] = part_meta.get("flags", 0) | FLAG_INTERLEAVED
        if isinstance(item, str):
            if item.strip():
                frames.append((MOD_TEXT, item.encode("utf-8"), part_meta))
            continue
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or item.get("modality") or "").lower()
        if kind in ("text", "input_text", "output_text"):
            text = item.get("text") or item.get("content") or ""
            if isinstance(text, str) and text.strip():
                frames.append((MOD_TEXT, text.encode("utf-8"), part_meta))
            continue
        if kind in ("image", "image_url", "input_image"):
            holder = item.get("image") or item.get("image_url") or item.get("url")
            if isinstance(holder, dict) and isinstance(holder.get("url"), str):
                holder = holder["url"]
            col_spec = {"name": col.get("name", "image"), "modality": "image",
                        "role": "image", "codec": "auto"}
            if cfg is not None:
                frames.extend(_decode_media_value(holder, col_spec, cfg, resolver,
                                                  part_meta))
            continue
        if kind in ("audio", "input_audio"):
            holder = item.get("audio") or item.get("input_audio") or item.get("url")
            col_spec = {"name": col.get("name", "audio"), "modality": "audio",
                        "role": "audio", "codec": "auto"}
            if cfg is not None:
                frames.extend(_decode_media_value(holder, col_spec, cfg, resolver,
                                                  part_meta))
            continue
        if kind in ("video", "input_video"):
            holder = item.get("video") or item.get("url")
            col_spec = {"name": col.get("name", "video"), "modality": "video",
                        "role": "video", "codec": "auto"}
            if cfg is not None:
                frames.extend(_decode_media_value(holder, col_spec, cfg, resolver,
                                                  part_meta))
            continue
        if "content" in item:
            content = item["content"]
            if isinstance(content, str):
                if content.strip():
                    frames.append((MOD_TEXT, content.encode("utf-8"), part_meta))
            elif isinstance(content, (list, tuple)):
                frames.extend(_decode_interleaved(content, col, part_meta,
                                                  depth + 1, cfg, resolver))
            continue
        if "text" in item and isinstance(item["text"], str):
            if item["text"].strip():
                frames.append((MOD_TEXT, item["text"].encode("utf-8"), part_meta))
    return frames


def decode_omni_row(entry, cfg: catalog.StreamConfig, columns=None,
                    media_resolver: MediaResolver | None = None) -> tuple:
    """Decode one row into deterministic (modality, bytes, meta) frames.

    When ``columns`` is provided (schema-aware path), every row is walked in
    schema order: types come from datasets-server /info + the Parquet footer,
    media bytes are fetched from cached-asset URLs or decoded from base64, and
    interleaved chat content keeps its original order.  Row-level pairing is
    preserved by keeping all frames of a row contiguous and flagging the first
    and last frame.
    """
    if not isinstance(entry, dict):
        return [], catalog.ERR_EMPTY_ROW
    row = entry.get("row", {})
    validated, code = catalog.validate_row(row, cfg)
    if validated is None:
        return [], code
    frames: list = []
    if columns:
        for col in columns:
            name = col.get("name")
            if name not in validated:
                continue
            value = validated.get(name)
            if value is None:
                continue
            meta = {"column": name, "role": col.get("role", "text"),
                    "flags": 0}
            modality = col.get("modality", "unknown")
            if modality in ("image", "audio", "video"):
                frames.extend(_decode_media_value(value, col, cfg,
                                                  media_resolver, meta))
            elif modality in ("label", "emotion", "timestamps"):
                role = col.get("role", modality)
                text = f"{role}: {value}" if isinstance(value, (str, int, float, bool)) \
                    else json.dumps(value, sort_keys=True)[:4096]
                if text.strip():
                    frames.append((MOD_TEXT, text.encode("utf-8"), meta))
            else:
                # Chat/interleaved columns: walk parts in order when present.
                if isinstance(value, (list, tuple)) and any(
                        isinstance(item, dict) and "type" in item for item in value):
                    frames.extend(_decode_interleaved(
                        value, col, meta, 0, cfg, media_resolver))
                else:
                    frames.extend(_decode_text_value(value, col, meta))
    else:
        # Legacy key-order path (kept for offline tests / unknown schemas).
        for key, value in validated.items():
            if isinstance(value, str):
                if not value.strip():
                    continue
                try:
                    raw = value.encode("utf-8", "strict")
                except UnicodeEncodeError:
                    return [], catalog.ERR_MALFORMED_UNICODE
                if len(raw) > cfg.max_row_bytes:
                    return [], catalog.ERR_OVERSIZE
                entropy = catalog.byte_entropy(raw)
                if not math.isfinite(entropy):
                    return [], catalog.ERR_NONFINITE
                if entropy < cfg.min_entropy - 1e-12 or entropy > cfg.max_entropy + 1e-12:
                    return [], catalog.ERR_ENTROPY_RANGE
                frames.append((MOD_TEXT, raw, {"column": key, "role": "text",
                                               "flags": 0}))
            elif isinstance(value, dict):
                col = {"name": key,
                       "modality": "audio" if "audio" in key.lower() else "image",
                       "role": "media", "codec": "auto"}
                if isinstance(value.get("bytes"), str):
                    raw, b64_code = catalog.decode_base64_strict(
                        value["bytes"], cfg.max_frame_bytes)
                    if raw is None:
                        return [], b64_code
                    frames.append((_MODALITY_FRAME[col["modality"]], raw,
                                   {"column": key, "role": "media", "flags": 0}))
                elif isinstance(value.get("src"), str):
                    frames.extend(_decode_media_value(value, col, cfg,
                                                      media_resolver,
                                                      {"column": key,
                                                       "role": "media",
                                                       "flags": 0}))
    if not frames:
        return [], catalog.ERR_EMPTY_ROW
    # Strip any non-serialisable metadata; keep frame tuples stable.
    clean = []
    for modality, payload, meta in frames:
        meta = dict(meta) if isinstance(meta, dict) else {}
        clean.append((int(modality), bytes(payload), meta))
    clean[0][2]["flags"] = clean[0][2].get("flags", 0) | FLAG_ROW_START
    clean[-1][2]["flags"] = clean[-1][2].get("flags", 0) | FLAG_ROW_END
    return clean, catalog.ERR_OK


class StreamError(RuntimeError):
    """Deterministic stream error carrying a stable code."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def _frame_header(modality: int, payload_length: int, timestamp_ms: int = 0,
                  flags: int = 0, meta_w: int = 0, meta_h: int = 0,
                  meta_sr: int = 0) -> bytes:
    if payload_length > 0xFFFFFFFF:
        raise ValueError("Omni frame payload exceeds 32-bit length field")
    packed_hs = (meta_h & 0xFFFF) | ((meta_sr & 0xFFFF) << 16)
    return struct.pack(
        "<IIIIQII",
        WBOF_MAGIC,
        modality & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        payload_length,
        timestamp_ms & 0xFFFFFFFFFFFFFFFF,
        meta_w & 0xFFFFFFFF,
        packed_hs,
    )


def pack_omni_frame(modality: int, payload: bytes, timestamp_ms: int = 0,
                    flags: int = 0, meta_w: int = 0, meta_h: int = 0,
                    meta_sr: int = 0) -> bytes:
    return _frame_header(modality, len(payload), timestamp_ms, flags,
                         meta_w, meta_h, meta_sr) + payload


def _emit_frame(out, buffer, modality: int, payload: bytes, timestamp_ms: int = 0,
                flags: int = 0, meta_w: int = 0, meta_h: int = 0,
                meta_sr: int = 0, hasher=None, stats=None) -> None:
    """Write one WBOF frame through a reused bounded buffer."""
    header = _frame_header(modality, len(payload), timestamp_ms, flags,
                           meta_w, meta_h, meta_sr)
    if len(header) + len(payload) <= buffer.capacity:
        buffer.reset()
        buffer.append(header)
        view = buffer.append(payload)
        out.write(view)
    else:
        out.write(header)
        chunk = max(1, buffer.capacity)
        for start in range(0, len(payload), chunk):
            out.write(payload[start:start + chunk])
    if hasher is not None:
        hasher.update(header)
        hasher.update(payload)
    if stats is not None:
        stats.bytes_emitted += len(header) + len(payload)
        stats.frames_emitted += 1
        stats.add_buffer(buffer)


def make_synthetic_wav_pcm16(sr: int = 16000, duration_s: float = 0.25, freq: float = 440.0) -> bytes:
    n_samples = int(sr * duration_s)
    pcm = bytearray(n_samples * 2)
    for i in range(n_samples):
        val = int(max(-32767, min(32767, round(12000.0 * math.sin(2.0 * math.pi * freq * i / sr)))))
        struct.pack_into("<h", pcm, i * 2, val)
    data_sz = len(pcm)
    riff = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_sz, b"WAVE",
        b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
        b"data", data_sz,
    )
    return riff + bytes(pcm)


def _silence_broken_stdout() -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError):
        pass


def emit_offline_sample(out, count: int, cfg: catalog.StreamConfig | None = None,
                        counters: catalog.StreamCounters | None = None) -> None:
    cfg = (cfg or catalog.StreamConfig()).validate()
    stats = counters or catalog.StreamCounters(cfg.fingerprint(), cfg.history_max_codes)
    buffer = catalog.BoundedByteBuffer(max(64, min(cfg.max_buffer_bytes, 1 << 20)))
    for idx in range(count):
        ts = idx * 250
        txt = f"omni_sample_{idx}: unified Poincare RGB canvas".encode("utf-8")
        _emit_frame(out, buffer, MOD_TEXT, txt, timestamp_ms=ts, stats=stats)
        img = bytes([(idx * 17 + i) & 0xFF for i in range(16 * 16 * 3)])
        _emit_frame(out, buffer, MOD_IMAGE, img, timestamp_ms=ts,
                    meta_w=16, meta_h=16, stats=stats)
        wav = make_synthetic_wav_pcm16(16000, 0.05, 440.0 + 40.0 * (idx % 5))
        _emit_frame(out, buffer, MOD_RAW_AUDIO, wav, timestamp_ms=ts,
                    meta_sr=16000, stats=stats)
        stats.rows_seen += 1
        stats.rows_emitted += 1
    stats.add_buffer(buffer)
    out.flush()


def _rows_url(dataset: str, config: str, split: str, offset: int, page: int) -> str:
    query = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": page,
    })
    return f"https://datasets-server.huggingface.co/rows?{query}"


def _fetch_page(dataset: str, config: str, split: str, offset: int, page: int,
                cfg: catalog.StreamConfig) -> tuple[bytes, list]:
    url = _rows_url(dataset, config, split, offset, page)
    last_exc = None
    for attempt in range(max(1, cfg.max_retries)):
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuOmniStreamer"})
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                body = resp.read(cfg.max_buffer_bytes + 1)
            if len(body) > cfg.max_buffer_bytes:
                raise ValueError(catalog.ERR_OVERSIZE)
            text, code = catalog.decode_utf8_strict(body)
            if text is None:
                raise ValueError(code)
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError(f"row response is {type(payload).__name__}, expected object")
            rows = payload.get("rows", [])
            if not isinstance(rows, list):
                raise ValueError("row response 'rows' is not a list")
            for item in rows:
                if not isinstance(item, dict):
                    raise ValueError("row response contains a non-object entry")
            return body, rows
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.HTTPException, json.JSONDecodeError,
                UnicodeDecodeError, ValueError) as exc:
            last_exc = exc
            if attempt + 1 < max(1, cfg.max_retries):
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                continue
            raise RuntimeError(
                f"failed to fetch rows after {cfg.max_retries} attempts: {last_exc}") from exc
    raise RuntimeError(f"failed to fetch rows: {last_exc}")


def _fetch_rows(dataset: str, config: str, split: str, offset: int, page: int,
                max_retries: int = 4, timeout: int = 15) -> list:
    cfg = catalog.StreamConfig(
        page_size=max(1, min(4096, int(page))),
        max_retries=max(1, min(16, int(max_retries))),
        timeout_s=max(0.1, float(timeout)),
    ).validate()
    _, rows = _fetch_page(dataset, config, split, offset, page, cfg)
    return rows


def page_source_id(dataset: str, config: str, split: str, offset: int, length: int) -> str:
    return f"{dataset}|{config}|{split}|offset={offset}|length={length}"


def _load_manifest(path: str) -> dict[str, dict]:
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        raise StreamError(catalog.ERR_PROVENANCE_MISSING, str(exc)) from exc
    text, code = catalog.decode_utf8_strict(raw)
    if text is None:
        raise StreamError(code)
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StreamError(catalog.ERR_PROVENANCE_MISSING, str(exc)) from exc
    if not isinstance(doc, dict):
        raise StreamError(catalog.ERR_PROVENANCE_MISSING)
    check = catalog.verify_provenance_manifest(doc)
    if not check["ok"]:
        first = sorted(check["codes"])[0] if check["codes"] else catalog.ERR_PROVENANCE_CHECKSUM
        raise StreamError(first)
    return {
        str(item.get("source_id")): item
        for item in doc.get("sources", [])
        if isinstance(item, dict)
    }


def _write_manifest(path: str, records: list[dict], origin: str) -> None:
    doc = catalog.build_provenance_manifest(
        [catalog.SourceProvenance.from_dict(record) for record in records], origin=origin)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2, sort_keys=True)


def stream_hf_rows(dataset: str, config: str, split: str, limit: int, out,
                   cfg: catalog.StreamConfig | None = None,
                   counters: catalog.StreamCounters | None = None,
                   manifest_path: str = "", manifest_out: str = "",
                   checkpoint_in: str = "", checkpoint_out: str = "",
                   source_revision: str = "", source_license: str = "",
                   fetch_fn=None, decoder=None, columns=None,
                   column_columns=None,
                   media_resolver: MediaResolver | None = None) -> int:
    """Batched prefetch + parallel decode with deterministic merge order."""
    cfg = (cfg or catalog.StreamConfig()).validate()
    stats = counters or catalog.StreamCounters(cfg.fingerprint(), cfg.history_max_codes)
    if limit < 0:
        raise StreamError(catalog.ERR_INVALID_LENGTH)
    if limit == 0:
        return 0
    start_offset = cfg.page_offset
    resume_emitted = 0
    if checkpoint_in:
        try:
            with open(checkpoint_in, "rb") as handle:
                raw_checkpoint = handle.read()
        except OSError as exc:
            raise StreamError(catalog.ERR_CHECKPOINT_TRUNCATED, str(exc)) from exc
        state, code = catalog.decode_checkpoint(raw_checkpoint)
        if code != catalog.ERR_OK:
            raise StreamError(code)
        if state.get("config_fingerprint") != cfg.fingerprint():
            raise StreamError(catalog.ERR_CHECKPOINT_FINGERPRINT)
        if (state.get("dataset") != dataset or state.get("config") != config
                or state.get("split") != split):
            raise StreamError(catalog.ERR_CHECKPOINT_FINGERPRINT)
        start_offset = max(0, int(state.get("next_offset", start_offset)))
        resume_emitted = max(0, int(state.get("emitted", 0)))
    manifest_map = _load_manifest(manifest_path) if manifest_path else None
    meta: dict = {}
    if not source_revision or not source_license:
        meta = catalog.resolve_dataset_provenance(dataset, timeout=cfg.timeout_s)
    revision = source_revision or meta.get("revision") or "unresolved"
    license_name = source_license or meta.get("license") or "unknown"
    provenance_records: list[dict] = []
    output_hasher = hashlib.sha256()
    buffer = catalog.BoundedByteBuffer(max(64, cfg.max_buffer_bytes))
    fetch = fetch_fn or (lambda page_offset, page_length: _fetch_page(
        dataset, config, split, page_offset, page_length, cfg))
    if columns is None:
        columns = column_columns
    decode = decoder
    if decode is None:
        decode = (lambda entry, c: decode_omni_row(entry, c, columns,
                                                   media_resolver))
    emitted = 0
    rows_left = limit
    page_cursor = start_offset
    next_submit = 0
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=cfg.workers, thread_name_prefix="wubu-omni")
    pending: dict[int, tuple] = {}
    try:
        def submit_next() -> bool:
            nonlocal next_submit, page_cursor, rows_left
            if rows_left <= 0:
                return False
            page_length = catalog.plan_page(rows_left, 0, cfg.page_size, cfg.max_rows).length
            if page_length <= 0:
                return False
            page_offset = page_cursor
            page_cursor += page_length
            rows_left -= page_length
            pending[next_submit] = (
                pool.submit(fetch, page_offset, page_length), page_offset, page_length)
            next_submit += 1
            return True

        while emitted < limit:
            while len(pending) < cfg.queue_depth:
                if not submit_next():
                    break
            if not pending:
                break
            page_index = min(pending)
            future, page_offset, page_length = pending.pop(page_index)
            body, rows = future.result()
            stats.shards_seen += 1
            stats.bytes_fetched += len(body)
            source_id = page_source_id(dataset, config, split, page_offset, page_length)
            prov_record = catalog.SourceProvenance(
                source_id=source_id,
                kind="hf-page",
                revision=revision,
                license=license_name,
                sha256=catalog.sha256_bytes(body),
                bytes=len(body),
                url=_rows_url(dataset, config, split, page_offset, page_length),
            )
            stats.shards_provenanced += 1
            if manifest_map is not None:
                expected_doc = manifest_map.get(source_id)
                if expected_doc is None:
                    stats.shards_failed += 1
                    stats.record(catalog.ERR_PROVENANCE_MISSING)
                    raise StreamError(catalog.ERR_PROVENANCE_MISSING, source_id)
                expected = catalog.SourceProvenance.from_dict(expected_doc)
                ok, code = catalog.verify_provenance_bytes(expected, body)
                if not ok:
                    stats.shards_failed += 1
                    stats.record(code)
                    raise StreamError(code, source_id)
            else:
                ok, code = catalog.validate_provenance_fields(prov_record)
                if not ok:
                    stats.shards_failed += 1
                    stats.record(code)
                    raise StreamError(code, source_id)
            stats.shards_verified += 1
            provenance_records.append(prov_record.to_dict())
            if not rows:
                break
            if cfg.workers > 1 and len(rows) > 1:
                decode_futures = [pool.submit(decode, entry, cfg) for entry in rows]
                decoded = [item.result() for item in decode_futures]
            else:
                decoded = [decode(entry, cfg) for entry in rows]
            for frames, code in decoded:
                if emitted >= limit:
                    break
                stats.rows_seen += 1
                if code != catalog.ERR_OK:
                    stats.rows_rejected += 1
                    stats.record(code)
                    continue
                timestamp_ms = (resume_emitted + emitted) * 250
                emitted_row = False
                for modality, payload, meta_info in frames:
                    if len(payload) > cfg.max_frame_bytes:
                        stats.record(catalog.ERR_OVERSIZE)
                        continue
                    _emit_frame(
                        out, buffer, modality, payload, timestamp_ms=timestamp_ms,
                        flags=int(meta_info.get("flags", 0)),
                        meta_w=int(meta_info.get("meta_w", 0)),
                        meta_h=int(meta_info.get("meta_h", 0)),
                        meta_sr=int(meta_info.get("meta_sr", 0)),
                        hasher=output_hasher, stats=stats)
                    emitted_row = True
                if emitted_row:
                    stats.rows_emitted += 1
                    emitted += 1
                else:
                    stats.rows_rejected += 1
                    stats.record(catalog.ERR_EMPTY_ROW)
            if checkpoint_out:
                checkpoint_state = {
                    "format": "wubu-stream-checkpoint",
                    "config_fingerprint": cfg.fingerprint(),
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "next_offset": page_offset + page_length,
                    "emitted": resume_emitted + emitted,
                    "output_sha256": output_hasher.hexdigest(),
                }
                try:
                    with open(checkpoint_out, "wb") as handle:
                        handle.write(catalog.encode_checkpoint(checkpoint_state))
                except OSError as exc:
                    stats.record(catalog.ERR_OTHER)
                    raise StreamError(catalog.ERR_OTHER, str(exc)) from exc
            if len(rows) < page_length:
                break
    finally:
        for item in pending.values():
            item[0].cancel()
        pool.shutdown(wait=True)
        out.flush()
        if manifest_out:
            _write_manifest(manifest_out, provenance_records, f"stream_omni:{dataset}")
    return emitted


def load_atlas_media_entries(atlas_path: str, domains=None) -> list:
    """Return atlas entries that carry real inline media columns."""
    with open(atlas_path, "r", encoding="utf-8") as handle:
        atlas = json.load(handle)
    wanted = {d.strip() for d in (domains or []) if d.strip()}
    entries = []
    for domain, stages in (atlas.get("domains") or {}).items():
        if wanted and domain not in wanted:
            continue
        if not isinstance(stages, dict):
            continue
        for stage, modalities in stages.items():
            if not isinstance(modalities, dict):
                continue
            for modality, items in modalities.items():
                if not isinstance(items, list):
                    continue
                for entry in items:
                    if not isinstance(entry, dict):
                        continue
                    if str(entry.get("role", "train")) != "train":
                        continue
                    columns = entry.get("columns") or []
                    media_columns = [
                        col for col in columns
                        if isinstance(col, dict)
                        and str(col.get("modality") or "") in media.MEDIA_MODALITIES
                    ]
                    if not media_columns:
                        continue
                    entries.append({
                        "dataset": str(entry.get("dataset") or ""),
                        "config": str(entry.get("config") or "default"),
                        "split": str(entry.get("split") or "train"),
                        "domain": domain,
                        "stage": stage,
                        "modality": modality,
                        "license": str(entry.get("license") or ""),
                        "columns": columns,
                        "media_columns": media_columns,
                    })
    return entries


def stream_atlas_media(atlas_path: str, domains: list, limit: int, out,
                       cfg: catalog.StreamConfig | None = None,
                       counters: catalog.StreamCounters | None = None,
                       limit_per_dataset: int = 0) -> dict:
    """Stream each atlas media entry through the shared WBOF encoder path."""
    cfg = (cfg or catalog.StreamConfig()).validate()
    stats = counters or catalog.StreamCounters(cfg.fingerprint(), cfg.history_max_codes)
    entries = load_atlas_media_entries(atlas_path, domains)
    report = {"datasets": [], "frames": 0, "rows": 0, "media_datasets": 0, "errors": []}
    remaining = limit
    per_dataset = limit_per_dataset or limit
    for entry in entries:
        if remaining <= 0:
            break
        dataset_limit = min(remaining, per_dataset)
        if dataset_limit <= 0:
            break
        before = stats.rows_emitted
        before_frames = stats.frames_emitted
        try:
            stream_hf_rows(
                entry["dataset"], entry["config"], entry["split"], dataset_limit,
                out, cfg=cfg, counters=stats,
                source_revision="atlas",
                source_license=entry.get("license") or "unknown",
                column_columns=entry["columns"],
                media_resolver=MediaResolver(cfg))
        except Exception as exc:
            stats.record(catalog.ERR_OTHER)
            report["errors"].append({
                "dataset": entry["dataset"], "config": entry["config"],
                "error": "%s: %s" % (type(exc).__name__, str(exc)[:200]),
            })
            continue
        emitted = stats.rows_emitted - before
        frames = stats.frames_emitted - before_frames
        remaining -= emitted
        report["rows"] += emitted
        report["frames"] += frames
        if emitted > 0:
            report["media_datasets"] += 1
        report["datasets"].append({
            "dataset": entry["dataset"],
            "config": entry["config"],
            "split": entry["split"],
            "domain": entry["domain"],
            "modality": entry["modality"],
            "rows": emitted,
            "frames": frames,
            "media_columns": [c.get("name") for c in entry["media_columns"]],
        })
    out.flush()
    return report


def config_from_namespace(args) -> catalog.StreamConfig:
    return catalog.StreamConfig(
        batch_rows=args.page_size,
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-download multimodal HF Parquet -> WBOF Omni streamer")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--config", default="sample-10BT")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--offline-selftest", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--page-size", type=int, default=20)
    ap.add_argument("--queue-depth", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--max-row-bytes", type=int, default=1 << 20)
    ap.add_argument("--max-frame-bytes", type=int, default=32 << 20)
    ap.add_argument("--max-buffer-bytes", type=int, default=8 << 20)
    ap.add_argument("--max-rows", type=int, default=1 << 20)
    ap.add_argument("--max-row-chars", type=int, default=1 << 20)
    ap.add_argument("--min-entropy", type=float, default=0.0)
    ap.add_argument("--max-entropy", type=float, default=8.0)
    ap.add_argument("--min-sha-verify-ratio", type=float, default=0.99)
    ap.add_argument("--history-max-codes", type=int, default=32)
    ap.add_argument("--manifest-in", default="")
    ap.add_argument("--manifest-out", default="")
    ap.add_argument("--checkpoint-in", default="")
    ap.add_argument("--checkpoint-out", default="")
    ap.add_argument("--source-revision", default="")
    ap.add_argument("--source-license", default="")
    ap.add_argument("--atlas", default="",
                    help="Stream media columns from data/atlas/atlas.json")
    ap.add_argument("--atlas-domains", default="audio_speech,vision_rgb,video_omni")
    ap.add_argument("--atlas-limit-per-dataset", type=int, default=1)
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--stats-jsonl", default="")
    ap.add_argument("--no-schema", action="store_true",
                    help="skip /info + Parquet footer schema classification")
    ap.add_argument("--no-media", action="store_true",
                    help="do not fetch remote cached-asset media URLs")
    ap.add_argument("--media-max-bytes", type=int, default=0,
                    help="per-media byte cap (0 = cfg.max_frame_bytes)")
    ap.add_argument("--schema-json", default="",
                    help="write the classified column schema plan to a JSON file")
    return ap


def parse_frames(raw: bytes) -> list[dict]:
    """Parse WBOF frames from a byte string for round-trip verification."""
    frames = []
    index = 0
    header_size = struct.calcsize("<IIIIQII")
    while index < len(raw):
        if index + header_size > len(raw):
            raise ValueError("truncated WBOF header")
        magic, modality, flags, length, timestamp_ms, meta_w, packed_hs = struct.unpack(
            "<IIIIQII", raw[index:index + header_size])
        if magic != WBOF_MAGIC:
            raise ValueError("bad WBOF magic")
        start = index + header_size
        end = start + length
        if end > len(raw):
            raise ValueError("truncated WBOF payload")
        frames.append({
            "modality": modality,
            "flags": flags,
            "length": length,
            "timestamp_ms": timestamp_ms,
            "meta_w": meta_w,
            "meta_h": packed_hs & 0xFFFF,
            "meta_sr": (packed_hs >> 16) & 0xFFFF,
            "payload": raw[start:end],
        })
        index = end
    return frames


def _synthetic_rows(count: int) -> list[dict]:
    image = base64.b64encode(bytes(range(24))).decode("ascii")
    return [
        {"row": {
            "text": f"synthetic omni row {index} payload {index * 7 % 23}",
            "image": {"bytes": image},
        }}
        for index in range(count)
    ]


def _synthetic_fetch_factory(rows: list[dict], sleep_s: float = 0.0):
    def fetch(offset: int, length: int):
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        page_rows = rows[offset:offset + length]
        body = json.dumps(
            {"rows": page_rows}, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return body, page_rows
    return fetch


def run_regression_gate() -> tuple[bool, str]:
    """Fast hermetic malformed-fuzz + boundary + provenance gate (no stdout).

    Invoked by --offline-selftest so the existing regression gate exercises
    the corpus/Omni fetch path on every run.
    """
    cfg = catalog.StreamConfig(
        page_size=4, queue_depth=2, workers=2, max_retries=1, timeout_s=2.0,
        max_row_bytes=128, max_frame_bytes=256, max_buffer_bytes=512,
        max_rows=64, max_row_chars=128).validate()
    templates = [
        lambda: {},
        lambda: {"text": ""},
        lambda: {"text": "bad\ud800"},
        lambda: {"text": "ok", "length": float("nan")},
        lambda: {"text": "ok", "length": -1},
        lambda: {"image": {"bytes": "!!!not-base64!!!"}},
        lambda: {"text": "a" * (cfg.max_row_bytes + 1)},
        lambda: {"value": float("inf")},
    ]
    admitted = 0
    gate_rows = [template() for template in templates]
    for index in range(2000):
        row = gate_rows[index % len(gate_rows)]
        validated, _ = catalog.validate_row(row, cfg)
        if validated is not None:
            frames, frame_code = decode_omni_row({"row": validated}, cfg)
            if frame_code == catalog.ERR_OK or frames:
                admitted += 1
    if admitted:
        return False, f"malformed rows admitted={admitted}"
    for total in range(256):
        plans = list(catalog.iter_page_plans(total, 4, 16))
        if sum(plan.length for plan in plans) != total:
            return False, f"boundary partition total={total}"
    payload = b'{"rows":[]}'
    prov = catalog.SourceProvenance(
        "gate", "hf-page", "rev", "mit", catalog.sha256_bytes(payload), len(payload))
    if catalog.verify_provenance_bytes(prov, payload) != (True, catalog.ERR_OK):
        return False, "provenance verification"
    encoded = catalog.encode_minhash_state(list(range(0, 512, 2)))
    decoded, code = catalog.decode_minhash_state(encoded)
    if code != catalog.ERR_OK or decoded != list(range(0, 512, 2)):
        return False, "minhash state roundtrip"
    return True, "OK"


def run_self_test() -> int:
    failures: list[str] = []
    started = time.perf_counter()

    def check(condition, label: str) -> None:
        if condition:
            print(f"[PASS] {label}")
        else:
            print(f"[FAIL] {label}")
            failures.append(label)

    import io

    parsed = build_parser().parse_args([])
    default_cfg = config_from_namespace(parsed)
    override = build_parser().parse_args(["--page-size", "3", "--min-entropy", "1.25"])
    override_cfg = config_from_namespace(override)
    check(override_cfg.page_size == 3 and override_cfg.min_entropy == 1.25,
          "config CLI roundtrip")
    check(override_cfg.fingerprint() != default_cfg.fingerprint(),
          "config fingerprint tracks CLI overrides")

    out = io.BytesIO()
    emit_offline_sample(out, 0)
    check(out.getvalue() == b"", "offline sample limit 0 emits nothing")
    out = io.BytesIO()
    emit_offline_sample(out, 4)
    frames = parse_frames(out.getvalue())
    check(len(frames) == 12, "offline sample limit 4 emits three frames per row")
    check(all(frame["timestamp_ms"] == (i // 3) * 250 for i, frame in enumerate(frames)),
          "offline sample timestamps deterministic")

    cfg_small = catalog.StreamConfig(
        page_size=4, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
        max_row_bytes=4096, max_frame_bytes=8192, max_buffer_bytes=256,
        max_rows=64, max_row_chars=4096).validate()
    rows = _synthetic_rows(24)
    seq_out = io.BytesIO()
    seq_stats = catalog.StreamCounters(cfg_small.fingerprint(), cfg_small.history_max_codes)
    _ = stream_hf_rows("synthetic/dataset", "default", "train", 24, seq_out,
                       cfg=cfg_small, counters=seq_stats,
                       source_revision="rev-synthetic", source_license="mit",
                       fetch_fn=_synthetic_fetch_factory(rows))
    check(len(parse_frames(seq_out.getvalue())) == 48, "synthetic stream emits expected frames")
    check(seq_stats.shards_verified == seq_stats.shards_provenanced,
          "100% of streamed shards carry verified provenance")
    check(seq_stats.buffered_peak_bytes <= cfg_small.max_buffer_bytes,
          "stream stays inside bounded byte buffer")
    check(len(seq_stats.error_codes()) <= cfg_small.history_max_codes,
          "stream counter histogram cardinality bounded")

    par_cfg = catalog.StreamConfig(
        page_size=4, queue_depth=4, workers=4, max_retries=1, timeout_s=5.0,
        max_row_bytes=4096, max_frame_bytes=8192, max_buffer_bytes=256,
        max_rows=64, max_row_chars=4096).validate()
    par_out = io.BytesIO()
    par_stats = catalog.StreamCounters(par_cfg.fingerprint(), par_cfg.history_max_codes)
    _ = stream_hf_rows("synthetic/dataset", "default", "train", 24, par_out,
                       cfg=par_cfg, counters=par_stats,
                       source_revision="rev-synthetic", source_license="mit",
                       fetch_fn=_synthetic_fetch_factory(rows))
    check(par_out.getvalue() == seq_out.getvalue(),
          "parallel decode output is byte-identical to sequential")
    check(par_stats.shards_verified == par_stats.shards_provenanced == seq_stats.shards_provenanced,
          "parallel run preserves shard provenance counts")

    timing_cfg_seq = catalog.StreamConfig(
        page_size=4, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
        max_row_bytes=4096, max_frame_bytes=8192, max_buffer_bytes=256,
        max_rows=64, max_row_chars=4096).validate()
    timing_cfg_par = catalog.StreamConfig(
        page_size=4, queue_depth=4, workers=4, max_retries=1, timeout_s=5.0,
        max_row_bytes=4096, max_frame_bytes=8192, max_buffer_bytes=256,
        max_rows=64, max_row_chars=4096).validate()
    fetch_slow = _synthetic_fetch_factory(_synthetic_rows(48), sleep_s=0.01)

    def _timed_stream(timing_cfg) -> float:
        started = time.perf_counter()
        stream_hf_rows("synthetic/dataset", "default", "train", 48, io.BytesIO(),
                       cfg=timing_cfg, source_revision="rev", source_license="mit",
                       fetch_fn=fetch_slow)
        return max(1e-6, time.perf_counter() - started)

    _timed_stream(timing_cfg_seq)
    _timed_stream(timing_cfg_par)
    seq_elapsed = min(_timed_stream(timing_cfg_seq) for _ in range(3))
    par_elapsed = min(_timed_stream(timing_cfg_par) for _ in range(3))
    speedup = seq_elapsed / par_elapsed
    check(speedup >= 2.0,
          f"batched prefetch speedup {speedup:.2f}x >= 2.0x with identical output")

    with tempfile.TemporaryDirectory(prefix="wubu_omni_selftest_") as tmp:
        manifest_path = os.path.join(tmp, "manifest.json")
        stream_hf_rows("synthetic/dataset", "default", "train", 8, io.BytesIO(),
                       cfg=cfg_small, source_revision="rev-synthetic",
                       source_license="mit", manifest_out=manifest_path,
                       fetch_fn=_synthetic_fetch_factory(rows))
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest_doc = json.load(handle)
        check(all(item["revision"] and item["license"] and len(item["sha256"]) == 64
                  for item in manifest_doc["sources"]),
              "streamed shards carry revision, license, and SHA-256")
        verified_stats = catalog.StreamCounters(cfg_small.fingerprint(),
                                                cfg_small.history_max_codes)
        stream_hf_rows("synthetic/dataset", "default", "train", 8, io.BytesIO(),
                       cfg=cfg_small, counters=verified_stats,
                       source_revision="rev-synthetic", source_license="mit",
                       manifest_path=manifest_path,
                       fetch_fn=_synthetic_fetch_factory(rows))
        check(verified_stats.shards_verified == verified_stats.shards_provenanced
              and verified_stats.shards_failed == 0,
              "manifest hash verification enforces every page")

        def tampered_fetch(offset: int, length: int):
            body, page_rows = _synthetic_fetch_factory(rows)(offset, length)
            return body + b" ", page_rows

        tampered_code = ""
        try:
            stream_hf_rows("synthetic/dataset", "default", "train", 8, io.BytesIO(),
                           cfg=cfg_small, source_revision="rev-synthetic",
                           source_license="mit", manifest_path=manifest_path,
                           fetch_fn=tampered_fetch)
        except StreamError as exc:
            tampered_code = exc.code
        check(tampered_code == catalog.ERR_PROVENANCE_SHA256,
              "tampered shard body rejected with ERR_PROVENANCE_SHA256")

        broken_manifest = dict(manifest_doc)
        broken_manifest["sources"] = [
            dict(item, revision="") for item in manifest_doc["sources"]]
        broken_manifest["checksum_sha256"] = catalog.manifest_checksum(
            broken_manifest["sources"])
        broken_path = os.path.join(tmp, "broken_manifest.json")
        with open(broken_path, "w", encoding="utf-8") as handle:
            json.dump(broken_manifest, handle)
        broken_code = ""
        try:
            stream_hf_rows("synthetic/dataset", "default", "train", 8, io.BytesIO(),
                           cfg=cfg_small, source_revision="rev-synthetic",
                           source_license="mit", manifest_path=broken_path,
                           fetch_fn=_synthetic_fetch_factory(rows))
        except StreamError as exc:
            broken_code = exc.code
        check(broken_code == catalog.ERR_PROVENANCE_FIELD,
              "manifest missing revision rejected deterministically")

        full_cfg = catalog.StreamConfig(
            page_size=4, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
            max_row_bytes=4096, max_frame_bytes=8192, max_buffer_bytes=256,
            max_rows=64, max_row_chars=4096).validate()
        full_out = io.BytesIO()
        stream_hf_rows("synthetic/dataset", "default", "train", 12, full_out,
                       cfg=full_cfg, source_revision="rev", source_license="mit",
                       fetch_fn=_synthetic_fetch_factory(rows))
        prefix_out = io.BytesIO()
        checkpoint_path = os.path.join(tmp, "stream.ckpt")
        stream_hf_rows("synthetic/dataset", "default", "train", 5, prefix_out,
                       cfg=full_cfg, source_revision="rev", source_license="mit",
                       checkpoint_out=checkpoint_path,
                       fetch_fn=_synthetic_fetch_factory(rows))
        with open(checkpoint_path, "rb") as handle:
            checkpoint_raw = handle.read()
        checkpoint_state, checkpoint_code = catalog.decode_checkpoint(checkpoint_raw)
        check(checkpoint_code == catalog.ERR_OK
              and checkpoint_state["next_offset"] == 5
              and checkpoint_state["emitted"] == 5,
              "checkpoint records cursor and emitted count")
        check(checkpoint_state["output_sha256"] ==
              hashlib.sha256(prefix_out.getvalue()).hexdigest(),
              "checkpoint output digest verifies prefix")
        suffix_out = io.BytesIO()
        stream_hf_rows("synthetic/dataset", "default", "train", 7, suffix_out,
                       cfg=full_cfg, source_revision="rev", source_license="mit",
                       checkpoint_in=checkpoint_path,
                       fetch_fn=_synthetic_fetch_factory(rows))
        check(prefix_out.getvalue() + suffix_out.getvalue() == full_out.getvalue(),
              "checkpoint resume replays byte-identical stream")
        corrupt_path = os.path.join(tmp, "corrupt.ckpt")
        corrupt_raw = bytearray(checkpoint_raw)
        corrupt_raw[-1] ^= 0x01
        with open(corrupt_path, "wb") as handle:
            handle.write(bytes(corrupt_raw))
        corrupt_code = ""
        try:
            stream_hf_rows("synthetic/dataset", "default", "train", 1, io.BytesIO(),
                           cfg=full_cfg, source_revision="rev", source_license="mit",
                           checkpoint_in=corrupt_path,
                           fetch_fn=_synthetic_fetch_factory(rows))
        except StreamError as exc:
            corrupt_code = exc.code
        check(corrupt_code == catalog.ERR_CHECKPOINT_CRC,
              "corrupt checkpoint CRC rejected")
        mismatch_cfg = catalog.StreamConfig(
            page_size=4, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
            max_row_bytes=4096, max_frame_bytes=8192, max_buffer_bytes=256,
            max_rows=64, max_row_chars=4096, min_entropy=0.5).validate()
        mismatch_code = ""
        try:
            stream_hf_rows("synthetic/dataset", "default", "train", 1, io.BytesIO(),
                           cfg=mismatch_cfg, source_revision="rev", source_license="mit",
                           checkpoint_in=checkpoint_path,
                           fetch_fn=_synthetic_fetch_factory(rows))
        except StreamError as exc:
            mismatch_code = exc.code
        check(mismatch_code == catalog.ERR_CHECKPOINT_FINGERPRINT,
              "checkpoint config fingerprint mismatch rejected")

        stats_path = os.path.join(tmp, "stats.jsonl")
        seq_stats.write_jsonl(stats_path, {"dataset": "synthetic/dataset"})
        with open(stats_path, "r", encoding="utf-8") as handle:
            stats_line = json.loads(handle.readline())
        check(all(field in stats_line for field in (
            "timestamp_unix", "elapsed_s", "config_fingerprint", "rows_emitted",
            "shards_verified", "errors_total", "error_codes")),
            "stream stats JSONL fields populated")

        fuzz_cfg = catalog.StreamConfig(
            page_size=4, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
            max_row_bytes=128, max_frame_bytes=256, max_buffer_bytes=512,
            max_rows=64, max_row_chars=128).validate()
        templates = [
            lambda: {},
            lambda: {"text": ""},
            lambda: {"text": "bad\ud800"},
            lambda: {"text": "ok", "length": float("nan")},
            lambda: {"text": "ok", "length": -1},
            lambda: {"image": {"bytes": "!!!not-base64!!!"}},
            lambda: {"text": "a" * (fuzz_cfg.max_row_bytes + 1)},
            lambda: {"value": float("inf")},
        ]
        rng = random.Random(20261226)
        fuzz_rows = [template() for template in templates]
        fuzz_rows.append(
            {"text": "".join(chr(rng.randrange(0xD800, 0xE000)) for _ in range(4))})
        admitted = 0
        for index in range(10000):
            row = fuzz_rows[index % len(fuzz_rows)]
            validated, code = catalog.validate_row(row, fuzz_cfg)
            if validated is not None:
                frames, frame_code = decode_omni_row({"row": validated}, fuzz_cfg)
                if frame_code == catalog.ERR_OK:
                    admitted += 1
            elif code == catalog.ERR_OK:
                admitted += 1
        check(admitted == 0, "10000 malformed Omni fuzz rows admitted zero records")
        bad_code = ""
        frames, bad_code = decode_omni_row(
            {"row": {"audio": {"bytes": "%%%bad%%%"}}}, fuzz_cfg)
        check(frames == [] and bad_code == catalog.ERR_BAD_BASE64,
              "malformed base64 rejected before frame emission")
        nan_code = ""
        _, nan_code = decode_omni_row({"row": {"text": "ok", "size": float("nan")}}, fuzz_cfg)
        check(nan_code == catalog.ERR_NONFINITE, "NaN length rejected")

    elapsed = time.perf_counter() - started
    check(elapsed <= 2.0, f"self-test runtime {elapsed:.3f}s <= 2s")
    if failures:
        print(f"SELF-TEST FAILED: {len(failures)} check(s)")
        return 1
    print("SELF-TEST PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.limit < 0:
        sys.stderr.write("[stream_omni] --limit must be >= 0\n")
        return 2
    try:
        cfg = config_from_namespace(args)
    except ValueError as exc:
        sys.stderr.write(f"[stream_omni] {exc}\n")
        return 2
    stats = catalog.StreamCounters(cfg.fingerprint(), cfg.history_max_codes)
    extra = {
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "limit": args.limit,
    }
    if args.atlas:
        extra["atlas"] = args.atlas
        extra["atlas_domains"] = args.atlas_domains
    out = sys.stdout.buffer
    rc = 0
    try:
        if args.offline_selftest:
            gate_ok, gate_detail = run_regression_gate()
            if not gate_ok:
                sys.stderr.write(f"[stream_omni] regression gate failed: {gate_detail}\n")
                return 1
            emit_offline_sample(out, args.limit, cfg=cfg, counters=stats)
        elif args.atlas:
            domains = [d.strip() for d in args.atlas_domains.split(",") if d.strip()]
            try:
                report = stream_atlas_media(
                    args.atlas, domains, args.limit, out, cfg=cfg, counters=stats,
                    limit_per_dataset=args.atlas_limit_per_dataset)
                sys.stderr.write(
                    f"[stream_omni] atlas media rows={report['rows']} "
                    f"frames={report['frames']} datasets={report['media_datasets']}\n")
            except BrokenPipeError:
                _silence_broken_stdout()
            except StreamError as exc:
                sys.stderr.write(f"[stream_omni] {exc}\n")
                rc = 3
        else:
            columns = None
            schema_info = None
            if not args.no_schema:
                try:
                    schema_info = ingest_schema.classify_dataset(
                        args.dataset, args.config, args.split,
                        timeout=cfg.timeout_s)
                    columns = schema_info.get("columns") or None
                except Exception as exc:
                    sys.stderr.write(
                        f"[stream_omni] schema classification unavailable ({exc}); "
                        "falling back to row keys\n")
            if args.schema_json and schema_info is not None:
                with open(args.schema_json, "w", encoding="utf-8") as handle:
                    json.dump(schema_info, handle, indent=2)
                    handle.write("\n")
            media_resolver = MediaResolver(
                cfg, max_bytes=args.media_max_bytes or None,
                allow_network=not args.no_media)
            try:
                stream_hf_rows(
                    args.dataset, args.config, args.split, args.limit, out,
                    cfg=cfg, counters=stats,
                    manifest_path=args.manifest_in, manifest_out=args.manifest_out,
                    checkpoint_in=args.checkpoint_in, checkpoint_out=args.checkpoint_out,
                    source_revision=args.source_revision,
                    source_license=args.source_license,
                    columns=columns, media_resolver=media_resolver)
                extra["media_fetched"] = media_resolver.fetched
                extra["media_failed"] = media_resolver.failed
                extra["media_bytes"] = media_resolver.bytes
                if schema_info is not None:
                    extra["modalities"] = schema_info.get("modalities", [])
                    extra["columns"] = len(schema_info.get("columns", []))
            except BrokenPipeError:
                _silence_broken_stdout()
            except StreamError as exc:
                sys.stderr.write(f"[stream_omni] {exc}\n")
                rc = 3
            except (urllib.error.URLError, TimeoutError, ConnectionResetError,
                    http.client.HTTPException, ValueError, RuntimeError) as exc:
                sys.stderr.write(
                    f"[stream_omni] network stream unavailable ({exc}); emitting offline sample\n")
                emit_offline_sample(out, args.limit, cfg=cfg, counters=stats)
    except BrokenPipeError:
        _silence_broken_stdout()
    finally:
        if args.stats_json:
            catalog.write_stats_json(args.stats_json, stats, extra)
        if args.stats_jsonl:
            stats.write_jsonl(args.stats_jsonl, extra)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
