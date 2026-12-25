#!/usr/bin/env python3
"""
OMNI-091: Zero-download multimodal HF Parquet streamer (images, audio, video, text).
Pure Python stdlib (zero pip dependencies), clean SIGPIPE/BrokenPipe handling.
Emits WBOF binary length-prefixed Omni frames (OMNI-010) to stdout so ./wubu
can ingest interleaved text, RGB images, WAV/PCM audio, and video chunks.
"""
import argparse
import base64
import binascii
import http.client
import json
import math
import os
import signal
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

WBOF_MAGIC = 0x464F4257  # 'W','B','O','F' little-endian
MOD_TEXT = 0
MOD_IMAGE = 1
MOD_ZEPHYR_AUDIO = 2
MOD_RAW_AUDIO = 3
MOD_VIDEO = 4


def pack_omni_frame(modality: int, payload: bytes, timestamp_ms: int = 0,
                    flags: int = 0, meta_w: int = 0, meta_h: int = 0,
                    meta_sr: int = 0) -> bytes:
    if len(payload) > 0xFFFFFFFF:
        raise ValueError("Omni frame payload exceeds 32-bit length field")
    packed_hs = (meta_h & 0xFFFF) | ((meta_sr & 0xFFFF) << 16)
    hdr = struct.pack(
        "<IIIIQII",
        WBOF_MAGIC,
        modality & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        len(payload),
        timestamp_ms & 0xFFFFFFFFFFFFFFFF,
        meta_w & 0xFFFFFFFF,
        packed_hs,
    )
    return hdr + payload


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


def emit_offline_sample(out, count: int) -> None:
    for idx in range(count):
        ts = idx * 250
        txt = f"omni_sample_{idx}: unified Poincare RGB canvas".encode("utf-8")
        out.write(pack_omni_frame(MOD_TEXT, txt, timestamp_ms=ts))
        img = bytes([(idx * 17 + i) & 0xFF for i in range(16 * 16 * 3)])
        out.write(pack_omni_frame(MOD_IMAGE, img, timestamp_ms=ts, meta_w=16, meta_h=16))
        wav = make_synthetic_wav_pcm16(16000, 0.05, 440.0 + 40.0 * (idx % 5))
        out.write(pack_omni_frame(MOD_RAW_AUDIO, wav, timestamp_ms=ts, meta_sr=16000))
    out.flush()


def _fetch_rows(dataset: str, config: str, split: str, offset: int, page: int,
                max_retries: int = 4, timeout: int = 15) -> list:
    query = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": page,
    })
    url = f"https://datasets-server.huggingface.co/rows?{query}"
    last_exc = None
    for attempt in range(max(1, max_retries)):
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuOmniStreamer/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"row response is {type(payload).__name__}, expected object")
            rows = payload.get("rows", [])
            if not isinstance(rows, list):
                raise ValueError("row response 'rows' is not a list")
            for item in rows:
                if not isinstance(item, dict):
                    raise ValueError("row response contains a non-object entry")
            return rows
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.HTTPException, json.JSONDecodeError,
                UnicodeDecodeError, ValueError) as exc:
            last_exc = exc
            if attempt + 1 < max(1, max_retries):
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                continue
            raise RuntimeError(f"failed to fetch rows after {max_retries} attempts: {last_exc}") from exc
    raise RuntimeError(f"failed to fetch rows: {last_exc}")


def stream_hf_rows(dataset: str, config: str, split: str, limit: int, out) -> int:
    emitted = 0
    offset = 0
    page = min(20, max(1, limit))
    while emitted < limit:
        rows = _fetch_rows(dataset, config, split, offset, page)
        if not rows:
            break
        for r in rows:
            if emitted >= limit:
                break
            row = r.get("row", {})
            if not isinstance(row, dict):
                continue
            ts = emitted * 250
            for key, value in row.items():
                if isinstance(value, str) and value:
                    out.write(pack_omni_frame(MOD_TEXT, value.encode("utf-8"), timestamp_ms=ts))
                elif isinstance(value, dict) and "bytes" in value and isinstance(value["bytes"], str):
                    try:
                        raw = base64.b64decode(value["bytes"], validate=True)
                    except (ValueError, binascii.Error):
                        continue
                    mod = MOD_RAW_AUDIO if "audio" in key.lower() else MOD_IMAGE
                    out.write(pack_omni_frame(mod, raw, timestamp_ms=ts))
            emitted += 1
        offset += len(rows)
    out.flush()
    return emitted


def main() -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    ap = argparse.ArgumentParser(description="Zero-download multimodal HF Parquet -> WBOF Omni streamer")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--config", default="sample-10BT")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--offline-selftest", action="store_true")
    args = ap.parse_args()
    if args.limit < 0:
        sys.stderr.write("[stream_omni] --limit must be >= 0\n")
        return 2

    out = sys.stdout.buffer
    try:
        if args.offline_selftest:
            emit_offline_sample(out, args.limit)
            return 0
        try:
            stream_hf_rows(args.dataset, args.config, args.split, args.limit, out)
        except BrokenPipeError:
            _silence_broken_stdout()
            return 0
        except (urllib.error.URLError, TimeoutError, ConnectionResetError,
                http.client.HTTPException, ValueError, RuntimeError) as exc:
            sys.stderr.write(f"[stream_omni] network stream unavailable ({exc}); emitting offline sample\n")
            emit_offline_sample(out, args.limit)
        return 0
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
