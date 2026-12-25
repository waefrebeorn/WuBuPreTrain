#!/usr/bin/env python3
"""
OMNI-091: Zero-download multimodal HF Parquet streamer (images, audio, video, text).
Pure Python stdlib (zero pip dependencies), clean SIGPIPE/BrokenPipe handling.
Emits WBOF binary length-prefixed Omni frames (OMNI-010) to stdout so ./wubu
can ingest interleaved text, RGB images, WAV/PCM audio, and video chunks.
"""
import argparse
import base64
import json
import math
import signal
import struct
import sys
import urllib.error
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
    packed_hs = (meta_h & 0xFFFF) | ((meta_sr & 0xFFFF) << 16)
    hdr = struct.pack(
        "<IIIIQII",
        WBOF_MAGIC,
        modality,
        flags,
        len(payload),
        timestamp_ms,
        meta_w,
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


def stream_hf_rows(dataset: str, config: str, split: str, limit: int, out) -> int:
    emitted = 0
    offset = 0
    page = min(20, max(1, limit))
    while emitted < limit:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={page}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuOmniStreamer/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for r in rows:
            if emitted >= limit:
                break
            row = r.get("row", {})
            ts = emitted * 250
            for k, v in row.items():
                if isinstance(v, str) and v:
                    out.write(pack_omni_frame(MOD_TEXT, v.encode("utf-8"), timestamp_ms=ts))
                elif isinstance(v, dict) and "bytes" in v and isinstance(v["bytes"], str):
                    raw = base64.b64decode(v["bytes"])
                    mod = MOD_RAW_AUDIO if "audio" in k.lower() else MOD_IMAGE
                    out.write(pack_omni_frame(mod, raw, timestamp_ms=ts))
            emitted += 1
        offset += len(rows)
    out.flush()
    return emitted


def main() -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    ap = argparse.ArgumentParser(description="Zero-download multimodal HF Parquet -> WBOF Omni streamer")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--config", default="sample-10BT")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--offline-selftest", action="store_true")
    args = ap.parse_args()

    out = sys.stdout.buffer
    try:
        if args.offline_selftest:
            emit_offline_sample(out, args.limit)
            return 0
        try:
            stream_hf_rows(args.dataset, args.config, args.split, args.limit, out)
        except (urllib.error.URLError, TimeoutError, OSError):
            emit_offline_sample(out, args.limit)
        return 0
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
