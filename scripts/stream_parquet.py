#!/usr/bin/env python3
"""
stream_parquet.py -- Zero-Download Hugging Face Parquet Streamer with Replay Mixing & Backoff.

Streams UTF-8 text rows directly from any Hugging Face Parquet dataset into
./wubu_v001_fast --stream-stdin with ZERO corpus downloaded to disk, optional
interleaved replay from a local corpus (--replay-file + --replay-ratio) to
prevent catastrophic forgetting, and exponential-backoff HTTP retry on HF API
hiccups. Pure Python stdlib (zero third-party dependencies required).
"""
import argparse
import json
import os
import random
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def fetch_json_with_backoff(url: str, max_retries: int = 6, timeout: int = 25) -> dict:
    last_exc = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuPreTrain-v0.01/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                wait = float(retry_after) if (retry_after and retry_after.isdigit()) else min(30.0, (2.0 ** attempt) + random.uniform(0.0, 0.5))
                sys.stderr.write(f"[stream_parquet] HTTP {exc.code}, retrying in {wait:.1f}s (attempt {attempt + 1}/{max_retries})\n")
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                wait = min(30.0, (2.0 ** attempt) + random.uniform(0.0, 0.5))
                sys.stderr.write(f"[stream_parquet] transient error ({exc}), retrying in {wait:.1f}s (attempt {attempt + 1}/{max_retries})\n")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"failed after {max_retries} retries: {last_exc}")


class ReplayBuffer:
    def __init__(self, path: str, seed: int) -> None:
        with open(path, "rb") as f:
            self.data = f.read()
        self.n = len(self.data)
        self.rng = random.Random(seed)

    def sample_bytes(self, length: int) -> bytes:
        if self.n == 0 or length <= 0:
            return b""
        start = self.rng.randrange(0, self.n)
        if start + length <= self.n:
            return self.data[start:start + length]
        out = bytearray(self.data[start:])
        while len(out) < length:
            need = length - len(out)
            out.extend(self.data[:min(need, self.n)])
        return bytes(out)


def stream_via_hf_parquet_rows(dataset: str, config: str, split: str, field: str,
                               offset: int, batch_rows: int, max_bytes: int,
                               replay_buf: ReplayBuffer | None, replay_ratio: float,
                               out_stream) -> None:
    emitted = 0
    cur_offset = offset
    r_ratio = min(max(replay_ratio, 0.0), 0.90) if replay_buf else 0.0

    while max_bytes <= 0 or emitted < max_bytes:
        params = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": cur_offset,
            "length": batch_rows,
        })
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        payload = fetch_json_with_backoff(url)

        rows = payload.get("rows", [])
        if not rows:
            break

        for item in rows:
            row = item.get("row", {})
            text = row.get(field)
            if not isinstance(text, str) or not text:
                continue
            chunk = (text.replace("\r", "") + "\n\n").encode("utf-8", errors="ignore")
            try:
                out_stream.write(chunk)
                emitted += len(chunk)
                if replay_buf is not None and r_ratio > 0.0:
                    rep_len = max(512, int(len(chunk) * (r_ratio / (1.0 - r_ratio))))
                    rep_chunk = replay_buf.sample_bytes(rep_len) + b"\n\n"
                    out_stream.write(rep_chunk)
                    emitted += len(rep_chunk)
                out_stream.flush()
            except BrokenPipeError:
                return
            if max_bytes > 0 and emitted >= max_bytes:
                return

        cur_offset += len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-download HF Parquet -> UTF-8 streamer with replay mixing & backoff")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="HF Parquet dataset ID")
    ap.add_argument("--config", default="sample-10BT", help="Dataset config name")
    ap.add_argument("--split", default="train", help="Split name")
    ap.add_argument("--field", default="text", help="Text column name")
    ap.add_argument("--offset", type=int, default=0, help="Starting row offset")
    ap.add_argument("--batch-rows", type=int, default=100, help="Rows per Parquet API page (<=100)")
    ap.add_argument("--max-bytes", type=int, default=0, help="Max UTF-8 bytes to stream (0 = infinite)")
    ap.add_argument("--replay-file", default="", help="Optional local replay corpus path to interleave")
    ap.add_argument("--replay-ratio", type=float, default=0.0, help="Fraction of streamed bytes from replay-file (0..0.9)")
    ap.add_argument("--seed", type=int, default=0, help="Replay PRNG seed (0 = time-based)")
    ap.add_argument("--out-file", default="", help="Optional output file path instead of stdout")
    args = ap.parse_args()

    replay_buf = None
    if args.replay_file and args.replay_ratio > 0.0 and os.path.exists(args.replay_file):
        seed = args.seed if args.seed != 0 else int(time.time() * 1000) ^ os.getpid()
        replay_buf = ReplayBuffer(args.replay_file, seed)

    out_fp = None
    try:
        out_stream = open(args.out_file, "wb") if args.out_file else sys.stdout.buffer
        if args.out_file:
            out_fp = out_stream
        stream_via_hf_parquet_rows(
            dataset=args.dataset,
            config=args.config,
            split=args.split,
            field=args.field,
            offset=args.offset,
            batch_rows=min(max(args.batch_rows, 1), 100),
            max_bytes=args.max_bytes,
            replay_buf=replay_buf,
            replay_ratio=args.replay_ratio,
            out_stream=out_stream,
        )
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        sys.stderr.write(f"[stream_parquet] error: {exc}\n")
        return 1
    finally:
        if out_fp is not None:
            out_fp.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
