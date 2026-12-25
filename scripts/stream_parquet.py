#!/usr/bin/env python3
"""
stream_parquet.py -- Zero-Download Hugging Face Parquet Streamer for WuBu v0.01.

Streams UTF-8 text rows directly from any Hugging Face Parquet dataset into
./wubu_v001_fast --stream-stdin with ZERO corpus downloaded to disk!
Pure Python stdlib (zero third-party dependencies required).
"""
import argparse
import json
import signal
import sys
import urllib.parse
import urllib.request


def stream_via_hf_parquet_rows(dataset: str, config: str, split: str, field: str,
                               offset: int, batch_rows: int, max_bytes: int) -> None:
    emitted = 0
    cur_offset = offset
    out = sys.stdout.buffer

    while max_bytes <= 0 or emitted < max_bytes:
        params = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": cur_offset,
            "length": batch_rows,
        })
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuPreTrain-v0.01/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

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
                out.write(chunk)
                out.flush()
            except BrokenPipeError:
                return
            emitted += len(chunk)
            if max_bytes > 0 and emitted >= max_bytes:
                return

        cur_offset += len(rows)


def main() -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    ap = argparse.ArgumentParser(description="Zero-download HF Parquet -> UTF-8 streamer for WuBu v0.01")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="HF Parquet dataset ID")
    ap.add_argument("--config", default="sample-10BT", help="Dataset config name")
    ap.add_argument("--split", default="train", help="Split name")
    ap.add_argument("--field", default="text", help="Text column name")
    ap.add_argument("--offset", type=int, default=0, help="Starting row offset")
    ap.add_argument("--batch-rows", type=int, default=100, help="Rows per Parquet API page (<=100)")
    ap.add_argument("--max-bytes", type=int, default=0, help="Max UTF-8 bytes to stream (0 = infinite)")
    args = ap.parse_args()

    try:
        stream_via_hf_parquet_rows(
            dataset=args.dataset,
            config=args.config,
            split=args.split,
            field=args.field,
            offset=args.offset,
            batch_rows=min(max(args.batch_rows, 1), 100),
            max_bytes=args.max_bytes,
        )
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        sys.stderr.write(f"[stream_parquet] error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
