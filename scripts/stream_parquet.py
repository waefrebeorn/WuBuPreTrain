#!/usr/bin/env python3
"""
stream_parquet.py -- Zero-Download Hugging Face Parquet Streamer for WuBu
with Multi-Dataset Weighted Streaming Curriculum, Replay Mixing & Backoff.

Streams UTF-8 text rows directly from one or more Hugging Face Parquet datasets
into ./wubu_fast --stream-stdin with ZERO corpus downloaded to disk.
Multiple sources (--mix / --mix-spec) are interleaved with deterministic,
seeded weighted sampling; each source keeps its own row cursor and cached
Parquet API page. Optional local replay (--replay-file + --replay-ratio) is
interleaved to prevent catastrophic forgetting, rolling per-source cursors are
persisted atomically to --offsets-file, and exponential-backoff HTTP retry is
applied on HF API hiccups. Pure Python stdlib (zero third-party dependencies).
"""
import argparse
import json
import os
import random
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def fetch_json_with_backoff(url: str, max_retries: int = 6, timeout: int = 25) -> dict:
    last_exc = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuPreTrain-WuBu/1.0"})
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


def source_key(entry: dict) -> str:
    return f"{entry['dataset']}|{entry['config']}|{entry['split']}"


def normalize_source(entry: dict, default_field: str = "text") -> dict:
    if not isinstance(entry, dict):
        raise ValueError("each mix source must be a JSON object")
    dataset = str(entry.get("dataset") or "").strip()
    if not dataset:
        raise ValueError("mix source is missing 'dataset'")
    config = str(entry.get("config") or "").strip()
    split = str(entry.get("split") or "train").strip()
    field = str(entry.get("field") or default_field).strip()
    try:
        weight = float(entry.get("weight", 1.0))
    except (TypeError, ValueError):
        raise ValueError(f"invalid weight for {dataset}: {entry.get('weight')!r}")
    if weight < 0.0:
        raise ValueError(f"negative weight for {dataset}: {weight}")
    try:
        offset = int(entry.get("offset", 0))
    except (TypeError, ValueError):
        raise ValueError(f"invalid offset for {dataset}: {entry.get('offset')!r}")
    if offset < 0:
        raise ValueError(f"negative offset for {dataset}: {offset}")
    return {
        "dataset": dataset,
        "config": config,
        "split": split,
        "field": field,
        "weight": weight,
        "offset": offset,
    }


def parse_mix_spec(spec: str) -> dict:
    """Parse "dataset:config:split:field:weight[:offset]" into a source dict."""
    parts = spec.split(":")
    if len(parts) < 5 or len(parts) > 6:
        raise ValueError(
            f"invalid --mix spec {spec!r}; expected dataset:config:split:field:weight[:offset]"
        )
    dataset, config, split, field, weight = parts[:5]
    offset = parts[5] if len(parts) == 6 and parts[5] != "" else 0
    return normalize_source({
        "dataset": dataset,
        "config": config,
        "split": split,
        "field": field,
        "weight": weight,
        "offset": offset,
    })


def load_mix_spec(spec: str) -> list:
    """Load a --mix-spec argument given as an inline JSON string or a file path."""
    raw = spec
    if os.path.exists(spec):
        with open(spec, "r", encoding="utf-8") as f:
            raw = f.read()
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("datasets", data.get("mix"))
    if not isinstance(data, list):
        raise ValueError("--mix-spec must be a JSON list of source objects")
    return [normalize_source(entry) for entry in data]


def load_offsets(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"[stream_parquet] ignoring unreadable offsets file {path}: {exc}\n")
        return {}
    if not isinstance(data, dict):
        sys.stderr.write(f"[stream_parquet] ignoring malformed offsets file {path}\n")
        return {}
    out = {}
    for key, value in data.items():
        try:
            out[str(key)] = int(value)
        except (TypeError, ValueError):
            continue
    return out


def save_offsets(path: str, offsets: dict) -> None:
    """Atomically persist the rolling per-source row offsets."""
    if not path:
        return
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".parquet_offsets.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(offsets, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def sync_offsets(sources: list, offsets_state: dict) -> None:
    for src in sources:
        offsets_state[src.key] = src.cursor


def select_weighted(weights: list, rng: random.Random) -> int:
    total = sum(weights)
    if total <= 0.0:
        return 0
    threshold = rng.random() * total
    acc = 0.0
    for idx, weight in enumerate(weights):
        acc += weight
        if threshold < acc:
            return idx
    return len(weights) - 1


def dry_run_mix(sources: list, draws: int, seed: int) -> dict:
    rng = random.Random(seed)
    weights = [src.weight for src in sources]
    counts = {src.key: 0 for src in sources}
    for _ in range(max(0, int(draws))):
        idx = select_weighted(weights, rng)
        counts[sources[idx].key] += 1
    return {
        "draws": int(draws),
        "seed": int(seed),
        "counts": counts,
        "weights": {src.key: src.weight for src in sources},
    }


class ParquetSource:
    """One weighted Parquet source with its own cursor and cached API page."""

    def __init__(self, spec: dict) -> None:
        self.key = source_key(spec)
        self.dataset = spec["dataset"]
        self.config = spec["config"]
        self.split = spec["split"]
        self.field = spec["field"]
        self.weight = float(spec["weight"])
        self.cursor = int(spec.get("offset", 0))
        self.rows = []
        self.index = 0
        self.exhausted = False
        self.failed = False

    def next_row(self, batch_rows: int):
        if self.exhausted:
            return None
        while self.index >= len(self.rows):
            params = urllib.parse.urlencode({
                "dataset": self.dataset,
                "config": self.config,
                "split": self.split,
                "offset": self.cursor,
                "length": batch_rows,
            })
            payload = fetch_json_with_backoff(f"{HF_ROWS_URL}?{params}")
            rows = payload.get("rows", [])
            if not rows:
                self.exhausted = True
                return None
            self.rows = rows
            self.index = 0
        item = self.rows[self.index]
        self.index += 1
        self.cursor += 1
        return item


def stream_weighted_sources(sources: list, batch_rows: int, max_bytes: int, seed: int,
                            replay_buf, replay_ratio: float, out_stream,
                            offsets_state: dict, offsets_path: str) -> int:
    active = [i for i, src in enumerate(sources) if src.weight > 0.0 and not src.exhausted]
    if not active:
        return 1
    rng = random.Random(seed)
    r_ratio = min(max(replay_ratio, 0.0), 0.90) if replay_buf else 0.0
    emitted = 0
    fetched_any = False

    while active and (max_bytes <= 0 or emitted < max_bytes):
        active_weights = [sources[i].weight for i in active]
        choice = select_weighted(active_weights, rng)
        src = sources[active[choice]]
        try:
            item = src.next_row(batch_rows)
        except Exception as exc:
            src.failed = True
            sys.stderr.write(f"[stream_parquet] source {src.key} failed: {exc}\n")
            active.pop(choice)
            continue
        if item is None:
            active.pop(choice)
            continue
        fetched_any = True
        if src.index == 1:
            sync_offsets(sources, offsets_state)
            save_offsets(offsets_path, offsets_state)

        row = item.get("row", {})
        text = row.get(src.field)
        if not isinstance(text, str) or not text:
            continue
        chunk = (text.replace("\r", "") + "\n\n").encode("utf-8", errors="ignore")
        out_stream.write(chunk)
        emitted += len(chunk)
        if replay_buf is not None and r_ratio > 0.0:
            rep_len = max(512, int(len(chunk) * (r_ratio / (1.0 - r_ratio))))
            rep_chunk = replay_buf.sample_bytes(rep_len) + b"\n\n"
            out_stream.write(rep_chunk)
            emitted += len(rep_chunk)
        out_stream.flush()
        if max_bytes > 0 and emitted >= max_bytes:
            break

    if not fetched_any and any(src.failed for src in sources):
        return 1
    return 0


def build_sources(args) -> list:
    entries = []
    for spec in args.mix:
        entries.append(parse_mix_spec(spec))
    for spec in args.mix_spec:
        entries.extend(load_mix_spec(spec))
    if not entries:
        entries.append(normalize_source({
            "dataset": args.dataset,
            "config": args.config,
            "split": args.split,
            "field": args.field,
            "weight": 1.0,
            "offset": args.offset,
        }))
    if not any(entry["weight"] > 0.0 for entry in entries):
        raise ValueError("at least one mix source must have a positive weight")
    return entries


def silence_broken_stdout() -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-download HF Parquet -> UTF-8 streamer with weighted multi-dataset mixing, replay & backoff")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="HF Parquet dataset ID")
    ap.add_argument("--config", default="sample-10BT", help="Dataset config name")
    ap.add_argument("--split", default="train", help="Split name")
    ap.add_argument("--field", default="text", help="Text column name")
    ap.add_argument("--offset", type=int, default=0, help="Starting row offset")
    ap.add_argument("--batch-rows", type=int, default=100, help="Rows per Parquet API page (<=100)")
    ap.add_argument("--max-bytes", type=int, default=0, help="Max UTF-8 bytes to stream (0 = infinite)")
    ap.add_argument("--replay-file", default="", help="Optional local replay corpus path to interleave")
    ap.add_argument("--replay-ratio", type=float, default=0.0, help="Fraction of streamed bytes from replay-file (0..0.9)")
    ap.add_argument("--seed", type=int, default=0, help="Weighted-mix and replay PRNG seed (0 = time-based for replay)")
    ap.add_argument("--out-file", default="", help="Optional output file path instead of stdout")
    ap.add_argument("--mix", action="append", default=[], metavar="SPEC",
                    help="Repeatable weighted source: dataset:config:split:field:weight[:offset]")
    ap.add_argument("--mix-spec", action="append", default=[], metavar="JSON_OR_PATH",
                    help="JSON list (inline string or path) of {dataset,config,split,field,weight,offset} objects")
    ap.add_argument("--offsets-file", default="", metavar="PATH",
                    help="JSON map 'dataset|config|split' -> int row offset, loaded at start and updated atomically")
    ap.add_argument("--dry-run-mix", type=int, default=None, metavar="N",
                    help="Print deterministic weighted sampling counts for N draws to stdout and exit")
    args = ap.parse_args()

    try:
        source_specs = build_sources(args)
    except (ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"[stream_parquet] invalid mix configuration: {exc}\n")
        return 2

    if args.dry_run_mix is not None:
        dry_sources = [ParquetSource(spec) for spec in source_specs]
        print(json.dumps(dry_run_mix(dry_sources, args.dry_run_mix, args.seed), sort_keys=True))
        return 0

    offsets_state = load_offsets(args.offsets_file)
    sources = [ParquetSource(spec) for spec in source_specs]
    for src in sources:
        if src.key in offsets_state:
            src.cursor = offsets_state[src.key]

    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)

    replay_buf = None
    if args.replay_file and args.replay_ratio > 0.0 and os.path.exists(args.replay_file):
        replay_seed = args.seed if args.seed != 0 else int(time.time() * 1000) ^ os.getpid()
        replay_buf = ReplayBuffer(args.replay_file, replay_seed)

    out_fp = None
    rc = 0
    try:
        out_stream = open(args.out_file, "wb") if args.out_file else sys.stdout.buffer
        if args.out_file:
            out_fp = out_stream
        rc = stream_weighted_sources(
            sources=sources,
            batch_rows=min(max(args.batch_rows, 1), 100),
            max_bytes=args.max_bytes,
            seed=args.seed,
            replay_buf=replay_buf,
            replay_ratio=args.replay_ratio,
            out_stream=out_stream,
            offsets_state=offsets_state,
            offsets_path=args.offsets_file,
        )
    except BrokenPipeError:
        silence_broken_stdout()
        rc = 0
    except KeyboardInterrupt:
        rc = 0
    except Exception as exc:
        sys.stderr.write(f"[stream_parquet] error: {exc}\n")
        rc = 1
    finally:
        sync_offsets(sources, offsets_state)
        try:
            save_offsets(args.offsets_file, offsets_state)
        except OSError as exc:
            sys.stderr.write(f"[stream_parquet] warning: could not save offsets: {exc}\n")
        if out_fp is not None:
            try:
                out_fp.close()
            except BrokenPipeError:
                pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
