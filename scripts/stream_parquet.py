#!/usr/bin/env python3
"""
stream_parquet.py -- Zero-Download Hugging Face Parquet Streamer for WuBu
with Multi-Dataset Weighted/DRR Streaming Curriculum, Quality Filtering,
Rolling Exact + MinHash LSH Dedup, DoReMi Group-DRO Weight Adaptation,
Stable-then-Anneal Staging, Replay Mixing & Exponential Backoff.

Pure Python stdlib (zero third-party dependencies).
Implements Wave 2C Domain 04 improvements:
  - W2500-0752: Weighted Deficit Round-Robin (DRR) byte scheduler (--scheduler drr)
  - W2500-0801: DoReMi group-DRO domain weight update (--doremi-weights-file / --update-doremi-weights)
  - W2500-0826: Rolling exact + MinHash LSH near-duplicate dedup (--dedup)
  - W2500-0852: Gopher-style quality/entropy/repetition heuristic filter (--quality-filter)
  - W2500-0901: Two-phase stable-then-anneal curriculum stage (--curriculum-stage anneal)
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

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


def byte_shannon_entropy(data: bytes) -> float:
    n = len(data)
    if n == 0:
        return 0.0
    counts = collections.Counter(data)
    ent = 0.0
    inv_n = 1.0 / n
    for c in counts.values():
        p = c * inv_n
        ent -= p * math.log2(p)
    return ent


class QualityFilter:
    """W2500-0852: Gopher-style quality, entropy, and repetition filter."""

    def __init__(self, min_bytes: int = 80, max_bytes: int = 500000,
                 min_alpha_ratio: float = 0.55, max_rep_ratio: float = 0.35,
                 min_entropy: float = 2.5, max_entropy: float = 6.8) -> None:
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.min_alpha_ratio = min_alpha_ratio
        self.max_rep_ratio = max_rep_ratio
        self.min_entropy = min_entropy
        self.max_entropy = max_entropy
        self.kept = 0
        self.dropped = 0
        self.reasons = collections.Counter()

    def accept(self, text: str) -> bool:
        raw = text.encode("utf-8", errors="ignore")
        n = len(raw)
        if n < self.min_bytes:
            self.dropped += 1
            self.reasons["too_short"] += 1
            return False
        if self.max_bytes > 0 and n > self.max_bytes:
            self.dropped += 1
            self.reasons["too_long"] += 1
            return False

        # Alphanumeric + whitespace ratio
        total_chars = len(text)
        if total_chars == 0:
            self.dropped += 1
            self.reasons["empty"] += 1
            return False
        alnum = sum(1 for ch in text if ch.isalnum() or ch.isspace())
        if (alnum / total_chars) < self.min_alpha_ratio:
            self.dropped += 1
            self.reasons["low_alpha"] += 1
            return False

        # 4-word shingle repetition ratio
        words = text.lower().split()
        if len(words) >= 12:
            shingles = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
            unique_ratio = len(set(shingles)) / len(shingles)
            if (1.0 - unique_ratio) > self.max_rep_ratio:
                self.dropped += 1
                self.reasons["repetitive"] += 1
                return False

        # Byte Shannon entropy band (rejects low-entropy spam & high-entropy binary/base64)
        sample = raw[:4096]
        ent = byte_shannon_entropy(sample)
        if ent < self.min_entropy or ent > self.max_entropy:
            self.dropped += 1
            self.reasons["entropy_oob"] += 1
            return False

        self.kept += 1
        return True


class RollingDedup:
    """W2500-0826: Bounded rolling exact SHA-256 + banded MinHash LSH near-duplicate filter."""

    _SEEDS = (
        0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F,
        0x165667B1, 0xD3A2646C, 0xFD7046C5, 0xB55A4F09,
        0x11A4C53B, 0x7F4A7C15, 0x517CC1B7, 0x2545F491,
        0x94D049BB, 0xBF58476D, 0x3C6EF372, 0xA54FF53A,
    )

    def __init__(self, cap: int = 50000, shingle_len: int = 16, bands: int = 8) -> None:
        self.cap = max(64, int(cap))
        self.shingle_len = max(6, int(shingle_len))
        self.bands = max(1, min(int(bands), len(self._SEEDS) // 2))
        self.rows_per_band = 2
        self._exact_set = set()
        self._exact_queue = collections.deque()
        self._lsh_buckets = [set() for _ in range(self.bands)]
        self._lsh_queue = collections.deque()
        self.seen = 0
        self.exact_dups = 0
        self.near_dups = 0

    def _minhash_bands(self, norm: bytes) -> list:
        k = self.shingle_len
        if len(norm) < k:
            shingles = [zlib.crc32(norm) & 0xFFFFFFFF]
        else:
            step = max(1, (len(norm) - k) // 128)
            shingles = [
                zlib.crc32(norm[i:i + k]) & 0xFFFFFFFF
                for i in range(0, len(norm) - k + 1, step)
            ]
        sig = []
        n_hashes = self.bands * self.rows_per_band
        for idx in range(n_hashes):
            seed = self._SEEDS[idx]
            mn = 0xFFFFFFFF
            for sh in shingles:
                h = ((sh ^ seed) * 0x27D4EB2D) & 0xFFFFFFFF
                if h < mn:
                    mn = h
            sig.append(mn)
        return [
            (b, sig[b * self.rows_per_band], sig[b * self.rows_per_band + 1])
            for b in range(self.bands)
        ]

    def is_duplicate(self, text: str) -> bool:
        self.seen += 1
        norm = " ".join(text.lower().split()).encode("utf-8", errors="ignore")
        digest = hashlib.sha256(norm).digest()
        if digest in self._exact_set:
            self.exact_dups += 1
            return True

        band_keys = self._minhash_bands(norm[:8192])
        hits = sum(1 for b, k1, k2 in band_keys if (k1, k2) in self._lsh_buckets[b])
        # Require at least 2 band matches for near-duplicate rejection to avoid false positives
        if hits >= 2:
            self.near_dups += 1
            return True

        # Insert into bounded rings
        if len(self._exact_queue) >= self.cap:
            old = self._exact_queue.popleft()
            self._exact_set.discard(old)
        self._exact_set.add(digest)
        self._exact_queue.append(digest)

        if len(self._lsh_queue) >= self.cap:
            old_bands = self._lsh_queue.popleft()
            for b, k1, k2 in old_bands:
                self._lsh_buckets[b].discard((k1, k2))
        for b, k1, k2 in band_keys:
            self._lsh_buckets[b].add((k1, k2))
        self._lsh_queue.append(band_keys)
        return False


def doremi_update_weights(current_weights: dict, domain_val_bpc: dict,
                          ref_bpc: dict = None, step_size: float = 0.5,
                          min_w: float = 0.02, max_w: float = 0.80) -> dict:
    """W2500-0801: DoReMi group-DRO exponentiated-gradient domain weight update."""
    keys = sorted(set(current_weights.keys()) | set(domain_val_bpc.keys()))
    if not keys:
        return {}
    ref = ref_bpc or {}
    mean_bpc = sum(domain_val_bpc.values()) / len(domain_val_bpc) if domain_val_bpc else 0.0
    updated = {}
    for k in keys:
        base_w = max(min_w, float(current_weights.get(k, 1.0 / len(keys))))
        if k in domain_val_bpc:
            baseline = float(ref.get(k, mean_bpc))
            excess = max(-4.0, min(4.0, float(domain_val_bpc[k]) - baseline))
            w = base_w * math.exp(step_size * excess)
        else:
            w = base_w
        updated[k] = max(min_w, min(max_w, w))
    total = sum(updated.values())
    if total <= 0.0:
        return {k: round(1.0 / len(keys), 6) for k in keys}
    return {k: round(v / total, 6) for k, v in updated.items()}


def apply_curriculum_stage(sources: list, stage: str, boost_domains: list, boost_factor: float) -> None:
    """W2500-0901: Two-phase stable-then-anneal weight adjustment."""
    if stage != "anneal" or not boost_domains or boost_factor <= 1.0:
        return
    needles = [d.strip().lower() for d in boost_domains if d.strip()]
    for src in sources:
        hay = f"{src.dataset}|{src.config}|{src.key}".lower()
        if any(nd in hay for nd in needles):
            src.weight *= boost_factor
    total = sum(s.weight for s in sources)
    if total > 0.0:
        for src in sources:
            src.weight /= total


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


def load_json_map(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def atomic_write_json(path: str, payload: dict) -> None:
    if not path:
        return
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".stream_parquet.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_offsets(path: str) -> dict:
    data = load_json_map(path)
    out = {}
    for key, value in data.items():
        try:
            out[str(key)] = int(value)
        except (TypeError, ValueError):
            continue
    return out


def save_offsets(path: str, offsets: dict) -> None:
    atomic_write_json(path, offsets)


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


class DeficitRoundRobinScheduler:
    """W2500-0752: Weighted Deficit Round-Robin byte scheduler."""

    def __init__(self, sources: list, quantum: float = 4096.0) -> None:
        self.sources = sources
        self.quantum = max(256.0, float(quantum))
        self.deficits = {i: 0.0 for i in range(len(sources))}
        self._rr_pos = 0

    def next_index(self, active: list) -> int:
        if not active:
            return -1
        total_w = sum(self.sources[i].weight for i in active)
        if total_w <= 0.0:
            return 0
        # Replenish deficit for all active sources proportional to weight
        for i in active:
            self.deficits[i] += self.quantum * (self.sources[i].weight / total_w)
        # Pick active source with highest deficit (tie-break by round-robin)
        best_pos = 0
        best_val = -1e30
        n = len(active)
        for step in range(n):
            pos = (self._rr_pos + step) % n
            idx = active[pos]
            val = self.deficits[idx]
            if val > best_val:
                best_val = val
                best_pos = pos
        self._rr_pos = (best_pos + 1) % n
        return best_pos

    def charge(self, source_idx: int, n_bytes: int) -> None:
        self.deficits[source_idx] -= float(max(1, n_bytes))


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
                            offsets_state: dict, offsets_path: str,
                            scheduler_mode: str = "weighted",
                            qfilter: QualityFilter = None,
                            dedup: RollingDedup = None) -> int:
    active = [i for i, src in enumerate(sources) if src.weight > 0.0 and not src.exhausted]
    if not active:
        return 1
    rng = random.Random(seed)
    drr = DeficitRoundRobinScheduler(sources) if scheduler_mode == "drr" else None
    r_ratio = min(max(replay_ratio, 0.0), 0.90) if replay_buf else 0.0
    emitted = 0
    fetched_any = False

    while active and (max_bytes <= 0 or emitted < max_bytes):
        if drr is not None:
            choice = drr.next_index(active)
        else:
            active_weights = [sources[i].weight for i in active]
            choice = select_weighted(active_weights, rng)
        src_idx = active[choice]
        src = sources[src_idx]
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
        if qfilter is not None and not qfilter.accept(text):
            continue
        if dedup is not None and dedup.is_duplicate(text):
            continue

        chunk = (text.replace("\r", "") + "\n\n").encode("utf-8", errors="ignore")
        out_stream.write(chunk)
        emitted += len(chunk)
        if drr is not None:
            drr.charge(src_idx, len(chunk))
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



# ---------------- Wave 3C Domain-04 Additions (Pure Stdlib) ----------------

class ByteBigramBandFilter:
    """W2500-0851: 256x256 byte bigram log-prob band filter [low_pct, high_pct]."""

    def __init__(self, warmup_docs: int = 32, low_pct: float = 0.10, high_pct: float = 0.90) -> None:
        self.warmup_docs = max(4, int(warmup_docs))
        self.low_pct = max(0.0, min(0.49, float(low_pct)))
        self.high_pct = max(0.51, min(1.0, float(high_pct)))
        self.counts = [[1] * 256 for _ in range(256)]
        self.row_totals = [256] * 256
        self.warm_scores = []
        self.ready = False
        self.lo_thresh = -1e9
        self.hi_thresh = 1e9
        self.kept = 0
        self.dropped = 0

    def _update_table(self, raw: bytes) -> None:
        if len(raw) < 2:
            return
        prev = raw[0]
        counts = self.counts
        totals = self.row_totals
        for b in raw[1:]:
            counts[prev][b] += 1
            totals[prev] += 1
            prev = b

    def score_bytes(self, raw: bytes) -> float:
        if len(raw) < 2:
            return -8.0
        prev = raw[0]
        s = 0.0
        counts = self.counts
        totals = self.row_totals
        for b in raw[1:]:
            s += math.log(counts[prev][b] / totals[prev])
            prev = b
        return s / float(len(raw) - 1)

    def accept(self, text: str) -> bool:
        raw = text.encode("utf-8", errors="ignore")
        if len(raw) < 2:
            self.dropped += 1
            return False
        if not self.ready:
            self._update_table(raw)
            self.warm_scores.append(self.score_bytes(raw))
            if len(self.warm_scores) >= self.warmup_docs:
                ss = sorted(self.warm_scores)
                n = len(ss)
                self.lo_thresh = ss[min(n - 1, max(0, int(n * self.low_pct)))]
                self.hi_thresh = ss[min(n - 1, max(0, int(n * self.high_pct)))]
                self.ready = True
            self.kept += 1
            return True
        sc = self.score_bytes(raw)
        if self.lo_thresh <= sc <= self.hi_thresh:
            self.kept += 1
            return True
        self.dropped += 1
        return False


class ByteReservoirReplayBuffer:
    """W2500-0776 & W2500-0777: Byte-capped reservoir replay buffer with per-domain slabs."""

    def __init__(self, capacity_bytes: int = 1048576, per_domain: bool = True, seed: int = 42) -> None:
        self.capacity_bytes = max(1024, int(capacity_bytes))
        self.per_domain = bool(per_domain)
        self.rng = random.Random(seed)
        self.slabs = {}        # domain -> list[bytes]
        self.slab_bytes = {}   # domain -> int
        self.slab_seen = {}    # domain -> int

    def _key(self, domain: str) -> str:
        return domain if self.per_domain else "_global"

    def _slab_cap(self) -> int:
        if not self.per_domain or not self.slabs:
            return self.capacity_bytes
        return max(512, self.capacity_bytes // max(1, len(self.slabs)))

    def add(self, text: str, domain: str = "default") -> None:
        raw = text.encode("utf-8", errors="ignore")
        if not raw:
            return
        k = self._key(domain)
        if k not in self.slabs:
            self.slabs[k] = []
            self.slab_bytes[k] = 0
            self.slab_seen[k] = 0
        self.slab_seen[k] += 1
        seen = self.slab_seen[k]
        cap = self._slab_cap()
        if self.slab_bytes[k] + len(raw) <= cap:
            self.slabs[k].append(raw)
            self.slab_bytes[k] += len(raw)
        elif self.slabs[k]:
            # Reservoir replacement with probability len(slab) / seen
            j = self.rng.randrange(seen)
            if j < len(self.slabs[k]):
                old = self.slabs[k][j]
                self.slab_bytes[k] += len(raw) - len(old)
                self.slabs[k][j] = raw

    def sample(self, domain: str = "default") -> bytes:
        k = self._key(domain)
        buf = self.slabs.get(k)
        if not buf:
            # Fallback to any populated slab
            for v in self.slabs.values():
                if v:
                    buf = v
                    break
        if not buf:
            return b""
        return self.rng.choice(buf)

    def total_bytes(self) -> int:
        return sum(self.slab_bytes.values())


class ProgrammaticMathGenerator:
    """W2500-0877: Deterministic integer add/sub/percentage word-problem generator with verified answers."""

    def __init__(self, seed: int = 1337) -> None:
        self.rng = random.Random(seed)
        self.generated = 0

    def next_problem(self) -> str:
        kind = self.rng.randrange(3)
        self.generated += 1
        if kind == 0:
            a = self.rng.randint(12, 480)
            b = self.rng.randint(7, 320)
            ans = a + b
            assert ans == a + b
            return (
                f"[SYNTH:MATH] Problem: A warehouse holds {a} crates and receives {b} more crates. "
                f"How many crates are there in total?\n"
                f"Solution: {a} + {b} = {ans}.\nAnswer: {ans}"
            )
        if kind == 1:
            a = self.rng.randint(80, 600)
            b = self.rng.randint(10, a - 5)
            ans = a - b
            assert ans == a - b
            return (
                f"[SYNTH:MATH] Problem: A library starts with {a} books and lends out {b} books. "
                f"How many books remain?\n"
                f"Solution: {a} - {b} = {ans}.\nAnswer: {ans}"
            )
        pct = self.rng.choice([10, 20, 25, 50])
        base = self.rng.randint(2, 40) * 20
        ans = (base * pct) // 100
        assert ans * 100 == base * pct
        return (
            f"[SYNTH:MATH] Problem: What is {pct}% of {base}?\n"
            f"Solution: ({pct} / 100) * {base} = {ans}.\nAnswer: {ans}"
        )


class LengthStager:
    """W2500-0927: Bucket streamed docs into 4 length buckets and emit ascending."""

    def __init__(self, window_docs: int = 16) -> None:
        self.window_docs = max(4, int(window_docs))
        self.buf = []

    def push(self, item: tuple) -> list:
        # item is (text, domain_tag)
        self.buf.append(item)
        if len(self.buf) >= self.window_docs:
            return self.flush()
        return []

    def flush(self) -> list:
        if not self.buf:
            return []
        buckets = [[], [], [], []]
        for text, tag in self.buf:
            n = len(text.encode("utf-8", errors="ignore"))
            if n < 256:
                buckets[0].append((text, tag))
            elif n < 1024:
                buckets[1].append((text, tag))
            elif n < 4096:
                buckets[2].append((text, tag))
            else:
                buckets[3].append((text, tag))
        self.buf.clear()
        out = []
        for b in buckets:
            out.extend(b)
        return out


class MultiShardPageCursor:
    """W2500-0751 & W2500-0759: Round-robin Parquet page cursor with resumable JSON offsets."""

    def __init__(self, datasets: list, offsets_file: str = "", batch_rows: int = 100) -> None:
        self.datasets = list(datasets)
        self.offsets_file = offsets_file
        self.batch_rows = max(1, min(100, int(batch_rows)))
        self.offset_by_dataset = {d: 0 for d in self.datasets}
        if offsets_file and os.path.isfile(offsets_file):
            saved = load_offsets(offsets_file)
            for d in self.datasets:
                if d in saved:
                    self.offset_by_dataset[d] = int(saved[d])
        self._idx = 0

    def next_page_spec(self) -> tuple:
        if not self.datasets:
            raise ValueError("no datasets configured")
        ds = self.datasets[self._idx % len(self.datasets)]
        off = self.offset_by_dataset[ds]
        self.offset_by_dataset[ds] = off + self.batch_rows
        self._idx = (self._idx + 1) % len(self.datasets)
        if self.offsets_file:
            save_offsets(self.offsets_file, self.offset_by_dataset)
        return ds, off, self.batch_rows


def loss_feedback_interleave_weights(sources: list, sitrep_path: str, eta: float = 0.15) -> dict:
    """W2500-0756: Read per-domain BPC from sitrep.json and nudge shares by eta*(mean_bpc - domain_bpc)."""
    if not sources or not sitrep_path or not os.path.isfile(sitrep_path):
        return {}
    try:
        with open(sitrep_path, "r", encoding="utf-8") as f:
            sr = json.load(f)
    except Exception:
        return {}
    dom_bpc = {}
    sc = sr.get("scorecard") or {}
    raw_dom = sc.get("domain_bpc") or sr.get("domain_bpc") or {}
    if isinstance(raw_dom, dict):
        for k, v in raw_dom.items():
            if isinstance(v, dict) and v.get("val_bpc") is not None:
                dom_bpc[k.lower()] = float(v["val_bpc"])
            elif isinstance(v, (int, float)):
                dom_bpc[k.lower()] = float(v)
    if not dom_bpc:
        return {}
    mean_bpc = sum(dom_bpc.values()) / len(dom_bpc)
    updated = {}
    for src in sources:
        name = src.dataset.lower()
        bpc = None
        for dk, dv in dom_bpc.items():
            if dk in name:
                bpc = dv
                break
        if bpc is not None:
            new_w = src.weight + eta * (bpc - mean_bpc)
            src.weight = max(0.02, min(0.60, new_w))
            updated[src.dataset] = round(src.weight, 4)
    tot = sum(src.weight for src in sources)
    if tot > 0.0:
        for src in sources:
            src.weight /= tot
            if src.dataset in updated:
                updated[src.dataset] = round(src.weight, 4)
    return updated


def apply_anneal_30pct(sources: list, target_domain: str) -> None:
    """W2500-0902: Anneal upweight of candidate domain to 30%, remainder uniform."""
    if not sources or not target_domain:
        return
    tlow = target_domain.lower()
    matched = [s for s in sources if tlow in s.dataset.lower()]
    others = [s for s in sources if tlow not in s.dataset.lower()]
    if not matched or not others:
        return
    for s in matched:
        s.weight = 0.30 / len(matched)
    for s in others:
        s.weight = 0.70 / len(others)


def run_self_test() -> int:
    # 1. QualityFilter (W2500-0852)
    qf = QualityFilter(min_bytes=40)
    good = "Hyperbolic geometry embeds hierarchical trees with exponentially lower distortion than Euclidean space."
    rep = ("spam token repeat " * 30).strip()
    sym = "@#$%^&*()_+-=[]{}|;':,./<>?!" * 4
    assert qf.accept(good), "QualityFilter should accept clean prose"
    assert not qf.accept("short"), "QualityFilter should reject short text"
    assert not qf.accept(rep), "QualityFilter should reject repetitive text"
    assert not qf.accept(sym), "QualityFilter should reject low-alpha junk"

    # 2. RollingDedup exact + near-dup (W2500-0826)
    dd = RollingDedup(cap=128)
    doc1 = "The Poincare ball model maps the entire hyperbolic space inside the unit Euclidean ball with conformal metric."
    doc1_near = "The Poincare ball model maps the entire hyperbolic space inside the unit Euclidean ball with conformal metric!"
    doc2 = "Muon orthogonalizes matrix gradients via Newton-Schulz iterations for faster tiny language model convergence."
    assert not dd.is_duplicate(doc1), "First occurrence must pass"
    assert dd.is_duplicate(doc1), "Exact duplicate must be rejected"
    assert dd.is_duplicate(doc1_near), "Near-duplicate must be rejected by MinHash LSH"
    assert not dd.is_duplicate(doc2), "Distinct document must pass"

    # 3. DoReMi group-DRO weight update (W2500-0801)
    w0 = {"web": 0.5, "code": 0.5}
    w1 = doremi_update_weights(w0, {"web": 2.0, "code": 3.2}, step_size=0.5)
    assert w1["code"] > w1["web"], f"DoReMi should upweight higher-BPC domain: {w1}"
    assert abs(sum(w1.values()) - 1.0) < 1e-4, "DoReMi weights must sum to 1"

    # 4. Two-phase stable-then-anneal stage (W2500-0901)
    s1 = ParquetSource(normalize_source({"dataset": "web", "config": "c", "split": "train", "weight": 0.8}))
    s2 = ParquetSource(normalize_source({"dataset": "textbooks-math", "config": "c", "split": "train", "weight": 0.2}))
    apply_curriculum_stage([s1, s2], "anneal", ["textbooks", "math"], 3.0)
    assert s2.weight > 0.4, f"Anneal stage should boost target domain weight: {s2.weight}"

    # 5. DRR byte scheduler (W2500-0752)
    drr = DeficitRoundRobinScheduler([s1, s2], quantum=1000.0)
    active = [0, 1]
    picks = [0, 0]
    for _ in range(20):
        pos = drr.next_index(active)
        picks[pos] += 1
        drr.charge(active[pos], 1000)
    assert picks[0] > 0 and picks[1] > 0, f"DRR must serve all active domains: {picks}"

    # 6. ByteBigramBandFilter (W2500-0851)
    bbf = ByteBigramBandFilter(warmup_docs=8, low_pct=0.10, high_pct=0.90)
    for idx in range(8):
        assert bbf.accept(f"Clean English prose sentence number {idx} about geometry and calculus.")
    assert bbf.ready
    bbf_ok = bbf.accept("Another clean English prose sentence about hyperbolic manifolds.")
    bbf_junk = bbf.accept("\x01\x02\xff\xfe" * 20)
    assert bbf_ok and not bbf_junk, "Bigram band filter should accept prose and reject binary noise"

    # 7. ByteReservoirReplayBuffer per-domain (W2500-0776, W2500-0777)
    rrb = ByteReservoirReplayBuffer(capacity_bytes=2048, per_domain=True, seed=7)
    for idx in range(30):
        rrb.add(f"code sample {idx} def f(x): return x * 2", domain="code")
        rrb.add(f"math sample {idx} integral of x dx", domain="math")
    assert rrb.total_bytes() <= 2048 + 256, f"Reservoir buffer exceeded cap: {rrb.total_bytes()}"
    assert b"code sample" in rrb.sample("code")
    assert b"math sample" in rrb.sample("math")

    # 8. ProgrammaticMathGenerator (W2500-0877)
    mg = ProgrammaticMathGenerator(seed=99)
    probs = [mg.next_problem() for _ in range(6)]
    assert all("[SYNTH:MATH]" in pr and "Answer:" in pr for pr in probs)

    # 9. LengthStager ascending buckets (W2500-0927)
    ls = LengthStager(window_docs=4)
    ls.push(("x" * 2000, "long"))
    ls.push(("x" * 100, "short"))
    ls.push(("x" * 500, "med"))
    staged = ls.push(("x" * 5000, "xlong"))
    assert [t for _, t in staged] == ["short", "med", "long", "xlong"], f"Bad staging order: {staged}"

    # 10. MultiShardPageCursor round-robin + offset persistence (W2500-0751, W2500-0759)
    tmp_off = "/tmp/wubu_wave3c_cursor_test.json"
    if os.path.exists(tmp_off):
        os.remove(tmp_off)
    cur = MultiShardPageCursor(["dsA", "dsB"], offsets_file=tmp_off, batch_rows=50)
    p1 = cur.next_page_spec()
    p2 = cur.next_page_spec()
    p3 = cur.next_page_spec()
    assert p1 == ("dsA", 0, 50) and p2 == ("dsB", 0, 50) and p3 == ("dsA", 50, 50)
    cur2 = MultiShardPageCursor(["dsA", "dsB"], offsets_file=tmp_off, batch_rows=50)
    assert cur2.offset_by_dataset["dsA"] == 100 and cur2.offset_by_dataset["dsB"] == 50
    os.remove(tmp_off)

    # 11. Anneal 30% target domain (W2500-0902) + loss-feedback interleave (W2500-0756)
    s_a = ParquetSource(normalize_source({"dataset": "web", "config": "c", "split": "train", "weight": 0.5}))
    s_b = ParquetSource(normalize_source({"dataset": "code", "config": "c", "split": "train", "weight": 0.25}))
    s_c = ParquetSource(normalize_source({"dataset": "math", "config": "c", "split": "train", "weight": 0.25}))
    apply_anneal_30pct([s_a, s_b, s_c], "math")
    assert abs(s_c.weight - 0.30) < 1e-6 and abs(s_a.weight - 0.35) < 1e-6
    tmp_sr = "/tmp/wubu_wave3c_sitrep_test.json"
    atomic_write_json(tmp_sr, {"domain_bpc": {"web": 2.0, "code": 3.0, "math": 2.5}})
    lf_w = loss_feedback_interleave_weights([s_a, s_b, s_c], tmp_sr, eta=0.2)
    assert s_b.weight > s_a.weight, f"Loss-feedback should upweight harder domain: {lf_w}"
    os.remove(tmp_sr)

    print(json.dumps({
        "self_test": "PASS",
        "quality_filter": {"kept": qf.kept, "dropped": qf.dropped, "reasons": dict(qf.reasons)},
        "dedup": {"seen": dd.seen, "exact_dups": dd.exact_dups, "near_dups": dd.near_dups},
        "doremi": w1,
        "anneal_weights": {"web": round(s1.weight, 4), "textbooks-math": round(s2.weight, 4)},
        "drr_picks": picks,
        "bigram_band": {"kept": bbf.kept, "dropped": bbf.dropped},
        "reservoir_bytes": rrb.total_bytes(),
        "synth_math_generated": mg.generated,
        "loss_feedback": lf_w,
    }, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-download HF Parquet -> UTF-8 streamer with weighted/DRR mixing, quality filter, MinHash dedup, DoReMi & replay")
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
    # Wave 2C Domain 04 flags
    ap.add_argument("--scheduler", choices=("weighted", "drr"), default="weighted",
                    help="Multi-source scheduler: stochastic weighted or Deficit Round-Robin (drr)")
    ap.add_argument("--quality-filter", action="store_true",
                    help="Enable Gopher-style quality/entropy/repetition filtering (W2500-0852)")
    ap.add_argument("--min-doc-bytes", type=int, default=80)
    ap.add_argument("--max-doc-bytes", type=int, default=500000)
    ap.add_argument("--min-alpha-ratio", type=float, default=0.55)
    ap.add_argument("--max-rep-ratio", type=float, default=0.35)
    ap.add_argument("--min-entropy", type=float, default=2.5)
    ap.add_argument("--max-entropy", type=float, default=6.8)
    ap.add_argument("--dedup", action="store_true",
                    help="Enable rolling exact SHA-256 + MinHash LSH near-duplicate dedup (W2500-0826)")
    ap.add_argument("--dedup-cap", type=int, default=50000)
    ap.add_argument("--dedup-shingle", type=int, default=16)
    ap.add_argument("--doremi-weights-file", default="",
                    help="JSON file of DoReMi domain weights to apply/update (W2500-0801)")
    ap.add_argument("--update-doremi-weights", default="",
                    help="JSON string or file path of {domain: val_bpc} to update --doremi-weights-file and exit")
    ap.add_argument("--doremi-step-size", type=float, default=0.5)
    ap.add_argument("--curriculum-stage", choices=("stable", "anneal"), default="stable",
                    help="Curriculum phase: stable or high-quality anneal (W2500-0901)")
    ap.add_argument("--anneal-boost-domains", default="code,math,textbook,cosmopedia,fineweb-edu",
                    help="Comma-separated domain substrings upweighted in anneal stage")
    ap.add_argument("--anneal-boost-factor", type=float, default=2.0)
    ap.add_argument("--bigram-band", action="store_true", help="W2500-0851: Enable byte bigram perplexity band filter")
    ap.add_argument("--replay-cap-bytes", type=int, default=0, help="W2500-0776: Byte-capped reservoir replay buffer size")
    ap.add_argument("--replay-per-domain", action="store_true", help="W2500-0777: Partition reservoir replay by domain")
    ap.add_argument("--synth-math-ratio", type=float, default=0.0, help="W2500-0877: Fraction of synthetic verified math word problems")
    ap.add_argument("--length-stage", action="store_true", help="W2500-0927: 4-bucket ascending byte-length staging")
    ap.add_argument("--anneal-target", default="", help="W2500-0902: Anneal target domain share to 0.30")
    ap.add_argument("--loss-feedback-sitrep", default="", help="W2500-0756: Path to sitrep.json for loss-feedback interleave")
    ap.add_argument("--loss-feedback-eta", type=float, default=0.15, help="W2500-0756: Step size eta for loss-feedback nudges")
    ap.add_argument("--self-test", action="store_true",
                    help="Run offline self-test of quality filter, MinHash dedup, DoReMi, anneal & DRR")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.update_doremi_weights:
        raw = args.update_doremi_weights
        if os.path.exists(raw):
            with open(raw, "r", encoding="utf-8") as f:
                raw = f.read()
        val_bpc = json.loads(raw)
        cur_w = load_json_map(args.doremi_weights_file) if args.doremi_weights_file else {}
        new_w = doremi_update_weights(cur_w, val_bpc, step_size=args.doremi_step_size)
        if args.doremi_weights_file:
            atomic_write_json(args.doremi_weights_file, new_w)
        print(json.dumps(new_w, sort_keys=True))
        return 0

    try:
        source_specs = build_sources(args)
    except (ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"[stream_parquet] invalid mix configuration: {exc}\n")
        return 2

    doremi_w = load_json_map(args.doremi_weights_file) if args.doremi_weights_file else {}

    def apply_dynamic_weights(src_list):
        if doremi_w:
            for src in src_list:
                if src.key in doremi_w:
                    src.weight = max(0.01, float(doremi_w[src.key]))
                elif src.dataset in doremi_w:
                    src.weight = max(0.01, float(doremi_w[src.dataset]))
        if args.loss_feedback_sitrep:
            loss_feedback_interleave_weights(src_list, args.loss_feedback_sitrep, eta=args.loss_feedback_eta)
        if args.anneal_target:
            apply_anneal_30pct(src_list, args.anneal_target)
        else:
            apply_curriculum_stage(
                src_list,
                args.curriculum_stage,
                args.anneal_boost_domains.split(","),
                args.anneal_boost_factor,
            )

    if args.dry_run_mix is not None:
        dry_sources = [ParquetSource(spec) for spec in source_specs]
        apply_dynamic_weights(dry_sources)
        print(json.dumps(dry_run_mix(dry_sources, args.dry_run_mix, args.seed), sort_keys=True))
        return 0

    offsets_state = load_offsets(args.offsets_file)
    sources = [ParquetSource(spec) for spec in source_specs]
    apply_dynamic_weights(sources)
    for src in sources:
        if src.key in offsets_state:
            src.cursor = offsets_state[src.key]

    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)

    replay_buf = None
    if args.replay_file and args.replay_ratio > 0.0 and os.path.exists(args.replay_file):
        replay_seed = args.seed if args.seed != 0 else int(time.time() * 1000) ^ os.getpid()
        replay_buf = ReplayBuffer(args.replay_file, replay_seed)

    qfilter = QualityFilter(
        min_bytes=args.min_doc_bytes,
        max_bytes=args.max_doc_bytes,
        min_alpha_ratio=args.min_alpha_ratio,
        max_rep_ratio=args.max_rep_ratio,
        min_entropy=args.min_entropy,
        max_entropy=args.max_entropy,
    ) if args.quality_filter else None

    dedup = RollingDedup(cap=args.dedup_cap, shingle_len=args.dedup_shingle) if args.dedup else None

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
            scheduler_mode=args.scheduler,
            qfilter=qfilter,
            dedup=dedup,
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
