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
import ast
import collections
import hashlib
import copy
import http.client
import io
import json
import zlib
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
HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"
HF_PARQUET_URL = "https://datasets-server.huggingface.co/parquet"
FALLBACK_TEXT_FIELDS = ("text", "content", "document", "markdown")

def compute_backoff_delay(attempt: int, retry_after=None, base: float = 1.0, cap: float = 30.0, rng=None) -> float:
    """W2500-0758: Full-jitter HTTP backoff with Retry-After cap."""
    r = rng if rng is not None else random
    if retry_after is not None:
        try:
            ra = float(str(retry_after).strip())
            if math.isfinite(ra) and ra >= 0.0:
                return min(cap, ra)
        except ValueError:
            pass
    exp_delay = min(cap, base * (2.0 ** max(0, int(attempt))))
    return min(cap, r.uniform(0.0, exp_delay) + 0.05)


def fetch_json_with_backoff(url: str, max_retries: int = 6, timeout: int = 25) -> dict:
    last_exc = None
    if max_retries < 1:
        max_retries = 1
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": "WuBuPreTrain-WuBu/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"expected JSON object response, got {type(payload).__name__}")
            return payload
        except urllib.error.HTTPError as exc:
            last_exc = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                wait = compute_backoff_delay(attempt, retry_after=retry_after)
                sys.stderr.write(f"[stream_parquet] HTTP {exc.code}, retrying in {wait:.1f}s (attempt {attempt + 1}/{max_retries})\n")
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException, json.JSONDecodeError,
                UnicodeDecodeError, ValueError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                wait = compute_backoff_delay(attempt)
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


DECONTAM_NGRAM_WINDOW = 13
DECONTAM_BLOOM_BITS = 1 << 22
DECONTAM_BLOOM_HASHES = 3


def decontam_hash64(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest(),
        "little",
    )


def decontam_char_ngrams(text: str, window: int = DECONTAM_NGRAM_WINDOW) -> set:
    norm = " ".join(str(text).lower().split())
    w = max(1, int(window))
    if len(norm) < w:
        return set()
    return {norm[i:i + w] for i in range(len(norm) - w + 1)}


def decontam_word_ngrams(text: str, window: int = DECONTAM_NGRAM_WINDOW) -> set:
    tokens = " ".join(str(text).lower().split()).split()
    w = max(1, int(window))
    if len(tokens) < w:
        return set()
    return {" ".join(tokens[i:i + w]) for i in range(len(tokens) - w + 1)}


class BloomFilter:
    """Compact Bloom filter over 64-bit n-gram hashes (Kirsch-Mitzenmacher probes)."""

    def __init__(self, num_bits: int = DECONTAM_BLOOM_BITS,
                 num_hashes: int = DECONTAM_BLOOM_HASHES) -> None:
        self.num_bits = max(8, int(num_bits))
        self.num_hashes = max(1, int(num_hashes))
        self.bits = bytearray((self.num_bits + 7) // 8)

    def _indexes(self, hash64: int) -> list:
        low = hash64 & 0xFFFFFFFF
        high = ((hash64 >> 32) & 0xFFFFFFFF) | 1
        return [((low + i * high) % self.num_bits) for i in range(self.num_hashes)]

    def add(self, hash64: int) -> None:
        for index in self._indexes(hash64):
            self.bits[index >> 3] |= (1 << (index & 7))

    def contains(self, hash64: int) -> bool:
        for index in self._indexes(hash64):
            if not (self.bits[index >> 3] & (1 << (index & 7))):
                return False
        return True


class BenchmarkDecontaminationFilter:
    """13-gram (word-level AND char-level) benchmark-contamination filter.

    Built from evaluation-benchmark n-grams exported by
    `scripts/wubu_qwen_eval.py --export-ngrams`. Membership uses a Bloom
    filter by default (configurable bits/hashes) and can fall back to exact
    hash sets when `bloom_bits=0`. A document is rejected when it shares ANY
    char-level or word-level 13-gram with the benchmark set.
    """

    def __init__(self, char_ngrams=None, word_ngrams=None,
                 char_window: int = DECONTAM_NGRAM_WINDOW,
                 word_window: int = DECONTAM_NGRAM_WINDOW,
                 bloom_bits: int = DECONTAM_BLOOM_BITS,
                 bloom_hashes: int = DECONTAM_BLOOM_HASHES) -> None:
        self.char_window = max(1, int(char_window))
        self.word_window = max(1, int(word_window))
        self.use_bloom = int(bloom_bits) > 0
        self.char_bloom = BloomFilter(bloom_bits, bloom_hashes) if self.use_bloom else None
        self.word_bloom = BloomFilter(bloom_bits, bloom_hashes) if self.use_bloom else None
        self.char_exact = set()
        self.word_exact = set()
        self.checked = 0
        self.dropped = 0
        self.char_hits = 0
        self.word_hits = 0
        if char_ngrams:
            for gram in char_ngrams:
                self._add_char(gram)
        if word_ngrams:
            for gram in word_ngrams:
                self._add_word(gram)

    def _add_char(self, gram: str) -> None:
        if self.use_bloom:
            self.char_bloom.add(decontam_hash64(gram))
        else:
            self.char_exact.add(decontam_hash64(gram))

    def _add_word(self, gram: str) -> None:
        if self.use_bloom:
            self.word_bloom.add(decontam_hash64(gram))
        else:
            self.word_exact.add(decontam_hash64(gram))

    def _has_char(self, gram: str) -> bool:
        h = decontam_hash64(gram)
        return self.char_bloom.contains(h) if self.use_bloom else (h in self.char_exact)

    def _has_word(self, gram: str) -> bool:
        h = decontam_hash64(gram)
        return self.word_bloom.contains(h) if self.use_bloom else (h in self.word_exact)

    def add_text(self, text: str) -> None:
        for gram in decontam_char_ngrams(text, self.char_window):
            self._add_char(gram)
        for gram in decontam_word_ngrams(text, self.word_window):
            self._add_word(gram)

    @classmethod
    def from_texts(cls, texts, **kwargs) -> "BenchmarkDecontaminationFilter":
        instance = cls(**kwargs)
        for text in texts:
            instance.add_text(text)
        return instance

    @classmethod
    def from_ngram_file(cls, path: str, **kwargs) -> "BenchmarkDecontaminationFilter":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        char_window = int(kwargs.pop("char_window", payload.get("char_window", DECONTAM_NGRAM_WINDOW)))
        word_window = int(kwargs.pop("word_window", payload.get("word_window", DECONTAM_NGRAM_WINDOW)))
        return cls(
            char_ngrams=payload.get("char_ngrams", []),
            word_ngrams=payload.get("word_ngrams", []),
            char_window=char_window,
            word_window=word_window,
            **kwargs,
        )

    def is_contaminated(self, text: str) -> bool:
        self.checked += 1
        char_hit = any(self._has_char(gram) for gram in decontam_char_ngrams(text, self.char_window))
        word_hit = any(self._has_word(gram) for gram in decontam_word_ngrams(text, self.word_window))
        if char_hit:
            self.char_hits += 1
        if word_hit:
            self.word_hits += 1
        if char_hit or word_hit:
            self.dropped += 1
            return True
        return False

    def accept(self, text: str) -> bool:
        return not self.is_contaminated(text)

    def stats(self) -> dict:
        return {
            "checked": self.checked,
            "dropped": self.dropped,
            "char_hits": self.char_hits,
            "word_hits": self.word_hits,
            "bloom": self.use_bloom,
            "char_window": self.char_window,
            "word_window": self.word_window,
        }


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



def resolve_text_field(row: dict, primary_field: str = "text") -> str:
    """W2500-0753: Fallback text-field chain resolution."""
    if not isinstance(row, dict):
        return ""
    chain = [primary_field] + [k for k in FALLBACK_TEXT_FIELDS if k != primary_field]
    for key in chain:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def discover_parquet_shards(dataset: str, config: str, split: str, fetcher=None) -> dict:
    """W2500-0755: Parquet shard metadata discovery before row fetch."""
    fn = fetcher if fetcher is not None else fetch_json_with_backoff
    params = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split})
    payload = fn(f"{HF_PARQUET_URL}?{params}")
    files = payload.get("parquet_files", []) if isinstance(payload, dict) else []
    shards = []
    total_size = 0
    for f in files:
        if not isinstance(f, dict):
            continue
        if split and f.get("split") and f.get("split") != split:
            continue
        sz = int(f.get("size", 0) or 0)
        total_size += sz
        shards.append({
            "filename": f.get("filename", ""),
            "url": f.get("url", ""),
            "size": sz,
            "split": f.get("split", split),
        })
    return {"dataset": dataset, "config": config, "split": split, "shards": shards, "total_bytes": total_size}


class CrossPageParagraphDedup:
    """W2500-0761: Cross-page rolling dedup window over the last 256 paragraph hashes."""

    def __init__(self, maxlen: int = 256) -> None:
        self.maxlen = max(1, int(maxlen))
        self.queue = collections.deque()
        self.seen = set()
        self.dropped = 0
        self.kept = 0

    def filter_text(self, text: str) -> str:
        out_paras = []
        for para in text.split("\n\n"):
            norm = " ".join(para.split()).strip()
            if not norm:
                continue
            h = hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=16).digest()
            if h in self.seen:
                self.dropped += 1
                continue
            self.seen.add(h)
            self.queue.append(h)
            if len(self.queue) > self.maxlen:
                old = self.queue.popleft()
                self.seen.discard(old)
            self.kept += 1
            out_paras.append(para)
        return "\n\n".join(out_paras)


def strict_utf8_bytes(text_or_bytes, counters: dict) -> bytes:
    """W2500-0762: Malformed-UTF8 row skip with counters."""
    counters.setdefault("checked", 0)
    counters.setdefault("malformed_utf8", 0)
    counters["checked"] += 1
    try:
        if isinstance(text_or_bytes, bytes):
            decoded = text_or_bytes.decode("utf-8", errors="strict")
            return decoded.encode("utf-8", errors="strict")
        if isinstance(text_or_bytes, str):
            return text_or_bytes.encode("utf-8", errors="strict")
    except (UnicodeDecodeError, UnicodeEncodeError):
        counters["malformed_utf8"] += 1
        return b""
    counters["malformed_utf8"] += 1
    return b""


class ValidationOffsetGuard:
    """W2500-0774: Prevent train cursor from overlapping reserved validation offset range."""

    def __init__(self, val_start: int = -1, val_end: int = -1) -> None:
        self.val_start = int(val_start)
        self.val_end = int(val_end)
        self.skips = 0

    def enabled(self) -> bool:
        return self.val_start >= 0 and self.val_end > self.val_start

    def guard_cursor(self, cursor: int) -> int:
        if self.enabled() and self.val_start <= cursor < self.val_end:
            self.skips += 1
            return self.val_end
        return cursor


def verify_math_expression(expr_str: str, expected_answer: int) -> bool:
    """W2500-0887: Recomputed-answer math verification via restricted AST walker."""
    ops = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Div: lambda a, b: a / b,
    }
    uops = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in uops:
            return uops[type(node.op)](_eval(node.operand))
        raise ValueError(f"disallowed AST node: {type(node).__name__}")

    try:
        tree = ast.parse(expr_str.strip(), mode="eval")
        val = _eval(tree)
        return abs(float(val) - float(expected_answer)) < 1e-9
    except Exception:
        return False


class TemplateTextbookGenerator:
    """W2500-0876: Deterministic template textbook generator with worked examples & provenance."""

    def __init__(self, seed: int = 2026) -> None:
        self.rng = random.Random(seed)
        self.generated = 0

    def next_unit(self) -> str:
        kind = self.rng.randrange(3)
        self.generated += 1
        if kind == 0:
            r = self.rng.randint(2, 15)
            h = self.rng.randint(3, 20)
            vol_num = r * r * h
            return (
                "[SYNTH:TEXTBOOK] Topic: Cylinder Volume.\n"
                "Explanation: The volume of a right circular cylinder with radius r and height h is V = pi * r^2 * h.\n"
                f"Worked Example: For r = {r} and h = {h}, r^2 * h = {r} * {r} * {h} = {vol_num}.\n"
                f"Answer: {vol_num}*pi"
            )
        if kind == 1:
            a = self.rng.randint(3, 25)
            d = self.rng.randint(2, 12)
            n = self.rng.randint(4, 10)
            nth = a + (n - 1) * d
            assert verify_math_expression(f"{a} + ({n} - 1) * {d}", nth)
            return (
                "[SYNTH:TEXTBOOK] Topic: Arithmetic Progression.\n"
                "Explanation: The n-th term of an arithmetic sequence with first term a and common difference d is a_n = a + (n - 1) * d.\n"
                f"Worked Example: Given a = {a}, d = {d}, n = {n}, compute a_{n} = {a} + ({n} - 1) * {d} = {nth}.\n"
                f"Answer: {nth}"
            )
        v = self.rng.randint(5, 40)
        t = self.rng.randint(2, 12)
        dist = v * t
        assert verify_math_expression(f"{v} * {t}", dist)
        return (
            "[SYNTH:TEXTBOOK] Topic: Uniform Motion.\n"
            "Explanation: At constant speed v over time t, distance traveled is d = v * t.\n"
            f"Worked Example: Moving at {v} m/s for {t} s covers {v} * {t} = {dist} m.\n"
            f"Answer: {dist}"
        )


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
        self.where = spec.get("where", "")
        self.filter_supported = bool(self.where)
        self.domain = str(spec.get("domain", self.dataset))
        self.norm_mode = str(spec.get("norm_mode", "prose"))
        self.config_blender = MultiConfigBlender(spec["configs"]) if spec.get("configs") else None

    def next_row(self, batch_rows: int, val_guard: ValidationOffsetGuard = None):
        if self.exhausted:
            return None
        if val_guard is not None:
            self.cursor = val_guard.guard_cursor(self.cursor)
        while self.index >= len(self.rows):
            base_params = {
                "dataset": self.dataset,
                "config": self.config_blender.pick_config() if self.config_blender else self.config,
                "split": self.split,
                "offset": self.cursor,
                "length": batch_rows,
            }
            payload = None
            if self.where and self.filter_supported:
                f_params = dict(base_params)
                f_params["where"] = self.where
                try:
                    payload = fetch_json_with_backoff(f"{HF_FILTER_URL}?{urllib.parse.urlencode(f_params)}")
                except Exception as exc:
                    sys.stderr.write(
                        f"[stream_parquet] filter endpoint unavailable for {self.key}: "
                        f"{exc}; falling back to /rows\n")
                    self.filter_supported = False
            if payload is None:
                payload = fetch_json_with_backoff(f"{HF_ROWS_URL}?{urllib.parse.urlencode(base_params)}")
            if not isinstance(payload, dict):
                raise ValueError(f"malformed rows response for {self.key}: expected object")
            rows = payload.get("rows", [])
            if not isinstance(rows, list):
                raise ValueError(f"malformed rows response for {self.key}: 'rows' is not a list")
            for row_item in rows:
                if not isinstance(row_item, dict):
                    raise ValueError(f"malformed row entry for {self.key}: expected object")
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
                            dedup: RollingDedup = None,
                            cross_page_dedup: CrossPageParagraphDedup = None,
                            strict_utf8: bool = False,
                            doc_sentinel: bool = False,
                            min_row_bytes: int = 0,
                            max_row_bytes: int = 0,
                            val_guard: ValidationOffsetGuard = None,
                            emit_basin_headers: bool = False,
                            basin_header_fmt: str = "<|basin:{domain}|>\n",
                            health_tracker=None,
                            min_byte_entropy: float = 0.0,
                            flush_bytes: int = 0,
                            ramp_rows: int = 0,
                            decontam=None) -> int:
    active = [i for i, src in enumerate(sources) if src.weight > 0.0 and not src.exhausted]
    if not active:
        return 1
    rng = random.Random(seed)
    drr = DeficitRoundRobinScheduler(sources) if scheduler_mode == "drr" else None
    ramper = DatasetWeightRamper({s.key: s.weight for s in sources}, ramp_rows=ramp_rows) if ramp_rows > 0 else None
    r_ratio = min(max(replay_ratio, 0.0), 0.90) if replay_buf else 0.0
    emitted = 0
    fetched_any = False
    pending_buf = bytearray()

    while active and (max_bytes <= 0 or emitted < max_bytes):
        healthy_active = [i for i in active if health_tracker is None or health_tracker.is_healthy(sources[i].key)]
        pool = healthy_active if healthy_active else active
        if drr is not None:
            choice_in_pool = drr.next_index(pool)
        else:
            active_weights = [
                ramper.effective_weight(sources[i].key) if ramper is not None else sources[i].weight
                for i in pool
            ]
            choice_in_pool = select_weighted(active_weights, rng)
        src_idx = pool[choice_in_pool]
        src = sources[src_idx]
        try:
            item = src.next_row(batch_rows, val_guard=val_guard)
            if health_tracker is not None:
                health_tracker.record_success(src.key)
            if ramper is not None:
                ramper.observe(src.key)
        except Exception as exc:
            src.failed = True
            sys.stderr.write(f"[stream_parquet] source {src.key} failed: {exc}\n")
            if health_tracker is not None:
                tripped = health_tracker.record_failure(src.key)
                if tripped and len(active) > 1:
                    continue
            if src_idx in active:
                active.remove(src_idx)
            continue
        if item is None:
            if src_idx in active:
                active.remove(src_idx)
            continue
        fetched_any = True
        if src.index == 1:
            sync_offsets(sources, offsets_state)
            save_offsets(offsets_path, offsets_state)

        if not isinstance(item, dict):
            sys.stderr.write(f"[stream_parquet] discarding malformed row from {src.key}\n")
            continue
        row = item.get("row", {})
        if not isinstance(row, dict):
            sys.stderr.write(f"[stream_parquet] discarding row with non-object payload from {src.key}\n")
            continue
        text = resolve_text_field(row, src.field)
        if not text:
            continue
        if getattr(src, "norm_mode", ""):
            text = normalize_field_text(text, src.norm_mode)
        if min_byte_entropy > 0.0 and not row_passes_min_entropy(text, min_byte_entropy):
            continue
        if emit_basin_headers:
            text = format_basin_header(getattr(src, "domain", src.dataset), basin_header_fmt) + text
        if decontam is not None and decontam.is_contaminated(text):
            continue
        if cross_page_dedup is not None:
            text = cross_page_dedup.filter_text(text)
            if not text:
                continue
        if qfilter is not None and not qfilter.accept(text):
            continue
        if dedup is not None and dedup.is_duplicate(text):
            continue

        sep = "\x1e" if doc_sentinel else "\n\n"
        clean_text = text.replace("\r", "") + sep
        if strict_utf8:
            utf8_counters = getattr(stream_weighted_sources, "_utf8_counters", {"checked": 0, "malformed_utf8": 0})
            stream_weighted_sources._utf8_counters = utf8_counters
            chunk = strict_utf8_bytes(clean_text, utf8_counters)
            if not chunk:
                continue
        else:
            chunk = clean_text.encode("utf-8", errors="ignore")
        if min_row_bytes > 0 and len(chunk) < min_row_bytes:
            continue
        if max_row_bytes > 0 and len(chunk) > max_row_bytes:
            continue
        # W2500-0757: Page-level byte accounting with clipped emission for byte-exact max_bytes
        if max_bytes > 0 and emitted + len(chunk) > max_bytes:
            chunk = chunk[: max(0, max_bytes - emitted)]
        if not chunk:
            break
        if flush_bytes > 0:
            pending_buf.extend(chunk)
            if len(pending_buf) >= flush_bytes:
                out_stream.write(bytes(pending_buf))
                pending_buf.clear()
        else:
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

    if pending_buf:
        out_stream.write(bytes(pending_buf))
        out_stream.flush()
        pending_buf.clear()
    if not fetched_any and any(src.failed for src in sources):
        return 1
    return 0


def build_sources(args) -> list:
    mega_catalog = getattr(args, "mega_catalog", "")
    if mega_catalog:
        catalog = load_mega_catalog(mega_catalog)
        domains = [d for d in str(getattr(args, "mega_domains", "") or "").split(",") if d.strip()]
        specs = mega_slice_sources(
            catalog,
            stage=getattr(args, "mega_stage", ""),
            tier=getattr(args, "mega_tier", ""),
            domains=domains,
            limit=int(getattr(args, "mega_limit", 0) or 0),
            default_field=args.field,
        )
        if not specs:
            raise ValueError("mega catalog slice is empty; relax --mega-stage/--mega-tier/--mega-domains")
        sys.stderr.write(
            f"[stream_parquet] mega catalog slice: {len(specs)} datasets "
            f"(tier={getattr(args, 'mega_tier', '') or '*'}, "
            f"stage={getattr(args, 'mega_stage', '') or '*'}, "
            f"domains={','.join(domains) or '*'}) with DoReMi basin weights + auto 13-gram decontamination\n"
        )
        return specs
    if getattr(args, "basin_config", "") or getattr(args, "basin_profile", ""):
        specs = load_basin_profile(
            profile_name=getattr(args, "basin_profile", ""),
            config_path=getattr(args, "basin_config", ""),
            default_field=args.field,
        )
        return specs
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
            assert verify_math_expression(f"{a} + {b}", ans)
            return (
                f"[SYNTH:MATH] Problem: A warehouse holds {a} crates and receives {b} more crates. "
                f"How many crates are there in total?\n"
                f"Solution: {a} + {b} = {ans}.\nAnswer: {ans}"
            )
        if kind == 1:
            a = self.rng.randint(80, 600)
            b = self.rng.randint(10, a - 5)
            ans = a - b
            assert verify_math_expression(f"{a} - {b}", ans)
            return (
                f"[SYNTH:MATH] Problem: A library starts with {a} books and lends out {b} books. "
                f"How many books remain?\n"
                f"Solution: {a} - {b} = {ans}.\nAnswer: {ans}"
            )
        pct = self.rng.choice([10, 20, 25, 50])
        base = self.rng.randint(2, 40) * 20
        ans = (base * pct) // 100
        assert verify_math_expression(f"({base} * {pct}) // 100", ans)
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



# ============================================================================
# Wave 5C: Multi-Dataset Zero-Download Parquet Basin Router & Domain 04 Upgrades
# (W2500-0760, 0763, 0764, 0767, 0768, 0769, 0770, 0771, 0772, 0773, 0775, 0778)
# ============================================================================
import queue
import threading

# Verified 2026 public Hugging Face open Parquet pretraining basins.
# All weights/configs/thresholds are overridable via --basin-config JSON or CLI flags.
BASIN_PROFILES = {
    "agi_mix": [
        {
            "domain": "web_edu",
            "dataset": "HuggingFaceFW/fineweb-edu",
            "config": "sample-10BT",
            "configs": [
                {"config": "sample-10BT", "share": 0.65},
                {"config": "sample-100BT", "share": 0.35},
            ],
            "split": "train",
            "field": "text",
            "weight": 0.35,
            "norm_mode": "prose",
        },
        {
            "domain": "textbooks",
            "dataset": "HuggingFaceTB/smollm-corpus",
            "config": "cosmopedia-v2",
            "split": "train",
            "field": "text",
            "weight": 0.20,
            "norm_mode": "markdown",
        },
        {
            "domain": "math",
            "dataset": "HuggingFaceTB/finemath",
            "config": "finemath-4plus",
            "split": "train",
            "field": "text",
            "weight": 0.15,
            "norm_mode": "math",
        },
        {
            "domain": "code",
            "dataset": "HuggingFaceTB/smollm-corpus",
            "config": "python-edu",
            "split": "train",
            "field": "text",
            "weight": 0.15,
            "norm_mode": "code",
        },
        {
            "domain": "science",
            "dataset": "allenai/peS2o",
            "config": "default",
            "split": "train",
            "field": "text",
            "weight": 0.08,
            "norm_mode": "prose",
        },
        {
            "domain": "multilingual",
            "dataset": "HuggingFaceFW/fineweb-2",
            "config": "fra_Latn",
            "split": "train",
            "field": "text",
            "weight": 0.07,
            "norm_mode": "prose",
        },
    ],
    "code_math": [
        {
            "domain": "math",
            "dataset": "HuggingFaceTB/finemath",
            "config": "finemath-4plus",
            "split": "train",
            "field": "text",
            "weight": 0.45,
            "norm_mode": "math",
        },
        {
            "domain": "code",
            "dataset": "HuggingFaceTB/smollm-corpus",
            "config": "python-edu",
            "split": "train",
            "field": "text",
            "weight": 0.40,
            "norm_mode": "code",
        },
        {
            "domain": "textbooks",
            "dataset": "HuggingFaceTB/smollm-corpus",
            "config": "cosmopedia-v2",
            "split": "train",
            "field": "text",
            "weight": 0.15,
            "norm_mode": "markdown",
        },
    ],
    "multilingual": [
        {
            "domain": "web_edu",
            "dataset": "HuggingFaceFW/fineweb-edu",
            "config": "sample-10BT",
            "split": "train",
            "field": "text",
            "weight": 0.45,
            "norm_mode": "prose",
        },
        {
            "domain": "multilingual_fr",
            "dataset": "HuggingFaceFW/fineweb-2",
            "config": "fra_Latn",
            "split": "train",
            "field": "text",
            "weight": 0.20,
            "norm_mode": "prose",
        },
        {
            "domain": "multilingual_de",
            "dataset": "HuggingFaceFW/fineweb-2",
            "config": "deu_Latn",
            "split": "train",
            "field": "text",
            "weight": 0.20,
            "norm_mode": "prose",
        },
        {
            "domain": "multilingual_es",
            "dataset": "HuggingFaceFW/fineweb-2",
            "config": "spa_Latn",
            "split": "train",
            "field": "text",
            "weight": 0.15,
            "norm_mode": "prose",
        },
    ],
}


def load_basin_profile(profile_name: str = "", config_path: str = "", default_field: str = "text") -> list:
    """Load a multi-basin dataset registry from a built-in profile or JSON config file."""
    raw_entries = []
    if config_path:
        with open(config_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "basins" in data:
            raw_entries = data["basins"]
        elif isinstance(data, list):
            raw_entries = data
        else:
            raise ValueError(f"Invalid basin config JSON in {config_path}")
    elif profile_name:
        if profile_name not in BASIN_PROFILES:
            raise ValueError(f"Unknown basin profile '{profile_name}' (choices: {sorted(BASIN_PROFILES.keys())})")
        raw_entries = copy.deepcopy(BASIN_PROFILES[profile_name])
    else:
        return []
    out = []
    for e in raw_entries:
        norm = normalize_source(e, default_field=default_field)
        norm["domain"] = str(e.get("domain", norm["dataset"]))
        norm["norm_mode"] = str(e.get("norm_mode", "prose"))
        if isinstance(e.get("configs"), list) and e["configs"]:
            norm["configs"] = [
                {"config": str(c.get("config", norm["config"])), "share": float(c.get("share", 1.0))}
                for c in e["configs"]
            ]
        out.append(norm)
    return out


MEGA_CATALOG_SCHEMA = "wubu.hf_parquet_mega"
MEGA_DOMAINS = (
    "web_edu", "synthetic_cot", "math", "code", "stem_books", "multilingual",
    "agent_tool", "sft_rlvr", "audio_speech", "vision_rgb", "video_omni",
    "long_context",
)
MEGA_STAGES = (
    "stage1_base_pretrain", "stage2_midtrain_longctx", "stage3_anneal_hq",
    "stage4_sft_cot", "stage5_rlvr_grpo", "stage6_omni_align",
)
MEGA_TIERS = ("S", "A", "B")

# Built-in canonical benchmark seeds used for automatic 13-gram decontamination
# whenever a --mega-catalog slice is streamed without an explicit n-gram export.
MEGA_DEFAULT_DECONTAM_TEXTS = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May? Answer: 72",
    "Question: What is the capital of France? A. Paris B. Lyon C. Marseille D. Nice Answer: A",
    "Multiple choice: Which of the following is a prime number? A. 9 B. 15 C. 17 D. 21 Answer: C",
    "Write a Python function has_close_elements(numbers, threshold) that returns True if any two numbers "
    "in the list are closer than threshold.",
    "Question: What is the derivative of x^2 with respect to x? Answer: 2x",
    "Context: The Eiffel Tower is located in Paris, France. Question: In which city is the Eiffel Tower located? Answer: Paris",
    "Solve the integral of 2x dx from 0 to 3. Answer: 9",
    "Complete the sentence: The quick brown fox jumps over the lazy dog.",
)


def load_mega_catalog(path: str) -> dict:
    """Load and schema-validate a verified Hugging Face Parquet mega-catalog."""
    if not path or not os.path.isfile(path):
        raise ValueError(f"mega catalog not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError("mega catalog must be a JSON object")
    if payload.get("schema") != MEGA_CATALOG_SCHEMA:
        raise ValueError(f"unexpected mega catalog schema: {payload.get('schema')!r}")
    datasets = payload.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("mega catalog has no datasets list")
    return payload


def mega_slice_sources(catalog: dict, stage: str = "", tier: str = "",
                       domains=None, limit: int = 0,
                       default_field: str = "text") -> list:
    """Project a mega-catalog slice into weighted Parquet source specs."""
    stage = str(stage or "").strip()
    tier = str(tier or "").strip().upper()
    if stage and stage not in MEGA_STAGES:
        raise ValueError(f"unknown mega stage {stage!r}; choices: {list(MEGA_STAGES)}")
    if tier and tier not in MEGA_TIERS:
        raise ValueError(f"unknown mega tier {tier!r}; choices: {list(MEGA_TIERS)}")
    domain_set = {str(d).strip() for d in (domains or []) if str(d).strip()}
    unknown = sorted(d for d in domain_set if d not in MEGA_DOMAINS)
    if unknown:
        raise ValueError(f"unknown mega domain(s) {unknown}; choices: {list(MEGA_DOMAINS)}")
    out = []
    for entry in catalog.get("datasets", []):
        if not isinstance(entry, dict):
            continue
        if stage and str(entry.get("curriculum_stage", "")) != stage:
            continue
        if tier and str(entry.get("quality_tier", "")).upper() != tier:
            continue
        if domain_set and str(entry.get("domain", "")) not in domain_set:
            continue
        dataset = str(entry.get("dataset_id") or "").strip()
        if not dataset:
            continue
        try:
            weight = float(entry.get("wubu_basin_weight", 1.0))
        except (TypeError, ValueError):
            weight = 1.0
        spec = normalize_source({
            "dataset": dataset,
            "config": entry.get("parquet_config") or "default",
            "split": entry.get("parquet_split") or "train",
            "field": entry.get("field") or default_field,
            "weight": max(0.0, weight),
            "offset": 0,
        }, default_field=default_field)
        spec["domain"] = str(entry.get("domain") or dataset)
        spec["mega_stage"] = str(entry.get("curriculum_stage") or "")
        spec["mega_tier"] = str(entry.get("quality_tier") or "")
        out.append(spec)
        if limit and len(out) >= int(limit):
            break
    if out and not any(src["weight"] > 0.0 for src in out):
        for src in out:
            src["weight"] = 1.0
    return out


def mega_auto_decontamination() -> BenchmarkDecontaminationFilter:
    """Automatic char+word 13-gram benchmark decontamination for mega slices."""
    return BenchmarkDecontaminationFilter.from_texts(
        MEGA_DEFAULT_DECONTAM_TEXTS,
        char_window=DECONTAM_NGRAM_WINDOW,
        word_window=DECONTAM_NGRAM_WINDOW,
        bloom_bits=DECONTAM_BLOOM_BITS,
        bloom_hashes=DECONTAM_BLOOM_HASHES,
    )


class BasinHealthTracker:
    """Health-aware circuit breaker for HF endpoints: shifts traffic away from rate-limited
    or failing basins during cooldown and automatically re-enables them afterward."""

    def __init__(self, fail_limit: int = 3, cooldown_sec: float = 30.0, clock=None) -> None:
        self.fail_limit = max(1, int(fail_limit))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self._clock = clock or time.monotonic
        self._failures = {}
        self._cooldown_until = {}
        self.fallback_events = 0

    def record_success(self, key: str) -> None:
        self._failures[key] = 0
        self._cooldown_until.pop(key, None)

    def record_failure(self, key: str) -> bool:
        cnt = self._failures.get(key, 0) + 1
        self._failures[key] = cnt
        if cnt >= self.fail_limit:
            self._cooldown_until[key] = self._clock() + self.cooldown_sec
            self.fallback_events += 1
            return True
        return False

    def is_healthy(self, key: str) -> bool:
        until = self._cooldown_until.get(key)
        if until is None:
            return True
        if self._clock() >= until:
            self._cooldown_until.pop(key, None)
            self._failures[key] = 0
            return True
        return False


def format_basin_header(domain: str, fmt: str = "<|basin:{domain}|>\n") -> str:
    """Format a configurable domain-tagged basin header."""
    if not fmt:
        return ""
    return fmt.format(domain=domain)


# W2500-0775: Field-specific text normalization
def normalize_field_text(text: str, mode: str = "prose") -> str:
    """Apply field-specific normalization preserving code indentation & math tokens."""
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    if mode == "code":
        # Preserve leading indentation; strip trailing whitespace per line
        return "\n".join(line.rstrip() for line in t.split("\n")).rstrip("\n")
    if mode == "math":
        # Preserve LaTeX backslashes and line breaks; collapse runs of >3 blank lines
        lines = [line.rstrip() for line in t.split("\n")]
        out, blanks = [], 0
        for ln in lines:
            if not ln:
                blanks += 1
                if blanks <= 2:
                    out.append(ln)
            else:
                blanks = 0
                out.append(ln)
        return "\n".join(out)
    if mode == "markdown":
        return "\n".join(line.rstrip() for line in t.split("\n")).strip()
    # Default prose: collapse excessive spaces while preserving paragraph breaks
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    return "\n\n".join(" ".join(p.split()) for p in paras)


# W2500-0770: Low-entropy row early drop
def row_passes_min_entropy(text: str, min_entropy: float = 0.0) -> bool:
    """Return True if the UTF-8 byte Shannon entropy of text is >= min_entropy."""
    if min_entropy <= 0.0:
        return True
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return False
    return byte_shannon_entropy(raw) >= min_entropy


# W2500-0764: Page-level self-similarity skip
class PageSelfSimilaritySkipper:
    """4-shingle MinHash page-level skipper against a rolling window."""

    def __init__(self, threshold: float = 0.85, window: int = 128, num_perm: int = 16) -> None:
        self.threshold = float(threshold)
        self.window = max(1, int(window))
        self.num_perm = max(4, int(num_perm))
        self._history = collections.deque(maxlen=self.window)
        self.skipped = 0

    def _signature(self, page_text: str) -> tuple:
        raw = page_text.encode("utf-8", errors="ignore")
        if len(raw) < 4:
            return (0,) * self.num_perm
        shingles = set()
        step = max(1, len(raw) // 512)
        for i in range(0, len(raw) - 3, step):
            shingles.add(zlib.crc32(raw[i:i + 4]) & 0xFFFFFFFF)
        sig = []
        for k in range(self.num_perm):
            salt = ((k + 1) * 0x9E3779B1) & 0xFFFFFFFF
            m = min(((h ^ salt) * 0x45D9F3B) & 0xFFFFFFFF for h in shingles)
            sig.append(m)
        return tuple(sig)

    def should_skip(self, page_text: str) -> bool:
        sig = self._signature(page_text)
        for prev in self._history:
            matches = sum(1 for a, b in zip(sig, prev) if a == b)
            if (matches / self.num_perm) >= self.threshold:
                self.skipped += 1
                return True
        self._history.append(sig)
        return False


# W2500-0767: Multi-config blending for one dataset family
class MultiConfigBlender:
    """Rotates across multiple configs of one dataset family according to share weights."""

    def __init__(self, configs: list, seed: int = 1337) -> None:
        self.configs = [
            {"config": str(c["config"]), "share": max(1e-6, float(c.get("share", 1.0)))}
            for c in configs
        ]
        self._rng = random.Random(seed)
        self._counts = {c["config"]: 0 for c in self.configs}

    def pick_config(self) -> str:
        if len(self.configs) == 1:
            cfg = self.configs[0]["config"]
            self._counts[cfg] += 1
            return cfg
        weights = [c["share"] for c in self.configs]
        idx = select_weighted(weights, self._rng)
        cfg = self.configs[idx]["config"]
        self._counts[cfg] += 1
        return cfg


# W2500-0768: Direct shard HTTP-range reader with optional pyarrow
class PyArrowShardReader:
    """Optional pyarrow Parquet batch reader with graceful fallback when pyarrow is absent."""

    def __init__(self) -> None:
        try:
            import pyarrow.parquet as pq  # type: ignore
            self._pq = pq
            self.available = True
        except Exception:
            self._pq = None
            self.available = False

    def iter_local_parquet(self, path: str, field: str = "text", batch_rows: int = 100):
        if not self.available:
            return
        pf = self._pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=[field]):
            for val in batch.column(0).to_pylist():
                if val:
                    yield str(val)


# W2500-0760: Bounded prefetch queue for Parquet page rows
class BoundedPrefetchQueue:
    """Prefetches pages on a background worker thread into a bounded queue(maxsize)."""

    _SENTINEL = object()

    def __init__(self, page_producer, maxsize: int = 2) -> None:
        self._producer = page_producer
        self._q = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop = threading.Event()
        self._exc = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for page in self._producer():
                if self._stop.is_set():
                    break
                while not self._stop.is_set():
                    try:
                        self._q.put(page, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self._exc = exc
        finally:
            try:
                self._q.put(self._SENTINEL, timeout=0.2)
            except queue.Full:
                pass

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is self._SENTINEL:
                if self._exc is not None:
                    raise self._exc
                break
            yield item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


# W2500-0763 & W2500-0769 & W2500-0771: Newline-aligned chunk padding,
# flush cadence tied to batch*ctx_len, and BrokenPipe-safe writer without traceback.
class BrokenPipeSafeWriter:
    """Buffered binary stream writer with newline-aligned document padding,
    batch*ctx_len flush cadence, and BrokenPipe-safe shutdown."""

    def __init__(self, raw_stream, flush_bytes: int = 0, newline_pad: bool = True) -> None:
        self._raw = raw_stream
        self.flush_bytes = max(0, int(flush_bytes))
        self.newline_pad = bool(newline_pad)
        self._pending = bytearray()
        self.bytes_written = 0
        self.flushes = 0
        self.broken_pipe = False

    def write_doc(self, payload: bytes) -> bool:
        if self.broken_pipe:
            return False
        self._pending.extend(payload)
        if self.newline_pad and not payload.endswith(b"\n\n"):
            if payload.endswith(b"\n"):
                self._pending.extend(b"\n")
            else:
                self._pending.extend(b"\n\n")
        if self.flush_bytes <= 0 or len(self._pending) >= self.flush_bytes:
            return self.flush()
        return True

    def flush(self) -> bool:
        if self.broken_pipe or not self._pending:
            return not self.broken_pipe
        try:
            self._raw.write(bytes(self._pending))
            self._raw.flush()
            self.bytes_written += len(self._pending)
            self._pending.clear()
            self.flushes += 1
            return True
        except BrokenPipeError:
            self.broken_pipe = True
            self._pending.clear()
            if self._raw in (sys.stdout, getattr(sys.stdout, "buffer", None)):
                silence_broken_stdout()
            return False


# W2500-0772: Seeded window shuffle of page offsets
class SeededWindowOffsetShuffler:
    """Samples page offsets inside a sliding window of W pages with deterministic seed."""

    def __init__(self, window_pages: int = 200, batch_rows: int = 100, seed: int = 1337, start_offset: int = 0) -> None:
        self.window_pages = max(1, int(window_pages))
        self.batch_rows = max(1, int(batch_rows))
        self._rng = random.Random(seed)
        self._base = max(0, int(start_offset))
        self._queue = []

    def next_offset(self) -> int:
        if not self._queue:
            offsets = [self._base + i * self.batch_rows for i in range(self.window_pages)]
            self._rng.shuffle(offsets)
            self._queue = offsets
            self._base += self.window_pages * self.batch_rows
        return self._queue.pop()


# W2500-0773: Dataset weight ramp-in schedule
class DatasetWeightRamper:
    """Linearly ramps each data source's share from floor to target over ramp_rows rows."""

    def __init__(self, target_weights: dict, ramp_rows: int = 0, floor: float = 0.05) -> None:
        self.target_weights = {k: float(v) for k, v in target_weights.items()}
        self.ramp_rows = max(0, int(ramp_rows))
        self.floor = max(1e-6, float(floor))
        self._seen = {k: 0 for k in self.target_weights}

    def effective_weight(self, key: str) -> float:
        target = self.target_weights.get(key, 1.0)
        if self.ramp_rows <= 0:
            return target
        seen = self._seen.get(key, 0)
        alpha = min(1.0, float(seen) / float(self.ramp_rows))
        return target * (self.floor + (1.0 - self.floor) * alpha)

    def observe(self, key: str) -> None:
        self._seen[key] = self._seen.get(key, 0) + 1


# W2500-0778: Age-decayed replay priority
class AgeDecayedReplayPriority:
    """Maintains replay items with exponential age-decayed priority sampling."""

    def __init__(self, capacity: int = 256, decay: float = 0.98, seed: int = 1337) -> None:
        self.capacity = max(1, int(capacity))
        self.decay = min(max(float(decay), 0.5), 0.9999)
        self._rng = random.Random(seed)
        self._items = []  # list of (step_added, base_priority, payload_bytes)
        self._tick = 0

    def add(self, payload: bytes, priority: float = 1.0) -> None:
        self._tick += 1
        self._items.append((self._tick, max(1e-6, float(priority)), payload))
        if len(self._items) > self.capacity:
            # Drop lowest age-decayed priority item
            scores = [self._score(st, pr) for st, pr, _ in self._items]
            drop_i = min(range(len(scores)), key=lambda i: scores[i])
            self._items.pop(drop_i)

    def _score(self, step_added: int, base_priority: float) -> float:
        age = max(0, self._tick - step_added)
        return base_priority * (self.decay ** age)

    def sample(self) -> bytes:
        if not self._items:
            return b""
        weights = [self._score(st, pr) for st, pr, _ in self._items]
        idx = select_weighted(weights, self._rng)
        return self._items[idx][2]



# =============================================================================
# Wave 6C: Replay Stratification, Coverage, Adaptive Schedules & Stream Safety
# (W2500-0779, 0780, 0782, 0783, 0785, 0786, 0787, 0789, 0791, 0793, 0797,
#  W2500-1879, 1880, 1896)
# =============================================================================

class LossStratifiedReplay:
    """W2500-0779: Store high-loss chunks in a priority slab and sample at configurable share."""
    def __init__(self, high_loss_threshold: float = 3.0, priority_share: float = 0.5,
                 max_items: int = 2048, seed: int = 0):
        self.high_loss_threshold = float(high_loss_threshold)
        self.priority_share = max(0.0, min(1.0, float(priority_share)))
        self.max_items = max(1, int(max_items))
        self.priority_slab: list[tuple[bytes, float]] = []
        self.regular_slab: list[tuple[bytes, float]] = []
        self._rng = random.Random(seed)

    def add(self, chunk: bytes, loss: float) -> None:
        slab = self.priority_slab if float(loss) >= self.high_loss_threshold else self.regular_slab
        slab.append((chunk, float(loss)))
        if len(slab) > self.max_items:
            slab.pop(0)

    def sample(self) -> bytes:
        use_pri = bool(self.priority_slab) and (
            not self.regular_slab or self._rng.random() < self.priority_share
        )
        slab = self.priority_slab if use_pri else self.regular_slab
        if not slab:
            return b""
        return self._rng.choice(slab)[0]


class NgramCoverageReplay:
    """W2500-0780: Bucket replay chunks by hashed 4-gram signature and sample uniformly across buckets."""
    def __init__(self, num_buckets: int = 64, max_per_bucket: int = 64, seed: int = 0):
        self.num_buckets = max(1, int(num_buckets))
        self.max_per_bucket = max(1, int(max_per_bucket))
        self.buckets: dict[int, list[bytes]] = {}
        self._rng = random.Random(seed)

    def _bucket_id(self, chunk: bytes) -> int:
        if len(chunk) < 4:
            return int.from_bytes(hashlib.blake2b(chunk, digest_size=8).digest(), "little") % self.num_buckets
        h = 0
        for i in range(0, min(len(chunk) - 3, 64), 4):
            h ^= int.from_bytes(hashlib.blake2b(chunk[i:i+4], digest_size=8).digest(), "little")
        return h % self.num_buckets

    def add(self, chunk: bytes) -> int:
        b = self._bucket_id(chunk)
        arr = self.buckets.setdefault(b, [])
        arr.append(chunk)
        if len(arr) > self.max_per_bucket:
            arr.pop(0)
        return b

    def sample(self) -> bytes:
        if not self.buckets:
            return b""
        b = self._rng.choice(list(self.buckets.keys()))
        return self._rng.choice(self.buckets[b])


class AdaptiveReplayController:
    """W2500-0782: Lower replay ratio after consecutive val BPC improvements; raise on regression."""
    def __init__(self, ratio: float = 0.25, step: float = 0.05, floor: float = 0.10,
                 ceiling: float = 0.60, improve_streak_req: int = 2):
        self.ratio = float(ratio)
        self.step = float(step)
        self.floor = float(floor)
        self.ceiling = float(ceiling)
        self.improve_streak_req = max(1, int(improve_streak_req))
        self._last_bpc: float | None = None
        self._improve_streak = 0

    def update(self, val_bpc: float) -> float:
        bpc = float(val_bpc)
        if self._last_bpc is not None:
            if bpc < self._last_bpc:
                self._improve_streak += 1
                if self._improve_streak >= self.improve_streak_req:
                    self.ratio = max(self.floor, round(self.ratio - self.step, 6))
                    self._improve_streak = 0
            elif bpc > self._last_bpc:
                self._improve_streak = 0
                self.ratio = min(self.ceiling, round(self.ratio + self.step, 6))
        self._last_bpc = bpc
        return self.ratio


class AnchoredReplayBuffer:
    """W2500-0783: Pin a best-checkpoint anchor slice with configurable anchor sampling share."""
    def __init__(self, anchor_share: float = 0.10, max_anchor_bytes: int = 512 * 1024, seed: int = 0):
        self.anchor_share = max(0.0, min(1.0, float(anchor_share)))
        self.max_anchor_bytes = max(1, int(max_anchor_bytes))
        self.anchor_slice: bytes = b""
        self.rolling_chunks: list[bytes] = []
        self._rng = random.Random(seed)

    def pin_best_anchor(self, stream_slice: bytes) -> None:
        self.anchor_slice = bytes(stream_slice[:self.max_anchor_bytes])

    def add_rolling(self, chunk: bytes) -> None:
        self.rolling_chunks.append(chunk)

    def sample(self, win_bytes: int = 128) -> bytes:
        use_anchor = bool(self.anchor_slice) and (
            not self.rolling_chunks or self._rng.random() < self.anchor_share
        )
        if use_anchor:
            if len(self.anchor_slice) <= win_bytes:
                return self.anchor_slice
            off = self._rng.randint(0, len(self.anchor_slice) - win_bytes)
            return self.anchor_slice[off:off + win_bytes]
        if not self.rolling_chunks:
            return b""
        return self._rng.choice(self.rolling_chunks)


def doc_aligned_replay_chunk(buf: bytes, ctx_len: int, seed: int = 0) -> bytes:
    """W2500-0785: Split replay buffer on 0x1e / double-newline and return whole documents up to ctx_len."""
    if not buf or ctx_len <= 0:
        return b""
    sep = b"\x1e" if b"\x1e" in buf else b"\n\n"
    docs = [d.strip() for d in buf.split(sep) if d.strip()]
    if not docs:
        return buf[:ctx_len]
    rng = random.Random(seed)
    idx = rng.randrange(len(docs))
    out = bytearray()
    for k in range(len(docs)):
        cand = docs[(idx + k) % len(docs)]
        add = (sep if out else b"") + cand
        if len(out) + len(add) > ctx_len:
            if not out:
                return cand[:ctx_len]
            break
        out.extend(add)
    return bytes(out)


def compact_replay_blocks(buf: bytes, block_size: int = 256, dup_threshold: float = 0.05) -> tuple[bytes, int]:
    """W2500-0786: Deduplicate replay buffer by 64-bit hashes of fixed blocks when duplicates exceed threshold."""
    if not buf or block_size <= 0:
        return buf, 0
    blocks = [buf[i:i + block_size] for i in range(0, len(buf), block_size)]
    seen: set[bytes] = set()
    unique: list[bytes] = []
    dups = 0
    for blk in blocks:
        h = hashlib.blake2b(blk, digest_size=8).digest()
        if h in seen:
            dups += 1
        else:
            seen.add(h)
            unique.append(blk)
    dup_ratio = dups / max(1, len(blocks))
    if dup_ratio > dup_threshold:
        return b"".join(unique), dups
    return buf, 0


class RareByteQuotaTracker:
    """W2500-0787: Track stream byte histogram and reserve configurable quota for rare-byte chunks."""
    def __init__(self, rare_threshold: int = 5, quota: float = 0.02, seed: int = 0):
        self.rare_threshold = max(1, int(rare_threshold))
        self.quota = max(0.0, min(1.0, float(quota)))
        self.hist = [0] * 256
        self.rare_chunks: list[bytes] = []
        self._rng = random.Random(seed)

    def observe(self, chunk: bytes) -> bool:
        has_rare = any(self.hist[b] < self.rare_threshold for b in chunk)
        for b in chunk:
            self.hist[b] += 1
        if has_rare:
            self.rare_chunks.append(chunk)
        return has_rare

    def sample_rare(self) -> bytes:
        return self._rng.choice(self.rare_chunks) if self.rare_chunks else b""


class EpochWithoutReplacementSampler:
    """W2500-0789: Shuffle block indices per epoch and pop without replacement until exhausted."""
    def __init__(self, n_blocks: int, seed: int = 0):
        self.n_blocks = max(1, int(n_blocks))
        self._rng = random.Random(seed)
        self._queue: list[int] = []
        self.epoch = 0

    def next_index(self) -> int:
        if not self._queue:
            self._queue = list(range(self.n_blocks))
            self._rng.shuffle(self._queue)
            self.epoch += 1
        return self._queue.pop()


def temperature_weighted_sample(items: list[tuple[bytes, float]], replay_temp: float = 1.0,
                                seed: int = 0) -> bytes:
    """W2500-0791: Softmax priority sampling controlled by configurable replay_temp."""
    if not items:
        return b""
    temp = max(1e-6, float(replay_temp))
    mx = max(s for _, s in items)
    weights = [math.exp((float(s) - mx) / temp) for _, s in items]
    total = sum(weights)
    rng = random.Random(seed)
    r = rng.random() * total
    acc = 0.0
    for (chunk, _), w in zip(items, weights):
        acc += w
        if r <= acc:
            return chunk
    return items[-1][0]


def kl_scaled_replay_share(fresh_bytes: bytes, replay_bytes: bytes, eps: float = 1e-6) -> tuple[float, float]:
    """W2500-0793: Estimate byte-histogram KL(fresh || replay) and return (kl, KL/(1+KL))."""
    if not fresh_bytes or not replay_bytes:
        return 0.0, 0.0
    fh = [eps] * 256
    rh = [eps] * 256
    for b in fresh_bytes:
        fh[b] += 1.0
    for b in replay_bytes:
        rh[b] += 1.0
    ft = sum(fh)
    rt = sum(rh)
    kl = 0.0
    for i in range(256):
        p = fh[i] / ft
        q = rh[i] / rt
        kl += p * math.log(p / q)
    kl = max(0.0, kl)
    return kl, kl / (1.0 + kl)


def cosine_anneal_replay_ratio(cycle: int, total_cycles: int, r_start: float = 0.5,
                               r_end: float = 0.2) -> float:
    """W2500-0797: Cosine-annealed replay ratio schedule over planned cycles."""
    if total_cycles <= 1:
        return float(r_end)
    t = max(0.0, min(1.0, float(cycle) / float(total_cycles - 1)))
    return float(r_end) + 0.5 * (float(r_start) - float(r_end)) * (1.0 + math.cos(math.pi * t))


class TransactionalCursor:
    """W2500-1879: Commit sidecar cursor only after successful stream flush & trainer rc == 0."""
    def __init__(self, path: str):
        self.path = path
        self.pending: dict[str, int] = {}

    def stage(self, offsets: dict[str, int]) -> None:
        self.pending = dict(offsets)

    def commit(self, flush_ok: bool, trainer_rc: int) -> bool:
        if not flush_ok or int(trainer_rc) != 0:
            return False
        save_offsets(self.path, self.pending)
        return True


def utf8_safe_truncate_bytes(data: bytes, max_bytes: int, append_newline: bool = True) -> bytes:
    """W2500-1880: Truncate bytes at a valid UTF-8 character boundary within max_bytes."""
    if max_bytes <= 0:
        return b""
    budget = max_bytes - 1 if (append_newline and max_bytes >= 1) else max_bytes
    if len(data) <= budget:
        out = data
    else:
        end = budget
        while end > 0 and (data[end] & 0xC0) == 0x80:
            end -= 1
        # Verify the leading byte at end-1..budget doesn't start an incomplete multibyte sequence
        while end > 0:
            try:
                data[:end].decode("utf-8")
                break
            except UnicodeDecodeError:
                end -= 1
        out = data[:end]
    if append_newline and (not out or not out.endswith(b"\n")):
        out = out + b"\n"
    return out


def write_all_retry(stream, data: bytes, max_retries: int = 8) -> int:
    """W2500-1896: Retry loop handling short writes and InterruptedError on pipes."""
    view = memoryview(data)
    total = 0
    retries = 0
    while total < len(view):
        try:
            n = stream.write(view[total:])
            if n is None:
                n = len(view) - total
            if n <= 0:
                retries += 1
                if retries > max_retries:
                    raise OSError("short write stalled after retries")
                continue
            total += n
            retries = 0
        except InterruptedError:
            retries += 1
            if retries > max_retries:
                raise
    return total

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

    # 2b. BenchmarkDecontaminationFilter: word + char 13-gram Bloom/hash filter
    eval_doc = ("What is the capital of France? Answer with the option letter only. "
                "Paris Lyon Marseille Nice")
    clean_doc = "An unrelated passage about tidal mechanics and coastal weather patterns."
    dnf = BenchmarkDecontaminationFilter.from_texts([eval_doc], bloom_bits=1 << 16)
    assert dnf.is_contaminated(eval_doc), "Exact evaluation text must be flagged"
    assert dnf.is_contaminated("repeat " + eval_doc[-60:]), "Shared 13-char n-gram must be flagged"
    assert not dnf.is_contaminated(clean_doc), "Clean text must pass decontamination"
    dnf_char = BenchmarkDecontaminationFilter(
        char_ngrams=decontam_char_ngrams(eval_doc), bloom_bits=0)
    assert dnf_char.is_contaminated(eval_doc) and dnf_char.char_hits == 1, "Char 13-gram filter failed"
    dnf_word = BenchmarkDecontaminationFilter(
        word_ngrams=decontam_word_ngrams(eval_doc), bloom_bits=0)
    assert dnf_word.is_contaminated(eval_doc) and dnf_word.word_hits == 1, "Word 13-gram filter failed"
    dnf_exact = BenchmarkDecontaminationFilter.from_texts([eval_doc], bloom_bits=0)
    assert dnf_exact.is_contaminated(eval_doc) and not dnf_exact.is_contaminated(clean_doc), \
        "Exact-mode decontamination disagrees with Bloom mode"
    tmp_ng = "/tmp/wubu_decontam_ngrams_test.json"
    atomic_write_json(tmp_ng, {
        "char_window": 13,
        "word_window": 13,
        "char_ngrams": sorted(decontam_char_ngrams(eval_doc)),
        "word_ngrams": sorted(decontam_word_ngrams(eval_doc)),
    })
    dnf_loaded = BenchmarkDecontaminationFilter.from_ngram_file(tmp_ng, bloom_bits=1 << 16)
    assert dnf_loaded.is_contaminated(eval_doc) and not dnf_loaded.is_contaminated(clean_doc), \
        "JSON n-gram export round-trip failed"
    os.remove(tmp_ng)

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


    # 12. Wave 4C Domain 04 self-tests (12 improvements)
    # W2500-0753: Fallback text-field chain resolution
    assert resolve_text_field({"markdown": "hello world"}, "text") == "hello world"
    assert resolve_text_field({"content": "abc", "text": ""}, "text") == "abc"
    # W2500-0754 + W2500-0755: Shard discovery mock & /filter fallback
    shard_info = discover_parquet_shards(
        "ds", "cfg", "train",
        fetcher=lambda url: {"parquet_files": [{"filename": "0000.parquet", "url": "https://x/0.parquet", "size": 4096, "split": "train"}]}
    )
    assert len(shard_info["shards"]) == 1 and shard_info["total_bytes"] == 4096
    # W2500-0758: Full-jitter HTTP backoff with Retry-After cap
    d_ra = compute_backoff_delay(3, retry_after="45", cap=30.0)
    d_exp = compute_backoff_delay(2, retry_after=None, base=1.0, cap=30.0, rng=random.Random(42))
    assert d_ra == 30.0 and 0.0 < d_exp <= 4.05
    # W2500-0761: Cross-page rolling dedup window
    cpd = CrossPageParagraphDedup(maxlen=256)
    p_out1 = cpd.filter_text("Para A\n\nPara B")
    p_out2 = cpd.filter_text("Para B\n\nPara C")
    assert p_out1 == "Para A\n\nPara B" and p_out2 == "Para C" and cpd.dropped == 1
    # W2500-0762: Malformed-UTF8 row skip with counters
    u_cnt = {}
    assert strict_utf8_bytes(b"valid utf8", u_cnt) == b"valid utf8"
    assert strict_utf8_bytes(b"\xff\xfe\x80", u_cnt) == b""
    assert u_cnt["malformed_utf8"] == 1 and u_cnt["checked"] == 2
    # W2500-0774: Validation-offset overlap guard
    vg = ValidationOffsetGuard(1000, 2000)
    assert vg.guard_cursor(1250) == 2000 and vg.guard_cursor(500) == 500 and vg.skips == 1
    # W2500-0876: Template textbook generator with worked examples
    tbg = TemplateTextbookGenerator(seed=42)
    units = [tbg.next_unit() for _ in range(6)]
    assert all("[SYNTH:TEXTBOOK]" in u and "Worked Example:" in u and "Answer:" in u for u in units)
    # W2500-0887: Recomputed-answer math verification
    assert verify_math_expression("(12 + 8) * 3 - 5", 55)
    assert not verify_math_expression("10 + 5", 16)
    # W2500-0757, W2500-0765, W2500-0766: Clipped emission, 0x1e sentinel, row byte length filter
    import io
    fake_src = ParquetSource(normalize_source({"dataset": "mock", "config": "c", "split": "train", "weight": 1.0}))
    fake_src.rows = [{"row": {"content": "tiny"}}, {"row": {"content": "A" * 40}}, {"row": {"content": "B" * 40}}]
    fake_src.exhausted = False
    orig_next = fake_src.next_row
    def _mock_next(br, val_guard=None):
        if fake_src.index >= len(fake_src.rows):
            fake_src.exhausted = True
            return None
        it = fake_src.rows[fake_src.index]
        fake_src.index += 1
        fake_src.cursor += 1
        return it
    fake_src.next_row = _mock_next
    bio = io.BytesIO()
    rc_clip = stream_weighted_sources(
        [fake_src], 10, max_bytes=50, seed=1, replay_buf=None, replay_ratio=0.0,
        out_stream=bio, offsets_state={}, offsets_path="",
        doc_sentinel=True, min_row_bytes=20, max_row_bytes=100, strict_utf8=True,
    )
    assert rc_clip == 0 and len(bio.getvalue()) == 50 and b"\x1e" in bio.getvalue()

    # Decontamination filter wired into the streaming path.
    dec_src = ParquetSource(normalize_source({"dataset": "mockd", "config": "c", "split": "train", "weight": 1.0}))
    dec_src.rows = [
        {"row": {"content": eval_doc}},
        {"row": {"content": clean_doc + " " + clean_doc}},
    ]
    dec_src.exhausted = False
    dec_src.index = 0

    def _dec_next(br, val_guard=None):
        if dec_src.index >= len(dec_src.rows):
            dec_src.exhausted = True
            return None
        item = dec_src.rows[dec_src.index]
        dec_src.index += 1
        dec_src.cursor += 1
        return item

    dec_src.next_row = _dec_next
    dec_bio = io.BytesIO()
    dec_filter = BenchmarkDecontaminationFilter.from_texts([eval_doc], bloom_bits=1 << 16)
    rc_dec = stream_weighted_sources(
        [dec_src], 10, max_bytes=10000, seed=1, replay_buf=None, replay_ratio=0.0,
        out_stream=dec_bio, offsets_state={}, offsets_path="", decontam=dec_filter,
    )
    dec_output = dec_bio.getvalue()
    assert rc_dec == 0 and b"capital of France" not in dec_output, "contaminated row leaked into stream"
    assert b"tidal mechanics" in dec_output, "clean row dropped by decontamination filter"


    # 13. Wave 5C: Multi-Dataset Basin Router + 12 Domain 04 upgrades
    agi_basins = load_basin_profile("agi_mix")
    assert len(agi_basins) == 6
    assert abs(sum(b["weight"] for b in agi_basins) - 1.0) < 1e-6
    assert any(b["domain"] == "math" and b["dataset"] == "HuggingFaceTB/finemath" for b in agi_basins)
    assert any(b["domain"] == "code" and b["config"] == "python-edu" for b in agi_basins)
    assert format_basin_header("math") == "<|basin:math|>\n"

    # Custom JSON basin config + health-aware circuit breaker fallback
    fake_t = [0.0]
    ht = BasinHealthTracker(fail_limit=2, cooldown_sec=10.0, clock=lambda: fake_t[0])
    assert ht.is_healthy("math")
    assert not ht.record_failure("math")
    assert ht.record_failure("math")
    assert not ht.is_healthy("math") and ht.fallback_events == 1
    fake_t[0] = 11.0
    assert ht.is_healthy("math")

    # W2500-0760: BoundedPrefetchQueue
    bpq = BoundedPrefetchQueue(lambda: iter([[1, 2], [3, 4], [5]]), maxsize=2)
    got_pages = list(bpq)
    bpq.close()
    assert got_pages == [[1, 2], [3, 4], [5]]

    # W2500-0763, 0769, 0771: BrokenPipeSafeWriter + newline-aligned padding + flush cadence
    sink = io.BytesIO()
    bpw = BrokenPipeSafeWriter(sink, flush_bytes=16, newline_pad=True)
    assert bpw.write_doc(b"hello") and bpw.flushes == 0
    assert bpw.write_doc(b"world_1234567890") and bpw.flushes >= 1
    assert sink.getvalue().endswith(b"\n\n")

    class _BrokenSink:
        def write(self, _b): raise BrokenPipeError()
        def flush(self): pass
    bpw2 = BrokenPipeSafeWriter(_BrokenSink(), flush_bytes=1, newline_pad=True)
    assert bpw2.write_doc(b"abc") is False and bpw2.broken_pipe is True

    # W2500-0764: PageSelfSimilaritySkipper
    skipper = PageSelfSimilaritySkipper(threshold=0.85, window=8, num_perm=16)
    p_sample = "hyperbolic poincare ball manifold streaming parquet dataset " * 10
    assert not skipper.should_skip(p_sample)
    assert skipper.should_skip(p_sample) and skipper.skipped == 1

    # W2500-0767: MultiConfigBlender
    mcb = MultiConfigBlender([{"config": "sample-10BT", "share": 0.7}, {"config": "sample-100BT", "share": 0.3}], seed=42)
    mcb_picks = [mcb.pick_config() for _ in range(50)]
    assert "sample-10BT" in mcb_picks and "sample-100BT" in mcb_picks

    # W2500-0768: PyArrowShardReader graceful availability check
    par = PyArrowShardReader()
    assert isinstance(par.available, bool)

    # W2500-0770: Low-entropy row early drop
    assert not row_passes_min_entropy("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", min_entropy=2.0)
    assert row_passes_min_entropy("The quick brown fox jumps over 13 lazy dogs! #2026", min_entropy=3.0)

    # W2500-0772: SeededWindowOffsetShuffler
    sws1 = SeededWindowOffsetShuffler(window_pages=10, batch_rows=50, seed=77)
    sws2 = SeededWindowOffsetShuffler(window_pages=10, batch_rows=50, seed=77)
    seq1 = [sws1.next_offset() for _ in range(10)]
    seq2 = [sws2.next_offset() for _ in range(10)]
    assert seq1 == seq2 and sorted(seq1) == [i * 50 for i in range(10)]

    # W2500-0773: DatasetWeightRamper
    ramper = DatasetWeightRamper({"a": 1.0, "b": 0.5}, ramp_rows=10, floor=0.1)
    rw0 = ramper.effective_weight("a")
    for _ in range(10):
        ramper.observe("a")
    rw1 = ramper.effective_weight("a")
    assert rw0 < rw1 and abs(rw1 - 1.0) < 1e-6

    # W2500-0775: Field-specific text normalization
    assert normalize_field_text("def f():\r\n    return 1  \r\n", "code") == "def f():\n    return 1"
    assert normalize_field_text("Hello    world\n\nSecond   para", "prose") == "Hello world\n\nSecond para"

    # W2500-0778: AgeDecayedReplayPriority
    adr = AgeDecayedReplayPriority(capacity=4, decay=0.8, seed=9)
    adr.add(b"old", priority=1.0)
    for k in range(5):
        adr.add(f"new_{k}".encode(), priority=1.0)
    assert len(adr._items) == 4 and adr.sample() != b""


    # Wave 6C self-tests (14 improvements: W2500-0779..0797, 1879, 1880, 1896)
    lsr = LossStratifiedReplay(high_loss_threshold=3.0, priority_share=0.5, seed=1)
    lsr.add(b"easy", 1.2)
    lsr.add(b"hard", 4.8)
    assert lsr.sample() in (b"easy", b"hard") and len(lsr.priority_slab) == 1

    ncr = NgramCoverageReplay(num_buckets=16, seed=2)
    ncr.add(b"hyperbolic manifold alpha")
    ncr.add(b"poincare geodesic beta")
    assert ncr.sample() != b""

    arc = AdaptiveReplayController(ratio=0.30, step=0.05, floor=0.10, ceiling=0.60, improve_streak_req=2)
    arc.update(2.50)
    arc.update(2.40)
    r_down = arc.update(2.30)
    assert abs(r_down - 0.25) < 1e-6
    r_up = arc.update(2.45)
    assert abs(r_up - 0.30) < 1e-6

    arb = AnchoredReplayBuffer(anchor_share=1.0, max_anchor_bytes=64, seed=3)
    arb.pin_best_anchor(b"ANCHOR_GOLDEN_BEST_CKPT_SLICE_2026")
    assert b"ANCHOR" in arb.sample(win_bytes=32)

    doc_ch = doc_aligned_replay_chunk(b"doc one\n\ndoc two\n\ndoc three", ctx_len=16, seed=4)
    assert len(doc_ch) <= 16 and len(doc_ch) > 0

    comp, dups = compact_replay_blocks(b"A" * 64 + b"A" * 64 + b"B" * 64, block_size=64, dup_threshold=0.05)
    assert dups == 1 and len(comp) == 128

    rqt = RareByteQuotaTracker(rare_threshold=2, quota=0.02, seed=5)
    assert rqt.observe(b"\xff\xfe rare") and rqt.sample_rare() != b""

    ewr = EpochWithoutReplacementSampler(n_blocks=5, seed=6)
    seen_ep1 = [ewr.next_index() for _ in range(5)]
    assert sorted(seen_ep1) == [0, 1, 2, 3, 4] and ewr.epoch == 1

    tws = temperature_weighted_sample([(b"lo", 0.1), (b"hi", 10.0)], replay_temp=0.1, seed=7)
    assert tws == b"hi"

    kl_val, kl_share = kl_scaled_replay_share(b"aaaaabbbbb", b"zzzzzyyyyy")
    assert kl_val > 0.0 and 0.0 < kl_share < 1.0

    r0 = cosine_anneal_replay_ratio(0, 10, 0.5, 0.2)
    r9 = cosine_anneal_replay_ratio(9, 10, 0.5, 0.2)
    assert abs(r0 - 0.5) < 1e-6 and abs(r9 - 0.2) < 1e-6

    tmp_tc = "/tmp/wubu_wave6c_tc.json"
    if os.path.exists(tmp_tc):
        os.remove(tmp_tc)
    tc = TransactionalCursor(tmp_tc)
    tc.stage({"ds": 42})
    assert tc.commit(flush_ok=True, trainer_rc=1) is False and not os.path.exists(tmp_tc)
    assert tc.commit(flush_ok=True, trainer_rc=0) is True and os.path.exists(tmp_tc)
    os.remove(tmp_tc)

    # Multi-byte UTF-8 safe truncation (rocket emoji is 4 bytes)
    u_trunc = utf8_safe_truncate_bytes("hello🚀world".encode("utf-8"), max_bytes=8, append_newline=True)
    assert u_trunc.decode("utf-8").endswith("\n") and len(u_trunc) <= 8

    class _ShortPipe:
        def __init__(self):
            self.buf = bytearray()
            self.calls = 0
        def write(self, b):
            self.calls += 1
            if self.calls == 1:
                raise InterruptedError()
            chunk = bytes(b[:3])
            self.buf.extend(chunk)
            return len(chunk)
    spipe = _ShortPipe()
    nw = write_all_retry(spipe, b"abcdefghi")
    assert nw == 9 and bytes(spipe.buf) == b"abcdefghi"

    # 13. Verified HF Parquet mega-catalog (2,000-deep) offline schema + slice resolution
    mega_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "research", "hf_parquet_mega_2000.json",
    )
    mega_catalog = load_mega_catalog(mega_path)
    mega_datasets = mega_catalog["datasets"]
    mega_ids = [str(r.get("dataset_id", "")) for r in mega_datasets]
    assert mega_catalog.get("count", 0) >= 2000, f"mega count < 2000: {mega_catalog.get('count')}"
    assert len(mega_datasets) >= 2000 and all(mega_ids), "mega catalog has empty dataset ids"
    assert len(set(mega_ids)) == len(mega_ids), "mega catalog contains duplicate dataset ids"
    assert mega_catalog.get("unique_count", 0) == len(set(mega_ids)), "mega unique_count mismatch"
    mega_required = ("dataset_id", "domain", "curriculum_stage", "quality_tier", "downloads",
                     "likes", "license", "parquet_ready", "x_mentions", "wubu_basin_weight")
    for rec in mega_datasets:
        missing = [k for k in mega_required if k not in rec]
        assert not missing, f"mega record {rec.get('dataset_id')} missing {missing}"
        assert rec["domain"] in MEGA_DOMAINS, f"invalid mega domain: {rec['domain']}"
        assert rec["curriculum_stage"] in MEGA_STAGES, f"invalid mega stage: {rec['curriculum_stage']}"
        assert rec["quality_tier"] in MEGA_TIERS, f"invalid mega tier: {rec['quality_tier']}"
        assert isinstance(rec["x_mentions"], list), "mega x_mentions must be a list"
    assert all(bool(r["parquet_ready"]) for r in mega_datasets), "mega catalog has non-Parquet entries"
    mega_s = mega_slice_sources(mega_catalog, tier="S", default_field="text")
    assert len(mega_s) >= 100, f"expected >= 100 S-tier sources, got {len(mega_s)}"
    for spec in mega_s:
        assert spec["dataset"] and spec["config"] and spec["split"], f"unresolved S-tier stream: {spec}"
        assert spec["weight"] > 0.0, f"non-positive S-tier weight: {spec['dataset']}"
    for stage in MEGA_STAGES:
        assert mega_slice_sources(mega_catalog, stage=stage), f"empty mega stage slice: {stage}"
    assert len(mega_slice_sources(mega_catalog, domains=["math", "code"])) >= 100, "mega domain slice too small"
    mega_decontam = mega_auto_decontamination()
    assert mega_decontam.is_contaminated(MEGA_DEFAULT_DECONTAM_TEXTS[0]), "mega auto decontam failed"
    assert not mega_decontam.is_contaminated("A calm paragraph about coastal tides and weather fronts."), \
        "mega auto decontam over-rejected clean text"
    mega_tier_counts = collections.Counter(r["quality_tier"] for r in mega_datasets)

    print(json.dumps({
        "self_test": "PASS",
        "mega_catalog": {
            "datasets": len(mega_datasets),
            "unique_ids": len(set(mega_ids)),
            "s_tier": mega_tier_counts.get("S", 0),
            "s_tier_sources_resolved": len(mega_s),
            "auto_decontam": mega_decontam.stats(),
        },
        "wave6c_replay_stream": {"compacted_dups": dups, "kl_share": round(kl_share, 4), "short_pipe_bytes": nw},
        "wave5c_basin_router": {
            "agi_mix_basins": len(agi_basins),
            "health_fallback_events": ht.fallback_events,
            "prefetch_pages": len(got_pages),
            "page_sim_skipped": skipper.skipped,
            "pyarrow_available": par.available,
            "bpw_flushes": bpw.flushes,
        },
        "wave4c_domain04": {"textbook_units": tbg.generated, "utf8_malformed": u_cnt["malformed_utf8"], "cross_page_dropped": cpd.dropped, "val_guard_skips": vg.skips, "clipped_bytes": len(bio.getvalue())},
        "quality_filter": {"kept": qf.kept, "dropped": qf.dropped, "reasons": dict(qf.reasons)},
        "decontamination": dnf.stats(),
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
    ap.add_argument("--replay-temp", type=float, default=1.0,
                    help="W2500-0791: softmax temperature for priority replay sampling")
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
    ap.add_argument("--decontam-ngrams", default="",
                    help="JSON benchmark n-gram export from wubu_qwen_eval.py --export-ngrams to filter out (char+word 13-grams)")
    ap.add_argument("--decontam-bloom-bits", type=int, default=DECONTAM_BLOOM_BITS,
                    help="Bloom filter bits for benchmark decontamination (0 = exact hash sets)")
    ap.add_argument("--decontam-hashes", type=int, default=DECONTAM_BLOOM_HASHES,
                    help="Bloom filter probe count for benchmark decontamination")
    ap.add_argument("--decontam-window", type=int, default=DECONTAM_NGRAM_WINDOW,
                    help="n-gram window for word-level and char-level decontamination")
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
    ap.add_argument("--server-filter", default="", help="W2500-0754: Optional datasets-server /filter WHERE predicate")
    ap.add_argument("--discover-shards", action="store_true", help="W2500-0755: Query /parquet shard metadata before streaming")
    ap.add_argument("--cross-page-dedup", action="store_true", help="W2500-0761: Enable 256-paragraph cross-page rolling dedup")
    ap.add_argument("--strict-utf8", action="store_true", help="W2500-0762: Skip malformed UTF-8 rows with counters")
    ap.add_argument("--doc-sentinel", action="store_true", help="W2500-0765: Emit 0x1e document boundary sentinel")
    ap.add_argument("--min-row-bytes", type=int, default=0, help="W2500-0766: Minimum row byte length filter")
    ap.add_argument("--max-row-bytes", type=int, default=0, help="W2500-0766: Maximum row byte length filter")
    ap.add_argument("--val-offset-guard", default="", metavar="START:END", help="W2500-0774: Reserved validation offset range to skip")
    ap.add_argument("--synth-textbook-ratio", type=float, default=0.0, help="W2500-0876: Fraction of template textbook worked examples")
    # Wave 5C: Multi-Dataset Zero-Download Parquet Basin Router & Domain 04 flags
    ap.add_argument("--basin-profile", default="", choices=("", "agi_mix", "code_math", "multilingual"),
                    help="Multi-dataset zero-download Parquet basin profile")
    ap.add_argument("--basin-config", default="",
                    help="Path to custom multi-basin JSON config overriding weights/datasets/thresholds")
    ap.add_argument("--emit-basin-headers", action="store_true",
                    help="Prepend domain-tagged basin header before each emitted document")
    ap.add_argument("--basin-header-fmt", default="<|basin:{domain}|>\n",
                    help="Format template for domain-tagged basin headers")
    ap.add_argument("--basin-fail-limit", type=int, default=3,
                    help="Consecutive fetch failures before tripping a basin circuit breaker")
    ap.add_argument("--basin-cooldown-sec", type=float, default=30.0,
                    help="Cooldown seconds before retrying a rate-limited/failed basin")
    ap.add_argument("--min-byte-entropy", type=float, default=0.0,
                    help="W2500-0770: drop rows whose UTF-8 byte Shannon entropy is below this threshold")
    ap.add_argument("--flush-bytes", type=int, default=0,
                    help="W2500-0769: buffer output until at least N bytes (e.g. batch*ctx_len)")
    ap.add_argument("--prefetch-pages", type=int, default=2,
                    help="W2500-0760: bounded prefetch queue depth for Parquet pages")
    ap.add_argument("--shuffle-window", type=int, default=0,
                    help="W2500-0772: sliding window size in pages for seeded offset shuffle (0=sequential)")
    ap.add_argument("--ramp-rows", type=int, default=0,
                    help="W2500-0773: linearly ramp each basin weight from floor to target over N rows")
    ap.add_argument("--page-sim-threshold", type=float, default=0.0,
                    help="W2500-0764: skip pages with 4-shingle minhash similarity >= threshold (0=off)")
    # Verified HF Parquet mega-catalog slicing (2,000-deep catalog)
    ap.add_argument("--mega-catalog", default="",
                    help="Path to research/hf_parquet_mega_2000.json (verified HF Parquet mega-catalog)")
    ap.add_argument("--mega-stage", default="", choices=("",) + MEGA_STAGES,
                    help="Filter mega-catalog slice by curriculum stage")
    ap.add_argument("--mega-tier", default="", choices=("",) + MEGA_TIERS,
                    help="Filter mega-catalog slice by quality tier (S/A/B)")
    ap.add_argument("--mega-domains", default="",
                    help="Comma-separated mega-catalog domain filter (e.g. math,code,stem_books)")
    ap.add_argument("--mega-limit", type=int, default=0,
                    help="Cap the number of mega-catalog datasets in the slice (0 = all)")
    ap.add_argument("--self-test", action="store_true",
                    help="Run offline self-test of quality filter, MinHash dedup, DoReMi, anneal, DRR & mega catalog")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.update_doremi_weights:
        raw = args.update_doremi_weights
        if os.path.exists(raw):
            with open(raw, "r", encoding="utf-8") as f:
                raw = f.read()
        try:
            val_bpc = json.loads(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"[stream_parquet] invalid --update-doremi-weights JSON: {exc}\n")
            return 2
        if not isinstance(val_bpc, dict):
            sys.stderr.write("[stream_parquet] --update-doremi-weights must be a JSON object\n")
            return 2
        cur_w = load_json_map(args.doremi_weights_file) if args.doremi_weights_file else {}
        new_w = doremi_update_weights(cur_w, val_bpc, step_size=args.doremi_step_size)
        if args.doremi_weights_file:
            atomic_write_json(args.doremi_weights_file, new_w)
        print(json.dumps(new_w, sort_keys=True))
        return 0

    val_guard = None
    if args.val_offset_guard:
        try:
            parts = [int(x) for x in args.val_offset_guard.split(":")]
            if len(parts) != 2:
                raise ValueError("expected START:END")
            val_guard = ValidationOffsetGuard(parts[0], parts[1])
        except ValueError as exc:
            sys.stderr.write(f"[stream_parquet] invalid --val-offset-guard {args.val_offset_guard!r}: {exc}\n")
            return 2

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

    decontam = None
    if args.decontam_ngrams:
        try:
            decontam = BenchmarkDecontaminationFilter.from_ngram_file(
                args.decontam_ngrams,
                char_window=args.decontam_window,
                word_window=args.decontam_window,
                bloom_bits=args.decontam_bloom_bits,
                bloom_hashes=args.decontam_hashes,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"[stream_parquet] invalid --decontam-ngrams {args.decontam_ngrams!r}: {exc}\n")
            return 2
    elif args.mega_catalog:
        decontam = mega_auto_decontamination()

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
            cross_page_dedup=CrossPageParagraphDedup() if args.cross_page_dedup else None,
            strict_utf8=args.strict_utf8,
            doc_sentinel=args.doc_sentinel,
            min_row_bytes=args.min_row_bytes,
            max_row_bytes=args.max_row_bytes,
            val_guard=val_guard,
            emit_basin_headers=args.emit_basin_headers or bool(args.basin_profile or args.basin_config),
            basin_header_fmt=args.basin_header_fmt,
            health_tracker=BasinHealthTracker(fail_limit=args.basin_fail_limit, cooldown_sec=args.basin_cooldown_sec),
            min_byte_entropy=args.min_byte_entropy,
            flush_bytes=args.flush_bytes,
            ramp_rows=args.ramp_rows,
            decontam=decontam,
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
