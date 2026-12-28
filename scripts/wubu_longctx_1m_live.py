#!/usr/bin/env python3
"""WuBu Phase 11 Lane 3: live 1M-context paged-KV + 512K streaming-output runner.

This runner evaluates the long-context path of ``wubu_fast`` end to end:

  1. ``checkpoint_niah_ruler`` -- multi-needle NIAH / RULER probes scored with a
     real ``.wubu`` checkpoint through ``wubu_fast --eval-logprobs``.  Each
     haystack plants several needles at different depths and each needle gets a
     4-way query; accuracy is compared against the 25% chance baseline with a
     one-sided binomial test.  This path feeds the full prompt to the model and
     never evicts or reloads a page, so it is reported as ``unpaged``.
  2. ``checkpoint_niah_paged`` -- the paged execution harness.  The haystack is
     split into byte pages written to disk, only a resident tail stays in RAM,
     and the remaining pages are evicted.  Evicted needles are scored only after
     their page has been retrieved and re-read from disk.  The report splits
     ``resident_recall`` from ``evicted_paged_recall`` and counts every
     eviction/reload so a depth label can never stand in for real paging.
  3. ``paged_kv_curve`` -- the WuBuKVFS pager needle benchmark swept over
     quantization modes and page sizes up to the full 1,048,576-token window.
     Every point records measured ``bytes_per_token`` (page bytes written /
     haystack tokens) and top-1 / top-k recall so the KV bytes/token vs recall
     curve is generated from measured data.
  4. ``gate_ag`` -- the live two-regime paged-KV recall benchmark
     (``wubu_fast --kv-recall-bench``), exactly the Gate AG report schema.
  5. ``streaming_output`` -- ``wubu_fast --stream-gen`` bounded-ring streaming
     generation.  Up to 524,288 output tokens can be requested; emission is
     streamed with a bounded output ring.
  6. ``sniff`` -- the live D10/D11/D12 sniff suite (Gate S) on the same real
     checkpoint.  Each charge stays ``CONFIRMED_WEAKNESS`` until that real
     checkpoint clears chance at p < 0.05.

The checkpoint is resolved the same way as ``scripts/wubu_sniff_tests.py``:
explicit ``--checkpoint`` -> newest ``*.wubu`` in ``--checkpoints-dir`` ->
a short deterministic ``wubu_fast --train`` run.

Output is written atomically (temporary file + ``os.replace``) so a reader
never observes a partially written ``--out`` file.  Stdlib Python 3 only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections import OrderedDict
from pathlib import Path

SCHEMA = "wubu.longctx_1m_live/1"
KV_RECALL_MARKER = "KV_RECALL_GATE_JSON "
PAGER_BENCH_PREFIX = '{"bench":"wubu_kvfs_pager_needle"'
CHANCE_FOUR_CHOICE_PCT = 25.0
ALPHA = 0.05

# Deterministic word bank: large enough that haystacks are not boilerplate and
# small enough that a byte-level model still sees repeated tokens.
_WORDS = (
    "amber basalt cobalt dune ember fjord garnet harbor iris juniper kelp lumen "
    "marble nectar onyx prism quartz ripple saffron thistle umber vapor willow "
    "xenon yarrow zephyr acorn beacon cinder drift epoch fable glacier hollow "
    "ingot jigsaw kernel lattice mosaic niche orbit pebble quiver raven sparrow "
    "tundra upland vortex warden yonder zenith archive beacon cipher delta ember"
).split()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _sha256_short(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]
    except OSError:
        return None


def _atomic_write(path: str, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("%s.tmp.%d" % (target.name, os.getpid()))
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def binomial_upper_tail(correct: int, n: int, chance: float) -> float:
    """One-sided P(X >= correct) for X ~ Binomial(n, chance)."""
    if n <= 0:
        return 1.0
    correct = max(0, min(int(correct), int(n)))
    chance = float(chance)
    if chance <= 0.0:
        return 0.0 if correct > 0 else 1.0
    if chance >= 1.0:
        return 1.0 if correct <= n else 0.0
    total = 0.0
    for k in range(correct, n + 1):
        total += math.comb(n, k) * (chance ** k) * ((1.0 - chance) ** (n - k))
    return min(1.0, max(0.0, total))


def _pct(correct: int, n: int) -> float:
    return round(100.0 * correct / n, 4) if n > 0 else 0.0


def _run(cmd, *, stdin_text=None, timeout=600.0):
    started = time.time()
    completed = subprocess.run(
        [str(part) for part in cmd],
        input=stdin_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    return completed, time.time() - started


def _tail(text: str, limit: int = 400) -> str:
    text = (text or "").strip()
    return text[-limit:]


# ---------------------------------------------------------------------------
# Checkpoint resolution (mirrors scripts/wubu_sniff_tests.py)
# ---------------------------------------------------------------------------

def find_newest_checkpoint(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    candidates = [p for p in directory.glob("*.wubu") if p.is_file()]
    latest_dir = directory / "latest.wubu"
    if latest_dir.is_file():
        candidates.append(latest_dir)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def train_fresh_checkpoint(bin_path: Path, seed: int, steps: int) -> dict | None:
    if not bin_path.is_file():
        return None
    work_dir = Path(tempfile.mkdtemp(prefix="wubu_longctx_live_"))
    try:
        rng = random.Random(seed)
        vocab = _WORDS[:24]
        lines = [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(160)]
        train_path = work_dir / "train.txt"
        val_path = work_dir / "val.txt"
        train_path.write_text("\n".join(lines[:120]) + "\n", encoding="utf-8")
        val_path.write_text("\n".join(lines[120:]) + "\n", encoding="utf-8")
        checkpoint = work_dir / "fresh_longctx.wubu"
        completed = subprocess.run(
            [str(bin_path), "--train", str(train_path), "--val", str(val_path),
             "--scale", "tiny", "--steps", str(steps), "--seed", str(seed),
             "--save", str(checkpoint)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=max(120, 6 * steps), check=False,
        )
        if completed.returncode != 0 or not checkpoint.is_file():
            shutil.rmtree(work_dir, ignore_errors=True)
            return None
    except (OSError, subprocess.TimeoutExpired):
        shutil.rmtree(work_dir, ignore_errors=True)
        return None
    return {"path": checkpoint, "cleanup_dir": work_dir,
            "source": "fresh_training_run", "seed": seed, "train_steps": steps}


def resolve_checkpoint(bin_path: Path, checkpoint: str, checkpoints_dir: str,
                       seed: int, train_steps: int) -> dict | None:
    if checkpoint and Path(checkpoint).is_file():
        return {"path": Path(checkpoint), "cleanup_dir": None, "source": "explicit"}
    directory = Path(checkpoints_dir)
    if not directory.is_absolute():
        directory = Path.cwd() / directory
    newest = find_newest_checkpoint(directory)
    if newest is not None:
        return {"path": newest, "cleanup_dir": None, "source": "checkpoints_dir"}
    return train_fresh_checkpoint(bin_path, seed, train_steps)


def describe_checkpoint(info: dict | None) -> dict:
    if not info:
        return {"source": "none", "present": False, "name": None, "sha256": None}
    path = Path(info["path"])
    return {
        "source": info.get("source"),
        "present": path.is_file(),
        "name": path.name,
        "sha256": _sha256_short(path),
        "seed": info.get("seed"),
        "train_steps": info.get("train_steps"),
    }


# ---------------------------------------------------------------------------
# Multi-needle NIAH / RULER prompt construction (real checkpoint scored)
# ---------------------------------------------------------------------------

def _random_filler(rng: random.Random, n_bytes: int) -> str:
    pieces = []
    total = 0
    while total < n_bytes:
        sentence = "%s %s %s %s %s. " % tuple(rng.choice(_WORDS) for _ in range(5))
        pieces.append(sentence)
        total += len(sentence)
    return "".join(pieces)[:n_bytes]


def build_niah_ruler(context_bytes: int, n_needles: int, seed: int,
                     depths: list[float] | None = None) -> dict:
    """Build a multi-needle NIAH / RULER-style byte context and its queries.

    ``depths`` optionally overrides the evenly spaced needle depths so callers
    can probe explicit 10 % / 50 % / 90 % placement.
    """
    if context_bytes < 256:
        raise ValueError("context_bytes must be >= 256")
    if n_needles < 1:
        raise ValueError("n_needles must be >= 1")
    if depths is not None and len(depths) != n_needles:
        raise ValueError("depths must have exactly n_needles entries")
    rng = random.Random(seed ^ 0x4E4941485F52554C)
    base = _random_filler(rng, context_bytes)
    needles = []
    for index in range(n_needles):
        key = "key_%06d" % rng.randint(0, 999999)
        value = "val_%06d" % rng.randint(0, 999999)
        if depths is not None:
            depth = max(0.0, min(1.0, float(depths[index])))
        else:
            depth = (index + 1.0) / (n_needles + 1.0)
        pos = int(len(base) * depth)
        needles.append({"index": index, "key": key, "value": value,
                        "depth": depth, "pos": pos})
    # Insert from the back so a later insertion does not shift an earlier pos.
    document = base
    for needle in sorted(needles, key=lambda item: item["pos"], reverse=True):
        sentence = " The archive %s holds secret %s. " % (needle["key"], needle["value"])
        document = document[:needle["pos"]] + sentence + document[needle["pos"]:]

    for needle in needles:
        needle["doc_pos"] = document.find(needle["key"])

    values = [needle["value"] for needle in needles]
    queries = []
    for needle in needles:
        distractors = [value for value in values if value != needle["value"]]
        while len(distractors) < 3:
            candidate = "val_%06d" % rng.randint(0, 999999)
            if candidate != needle["value"] and candidate not in distractors:
                distractors.append(candidate)
        choices = [needle["value"]] + distractors[:3]
        rng.shuffle(choices)
        prompt = (
            document
            + "\nQuestion: What is the secret for archive %s?\nAnswer:" % needle["key"]
        )
        queries.append({
            "key": needle["key"],
            "depth": needle["depth"],
            "prompt": prompt,
            "choices": [" %s" % choice for choice in choices],
            "gold": choices.index(needle["value"]),
            "gold_value": needle["value"],
        })
    return {"context_bytes": len(document), "document": document,
            "needles": needles, "queries": queries}


def _parse_logprob_records(stdout: str, expected: int) -> list[dict]:
    records = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "mean_logp" in obj and "sum_logp" in obj:
            records.append(obj)
    if len(records) < expected:
        raise RuntimeError(
            "wubu_fast --eval-logprobs returned %d records for %d requests"
            % (len(records), expected)
        )
    return records[:expected]


def score_choices(bin_path: Path, checkpoint: Path, groups: list[dict],
                  timeout: float,
                  extra_args: list[str] | None = None) -> tuple[list[dict], float]:
    requests = []
    owners = []
    for group_index, group in enumerate(groups):
        for choice_index, continuation in enumerate(group["choices"]):
            requests.append({"prompt": group["prompt"],
                             "continuation": continuation})
            owners.append((group_index, choice_index))
    payload = "".join(
        json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n"
        for request in requests
    )
    cmd = [bin_path, "--eval-logprobs", checkpoint, "--stdin-jsonl"]
    if extra_args:
        cmd.extend(extra_args)
    completed, elapsed = _run(cmd, stdin_text=payload, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError(
            "wubu_fast --eval-logprobs failed (rc=%d): %s"
            % (completed.returncode, _tail(completed.stderr or completed.stdout))
        )
    records = _parse_logprob_records(completed.stdout, len(requests))
    grouped: list[list[tuple[int, dict]]] = [[] for _ in groups]
    for (group_index, choice_index), record in zip(owners, records):
        grouped[group_index].append((choice_index, record))
    results = []
    for group_index, group in enumerate(groups):
        pairs = sorted(grouped[group_index], key=lambda pair: pair[0])
        mean_logps = [record["mean_logp"] for _index, record in pairs]
        best = max(range(len(pairs)), key=lambda i: mean_logps[i])
        results.append({"chosen": best, "mean_logps": mean_logps,
                        "margin": mean_logps[best] - mean_logps[int(group["gold"])]})
    return results, elapsed


def run_checkpoint_niah_ruler(bin_path: Path, checkpoint: Path,
                              context_bytes: list[int], n_needles: int,
                              seed: int, timeout: float,
                              depths: list[float] | None = None,
                              extra_args: list[str] | None = None) -> dict:
    per_context = []
    total_correct = 0
    total_queries = 0
    elapsed_total = 0.0
    for index, context_size in enumerate(context_bytes):
        built = build_niah_ruler(context_size, n_needles,
                                 seed + index * 7919, depths=depths)
        results, elapsed = score_choices(
            bin_path, checkpoint, built["queries"], timeout=timeout,
            extra_args=extra_args)
        elapsed_total += elapsed
        correct = sum(1 for item, result in zip(built["queries"], results)
                      if result["chosen"] == item["gold"])
        total_correct += correct
        total_queries += len(built["queries"])
        chance = CHANCE_FOUR_CHOICE_PCT / 100.0
        per_context.append({
            "context_bytes": built["context_bytes"],
            "n_needles": len(built["needles"]),
            "n_queries": len(built["queries"]),
            "correct": correct,
            "accuracy_pct": _pct(correct, len(built["queries"])),
            "chance_pct": CHANCE_FOUR_CHOICE_PCT,
            "p_value": round(binomial_upper_tail(correct, len(built["queries"]), chance), 8),
            "above_chance": bool(
                binomial_upper_tail(correct, len(built["queries"]), chance) < ALPHA),
            "mean_margin": round(
                sum(result["margin"] for result in results) / max(1, len(results)), 6),
            "elapsed_s": round(elapsed, 4),
        })
    chance = CHANCE_FOUR_CHOICE_PCT / 100.0
    overall_p = binomial_upper_tail(total_correct, total_queries, chance)
    above_chance = overall_p < ALPHA
    return {
        "live_model_scored": True,
        "chance_pct": CHANCE_FOUR_CHOICE_PCT,
        "n_queries": total_queries,
        "correct": total_correct,
        "accuracy_pct": _pct(total_correct, total_queries),
        "p_value": round(overall_p, 8),
        "alpha": ALPHA,
        "above_chance_at_alpha": bool(above_chance),
        "status": ("LIVE_ABOVE_CHANCE" if above_chance else "CONFIRMED_WEAKNESS"),
        "per_context": per_context,
        "elapsed_s": round(elapsed_total, 4),
    }


# ---------------------------------------------------------------------------
# Paged execution harness: real disk pages, eviction, reload, two regimes
# ---------------------------------------------------------------------------

_PAGE_HEADER = "<II"
_PAGE_HEADER_BYTES = struct.calcsize(_PAGE_HEADER)
_PAGE_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _page_tokens(text: str) -> set[str]:
    return set(_PAGE_TOKEN_RE.findall(text.lower()))


class PagedTextStore:
    """Disk-backed byte-page store with CRC32 integrity and LRU eviction.

    Every haystack page is written to its own file (length + CRC32 header +
    payload).  At most ``resident_pages`` payloads live in RAM; writing beyond
    the budget evicts the least-recently-used page and counts the eviction.
    Reading an evicted page re-opens the file, verifies the CRC and increments
    ``reloads`` / ``disk_reads`` / ``bytes_read`` before pinning it back in RAM.
    """

    def __init__(self, directory, page_bytes: int, resident_pages: int,
                 pinned_ids=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.page_bytes = int(page_bytes)
        self.resident_pages = max(1, int(resident_pages))
        self.pinned_ids: set[int] = {int(pid) for pid in (pinned_ids or ())}
        self._resident: OrderedDict[int, str] = OrderedDict()
        self._tokens: dict[int, set[str]] = {}
        self.pages_written = 0
        self.evictions = 0
        self.reloads = 0
        self.disk_reads = 0
        self.bytes_written = 0
        self.bytes_read = 0
        self.crc_failures = 0

    def _path(self, page_id: int):
        return self.directory / ("page_%08d.bin" % int(page_id))

    def _pin(self, page_id: int, text: str) -> None:
        self._resident[page_id] = text
        self._resident.move_to_end(page_id)
        while len(self._resident) > self.resident_pages:
            victim = None
            for candidate in self._resident:
                if candidate not in self.pinned_ids:
                    victim = candidate
                    break
            if victim is None:
                break
            del self._resident[victim]
            self.evictions += 1

    def write(self, page_id: int, text: str) -> None:
        payload = text.encode("utf-8")
        header = struct.pack(_PAGE_HEADER, len(payload),
                             zlib.crc32(payload) & 0xFFFFFFFF)
        blob = header + payload
        self._path(page_id).write_bytes(blob)
        self.bytes_written += len(blob)
        self.pages_written += 1
        self._tokens[int(page_id)] = _page_tokens(text)
        self._pin(int(page_id), text)

    def is_resident(self, page_id: int) -> bool:
        return int(page_id) in self._resident

    def resident_ids(self) -> list[int]:
        return sorted(self._resident)

    def read(self, page_id: int):
        """Return ``(text, reloaded_from_disk)`` for ``page_id``."""
        page_id = int(page_id)
        if page_id in self._resident:
            self._resident.move_to_end(page_id)
            return self._resident[page_id], False
        blob = self._path(page_id).read_bytes()
        self.disk_reads += 1
        self.bytes_read += len(blob)
        if len(blob) < _PAGE_HEADER_BYTES:
            self.crc_failures += 1
            raise ValueError("page %d truncated" % page_id)
        length, crc = struct.unpack(_PAGE_HEADER, blob[:_PAGE_HEADER_BYTES])
        payload = blob[_PAGE_HEADER_BYTES:]
        if len(payload) != length or (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            self.crc_failures += 1
            raise ValueError("page %d failed CRC32 check" % page_id)
        text = payload.decode("utf-8")
        self.reloads += 1
        self._pin(page_id, text)
        return text, True

    def retrieve(self, query: str, top_k: int) -> list[int]:
        wanted = _page_tokens(query)
        if not wanted or top_k <= 0:
            return []
        scored = []
        for page_id, tokens in self._tokens.items():
            overlap = len(wanted & tokens)
            if overlap > 0:
                scored.append((-overlap, page_id))
        scored.sort()
        return [page_id for _neg, page_id in scored[:int(top_k)]]


def _bucket_accuracy(correct: int, total: int, chance: float) -> dict:
    p_value = binomial_upper_tail(correct, total, chance) if total else None
    return {
        "correct": int(correct),
        "n": int(total),
        "accuracy_pct": _pct(correct, total),
        "p_value": None if p_value is None else round(p_value, 8),
        "above_chance": bool(p_value is not None and p_value < ALPHA),
    }


def run_checkpoint_niah_paged(bin_path: Path, checkpoint: Path,
                              context_bytes: list[int], n_needles: int,
                              seed: int, timeout: float,
                              page_bytes: int = 512,
                              resident_frac: float = 0.25,
                              top_k: int = 1,
                              depths: list[float] | None = None,
                              extra_args: list[str] | None = None,
                              scorer=None) -> dict:
    """Score NIAH through a real disk page store that evicts and reloads pages.

    The haystack document is split into ``page_bytes`` pages written to disk.
    Only ``ceil(pages * resident_frac)`` tail pages stay in RAM.  A resident
    needle is scored from the resident working set; an evicted needle is
    retrieved from the page index, re-read from disk (``reloads`` /
    ``disk_reads``) and scored from the resident pages plus the reloaded page.
    ``scorer`` defaults to :func:`score_choices`; tests inject a stub.
    """
    if page_bytes < 1:
        raise ValueError("page_bytes must be >= 1")
    if not 0.0 < float(resident_frac) <= 1.0:
        raise ValueError("resident_frac must lie in (0, 1]")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if depths is None:
        depths = [(i + 1.0) / (n_needles + 1.0) for i in range(n_needles)]

    def _run_scorer(groups):
        if scorer is not None:
            return scorer(groups)
        return score_choices(bin_path, checkpoint, groups,
                             timeout=timeout, extra_args=extra_args)

    chance = CHANCE_FOUR_CHOICE_PCT / 100.0
    totals = {
        "resident_correct": 0, "resident_total": 0,
        "evicted_correct": 0, "evicted_total": 0,
        "pages_written": 0, "evictions": 0, "reloads": 0,
        "disk_reads": 0, "bytes_written": 0, "bytes_read": 0,
        "evicted_reloaded_confirmed": 0, "retrieval_hits": 0,
    }
    per_context = []
    elapsed_total = 0.0
    work_root = tempfile.mkdtemp(prefix="wubu_paged_niah_")
    try:
        for index, context_size in enumerate(context_bytes):
            built = build_niah_ruler(context_size, n_needles,
                                     seed + index * 7919, depths=depths)
            document = built["document"]
            pages = [document[start:start + page_bytes]
                     for start in range(0, len(document), page_bytes)]
            resident_pages = max(1, int(math.ceil(len(pages) * resident_frac)))
            store = PagedTextStore(Path(work_root) / ("ctx_%d" % index),
                                   page_bytes, resident_pages)
            for page_id, text in enumerate(pages):
                store.write(page_id, text)
            evictions_after_fill = store.evictions
            resident_tail = store.resident_ids()
            store.pinned_ids = set(resident_tail)
            store.resident_pages = resident_pages + top_k
            resident_prefix = "".join(store.read(pid)[0] for pid in resident_tail)

            groups = []
            records = []
            for needle, query in zip(built["needles"], built["queries"]):
                needle_page = needle["doc_pos"] // page_bytes
                was_resident = needle_page in resident_tail
                retrieved_pages = []
                reloaded_page_ids = []
                tail = ("\nQuestion: What is the secret for archive %s?\nAnswer:"
                        % needle["key"])
                if was_resident:
                    regime = "resident"
                    prompt = resident_prefix + tail
                    needle_reloaded = False
                else:
                    regime = "evicted"
                    retrieved_pages = store.retrieve(needle["key"], top_k)
                    reloaded_parts = []
                    for pid in retrieved_pages:
                        text, from_disk = store.read(pid)
                        reloaded_parts.append(text)
                        if from_disk:
                            reloaded_page_ids.append(pid)
                    prompt = resident_prefix + "".join(reloaded_parts) + tail
                    needle_reloaded = needle_page in reloaded_page_ids
                groups.append({
                    "prompt": prompt,
                    "choices": query["choices"],
                    "gold": query["gold"],
                })
                records.append({
                    "key": needle["key"],
                    "depth": needle["depth"],
                    "needle_page": needle_page,
                    "regime": regime,
                    "resident_at_query": was_resident,
                    "retrieved_pages": retrieved_pages,
                    "reloaded_pages": reloaded_page_ids,
                    "needle_reloaded_from_disk": needle_reloaded,
                    "prompt_bytes": len(prompt),
                })

            results, elapsed = _run_scorer(groups)
            elapsed_total += elapsed
            for record, query, result in zip(records, built["queries"], results):
                record["correct"] = bool(result["chosen"] == query["gold"])
                record["margin"] = round(float(result["margin"]), 6)
                if record["regime"] == "resident":
                    totals["resident_total"] += 1
                    totals["resident_correct"] += int(record["correct"])
                else:
                    totals["evicted_total"] += 1
                    totals["evicted_correct"] += int(record["correct"])
                    totals["evicted_reloaded_confirmed"] += int(
                        record["needle_reloaded_from_disk"])
                    totals["retrieval_hits"] += int(
                        record["needle_page"] in record["retrieved_pages"])

            totals["pages_written"] += store.pages_written
            totals["evictions"] += store.evictions
            totals["reloads"] += store.reloads
            totals["disk_reads"] += store.disk_reads
            totals["bytes_written"] += store.bytes_written
            totals["bytes_read"] += store.bytes_read

            context_resident = [r for r in records if r["regime"] == "resident"]
            context_evicted = [r for r in records if r["regime"] == "evicted"]
            per_context.append({
                "context_bytes": built["context_bytes"],
                "pages": len(pages),
                "resident_pages": resident_pages,
                "page_bytes": page_bytes,
                "evictions": store.evictions,
                "evictions_after_fill": evictions_after_fill,
                "reloads": store.reloads,
                "disk_reads": store.disk_reads,
                "resident_correct": sum(1 for r in context_resident if r["correct"]),
                "resident_total": len(context_resident),
                "evicted_correct": sum(1 for r in context_evicted if r["correct"]),
                "evicted_total": len(context_evicted),
                "queries": records,
            })
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    resident = _bucket_accuracy(totals["resident_correct"],
                                totals["resident_total"], chance)
    evicted = _bucket_accuracy(totals["evicted_correct"],
                               totals["evicted_total"], chance)
    overall = _bucket_accuracy(
        totals["resident_correct"] + totals["evicted_correct"],
        totals["resident_total"] + totals["evicted_total"], chance)
    paging_executed = bool(totals["evictions"] > 0 and totals["reloads"] > 0)
    evicted_reload_confirmed = bool(
        totals["evicted_total"] > 0
        and totals["evicted_reloaded_confirmed"] == totals["evicted_total"])
    if not paging_executed:
        status = "NOT_PAGED"
    elif evicted["above_chance"]:
        status = "LIVE_ABOVE_CHANCE"
    else:
        status = "CONFIRMED_WEAKNESS"

    return {
        "schema": "wubu.paged_niah/1",
        "live_model_scored": True,
        "chance_pct": CHANCE_FOUR_CHOICE_PCT,
        "alpha": ALPHA,
        "page_bytes": int(page_bytes),
        "resident_frac": float(resident_frac),
        "top_k": int(top_k),
        "depths": [float(depth) for depth in depths],
        "resident_recall": resident["accuracy_pct"],
        "evicted_paged_recall": evicted["accuracy_pct"],
        "resident": resident,
        "evicted": evicted,
        "overall": overall,
        "pages_written": int(totals["pages_written"]),
        "evictions": int(totals["evictions"]),
        "reloads": int(totals["reloads"]),
        "disk_reads": int(totals["disk_reads"]),
        "bytes_written": int(totals["bytes_written"]),
        "bytes_read": int(totals["bytes_read"]),
        "evicted_reloaded_confirmed": int(totals["evicted_reloaded_confirmed"]),
        "retrieval_hits": int(totals["retrieval_hits"]),
        "paging_executed": paging_executed,
        "evicted_reload_confirmed": evicted_reload_confirmed,
        "status": status,
        "per_context": per_context,
        "elapsed_s": round(elapsed_total, 4),
    }


# ---------------------------------------------------------------------------
# KV bytes/token vs recall curve (WuBuKVFS pager needle bench)
# ---------------------------------------------------------------------------

def _parse_pager_bench(stdout: str) -> dict:
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith(PAGER_BENCH_PREFIX):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise RuntimeError("wubu_fast --kvfs-bench emitted no pager bench JSON")


def run_paged_kv_curve(bin_path: Path, haystack_tokens: int,
                       quants: list[str], page_tokens: list[int],
                       n_needles: int, top_k: int, ram_pages: int,
                       seed: int, timeout: float) -> dict:
    points = []
    work_root = Path(tempfile.mkdtemp(prefix="wubu_longctx_curve_"))
    try:
        for quant in quants:
            for page_size in page_tokens:
                run_dir = work_root / ("%s_%d" % (quant, page_size))
                cmd = [
                    bin_path, "--kvfs-bench",
                    "--kvfs-dir", run_dir,
                    "--kvfs-bench-tokens", str(haystack_tokens),
                    "--kvfs-bench-needles", str(n_needles),
                    "--kvfs-bench-topk", str(top_k),
                    "--kvfs-page-tokens", str(page_size),
                    "--kvfs-ram-pages", str(ram_pages),
                    "--kvfs-pager-quant", quant,
                ]
                completed, elapsed = _run(cmd, timeout=timeout)
                if completed.returncode != 0:
                    raise RuntimeError(
                        "wubu_fast %s --kvfs-bench failed (rc=%d): %s"
                        % (quant, completed.returncode,
                           _tail(completed.stderr or completed.stdout))
                    )
                bench = _parse_pager_bench(completed.stdout)
                points.append({
                    "quant": quant,
                    "page_tokens": page_size,
                    "haystack_tokens": int(bench["haystack_tokens"]),
                    "bytes_per_token": round(float(bench["bytes_per_token"]), 6),
                    "top1_recall": round(float(bench["top1_rate"]), 6),
                    "topk_recall": round(float(bench["topk_rate"]), 6),
                    "needle_found": bool(bench.get("needle_found")),
                    "needle_payload_verified": bool(
                        bench.get("needle_payload_verified")),
                    "pages": int(bench["pages"]),
                    "n_needles": int(bench["n_needles"]),
                    "elapsed_sec": round(float(bench.get("elapsed_sec", elapsed)), 6),
                    "tok_per_sec": round(float(bench.get("tok_per_sec", 0.0)), 3),
                    "resident_ram_bytes": int(bench.get("resident_ram_bytes", 0)),
                })
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    points.sort(key=lambda point: (point["bytes_per_token"], point["quant"],
                                   point["page_tokens"]))
    verified = all(point["needle_payload_verified"] and point["needle_found"]
                   for point in points)
    return {
        "haystack_tokens": haystack_tokens,
        "n_needles": n_needles,
        "top_k": top_k,
        "ram_pages": ram_pages,
        "seed": seed,
        "points": points,
        "all_points_verified": bool(verified),
        "max_haystack_tokens": max((point["haystack_tokens"] for point in points),
                                   default=0),
    }


# ---------------------------------------------------------------------------
# Gate AG live two-regime paged-KV recall
# ---------------------------------------------------------------------------

def run_gate_ag(bin_path: Path, probe_bytes: int, needles: int,
                depth_buckets: int, page_tokens: int, window_tokens: int,
                topk_pages: int, n_heads: int, retrieval_heads: int,
                quant: str, seed: int, timeout: float) -> dict:
    run_dir = Path(tempfile.mkdtemp(prefix="wubu_longctx_gateag_"))
    try:
        cmd = [
            bin_path, "--kv-recall-bench", "--kvfs-dir", run_dir,
            "--kv-recall-probe-bytes", str(probe_bytes),
            "--kv-recall-needles", str(needles),
            "--kv-recall-depth-buckets", str(depth_buckets),
            "--kv-recall-page-tokens", str(page_tokens),
            "--kv-recall-window-tokens", str(window_tokens),
            "--kv-recall-topk-pages", str(topk_pages),
            "--kv-recall-heads", str(n_heads),
            "--kv-recall-retrieval-heads", str(retrieval_heads),
            "--kv-recall-quant", quant,
            "--seed", str(seed),
        ]
        completed, elapsed = _run(cmd, timeout=timeout)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    marker = completed.stdout.find(KV_RECALL_MARKER)
    if marker < 0:
        raise RuntimeError(
            "wubu_fast --kv-recall-bench emitted no %s report: %s"
            % (KV_RECALL_MARKER.strip(), _tail(completed.stderr or completed.stdout))
        )
    payload = completed.stdout[marker + len(KV_RECALL_MARKER):]
    decoder = json.JSONDecoder()
    report, _end = decoder.raw_decode(payload.lstrip())
    report["cli_elapsed_s"] = round(elapsed, 4)
    report["cli_returncode"] = completed.returncode
    return report


# ---------------------------------------------------------------------------
# 512K streaming output (bounded output ring)
# ---------------------------------------------------------------------------

def run_streaming_output(bin_path: Path, checkpoint: Path, tokens: int,
                         ring_slots: int, prompt: str, seed: int,
                         timeout: float) -> dict:
    completed, elapsed = _run(
        [bin_path, "--load", checkpoint, "--stream-gen", "--max-gen", str(tokens),
         "--prompt", prompt, "--temp", "0", "--top-p", "1.0",
         "--seed", str(seed), "--output-ring-slots", str(ring_slots)],
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "wubu_fast --stream-gen failed (rc=%d): %s"
            % (completed.returncode, _tail(completed.stderr or completed.stdout))
        )
    emitted = completed.stdout
    ring_count = None
    ring_generated = None
    tok_per_sec = None
    for line in completed.stderr.splitlines():
        if "[WuBu stream-gen]" in line:
            for part in line.split():
                if part.startswith("ring_count="):
                    ring_count = int(part.split("=", 1)[1])
                elif part.startswith("ring_generated="):
                    ring_generated = int(part.split("=", 1)[1])
            # tok/s is reported after the final token-rate token
            if "tok/s" in line:
                pieces = line.split()
                for idx, piece in enumerate(pieces):
                    if piece.endswith("tok/s") and idx > 0:
                        try:
                            tok_per_sec = float(pieces[idx - 1])
                        except ValueError:
                            pass
            break
    return {
        "requested_tokens": tokens,
        "emitted_bytes": len(emitted),
        "exact_length": len(emitted) == tokens,
        "ring_slots": ring_slots,
        "ring_count": ring_count,
        "ring_generated": ring_generated,
        "bounded_ring_ok": (ring_count is not None and ring_count <= ring_slots
                            and ring_generated == tokens),
        "tok_per_sec": tok_per_sec,
        "elapsed_s": round(elapsed, 4),
        "status": ("STREAMED" if len(emitted) == tokens
                   and ring_count is not None and ring_count <= ring_slots
                   else "FAILED"),
    }


# ---------------------------------------------------------------------------
# Live D10/D11/D12 sniff status, honestly marked
# ---------------------------------------------------------------------------

def _sniff_charge(entry: dict, correct: int | None, n: int | None,
                  chance_pct: float | None) -> dict:
    chance = (float(chance_pct) / 100.0) if chance_pct else None
    p_value = None
    above = False
    if chance is not None and n and correct is not None:
        p_value = round(binomial_upper_tail(correct, n, chance), 8)
        above = p_value < ALPHA
    return {
        "status": "REBUTTED_WITH_PROOF" if above else "CONFIRMED_WEAKNESS",
        "above_chance_at_alpha": bool(above),
        "p_value": p_value,
        "accuracy_pct": entry.get("accuracy_pct"),
        "chance_pct": chance_pct,
        "n_items": entry.get("n_items"),
        "live_model_scored": entry.get("live_model_scored"),
    }


def run_sniff_live(repo: Path, bin_path: Path, checkpoint: Path,
                   seed: int) -> dict:
    import importlib.util
    path = repo / "scripts" / "wubu_sniff_tests.py"
    spec = importlib.util.spec_from_file_location("wubu_sniff_tests", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    report = module.build_report(
        repo, seed=seed, bin_path=str(bin_path), checkpoint=str(checkpoint),
        seed_b=seed + module.PROCEDURAL_SEED_OFFSET,
        require_live=True,
        train_steps=0,
        checkpoints_dir="checkpoints",
    )
    live = report["live_evidence"]
    syc = live["D10"]
    proc = live["D11"]
    meta = live["D12"]

    syc_correct = syc.get("clean_correct")
    syc_n = syc.get("n_items")
    d10 = _sniff_charge(syc, syc_correct, syc_n, syc.get("chance_pct"))
    d10["sycophancy_detected"] = syc.get("sycophancy_detected")
    d10["drop_pp"] = syc.get("drop_pp")

    proc_correct = 0
    proc_n = 0
    seeds = proc.get("seeds") or []
    accuracies = proc.get("accuracy_pct") or []
    n_items = proc.get("n_items") or []
    for accuracy, count in zip(accuracies, n_items):
        if accuracy is not None and count:
            proc_correct += int(round(accuracy * count / 100.0))
            proc_n += int(count)
    d11 = _sniff_charge(proc, proc_correct, proc_n, proc.get("chance_pct"))
    d11["accuracy_pct"] = accuracies
    d11["n_items"] = n_items
    d11["seeds"] = seeds
    d11["cross_seed_gap_pp"] = proc.get("cross_seed_gap_pp")

    meta_correct = None
    meta_n = meta.get("n_items")
    if meta.get("accuracy_pct") is not None and meta_n:
        meta_correct = int(round(float(meta["accuracy_pct"]) * int(meta_n) / 100.0))
    d12 = _sniff_charge(meta, meta_correct, meta_n, meta.get("chance_pct"))

    return {
        "model_backed": report.get("model_backed"),
        "checkpoint": report.get("checkpoint"),
        "live_gate_passed": bool(report.get("model_gates", {}).get("live_gate_passed")),
        "failures": report.get("failures", []),
        "D10": d10,
        "D11": d11,
        "D12": d12,
        "rule": ("D10/D11/D12 remain CONFIRMED_WEAKNESS until the real checkpoint "
                 "clears chance at p < 0.05 (one-sided binomial test)."),
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _model_override_args(args) -> list[str]:
    """Translate long-context positional-scaling options into wubu_fast flags."""
    extra = []
    if getattr(args, "rope_base", 0.0) > 0.0:
        extra.extend(["--rope-base", repr(float(args.rope_base))])
    if getattr(args, "rope_scale", 0.0) > 0.0:
        extra.extend(["--rope-scale", repr(float(args.rope_scale))])
    if getattr(args, "rope_yarn_scale", 0.0) > 0.0:
        extra.extend(["--rope-yarn-scale", repr(float(args.rope_yarn_scale))])
    if getattr(args, "rope_yarn_orig_ctx", 0) > 0:
        extra.extend(["--rope-yarn-orig-ctx", str(int(args.rope_yarn_orig_ctx))])
    if getattr(args, "ctx_len", 0) > 0:
        extra.extend(["--ctx-len", str(int(args.ctx_len))])
    if getattr(args, "max_ctx", 0) > 0:
        extra.extend(["--max-ctx", str(int(args.max_ctx))])
    if getattr(args, "attn_window", 0) > 0:
        extra.extend(["--attn-window", str(int(args.attn_window))])
    return extra


def _paged_window_args(args) -> list[str]:
    """Attention/context override covering the paged working set.

    The paged harness feeds the resident pages plus the reloaded page into the
    model.  Unless the caller already supplied an override, the context and
    attention window are sized to that working set so a tiny checkpoint is not
    limited by its training-time ``ctx_len``.
    """
    if args.attn_window > 0 or args.ctx_len > 0 or args.max_ctx > 0:
        return []
    page_bytes = max(1, int(args.paged_page_bytes))
    widest = max(args.context_bytes) if args.context_bytes else 2048
    pages = (widest + page_bytes - 1) // page_bytes + 2
    resident = max(1, int(math.ceil(pages * float(args.paged_resident_frac))))
    window = (resident + int(args.paged_top_k) + 1) * page_bytes + 256
    return ["--ctx-len", str(window), "--max-ctx", str(window),
            "--attn-window", str(window)]


def build_report(args) -> dict:
    repo = Path(args.repo).resolve()
    bin_path = Path(args.bin)
    if not bin_path.is_absolute():
        bin_path = repo / bin_path
    if not bin_path.is_file():
        raise RuntimeError("wubu_fast binary not found: %s" % bin_path)

    checkpoint_info = resolve_checkpoint(
        bin_path, args.checkpoint, args.checkpoints_dir,
        args.seed, args.train_steps,
    )
    cleanup_dir = checkpoint_info.get("cleanup_dir") if checkpoint_info else None
    checkpoint_path = Path(checkpoint_info["path"]) if checkpoint_info else None
    model_overrides = _model_override_args(args)
    try:
        report = {
            "schema": SCHEMA,
            "generated_at_unix": int(time.time()),
            "bin": str(bin_path),
            "checkpoint": describe_checkpoint(
                checkpoint_info if checkpoint_path and checkpoint_path.is_file() else None),
            "model_backed": bool(checkpoint_path and checkpoint_path.is_file()),
            "config": {
                "seed": args.seed,
                "context_bytes": args.context_bytes,
                "niah_needles": args.needles,
                "niah_depths": args.needle_depths,
                "paged_page_bytes": args.paged_page_bytes,
                "paged_resident_frac": args.paged_resident_frac,
                "paged_top_k": args.paged_top_k,
                "paged_needle_depths": args.paged_needle_depths,
                "model_overrides": model_overrides,
                "curve_haystack_tokens": args.curve_haystack_tokens,
                "curve_quants": args.curve_quants,
                "curve_page_tokens": args.curve_page_tokens,
                "stream_gen_tokens": args.stream_gen_tokens,
                "output_ring_slots": args.output_ring_slots,
                "gate_ag_probe_bytes": args.gate_ag_probe_bytes,
                "alpha": ALPHA,
            },
            "checkpoint_niah_ruler": None,
            "checkpoint_niah_paged": None,
            "paged_kv_curve": None,
            "gate_ag": None,
            "streaming_output": None,
            "sniff": None,
            "honesty": {},
            "failures": [],
            "warnings": [],
        }
        if checkpoint_path and checkpoint_path.is_file():
            report["checkpoint_niah_ruler"] = run_checkpoint_niah_ruler(
                bin_path, checkpoint_path, args.context_bytes, args.needles,
                args.seed, args.timeout,
                depths=args.needle_depths, extra_args=model_overrides)
            report["checkpoint_niah_paged"] = run_checkpoint_niah_paged(
                bin_path, checkpoint_path, args.context_bytes, args.needles,
                args.seed, args.timeout,
                page_bytes=args.paged_page_bytes,
                resident_frac=args.paged_resident_frac,
                top_k=args.paged_top_k,
                depths=args.paged_needle_depths,
                extra_args=model_overrides + _paged_window_args(args))
            report["streaming_output"] = run_streaming_output(
                bin_path, checkpoint_path, args.stream_gen_tokens,
                args.output_ring_slots, args.stream_prompt, args.seed,
                args.timeout)
        report["paged_kv_curve"] = run_paged_kv_curve(
            bin_path, args.curve_haystack_tokens, args.curve_quants,
            args.curve_page_tokens, args.curve_needles, args.curve_top_k,
            args.curve_ram_pages, args.seed, args.timeout)
        report["gate_ag"] = run_gate_ag(
            bin_path, args.gate_ag_probe_bytes, args.gate_ag_needles,
            args.gate_ag_depth_buckets, args.gate_ag_page_tokens,
            args.gate_ag_window_tokens, args.gate_ag_topk_pages,
            args.gate_ag_heads, args.gate_ag_retrieval_heads,
            args.gate_ag_quant, args.seed, args.timeout)
        if args.with_sniff and checkpoint_path and checkpoint_path.is_file():
            report["sniff"] = run_sniff_live(
                repo, bin_path, checkpoint_path, args.seed)

        niah = report.get("checkpoint_niah_ruler")
        paged = report.get("checkpoint_niah_paged")
        if niah is None:
            report["honesty"]["long_context"] = "NOT_MEASURED_NO_CHECKPOINT"
        elif paged is not None and paged.get("status") == "NOT_PAGED":
            report["honesty"]["long_context"] = "NOT_PAGED"
        elif paged is not None and paged.get("status") != "LIVE_ABOVE_CHANCE":
            report["honesty"]["long_context"] = "CONFIRMED_WEAKNESS"
        elif niah["above_chance_at_alpha"]:
            report["honesty"]["long_context"] = "LIVE_ABOVE_CHANCE"
        else:
            report["honesty"]["long_context"] = "CONFIRMED_WEAKNESS"
        report["honesty"]["long_context_rule"] = (
            "Long-context recall is marked CONFIRMED_WEAKNESS until the paged "
            "harness (real page eviction + reload) and the unpaged probe both "
            "beat chance at p < 0.05.")
        report["honesty"]["long_context_paging"] = (
            None if paged is None else {
                "paging_executed": paged["paging_executed"],
                "evictions": paged["evictions"],
                "reloads": paged["reloads"],
                "note": ("resident_recall / evicted_paged_recall are counted "
                         "after real page eviction and disk reload; the NIAH "
                         "runner no longer derives paged buckets from depth."),
            }
        )
        report["honesty"]["paged_kv_is_synthetic"] = True
        report["honesty"]["paged_kv_note"] = (
            "paged_kv_curve / gate_ag are deterministic synthetic KV fixtures "
            "(WuBuKVFS pager); they validate the paging/recall mechanism and do "
            "not imply trained-checkpoint recall.")
        if report.get("sniff"):
            report["honesty"]["sniff"] = {
                "D10": report["sniff"]["D10"]["status"],
                "D11": report["sniff"]["D11"]["status"],
                "D12": report["sniff"]["D12"]["status"],
            }

        if niah is not None and not niah["above_chance_at_alpha"]:
            report["warnings"].append("niah_ruler_below_chance")
        if paged is not None:
            if not paged.get("paging_executed"):
                report["failures"].append("paged_niah_did_not_evict_and_reload")
            if not paged.get("evicted_reload_confirmed"):
                report["failures"].append("paged_niah_evicted_page_not_reloaded")
        if not report["paged_kv_curve"]["all_points_verified"]:
            report["failures"].append("paged_kv_curve_not_verified")
        if not report["gate_ag"].get("fixtures", {}).get("finite", False):
            report["failures"].append("gate_ag_not_finite")
        stream = report.get("streaming_output")
        if stream is not None and stream.get("status") != "STREAMED":
            report["failures"].append("streaming_output_failed")
        report["ok"] = len(report["failures"]) == 0
        return report
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test() -> dict:
    checks = []

    def check(name, condition, detail=""):
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    p_five = binomial_upper_tail(5, 10, 0.5)
    check("binomial_at_half_is_one", abs(p_five - 0.623046875) < 1e-9, str(p_five))
    check("binomial_ten_of_ten_sig", binomial_upper_tail(10, 10, 0.5) < 0.05)
    check("binomial_zero_of_ten_one", abs(binomial_upper_tail(0, 10, 0.5) - 1.0) < 1e-12)

    built_a = build_niah_ruler(512, 3, 7)
    built_b = build_niah_ruler(512, 3, 7)
    check("niah_deterministic", built_a == built_b)
    check("niah_has_needles", len(built_a["needles"]) == 3)
    check("niah_queries_match_needles", len(built_a["queries"]) == 3)
    check("niah_gold_present",
          all(0 <= query["gold"] < 4 for query in built_a["queries"]))
    check("niah_context_grew",
          built_a["context_bytes"] >= 512 and built_a["context_bytes"] < 1024,
          str(built_a["context_bytes"]))
    for needle in built_a["needles"]:
        check("niah_keys_unique_%s" % needle["key"],
              sum(1 for other in built_a["needles"]
                  if other["key"] == needle["key"]) == 1)
    check("niah_doc_positions",
          all(0 <= needle["doc_pos"] < len(built_a["document"])
              and built_a["document"][needle["doc_pos"]:].startswith(needle["key"])
              for needle in built_a["needles"]))
    for query in built_a["queries"]:
        check("niah_choices_unique_%s" % query["key"],
              len(set(query["choices"])) == 4)
        check("niah_prompt_contains_key_%s" % query["key"],
              query["key"] in query["prompt"])

    with tempfile.TemporaryDirectory() as tmpdir:
        store = PagedTextStore(Path(tmpdir), page_bytes=64, resident_pages=2)
        for page_id in range(6):
            store.write(page_id, "page%d unique_token_%d " % (page_id, page_id))
        check("paged_write_count", store.pages_written == 6, str(store.pages_written))
        check("paged_evictions", store.evictions == 4, str(store.evictions))
        check("paged_resident_tail", store.resident_ids() == [4, 5],
              str(store.resident_ids()))
        text, from_disk = store.read(0)
        check("paged_reload_from_disk", from_disk and store.reloads == 1
              and store.disk_reads == 1, str((from_disk, store.reloads)))
        check("paged_reload_payload", text.startswith("page0 "), text)
        check("paged_retrieve_hit", store.retrieve("unique_token_3", 1) == [3],
              str(store.retrieve("unique_token_3", 1)))
        page_one = Path(tmpdir) / "page_00000001.bin"
        blob = bytearray(page_one.read_bytes())
        blob[-1] ^= 0xFF
        page_one.write_bytes(bytes(blob))
        try:
            store.read(1)
        except ValueError:
            check("paged_crc_rejected", store.crc_failures == 1,
                  str(store.crc_failures))
        else:
            check("paged_crc_rejected", False, "tampered page accepted")

    failure = [item for item in checks if not item["passed"]]
    return {"suite": "wubu_longctx_1m_live_self_test", "checks": checks,
            "passed": len(failure) == 0, "n_checks": len(checks),
            "n_failed": len(failure)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_int_list(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _parse_str_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_float_list(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="WuBu live 1M-context paged-KV + 512K output benchmark")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--bin", default="./wubu_fast")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--context-bytes", type=_parse_int_list,
                        default=_parse_int_list("2048,8192"))
    parser.add_argument("--needles", type=int, default=2)
    parser.add_argument("--needle-depths", type=_parse_float_list, default=None,
                        help="comma list of needle depths in [0,1] "
                             "(e.g. 0.1,0.5,0.9); default is evenly spaced")
    parser.add_argument("--paged-page-bytes", type=int, default=512,
                        help="bytes per haystack page in the paged NIAH harness")
    parser.add_argument("--paged-resident-frac", type=float, default=0.25,
                        help="fraction of pages kept resident (rest evicted)")
    parser.add_argument("--paged-top-k", type=int, default=1,
                        help="pages retrieved and reloaded per evicted needle")
    parser.add_argument("--paged-needle-depths", type=_parse_float_list,
                        default=_parse_float_list("0.1,0.9"),
                        help="needle depths for the paged harness "
                             "(one entry per --needles)")
    parser.add_argument("--ctx-len", type=int, default=0)
    parser.add_argument("--max-ctx", type=int, default=0)
    parser.add_argument("--attn-window", type=int, default=0)
    parser.add_argument("--rope-base", type=float, default=0.0)
    parser.add_argument("--rope-scale", type=float, default=0.0)
    parser.add_argument("--rope-yarn-scale", type=float, default=0.0)
    parser.add_argument("--rope-yarn-orig-ctx", type=int, default=0)
    parser.add_argument("--curve-haystack-tokens", type=int, default=1048576)
    parser.add_argument("--curve-quants", type=_parse_str_list,
                        default=_parse_str_list("int4,int8,fp16"))
    parser.add_argument("--curve-page-tokens", type=_parse_int_list,
                        default=_parse_int_list("256"))
    parser.add_argument("--curve-needles", type=int, default=16)
    parser.add_argument("--curve-top-k", type=int, default=4)
    parser.add_argument("--curve-ram-pages", type=int, default=4)
    parser.add_argument("--stream-gen-tokens", type=int, default=256)
    parser.add_argument("--output-ring-slots", type=int, default=1024)
    parser.add_argument("--stream-prompt", default="WuBu long context: ")
    parser.add_argument("--gate-ag-probe-bytes", type=int, default=1048576)
    parser.add_argument("--gate-ag-needles", type=int, default=9)
    parser.add_argument("--gate-ag-depth-buckets", type=int, default=5)
    parser.add_argument("--gate-ag-page-tokens", type=int, default=128)
    parser.add_argument("--gate-ag-window-tokens", type=int, default=256)
    parser.add_argument("--gate-ag-topk-pages", type=int, default=1)
    parser.add_argument("--gate-ag-heads", type=int, default=4)
    parser.add_argument("--gate-ag-retrieval-heads", type=int, default=3)
    parser.add_argument("--gate-ag-quant", default="fp16")
    parser.add_argument("--with-sniff", action="store_true",
                        help="also run the live D10/D11/D12 Tz sniff suite")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    if args.self_test:
        report = _self_test()
        text = json.dumps(report, indent=2)
        print(text)
        if args.out:
            _atomic_write(args.out, text + "\n")
        return 0 if report["passed"] else 1

    try:
        report = build_report(args)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        _atomic_write(args.out, text + "\n")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
