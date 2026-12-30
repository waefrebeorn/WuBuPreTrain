#!/usr/bin/env python3
"""WuBu Arm-1 phased data curriculum pilot (docs/TRAINING_DIVERSIFICATION_DESIGN.md).

This driver implements the Arm-1 pilot without touching the model or training
core: it builds deterministic local domain corpora, scores documents by the
three difficulty signals named in the design (compression ratio, MTLD, Flesch
Reading Ease), materialises phased/interleaved/warmup/anneal stage corpora, and
drives the existing ``./wubu_fast`` train/eval CLI.  Every arm shares the same
seed, stage step counts, batch size, context length and token budget.

Research basis is the design document and its locally available references:
  * docs/TRAINING_DIVERSIFICATION_DESIGN.md (Arm 1, cross-cutting gate rules)
  * research/LEGION_OF_PAPERS.md
  * research/PHASE7_KEVIN_BACON_LILY_PAD.md
The design cites the primary papers; this pilot does not re-fetch or invent
online results.

Outputs a JSON report (per-domain BPC/PPL table, steps-to-baseline-BPC, and
difficulty-signal ablation) plus a Markdown summary when requested.  Exit code
is non-zero if the gate's completeness/matching invariants fail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

SCHEMA = "wubu.arm1.curriculum_pilot/1"
DOMAINS = ("general", "structured", "code", "reasoning", "agent")
SIGNALS = ("compression_ratio", "mtld", "flesch")
SIGNAL_LABELS = {
    "compression_ratio": "compression ratio",
    "mtld": "MTLD lexical diversity",
    "flesch": "Flesch Reading Ease",
}

# Stage fractions and domain mix.  All values are exposed as CLI knobs or
# derived from the config below; nothing is hidden in the measurement body.
DEFAULT_STAGES = (
    {"name": "warmup", "frac": 0.10, "mix": {"general": 0.60, "structured": 0.40}, "easy_only": True},
    {"name": "general_foundation", "frac": 0.15, "mix": {"general": 1.00}},
    {"name": "general_structured_blend", "frac": 0.10, "mix": {"general": 0.67, "structured": 0.33}},
    {"name": "structured_mix", "frac": 0.10, "mix": {"structured": 0.70, "general": 0.30}},
    {"name": "structured_reasoning_blend", "frac": 0.10, "mix": {"structured": 0.50, "code": 0.30, "reasoning": 0.20}},
    {"name": "reasoning_code_agent", "frac": 0.25, "mix": {"code": 0.40, "reasoning": 0.35, "agent": 0.25}},
    {"name": "anneal_high_quality_math_code", "frac": 0.20, "mix": {"code": 0.60, "reasoning": 0.40}, "anneal": True},
)

BASELINE_MIX = {"general": 0.20, "structured": 0.20, "code": 0.25, "reasoning": 0.20, "agent": 0.15}

_DOMAIN_PATTERNS = {
    "general": ("README.md", "WUBU_SPEC.md", "AGENTS.md", "BENCHMARKS.md", "MODEL_CARD.md", "GAPS_FIXED.md", "docs/*.md"),
    "structured": ("include/*.h",),
    "code": ("src/*.c",),
    "reasoning": ("tests/*.c",),
    "agent": ("scripts/*.py",),
}

_EXCLUDED_NAMES = ("wubu_arm1_curriculum_pilot.py", "test_arm1_curriculum_pilot.py",
                    "ARM1_CURRICULUM_PILOT.md")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUY]+")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def strict_loads(text: str):
    return json.loads(text, parse_constant=_reject_constant)


# --------------------------------------------------------------------------
# Domain discovery, deterministic train/validation split, document chunking
# --------------------------------------------------------------------------

def discover_domain_files(root: Path, domain: str) -> list[Path]:
    files: set[Path] = set()
    for pattern in _DOMAIN_PATTERNS[domain]:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            if path.name in _EXCLUDED_NAMES:
                continue
            files.add(path)
    return sorted(files)


def split_files(files: list[Path], val_fraction: float) -> tuple[list[Path], list[Path]]:
    if not files:
        return [], []
    files = sorted(files)
    if val_fraction <= 0.0:
        return files, []
    every = max(2, int(round(1.0 / val_fraction)))
    val = [p for i, p in enumerate(files) if i % every == 0]
    train = [p for i, p in enumerate(files) if i % every != 0]
    if not val:
        val = [files[0]]
        train = files[1:]
    if not train:
        train = files
    return train, val


def read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_bytes: int) -> list[str]:
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for line in lines:
        if len(line) > chunk_bytes:
            if buf:
                chunks.append("".join(buf))
                buf, size = [], 0
            for start in range(0, len(line), chunk_bytes):
                piece = line[start:start + chunk_bytes]
                if piece.strip():
                    chunks.append(piece)
            continue
        buf.append(line)
        size += len(line)
        if size >= chunk_bytes:
            chunks.append("".join(buf))
            buf, size = [], 0
    if buf:
        chunks.append("".join(buf))
    return [c for c in chunks if len(c.strip()) >= 32]


def collect_domain_docs(root: Path, domains: tuple[str, ...], chunk_bytes: int,
                        val_fraction: float, train_budget: int, val_budget: int):
    train_docs: list[dict] = []
    val_docs: list[dict] = []
    split_manifest: dict[str, dict[str, list[str]]] = {}
    for domain in domains:
        files = discover_domain_files(root, domain)
        train_files, val_files = split_files(files, val_fraction)
        split_manifest[domain] = {
            "train": [str(p.relative_to(root)) for p in train_files],
            "val": [str(p.relative_to(root)) for p in val_files],
        }
        for path in train_files:
            for idx, chunk in enumerate(chunk_text(read_text(path), chunk_bytes)):
                train_docs.append({
                    "domain": domain,
                    "source": str(path.relative_to(root)),
                    "chunk": idx,
                    "text": chunk,
                })
        # Per-domain byte caps are enforced by _cap_docs below.
        for path in val_files:
            for idx, chunk in enumerate(chunk_text(read_text(path), chunk_bytes)):
                val_docs.append({
                    "domain": domain,
                    "source": str(path.relative_to(root)),
                    "chunk": idx,
                    "text": chunk,
                })
    # enforce per-domain byte budgets deterministically
    train_docs = _cap_docs(train_docs, train_budget)
    val_docs = _cap_docs(val_docs, val_budget)
    return train_docs, val_docs, split_manifest


def _cap_docs(docs: list[dict], budget: int) -> list[dict]:
    by_domain: dict[str, list[dict]] = {}
    for doc in docs:
        by_domain.setdefault(doc["domain"], []).append(doc)
    capped: list[dict] = []
    per_domain = budget // max(1, len(by_domain))
    for domain in sorted(by_domain):
        used = 0
        for doc in by_domain[domain]:
            size = len(doc["text"].encode("utf-8"))
            if used >= per_domain:
                break
            capped.append(doc)
            used += size
    return capped


# --------------------------------------------------------------------------
# Difficulty signals: compression ratio, MTLD, Flesch Reading Ease
# --------------------------------------------------------------------------

def compression_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    return len(zlib.compress(raw, 6)) / float(len(raw))


def _mtld_direction(tokens: list[str], factor: int, threshold: float) -> float:
    if not tokens:
        return 0.0
    if len(tokens) < factor:
        types = len(set(tokens))
        return float(types) / float(len(tokens))
    factors = 0
    types: set[str] = set()
    count = 0
    for tok in tokens:
        count += 1
        types.add(tok)
        ttr = len(types) / float(count)
        if ttr <= threshold and count >= factor:
            factors += 1
            types = set()
            count = 0
    if count > 0:
        ttr = len(types) / float(count)
        if ttr < 1.0:
            factors += (1.0 - ttr) / (1.0 - threshold)
    return float(len(tokens)) / max(1e-9, factors)


def mtld(text: str, factor: int = 50, threshold: float = 0.72) -> float:
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return 0.0
    forward = _mtld_direction(tokens, factor, threshold)
    backward = _mtld_direction(list(reversed(tokens)), factor, threshold)
    return 0.5 * (forward + backward)


def _syllables(word: str) -> int:
    word = word.lower()
    groups = _VOWEL_GROUP_RE.findall(word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def flesch_reading_ease(text: str) -> float:
    words = _WORD_RE.findall(text)
    if not words:
        return 0.0
    sentences = max(1, len(_SENT_SPLIT_RE.findall(text)) + text.count("\n"))
    syllables = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / float(sentences)) - 84.6 * (syllables / float(len(words)))


def score_docs(docs: list[dict]) -> None:
    for doc in docs:
        text = doc["text"]
        doc["signals"] = {
            "compression_ratio": compression_ratio(text),
            "mtld": mtld(text),
            "flesch": flesch_reading_ease(text),
            "bytes": len(text.encode("utf-8")),
        }


def rank_signal(docs: list[dict], signal: str) -> list[float]:
    """Return difficulty rank in [0,1] per doc; 1 = hardest for the signal."""
    scores = [float(d["signals"][signal]) for d in docs]
    if not scores:
        return []
    order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    ranks = [0.0] * len(scores)
    for pos, idx in enumerate(order):
        ranks[idx] = pos / float(max(1, len(scores) - 1))
    # Flesch: higher reading ease = easier, so invert.
    if signal == "flesch":
        ranks = [1.0 - r for r in ranks]
    return ranks


# --------------------------------------------------------------------------
# Stage corpus construction
# --------------------------------------------------------------------------

def allocate_steps(stages: tuple[dict, ...], total_steps: int) -> list[int]:
    raw = [s["frac"] * total_steps for s in stages]
    floors = [max(1, int(math.floor(x))) for x in raw]
    diff = total_steps - sum(floors)
    if diff > 0:
        remainders = sorted(range(len(stages)), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
        for i in range(diff):
            floors[remainders[i % len(remainders)]] += 1
    elif diff < 0:
        order = sorted(range(len(stages)), key=lambda i: floors[i], reverse=True)
        for i in range(-diff):
            floors[order[i % len(order)]] -= 1
    return floors


def _pick_docs(docs: list[dict], ranks: list[float], stage_progress: float,
               mode: str, easy_only: bool, window: float) -> list[dict]:
    if not docs:
        return []
    if easy_only:
        limit = 0.5
        chosen = [d for d, r in zip(docs, ranks) if r <= limit]
        return chosen or docs
    if mode == "interleaved":
        return list(docs)
    center = stage_progress
    lo = max(0.0, center - window / 2.0)
    hi = min(1.0, center + window / 2.0)
    chosen = [d for d, r in zip(docs, ranks) if lo <= r <= hi]
    return chosen or docs


def build_stage_corpus(docs_by_domain: dict[str, list[dict]],
                       ranks_by_domain: dict[str, dict[str, list[float]]],
                       signal: str, stage: dict, step_index: int, n_stages: int,
                       mode: str, target_bytes: int, rng_seed: int,
                       difficulty_window: float, anneal_upsample: int) -> bytes:
    import random
    rng = random.Random(rng_seed)
    progress = (step_index + 0.5) / float(n_stages)
    weights = stage["mix"]
    total_weight = sum(weights.values()) or 1.0
    pieces: list[bytes] = []
    for domain, weight in weights.items():
        docs = docs_by_domain.get(domain, [])
        if not docs:
            continue
        ranks = ranks_by_domain[signal][domain]
        candidates = _pick_docs(docs, ranks, progress, mode, bool(stage.get("easy_only")), difficulty_window)
        if not candidates:
            continue
        target = max(256, int(target_bytes * (weight / total_weight)))
        used = 0
        # deterministic shuffled cycle over candidates to avoid one chunk dominating
        rng.shuffle(candidates)
        idx = 0
        while used < target:
            doc = candidates[idx % len(candidates)]
            idx += 1
            text = doc["text"].encode("utf-8") + b"\n"
            repeats = max(1, anneal_upsample) if stage.get("anneal") else 1
            for _ in range(repeats):
                pieces.append(text)
                used += len(text)
                if used >= target:
                    break
    return b"".join(pieces)


def build_baseline_corpus(docs_by_domain: dict[str, list[dict]], target_bytes: int,
                          rng_seed: int) -> bytes:
    import random
    rng = random.Random(rng_seed)
    total_weight = sum(BASELINE_MIX.values()) or 1.0
    pieces: list[bytes] = []
    for domain, weight in BASELINE_MIX.items():
        docs = list(docs_by_domain.get(domain, []))
        if not docs:
            continue
        rng.shuffle(docs)
        target = max(256, int(target_bytes * (weight / total_weight)))
        used = 0
        idx = 0
        while used < target:
            doc = docs[idx % len(docs)]
            idx += 1
            text = doc["text"].encode("utf-8") + b"\n"
            pieces.append(text)
            used += len(text)
    return b"".join(pieces)


# --------------------------------------------------------------------------
# wubu_fast execution and parsing
# --------------------------------------------------------------------------

_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
_PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
_BPC_RE = re.compile(r"final_val=[0-9.]+\s+\(([0-9.]+)\s+BPC")
_DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+)\s+tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)


def run_subprocess(cmd: list[str], timeout: int) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" % (proc.returncode, " ".join(cmd), proc.stderr[-800:]))
    return proc.stdout


def train_arm(binary: Path, workdir: Path, arm_name: str, stage_files: list[Path],
              stage_steps: list[int], args) -> dict:
    arm_dir = workdir / "arms" / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpt = arm_dir / "checkpoint.wubu"
    history = arm_dir / "eval_history.jsonl"
    if history.exists():
        history.unlink()
    checkpoint_prev = None
    total_steps = 0
    total_tokens = 0
    params = None
    elapsed = 0.0
    for idx, (stage_file, steps) in enumerate(zip(stage_files, stage_steps)):
        cmd = [
            str(binary), "--train", str(stage_file),
            "--val", str(workdir / "val_all.txt"),
            "--scale", args.scale,
            "--steps", str(steps),
            "--batch", str(args.batch),
            "--workers", str(args.workers),
            "--seed", str(args.seed),
            "--save", str(ckpt),
            "--save-opt",
            "--eval-history", str(history),
        ]
        if checkpoint_prev is not None:
            cmd += ["--resume", str(checkpoint_prev)]
        if args.eval_stride > 0:
            cmd += ["--eval-stride", str(args.eval_stride)]
        out = run_subprocess(cmd, timeout=args.timeout)
        m_params = _PARAMS_RE.search(out)
        if m_params:
            params = int(m_params.group(1))
        m_done = _DONE_RE.search(out)
        if not m_done:
            raise RuntimeError("missing Done! line for %s stage %d" % (arm_name, idx))
        total_steps += int(m_done.group(1))
        total_tokens += int(m_done.group(2))
        elapsed += float(m_done.group(3))
        checkpoint_prev = ckpt
    return {
        "arm": arm_name,
        "params": params,
        "steps": total_steps,
        "tokens": total_tokens,
        "train_seconds": elapsed,
        "checkpoint": str(ckpt),
        "eval_history": str(history),
    }


def parse_history(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(strict_loads(line))
    return rows


def steps_to_bpc(history: list[dict], target_bpc: float) -> float | None:
    rows = sorted(history, key=lambda r: r["step"])
    for i, row in enumerate(rows):
        if row["val_bpc"] <= target_bpc:
            if i == 0:
                return float(row["step"])
            prev = rows[i - 1]
            a, b = prev["val_bpc"], row["val_bpc"]
            if b == a:
                return float(row["step"])
            frac = (target_bpc - a) / (b - a)
            return float(prev["step"]) + frac * float(row["step"] - prev["step"])
    return None


def evaluate_arm(binary: Path, ckpt: Path, workdir: Path, args) -> dict:
    val_domains = ",".join(f"{d}:{workdir / ('val_' + d + '.txt')}" for d in DOMAINS)
    cmd = [
        str(binary), "--eval", str(ckpt),
        "--val", str(workdir / "val_all.txt"),
        "--val-domains", val_domains,
        "--eval-stride", str(args.eval_stride) if args.eval_stride > 0 else "0",
    ]
    out = run_subprocess(cmd, timeout=args.timeout)
    per_domain = {}
    for m in _DOMAIN_RE.finditer(out):
        per_domain[m.group(1)] = {
            "tokens": int(m.group(2)),
            "loss": float(m.group(3)),
            "bpc": float(m.group(4)),
            "ppl": float(m.group(5)),
        }
    overall = None
    m = re.search(r"OVERALL val \(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)", out)
    if m:
        overall = {"loss": float(m.group(1)), "bpc": float(m.group(2)), "ppl": float(m.group(3))}
    return {"per_domain": per_domain, "overall": overall}


# --------------------------------------------------------------------------
# Main pilot
# --------------------------------------------------------------------------

def run_pilot(args) -> dict:
    root = Path(args.root).resolve()
    binary = Path(args.binary)
    if not binary.is_absolute():
        binary = root / binary
    if not binary.exists():
        raise SystemExit("ERROR: wubu_fast binary not found: %s" % binary)
    workdir = Path(args.workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    train_docs, val_docs, split_manifest = collect_domain_docs(
        root, DOMAINS, args.chunk_bytes, args.val_fraction,
        args.train_budget, args.val_budget,
    )
    score_docs(train_docs)

    # Validate no source file is shared between train and val.
    for domain in DOMAINS:
        shared = set(split_manifest[domain]["train"]) & set(split_manifest[domain]["val"])
        if shared:
            raise SystemExit("ERROR: train/val source leak in domain %s: %s" % (domain, sorted(shared)[:3]))

    # Materialise held-out per-domain validation files.
    for domain in DOMAINS:
        docs = [d for d in val_docs if d["domain"] == domain]
        content = "".join(d["text"] + "\n" for d in docs).encode("utf-8")
        (workdir / ("val_" + domain + ".txt")).write_bytes(content)
    val_all = b"".join((workdir / ("val_" + d + ".txt")).read_bytes() for d in DOMAINS)
    (workdir / "val_all.txt").write_bytes(val_all)

    docs_by_domain = {d: [x for x in train_docs if x["domain"] == d] for d in DOMAINS}
    ranks_by_domain = {
        signal: {d: rank_signal(docs_by_domain[d], signal) for d in DOMAINS}
        for signal in SIGNALS
    }

    stage_steps = allocate_steps(DEFAULT_STAGES, args.steps)
    arms: list[tuple[str, str, str]] = [("baseline_fixed_mix", "compression_ratio", "fixed")]
    for signal in SIGNALS:
        arms.append(("curriculum_" + signal + "_paced", signal, "paced"))
    arms.append(("curriculum_compression_ratio_interleaved", "compression_ratio", "interleaved"))

    arm_results = {}
    for arm_name, signal, mode in arms:
        arm_dir = workdir / "corpora" / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        stage_files: list[Path] = []
        for si, stage in enumerate(DEFAULT_STAGES):
            if mode == "fixed":
                corpus = build_baseline_corpus(docs_by_domain, args.stage_bytes, args.seed + si)
            else:
                corpus = build_stage_corpus(
                    docs_by_domain, ranks_by_domain, signal, stage, si,
                    len(DEFAULT_STAGES), mode, args.stage_bytes,
                    args.seed + 1000 * si, args.difficulty_window,
                    args.anneal_upsample,
                )
            stage_path = arm_dir / ("stage_%02d_%s.txt" % (si, stage["name"]))
            stage_path.write_bytes(corpus)
            stage_files.append(stage_path)
        train_stats = train_arm(binary, workdir, arm_name, stage_files, stage_steps, args)
        history = parse_history(Path(train_stats["eval_history"]))
        eval_stats = evaluate_arm(binary, Path(train_stats["checkpoint"]), workdir, args)
        train_stats["final_val_bpc"] = history[-1]["val_bpc"] if history else None
        train_stats["eval_points"] = len(history)
        train_stats["per_domain"] = eval_stats["per_domain"]
        train_stats["overall_eval"] = eval_stats["overall"]
        arm_results[arm_name] = train_stats

    baseline = arm_results["baseline_fixed_mix"]
    baseline_bpc = baseline["final_val_bpc"]
    baseline_history = parse_history(Path(baseline["eval_history"]))
    for name, res in arm_results.items():
        history = parse_history(Path(res["eval_history"]))
        res["steps_to_baseline_bpc"] = 0.0 if name == "baseline_fixed_mix" else steps_to_bpc(history, baseline_bpc)

    # Gate invariants: same preset/params, same step and token budget, full
    # per-domain table, all three difficulty signals, non-finite values absent.
    failures: list[str] = []
    params_set = {res["params"] for res in arm_results.values()}
    if len(params_set) != 1:
        failures.append("param mismatch across arms: %s" % sorted(params_set))
    steps_set = {res["steps"] for res in arm_results.values()}
    if steps_set != {args.steps}:
        failures.append("step mismatch: %s != %d" % (sorted(steps_set), args.steps))
    tokens_set = {res["tokens"] for res in arm_results.values()}
    if len(tokens_set) != 1:
        failures.append("token mismatch across arms: %s" % sorted(tokens_set))
    for name, res in arm_results.items():
        if res["final_val_bpc"] is None or not _finite(res["final_val_bpc"]):
            failures.append("%s: missing final val BPC" % name)
        for domain in DOMAINS:
            row = res["per_domain"].get(domain)
            if not row or not all(_finite(row.get(k)) for k in ("bpc", "ppl", "loss")):
                failures.append("%s: missing/non-finite per-domain row for %s" % (name, domain))
    for signal in SIGNALS:
        if not any(signal in name for name in arm_results):
            failures.append("missing difficulty-signal arm for %s" % signal)

    # Per-domain table is always emitted, so pooled numbers can never stand alone.
    per_domain_table = []
    for name in sorted(arm_results):
        for domain in DOMAINS:
            row = arm_results[name]["per_domain"].get(domain, {})
            base_row = baseline["per_domain"].get(domain, {})
            per_domain_table.append({
                "arm": name,
                "domain": domain,
                "bpc": row.get("bpc"),
                "ppl": row.get("ppl"),
                "tokens": row.get("tokens"),
                "delta_bpc_vs_baseline": (
                    (row.get("bpc") - base_row.get("bpc"))
                    if _finite(row.get("bpc")) and _finite(base_row.get("bpc")) else None
                ),
            })

    report = {
        "schema": SCHEMA,
        "design_doc": "docs/TRAINING_DIVERSIFICATION_DESIGN.md",
        "research_notes": ["research/LEGION_OF_PAPERS.md", "research/PHASE7_KEVIN_BACON_LILY_PAD.md"],
        "config": {
            "scale": args.scale,
            "seed": args.seed,
            "steps": args.steps,
            "batch": args.batch,
            "workers": args.workers,
            "chunk_bytes": args.chunk_bytes,
            "val_fraction": args.val_fraction,
            "stage_bytes": args.stage_bytes,
            "difficulty_window": args.difficulty_window,
            "anneal_upsample": args.anneal_upsample,
            "stages": [{"name": s["name"], "steps": st, "mix": s["mix"]} for s, st in zip(DEFAULT_STAGES, stage_steps)],
        },
        "domains": list(DOMAINS),
        "corpus": {
            "train_docs": len(train_docs),
            "val_docs": len(val_docs),
            "train_bytes": sum(len(d["text"].encode("utf-8")) for d in train_docs),
            "val_bytes": sum(len(d["text"].encode("utf-8")) for d in val_docs),
        },
        "dropped_domains": [d for d in DOMAINS if not docs_by_domain.get(d)],
        "arms": arm_results,
        "baseline_bpc": baseline_bpc,
        "per_domain_table": per_domain_table,
        "difficulty_signal_ablation": {
            signal: {
                "arm": "curriculum_" + signal + "_paced",
                "steps_to_baseline_bpc": arm_results.get("curriculum_" + signal + "_paced", {}).get("steps_to_baseline_bpc"),
                "meaning": "lower steps_to_baseline_bpc is better; negative per-domain delta means lower BPC (better)",
            }
            for signal in SIGNALS
        },
        "gate": {
            "passed": len(failures) == 0,
            "failures": failures,
            "checks": {
                "same_params": len(params_set) == 1,
                "same_steps": steps_set == {args.steps},
                "same_tokens": len(tokens_set) == 1,
                "all_domains_present": all(
                    all(d in res["per_domain"] for d in DOMAINS) for res in arm_results.values()
                ),
                "difficulty_signals_present": all(
                    any(signal in name for name in arm_results) for signal in SIGNALS
                ),
                "no_train_val_source_leak": True,
                "per_domain_table_present": len(per_domain_table) == len(arm_results) * len(DOMAINS),
            },
        },
    }
    return report


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append("# Arm-1 phased data curriculum pilot")
    lines.append("")
    lines.append("Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (Arm 1, cross-cutting rules).")
    lines.append("Local research notes: `research/LEGION_OF_PAPERS.md`, `research/PHASE7_KEVIN_BACON_LILY_PAD.md`.")
    lines.append("The primary paper citations are those recorded in the design document; this pilot does not")
    lines.append("re-fetch or fabricate online results.")
    lines.append("")
    lines.append("## Research basis (carried over from the design doc)")
    lines.append("")
    lines.append("- A Survey of Large Language Models — https://link.springer.com/content/pdf/10.1007/s11704-026-60308-3.pdf")
    lines.append("- A Data-Centric Perspective on the Lifecycle of LLMs — https://arxiv.org/html/2612.34128")
    lines.append("- Beyond Random Sampling — https://aclanthology.org/2026.eacl-long.271/")
    lines.append("")
    lines.append("These URLs are reproduced from `docs/TRAINING_DIVERSIFICATION_DESIGN.md`; they were not")
    lines.append("independently re-fetched in this sandbox. Local notes: `research/LEGION_OF_PAPERS.md`,")
    lines.append("`research/PHASE7_KEVIN_BACON_LILY_PAD.md`.")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    cfg = report["config"]
    lines.append(f"- preset `{cfg['scale']}`, seed `{cfg['seed']}`, {cfg['steps']} steps, batch {cfg['batch']}, workers {cfg['workers']}")
    lines.append(f"- corpora: {report['corpus']['train_docs']} train / {report['corpus']['val_docs']} held-out chunks")
    lines.append("- test split: held-out by source file (never mixed into training)")
    lines.append("")
    lines.append("## Gate summary")
    lines.append("")
    gate = report["gate"]
    lines.append(f"- passed: `{gate['passed']}`")
    for key, value in gate["checks"].items():
        lines.append(f"- {key}: `{value}`")
    if gate["failures"]:
        lines.append("- failures: " + ", ".join(gate["failures"]))
    lines.append("")
    lines.append("## Steps to baseline BPC")
    lines.append("")
    lines.append(f"Baseline final held-out BPC: `{report['baseline_bpc']:.4f}`")
    lines.append("")
    lines.append("| arm | steps to baseline BPC | final val BPC | tokens |")
    lines.append("| --- | ---: | ---: | ---: |")
    for name, res in sorted(report["arms"].items()):
        stb = res.get("steps_to_baseline_bpc")
        stb_s = "not reached" if stb is None else f"{stb:.1f}"
        lines.append(f"| {name} | {stb_s} | {res['final_val_bpc']:.4f} | {res['tokens']} |")
    lines.append("")
    lines.append("## Per-domain held-out BPC / PPL (never pooled without this table)")
    lines.append("")
    lines.append("| arm | domain | BPC | PPL | delta BPC vs baseline |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for row in report["per_domain_table"]:
        delta = row["delta_bpc_vs_baseline"]
        delta_s = "n/a" if delta is None else f"{delta:+.4f}"
        lines.append(f"| {row['arm']} | {row['domain']} | {row['bpc']:.4f} | {row['ppl']:.2f} | {delta_s} |")
    lines.append("")
    lines.append("## Difficulty-signal ablation")
    lines.append("")
    lines.append("| signal | arm | steps to baseline BPC |")
    lines.append("| --- | --- | ---: |")
    for signal, row in report["difficulty_signal_ablation"].items():
        stb = row["steps_to_baseline_bpc"]
        stb_s = "not reached" if stb is None else f"{stb:.1f}"
        lines.append(f"| {SIGNAL_LABELS[signal]} | {row['arm']} | {stb_s} |")
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    cur = [n for n in report["arms"] if n != "baseline_fixed_mix"]
    reached = {n: report["arms"][n]["steps_to_baseline_bpc"] for n in cur
               if report["arms"][n].get("steps_to_baseline_bpc") is not None}
    if reached:
        best = min(reached, key=reached.get)
        lines.append(f"- Best curriculum arm by steps-to-baseline-BPC: `{best}` at `{reached[best]:.1f}` steps.")
    else:
        lines.append("- No curriculum arm reached the baseline final BPC within this tiny-preset budget. This is a")
        lines.append("  negative step-efficiency result at this scale; the gate validates measurement completeness,")
        lines.append("  not an efficacy win.")
    lines.append("- Per-domain deltas are reported above; no pooled improvement is claimed without that table.")
    lines.append("")
    lines.append("## Honesty locks")
    lines.append("")
    lines.append("- D10/D11/D12 verdicts were not touched by this pilot.")
    lines.append("- Pooled improvements are not quoted without the per-domain table above.")
    lines.append("- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/arm1_curriculum_pilot")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-stride", type=int, default=0)
    parser.add_argument("--chunk-bytes", type=int, default=384)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--train-budget", type=int, default=1024 * 1024)
    parser.add_argument("--val-budget", type=int, default=96 * 1024)
    parser.add_argument("--stage-bytes", type=int, default=128 * 1024)
    parser.add_argument("--difficulty-window", type=float, default=0.50)
    parser.add_argument("--anneal-upsample", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--json-out", default="checkpoints/arm1_curriculum_pilot/report.json")
    parser.add_argument("--markdown-out", default="docs/ARM1_CURRICULUM_PILOT.md")
    parser.add_argument("--print-only", action="store_true", help="print markdown/JSON summary only")
    parser.add_argument("--self-test", action="store_true", help="run deterministic signal/schedule self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        easy = "the cat sat on the mat. the cat sat on the mat. " * 40
        hard = ("Entropy compression metrics require diverse lexical surfaces, "
                "multifaceted punctuation; labyrinthine clauses, and unusual tokens. ") * 20
        cr_e, cr_h = compression_ratio(easy), compression_ratio(hard)
        mt_e = mtld("cat " * 30)
        mt_h = mtld("entropy compression metrics require diverse lexical surfaces and clauses")
        fl_e, fl_h = flesch_reading_ease(easy), flesch_reading_ease(hard)
        if not all(_finite(x) for x in (cr_e, cr_h, mt_e, mt_h, fl_e, fl_h)):
            print("self-test FAILED: non-finite difficulty signals")
            return 1
        if not (cr_e < cr_h and mt_e < mt_h and fl_e > fl_h):
            print("self-test FAILED: difficulty signal ordering")
            return 1
        docs = [
            {"domain": "code", "source": "a", "chunk": 0, "text": easy},
            {"domain": "code", "source": "b", "chunk": 0, "text": hard},
        ]
        score_docs(docs)
        ranks = rank_signal(docs, "compression_ratio")
        if ranks[0] > ranks[1]:
            print("self-test FAILED: compression rank ordering")
            return 1
        fr = rank_signal(docs, "flesch")
        if fr[0] > fr[1]:
            print("self-test FAILED: Flesch inversion (higher readability must be easier)")
            return 1
        steps = allocate_steps(DEFAULT_STAGES, 400)
        if sum(steps) != 400:
            print("self-test FAILED: stage steps do not sum to 400")
            return 1
        print(f"self-test OK compression_ratio={cr_e:.4f}<{cr_h:.4f} "
              f"mtld={mt_e:.1f}<{mt_h:.1f} flesch={fl_e:.1f}>{fl_h:.1f} steps={steps}")
        return 0

    report = run_pilot(args)
    json_out = Path(args.json_out)
    md_out = Path(args.markdown_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md = render_markdown(report)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md)

    print(f"[arm1] gate_passed={report['gate']['passed']} arms={len(report['arms'])} "
          f"baseline_bpc={report['baseline_bpc']:.4f} tokens={next(iter(report['arms'].values()))['tokens']}")
    for name, res in sorted(report["arms"].items()):
        stb = res.get("steps_to_baseline_bpc")
        stb_s = "not-reached" if stb is None else f"{stb:.1f}"
        print(f"[arm1] {name:46s} steps_to_base={stb_s:>11s} bpc={res['final_val_bpc']:.4f}")
    if report["gate"]["failures"]:
        for f in report["gate"]["failures"]:
            print("GATE FAILURE: " + f, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
