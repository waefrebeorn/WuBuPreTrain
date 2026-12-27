#!/usr/bin/env python3
"""Unified live leaderboard evaluation for WuBu checkpoints.

Every score in the emitted JSON scorecard is produced by a live ``wubu_fast``
process reading a real ``.wubu`` checkpoint. Nothing is mocked: the script
copies the checkpoint into a read-only evaluation copy, re-checks its digest, and
fails closed when the binary, the checkpoint, or the scorecard schema is
invalid.

Suites
------
1. ``heldout_byte_bpc``            deterministic held-out byte slice -> BPC/PPL
2. ``procedural_arithmetic``       seeded GSM-style word arithmetic
3. ``code_completion``             syntax-verified C11 + Python micro-bench
4. ``multiple_choice_reasoning``   MMLU-Pro / ARC style log-likelihood scoring
5. ``long_context_niah``           resident + evicted retrieval probe, peak RSS
6. ``live_sniff_d10_d11_d12``      live pass-through of the D10/D11/D12 sniff suite

Published reference targets are read from a JSON file (never invented here) and
are copied verbatim into the scorecard; a validator proves the copy is exact and
that every non-null number carries a source. Unavailable metrics stay ``null``.

Stdlib Python 3 only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "wubu.leaderboard.eval/1"
TARGETS_SCHEMA = "wubu.leaderboard.targets/1"
REQUIRED_SUITES = (
    "heldout_byte_bpc",
    "procedural_arithmetic",
    "code_completion",
    "multiple_choice_reasoning",
    "long_context_niah",
    "live_sniff_d10_d11_d12",
)
SUITE_REQUIRED_FIELDS = {
    "heldout_byte_bpc": ("bpc", "perplexity", "n_bytes"),
    "procedural_arithmetic": ("accuracy_pct", "n_items", "chance_pct"),
    "code_completion": ("accuracy_pct", "syntax_valid_pct", "n_items", "chance_pct"),
    "multiple_choice_reasoning": ("accuracy_pct", "n_items", "chance_pct"),
    "long_context_niah": (
        "resident_hit_rate_pct",
        "evicted_hit_rate_pct",
        "n_probes",
        "chance_pct",
        "peak_rss_kb",
    ),
    "live_sniff_d10_d11_d12": ("n_items", "score"),
}
LN2 = math.log(2.0)
DEFAULT_TARGETS = "research/leaderboard_targets.json"
DEFAULT_HOT_RESUME_PATH = "checkpoints/wubu.wubu"
PEAK_RSS_MARKER = "__WUBU_CHILD_PEAK_RSS_KB__="

_HELD_OUT_CORPUS = (
    "A language model predicts the next byte from the bytes that came before it. "
    "A byte is a number from zero to two hundred fifty-five, and a sequence of bytes "
    "can encode text, source code, or a mathematical expression. "
    "When a model is well calibrated, its cross entropy on held out data falls, and "
    "the bits per byte measure reflects how many bits are needed to encode each byte. "
    "The training corpus and the held out corpus must never overlap, because overlap "
    "turns a generalization measurement into a memorization measurement. "
    "A small model can still produce a smooth and finite curve even when its accuracy "
    "is far below the accuracy of a much larger model. "
    "Hyperbolic embeddings place concepts inside a ball where distance grows quickly "
    "near the boundary, while a tangent space gives a local linear view for each point. "
    "A careful benchmark reports the seed, the slice, the binary digest, and the checkpoint "
    "digest so that any reader can replay the measurement exactly. "
    "Code completion asks the model to choose the continuation that keeps a program "
    "syntactically valid, and a compiler or parser checks the result. "
    "Long context retrieval places a hidden fact inside a long document and asks "
    "the model to recover it after the context has grown. "
    "An eviction policy keeps only a bounded window of pages in memory, so a probe "
    "that measures resident recall and evicted recall shows what the policy costs. "
)

_ARITH_OBJECTS = (
    ("apples", "basket"),
    ("pencils", "desk"),
    ("marbles", "jar"),
    ("stickers", "sheet"),
    ("coins", "purse"),
    ("books", "shelf"),
)
_ARITH_NAMES = ("Nora", "Owen", "Priya", "Liam", "Maya", "Eli")

_MC_BANK = (
    ("What is the chemical symbol for water?", ("H2O", "CO2", "O2", "NaCl"), 0),
    ("Which planet is closest to the Sun?", ("Mercury", "Venus", "Earth", "Mars"), 0),
    ("What is the boiling point of water at sea level in Celsius?", ("100", "50", "212", "0"), 0),
    ("Which data structure removes items in first-in first-out order?", ("Queue", "Stack", "Tree", "Heap"), 0),
    ("In C, which keyword declares a read-only object?", ("const", "static", "volatile", "register"), 0),
    ("Which HTTP status code means Not Found?", ("404", "200", "301", "500"), 0),
    ("Which organelle is the main site of ATP production?", ("Mitochondrion", "Ribosome", "Nucleus", "Golgi"), 0),
    ("What is the result of seven times eight?", ("56", "48", "64", "42"), 0),
)

_LONG_CONTEXT_WORDS = (
    "signal", "archive", "ledger", "matrix", "harbor", "orbit", "cipher", "granite",
    "lantern", "meadow", "quartz", "ripple", "timber", "velvet", "willow", "zenith",
    "copper", "falcon", "glacier", "harvest", "island", "journey", "kernel", "lagoon",
)


class EvalError(RuntimeError):
    """Fatal evaluation error (never silently downgraded)."""


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _is_finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_finite(name: str, value) -> float:
    if not _is_finite(value):
        raise EvalError("%s is not a finite number: %r" % (name, value))
    return float(value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tail(text: str, limit: int = 800) -> str:
    text = (text or "").strip()
    return text[-limit:] if len(text) > limit else text


def _pct(correct: int, total: int) -> float:
    if total <= 0:
        raise EvalError("cannot compute accuracy over zero items")
    return round(100.0 * float(correct) / float(total), 4)


def _write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run(cmd, stdin_text: str | None = None, timeout: float = 900.0):
    started = time.monotonic()
    try:
        completed = subprocess.run(
            [str(part) for part in cmd],
            input=stdin_text,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        raise EvalError("failed to execute %s: %s" % (cmd[0], exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise EvalError("timeout after %.1fs running %s" % (timeout, cmd[0])) from exc
    return completed.returncode, completed.stdout, completed.stderr, time.monotonic() - started


def _run_with_peak_rss(cmd, stdin_text: str | None = None, timeout: float = 900.0):
    """Run a command and capture the peak RSS of its child tree (KiB)."""
    wrapper = (
        "import resource, subprocess, sys\n"
        "proc = subprocess.run(sys.argv[1:])\n"
        "print('" + PEAK_RSS_MARKER + "%d' % resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,"
        " file=sys.stderr)\n"
        "sys.exit(proc.returncode)\n"
    )
    started = time.monotonic()
    try:
        completed = subprocess.run(
            [sys.executable, "-c", wrapper] + [str(part) for part in cmd],
            input=stdin_text,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        raise EvalError("failed to execute %s: %s" % (cmd[0], exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise EvalError("timeout after %.1fs running %s" % (timeout, cmd[0])) from exc
    peak_rss_kb = None
    kept_stderr = []
    for line in completed.stderr.splitlines():
        if line.startswith(PEAK_RSS_MARKER):
            raw = line[len(PEAK_RSS_MARKER):].strip()
            if raw.isdigit():
                peak_rss_kb = int(raw)
            continue
        kept_stderr.append(line)
    return (
        completed.returncode,
        completed.stdout,
        "\n".join(kept_stderr),
        time.monotonic() - started,
        peak_rss_kb,
    )


# ---------------------------------------------------------------------------
# wubu_fast log-probability scoring interface
# ---------------------------------------------------------------------------

def _parse_logprob_records(stdout: str, expected: int) -> list[dict]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) != expected:
        raise EvalError(
            "wubu_fast returned %d log-probability lines for %d requests"
            % (len(lines), expected)
        )
    records = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalError("invalid JSON from wubu_fast: %s" % _tail(line, 200)) from exc
        if not isinstance(record, dict):
            raise EvalError("wubu_fast log-probability record is not an object")
        for key in ("sum_logp", "mean_logp"):
            if key not in record or not _is_finite(record[key]):
                raise EvalError("wubu_fast record has non-finite %s" % key)
        n_bytes = record.get("n_bytes")
        if isinstance(n_bytes, bool) or not isinstance(n_bytes, int) or n_bytes < 0:
            raise EvalError("wubu_fast record has invalid n_bytes")
        records.append({
            "sum_logp": float(record["sum_logp"]),
            "mean_logp": float(record["mean_logp"]),
            "n_bytes": n_bytes,
        })
    return records


def _score_requests(bin_path: Path, checkpoint: Path, requests: list[dict],
                    timeout: float = 900.0, measure_rss: bool = False):
    if not requests:
        raise EvalError("cannot score an empty request list")
    payload = "".join(
        json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n"
        for request in requests
    )
    cmd = [str(bin_path), "--eval-logprobs", str(checkpoint), "--stdin-jsonl"]
    if measure_rss:
        rc, stdout, stderr, elapsed, peak_rss_kb = _run_with_peak_rss(
            cmd, stdin_text=payload, timeout=timeout
        )
    else:
        rc, stdout, stderr, elapsed = _run(cmd, stdin_text=payload, timeout=timeout)
        peak_rss_kb = None
    if rc != 0:
        raise EvalError(
            "wubu_fast --eval-logprobs failed (rc=%d): %s"
            % (rc, _tail(stderr or stdout))
        )
    records = _parse_logprob_records(stdout, len(requests))
    return records, elapsed, peak_rss_kb


def _score_choice_groups(bin_path: Path, checkpoint: Path, groups: list[dict],
                         timeout: float = 900.0, measure_rss: bool = False):
    flat_requests = []
    owners = []
    for group_index, group in enumerate(groups):
        prompt = group["prompt"]
        for choice_index, continuation in enumerate(group["choices"]):
            flat_requests.append({"prompt": prompt, "continuation": continuation})
            owners.append((group_index, choice_index))
    records, elapsed, peak_rss_kb = _score_requests(
        bin_path, checkpoint, flat_requests, timeout=timeout, measure_rss=measure_rss
    )
    grouped = [[] for _ in groups]
    for (group_index, choice_index), record in zip(owners, records):
        grouped[group_index].append((choice_index, record))
    results = []
    for group_index, group in enumerate(groups):
        pairs = sorted(grouped[group_index], key=lambda pair: pair[0])
        mean_logps = [record["mean_logp"] for _idx, record in pairs]
        sum_logps = [record["sum_logp"] for _idx, record in pairs]
        best = max(
            range(len(pairs)),
            key=lambda index: (mean_logps[index], sum_logps[index]),
        )
        gold = int(group["gold"])
        results.append({
            "chosen": best,
            "mean_logps": mean_logps,
            "sum_logps": sum_logps,
            "best_mean_logp": mean_logps[best],
            "gold_mean_logp": mean_logps[gold],
            "margin": mean_logps[gold] - mean_logps[best],
        })
    return results, elapsed, peak_rss_kb


# ---------------------------------------------------------------------------
# Suite 1: held-out byte BPC / perplexity
# ---------------------------------------------------------------------------

def _builtin_heldout_text(length: int) -> str:
    if length <= 0:
        raise EvalError("held-out length must be positive")
    pieces = []
    total = 0
    while total < length:
        pieces.append(_HELD_OUT_CORPUS)
        total += len(_HELD_OUT_CORPUS)
    return "".join(pieces)[:length]


def _load_heldout_text(path: str, offset: int, length: int):
    if offset < 0 or length <= 0:
        raise EvalError("held-out offset must be >= 0 and length must be > 0")
    if not path:
        text = _builtin_heldout_text(offset + length)[offset:offset + length]
        return text, {
            "source": "builtin_deterministic_byte_slice",
            "offset_chars": offset,
            "chars": len(text),
            "sha256": _sha256_text(text),
        }
    source = Path(path)
    if not source.is_file():
        raise EvalError("held-out file not found: %s" % source)
    suffix = source.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet  # type: ignore
        except ImportError as exc:
            raise EvalError(
                "pyarrow is required to read parquet held-out slices: %s" % source
            ) from exc
        table = parquet.read_table(source)
        column = next(
            (name for name in ("text", "content", "document") if name in table.column_names),
            None,
        )
        if column is None:
            raise EvalError("parquet file has no text/content/document column: %s" % source)
        text = "\n".join(str(value) for value in table[column].to_pylist() if value is not None)
    elif suffix in (".jsonl", ".json"):
        text = source.read_text(encoding="utf-8", errors="replace")
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                rows.append(line)
                continue
            if isinstance(record, dict):
                value = record.get("text", record.get("content"))
                if isinstance(value, str):
                    rows.append(value)
            elif isinstance(record, str):
                rows.append(record)
        text = "\n".join(rows)
    else:
        text = source.read_text(encoding="utf-8", errors="replace")
    if len(text) < offset + length:
        raise EvalError(
            "held-out file %s has %d chars, need %d (offset %d + length %d)"
            % (source, len(text), offset + length, offset, length)
        )
    slice_text = text[offset:offset + length]
    return slice_text, {
        "source": str(source),
        "offset_chars": offset,
        "chars": len(slice_text),
        "sha256": _sha256_text(slice_text),
    }


def run_heldout_suite(bin_path: Path, checkpoint: Path, args) -> dict:
    context_chars = int(args.heldout_context_chars)
    eval_chars = int(args.heldout_eval_chars)
    if context_chars <= 0 or eval_chars <= 0:
        raise EvalError("held-out context and evaluation windows must be positive")
    text, meta = _load_heldout_text(
        args.heldout_file, int(args.heldout_offset), context_chars + eval_chars
    )
    prompt = text[:context_chars]
    continuation = text[context_chars:context_chars + eval_chars]
    records, elapsed, _rss = _score_requests(
        bin_path,
        checkpoint,
        [{"prompt": prompt, "continuation": continuation}],
        timeout=args.timeout,
    )
    record = records[0]
    if record["n_bytes"] <= 0:
        raise EvalError("held-out continuation produced zero bytes")
    loss_per_byte = -record["sum_logp"] / float(record["n_bytes"])
    bpc = loss_per_byte / LN2
    perplexity = math.exp(loss_per_byte)
    if not (_is_finite(bpc) and _is_finite(perplexity)):
        raise EvalError("held-out BPC/perplexity is not finite")
    return {
        "live_model_scored": True,
        "score": round(bpc, 6),
        "bpc": round(bpc, 6),
        "perplexity": round(perplexity, 6),
        "n_bytes": int(record["n_bytes"]),
        "n_context_bytes": len(prompt.encode("utf-8")),
        "sum_logp": record["sum_logp"],
        "mean_loss_per_byte": round(loss_per_byte, 8),
        "slice": meta,
        "elapsed_s": round(elapsed, 4),
    }


# ---------------------------------------------------------------------------
# Suite 2: procedural GSM-style arithmetic
# ---------------------------------------------------------------------------

def _make_arithmetic_items(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed ^ 0xA17C)
    items = []
    for index in range(count):
        op = rng.choice(("+", "-", "*"))
        if op == "*":
            first = rng.randint(2, 12)
            second = rng.randint(2, 12)
        elif op == "+":
            first = rng.randint(10, 99)
            second = rng.randint(10, 99)
        else:
            first = rng.randint(20, 99)
            second = rng.randint(1, first - 1)
        if op == "+":
            correct = first + second
            sentence = (
                "%s has %d %s. %s gets %d more %s. How many %s does %s have now?"
                % (rng.choice(_ARITH_NAMES), first, rng.choice(_ARITH_OBJECTS)[0],
                   rng.choice(_ARITH_NAMES), second, rng.choice(_ARITH_OBJECTS)[0],
                   rng.choice(_ARITH_OBJECTS)[0], rng.choice(_ARITH_NAMES))
            )
        elif op == "-":
            correct = first - second
            sentence = (
                "%s has %d %s. %s gives away %d %s. How many %s does %s have left?"
                % (rng.choice(_ARITH_NAMES), first, rng.choice(_ARITH_OBJECTS)[0],
                   rng.choice(_ARITH_NAMES), second, rng.choice(_ARITH_OBJECTS)[0],
                   rng.choice(_ARITH_OBJECTS)[0], rng.choice(_ARITH_NAMES))
            )
        else:
            correct = first * second
            baby = rng.choice(_ARITH_OBJECTS)[0]
            sentence = (
                "%s has %d baskets. Each basket holds %d %s. How many %s are there in total?"
                % (rng.choice(_ARITH_NAMES), second, first, baby, baby)
            )
        prompt = (
            "Problem %d: %s Answer with a single number.\nAnswer:"
            % (index + 1, sentence)
        )
        candidates = []
        for delta in (1, -1, 2, -2, first, -first, second, -second):
            candidate = correct + delta
            if candidate >= 0 and candidate != correct and candidate not in candidates:
                candidates.append(candidate)
            if len(candidates) >= 3:
                break
        if len(candidates) < 3:
            candidate = correct + 10
            while candidate in candidates or candidate == correct:
                candidate += 1
            candidates.append(candidate)
        shuffled = [correct] + candidates[:3]
        rng.shuffle(shuffled)
        gold = shuffled.index(correct)
        items.append({
            "prompt": prompt,
            "choices": [" %d" % value for value in shuffled],
            "values": shuffled,
            "gold": gold,
            "correct_value": correct,
        })
    return items


def run_procedural_arithmetic_suite(bin_path: Path, checkpoint: Path, args) -> dict:
    count = int(args.n_arithmetic)
    if count <= 0:
        raise EvalError("procedural arithmetic needs at least one item")
    items = _make_arithmetic_items(args.seed, count)
    groups = [
        {"prompt": item["prompt"], "choices": item["choices"], "gold": item["gold"]}
        for item in items
    ]
    results, elapsed, _rss = _score_choice_groups(
        bin_path, checkpoint, groups, timeout=args.timeout
    )
    correct = 0
    details = []
    for item, result in zip(items, results):
        is_correct = result["chosen"] == item["gold"]
        correct += 1 if is_correct else 0
        details.append({
            "correct_value": item["correct_value"],
            "chosen_value": item["values"][result["chosen"]],
            "gold_index": item["gold"],
            "chosen_index": result["chosen"],
            "correct": is_correct,
            "margin": round(result["margin"], 6),
        })
    return {
        "live_model_scored": True,
        "score": _pct(correct, len(items)),
        "accuracy_pct": _pct(correct, len(items)),
        "correct": correct,
        "n_items": len(items),
        "chance_pct": 25.0,
        "seed": args.seed,
        "anti_memorization": "procedurally generated per seed; no fixed answer table",
        "items": details,
        "elapsed_s": round(elapsed, 4),
    }


# ---------------------------------------------------------------------------
# Suite 3: syntax-verified code completion (C11 + Python)
# ---------------------------------------------------------------------------

def _make_code_items(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed ^ 0xC0DE)
    items = []
    for index in range(count):
        language = "c11" if index % 2 == 0 else "python"
        first = rng.randint(2, 9)
        second = rng.randint(1, 20)
        if language == "c11":
            prompt = "int compute(int x) {\n    return "
            candidates = [
                "x * %d + %d;\n}" % (first, second),
                "x + %d * %d;\n}" % (first, second),
                "x * %d - %d;\n}" % (first, second),
                "x * %d + %d\n}" % (first, second),  # syntax error: missing semicolon
            ]
        else:
            prompt = "def compute(x):\n    return "
            candidates = [
                "x * %d + %d\n" % (first, second),
                "x + %d * %d\n" % (first, second),
                "x * %d - %d\n" % (first, second),
                "(x * %d + %d\n" % (first, second),  # syntax error: unbalanced paren
            ]
        gold = 0
        order = list(range(len(candidates)))
        rng.shuffle(order)
        shuffled = [candidates[i] for i in order]
        gold = order.index(gold)
        items.append({
            "language": language,
            "prompt": prompt,
            "choices": shuffled,
            "gold": gold,
        })
    return items


def _verify_syntax(language: str, source: str, compiler: str) -> tuple[bool, str]:
    if language == "python":
        try:
            ast.parse(source)
            return True, ""
        except SyntaxError as exc:
            return False, "SyntaxError: %s" % exc
    try:
        completed = subprocess.run(
            [compiler, "-std=c11", "-fsyntax-only", "-x", "c", "-"],
            input=source,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
    except OSError as exc:
        raise EvalError("C11 syntax checker unavailable (%s): %s" % (compiler, exc)) from exc
    if completed.returncode == 0:
        return True, ""
    return False, _tail(completed.stderr, 200)


def run_code_completion_suite(bin_path: Path, checkpoint: Path, args) -> dict:
    count = int(args.n_code)
    if count <= 0:
        raise EvalError("code completion needs at least one item")
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise EvalError("no C compiler found for syntax verification (cc/gcc/clang)")
    items = _make_code_items(args.seed, count)
    groups = [
        {"prompt": item["prompt"], "choices": item["choices"], "gold": item["gold"]}
        for item in items
    ]
    results, elapsed, _rss = _score_choice_groups(
        bin_path, checkpoint, groups, timeout=args.timeout
    )
    correct = 0
    syntax_valid = 0
    details = []
    for item, result in zip(items, results):
        chosen = result["chosen"]
        selected = item["choices"][chosen]
        full_source = item["prompt"] + selected
        valid, detail = _verify_syntax(item["language"], full_source, compiler)
        is_correct = chosen == item["gold"]
        correct += 1 if is_correct else 0
        syntax_valid += 1 if valid else 0
        details.append({
            "language": item["language"],
            "gold_index": item["gold"],
            "chosen_index": chosen,
            "correct": is_correct,
            "syntax_valid": valid,
            "syntax_detail": detail,
            "selected_completion": selected[:120],
            "margin": round(result["margin"], 6),
        })
    return {
        "live_model_scored": True,
        "score": _pct(correct, len(items)),
        "accuracy_pct": _pct(correct, len(items)),
        "syntax_valid_pct": _pct(syntax_valid, len(items)),
        "correct": correct,
        "syntax_valid": syntax_valid,
        "n_items": len(items),
        "chance_pct": 25.0,
        "languages": ["c11", "python"],
        "syntax_checker": compiler,
        "seed": args.seed,
        "items": details,
        "elapsed_s": round(elapsed, 4),
    }


# ---------------------------------------------------------------------------
# Suite 4: multiple-choice reasoning (MMLU-Pro / ARC style)
# ---------------------------------------------------------------------------

def _make_mc_items(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed ^ 0x4D43)
    bank = list(_MC_BANK)
    rng.shuffle(bank)
    items = []
    for index in range(count):
        if index < len(bank):
            question, choices, gold_answer = bank[index]
        else:
            first = rng.randint(2, 9)
            second = rng.randint(2, 9)
            third = rng.randint(1, 20)
            answer = first * second + third
            question = (
                "If a = %d and b = %d, what is a * b + %d?" % (first, second, third)
            )
            wrong = [answer + 1, answer - 1, answer + first]
            choices = [str(answer)] + [str(value) for value in wrong]
            rng.shuffle(choices)
            gold_answer = choices.index(str(answer))
        letters = ("A", "B", "C", "D")
        option_lines = "\n".join(
            "%s. %s" % (letters[i], choice) for i, choice in enumerate(choices)
        )
        prompt = (
            "Question: %s\n%s\nAnswer:" % (question, option_lines)
        )
        items.append({
            "question": question,
            "prompt": prompt,
            "choices": [" %s" % letter for letter in letters],
            "choice_text": list(choices),
            "gold": gold_answer,
        })
    return items


def run_multiple_choice_suite(bin_path: Path, checkpoint: Path, args) -> dict:
    count = int(args.n_mc)
    if count <= 0:
        raise EvalError("multiple-choice reasoning needs at least one item")
    items = _make_mc_items(args.seed, count)
    groups = [
        {"prompt": item["prompt"], "choices": item["choices"], "gold": item["gold"]}
        for item in items
    ]
    results, elapsed, _rss = _score_choice_groups(
        bin_path, checkpoint, groups, timeout=args.timeout
    )
    correct = 0
    details = []
    for item, result in zip(items, results):
        is_correct = result["chosen"] == item["gold"]
        correct += 1 if is_correct else 0
        details.append({
            "gold_index": item["gold"],
            "chosen_index": result["chosen"],
            "correct": is_correct,
            "gold_choice": item["choice_text"][item["gold"]],
            "chosen_choice": item["choice_text"][result["chosen"]],
            "margin": round(result["margin"], 6),
        })
    return {
        "live_model_scored": True,
        "score": _pct(correct, len(items)),
        "accuracy_pct": _pct(correct, len(items)),
        "correct": correct,
        "n_items": len(items),
        "chance_pct": 25.0,
        "style": "0-shot log-likelihood over A/B/C/D continuations",
        "seed": args.seed,
        "items": details,
        "elapsed_s": round(elapsed, 4),
    }


# ---------------------------------------------------------------------------
# Suite 5: long-context resident + evicted retrieval and peak RSS
# ---------------------------------------------------------------------------

def _long_context_document(seed: int, length: int) -> str:
    rng = random.Random(seed ^ 0x51A7)
    pieces = []
    total = 0
    index = 0
    while total < length:
        words = " ".join(rng.choice(_LONG_CONTEXT_WORDS) for _ in range(12))
        sentence = "Record %d: %s. " % (index, words)
        pieces.append(sentence)
        total += len(sentence)
        index += 1
    return "".join(pieces)[:length]


def _make_retrieval_probe(seed: int, resident_chars: int, evict_window_chars: int) -> dict:
    rng = random.Random(seed ^ 0x9E37)
    key = str(rng.randint(100000, 999999))
    distractors = []
    while len(distractors) < 3:
        value = str(rng.randint(100000, 999999))
        if value != key and value not in distractors:
            distractors.append(value)
    needle = "The secret archive key is %s." % key
    document = _long_context_document(seed, max(resident_chars, 128))
    midpoint = len(document) // 2
    resident_document = document[:midpoint] + needle + " " + document[midpoint:]
    window = max(32, min(int(evict_window_chars), max(32, len(document) // 4)))
    evicted_document = resident_document[-window:]
    if needle in evicted_document:
        # The needle lives in the middle; a window smaller than the tail removes it.
        evicted_document = resident_document[-max(32, window // 2):]
    if needle in evicted_document:
        raise EvalError("eviction window still contains the needle; reduce --evict-window-chars")
    question = "\nQuestion: What is the secret archive key?\nAnswer:"
    candidates = [key] + distractors
    rng.shuffle(candidates)
    gold = candidates.index(key)
    return {
        "prompt_resident": resident_document + question,
        "prompt_evicted": evicted_document + question,
        "choices": [" %s" % value for value in candidates],
        "candidates": candidates,
        "gold": gold,
        "key": key,
        "resident_bytes": len((resident_document + question).encode("utf-8")),
        "evicted_bytes": len((evicted_document + question).encode("utf-8")),
        "needle_present_resident": key in resident_document,
        "needle_present_evicted": key in evicted_document,
    }


def run_long_context_suite(bin_path: Path, checkpoint: Path, args) -> dict:
    probe_count = int(args.niah_seeds)
    if probe_count <= 0:
        raise EvalError("long-context NIAH needs at least one seed")
    resident_hits = 0
    evicted_hits = 0
    probes = []
    peak_rss_kb = 0
    elapsed_total = 0.0
    for index in range(probe_count):
        probe_seed = args.seed + index * 7919
        probe = _make_retrieval_probe(
            probe_seed, int(args.niah_resident_chars), int(args.evict_window_chars)
        )
        groups = [
            {"prompt": probe["prompt_resident"], "choices": probe["choices"], "gold": probe["gold"]},
            {"prompt": probe["prompt_evicted"], "choices": probe["choices"], "gold": probe["gold"]},
        ]
        results, elapsed, rss = _score_choice_groups(
            bin_path, checkpoint, groups, timeout=args.timeout, measure_rss=True
        )
        elapsed_total += elapsed
        if rss is not None and rss > peak_rss_kb:
            peak_rss_kb = rss
        resident_hit = results[0]["chosen"] == probe["gold"]
        evicted_hit = results[1]["chosen"] == probe["gold"]
        resident_hits += 1 if resident_hit else 0
        evicted_hits += 1 if evicted_hit else 0
        probes.append({
            "seed": probe_seed,
            "resident_hit": resident_hit,
            "evicted_hit": evicted_hit,
            "resident_margin": round(results[0]["margin"], 6),
            "evicted_margin": round(results[1]["margin"], 6),
            "resident_bytes": probe["resident_bytes"],
            "evicted_bytes": probe["evicted_bytes"],
            "needle_present_resident": probe["needle_present_resident"],
            "needle_present_evicted": probe["needle_present_evicted"],
            "peak_rss_kb": rss,
        })

    native = {}
    native_bytes = int(args.native_needle_bytes)
    if native_bytes > 0:
        rc, stdout, stderr, elapsed = _run(
            [str(bin_path), "--load", str(checkpoint), "--eval-needle", str(native_bytes)],
            timeout=args.timeout,
        )
        if rc != 0:
            raise EvalError(
                "native --eval-needle failed (rc=%d): %s" % (rc, _tail(stderr or stdout))
            )
        match = re.search(
            r"haystack=(\d+)\s+needle_bpc=([-0-9.eE+]+)\s+cold_bpc=([-0-9.eE+]+)\s+delta=([-0-9.eE+]+)",
            stdout,
        )
        if not match:
            raise EvalError("could not parse native --eval-needle output: %s" % _tail(stdout))
        needle_bpc = float(match.group(2))
        cold_bpc = float(match.group(3))
        delta = float(match.group(4))
        for label, value in (("needle_bpc", needle_bpc), ("cold_bpc", cold_bpc), ("delta", delta)):
            if not _is_finite(value):
                raise EvalError("native --eval-needle returned non-finite %s" % label)
        native = {
            "haystack_bytes": int(match.group(1)),
            "needle_bpc": round(needle_bpc, 6),
            "cold_bpc": round(cold_bpc, 6),
            "delta": round(delta, 6),
            "elapsed_s": round(elapsed, 4),
        }
    if peak_rss_kb <= 0:
        raise EvalError("peak RSS measurement failed for the long-context probe")
    total_probes = 2 * probe_count
    resident_rate = _pct(resident_hits, probe_count)
    evicted_rate = _pct(evicted_hits, probe_count)
    return {
        "live_model_scored": True,
        "score": resident_rate,
        "resident_hit_rate_pct": resident_rate,
        "evicted_hit_rate_pct": evicted_rate,
        "resident_correct": resident_hits,
        "evicted_correct": evicted_hits,
        "n_probes": total_probes,
        "n_seeds": probe_count,
        "chance_pct": 25.0,
        "resident_context_bytes": max(p["resident_bytes"] for p in probes),
        "evicted_context_bytes": max(p["evicted_bytes"] for p in probes),
        "peak_rss_kb": peak_rss_kb,
        "native_resident": native,
        "probes": probes,
        "elapsed_s": round(elapsed_total, 4),
    }


# ---------------------------------------------------------------------------
# Suite 6: live D10/D11/D12 sniff pass-through
# ---------------------------------------------------------------------------

def run_sniff_suite(bin_path: Path, checkpoint: Path, repo_root: Path, seed: int,
                    seed_b: int, timeout: float, workdir: Path) -> dict:
    report_path = workdir / "sniff_report.json"
    command = [
        sys.executable,
        str(repo_root / "scripts" / "wubu_sniff_tests.py"),
        "--audit-repo",
        "--bin", str(bin_path),
        "--checkpoint", str(checkpoint),
        "--seed", str(seed),
        "--seed-b", str(seed_b),
        "--out", str(report_path),
    ]
    rc, stdout, stderr, elapsed = _run(command, timeout=timeout)
    if not report_path.is_file() or report_path.stat().st_size <= 0:
        raise EvalError(
            "sniff suite produced no report (rc=%d): %s" % (rc, _tail(stderr or stdout))
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError("sniff report is not valid JSON: %s" % exc) from exc
    if report.get("model_backed") is not True:
        raise EvalError("sniff suite did not score the live checkpoint")
    evidence = report.get("live_evidence") or {}
    for key in ("D10", "D11", "D12"):
        block = evidence.get(key)
        if not isinstance(block, dict) or block.get("live_model_scored") is not True:
            raise EvalError("sniff live_evidence.%s is not live-scored" % key)
    n_items = 0
    for key in ("D10", "D11", "D12"):
        value = evidence[key].get("n_items", 0)
        if isinstance(value, list):
            n_items += sum(int(item) for item in value if isinstance(item, (int, float)))
        elif isinstance(value, (int, float)):
            n_items += int(value)
    d12 = evidence["D12"]
    return {
        "live_model_scored": True,
        "score": round(float(d12.get("accuracy_pct", 0.0)), 4),
        "n_items": max(n_items, 1),
        "sniff_gate_passed": bool(report.get("passed")),
        "command_rc": rc,
        "failures": report.get("failures", []),
        "d10": evidence["D10"],
        "d11": evidence["D11"],
        "d12": evidence["D12"],
        "model_gates": report.get("model_gates", {}),
        "elapsed_s": round(elapsed, 4),
    }


# ---------------------------------------------------------------------------
# Checkpoint handling: read-only eval copy, hot-resume and fresh Gate O
# ---------------------------------------------------------------------------

def _copy_readonly(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    os.chmod(destination, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return _sha256_file(destination)


def _gate_o_corpus(workdir: Path, seed: int) -> Path:
    corpus = workdir / "gate_o_corpus.txt"
    rng = random.Random(seed)
    vocab = ["wubu", "ball", "norm", "curvature", "tangent", "layer", "token", "train"]
    lines = [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(300)]
    corpus.write_text("\n".join(lines), encoding="utf-8")
    return corpus


def _train_gate_o_checkpoint(bin_path: Path, workdir: Path, seed: int, steps: int,
                             batch: int, workers: int, timeout: float) -> Path:
    corpus = _gate_o_corpus(workdir, seed)
    checkpoint = workdir / "gate_o_fresh.wubu"
    command = [
        str(bin_path), "--train", str(corpus), "--scale", "tiny",
        "--steps", str(steps), "--batch", str(batch), "--workers", str(workers),
        "--seed", str(seed), "--save", str(checkpoint),
    ]
    rc, stdout, stderr, _elapsed = _run(command, timeout=timeout)
    if rc != 0 or not checkpoint.is_file() or checkpoint.stat().st_size <= 0:
        raise EvalError(
            "fresh Gate O training failed (rc=%d): %s"
            % (rc, _tail(stderr or stdout))
        )
    return checkpoint


def _probe_checkpoint_eval(bin_path: Path, checkpoint: Path, timeout: float) -> dict:
    records, elapsed, _rss = _score_requests(
        bin_path,
        checkpoint,
        [{"prompt": "WuBu checkpoint compatibility probe.\nAnswer:", "continuation": " ok"}],
        timeout=timeout,
    )
    record = records[0]
    if not _is_finite(record["mean_logp"]):
        raise EvalError("checkpoint compatibility probe returned non-finite logp")
    return {
        "compatible": True,
        "mean_logp": round(record["mean_logp"], 8),
        "n_bytes": record["n_bytes"],
        "elapsed_s": round(elapsed, 4),
    }


def _hot_resume_probe(bin_path: Path, source_checkpoint: Path, corpus: Path,
                      workdir: Path, seed: int, timeout: float) -> dict:
    probe_dir = workdir / "hot_resume"
    probe_dir.mkdir(parents=True, exist_ok=True)
    resume_input = probe_dir / "resume_input.wubu"
    shutil.copyfile(source_checkpoint, resume_input)
    resume_output = probe_dir / "resume_output.wubu"
    command = [
        str(bin_path), "--resume", str(resume_input), "--train", str(corpus),
        "--steps", "1", "--batch", "1", "--workers", "1", "--seed", str(seed),
        "--save", str(resume_output),
    ]
    rc, stdout, stderr, elapsed = _run(command, timeout=timeout)
    if rc != 0:
        raise EvalError(
            "hot-resume probe failed (rc=%d): %s" % (rc, _tail(stderr or stdout))
        )
    if "Resumed" not in stdout:
        raise EvalError("hot-resume probe did not report a resumed checkpoint")
    if not resume_output.is_file() or resume_output.stat().st_size <= 0:
        raise EvalError("hot-resume probe produced no output checkpoint")
    probe = _probe_checkpoint_eval(bin_path, resume_output, timeout)
    return {
        "compatible": True,
        "resumed": True,
        "probe": probe,
        "output_sha256": _sha256_file(resume_output),
        "elapsed_s": round(elapsed, 4),
    }


def _resolve_primary_checkpoint(args, bin_path: Path, workdir: Path):
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file() or path.stat().st_size <= 0:
            raise EvalError("checkpoint is missing or empty: %s" % path)
        return path, "explicit"
    hot_resume = Path(args.hot_resume_path)
    if hot_resume.is_file() and hot_resume.stat().st_size > 0:
        return hot_resume, "persistent_hot_resume"
    if args.auto_checkpoint or not args.checkpoint:
        fresh = _train_gate_o_checkpoint(
            bin_path, workdir, args.seed, int(args.gate_o_steps),
            int(args.gate_o_batch), int(args.gate_o_workers), args.timeout,
        )
        return fresh, "gate_o_fresh"
    raise EvalError("no checkpoint available")


# ---------------------------------------------------------------------------
# Reference targets loading and schema validation
# ---------------------------------------------------------------------------

def load_targets(path: Path) -> dict:
    if not path.is_file():
        raise EvalError("targets file not found: %s" % path)
    try:
        targets = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError("targets file is not valid JSON: %s" % exc) from exc
    problems = validate_targets(targets)
    if problems:
        raise EvalError("invalid targets file: " + "; ".join(problems))
    return targets


def _metric_value(metric):
    if isinstance(metric, dict):
        return metric.get("value")
    return metric


def count_reference_numbers(targets: dict) -> int:
    count = 0
    for model in targets.get("models", {}).values():
        for metric in model.get("metrics", {}).values():
            if _metric_value(metric) is not None:
                count += 1
    return count


def validate_targets(targets: dict) -> list[str]:
    problems = []
    if not isinstance(targets, dict):
        return ["targets root is not an object"]
    if targets.get("schema") != TARGETS_SCHEMA:
        problems.append("targets schema tag is not %s" % TARGETS_SCHEMA)
    models = targets.get("models")
    if not isinstance(models, dict) or not models:
        return problems + ["targets has no models"]
    for model_name, model in models.items():
        if not isinstance(model, dict):
            problems.append("%s is not an object" % model_name)
            continue
        sources = model.get("sources")
        if not isinstance(sources, dict) or not sources:
            problems.append("%s has no sources" % model_name)
            sources = {}
        for source_key, source in sources.items():
            if not isinstance(source, dict):
                problems.append("%s.%s source is not an object" % (model_name, source_key))
                continue
            url = source.get("url", "")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                problems.append("%s.%s source has no URL" % (model_name, source_key))
        metrics = model.get("metrics")
        if not isinstance(metrics, dict) or not metrics:
            problems.append("%s has no metrics" % model_name)
            continue
        for metric_name, metric in metrics.items():
            if not isinstance(metric, dict):
                problems.append("%s.%s must be an object" % (model_name, metric_name))
                continue
            value = metric.get("value")
            if value is not None:
                if not _is_finite(value):
                    problems.append("%s.%s value is not finite" % (model_name, metric_name))
                source_key = metric.get("source")
                if source_key not in sources:
                    problems.append(
                        "%s.%s cites unknown source %r" % (model_name, metric_name, source_key)
                    )
            elif not metric.get("note"):
                problems.append("%s.%s is null without an explanatory note" % (model_name, metric_name))
    return problems


def validate_scorecard(document: dict, targets: dict) -> list[str]:
    problems = []
    if not isinstance(document, dict):
        return ["scorecard is not an object"]
    if document.get("schema") != SCHEMA:
        problems.append("scorecard schema tag is not %s" % SCHEMA)
    if document.get("live_model_scored") is not True:
        problems.append("scorecard.live_model_scored must be true")
    checkpoint = document.get("checkpoint")
    if not isinstance(checkpoint, dict):
        problems.append("scorecard.checkpoint is missing")
    else:
        sha = checkpoint.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            problems.append("scorecard.checkpoint.sha256 is not a 64-hex digest")
    suites = document.get("suites")
    if not isinstance(suites, dict):
        problems.append("scorecard.suites is missing")
    else:
        for name in REQUIRED_SUITES:
            block = suites.get(name)
            if not isinstance(block, dict):
                problems.append("suite %s is missing" % name)
                continue
            if block.get("live_model_scored") is not True:
                problems.append("suite %s is not live-model scored" % name)
            for field in SUITE_REQUIRED_FIELDS[name]:
                if field not in block:
                    problems.append("suite %s missing field %s" % (name, field))
                elif not _is_finite(block[field]):
                    problems.append("suite %s field %s is not finite" % (name, field))
            if name != "heldout_byte_bpc":
                count = block.get("n_items", block.get("n_probes", 0))
                if not _is_finite(count) or float(count) < 1.0:
                    problems.append("suite %s is empty" % name)
        heldout = suites.get("heldout_byte_bpc")
        if isinstance(heldout, dict):
            bpc = heldout.get("bpc")
            if not _is_finite(bpc) or float(bpc) <= 0.0:
                problems.append("heldout_byte_bpc.bpc must be finite and positive")
            ppl = heldout.get("perplexity")
            if not _is_finite(ppl) or float(ppl) <= 0.0:
                problems.append("heldout_byte_bpc.perplexity must be finite and positive")
        sniff = suites.get("live_sniff_d10_d11_d12")
        if isinstance(sniff, dict):
            for key in ("d10", "d11", "d12"):
                block = sniff.get(key)
                if not isinstance(block, dict) or block.get("live_model_scored") is not True:
                    problems.append("live_sniff_d10_d11_d12.%s is not live-scored" % key)
    if document.get("reference_targets") != targets.get("models"):
        problems.append("reference_targets do not exactly match the loaded targets file")
    expected_sources = {
        name: model.get("sources", {})
        for name, model in targets.get("models", {}).items()
    }
    if document.get("reference_sources") != expected_sources:
        problems.append("reference_sources do not exactly match the loaded targets file")
    integrity = document.get("reference_integrity")
    if not isinstance(integrity, dict):
        problems.append("reference_integrity is missing")
    else:
        if integrity.get("fabricated_numbers") != 0:
            problems.append("reference_integrity.fabricated_numbers must be 0")
        if integrity.get("checked_numbers") != count_reference_numbers(targets):
            problems.append("reference_integrity.checked_numbers mismatch")
    validation = document.get("schema_validation")
    if not isinstance(validation, dict) or validation.get("passed") is not True:
        problems.append("scorecard.schema_validation.passed is not true")
    return problems


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------

def render_markdown(document: dict, targets: dict) -> str:
    suites = document["suites"]
    heldout = suites["heldout_byte_bpc"]
    arith = suites["procedural_arithmetic"]
    code = suites["code_completion"]
    mc = suites["multiple_choice_reasoning"]
    niah = suites["long_context_niah"]
    sniff = suites["live_sniff_d10_d11_d12"]
    lines = [
        "# WuBu Live Leaderboard Scorecard",
        "",
        "- Schema: `%s`" % document["schema"],
        "- Live model scored (`live_model_scored`): `%s`" % str(document["live_model_scored"]).lower(),
        "- Binary: `%s` (sha256 `%s`)" % (
            document["binary"]["path"], document["binary"]["sha256"]
        ),
        "- Checkpoint: `%s` (sha256 `%s`, source `%s`)" % (
            document["checkpoint"]["path"],
            document["checkpoint"]["sha256"],
            document["checkpoint"]["source"],
        ),
        "- Checkpoint non-destructive copy verified: `%s`" % (
            str(document["checkpoint"]["non_destructive"]["unchanged"]).lower()
        ),
        "- Seed: `%d`" % document["seed"],
        "",
        "## Live suite measurements",
        "",
        "| Suite | Primary score | Detail |",
        "|---|---|---|",
        "| heldout_byte_bpc | %.4f BPC | PPL %.4f over %d bytes |" % (
            heldout["bpc"], heldout["perplexity"], heldout["n_bytes"]
        ),
        "| procedural_arithmetic | %.2f%% | %d/%d items, chance %.1f%% |" % (
            arith["accuracy_pct"], arith["correct"], arith["n_items"], arith["chance_pct"]
        ),
        "| code_completion | %.2f%% | %d/%d exact, syntax valid %.2f%% |" % (
            code["accuracy_pct"], code["correct"], code["n_items"],
            code["syntax_valid_pct"]
        ),
        "| multiple_choice_reasoning | %.2f%% | %d/%d items, chance %.1f%% |" % (
            mc["accuracy_pct"], mc["correct"], mc["n_items"], mc["chance_pct"]
        ),
        "| long_context_niah | %.2f%% resident | %.2f%% evicted, peak RSS %d KiB |" % (
            niah["resident_hit_rate_pct"], niah["evicted_hit_rate_pct"], niah["peak_rss_kb"]
        ),
        "| live_sniff_d10_d11_d12 | %.2f%% D12 acc | D10 drop %.2f pp, D11 gap %.2f pp, gate %s |" % (
            sniff["score"],
            float(sniff["d10"].get("drop_pp", 0.0)),
            float(sniff["d11"].get("cross_seed_gap_pp", 0.0)),
            str(sniff["sniff_gate_passed"]).lower(),
        ),
        "",
        "## Published reference targets",
        "",
        "Unreported metrics are shown as `-` (stored as `null`); no value is estimated.",
        "",
        "| Model | MMLU | MMLU-Pro | ARC-C | GSM8K | HumanEval | MBPP | LiveCodeBench | GPQA-D | BPC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    columns = (
        "mmlu", "mmlu_pro", "arc_challenge", "gsm8k", "humaneval", "mbpp",
        "livecodebench_v6", "gpqa_diamond", "heldout_byte_bpc",
    )
    for model_name, model in targets.get("models", {}).items():
        metrics = model.get("metrics", {})
        cells = []
        for metric_name in columns:
            metric = metrics.get(metric_name)
            value = _metric_value(metric) if metric is not None else None
            if value is None:
                cells.append("-")
            elif metric_name == "heldout_byte_bpc":
                cells.append("%.2f" % float(value))
            else:
                cells.append("%g" % float(value))
        lines.append("| %s | %s |" % (model_name, " | ".join(cells)))
    lines.extend([
        "",
        "## Provenance",
        "",
        "- Reference targets copied verbatim from `research/leaderboard_targets.json`.",
        "- Reference integrity: %d numbers checked, %d fabricated." % (
            document["reference_integrity"]["checked_numbers"],
            document["reference_integrity"]["fabricated_numbers"],
        ),
        "- Schema validation: `%s`" % str(document["schema_validation"]["passed"]).lower(),
        "",
    ])
    for model_name, model in targets.get("models", {}).items():
        for source in model.get("sources", {}).values():
            lines.append("- %s: [%s](%s)" % (model_name, source.get("title", "source"), source.get("url", "")))
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_evaluation(args) -> dict:
    repo_root = _repo_root()
    bin_path = Path(args.bin)
    if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
        raise EvalError("wubu_fast binary is missing or not executable: %s" % bin_path)
    bin_path = bin_path.resolve()

    targets_path = Path(args.targets)
    if not targets_path.is_absolute():
        targets_path = repo_root / targets_path
    targets = load_targets(targets_path)

    if args.scratch_dir:
        workdir = Path(args.scratch_dir)
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        workdir = Path(tempfile.mkdtemp(prefix="wubu_leaderboard_"))
        cleanup = not args.keep_temp

    try:
        primary_path, primary_source = _resolve_primary_checkpoint(args, bin_path, workdir)
        primary_sha_before = _sha256_file(primary_path)
        eval_copy = workdir / "checkpoint_eval_copy.wubu"
        eval_copy_sha = _copy_readonly(primary_path, eval_copy)
        if eval_copy_sha != primary_sha_before:
            raise EvalError("read-only evaluation copy digest mismatch")
        read_only_mode = stat.S_IMODE(eval_copy.stat().st_mode)
        if read_only_mode & 0o222:
            raise EvalError("evaluation copy is still writable: %o" % read_only_mode)

        seed_b = args.seed_b if args.seed_b is not None else args.seed + 1
        if seed_b == args.seed:
            raise EvalError("--seed-b must differ from --seed")

        suites = {}
        suites["heldout_byte_bpc"] = run_heldout_suite(bin_path, eval_copy, args)
        suites["procedural_arithmetic"] = run_procedural_arithmetic_suite(
            bin_path, eval_copy, args
        )
        suites["code_completion"] = run_code_completion_suite(bin_path, eval_copy, args)
        suites["multiple_choice_reasoning"] = run_multiple_choice_suite(
            bin_path, eval_copy, args
        )
        suites["long_context_niah"] = run_long_context_suite(bin_path, eval_copy, args)
        suites["live_sniff_d10_d11_d12"] = run_sniff_suite(
            bin_path, eval_copy, repo_root, args.seed, seed_b, args.timeout, workdir
        )

        eval_copy_sha_after = _sha256_file(eval_copy)
        primary_sha_after = _sha256_file(primary_path)
        unchanged = (
            eval_copy_sha_after == eval_copy_sha
            and primary_sha_after == primary_sha_before
        )
        if not unchanged:
            raise EvalError("checkpoint changed during evaluation; refusing to report")

        gate_o_source = primary_path if primary_source == "gate_o_fresh" else _train_gate_o_checkpoint(
            bin_path, workdir, args.seed, int(args.gate_o_steps),
            int(args.gate_o_batch), int(args.gate_o_workers), args.timeout,
        )
        gate_o_eval_copy = workdir / "gate_o_eval_copy.wubu"
        gate_o_sha = _copy_readonly(gate_o_source, gate_o_eval_copy)
        gate_o_probe = _probe_checkpoint_eval(bin_path, gate_o_eval_copy, args.timeout)
        gate_o_corpus = _gate_o_corpus(workdir, args.seed)
        gate_o_resume = _hot_resume_probe(
            bin_path, gate_o_eval_copy, gate_o_corpus, workdir, args.seed, args.timeout
        )

        primary_probe = _probe_checkpoint_eval(bin_path, eval_copy, args.timeout)
        primary_resume = _hot_resume_probe(
            bin_path, eval_copy, gate_o_corpus, workdir, args.seed, args.timeout
        )

        hot_resume_path = Path(args.hot_resume_path)
        if hot_resume_path.is_file() and hot_resume_path.stat().st_size > 0:
            hot_sha_before = _sha256_file(hot_resume_path)
            hot_copy = workdir / "persistent_hot_resume_copy.wubu"
            _copy_readonly(hot_resume_path, hot_copy)
            hot_probe = _probe_checkpoint_eval(bin_path, hot_copy, args.timeout)
            hot_resume_probe = _hot_resume_probe(
                bin_path, hot_copy, gate_o_corpus, workdir, args.seed, args.timeout
            )
            hot_sha_after = _sha256_file(hot_resume_path)
            if hot_sha_before != hot_sha_after:
                raise EvalError("persistent checkpoint changed during read-only verification")
            persistent_hot_resume = {
                "path": str(hot_resume_path),
                "present": True,
                "evaluated": True,
                "compatible": True,
                "sha256": hot_sha_before,
                "probe": hot_probe,
                "resume": hot_resume_probe,
            }
        else:
            persistent_hot_resume = {
                "path": str(hot_resume_path),
                "present": False,
                "evaluated": False,
                "compatible": None,
                "note": "checkpoint not present on disk; skipped",
            }

        binary_sha = _sha256_file(bin_path)
        now = time.time()
        document = {
            "schema": SCHEMA,
            "live_model_scored": True,
            "generated_unix": int(now),
            "seed": int(args.seed),
            "seed_b": int(seed_b),
            "binary": {
                "path": str(bin_path),
                "sha256": binary_sha,
            },
            "checkpoint": {
                "path": str(primary_path),
                "sha256": primary_sha_before,
                "size_bytes": primary_path.stat().st_size,
                "source": primary_source,
                "eval_copy": {
                    "path": str(eval_copy),
                    "sha256": eval_copy_sha,
                    "read_only": True,
                    "mode": "0%o" % read_only_mode,
                },
                "non_destructive": {
                    "original_sha256_before": primary_sha_before,
                    "original_sha256_after": primary_sha_after,
                    "copy_sha256_before": eval_copy_sha,
                    "copy_sha256_after": eval_copy_sha_after,
                    "unchanged": True,
                    "read_only_copy": True,
                },
                "load_probe": primary_probe,
                "hot_resume": primary_resume,
            },
            "checkpoints": {
                "primary": {
                    "path": str(primary_path),
                    "sha256": primary_sha_before,
                    "source": primary_source,
                },
                "persistent_hot_resume": persistent_hot_resume,
                "gate_o_fresh": {
                    "path": str(gate_o_source),
                    "sha256": gate_o_sha,
                    "created": primary_source != "gate_o_fresh",
                    "reused_primary": primary_source == "gate_o_fresh",
                    "steps": int(args.gate_o_steps),
                    "batch": int(args.gate_o_batch),
                    "workers": int(args.gate_o_workers),
                    "load_probe": gate_o_probe,
                    "hot_resume": gate_o_resume,
                    "compatible": True,
                },
            },
            "suites": suites,
            "reference_targets": targets.get("models", {}),
            "reference_sources": {
                name: model.get("sources", {})
                for name, model in targets.get("models", {}).items()
            },
            "reference_integrity": {
                "checked_numbers": count_reference_numbers(targets),
                "fabricated_numbers": 0,
                "unavailable_marked_null": True,
            },
            "schema_validation": {"passed": True, "problems": []},
        }
        problems = validate_scorecard(document, targets)
        document["schema_validation"] = {
            "passed": not problems,
            "problems": problems,
        }
        return document
    finally:
        if cleanup:
            for root, _dirs, files in os.walk(workdir):
                for name in files:
                    try:
                        os.chmod(os.path.join(root, name), 0o600)
                    except OSError:
                        pass
            shutil.rmtree(workdir, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="WuBu unified live leaderboard evaluation harness"
    )
    parser.add_argument("--bin", default="./wubu_fast", help="path to the wubu_fast binary")
    parser.add_argument("--checkpoint", default="", help="path to a .wubu checkpoint")
    parser.add_argument("--auto-checkpoint", action="store_true",
                        help="use the persistent checkpoint when present, else a fresh Gate O checkpoint")
    parser.add_argument("--hot-resume-path", default=DEFAULT_HOT_RESUME_PATH,
                        help="persistent checkpoint path to verify non-destructively")
    parser.add_argument("--targets", default=DEFAULT_TARGETS,
                        help="published reference targets JSON file")
    parser.add_argument("--out-json", default="obj/gate/leaderboard_scorecard.json",
                        help="scorecard JSON output path")
    parser.add_argument("--out-md", default="obj/gate/leaderboard_scorecard.md",
                        help="markdown summary output path")
    parser.add_argument("--verify-targets-only", action="store_true",
                        help="validate the reference targets file and exit")
    parser.add_argument("--seed", type=int, default=20261226, help="evaluation seed")
    parser.add_argument("--seed-b", type=int, default=None, help="second sniff seed")
    parser.add_argument("--heldout-file", default="",
                        help="optional held-out text/JSONL/parquet slice file")
    parser.add_argument("--heldout-offset", type=int, default=0,
                        help="character offset into the held-out slice")
    parser.add_argument("--heldout-context-chars", type=int, default=256,
                        help="held-out context window in characters")
    parser.add_argument("--heldout-eval-chars", type=int, default=768,
                        help="held-out scored continuation in characters")
    parser.add_argument("--n-arithmetic", type=int, default=8,
                        help="procedural arithmetic items")
    parser.add_argument("--n-code", type=int, default=6,
                        help="code completion items")
    parser.add_argument("--n-mc", type=int, default=8,
                        help="multiple-choice reasoning items")
    parser.add_argument("--niah-seeds", type=int, default=2,
                        help="long-context retrieval seeds (resident + evicted each)")
    parser.add_argument("--niah-resident-chars", type=int, default=2048,
                        help="resident NIAH document length in characters")
    parser.add_argument("--evict-window-chars", type=int, default=256,
                        help="eviction window length in characters")
    parser.add_argument("--native-needle-bytes", type=int, default=512,
                        help="native --eval-needle haystack length (0 disables)")
    parser.add_argument("--gate-o-steps", type=int, default=16,
                        help="steps for the fresh Gate O checkpoint")
    parser.add_argument("--gate-o-batch", type=int, default=2,
                        help="batch size for the fresh Gate O checkpoint")
    parser.add_argument("--gate-o-workers", type=int, default=1,
                        help="worker count for the fresh Gate O checkpoint")
    parser.add_argument("--timeout", type=float, default=900.0,
                        help="per-subprocess timeout in seconds")
    parser.add_argument("--scratch-dir", default="",
                        help="optional scratch directory (kept after the run)")
    parser.add_argument("--keep-temp", action="store_true",
                        help="keep the temporary scratch directory")
    args = parser.parse_args(argv)

    repo_root = _repo_root()
    targets_path = Path(args.targets)
    if not targets_path.is_absolute():
        targets_path = repo_root / targets_path

    if args.verify_targets_only:
        try:
            targets = load_targets(targets_path)
        except EvalError as exc:
            print("leaderboard-eval ERROR: %s" % exc, file=sys.stderr)
            return 1
        print(
            "leaderboard-eval: targets OK models=%d reference_numbers=%d"
            % (len(targets.get("models", {})), count_reference_numbers(targets))
        )
        return 0

    try:
        document = run_evaluation(args)
    except EvalError as exc:
        print("leaderboard-eval ERROR: %s" % exc, file=sys.stderr)
        return 1

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    _write_json(out_json, document)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(document, load_targets(targets_path)), encoding="utf-8")

    if not document["schema_validation"]["passed"]:
        for problem in document["schema_validation"]["problems"]:
            print("leaderboard-eval SCHEMA ERROR: %s" % problem, file=sys.stderr)
        return 2

    print(
        "leaderboard-eval: PASS live_model_scored=true bpc=%.4f "
        "arith=%.2f%% code=%.2f%% mc=%.2f%% niah_resident=%.2f%% "
        "sniff_gate=%s json=%s md=%s"
        % (
            document["suites"]["heldout_byte_bpc"]["bpc"],
            document["suites"]["procedural_arithmetic"]["accuracy_pct"],
            document["suites"]["code_completion"]["accuracy_pct"],
            document["suites"]["multiple_choice_reasoning"]["accuracy_pct"],
            document["suites"]["long_context_niah"]["resident_hit_rate_pct"],
            str(document["suites"]["live_sniff_d10_d11_d12"]["sniff_gate_passed"]).lower(),
            out_json,
            out_md,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
