#!/usr/bin/env python3
"""Held-out context-gain evaluation for the WuBu G7 1M-context design.

Measures, for a treatment checkpoint (long-range memory path on) and a
matched control (same seed / steps / tokens / params except the memory path):

1. **Retrieval accuracy and answer BPC vs. available context.**  A fixed
   key/value question is placed after a body of haystack bytes that grows
   over ``--lengths``; the needle always sits ``--tail-bytes`` before the
   question.  Every scored answer is therefore identical in content and
   length, and only the amount of context available to the model changes.
   4-way accuracy uses the real ``--eval-logprobs`` path (chance = 0.25)
   and a one-sided binomial p-value is recomputed here.
2. **Carry-eval BPC curve** on a held-out byte stream at several token
   budgets (``--eval-carry --eval-carry-tokens``).
3. **Memory per token** measured as peak RSS across carry-eval lengths, with an
   OLS slope (and R^2) over the measured points. A 1,048,576-token projection
   is reported only when the fit is measurable (>= 3 points, positive slope,
   R^2 >= 0.5); otherwise it is ``None``.

Numbers are written as a ``wubu.context_gain/1`` JSON document.  Nothing is
marked as a pass: a target is met only when the measured treatment beats the
matched control and chance at p < 0.05.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from wubu_longctx_train import (  # noqa: E402
    KEY_TEMPLATE,
    NEEDLE_TEMPLATE,
    VALUE_TEMPLATE,
    _filler,
)

CHANCE_4WAY = 0.25
CTX_1M = 1048576


def binomial_upper_tail(correct: int, n: int, chance: float) -> float:
    if n <= 0:
        return 1.0
    total = 0.0
    for k in range(max(0, correct), n + 1):
        total += math.comb(n, k) * (chance ** k) * ((1.0 - chance) ** (n - k))
    return min(1.0, max(0.0, total))


def build_item(rng: random.Random, context_bytes: int, tail_bytes: int,
               keep_needle: bool = True, task: str = "longctx") -> dict:
    if task == "dense":
        key = rng.choice("abcdefgh")
        value = rng.choice("0123456789")
        tail = _filler(rng, max(0, context_bytes))
        needle = ("K=%sV=%s. " % (key, value)) if keep_needle else ""
        body = needle + tail
        prompt = body + (" Q%s?A:" % key)
        return {"key": key, "value": value, "prompt": prompt,
                "context_bytes": len(body)}
    if task == "easy":
        key = rng.choice("abcdefgh")
        value = rng.choice("0123456789")
        head = _filler(rng, max(0, context_bytes - tail_bytes))
        tail = _filler(rng, tail_bytes)
        needle = (" K=%s V=%s. " % (key, value)) if keep_needle else ""
        body = head + needle + tail
        prompt = body + ("Q %s? A: " % key)
        return {"key": key, "value": value, "prompt": prompt,
                "context_bytes": len(body)}
    key = KEY_TEMPLATE % rng.randint(0, 999999)
    value = VALUE_TEMPLATE % rng.randint(0, 999999)
    # The filler body before the needle grows with context_bytes; the tail
    # between needle and question stays fixed so the retrieval distance is
    # constant across the sweep.
    head = _filler(rng, max(0, context_bytes - tail_bytes))
    tail = _filler(rng, tail_bytes)
    needle = (NEEDLE_TEMPLATE % (key, value)) if keep_needle else ""
    body = head + needle + tail
    prompt = body + ("\nQuestion: What is the secret for archive %s?\nAnswer: " % key)
    return {"key": key, "value": value, "prompt": prompt,
            "context_bytes": len(body)}


def build_items(seed: int, length: int, n: int, tail_bytes: int,
                keep_needle: bool = True, task: str = "longctx") -> list[dict]:
    # The seed must not depend on keep_needle: the no-context control has to
    # share keys, values and filler with the treatment and differ only by the
    # needle sentence.
    rng = random.Random(seed ^ (length * 2654435761))
    return [build_item(rng, length, tail_bytes, keep_needle, task)
            for _ in range(n)]


def _candidates(rng: random.Random, value: str, task: str) -> list[str]:
    if task in ("easy", "dense"):
        pool = [d for d in "0123456789" if d != value]
        return [value] + rng.sample(pool, 3)
    distractors = set()
    while len(distractors) < 3:
        cand = VALUE_TEMPLATE % rng.randint(0, 999999)
        if cand != value:
            distractors.add(cand)
    return [value] + sorted(distractors)


def run_logprobs(binary: str, ckpt: str, rows: list[dict],
                 timeout: float) -> list[dict]:
    payload = "\n".join(
        json.dumps({"prompt": row["prompt"], "continuation": row["continuation"]})
        for row in rows
    ) + "\n"
    proc = subprocess.run(
        [binary, "--eval-logprobs", ckpt, "--stdin-jsonl"],
        input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=timeout, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("eval-logprobs failed rc=%d: %s"
                           % (proc.returncode, proc.stderr[-500:]))
    out = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        out.append(json.loads(line))
    if len(out) != len(rows):
        raise RuntimeError("eval-logprobs returned %d rows for %d inputs"
                           % (len(out), len(rows)))
    return out


def score_choices(rows: list[dict], scored: list[dict], n: int) -> dict:
    """Score ``n`` four-way multiple-choice rows against logprob results.

    Each row group of four contains exactly one ``correct`` option; the model
    picks the option with the highest ``sum_logp``. Returns argmax accuracy,
    the one-sided binomial p-value against ``CHANCE_4WAY`` and the per-item
    BPC of the correct answer given the context.
    """
    correct = 0
    bpc_nll = 0.0
    for i in range(n):
        group = scored[i * 4:(i + 1) * 4]
        best = max(range(4), key=lambda j: group[j]["sum_logp"])
        if rows[i * 4 + best]["correct"]:
            correct += 1
        for j in range(4):
            if rows[i * 4 + j]["correct"]:
                bpc_nll += -group[j]["mean_logp"] / math.log(2.0)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "p_value": binomial_upper_tail(correct, n, CHANCE_4WAY),
        "answer_bpc": bpc_nll / n if n else float("nan"),
    }


def fit_memory_projection(points: list[tuple[int, int]],
                          min_points: int = 3,
                          min_r2: float = 0.5) -> dict:
    """Ordinary least squares fit of peak RSS (KiB) against carry-eval tokens.

    A two-endpoint extrapolation over 1,048,576 tokens turns a flat or noisy
    RSS curve into an arbitrary (even negative) number, so the 1M projection
    is only reported when at least ``min_points`` points exist, the fitted
    per-token slope is positive and the fit explains the data (R^2 >=
    ``min_r2``). Otherwise ``measurable`` is ``False`` and the projected value
    is ``None``. The fitted slope, its standard error and R^2 are always
    reported next to the measured points.
    """
    pts = sorted((int(t), int(r)) for t, r in points)
    out = {
        "n_points": len(pts),
        "measurable": False,
        "slope_kb_per_token": None,
        "slope_bytes_per_token": None,
        "slope_se_bytes_per_token": None,
        "r2": None,
        "projected_rss_bytes_1m": None,
        "projected_rss_std_bytes_1m": None,
    }
    if len(pts) < max(2, min_points):
        out["reason"] = "insufficient_points"
        return out
    xs = [float(t) for t, _ in pts]
    ys = [float(r) for _, r in pts]
    n = len(pts)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    syy = sum((y - mean_y) ** 2 for y in ys)
    if sxx <= 0.0:
        out["reason"] = "degenerate_tokens"
        return out
    slope_kb = sxy / sxx
    intercept_kb = mean_y - slope_kb * mean_x
    sse = sum((y - (intercept_kb + slope_kb * x)) ** 2
              for x, y in zip(xs, ys))
    r2 = 1.0 - sse / syy if syy > 0.0 else 0.0
    slope_se_kb = math.sqrt(sse / (n - 2) / sxx) if n > 2 else None
    out.update({
        "slope_kb_per_token": slope_kb,
        "slope_bytes_per_token": slope_kb * 1024.0,
        "slope_se_bytes_per_token": (slope_se_kb * 1024.0
                                     if slope_se_kb is not None else None),
        "r2": r2,
    })
    if slope_kb <= 0.0:
        out["reason"] = "non_positive_slope"
        return out
    if r2 < min_r2:
        out["reason"] = "low_r2"
        return out
    projected_kb = intercept_kb + slope_kb * CTX_1M
    out["measurable"] = True
    out["projected_rss_bytes_1m"] = projected_kb * 1024.0
    if slope_se_kb is not None:
        out["projected_rss_std_bytes_1m"] = (
            slope_se_kb * abs(CTX_1M - mean_x) * 1024.0)
    return out


def build_choice_rows(items: list[dict], seed: int, task: str) -> list[dict]:
    """Build the four candidate rows per item with a seed-only RNG so the
    treatment and no-needle control share the same candidate set."""
    rng = random.Random(seed ^ 0x1234)
    rows = []
    for item in items:
        cands = _candidates(rng, item["value"], task)
        rng.shuffle(cands)
        for cand in cands:
            rows.append({"prompt": item["prompt"], "continuation": cand,
                         "correct": bool(cand == item["value"])})
    return rows


def score_retrieval(binary: str, ckpt: str, length: int, n: int,
                    tail_bytes: int, seed: int, timeout: float,
                    task: str = "longctx") -> dict:
    items = build_items(seed, length, n, tail_bytes, keep_needle=True, task=task)
    rows = build_choice_rows(items, seed, task)
    scored = run_logprobs(binary, ckpt, rows, timeout)
    out = score_choices(rows, scored, n)
    out["context_bytes"] = length
    return out


def run_carry(binary: str, ckpt: str, val_path: str, tokens: int,
              timeout: float) -> dict:
    # Measure the child's own peak RSS in a fresh wrapper so RUSAGE_CHILDREN
    # reports this run only.
    code = (
        "import resource,subprocess,sys\n"
        "p=subprocess.run(sys.argv[1:],capture_output=True,text=True,errors='replace')\n"
        "r=resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "print(p.returncode, r.ru_maxrss, repr(p.stdout), repr(p.stderr))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, binary, "--load", ckpt, "--val", val_path,
         "--eval-carry", "--eval-carry-tokens", str(tokens)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=timeout, check=False,
    )
    parts = proc.stdout.strip().split(" ", 2)
    if len(parts) < 3:
        raise RuntimeError("carry wrapper failed: %s / %s"
                           % (proc.stdout[-300:], proc.stderr[-300:]))
    rc = int(parts[0])
    maxrss_kb = int(parts[1])
    child_stdout = eval(parts[2]) if len(parts) == 3 else ""
    if rc != 0:
        raise RuntimeError("carry eval rc=%d: %s" % (rc, child_stdout[-300:]))
    bpc = None
    for line in child_stdout.splitlines():
        if "CARRY-EVAL" in line and "(" in line and " BPC" in line:
            try:
                bpc = float(line.split("(")[1].split(" BPC")[0])
            except ValueError:
                pass
    return {"tokens": tokens, "bpc": bpc, "maxrss_kb": maxrss_kb}


def evaluate(binary: str, ckpt: str, args) -> dict:
    task = args.task
    retrieval = []
    for length in args.lengths:
        retrieval.append(score_retrieval(binary, ckpt, length, args.examples,
                                         args.tail_bytes, args.seed,
                                         args.timeout, task))
    # No-context control: identical questions but the needle sentence is
    # removed from the prompt.
    no_ne = []
    for length in args.lengths:
        items = build_items(args.seed, length, args.examples,
                            args.tail_bytes, keep_needle=False, task=task)
        rows = build_choice_rows(items, args.seed, task)
        scored = run_logprobs(binary, ckpt, rows, args.timeout)
        scored_none = score_choices(rows, scored, args.examples)
        scored_none["context_bytes"] = length
        scored_none["needle_removed"] = True
        no_ne.append(scored_none)

    carry = []
    mem = []
    if args.val_file:
        for tokens in args.carry_lengths:
            entry = run_carry(binary, ckpt, args.val_file, tokens, args.timeout)
            carry.append(entry)
        pts = sorted((c["tokens"], c["maxrss_kb"]) for c in carry)
        mem = [{"tokens": t, "maxrss_kb": r, "maxrss_bytes": r * 1024}
               for t, r in pts]
        mem_meta = fit_memory_projection(pts)
    else:
        mem_meta = {}
    return {"retrieval": retrieval, "no_needle_control": no_ne,
            "carry": carry, "memory": mem, "memory_projection": mem_meta}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default="./wubu_fast")
    parser.add_argument("--treatment", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--lengths", default="128,256,512,1024")
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--tail-bytes", type=int, default=96)
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--val-file", default="")
    parser.add_argument("--task", choices=("longctx", "easy", "dense"),
                        default="longctx")
    parser.add_argument("--carry-lengths", default="256,512,1024,2048")
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    args.lengths = [int(v) for v in args.lengths.split(",") if v]
    args.carry_lengths = [int(v) for v in args.carry_lengths.split(",") if v]

    report = {
        "schema": "wubu.context_gain/1",
        "seed": args.seed,
        "examples_per_length": args.examples,
        "tail_bytes": args.tail_bytes,
        "chance": CHANCE_4WAY,
        "treatment": {"checkpoint": args.treatment,
                      **evaluate(args.bin, args.treatment, args)},
        "control": {"checkpoint": args.control,
                    **evaluate(args.bin, args.control, args)},
    }
    # Treatment-vs-control retrieval delta per length.
    deltas = []
    tmap = {r["context_bytes"]: r for r in report["treatment"]["retrieval"]}
    cmap = {r["context_bytes"]: r for r in report["control"]["retrieval"]}
    for length in sorted(tmap):
        t, c = tmap[length], cmap.get(length)
        if not c:
            continue
        deltas.append({
            "context_bytes": length,
            "treatment_accuracy": t["accuracy"],
            "control_accuracy": c["accuracy"],
            "accuracy_delta": t["accuracy"] - c["accuracy"],
            "treatment_bpc": t["answer_bpc"],
            "control_bpc": c["answer_bpc"],
            "bpc_delta": t["answer_bpc"] - c["answer_bpc"],
            "treatment_p": t["p_value"],
            "control_p": c["p_value"],
        })
    report["deltas"] = deltas
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp.%d" % os.getpid())
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True))
        os.replace(tmp, out)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
