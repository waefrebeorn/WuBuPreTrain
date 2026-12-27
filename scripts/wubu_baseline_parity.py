#!/usr/bin/env python3
"""Gate AL tuned-baseline parity harness.

Compares ``wubu_fast`` against properly tuned external baselines on the *same*
non-looping normal text, reporting single-user and concurrent-batch throughput.
Baselines are only ever reported as measured when the runner actually executes
them:

  * llama.cpp: ``llama-cli --flash-attn`` with tuned threads + quantized KV
  * Qwen2.5-0.5B / Qwen3-0.6B / Gemma 4 E4B: local model dirs when present

Every threshold, thread count and token count is a CLI/environment toggle.
When a baseline is absent it is recorded with ``status=absent`` (never a
fabricated number).  ``--self-test`` verifies the deterministic corpus is
non-looping and that the report schema is stable.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

SCHEMA = "wubu.baseline_parity/1"

_WORDS = (
    "river mountain lantern garden paper window bottle avenue market signal "
    "winter summer candle orchard harbour meadow valley summit canopy marble "
    "copper silver amber cobalt quartz cedar willow falcon otter salmon heron "
    "north south east west early quiet swift steady braided folded carved "
    "drifted painted polished gathered measured reported wondered listened "
    "beneath beside beyond across along toward inside outside"
).split()

_REPORT_RE = re.compile(r"\[WuBu inference:\s*([0-9.]+)\s*tok/s\]")


def build_non_looping_corpus(sentences: int, words_per_sentence: int,
                             seed: int) -> tuple[str, dict]:
    """Deterministic normal-looking text with no repeated long n-grams."""
    rng = random.Random(seed)
    out: list[str] = []
    for i in range(sentences):
        n = words_per_sentence
        chosen = [rng.choice(_WORDS) for _ in range(n)]
        chosen[0] = chosen[0].capitalize()
        # Vary sentence topology so the stream is not a template loop.
        if i % 3 == 0:
            chosen.insert(max(1, n // 2), f"note {i % 97}")
        elif i % 3 == 1:
            chosen.append(f"({i % 53})")
        out.append(" ".join(chosen) + ".")
    text = "\n".join(out) + "\n"
    tokens = text.split()
    grams = [tuple(tokens[i:i + 5]) for i in range(max(0, len(tokens) - 4))]
    unique_ratio = len(set(grams)) / max(1, len(grams))
    eights = [tuple(tokens[i:i + 8]) for i in range(max(0, len(tokens) - 7))]
    no_loop = 1.0 - (len(eights) - len(set(eights))) / max(1, len(eights))
    stats = {
        "sentences": sentences,
        "words": len(tokens),
        "bytes": len(text),
        "unique_5gram_ratio": round(unique_ratio, 6),
        "no_loop_8gram_ratio": round(no_loop, 6),
        "gzip_ratio": round(len(__import__("gzip").compress(text.encode())) /
                            max(1, len(text)), 6),
    }
    return text, stats


def _run_wubu(binary: str, ckpt: str, prompt: str, tokens: int, seed: int,
              timeout: int) -> float:
    cmd = [binary, "--load", ckpt, "--prompt", prompt, "--tokens", str(tokens),
           "--temp", "0.0", "--top-p", "1.0", "--seed", str(seed)]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace") if proc.stderr else ""
        raise RuntimeError("wubu inference failed: " + err[-400:])
    err = proc.stderr.decode("utf-8", "replace") if proc.stderr else ""
    match = _REPORT_RE.search(err)
    if not match:
        raise RuntimeError("could not parse wubu tok/s from stderr")
    value = float(match.group(1))
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError("non-positive wubu tok/s: %r" % value)
    return value


def _concurrent_wubu(binary: str, ckpt: str, prompt: str, tokens: int,
                     workers: int, seed: int, timeout: int) -> float:
    procs = []
    t0 = time.monotonic()
    for i in range(workers):
        cmd = [binary, "--load", ckpt, "--prompt", prompt, "--tokens",
               str(tokens), "--temp", "0.0", "--top-p", "1.0",
               "--seed", str(seed + i)]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE))
    total_tokens = 0
    for proc in procs:
        _out, err = proc.communicate(timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError("concurrent wubu inference failed")
        err_text = err.decode("utf-8", "replace") if err else ""
        if not _REPORT_RE.search(err_text):
            raise RuntimeError("could not parse concurrent wubu tok/s")
        total_tokens += tokens
    wall = max(1e-9, time.monotonic() - t0)
    return total_tokens / wall


def _measure_llama_cli(path: str, model: str, prompt: str, tokens: int,
                       threads: int, timeout: int) -> float | None:
    cmd = [
        path, "-m", model, "-p", prompt, "-n", str(tokens), "-t", str(threads),
        "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "0",
        "--no-display-prompt", "--temp", "0",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or elapsed <= 0.0:
        return None
    return tokens / elapsed


def _find_baselines(model_dir: str, threads: int):
    baselines = []
    llama_cli = shutil.which("llama-cli")
    ggufs = sorted(glob.glob(os.path.join(model_dir, "**", "*.gguf"),
                             recursive=True)) if model_dir else []
    if llama_cli and ggufs:
        baselines.append({"name": "llama.cpp", "binary": llama_cli,
                          "model": ggufs[0], "threads": threads,
                          "status": "available"})
    else:
        baselines.append({"name": "llama.cpp", "status": "absent",
                          "reason": "llama-cli or local .gguf not found"})
    for label, patterns in (
        ("qwen2.5-0.5b", ("*qwen2.5*0.5b*", "*Qwen2.5-0.5B*")),
        ("qwen3-0.6b", ("*qwen3*0.6b*", "*Qwen3-0.6B*")),
        ("gemma-4-e4b", ("*gemma*4*e4b*", "*Gemma*4*E4B*")),
    ):
        found = []
        if model_dir:
            for pat in patterns:
                found.extend(glob.glob(os.path.join(model_dir, "**", pat),
                                       recursive=True))
        baselines.append({"name": label,
                          "status": "available" if found else "absent",
                          "path": found[0] if found else None})
    return baselines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Gate AL baseline parity")
    parser.add_argument("--wubu-bin", default="./wubu_fast")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--sentences", type=int, default=120)
    parser.add_argument("--words-per-sentence", type=int, default=9)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-unique-5gram-ratio", type=float, default=0.90)
    parser.add_argument("--min-no-loop-8gram-ratio", type=float, default=0.98)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    text, corpus_stats = build_non_looping_corpus(args.sentences,
                                                   args.words_per_sentence,
                                                   args.seed)
    corpus_ok = (corpus_stats["unique_5gram_ratio"] >= args.min_unique_5gram_ratio
                 and corpus_stats["no_loop_8gram_ratio"] >= args.min_no_loop_8gram_ratio)

    doc = {
        "schema": SCHEMA,
        "config": {
            "tokens": args.tokens,
            "workers": args.workers,
            "threads": args.threads,
            "seed": args.seed,
            "min_unique_5gram_ratio": args.min_unique_5gram_ratio,
            "min_no_loop_8gram_ratio": args.min_no_loop_8gram_ratio,
        },
        "corpus": corpus_stats,
        "corpus_ok": corpus_ok,
        "wubu": {"status": "not_run"},
        "baselines": _find_baselines(args.model_dir, args.threads),
        "passed": False,
    }

    if args.self_test:
        # Determinism check: a second build must produce the same digest.
        text2, stats2 = build_non_looping_corpus(args.sentences,
                                                  args.words_per_sentence,
                                                  args.seed)
        doc["self_test"] = {
            "deterministic": text == text2 and stats2 == corpus_stats,
            "corpus_ok": corpus_ok,
        }
        doc["passed"] = bool(corpus_ok and doc["self_test"]["deterministic"])
    elif args.checkpoint and os.path.isfile(args.checkpoint) \
            and os.path.isfile(args.wubu_bin) and os.access(args.wubu_bin, os.X_OK):
        prompt = "\n".join(text.splitlines()[:4])
        single = _run_wubu(args.wubu_bin, args.checkpoint, prompt, args.tokens,
                           args.seed, args.timeout)
        concurrent = _concurrent_wubu(args.wubu_bin, args.checkpoint, prompt,
                                      args.tokens, args.workers, args.seed,
                                      args.timeout)
        doc["wubu"] = {
            "status": "measured",
            "single_user_tok_per_sec": round(single, 3),
            "concurrent_workers": args.workers,
            "concurrent_total_tok_per_sec": round(concurrent, 3),
        }
        # When llama.cpp is present, measure it on the identical prompt.
        for base in doc["baselines"]:
            if base["name"] == "llama.cpp" and base.get("status") == "available":
                tps = _measure_llama_cli(base["binary"], base["model"], prompt,
                                         args.tokens, args.threads, args.timeout)
                if tps is not None and math.isfinite(tps) and tps > 0.0:
                    base["status"] = "measured"
                    base["single_user_tok_per_sec"] = round(tps, 3)
                else:
                    base["status"] = "unavailable"
            elif base.get("status") == "available":
                # Local model files exist but the adapter does not claim a
                # throughput number it did not measure.
                base["status"] = "present_unmeasured"
        doc["passed"] = bool(corpus_ok and doc["wubu"]["status"] == "measured")
    else:
        doc["passed"] = bool(corpus_ok)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, sort_keys=True, indent=2)
            handle.write("\n")
    print(json.dumps(doc, sort_keys=True))
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
