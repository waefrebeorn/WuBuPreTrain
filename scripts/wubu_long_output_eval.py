#!/usr/bin/env python3
"""WuBu G7 long-output evaluation over the real incremental decode path.

Runs ``wubu_fast --stream-gen`` (WuBuState + config-sized attention ring, no
full-context replay) and measures, honestly:

* per-token speed across increasing budgets (flat-cost check),
* process peak RSS (bounded-memory check),
* repeated 8/10-gram fraction, distinct bytes and unigram entropy,
* early-vs-late content overlap (consistency proxy),
* guarded vs unguarded matched controls (same checkpoint/prompt/seed/tokens),
* a structural 256K-token run on a tiny config (real ``wubu_generate_stream``
  loop through 262,144 emitted tokens; exercises 64-bit position, ring
  wraparound and the bounded output ring).

The measured artifact is written to ``--out`` and never fabricates a
256K coherence claim for a model that was not run to 256K tokens.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "wubu.long_output_eval/1"
STREAM_RE = re.compile(
    r"generated=(\d+).*?ring_count=(\d+)\s+ring_generated=(\d+)\s+slots=(\d+)"
    r"\s+([0-9.]+)\s+tok/s\s+cpu_s=([0-9.]+)\s+peak_rss_mb=([0-9.]+)"
    r"(?:\s+hist_cap=(\d+)\s+steps=(\d+)\s+rep_pen=(\d+)\s+ngram_ban=(\d+)"
    r"\s+drift_clamps=(\d+)\s+max_hnorm=([0-9.eE+-]+)\s+mean_hnorm=([0-9.eE+-]+)"
    r"(?:\s+seg_tps=([0-9.,]+))?)?",
    re.S,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def parse_stream(text: str) -> dict | None:
    m = STREAM_RE.search(text)
    if not m:
        return None
    g = m.groups()
    out = {
        "generated": int(g[0]),
        "ring_count": int(g[1]),
        "ring_generated": int(g[2]),
        "slots": int(g[3]),
        "tok_per_s": float(g[4]),
        "cpu_s": float(g[5]),
        "peak_rss_mb": float(g[6]),
    }
    out["ring_bounded"] = int(out["ring_count"] <= out["slots"])
    if g[7] is not None:
        out.update(
            {
                "hist_cap": int(g[7]),
                "steps": int(g[8]),
                "repeat_penalized": int(g[9]),
                "ngram_banned": int(g[10]),
                "drift_clamps": int(g[11]),
                "max_hidden_norm": float(g[12]),
                "mean_hidden_norm": float(g[13]),
            }
        )
    if g[14] is not None:
        out["segment_tok_per_s"] = [float(x) for x in g[14].split(",") if x]
    return out


def run_stream(
    binary: Path,
    ckpt: Path,
    prompt: str,
    tokens: int,
    seed: int,
    temp: float,
    top_p: float,
    ring_slots: int,
    out_path: Path,
    guards: dict | None = None,
    timeout: float = 3600.0,
) -> dict:
    cmd = [
        str(binary),
        "--load",
        str(ckpt),
        "--stream-gen",
        "--tokens",
        str(tokens),
        "--max-gen",
        str(tokens),
        "--prompt",
        prompt,
        "--temp",
        str(temp),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--output-ring-slots",
        str(ring_slots),
    ]
    if guards:
        for key, value in guards.items():
            if value is not None:
                cmd += [key, str(value)]
    t0 = time.time()
    proc = run(cmd, timeout=timeout)
    wall = time.time() - t0
    stderr = proc.stderr.decode("utf-8", errors="replace")
    parsed = parse_stream(stderr)
    if proc.returncode != 0 or parsed is None:
        raise RuntimeError(
            f"stream-gen failed rc={proc.returncode}: {stderr.strip()[-400:]}"
        )
    out_path.write_bytes(proc.stdout)
    parsed["requested"] = tokens
    parsed["wall_s"] = round(wall, 3)
    parsed["output_bytes"] = len(proc.stdout)
    parsed["guards"] = guards or {}
    parsed["prompt"] = prompt
    parsed["seed"] = seed
    parsed["checkpoint_sha256"] = sha256_file(ckpt)
    return parsed


def ngram_repeat_rate(buf: bytes, n: int) -> float:
    if len(buf) < n:
        return 0.0
    seen: set[bytes] = set()
    repeated = 0
    total = 0
    for i in range(len(buf) - n + 1):
        gram = buf[i : i + n]
        total += 1
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / total if total else 0.0


def analyse_stream(path: Path) -> dict:
    buf = path.read_bytes()
    counts = collections.Counter(buf)
    total = len(buf)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values()) if total else 0.0
    # Consistency proxy: fraction of early 8-grams (first 1024 bytes) that also
    # appear after the midpoint of the run.
    early = buf[:1024]
    tail = buf[total // 2 :]
    early_grams = {early[i : i + 8] for i in range(max(0, len(early) - 7))}
    tail_grams = {tail[i : i + 8] for i in range(max(0, len(tail) - 7))}
    overlap = len(early_grams & tail_grams) / len(early_grams) if early_grams else 0.0
    return {
        "bytes": total,
        "repeated_8gram_rate": round(ngram_repeat_rate(buf, 8), 6),
        "repeated_10gram_rate": round(ngram_repeat_rate(buf, 10), 6),
        "distinct_bytes": len(counts),
        "unigram_entropy_bits": round(entropy, 4),
        "early_late_8gram_overlap": round(overlap, 6),
        "sha256": hashlib.sha256(buf).hexdigest(),
    }


def train_checkpoint(binary: Path, out: Path, d_model: int, layers: int, heads: int,
                     ff: int, ctx: int, window: int, steps: int, corpus: Path) -> None:
    cmd = [
        str(binary), "--train", str(corpus), "--val", str(corpus),
        "--d-model", str(d_model), "--n-layers", str(layers),
        "--n-heads", str(heads), "--ff", str(ff),
        "--ctx-len", str(ctx), "--attn-window", str(window),
        "--vocab-size", "256", "--steps", str(steps),
        "--batch", "2", "--workers", "1", "--seed", "1729",
        "--save", str(out),
    ]
    proc = run(cmd, timeout=900.0)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(
            f"training failed rc={proc.returncode}: "
            f"{proc.stderr.decode('utf-8', errors='replace')[-400:]}"
        )


def build_matched_controls(long_run: dict, guard_run: dict) -> dict:
    """Fail closed unless the unguarded and guarded runs are token-matched."""
    if long_run["budget"] != guard_run["budget"]:
        raise ValueError(
            f"unmatched token budgets: unguarded={long_run['budget']} "
            f"guarded={guard_run['budget']}"
        )
    if long_run["generated"] != guard_run["generated"]:
        raise ValueError(
            f"unmatched generated tokens: unguarded={long_run['generated']} "
            f"guarded={guard_run['generated']}"
        )
    if long_run.get("prompt") != guard_run.get("prompt"):
        raise ValueError("prompt mismatch between unguarded and guarded runs")
    if long_run.get("seed") != guard_run.get("seed"):
        raise ValueError("seed mismatch between unguarded and guarded runs")
    if long_run.get("checkpoint_sha256") != guard_run.get("checkpoint_sha256"):
        raise ValueError("checkpoint mismatch between unguarded and guarded runs")
    return {
        "same_checkpoint": True,
        "same_prompt": True,
        "same_seed": True,
        "same_tokens": True,
        "checkpoint_sha256": long_run.get("checkpoint_sha256"),
        "unguarded_tokens": long_run["budget"],
        "guarded_tokens": guard_run["budget"],
        "unguarded_repeated_10gram_rate": long_run["repeated_10gram_rate"],
        "guarded_repeated_10gram_rate": guard_run["repeated_10gram_rate"],
        "unguarded_entropy_bits": long_run["unigram_entropy_bits"],
        "guarded_entropy_bits": guard_run["unigram_entropy_bits"],
    }


def summarise_flat_cost(ladder_results: list[dict], long_run: dict) -> dict:
    """Separate the cross-budget ladder ratio from the single-run late/early ratio."""
    rates = [r["tok_per_s"] for r in ladder_results]
    longest = rates[-1] if rates else 0.0
    shortest = rates[0] if rates else 0.0
    out = {
        "tok_per_s_by_budget": {str(r["budget"]): r["tok_per_s"] for r in ladder_results},
        "peak_rss_mb_by_budget": {str(r["budget"]): r["peak_rss_mb"] for r in ladder_results},
        "longest_per_token_us": round(1e6 / longest, 3) if longest > 0 else None,
        "shortest_per_token_us": round(1e6 / shortest, 3) if shortest > 0 else None,
        "ladder_longest_over_shortest_tok_s": (
            round(longest / shortest, 4) if shortest > 0 else None
        ),
        "ladder_longest_over_shortest_per_token_ratio": (
            round(shortest / longest, 4) if longest > 0 else None
        ),
    }
    seg = long_run.get("segment_tok_per_s") or []
    if len(seg) == 4 and seg[0] > 0:
        out["long_run_segment_tok_per_s"] = seg
        out["long_run_last_over_first_segment"] = round(seg[3] / seg[0], 4)
    return out


def make_corpus(path: Path) -> Path:
    pieces = []
    for rel in ("README.md", "docs/NOW.md"):
        p = ROOT / rel
        if p.is_file():
            pieces.append(p.read_text(errors="replace")[:65536])
    path.write_text("\n".join(pieces) or "WuBu long output corpus.\n" * 1024, encoding="utf-8")
    return path


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default=str(ROOT / "wubu_fast"))
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=str(ROOT / "obj/gate/long_output_eval.json"))
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--prompt", default="WuBu")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ring-slots", type=int, default=8)
    ap.add_argument("--budget-cpu-seconds", type=float, default=300.0,
                    help="CPU-seconds budget for the longest measured run")
    ap.add_argument("--repeat-window", type=int, default=128)
    ap.add_argument("--repeat-penalty", type=float, default=1.3)
    ap.add_argument("--frequency-penalty", type=float, default=0.05)
    ap.add_argument("--ngram-ban", type=int, default=4)
    ap.add_argument("--drift-clip", type=float, default=16.0)
    ap.add_argument("--drift-interval", type=int, default=8)
    ap.add_argument("--skip-structural-256k", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=262144)
    args = ap.parse_args(argv)

    binary = Path(args.bin).resolve()
    if not binary.is_file():
        print(f"ERROR: binary not found: {binary}", file=sys.stderr)
        return 2
    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="wubu_longout_"))
    workdir.mkdir(parents=True, exist_ok=True)
    corpus = make_corpus(workdir / "corpus.txt")

    result: dict = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename,
        "nproc": os.cpu_count(),
        "prompt": args.prompt,
        "temp": args.temp,
        "top_p": args.top_p,
        "seed": args.seed,
        "runs": [],
    }

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    if ckpt is None or not ckpt.is_file():
        ckpt = workdir / "smoke.wubu"
        train_checkpoint(binary, ckpt, 128, 4, 8, 256, 128, 16, 4, corpus)
        result["checkpoint_kind"] = "smoke-train"
    else:
        result["checkpoint_kind"] = "explicit"
    result["checkpoint"] = {"path": str(ckpt), "sha256": sha256_file(ckpt)}

    # 1. Flat-cost ladder: tok/s must not degrade as the output lengthens.
    ladder = [512, 2048, 8192]
    ladder_results = []
    for toks in ladder:
        parsed = run_stream(binary, ckpt, args.prompt, toks, args.seed, args.temp,
                            args.top_p, args.ring_slots, workdir / f"ladder_{toks}.bin")
        parsed["budget"] = toks
        parsed.update(analyse_stream(workdir / f"ladder_{toks}.bin"))
        ladder_results.append(parsed)
    measured_tps = ladder_results[-1]["tok_per_s"]

    # 2. Longest unguarded run that fits the CPU budget (never above max_tokens).
    long_tokens = int(min(args.max_tokens, max(1024, measured_tps * args.budget_cpu_seconds)))
    long_path = workdir / "long_unguarded.bin"
    long_run = run_stream(binary, ckpt, args.prompt, long_tokens, args.seed, args.temp,
                          args.top_p, args.ring_slots, long_path,
                          timeout=max(600.0, args.budget_cpu_seconds * 8.0))
    long_run["label"] = "unguarded"
    long_run["budget"] = long_tokens
    long_run.update(analyse_stream(long_path))
    result["runs"].append(long_run)

    # 3. Token-matched guarded run (same checkpoint, prompt, seed, temp, tokens).
    guarded = {
        "--repeat-window": args.repeat_window,
        "--repeat-penalty": args.repeat_penalty,
        "--frequency-penalty": args.frequency_penalty,
        "--ngram-ban": args.ngram_ban,
        "--drift-clip": args.drift_clip,
        "--drift-interval": args.drift_interval,
    }
    guard_path = workdir / "long_guarded.bin"
    guard_run = run_stream(binary, ckpt, args.prompt, long_tokens, args.seed, args.temp,
                           args.top_p, args.ring_slots, guard_path, guards=guarded,
                           timeout=max(600.0, args.budget_cpu_seconds * 8.0))
    guard_run["label"] = "guarded"
    guard_run["budget"] = long_tokens
    guard_run.update(analyse_stream(guard_path))
    result["runs"].append(guard_run)
    result["controls"] = build_matched_controls(long_run, guard_run)
    result["flat_cost"] = summarise_flat_cost(ladder_results, long_run)
    result["memory"] = {
        "short_peak_rss_mb": ladder_results[0]["peak_rss_mb"],
        "long_peak_rss_mb": long_run["peak_rss_mb"],
        "growth_mb": round(long_run["peak_rss_mb"] - ladder_results[0]["peak_rss_mb"], 3),
        "long_ring_bounded": long_run["ring_bounded"],
    }

    # 4. Structural 256K path on a tiny config (real wubu_generate_stream loop).
    if not args.skip_structural_256k:
        tiny = workdir / "tiny.wubu"
        train_checkpoint(binary, tiny, 8, 1, 1, 16, 8, 4, 1, corpus)
        tiny_short = run_stream(binary, tiny, "ab", 512, 1, 0.0, 1.0, 4,
                                workdir / "tiny_short.bin", timeout=300.0)
        tiny_long = run_stream(binary, tiny, "ab", args.max_tokens, 1, 0.0, 1.0, 4,
                               workdir / "tiny_256k.bin", timeout=1800.0)
        result["structural_256k"] = {
            "config": {"d_model": 8, "n_layers": 1, "n_heads": 1, "ff": 16,
                       "ctx_len": 8, "attn_window": 4, "vocab_size": 256},
            "requested": args.max_tokens,
            "generated": tiny_long["generated"],
            "ok": bool(tiny_long["generated"] == args.max_tokens and tiny_long["ring_bounded"] == 1),
            "ring_bounded": tiny_long["ring_bounded"],
            "ring_count": tiny_long["ring_count"],
            "slots": tiny_long["slots"],
            "steps": tiny_long.get("steps"),
            "tok_per_s": tiny_long["tok_per_s"],
            "cpu_s": tiny_long["cpu_s"],
            "peak_rss_mb": tiny_long["peak_rss_mb"],
            "short_peak_rss_mb": tiny_short["peak_rss_mb"],
            "rss_growth_mb": round(tiny_long["peak_rss_mb"] - tiny_short["peak_rss_mb"], 3),
        }

    # 5. Honest artifact section: only claim 256K coherence on a real model run
    #    that actually reached 262,144 tokens.
    artifacts: dict = {}
    if long_run["budget"] >= 262144:
        artifacts = {
            "output": {
                "generation_256k": {
                    "tokens": long_run["generated"],
                    "repetition_rate": long_run["repeated_10gram_rate"],
                    "early_consistency": long_run["early_late_8gram_overlap"],
                    "model": "smoke" if result["checkpoint_kind"] == "smoke-train" else "checkpoint",
                }
            }
        }
    result["artifacts"] = artifacts
    # Hoist scorecard artifact fields to top level (config/usable_targets.json
    # looks up ``output.generation_256k.*`` at the top of the measurement file).
    for key, value in artifacts.items():
        result[key] = value

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
