#!/usr/bin/env python3
"""MTP draft + MLA latent-KV speculative decode gate.

Measures, on a real trained tiny WuBu checkpoint and a real trained WuBuMtp
draft head, and fails loudly when any strict numeric bound is violated:

  * accepted tokens per verifier pass >= min_accept_tokens
  * verifier-exact greedy output on every benchmark prompt (exact_match == 1)
  * MLA latent-KV compression ratio >= mla_kv_compress_min
  * held-out BPC regression vs full-KV attention <= bpc_delta_max
  * peak RSS ratio of the latent-KV cache vs the full-KV baseline
    <= peak_rss_ratio_max

Standard library only.  Every threshold is a CLI flag / environment value.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _run(cmd, capture=True):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.PIPE if capture else None,
                          text=True)
    if proc.returncode != 0:
        out = (proc.stdout or "") if capture else ""
        err = (proc.stderr or "") if capture else ""
        raise RuntimeError(
            "command failed (rc=%d): %s\n%s\n%s" % (proc.returncode, " ".join(cmd), out, err))
    return proc


def _write_corpus(path, n_lines, seed):
    rng = random.Random(seed)
    vocab = ["wubu", "ball", "norm", "curv", "tangent", "layer",
             "token", "train", "eval", "math"]
    lines = [" ".join(rng.choice(vocab) for _ in range(16)) for _ in range(n_lines)]
    # Terminate every line so the byte stream has a deterministic end-of-line.
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


_BPC_RE = re.compile(r"final_val=[0-9.]+ \(([0-9.]+) BPC")


def _train_model(fast_bin, train_path, val_path, ckpt_path, steps, seed, mla_rank):
    cmd = [fast_bin, "--train", train_path, "--val", val_path, "--scale", "tiny",
           "--steps", str(steps), "--batch", "4", "--workers", "1",
           "--seed", str(seed), "--mla-rank", str(mla_rank), "--save", ckpt_path]
    proc = _run(cmd)
    match = _BPC_RE.search(proc.stdout or "")
    if not match:
        raise RuntimeError("could not parse held-out BPC from training output:\n" + (proc.stdout or ""))
    return float(match.group(1))


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def main(argv=None):
    parser = argparse.ArgumentParser(description="MTP draft + MLA latent-KV gate")
    parser.add_argument("--bin", default="./test_mtp_spec")
    parser.add_argument("--fast-bin", default="./wubu_fast")
    parser.add_argument("--min-accept-tokens",
                        default=_env_float("WUBU_MTP_SPEC_MIN_ACCEPT_TOKENS",
                                           _env_float("WUBU_REG_GATE_Z_MIN_ACCEPT_TOKENS", 1.25)),
                        type=float)
    parser.add_argument("--prompt-count",
                        default=_env_int("WUBU_MTP_SPEC_PROMPT_COUNT",
                                         _env_int("WUBU_REG_GATE_Z_PROMPT_COUNT", 64)),
                        type=int)
    parser.add_argument("--mla-kv-compress-min",
                        default=_env_float("WUBU_MTP_SPEC_MLA_KV_COMPRESS_MIN",
                                           _env_float("WUBU_REG_GATE_Z_MLA_KV_COMPRESS_MIN", 2.0)),
                        type=float)
    parser.add_argument("--bpc-delta-max",
                        default=_env_float("WUBU_MTP_SPEC_BPC_DELTA_MAX",
                                           _env_float("WUBU_REG_GATE_Z_BPC_DELTA_MAX", 0.02)),
                        type=float)
    parser.add_argument("--peak-rss-ratio-max",
                        default=_env_float("WUBU_MTP_SPEC_PEAK_RSS_RATIO_MAX",
                                           _env_float("WUBU_REG_GATE_Z_PEAK_RSS_RATIO_MAX", 0.75)),
                        type=float)
    parser.add_argument("--bpc-steps", default=_env_int("WUBU_MTP_SPEC_BPC_STEPS", 200), type=int)
    parser.add_argument("--mtp-steps", default=_env_int("WUBU_MTP_SPEC_MTP_STEPS", 120), type=int)
    parser.add_argument("--draft-tokens", default=_env_int("WUBU_MTP_SPEC_DRAFT_TOKENS", 4), type=int)
    parser.add_argument("--max-new", default=_env_int("WUBU_MTP_SPEC_MAX_NEW", 16), type=int)
    parser.add_argument("--mla-rank", default=_env_int("WUBU_MTP_SPEC_MLA_RANK", 32), type=int)
    parser.add_argument("--seed", default=_env_int("WUBU_MTP_SPEC_SEED", 42), type=int)
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    for path_name in ("bin", "fast_bin"):
        if not os.path.isfile(getattr(args, path_name)):
            sys.stderr.write("ERROR: %s not found at %s\n" % (path_name, getattr(args, path_name)))
            return 2
    if args.prompt_count <= 0:
        sys.stderr.write("ERROR: prompt-count must be positive\n")
        return 2

    tmp_owned = False
    if args.work_dir:
        work = args.work_dir
        os.makedirs(work, exist_ok=True)
    else:
        work = tempfile.mkdtemp(prefix="wubu_mtp_spec_gate_")
        tmp_owned = True

    try:
        train_path = os.path.join(work, "train.txt")
        val_path = os.path.join(work, "val.txt")
        full_ckpt = os.path.join(work, "full_kv.wubu")
        latent_ckpt = os.path.join(work, "latent_kv.wubu")
        bench_json = os.path.join(work, "bench.json")
        full_rss_json = os.path.join(work, "rss_full.json")
        latent_rss_json = os.path.join(work, "rss_latent.json")

        _write_corpus(train_path, 400, args.seed)
        _write_corpus(val_path, 80, args.seed + 1)

        full_bpc = _train_model(args.fast_bin, train_path, val_path, full_ckpt,
                                args.bpc_steps, args.seed, 0)
        latent_bpc = _train_model(args.fast_bin, train_path, val_path, latent_ckpt,
                                  args.bpc_steps, args.seed, args.mla_rank)
        bpc_delta = latent_bpc - full_bpc

        _run([args.bin, "--bench",
              "--model", latent_ckpt,
              "--corpus", train_path,
              "--prompts", str(args.prompt_count),
              "--max-new", str(args.max_new),
              "--draft-tokens", str(args.draft_tokens),
              "--mtp-steps", str(args.mtp_steps),
              "--json-out", bench_json])
        with open(bench_json, "r", encoding="utf-8") as handle:
            bench = json.load(handle)

        _run([args.bin, "--kv-rss", "full", "--json-out", full_rss_json])
        _run([args.bin, "--kv-rss", "latent", "--json-out", latent_rss_json])
        with open(full_rss_json, "r", encoding="utf-8") as handle:
            full_rss = json.load(handle)
        with open(latent_rss_json, "r", encoding="utf-8") as handle:
            latent_rss = json.load(handle)

        full_peak = float(full_rss.get("peak_rss_kb", 0))
        latent_peak = float(latent_rss.get("peak_rss_kb", 0))
        peak_rss_ratio = (latent_peak / full_peak) if full_peak > 0.0 else float("inf")

        exact_match = float(bench.get("exact_match", 0.0))
        accepted_per_pass = float(bench.get("accepted_per_pass", 0.0))
        compression = float(bench.get("mla_kv_compression", 0.0))
        prompts_matched = int(bench.get("prompts_matched", 0))
        prompts = int(bench.get("prompts", 0))

        checks = []

        def gate(name, ok, detail):
            checks.append({"name": name, "ok": bool(ok), "detail": detail})
            if not ok:
                sys.stderr.write("GATE Z FAIL: %s -- %s\n" % (name, detail))

        gate("accepted_per_pass",
             _finite(accepted_per_pass) and accepted_per_pass >= args.min_accept_tokens,
             "accepted_per_pass=%.4f (min %.4f)" % (accepted_per_pass, args.min_accept_tokens))
        gate("exact_match",
             _finite(exact_match) and exact_match >= 1.0 and prompts > 0 and prompts_matched == prompts,
             "exact_match=%.6f matched=%d/%d" % (exact_match, prompts_matched, prompts))
        gate("mla_kv_compression",
             _finite(compression) and compression >= args.mla_kv_compress_min,
             "mla_kv_compression=%.4f (min %.4f)" % (compression, args.mla_kv_compress_min))
        gate("heldout_bpc_delta",
             _finite(bpc_delta) and bpc_delta <= args.bpc_delta_max,
             "latent_bpc=%.4f full_bpc=%.4f delta=%+.4f (max %.4f)"
             % (latent_bpc, full_bpc, bpc_delta, args.bpc_delta_max))
        gate("peak_rss_ratio",
             _finite(peak_rss_ratio) and peak_rss_ratio <= args.peak_rss_ratio_max,
             "latent_peak_kb=%.0f full_peak_kb=%.0f ratio=%.4f (max %.4f)"
             % (latent_peak, full_peak, peak_rss_ratio, args.peak_rss_ratio_max))

        passed = all(check["ok"] for check in checks)
        report = {
            "schema": "wubu.mtp_spec.gate",
            "passed": passed,
            "prompts": prompts,
            "prompts_matched": prompts_matched,
            "exact_match": exact_match,
            "accepted_per_pass": accepted_per_pass,
            "acceptance_rate": float(bench.get("acceptance_rate", 0.0)),
            "speedup": float(bench.get("speedup", 0.0)),
            "draft_tokens": int(bench.get("draft_tokens", 0)),
            "verifier_passes": int(bench.get("verifier_passes", 0)),
            "mla_kv_compression": compression,
            "full_vs_latent_kv_bytes": {
                "full": int(bench.get("full_kv_bytes", 0)),
                "latent": int(bench.get("latent_kv_bytes", 0)),
            },
            "heldout_bpc": {
                "full_kv": full_bpc,
                "latent_kv": latent_bpc,
                "delta": bpc_delta,
                "delta_max": args.bpc_delta_max,
            },
            "peak_rss": {
                "full_kb": full_peak,
                "latent_kb": latent_peak,
                "ratio": peak_rss_ratio,
                "ratio_max": args.peak_rss_ratio_max,
            },
            "thresholds": {
                "min_accept_tokens": args.min_accept_tokens,
                "prompt_count": args.prompt_count,
                "mla_kv_compress_min": args.mla_kv_compress_min,
                "bpc_delta_max": args.bpc_delta_max,
                "peak_rss_ratio_max": args.peak_rss_ratio_max,
            },
            "checks": checks,
        }

        text = json.dumps(report, indent=2, sort_keys=True)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        print(text)
        if passed:
            print("Gate Z: PASS (accepted_per_pass=%.3f exact_match=%.4f "
                  "mla_kv_compression=%.3f bpc_delta=%+.4f peak_rss_ratio=%.3f)"
                  % (accepted_per_pass, exact_match, compression, bpc_delta, peak_rss_ratio))
            return 0
        print("Gate Z: FAIL")
        return 1
    finally:
        if tmp_owned:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
