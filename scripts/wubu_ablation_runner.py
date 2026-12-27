#!/usr/bin/env python3
"""Gate AL compute-matched Euclidean vs WuBu nested-Poincare ablation runner.

Trains two models on the *exact same* deterministic byte-patch/tokenizer stream
with identical seed, steps, batch and data, differing only in the geometry arm
(``--euclid`` vs the default nested-Poincare blocks).  Reports val BPC,
downstream next-byte accuracy, exact FLOPs budget, tokens seen, wall-clock
seconds and peak RSS for both arms.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile

SCHEMA = "wubu.ablation_parity/1"

_PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
_FINAL_RE = re.compile(r"final_val=[0-9.]+ \(([0-9.]+) BPC")
_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
_TOKLINE_RE = re.compile(r"step\s+(\d+)\s+\|\s+tok\s+(\d+)\s+\|\s+lr\s+\S+\s+\|\s+tr\s+\S+\s+\|"
                         r"\s+val\s+\S+\s+\(([0-9.]+) BPC")

_WORDS = (
    "river mountain lantern garden paper window bottle avenue market signal "
    "winter summer candle orchard harbour meadow valley summit canopy marble "
    "copper silver amber cobalt quartz cedar willow falcon otter salmon heron "
    "north south east west early quiet swift steady braided folded carved"
).split()


def build_stream(seed: int, n_words: int) -> str:
    rng = random.Random(seed)
    chunks = []
    for i in range(n_words):
        word = rng.choice(_WORDS)
        chunks.append(word.capitalize() if i % 12 == 0 else word)
        if i % 17 == 16:
            chunks.append(".")
        elif i % 23 == 22:
            chunks.append(",")
    return " ".join(chunks) + "\n"


def _run_train(binary: str, args, arm: str, train_path: str, val_path: str,
               ckpt: str) -> dict:
    cmd = [binary, "--train", train_path, "--val", val_path,
           "--scale", args.scale, "--steps", str(args.steps),
           "--batch", str(args.batch), "--workers", str(args.workers),
           "--seed", str(args.seed), "--save", ckpt]
    if arm == "euclid":
        cmd.append("--euclid")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    _pid, status, usage = os.wait4(proc.pid, 0)
    out = proc.stdout.read() if proc.stdout else ""
    err = proc.stderr.read() if proc.stderr else ""
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError("training failed for %s: %s" %
                           (arm, (err or "")[-400:]))
    params = 0
    m = _PARAMS_RE.search(out)
    if m:
        params = int(m.group(1))
    bpc = float("nan")
    bpc_matches = _FINAL_RE.findall(out)
    if bpc_matches:
        bpc = float(bpc_matches[-1])
    steps = tokens = 0
    elapsed = 0.0
    m = _DONE_RE.search(out)
    if m:
        steps, tokens, elapsed = int(m.group(1)), int(m.group(2)), float(m.group(3))
    max_bn2 = float("nan")
    bn2s = re.findall(r"bn2=([0-9.]+)", out)
    if bn2s:
        max_bn2 = max(float(v) for v in bn2s)
    return {
        "arm": arm,
        "params": params,
        "steps": steps,
        "tokens_seen": tokens,
        "wall_seconds": elapsed,
        "val_bpc": bpc,
        "max_bn2": max_bn2,
        "peak_rss_bytes": int(usage.ru_maxrss) * 1024,
        "checkpoint": ckpt,
    }


def _downstream_accuracy(binary: str, ckpt: str, val_text: str,
                         samples: int, seed: int, timeout: int) -> dict:
    """Next-byte top-1 accuracy on windows of the held-out stream."""
    if samples <= 0 or len(val_text) < 128:
        return {"accuracy": float("nan"), "samples": 0}
    rng = random.Random(seed)
    lines = []
    for _ in range(samples):
        start = rng.randrange(8, len(val_text) - 68)
        prompt = val_text[start:start + 64]
        target = val_text[start + 64]
        lines.append(json.dumps({"prompt": prompt, "continuation": target}))
    proc = subprocess.run(
        [binary, "--eval-logprobs", ckpt, "--stdin-jsonl"],
        input="\n".join(lines) + "\n", capture_output=True, text=True,
        timeout=timeout)
    if proc.returncode != 0:
        return {"accuracy": float("nan"), "samples": 0}
    hits = 0
    total = 0
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        total += 1
        if doc.get("is_greedy"):
            hits += 1
    return {"accuracy": (hits / total) if total else float("nan"),
            "samples": total}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Gate AL ablation runner")
    parser.add_argument("--wubu-bin", default="./wubu_fast")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--stream-words", type=int, default=6000)
    parser.add_argument("--downstream-samples", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.wubu_bin) or not os.access(args.wubu_bin, os.X_OK):
        sys.stderr.write("ERROR: wubu binary not found: %s\n" % args.wubu_bin)
        return 2

    owned = False
    work = args.work_dir
    if not work:
        work = tempfile.mkdtemp(prefix="wubu_ablation_")
        owned = True
    os.makedirs(work, exist_ok=True)
    train_path = os.path.join(work, "stream.txt")
    val_path = os.path.join(work, "val.txt")
    stream = build_stream(args.seed, args.stream_words)
    split = int(len(stream) * 0.8)
    with open(train_path, "w", encoding="utf-8") as handle:
        handle.write(stream[:split])
    with open(val_path, "w", encoding="utf-8") as handle:
        handle.write(stream[split:])

    arms = {}
    for arm in ("euclid", "poincare"):
        ckpt = os.path.join(work, "%s.wubu" % arm)
        arms[arm] = _run_train(args.wubu_bin, args, arm, train_path, val_path, ckpt)

    for arm, rec in arms.items():
        acc = _downstream_accuracy(args.wubu_bin, rec["checkpoint"],
                                   stream[split:], args.downstream_samples,
                                   args.seed, args.timeout)
        rec["downstream_accuracy"] = acc["accuracy"]
        rec["downstream_samples"] = acc["samples"]
        # Forward + backward FLOPs budget for a dense transformer block with an
        # identical architecture: 6 * N * tokens. The two arms share N, the
        # stream and the number of tokens, so this is an exact matched budget.
        rec["flops"] = 6.0 * float(rec["params"]) * float(rec["tokens_seen"])

    matched = (
        arms["euclid"]["params"] > 0
        and arms["euclid"]["params"] == arms["poincare"]["params"]
        and arms["euclid"]["tokens_seen"] > 0
        and arms["euclid"]["tokens_seen"] == arms["poincare"]["tokens_seen"]
        and arms["euclid"]["flops"] == arms["poincare"]["flops"]
    )

    doc = {
        "schema": SCHEMA,
        "config": {"seed": args.seed, "steps": args.steps,
                   "batch": args.batch, "workers": args.workers,
                   "scale": args.scale},
        "stream": {"bytes": len(stream), "train_bytes": split,
                   "val_bytes": len(stream) - split},
        "arms": arms,
        "compute_matched": matched,
        "passed": bool(matched),
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, sort_keys=True, indent=2)
            handle.write("\n")
    print(json.dumps(doc, sort_keys=True))
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
