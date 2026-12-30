#!/usr/bin/env python3
"""Synthetic needle-in-a-haystack retrieval corpus for WuBu long-context training.

Generates deterministic multi-needle key/value retrieval examples in exactly
the format scored by ``scripts/wubu_longctx_1m_live.py::build_niah_ruler``:

    <haystack> The archive key_XXXXXX holds secret val_YYYYYY. <haystack>
    Question: What is the secret for archive key_XXXXXX?
    Answer: val_YYYYYY

Training a byte-level model on this synthetic dictionary-retrieval task is the
"synthic context extension" recipe (see arXiv:2410.22316): fine-tuning on
templated key/value retrieval installs the retrieval circuit that real long
contexts then reuse.

The generator refuses to emit a corpus whose longest example exceeds
``--window-bytes``: a training window shorter than the haystack+question can
never contain both the needle and the query, which silently trains a model that
cannot retrieve anything.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from wubu_longctx_1m_live import _WORDS  # noqa: E402  (shared word bank)

NEEDLE_TEMPLATE = " The archive %s holds secret %s. "
QUESTION_TEMPLATE = "\nQuestion: What is the secret for archive %s?\nAnswer: %s\n"
KEY_TEMPLATE = "key_%06d"
VALUE_TEMPLATE = "val_%06d"


def _filler(rng: random.Random, n_bytes: int) -> str:
    pieces = []
    total = 0
    while total < n_bytes:
        sentence = "%s %s %s %s %s. " % tuple(
            rng.choice(_WORDS) for _ in range(5))
        pieces.append(sentence)
        total += len(sentence)
    return "".join(pieces)[:n_bytes]


def build_example(rng: random.Random, document_bytes: int, n_needles: int,
                  min_depth: float = 0.05, max_depth: float = 0.95,
                  n_questions: int = 1) -> dict:
    """Build one haystack document plus ``n_questions`` query/answer pairs.

    Every question asks about one distinct needle planted in the same
    document.  Asking about all needles keeps the retrieval signal per byte
    high without changing the needle/question templates scored by
    ``scripts/wubu_longctx_1m_live.py``.
    """
    if document_bytes < 64:
        raise ValueError("document_bytes must be >= 64")
    if n_needles < 1:
        raise ValueError("n_needles must be >= 1")
    if not 0.0 <= min_depth <= max_depth <= 1.0:
        raise ValueError("needle depth range must satisfy 0 <= min <= max <= 1")
    if n_questions < 1 or n_questions > n_needles:
        raise ValueError("n_questions must lie in [1, n_needles]")
    base = _filler(rng, document_bytes)
    needles = []
    seen_keys = set()
    for _ in range(n_needles):
        key = KEY_TEMPLATE % rng.randint(0, 999999)
        while key in seen_keys:
            key = KEY_TEMPLATE % rng.randint(0, 999999)
        seen_keys.add(key)
        value = VALUE_TEMPLATE % rng.randint(0, 999999)
        depth = rng.uniform(min_depth, max_depth)
        needles.append({"key": key, "value": value, "depth": depth,
                        "pos": int(len(base) * depth)})
    document = base
    for needle in sorted(needles, key=lambda item: item["pos"], reverse=True):
        document = (document[:needle["pos"]]
                    + NEEDLE_TEMPLATE % (needle["key"], needle["value"])
                    + document[needle["pos"]:])
    targets = rng.sample(needles, n_questions)
    text = document + "".join(
        QUESTION_TEMPLATE % (target["key"], target["value"])
        for target in targets)
    return {"text": text, "needles": needles, "target": targets[0],
            "targets": targets, "document": document}


def generate(seed: int, n_examples: int, document_bytes: int, n_needles: int,
             min_depth: float, max_depth: float,
             n_questions: int = 1) -> tuple[str, dict]:
    rng = random.Random(seed ^ 0x4E4941485F54524E)
    texts = []
    for _ in range(n_examples):
        texts.append(build_example(rng, document_bytes, n_needles,
                                   min_depth, max_depth,
                                   n_questions)["text"])
    blob = "".join(texts)
    lengths = [len(text) for text in texts]
    stats = {
        "seed": seed,
        "examples": n_examples,
        "document_bytes": document_bytes,
        "needles": n_needles,
        "questions_per_example": n_questions,
        "min_example_bytes": min(lengths) if lengths else 0,
        "max_example_bytes": max(lengths) if lengths else 0,
        "mean_example_bytes": round(sum(lengths) / max(1, len(lengths)), 2),
        "total_bytes": len(blob),
    }
    return blob, stats


def _self_test() -> dict:
    checks = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(condition), "detail": detail})

    blob_a, stats_a = generate(7, 4, 128, 2, 0.05, 0.95)
    blob_b, _stats_b = generate(7, 4, 128, 2, 0.05, 0.95)
    check("deterministic", blob_a == blob_b)
    check("four_examples", blob_a.count("Question:") == 4,
          str(blob_a.count("Question:")))
    check("max_example_bytes", stats_a["max_example_bytes"] > 128,
          str(stats_a["max_example_bytes"]))
    rng = random.Random(11)
    built = build_example(rng, 128, 3)
    text = built["text"]
    target = built["target"]
    check("needles_present",
          all(needle["key"] in text and needle["value"] in text
              for needle in built["needles"]))
    check("question_matches_needle",
          ("Question: What is the secret for archive %s?\nAnswer: %s\n"
           % (target["key"], target["value"])) in text)
    check("unique_keys",
          len({needle["key"] for needle in built["needles"]})
          == len(built["needles"]))
    multi = build_example(random.Random(12), 128, 3, n_questions=3)
    check("multi_question_count", multi["text"].count("Question:") == 3,
          str(multi["text"].count("Question:")))
    check("multi_question_distinct_keys",
          len({target["key"] for target in multi["targets"]}) == 3)
    passed = all(entry["ok"] for entry in checks)
    return {"checks": checks, "passed": passed}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--val-out", default="")
    parser.add_argument("--examples", type=int, default=200)
    parser.add_argument("--val-examples", type=int, default=24)
    parser.add_argument("--document-bytes", type=int, default=128)
    parser.add_argument("--needles", type=int, default=2)
    parser.add_argument("--questions", type=int, default=1,
                        help="question/answer pairs per haystack example "
                             "(1..--needles)")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=0.95)
    parser.add_argument("--window-bytes", type=int, default=0,
                        help="fail unless every example fits in this training "
                             "window (0 disables the check)")
    args = parser.parse_args(argv)

    if args.self_test:
        report = _self_test()
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if not args.out:
        parser.error("--out is required unless --self-test is given")

    train_blob, stats = generate(args.seed, args.examples,
                                 args.document_bytes, args.needles,
                                 args.min_depth, args.max_depth,
                                 args.questions)
    if args.window_bytes > 0 and stats["max_example_bytes"] > args.window_bytes:
        print("ERROR: longest example is %d bytes but training window is %d "
              "bytes; needle + question would be truncated"
              % (stats["max_example_bytes"], args.window_bytes),
              file=sys.stderr)
        return 1
    _write(args.out, train_blob)
    stats["train_bytes"] = len(train_blob)
    if args.val_out:
        val_blob, val_stats = generate(args.seed ^ 0x56554C, args.val_examples,
                                       args.document_bytes, args.needles,
                                       args.min_depth, args.max_depth,
                                       args.questions)
        if args.window_bytes > 0 and val_stats["max_example_bytes"] > args.window_bytes:
            print("ERROR: validation example exceeds training window",
                  file=sys.stderr)
            return 1
        _write(args.val_out, val_blob)
        stats["val_bytes"] = len(val_blob)
        stats["val_max_example_bytes"] = val_stats["max_example_bytes"]
    stats["window_bytes"] = args.window_bytes
    print(json.dumps(stats, sort_keys=True))
    return 0


def _write(path: str, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("%s.tmp.%d" % (target.name, os.getpid()))
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


if __name__ == "__main__":
    sys.exit(main())
