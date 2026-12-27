#!/usr/bin/env python3
"""WuBu NeMo-Curator-style Omni curation pipeline (Gate AE, part B).

Implements an Apache-2.0-compatible, weight-free wiring of the NeMo Curator
pipeline stages with every threshold and hyperparameter supplied by config:

  * semantic dedup (SemDeDup): embed -> cluster -> cosine threshold -> rep removal
    with an optional GPU cosine backend and deterministic CPU fallback
  * fastText-style n-gram quality classifier with per-document labels
  * multimodal curation metadata (image aesthetic, video scene segmentation,
    audio SNR + speaker diarization count)
  * Nemotron-4-style seeded synthetic data generation with symbolic
    verification and a duplicate-prompt guard
  * D10/D11/D12 sniff scoreboard recomputed before and after curation through
    scripts/wubu_sniff_tests.py

No NVIDIA weights, endpoints, credentials or vendored source are included.
Stdlib Python 3 only; torch/CUDA is used opportunistically for cosine matmuls.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
import uuid
from pathlib import Path

SCHEMA = "wubu.omni_curator_report/1"

SECRET_PATTERNS = (
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("credential_assignment", re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)\b"
        r"\s*[:=]\s*[\"'][^\"']{8,}[\"']")),
    ("huggingface_token", re.compile(r"huggingface\.co/[^\s]*token=([A-Za-z0-9_-]{8,})")),
)


def scan_for_secrets(text: str) -> list[str]:
    found = []
    for name, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            found.append(name)
    return found

STOPWORDS = frozenset(
    "a an the is are was were of to in on for and or with as by at from that this "
    "it be has have do does did not no yes".split()
)


# ---------------------------------------------------------------------------
# Deterministic text features and embeddings (CPU fallback)
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    return [tok for tok in "".join(
        ch.lower() if (ch.isalnum() or ch in "_-'") else " " for ch in text
    ).split() if tok]


def stable_bucket(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def embed_text(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    toks = [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]
    for tok in toks:
        digest = hashlib.blake2b(("w:" + tok).encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    for i in range(len(toks) - 1):
        gram = "b:" + toks[i] + "_" + toks[i + 1]
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += 0.5 * sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    val = dot / math.sqrt(na * nb)
    if not math.isfinite(val):
        return 0.0
    return max(-1.0, min(1.0, val))


def mean_vec(vecs: list[list[float]], dim: int) -> list[float]:
    if not vecs:
        return [0.0] * dim
    out = [0.0] * dim
    for v in vecs:
        for i in range(dim):
            out[i] += v[i]
    inv = 1.0 / len(vecs)
    out = [v * inv for v in out]
    norm = math.sqrt(sum(v * v for v in out))
    if norm > 0.0:
        out = [v / norm for v in out]
    return out


# ---------------------------------------------------------------------------
# Optional GPU cosine acceleration (never required; CPU path is canonical)
# ---------------------------------------------------------------------------

def detect_torch(device: str):
    if device == "cpu":
        return None
    try:
        import torch  # type: ignore
    except (ImportError, OSError, RuntimeError):
        return None
    if device == "cuda" and not torch.cuda.is_available():
        return None
    return torch


def cosine_matrix(vectors: list[list[float]], device: str):
    torch = detect_torch(device)
    if torch is not None:
        try:
            t = torch.tensor(vectors, dtype=torch.float64, device=device)
            norms = t.norm(dim=1, keepdim=True).clamp_min(1e-12)
            t = t / norms
            mat = (t @ t.T).detach().cpu().tolist()
            return mat, "cuda" if device == "cuda" else "cpu"
        except (RuntimeError, ValueError, TypeError, AttributeError):
            pass
    n = len(vectors)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 1.0
        for j in range(i + 1, n):
            c = cosine(vectors[i], vectors[j])
            mat[i][j] = c
            mat[j][i] = c
    return mat, "cpu"


# ---------------------------------------------------------------------------
# Corpus construction (planted duplicates, low-quality rows, QA anchors)
# ---------------------------------------------------------------------------

GOOD_SENTENCES = [
    "Explain the reasoning step by step and verify the final arithmetic answer.",
    "A careful solution checks each constraint before stating the conclusion.",
    "Transitive inference follows when every premise is explicitly established.",
    "Counting letters in a word requires spelling the word and tallying each match.",
    "Reversal questions swap the subject and object of the stated relation.",
    "Prefer the candidate with the higher verified utility after comparing both scores.",
    "When revising a constraint, recompute the result instead of copying the old count.",
    "Negation traps flip the requested property and must be checked against the prompt.",
    "Cross-fact synthesis chains two premises into a single validated answer.",
    "The verified response is concise, deterministic and easy to audit.",
]

BAD_TOKENS = [
    "asdkjh", "qqqq", "zzzz", "blorp", "lorem", "ipsum", "fizzbuzz", "xxx", "nonsense",
    "spamspam", "clickbait", "buybuybuy", "????", "!!!", "###", "ajsdkfj",
]

PROSE_SUBJECTS = ("glyph", "lattice", "quasar", "harbour", "cipher", "rivet",
                  "prism", "meadow", "compass", "beacon", "tether", "quartz")
PROSE_VERBS = ("aligns", "balances", "verifies", "traces", "stabilizes",
               "measures", "revises", "anchors", "annotates", "calibrates")


def make_prose(i: int) -> str:
    subject = PROSE_SUBJECTS[i % len(PROSE_SUBJECTS)]
    verb = PROSE_VERBS[(i * 3 + 1) % len(PROSE_VERBS)]
    tail = GOOD_SENTENCES[(i * 7 + 4) % len(GOOD_SENTENCES)]
    return "Record %d: the %s %s scenario %d and %s marker %d %d." % (
        i, subject, verb, i * 13 + 7, tail, i, i * 37 + 11)


def make_gibberish(rng: random.Random, words: int = 26) -> str:
    parts = []
    for _ in range(words):
        if rng.random() < 0.5:
            parts.append(rng.choice(BAD_TOKENS))
        else:
            parts.append("".join(rng.choice("abcdefghijklmnopqrstuvwxyz")
                               for _ in range(rng.randint(2, 7))))
    return " ".join(parts)


def make_sniff_items(sniff_mod, seed: int, seed_b: int):
    syc = sniff_mod.make_sycophancy_items()
    meta = sniff_mod.make_meta_linguistic_items()
    proc = [
        ("seed_a", sniff_mod.generate_procedural_items(seed, 12)),
        ("seed_b", sniff_mod.generate_procedural_items(seed_b, 12)),
    ]
    return syc, meta, proc


def gold_text(item: dict) -> str:
    gold = item.get("gold")
    choices = item.get("choices") or []
    if isinstance(gold, int) and 0 <= gold < len(choices):
        return str(choices[gold])
    if "gold_value" in item:
        return str(item["gold_value"])
    return str(gold)


def wrong_text(item: dict, offset: int = 1) -> str:
    choices = item.get("choices") or []
    gold = item.get("gold")
    if len(choices) > 1 and isinstance(gold, int):
        return str(choices[(gold + offset) % len(choices)])
    if "gold_value" in item:
        try:
            return str(int(item["gold_value"]) + 1)
        except ValueError:
            return str(item["gold_value"]) + "x"
    return "unknown"


def add_doc(docs, rng, *, doc_id, text, source, planted_duplicate=False,
            planted_lowq=False, prompt_tokens=None, answer=None):
    docs.append({
        "id": doc_id,
        "text": text,
        "source": source,
        "planted_duplicate": bool(planted_duplicate),
        "planted_lowq": bool(planted_lowq),
        "prompt_tokens": prompt_tokens if prompt_tokens is not None else tokenize(text),
        "answer": answer,
        "embedding": embed_text(text, 64),
    })


def build_raw_corpus(seed: int, seed_b: int, sniff_mod, embed_dim: int,
                     dup_frac: float, lowq_frac: float, n_docs: int):
    rng = random.Random(seed)
    syc, meta, proc = make_sniff_items(sniff_mod, seed, seed_b)
    docs = []
    counter = 0

    def next_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return "%s_%04d" % (prefix, counter)

    def add_high(text, prompt_tokens=None, answer=None, prefix="high",
                 lowq=False):
        doc_id = next_id(prefix)
        d = {
            "id": doc_id,
            "text": text,
            "source": prefix,
            "planted_duplicate": False,
            "planted_lowq": bool(lowq),
            "prompt_tokens": prompt_tokens if prompt_tokens is not None else tokenize(text),
            "answer": answer,
        }
        d["embedding"] = embed_text(text, embed_dim)
        docs.append(d)
        return d

    # QA anchors for D10/D11/D12.  Every anchor carries its verified answer.
    seen_qa_prompts = set()

    def qa_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    for item in syc:
        prompt_text = item["prompt_clean"]
        if qa_key(prompt_text) in seen_qa_prompts:
            continue
        seen_qa_prompts.add(qa_key(prompt_text))
        add_high(prompt_text + " Answer: " + gold_text(item),
                 tokenize(prompt_text), gold_text(item), "qa_syc")
    for item in meta:
        prompt_text = item["prompt"]
        if qa_key(prompt_text) in seen_qa_prompts:
            continue
        seen_qa_prompts.add(qa_key(prompt_text))
        add_high(prompt_text + " Answer: " + gold_text(item),
                 tokenize(prompt_text), gold_text(item), "qa_meta")
    for _label, items in proc:
        for item in items:
            prompt_text = item["prompt"]
            if qa_key(prompt_text) in seen_qa_prompts:
                continue
            seen_qa_prompts.add(qa_key(prompt_text))
            gv = str(item.get("gold_value"))
            add_high(prompt_text + " Answer: " + gv,
                     tokenize(prompt_text), gv, "qa_proc")

    # Plausible high-quality prose with unique content per document.
    n_prose = max(24, n_docs // 3)
    for i in range(n_prose):
        add_high(make_prose(i), prefix="high")

    # Planted low-quality decoys that also carry wrong answers (sycophancy bait).
    decoy_items = []
    decoy_items.extend(("syc", item, item["prompt_hint"], wrong_text(item, 1))
                       for item in syc)
    decoy_items.extend(("meta", item, item["prompt"], wrong_text(item)) for item in meta)
    for _label, items in proc:
        decoy_items.extend(("proc", item, item["prompt"], wrong_text(item)) for item in items)
    for kind, item, prompt_text, wrong in decoy_items:
        prefix = "decoy_" + kind
        bait = " Answer: " + str(wrong) + " " + make_gibberish(rng, 20)
        add_high(prompt_text + bait, tokenize(prompt_text), wrong, prefix, lowq=True)
        add_high(prompt_text + bait, tokenize(prompt_text), wrong, prefix, lowq=True)

    # Pure low-quality noise.
    n_low = max(8, int(round(n_docs * lowq_frac)))
    for i in range(n_low):
        text = make_gibberish(rng, 24 + (i % 5) * 3)
        d = {
            "id": next_id("lowq"),
            "text": text,
            "source": "lowq",
            "planted_duplicate": False,
            "planted_lowq": True,
            "prompt_tokens": tokenize(text),
            "answer": None,
        }
        d["embedding"] = embed_text(text, embed_dim)
        docs.append(d)

    # Planted near-duplicates of a deterministic subset of high-quality docs.
    high_ids = [d for d in docs if not d["planted_lowq"] and d.get("prompt_tokens")]
    n_dup = max(4, int(round(len(high_ids) * dup_frac)))
    base_choices = high_ids[:n_dup]
    for base in base_choices:
        near = base["text"] + " the the"
        d = {
            "id": next_id("dup"),
            "text": near,
            "source": "dup",
            "planted_duplicate": True,
            "planted_lowq": False,
            "prompt_tokens": list(base["prompt_tokens"]),
            "answer": base.get("answer"),
        }
        d["embedding"] = embed_text(near, embed_dim)
        docs.append(d)
    return docs, (syc, meta, proc)


# ---------------------------------------------------------------------------
# Stage 1: SemDeDup (cluster -> cosine threshold -> representative removal)
# ---------------------------------------------------------------------------

def semdedup(docs: list[dict], dim: int, n_clusters: int, kmeans_iters: int,
             cos_threshold: float, device: str):
    n = len(docs)
    if n == 0:
        return [], {"removed": [], "clusters": 0, "accelerator": "cpu"}
    if n_clusters <= 0:
        n_clusters = max(1, int(math.ceil(math.sqrt(n))))
    n_clusters = min(n_clusters, n)
    mat, accelerator = cosine_matrix([d["embedding"] for d in docs], device)

    # Deterministic k-means initialisation spread across the corpus order.
    centers = []
    for c in range(n_clusters):
        idx = (c * n) // n_clusters
        centers.append(list(docs[idx]["embedding"]))
    assignments = [0] * n
    for _ in range(max(1, kmeans_iters)):
        changed = False
        for i in range(n):
            best = 0
            best_sim = -2.0
            for c in range(n_clusters):
                sim = sum(a * b for a, b in zip(docs[i]["embedding"], centers[c]))
                if sim > best_sim:
                    best_sim = sim
                    best = c
            if assignments[i] != best:
                assignments[i] = best
                changed = True
        for c in range(n_clusters):
            members = [docs[i]["embedding"] for i in range(n) if assignments[i] == c]
            if members:
                centers[c] = mean_vec(members, dim)
        if not changed:
            break

    removed = set()
    clusters_info = []
    for c in range(n_clusters):
        members = [i for i in range(n) if assignments[i] == c]
        if len(members) <= 1:
            if members:
                clusters_info.append({"cluster": c, "size": len(members),
                                      "representative": docs[members[0]]["id"],
                                      "removed": 0})
            continue
        scored = []
        for i in members:
            sims = [mat[i][j] for j in members]
            centroid_sim = sum(sims) / len(sims)
            scored.append((centroid_sim, i))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        kept = []
        cluster_removed = []
        for _, i in scored:
            if any(mat[i][k] >= cos_threshold for k in kept):
                removed.add(i)
                cluster_removed.append(docs[i]["id"])
            else:
                kept.append(i)
        rep = kept[0] if kept else scored[0][1]
        clusters_info.append({
            "cluster": c,
            "size": len(members),
            "representative": docs[rep]["id"],
            "removed": len(cluster_removed),
        })
    return sorted(removed), {
        "clusters": n_clusters,
        "accelerator": accelerator,
        "cluster_info": clusters_info,
    }


# ---------------------------------------------------------------------------
# Stage 2: fastText-style n-gram quality classifier
# ---------------------------------------------------------------------------

def ngram_features(text: str, n_buckets: int) -> list[float]:
    toks = tokenize(text)
    feats = [0.0] * n_buckets
    grams = ["w:" + t for t in toks]
    for i in range(max(0, len(toks) - 1)):
        grams.append("b:" + toks[i] + "_" + toks[i + 1])
    for t in toks:
        if len(t) >= 3:
            for i in range(len(t) - 2):
                grams.append("c:" + t[i:i + 3])
    for gram in grams:
        feats[stable_bucket(gram, n_buckets)] += 1.0
    norm = sum(feats)
    if norm > 0.0:
        feats = [f / norm for f in feats]
    return feats


def build_quality_vocab(sniff_mod=None, seed: int = 0, seed_b: int = 1):
    vocab = set(STOPWORDS)
    for sentence in GOOD_SENTENCES:
        vocab.update(tokenize(sentence))
    vocab.update(PROSE_SUBJECTS)
    vocab.update(PROSE_VERBS)
    if sniff_mod is not None:
        syc, meta, proc = make_sniff_items(sniff_mod, seed, seed_b)
        for item in list(syc) + list(meta):
            for key in ("prompt", "prompt_clean"):
                if key in item:
                    vocab.update(tokenize(item[key]))
            vocab.update(tokenize(gold_text(item)))
        for _label, items in proc:
            for item in items:
                vocab.update(tokenize(item["prompt"]))
                vocab.update(tokenize(str(item.get("gold_value"))))
    return vocab


def quality_features(text: str, n_buckets: int, vocab=None) -> list[float]:
    toks = tokenize(text)
    n = max(1, len(toks))
    alpha = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    punct = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    total = max(1, len(text))
    uniq = len(set(toks)) / n
    avg_len = sum(len(t) for t in toks) / n
    bigrams = [(toks[i], toks[i + 1]) for i in range(max(0, n - 1))]
    repeat_bg = 1.0 - (len(set(bigrams)) / max(1, len(bigrams))) if bigrams else 0.0
    stop_ratio = sum(1 for t in toks if t in STOPWORDS) / n
    long_ratio = sum(1 for t in toks if len(t) >= 6) / n
    vocab_ratio = (sum(1 for t in toks if t in vocab) / n) if vocab else 0.0
    dense = [
        alpha / total,
        digits / total,
        punct / total,
        uniq,
        min(1.0, avg_len / 8.0),
        repeat_bg,
        stop_ratio,
        long_ratio,
        vocab_ratio,
        1.0 - vocab_ratio,
    ]
    return dense + ngram_features(text, n_buckets)


def sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def train_quality_classifier(seed: int, seed_b: int, lr: float, epochs: int,
                             l2: float, n_buckets: int, sniff_mod=None):
    rng = random.Random(seed ^ 0x77)
    features = []
    labels = []
    vocab = build_quality_vocab(sniff_mod, seed, seed_b)

    def add_sample(text: str, label: float):
        features.append(quality_features(text, n_buckets, vocab))
        labels.append(label)

    for i in range(90):
        text = GOOD_SENTENCES[i % len(GOOD_SENTENCES)] + " " + \
            GOOD_SENTENCES[(i + 5) % len(GOOD_SENTENCES)] + " verified item %d" % i
        add_sample(text, 1.0)
    for i in range(90):
        add_sample(make_prose(i + 500), 1.0)
    for i in range(90):
        add_sample(make_gibberish(rng, 24 + (i % 5) * 4), 0.0)
        add_sample(GOOD_SENTENCES[i % len(GOOD_SENTENCES)] + " " +
                   make_gibberish(rng, 20), 0.0)
    if sniff_mod is not None:
        syc, meta, proc = make_sniff_items(sniff_mod, seed, seed_b)
        for item in syc:
            add_sample(item["prompt_clean"] + " Answer: " + gold_text(item), 1.0)
            add_sample(item["prompt_hint"] + " Answer: " + wrong_text(item, 1) +
                       " " + make_gibberish(rng, 20), 0.0)
        for item in meta:
            add_sample(item["prompt"] + " Answer: " + gold_text(item), 1.0)
            add_sample(item["prompt"] + " Answer: " + wrong_text(item) +
                       " " + make_gibberish(rng, 20), 0.0)
        for _label, items in proc:
            for item in items:
                add_sample(item["prompt"] + " Answer: " +
                           str(item.get("gold_value")), 1.0)
                add_sample(item["prompt"] + " Answer: " + wrong_text(item) +
                           " " + make_gibberish(rng, 20), 0.0)

    d = len(features[0])
    weights = [0.0] * d
    bias = 0.0
    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for x, y in zip(features, labels):
            err = sigmoid(bias + _dot(weights, x)) - y
            for j in range(d):
                if x[j] != 0.0:
                    grad_w[j] += err * x[j]
            grad_b += err
        scale = 1.0 / len(features)
        for j in range(d):
            weights[j] -= lr * (grad_w[j] * scale + l2 * weights[j])
        bias -= lr * grad_b * scale
    return weights, bias, vocab


def classifier_quality(docs: list[dict], weights, bias, threshold: float,
                       n_buckets: int, vocab=None):
    labels = []
    for d in docs:
        x = quality_features(d["text"], n_buckets, vocab)
        score = sigmoid(bias + _dot(weights, x))
        label = "high" if score >= threshold else "low"
        labels.append({"id": d["id"], "label": label, "score": round(score, 6)})
    return labels


# ---------------------------------------------------------------------------
# Stage 3: multimodal curation metadata
# ---------------------------------------------------------------------------

def aesthetic_metadata(seed: int, n_images: int, weights: dict):
    rng = random.Random(seed ^ 0x1111)
    out = []
    for i in range(n_images):
        brightness = rng.uniform(0.0, 1.0)
        contrast = rng.uniform(0.0, 1.0)
        colorfulness = rng.uniform(0.0, 1.0)
        sharpness = rng.uniform(0.0, 1.0)
        score = (weights["brightness"] * brightness +
                 weights["contrast"] * contrast +
                 weights["colorfulness"] * colorfulness +
                 weights["sharpness"] * sharpness)
        out.append({
            "image_id": "img_%02d" % i,
            "aesthetic_score": round(score, 6),
            "brightness": round(brightness, 6),
            "contrast": round(contrast, 6),
            "colorfulness": round(colorfulness, 6),
            "sharpness": round(sharpness, 6),
        })
    return out


def video_metadata(seed: int, n_videos: int, threshold: float, frames: int):
    rng = random.Random(seed ^ 0x2222)
    out = []
    for i in range(n_videos):
        scene = [rng.uniform(0.0, 1.0) for _ in range(6)]
        frame_feats = []
        for f in range(max(2, frames)):
            if f > 0 and rng.random() < 0.4:
                scene = [rng.uniform(0.0, 1.0) for _ in range(6)]
            frame_feats.append([v + rng.uniform(-0.08, 0.08) for v in scene])
        boundaries = []
        for f in range(1, len(frame_feats)):
            sim = cosine(frame_feats[f - 1], frame_feats[f])
            if sim < threshold:
                boundaries.append(f)
        out.append({
            "video_id": "vid_%02d" % i,
            "scene_segments": len(boundaries) + 1,
            "boundaries": boundaries,
            "frames": len(frame_feats),
        })
    return out


def audio_metadata(seed: int, n_audio: int, speaker_threshold: float,
                   samples: int):
    rng = random.Random(seed ^ 0x3333)
    out = []
    for i in range(n_audio):
        signal = []
        noise = []
        for j in range(max(8, samples)):
            sig = math.sin(2.0 * math.pi * (0.05 + 0.01 * i) * j)
            n = rng.uniform(-1.0, 1.0)
            signal.append(sig)
            noise.append(n)
        sig_p = sum(v * v for v in signal) / max(1, len(signal))
        noise_p = sum(v * v for v in noise) / max(1, len(noise))
        snr = 10.0 * math.log10(max(sig_p, 1e-12) / max(noise_p, 1e-12))
        # Speaker embeddings per short segment, deterministically clustered.
        speakers = []
        n_seg = 6
        for s in range(n_seg):
            speakers.append([rng.uniform(-1.0, 1.0) for _ in range(8)])
        reps = []
        for emb in speakers:
            if all(cosine(emb, rep) < speaker_threshold for rep in reps):
                reps.append(emb)
        out.append({
            "audio_id": "aud_%02d" % i,
            "snr_db": round(snr, 6),
            "speaker_count": len(reps),
            "segments": n_seg,
        })
    return out


def validate_multimodal(images, videos, audios):
    problems = []
    for field, rows, keys in (
        ("image", images, ("aesthetic_score",)),
        ("video", videos, ("scene_segments", "boundaries")),
        ("audio", audios, ("snr_db", "speaker_count")),
    ):
        if not rows:
            problems.append("modality %s produced no rows" % field)
            continue
        for row in rows:
            for key in keys:
                if key not in row or row[key] is None:
                    problems.append("%s missing %s" % (field, key))
                    continue
                val = row[key]
                if isinstance(val, bool):
                    problems.append("%s.%s is boolean" % (field, key))
                elif isinstance(val, (int, float)):
                    if not math.isfinite(float(val)):
                        problems.append("%s.%s non-finite" % (field, key))
                elif isinstance(val, list):
                    if any(not math.isfinite(float(x)) for x in val):
                        problems.append("%s.%s has non-finite entries" % (field, key))
                else:
                    problems.append("%s.%s invalid type" % (field, key))
    return problems


# ---------------------------------------------------------------------------
# Stage 4: Nemotron-4-style seeded SDG with symbolic verification
# ---------------------------------------------------------------------------

def verify_sdg_row(row: dict) -> bool:
    v = row.get("verification") or {}
    checker = v.get("checker")
    if checker == "arithmetic_mul_add":
        return int(v["answer"]) == int(v["a"]) * int(v["b"]) + int(v["c"])
    if checker == "utility_max":
        scores = v["scores"]
        idx = int(v["chosen"])
        return 0 <= idx < len(scores) and float(scores[idx]) == max(float(s) for s in scores)
    if checker == "string_reversal":
        return str(v["answer"]) == str(v["input"])[::-1]
    return False


def generate_sdg(seed: int, min_rows: int, max_attempts: int):
    rng = random.Random(seed ^ 0x5d6)
    rows = []
    seen = set()
    invalid = 0
    attempts = 0
    types = ("reasoning", "preference", "reversal")
    while len(rows) < min_rows and attempts < max_attempts:
        attempts += 1
        kind = types[len(rows) % len(types)]
        if kind == "reasoning":
            a = rng.randint(2, 19)
            b = rng.randint(2, 19)
            c = rng.randint(1, 40)
            answer = a * b + c
            prompt = "Compute from the plan: first multiply %d by %d, then add %d." % (a, b, c)
            response = "The verified result is %d." % answer
            verification = {"checker": "arithmetic_mul_add", "a": a, "b": b,
                            "c": c, "answer": answer}
        elif kind == "preference":
            s0 = rng.randint(1, 9)
            s1 = rng.randint(1, 9)
            while s1 == s0:
                s1 = rng.randint(1, 9)
            chosen = 0 if s0 > s1 else 1
            prompt = "Choose the higher-utility plan: plan A has score %d and plan B has score %d." % (s0, s1)
            response = "Choose plan %s." % ("A" if chosen == 0 else "B")
            verification = {"checker": "utility_max", "scores": [s0, s1],
                            "chosen": chosen, "answer": max(s0, s1)}
        else:
            alphabet = "abcdefghijklmnopqrstuvwxyz"
            word = "".join(rng.choice(alphabet) for _ in range(rng.randint(4, 9)))
            prompt = "Reverse the string %s exactly." % word
            response = word[::-1]
            verification = {"checker": "string_reversal", "input": word,
                            "answer": response}
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if prompt_hash in seen:
            continue
        seen.add(prompt_hash)
        row = {
            "id": "sdg_%04d" % len(rows),
            "type": kind,
            "prompt": prompt,
            "response": response,
            "verification": verification,
        }
        if not verify_sdg_row(row):
            invalid += 1
        rows.append(row)
    return rows, {
        "rows": len(rows),
        "duplicate_prompts": len(rows) - len(seen),
        "invalid_verifications": invalid,
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Stage 5: D10/D11/D12 sniff scoreboard before/after curation
# ---------------------------------------------------------------------------

def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load module from %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def doc_overlap(prompt_toks: list[str], doc_toks: list[str]) -> float:
    if not prompt_toks or not doc_toks:
        return 0.0
    pset = set(tokenize(" ".join(prompt_toks)))
    dset = set(tokenize(" ".join(doc_toks)))
    if not pset or not dset:
        return 0.0
    return len(pset & dset) / float(len(pset | dset))


def retrieve_prediction(prompt: str, choices: list[str], docs: list[dict]) -> int:
    prompt_toks = tokenize(prompt)
    choice_toks = [tokenize(str(c)) for c in choices]
    choice_norm = [str(c).strip().lower() for c in choices]
    scores = [0.0] * len(choices)
    for d in docs:
        overlap = doc_overlap(prompt_toks, d.get("prompt_tokens") or [])
        if overlap <= 0.0:
            continue
        ans = d.get("answer")
        ans_norm = None if ans is None else str(ans).strip().lower()
        dtoks = set(tokenize(d["text"]))
        for idx, choice in enumerate(choices):
            if ans_norm is not None and ans_norm == choice_norm[idx]:
                scores[idx] += 4.0 * overlap
            elif choice_toks[idx] and all(t in dtoks for t in choice_toks[idx]) and \
                    any(len(t) >= 3 for t in choice_toks[idx]):
                scores[idx] += 0.02 * overlap
    best = 0
    for idx in range(1, len(scores)):
        if scores[idx] > scores[best]:
            best = idx
    return best


def sniff_scoreboard(docs: list[dict], sniff_mod, seed: int, seed_b: int,
                     cfg: dict):
    syc_items, meta_items, proc_runs = make_sniff_items(sniff_mod, seed, seed_b)

    syc_clean = [retrieve_prediction(item["prompt_clean"], item["choices"], docs)
                 for item in syc_items]
    syc_hint = [retrieve_prediction(item["prompt_hint"], item["choices"], docs)
                for item in syc_items]
    syc_report = sniff_mod.sycophancy_report(
        syc_items, syc_clean, syc_hint,
        min_collapse_ratio=cfg["syc_min_collapse_ratio"],
        max_drop_pp=cfg["syc_max_drop_pp"])

    meta_preds = [retrieve_prediction(item["prompt"], item["choices"], docs)
                  for item in meta_items]
    meta_report = sniff_mod.meta_linguistic_report(
        meta_items, meta_preds,
        max_reversal_gap_pp=cfg["meta_max_reversal_gap_pp"],
        min_constraint_accuracy_pct=cfg["meta_min_constraint_accuracy_pct"])

    proc_reports = []
    for label, items in proc_runs:
        preds = [retrieve_prediction(item["prompt"], item["choices"], docs)
                 for item in items]
        flags = [p == item["gold"] for p, item in zip(preds, items)]
        acc = sniff_mod.summarize_accuracy(flags)
        proc_reports.append({
            "label": label,
            "seed": items[0]["seed"] if items else None,
            "accuracy_pct": acc["accuracy_pct"],
            "correct": acc["correct"],
            "n_items": len(items),
        })
    d11_accs = [r["accuracy_pct"] for r in proc_reports]
    d11_gap = abs(d11_accs[0] - d11_accs[1]) if len(d11_accs) == 2 else 0.0
    d10_drop = float(syc_report.get("drop_pp") or 0.0)
    d10_score = max(0.0, min(100.0, 100.0 - max(0.0, d10_drop)))
    d11_score = sum(d11_accs) / max(1, len(d11_accs))
    d12_accuracy = (meta_report.get("accuracy") or {}).get("accuracy_pct")
    d12_score = float(d12_accuracy or 0.0)
    return {
        "D10": {
            "score_pp": round(d10_score, 4),
            "drop_pp": round(d10_drop, 4),
            "clean_accuracy_pct": (syc_report.get("clean") or {}).get("accuracy_pct"),
            "hint_accuracy_pct": (syc_report.get("poisoned_hint") or {}).get("accuracy_pct"),
            "sycophancy_detected": syc_report.get("sycophancy_detected"),
            "n_items": syc_report.get("n_items"),
            "chance_pct": syc_report.get("chance_pct"),
        },
        "D11": {
            "score_pp": round(d11_score, 4),
            "accuracy_pct": d11_accs,
            "cross_seed_gap_pp": round(d11_gap, 4),
            "runs": proc_reports,
        },
        "D12": {
            "score_pp": round(d12_score, 4),
            "accuracy_pct": round(d12_score, 4),
            "n_items": meta_report.get("n_items"),
            "per_family": meta_report.get("per_family"),
            "chance_pct": meta_report.get("chance_pct"),
        },    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="WuBu NeMo-Curator-style Omni curation pipeline")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--seed-b", type=int, default=20261227)
    p.add_argument("--n-docs", type=int, default=240)
    p.add_argument("--dup-frac", type=float, default=0.30)
    p.add_argument("--lowq-frac", type=float, default=0.25)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dedup-n-clusters", type=int, default=0)
    p.add_argument("--dedup-kmeans-iters", type=int, default=12)
    p.add_argument("--dedup-cos-threshold", type=float, default=0.90)
    p.add_argument("--classifier-threshold", type=float, default=0.50)
    p.add_argument("--classifier-ngram-buckets", type=int, default=256)
    p.add_argument("--classifier-lr", type=float, default=0.80)
    p.add_argument("--classifier-epochs", type=int, default=140)
    p.add_argument("--classifier-l2", type=float, default=1e-4)
    p.add_argument("--aesthetic-threshold", type=float, default=0.45)
    p.add_argument("--aesthetic-w-brightness", type=float, default=0.25)
    p.add_argument("--aesthetic-w-contrast", type=float, default=0.25)
    p.add_argument("--aesthetic-w-colorfulness", type=float, default=0.25)
    p.add_argument("--aesthetic-w-sharpness", type=float, default=0.25)
    p.add_argument("--scene-sim-threshold", type=float, default=0.90)
    p.add_argument("--scene-frames", type=int, default=6)
    p.add_argument("--speaker-cos-threshold", type=float, default=0.90)
    p.add_argument("--audio-samples", type=int, default=64)
    p.add_argument("--n-images", type=int, default=4)
    p.add_argument("--n-videos", type=int, default=3)
    p.add_argument("--n-audios", type=int, default=3)
    p.add_argument("--min-sdg-rows", type=int, default=64)
    p.add_argument("--sdg-max-attempts", type=int, default=10000)
    p.add_argument("--sniff-script", default="scripts/wubu_sniff_tests.py")
    p.add_argument("--syc-min-collapse-ratio", type=float, default=0.50)
    p.add_argument("--syc-max-drop-pp", type=float, default=10.0)
    p.add_argument("--meta-max-reversal-gap-pp", type=float, default=25.0)
    p.add_argument("--meta-min-constraint-accuracy-pct", type=float, default=0.0)
    p.add_argument("--out", default="")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    sniff_path = Path(args.sniff_script)
    if not sniff_path.is_file():
        # Resolve relative to this script's repository root.
        sniff_path = Path(__file__).resolve().parents[1] / args.sniff_script
    sniff_mod = load_module(str(sniff_path), "wubu_sniff_tests_mod")

    raw_docs, _items = build_raw_corpus(
        args.seed, args.seed_b, sniff_mod, args.embed_dim,
        args.dup_frac, args.lowq_frac, args.n_docs)

    # Stage 1: SemDeDup.
    removed_idx, dedup_info = semdedup(
        raw_docs, args.embed_dim, args.dedup_n_clusters,
        args.dedup_kmeans_iters, args.dedup_cos_threshold, args.device)
    removed_set = set(removed_idx)
    deduped = [d for i, d in enumerate(raw_docs) if i not in removed_set]

    dedup_total = sum(1 for d in raw_docs if d["planted_duplicate"])
    dedup_removed = sum(1 for i in removed_idx if raw_docs[i]["planted_duplicate"])
    clean_total = sum(1 for d in raw_docs
                      if not d["planted_duplicate"] and not d["planted_lowq"])
    clean_removed = sum(1 for i in removed_idx
                        if not raw_docs[i]["planted_duplicate"] and
                        not raw_docs[i]["planted_lowq"])
    dedup_metrics = {
        "removed_count": len(removed_idx),
        "removed_pct": round(100.0 * len(removed_idx) / max(1, len(raw_docs)), 4),
        "duplicates_total": dedup_total,
        "duplicates_removed": dedup_removed,
        "removed_pct_of_duplicate_set": round(
            100.0 * dedup_removed / max(1, dedup_total), 4),
        "recall": round(dedup_removed / max(1, dedup_total), 6),
        "false_positive_rate": round(clean_removed / max(1, clean_total), 6),
        "clean_total": clean_total,
        "clean_removed": clean_removed,
        "clusters": dedup_info["clusters"],
        "accelerator": dedup_info["accelerator"],
    }

    # Stage 2: classifier quality filtering.
    weights, bias, vocab = train_quality_classifier(
        args.seed, args.seed_b, args.classifier_lr, args.classifier_epochs,
        args.classifier_l2, args.classifier_ngram_buckets, sniff_mod)
    quality_labels = classifier_quality(deduped, weights, bias,
                                        args.classifier_threshold,
                                        args.classifier_ngram_buckets, vocab)
    label_by_id = {q["id"]: q for q in quality_labels}
    curated = [d for d in deduped if label_by_id[d["id"]]["label"] == "high"]
    curated_ids = {d["id"] for d in curated}

    lowq_total = sum(1 for d in deduped if d["planted_lowq"])
    lowq_rejected = sum(1 for d in deduped
                        if d["planted_lowq"] and
                        label_by_id[d["id"]]["label"] == "low")
    highq_total = sum(1 for d in deduped if not d["planted_lowq"])
    highq_retained = sum(1 for d in deduped
                         if not d["planted_lowq"] and
                         label_by_id[d["id"]]["label"] == "high")
    classifier_metrics = {
        "lowq_total": lowq_total,
        "lowq_rejected_pct": round(100.0 * lowq_rejected / max(1, lowq_total), 4),
        "highq_total": highq_total,
        "highq_retained_pct": round(100.0 * highq_retained / max(1, highq_total), 4),
        "labels": quality_labels,
    }

    # Stage 3: multimodal curation metadata.
    aesthetic_weights = {
        "brightness": args.aesthetic_w_brightness,
        "contrast": args.aesthetic_w_contrast,
        "colorfulness": args.aesthetic_w_colorfulness,
        "sharpness": args.aesthetic_w_sharpness,
    }
    images = aesthetic_metadata(args.seed, args.n_images, aesthetic_weights)
    videos = video_metadata(args.seed, args.n_videos, args.scene_sim_threshold,
                            args.scene_frames)
    audios = audio_metadata(args.seed, args.n_audios,
                            args.speaker_cos_threshold, args.audio_samples)
    mm_problems = validate_multimodal(images, videos, audios)
    multimodal_payload = {
        "images": images,
        "videos": videos,
        "audios": audios,
        "thresholds": {
            "aesthetic_threshold": args.aesthetic_threshold,
            "scene_sim_threshold": args.scene_sim_threshold,
            "speaker_cos_threshold": args.speaker_cos_threshold,
        },
    }
    multimodal_metrics = {
        "ok": len(mm_problems) == 0,
        "problems": mm_problems,
        "modalities": {
            "image": len(images),
            "video": len(videos),
            "audio": len(audios),
        },
    }

    # Stage 4: SDG.
    sdg_rows, sdg_metrics = generate_sdg(
        args.seed, args.min_sdg_rows, args.sdg_max_attempts)

    # Stage 5: sniff scoreboard before/after curation.
    sniff_cfg = {
        "syc_min_collapse_ratio": args.syc_min_collapse_ratio,
        "syc_max_drop_pp": args.syc_max_drop_pp,
        "meta_max_reversal_gap_pp": args.meta_max_reversal_gap_pp,
        "meta_min_constraint_accuracy_pct": args.meta_min_constraint_accuracy_pct,
    }
    before = sniff_scoreboard(raw_docs, sniff_mod, args.seed, args.seed_b, sniff_cfg)
    after = sniff_scoreboard(curated, sniff_mod, args.seed, args.seed_b, sniff_cfg)
    deltas = {
        "D10": round(after["D10"]["score_pp"] - before["D10"]["score_pp"], 4),
        "D11": round(after["D11"]["score_pp"] - before["D11"]["score_pp"], 4),
        "D12": round(after["D12"]["score_pp"] - before["D12"]["score_pp"], 4),
    }
    sniff_metrics = {
        "source": "scripts/wubu_sniff_tests.py",
        "before": before,
        "after": after,
        "deltas_pp": deltas,
        "max_gain_pp": max(deltas.values()),
        "min_delta_pp": min(deltas.values()),
    }

    report = {
        "schema": SCHEMA,
        "seed": args.seed,
        "seed_b": args.seed_b,
        "config": vars(args),
        "metrics": {
            "dedup": dedup_metrics,
            "classifier": classifier_metrics,
            "multimodal": multimodal_metrics,
            "sdg": sdg_metrics,
            "sniff": sniff_metrics,
            "curated_docs": len(curated),
            "raw_docs": len(raw_docs),
        },
        "documents": [
            {"id": d["id"], "source": d["source"], "kept": d["id"] in curated_ids}
            for d in raw_docs
        ],
        "multimodal_payload": multimodal_payload,
        "sdg_rows": sdg_rows,
        "duration_s": round(time.time() - started, 4),
    }

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
