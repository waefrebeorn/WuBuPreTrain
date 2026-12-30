#!/usr/bin/env python3
"""Deterministic unit checks for the Arm-1 curriculum pilot helpers."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts" / "wubu_arm1_curriculum_pilot.py"


def _load():
    spec = importlib.util.spec_from_file_location("arm1_pilot", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_difficulty_signals_and_ranks():
    mod = _load()
    easy = "the cat sat on the mat. " * 60
    hard = ("Entropy compression metrics require diverse lexical surfaces, "
            "multifaceted punctuation; labyrinthine clauses, and unusual tokens. ") * 20
    assert mod.compression_ratio(easy) < mod.compression_ratio(hard)
    assert mod.mtld("cat " * 30) < mod.mtld(
        "entropy compression metrics require diverse lexical surfaces and clauses")
    assert mod.flesch_reading_ease(easy) > mod.flesch_reading_ease(hard)
    docs = [
        {"domain": "code", "source": "a", "chunk": 0, "text": easy},
        {"domain": "code", "source": "b", "chunk": 0, "text": hard},
    ]
    mod.score_docs(docs)
    cr_ranks = mod.rank_signal(docs, "compression_ratio")
    fl_ranks = mod.rank_signal(docs, "flesch")
    assert cr_ranks[0] < cr_ranks[1]
    # Higher Flesch readability is easier, so its difficulty rank is lower.
    assert fl_ranks[0] < fl_ranks[1]


def test_stage_allocation_and_determinism():
    mod = _load()
    for total in (7, 40, 200, 400, 1000):
        steps = mod.allocate_steps(mod.DEFAULT_STAGES, total)
        assert sum(steps) == total
        assert all(s >= 1 for s in steps)
    easy = "the cat sat on the mat. " * 60
    hard = ("Entropy compression metrics require diverse lexical surfaces, "
            "multifaceted punctuation; labyrinthine clauses, and unusual tokens. ") * 20
    docs = [
        {"domain": "code", "source": "a", "chunk": 0, "text": easy},
        {"domain": "code", "source": "b", "chunk": 0, "text": hard},
    ]
    mod.score_docs(docs)
    by_domain = {"code": docs}
    ranks = {"compression_ratio": {"code": mod.rank_signal(docs, "compression_ratio")}}
    stage = dict(mod.DEFAULT_STAGES[0])
    stage["mix"] = {"code": 1.0}
    a = mod.build_stage_corpus(by_domain, ranks, "compression_ratio", stage, 0,
                               len(mod.DEFAULT_STAGES), "paced", 4096, 7, 0.5, 1)
    b = mod.build_stage_corpus(by_domain, ranks, "compression_ratio", stage, 0,
                               len(mod.DEFAULT_STAGES), "paced", 4096, 7, 0.5, 1)
    assert a == b and len(a) > 0
    assert mod.steps_to_bpc(
        [{"step": 1, "val_bpc": 8.0}, {"step": 11, "val_bpc": 4.0}], 6.0
    ) == 6.0
    assert mod.steps_to_bpc([{"step": 1, "val_bpc": 8.0}], 4.0) is None


def test_no_train_val_source_leak():
    mod = _load()
    train, val, split = mod.collect_domain_docs(
        ROOT, mod.DOMAINS, 384, 0.15, 64 * 1024, 16 * 1024)
    assert train and val
    for domain in mod.DOMAINS:
        assert not (set(split[domain]["train"]) & set(split[domain]["val"]))
    assert any(d["domain"] == "code" for d in train)
    assert any(d["domain"] == "general" for d in val)


if __name__ == "__main__":
    test_difficulty_signals_and_ranks()
    test_stage_allocation_and_determinism()
    test_no_train_val_source_leak()
    print("test_arm1_curriculum_pilot: OK")
