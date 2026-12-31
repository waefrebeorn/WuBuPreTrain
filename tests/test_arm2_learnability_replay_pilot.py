#!/usr/bin/env python3
"""Deterministic unit checks for the Arm-2 learnability/replay pilot helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts" / "wubu_arm2_learnability_replay_pilot.py"


def _load():
    spec = importlib.util.spec_from_file_location("arm2_pilot", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_stage_allocation_sums_exactly():
    mod = _load()
    stages = mod.allocate_stages(200, 6)
    assert len(stages) == 6
    assert sum(stages) == 200
    assert all(s >= 0 for s in stages)
    assert mod.allocate_stages(0, 3) == [0, 0, 0]


def test_learnability_window_band_is_inclusive():
    mod = _load()
    scores = {"always": 1.0, "sometimes": 0.5, "often": 0.85, "rare": 0.15, "never": 0.0}
    window = mod.select_learnability_window(scores, 0.15, 0.85)
    assert window == ["often", "rare", "sometimes"]
    assert mod.select_learnability_window(scores, 0.9, 1.0) == ["always"]
    try:
        mod.select_learnability_window(scores, 0.9, 0.1)
        assert False, "lo > hi must raise"
    except ValueError:
        pass


def test_sm2_update_quality_monotone_and_clamped():
    mod = _load()
    ef3, reps3, int3 = mod.sm2_update(2.5, 2, 6, 3)
    ef5, reps5, int5 = mod.sm2_update(2.5, 2, 6, 5)
    assert reps3 == reps5 and int5 >= int3 and ef5 >= ef3
    assert ef3 >= 1.3 and ef5 >= 1.3
    # quality below 3 resets repetition and interval but never drops ease below 1.3
    assert mod.sm2_update(2.5, 3, 15, 0) == (2.5, 0, 1)
    assert mod.sm2_update(1.3, 3, 15, 1) == (1.3, 0, 1)
    # first two successful reviews get the classic SM-2 intervals
    _, reps1, int1 = mod.sm2_update(2.5, 0, 0, 4)
    _, reps2, int2 = mod.sm2_update(2.5, 1, 1, 4)
    assert (reps1, int1) == (1, 1)
    assert (reps2, int2) == (2, 6)


def test_uniform_schedule_matches_budget_and_determinism():
    mod = _load()
    pool = ["d%d" % i for i in range(7)]
    a = mod.uniform_schedule(pool, 6, 4, 42)
    b = mod.uniform_schedule(pool, 6, 4, 42)
    assert a == b
    assert sum(len(stage) for stage in a) == 24
    assert all(len(stage) == 4 for stage in a)
    assert all(cid in pool for stage in a for cid in stage)
    assert mod.uniform_schedule(pool, 6, 4, 43) != a


def test_choose_due_respects_due_first_and_exact_budget():
    mod = _load()
    pool = ["a", "b", "c", "d"]
    state = {
        "a": {"due_stage": 0},
        "b": {"due_stage": 2},
        "c": {"due_stage": 0},
        "d": {"due_stage": 1},
    }
    chosen = mod.choose_due(pool, state, stage=1, per_stage=2)
    assert len(chosen) == 2
    assert chosen == ["a", "c"]
    # more requested than due -> fills from nearest due without exceeding per_stage
    chosen = mod.choose_due(pool, state, stage=0, per_stage=3)
    assert len(chosen) == 3
    assert chosen[0] in ("a", "c")
    # requesting more than pool size still returns the exact budget
    chosen = mod.choose_due(pool, state, stage=0, per_stage=6)
    assert len(chosen) == 6


def test_accuracy_to_quality_scale():
    mod = _load()
    assert mod.accuracy_to_quality(None) == 0
    assert mod.accuracy_to_quality(0.0) == 0
    assert mod.accuracy_to_quality(1.0) == 5
    assert mod.accuracy_to_quality(0.5) == 3
    assert 0 <= mod.accuracy_to_quality(0.42) <= 5


def test_chunk_accuracy_requests_inside_bounds():
    mod = _load()
    text = "x" * 300
    reqs = mod.chunk_accuracy_requests(text, positions=8)
    assert len(reqs) == 8
    for req in reqs:
        assert len(req["prompt"]) == 64
        assert len(req["continuation"]) == 1
    assert mod.chunk_accuracy_requests("short", positions=8) == []


def test_pick_replay_pool_unique_and_deterministic():
    mod = _load()
    docs = [{"domain": "code", "source": "s%d" % (i // 3), "chunk": i % 3,
             "text": "t%d" % i} for i in range(30)]
    p1 = mod.pick_replay_pool(docs, 8)
    p2 = mod.pick_replay_pool(list(reversed(docs)), 8)
    assert [mod.doc_id(d) for d in p1] == [mod.doc_id(d) for d in p2]
    assert len({mod.doc_id(d) for d in p1}) == 8
