#!/usr/bin/env python3
"""Strict numeric regression test for Arm-4 token/compute budget matching.

Confirmed weakness: the earlier pilot compared 116160 student tokens against
960 and quoted the result as a win.  These checks fail closed unless the
budget ledger matches exactly (token-matched) or within one training step
(compute-matched, with teacher cost counted separately), and unless small-n
verifier accuracy carries a Wilson confidence interval.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts" / "wubu_arm4_distill_first_pilot.py"


def _load():
    spec = importlib.util.spec_from_file_location("arm4_pilot", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_wilson_interval_small_n():
    mod = _load()
    perfect = mod.wilson_interval(30, 30)
    assert abs(perfect["low"] - 0.885) < 0.002, perfect
    assert abs(perfect["high"] - 1.0) < 1e-9, perfect
    eight_of_ten = mod.wilson_interval(8, 10)
    assert abs(eight_of_ten["low"] - 0.490) < 0.002, eight_of_ten
    assert abs(eight_of_ten["high"] - 0.943) < 0.002, eight_of_ten
    empty = mod.wilson_interval(0, 0)
    assert empty["low"] == 0.0 and empty["high"] == 1.0


def test_budget_match_fails_on_unmatched():
    mod = _load()
    exact = mod.budget_match(116160, 116160, tolerance=0, relative_tolerance=0.0)
    assert exact["matched"] and exact["delta"] == 0
    unmatched = mod.budget_match(116160, 960, tolerance=0, relative_tolerance=0.0)
    assert not unmatched["matched"]
    assert unmatched["delta"] == -115200
    off_by_step = mod.budget_match(500160, 500416, tolerance=1, relative_tolerance=0.0)
    assert not off_by_step["matched"]
    within_step = mod.budget_match(500160, 500160 + 256, tolerance=256,
                                   relative_tolerance=0.001)
    assert within_step["matched"]


def test_teacher_cost_counted_separately():
    mod = _load()
    student = 115200 + 960
    teacher = 384000 + 4800
    total = student + teacher
    assert total == 504960
    match = mod.budget_match(total, student + teacher, tolerance=0)
    assert match["matched"]


def test_budget_gate_fails_closed():
    mod = _load()
    ok_report = {
        "budgets": {
            "token_budget": {"matched": True},
            "compute_budget": {"matched": True},
        }
    }
    ok = mod.budget_gate_checks([ok_report, ok_report, ok_report], 3)
    assert ok["seeds_at_least_min"] and ok["token_budget_matched"] and ok["compute_budget_matched"]
    bad_token = {
        "budgets": {
            "token_budget": {"matched": False},
            "compute_budget": {"matched": True},
        }
    }
    bad = mod.budget_gate_checks([ok_report, bad_token, ok_report], 3)
    assert not bad["token_budget_matched"]
    bad_compute = {
        "budgets": {
            "token_budget": {"matched": True},
            "compute_budget": {"matched": False},
        }
    }
    badc = mod.budget_gate_checks([ok_report, bad_compute, ok_report], 3)
    assert not badc["compute_budget_matched"]
    too_few = mod.budget_gate_checks([ok_report, ok_report], 3)
    assert not too_few["seeds_at_least_min"]


def test_mean_ci_and_grpo_tokens():
    mod = _load()
    ci = mod.mean_ci([0.10, 0.20, 0.30])
    assert abs(ci["mean"] - 0.20) < 1e-12
    assert ci["low"] < ci["mean"] < ci["high"]
    grpo = {"tasks_per_step": 2, "chunks": [
        {"steps": 15, "tasks": 12, "epochs": 1, "group_size": 8},
        {"steps": 15, "tasks": 12, "epochs": 1, "group_size": 8},
    ]}
    assert mod.grpo_student_tokens(grpo) == 480


def test_energy_source_is_labelled():
    mod = _load()
    out, m = mod.run_subprocess_measured(["/bin/true"], timeout=30)
    assert out == ""
    assert m["energy_source"] in ("rapl", "cpu_time_estimate")
    assert math.isfinite(m["energy_j"]) and m["max_rss_bytes"] > 0


if __name__ == "__main__":
    test_wilson_interval_small_n()
    test_budget_match_fails_on_unmatched()
    test_teacher_cost_counted_separately()
    test_budget_gate_fails_closed()
    test_mean_ci_and_grpo_tokens()
    test_energy_source_is_labelled()
    print("test_arm4_matched_budget: OK")
