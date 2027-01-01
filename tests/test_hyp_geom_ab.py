#!/usr/bin/env python3
"""Fail-closed admission checks for scripts/wubu_hyp_geom_ab.py.

The harness may only declare an A/B eligible when every (arm, seed) cell
trained successfully, produced a checkpoint, consumed exactly the requested
matched token count, and evaluated every held-out domain.  These tests pin the
record validator and the whole-results gate without spending GPU time.
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("wubu_hyp_geom_ab",
                                              ROOT / "scripts" / "wubu_hyp_geom_ab.py")
ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab)

TOKENS = 2_000_896
DOMAINS = [("wubu", "data/wubu_val.txt"), ("fineweb", "data/fineweb_val.txt")]


def good_record():
    return {
        "train_rc": 0,
        "checkpoint": "/tmp/x.wubu",
        "tokens": TOKENS,
        "eval_rc": 0,
        "val_bpc": 2.33,
        "max_bn2": 0.7,
        "domains": {"wubu": 2.27, "fineweb": 3.90},
    }


def test_good_record_is_admissible():
    assert ab.validate_record(good_record(), TOKENS, DOMAINS, False) == []


def test_failed_train_is_rejected():
    rec = good_record()
    rec["train_rc"] = 1
    assert any("train_rc" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, False))


def test_missing_checkpoint_is_rejected():
    rec = good_record()
    rec["checkpoint"] = None
    assert any("checkpoint" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, False))


def test_unmatched_tokens_are_rejected():
    rec = good_record()
    rec["tokens"] = TOKENS - 1
    assert any("tokens" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, False))


def test_missing_tokens_are_rejected():
    rec = good_record()
    rec["tokens"] = None
    assert any("tokens" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, False))


def test_failed_eval_is_rejected():
    rec = good_record()
    rec["eval_rc"] = 2
    assert any("eval_rc" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, False))


def test_missing_domain_is_rejected():
    rec = good_record()
    del rec["domains"]["fineweb"]
    assert any("fineweb" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, False))


def test_failed_pareto_is_rejected_when_requested():
    rec = good_record()
    rec["pareto_rc"] = 3
    assert ab.validate_record(rec, TOKENS, DOMAINS, False) == []
    assert any("pareto_rc" in p for p in ab.validate_record(rec, TOKENS, DOMAINS, True))


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
    print("hyp_geom_ab harness tests: %d passed" % len(tests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
