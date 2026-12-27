#!/usr/bin/env python3
"""Offline fixtures for scripts/wubu_longctx_1m_live.py (Phase 11 Lane 3)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "wubu_longctx_1m_live.py"


def load_module():
    spec = importlib.util.spec_from_file_location("wubu_longctx_1m_live", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    module = load_module()
    failures = []

    def check(name, condition, detail=""):
        if not condition:
            failures.append("%s: %s" % (name, detail))

    report = module._self_test()
    check("self_test_passed", report["passed"], str(report.get("n_failed")))
    check("self_test_has_checks", report["n_checks"] >= 10)

    # binomial tail honesty: chance-level accuracy must not be "above chance"
    p = module.binomial_upper_tail(5, 10, 0.5)
    check("chance_not_significant", p >= 0.05, str(p))
    p_high = module.binomial_upper_tail(10, 10, 0.5)
    check("perfect_is_significant", p_high < 0.05, str(p_high))

    # A below-chance sniff charge must stay CONFIRMED_WEAKNESS.
    charge = module._sniff_charge(
        {"accuracy_pct": 50.0, "n_items": 12, "chance_pct": 50.0,
         "live_model_scored": True},
        correct=6, n=12, chance_pct=50.0)
    check("weak_charge_confirmed", charge["status"] == "CONFIRMED_WEAKNESS",
          json.dumps(charge))
    strong = module._sniff_charge(
        {"accuracy_pct": 100.0, "n_items": 20, "chance_pct": 25.0,
         "live_model_scored": True},
        correct=20, n=20, chance_pct=25.0)
    check("strong_charge_rebutted", strong["status"] == "REBUTTED_WITH_PROOF",
          json.dumps(strong))

    # build_niah_ruler determinism and gold placement
    built = module.build_niah_ruler(1024, 4, 11)
    check("builder_needles", len(built["needles"]) == 4)
    check("builder_queries", len(built["queries"]) == 4)
    check("builder_unique_keys",
          len({n["key"] for n in built["needles"]}) == 4)
    for query in built["queries"]:
        check("gold_in_range", 0 <= query["gold"] < 4)
        check("choices_unique", len(set(query["choices"])) == 4)
        check("prompt_has_key", query["key"] in query["prompt"])

    # parser for the pager bench JSON line
    line = ('{"bench":"wubu_kvfs_pager_needle","haystack_tokens":16,"pages":2,'
            '"n_queries":1,"n_needles":1,"top1_rate":1.0,"topk_rate":1.0,'
            '"io_write_bytes":256,"bytes_per_token":16.0,"needle_found":true,'
            '"needle_payload_verified":true,"elapsed_sec":0.01,"tok_per_sec":1.0,'
            '"resident_ram_bytes":64}')
    parsed = module._parse_pager_bench("noise\n" + line + "\n")
    check("pager_parse", parsed["bytes_per_token"] == 16.0, str(parsed))

    # atomic write must leave no .tmp sibling
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "out.json"
        module._atomic_write(str(target), json.dumps({"ok": True}))
        check("atomic_write_created", target.is_file())
        leftovers = [name for name in os.listdir(tmpdir) if ".tmp." in name]
        check("atomic_write_no_leftover", not leftovers, str(leftovers))

    if failures:
        for failure in failures:
            print("FAIL: %s" % failure, file=sys.stderr)
        return 1
    print("test_longctx_live: %d checks passed" % 16)
    return 0


if __name__ == "__main__":
    sys.exit(main())
