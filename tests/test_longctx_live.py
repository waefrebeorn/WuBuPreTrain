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
    checks = [0]

    def check(name, condition, detail=""):
        checks[0] += 1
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

    # Paged NIAH harness: a stub scorer lets us assert that the resident /
    # evicted split comes from real page residency, not from a depth label.
    def _stub_correct(groups):
        return ([{"chosen": group["gold"], "margin": 0.0}
                 for group in groups], 0.0)

    def _stub_wrong(groups):
        return ([{"chosen": (group["gold"] + 1) % len(group["choices"]),
                  "margin": -0.5} for group in groups], 0.0)

    paged = module.run_checkpoint_niah_paged(
        Path("unused"), Path("unused"), [1024], 4, 4242, 10.0,
        page_bytes=256, resident_frac=0.25, top_k=1,
        depths=[0.1, 0.3, 0.6, 0.9], scorer=_stub_correct)
    check("paged_status_above_chance", paged["status"] == "LIVE_ABOVE_CHANCE",
          json.dumps({k: paged[k] for k in ("status", "evicted_paged_recall",
                                            "resident_recall")}))
    check("paged_paging_executed", paged["paging_executed"] is True)
    check("paged_evictions", paged["evictions"] > 0, str(paged["evictions"]))
    check("paged_reloads", paged["reloads"] == 3 and paged["disk_reads"] == 3,
          str((paged["reloads"], paged["disk_reads"])))
    check("paged_two_regimes",
          paged["resident"]["n"] == 1 and paged["evicted"]["n"] == 3,
          str((paged["resident"], paged["evicted"])))
    check("paged_reload_confirmed", paged["evicted_reload_confirmed"] is True)
    context = paged["per_context"][0]
    evicted_query = [q for q in context["queries"] if q["regime"] == "evicted"][0]
    check("paged_query_reloaded",
          evicted_query["needle_reloaded_from_disk"] is True
          and evicted_query["needle_page"] in evicted_query["reloaded_pages"])

    paged_wrong = module.run_checkpoint_niah_paged(
        Path("unused"), Path("unused"), [1024], 2, 4242, 10.0,
        page_bytes=256, resident_frac=0.25, top_k=1,
        depths=[0.1, 0.9], scorer=_stub_wrong)
    check("paged_wrong_stays_weak",
          paged_wrong["status"] == "CONFIRMED_WEAKNESS"
          and paged_wrong["evicted_paged_recall"] == 0.0,
          str(paged_wrong["evicted_paged_recall"]))

    # A harness that never evicts must fail closed instead of reporting a
    # resident/evicted split.
    no_evict = module.run_checkpoint_niah_paged(
        Path("unused"), Path("unused"), [1024], 2, 4242, 10.0,
        page_bytes=256, resident_frac=1.0, top_k=1,
        depths=[0.1, 0.9], scorer=_stub_correct)
    check("paged_no_eviction_fails_closed",
          no_evict["paging_executed"] is False
          and no_evict["evictions"] == 0
          and no_evict["status"] == "NOT_PAGED",
          json.dumps({"evictions": no_evict["evictions"],
                      "status": no_evict["status"]}))

    # The retriever must actually reload the page containing the needle; the
    # evicted query is scored only when its page has been re-read from disk.
    def _stub_inspect_prompt(groups):
        check("paged_prompt_has_resident_prefix",
              all("Question: What is the secret for archive" in g["prompt"]
                  for g in groups))
        return ([{"chosen": group["gold"], "margin": 0.0}
                 for group in groups], 0.0)

    module.run_checkpoint_niah_paged(
        Path("unused"), Path("unused"), [1024], 2, 4242, 10.0,
        page_bytes=256, resident_frac=0.25, top_k=1,
        depths=[0.1, 0.9], scorer=_stub_inspect_prompt)

    # No depth-label proxy may remain in the scorecard or sniff needle helper.
    scorecard_spec = importlib.util.spec_from_file_location(
        "eval_scorecard", ROOT / "scripts" / "eval_scorecard.py")
    scorecard = importlib.util.module_from_spec(scorecard_spec)
    assert scorecard_spec.loader is not None
    scorecard_spec.loader.exec_module(scorecard)
    offline_items = scorecard._offline_niah_single_items(probe_bytes=256)
    check("scorecard_no_depth_bucket",
          not hasattr(scorecard, "_niah_bucket")
          and all("bucket" not in item for item in offline_items))
    aggregate = scorecard._aggregate_outcomes([
        {"correct_norm": True, "correct_raw": True, "random_baseline": 25.0,
         "canonical_bpc": None, "bucket": item.get("bucket")}
        for item in offline_items
    ])
    check("scorecard_no_fake_paged_recall",
          "resident_recall" not in aggregate
          and "evicted_paged_recall" not in aggregate)
    sniff_text = (ROOT / "scripts" / "wubu_sniff_tests.py").read_text(
        encoding="utf-8")
    check("sniff_no_depth_paged_label",
          '"paged": index == n_needles - 1' not in sniff_text)

    if failures:
        for failure in failures:
            print("FAIL: %s" % failure, file=sys.stderr)
        return 1
    print("test_longctx_live: %d checks passed" % checks[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
