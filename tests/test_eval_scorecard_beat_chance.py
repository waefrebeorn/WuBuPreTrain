#!/usr/bin/env python3
"""Gate DB: scorecard below-chance scoring and supervision regressions.

Two root causes for the live ``macro_average.acc_norm`` falling below the
random baseline are pinned here as strict numeric checks:

1. HumanEval choice construction.  One-line stubs (``pass`` /
   ``raise NotImplementedError``) and a superset of the gold (canonical plus
   an unreachable ``return None``) are far outside the gold's byte-length
   bucket or still functionally correct, so the byte-normalised ``mean_logp``
   ranking cannot compare them fairly.  Every distractor must be a wrong,
   length-matched mutation.
2. Streaming supervision.  The default training mix streamed prompt-only
   columns (``PleIAs/SYNTH`` ``query`` and ``open-r1/OpenR1-Math-220k``
   ``problem``); answer-bearing columns must be concatenated per row.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_scorecard as es  # noqa: E402
import hf_omni_catalog as catalog  # noqa: E402
import stream_parquet as sp  # noqa: E402

MAX_CHOICE_SPREAD_BYTES = 64


def test_humaneval_choice_balance():
    checked = 0
    for index, item in enumerate(es._offline_items("humaneval")):
        choices = list(item["choices"])
        assert len(choices) == 4, "humaneval item %d has %d choices" % (index, len(choices))
        assert len(set(choices)) == 4, "humaneval item %d has duplicate choices" % index
        assert item["gold"] == item["canonical_index"], index
        assert 0 <= item["gold"] < len(choices), index
        lengths = [len(choice) for choice in choices]
        spread = max(lengths) - min(lengths)
        assert spread <= MAX_CHOICE_SPREAD_BYTES, (
            "humaneval item %d choice length spread %d > %d"
            % (index, spread, MAX_CHOICE_SPREAD_BYTES)
        )
        for pos, choice in enumerate(choices):
            if pos == item["gold"]:
                continue
            assert choice.strip() not in ("pass", "raise NotImplementedError"), (
                "humaneval item %d kept a length-outlier stub distractor" % index
            )
        checked += 1
    assert checked == len(es._offline_items("humaneval")) and checked >= 8

    # Cross-item distractors stay inside a tight byte-length bucket when the
    # pool has enough rows (live HumanEval has 164).
    pool = [
        {"prompt": "def f%d():\n" % i, "canonical_solution": "    x = %d\n" % i + " " * (i * 2)}
        for i in range(6)
    ]
    built = es._build_humaneval_items(pool)
    assert len(built) == 6
    for item in built:
        choices = item["choices"]
        assert len(set(choices)) == 4
        lengths = [len(c) for c in choices]
        assert max(lengths) - min(lengths) <= 12, lengths
        assert choices[item["gold"]].startswith("    x = ")

    # Degenerate body without any mutatable operator still yields three
    # unique, non-canonical distractors and stays inside the length bucket.
    canonical = "    return number % 1.0"
    item = es._make_humaneval_item("def f(number):\n", canonical, 0)
    choices = item["choices"]
    assert len(set(choices)) == 4 and choices[item["gold"]] == canonical
    assert max(len(c) for c in choices) - min(len(c) for c in choices) <= 48
    for pos, choice in enumerate(choices):
        if pos != item["gold"]:
            assert choice != canonical
    return {"items": checked, "spread_cap": MAX_CHOICE_SPREAD_BYTES}


def test_stream_supervision_fields():
    row = {
        "query": "Q",
        "synthetic_reasoning": "R",
        "synthetic_answer": "A",
        "problem": "P",
        "solution": "S",
        "answer": "42",
    }
    assert sp.resolve_text_field(row, "query+synthetic_reasoning+synthetic_answer") == "Q\n\nR\n\nA"
    assert sp.resolve_text_field(row, "problem+solution+answer") == "P\n\nS\n\n42"
    assert sp.resolve_text_field(row, "problem+missing").startswith("P\n\n")

    specs = {spec["dataset"]: spec["field"] for spec in catalog.stream_profile_specs("default")}
    synth_field = specs["PleIAs/SYNTH"]
    math_field = specs["open-r1/OpenR1-Math-220k"]
    assert synth_field != "query" and "synthetic_reasoning" in synth_field and "synthetic_answer" in synth_field
    assert math_field != "problem" and "solution" in math_field
    return {"synth_field": synth_field, "math_field": math_field}


def main():
    report = {
        "schema": "wubu.beat_chance_gate/1",
        "passed": True,
        "humaneval": test_humaneval_choice_balance(),
        "stream": test_stream_supervision_fields(),
    }
    print(report["schema"] + " " + __import__("json").dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
