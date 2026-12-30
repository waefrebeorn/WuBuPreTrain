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

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_scorecard as es  # noqa: E402
import hf_omni_catalog as catalog  # noqa: E402
import stream_parquet as sp  # noqa: E402

MAX_CHOICE_SPREAD_BYTES = 64


def test_doc_macro_arithmetic():
    """The published before/after rows must reproduce the stated macro."""
    text = (ROOT / "docs" / "PUBLIC_BENCHMARKS.md").read_text()
    start = text.index("### Before / after")
    end = text.find("### ", start + 1)
    section = text[start:end if end != -1 else None]
    benchmarks = {}
    macro = None
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 4:
            continue
        head = cells[0]
        if head == "equal-benchmark macro":
            macro = (float(cells[1]), float(cells[2]))
            continue
        if head == "stratified macro":
            continue
        try:
            before = float(cells[1].strip("* "))
            after = float(cells[2].strip("* "))
        except ValueError:
            continue
        if head and head != "benchmark":
            benchmarks[head] = (before, after)
    assert len(benchmarks) == 7, sorted(benchmarks)
    assert macro is not None
    before_mean = sum(v[0] for v in benchmarks.values()) / len(benchmarks)
    after_mean = sum(v[1] for v in benchmarks.values()) / len(benchmarks)
    assert round(before_mean, 2) == macro[0], (before_mean, macro[0])
    assert round(after_mean, 2) == macro[1], (after_mean, macro[1])
    return {"before_macro": macro[0], "after_macro": macro[1]}


def test_humaneval_choice_balance():
    checked = 0
    offline = list(es._offline_items("humaneval"))
    solutions = [solution for _prompt, solution in es._offline_humaneval_rows()]
    assert len(offline) == len(solutions)
    for index, item in enumerate(offline):
        choices = list(item["choices"])
        assert len(choices) == 4, "humaneval item %d has %d choices" % (index, len(choices))
        assert len(set(choices)) == 4, "humaneval item %d has duplicate choices" % index
        assert 0 <= item["gold"] < len(choices), index
        assert choices[item["gold"]].strip() == solutions[index].strip(), (
            "humaneval item %d gold choice is not the known canonical solution" % index
        )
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
    assert checked == len(offline) and checked >= 8

    # Live-scale pool: 164 rows spanning the real HumanEval byte-length
    # distribution (16..864 bytes) must still be unique and length-matched.
    assert MAX_CHOICE_SPREAD_BYTES == es.MAX_CHOICE_SPREAD_BYTES
    pool = [
        {
            "prompt": "def f%d():\n" % i,
            "canonical_solution": "    x = %d\n" % i + " " * (2 * (i % 48)),
        }
        for i in range(162)
    ]
    pool.append({"prompt": "def f_long():\n", "canonical_solution": "    x = 0\n" + " " * 700})
    pool.append({"prompt": "def f_longest():\n", "canonical_solution": "    x = 0\n" + " " * 860})
    built = es._build_humaneval_items(pool)
    assert len(built) == 164
    live_pool = len(built)
    for index, item in enumerate(built):
        choices = item["choices"]
        assert len(choices) == 4 and len(set(choices)) == 4
        lengths = [len(c) for c in choices]
        assert max(lengths) - min(lengths) <= MAX_CHOICE_SPREAD_BYTES, (
            "live-scale pool spread %d > %d" % (max(lengths) - min(lengths), MAX_CHOICE_SPREAD_BYTES)
        )
        assert choices[item["gold"]] == pool[index]["canonical_solution"]

    # Degenerate body without any mutatable operator still yields three
    # unique, non-canonical distractors through the live builder path.
    canonical = "    return number % 1.0"
    built = es._build_humaneval_items(
        [{"prompt": "def f(number):\n", "canonical_solution": canonical}]
    )
    assert len(built) == 1
    item = built[0]
    choices = item["choices"]
    assert len(set(choices)) == 4 and choices[item["gold"]] == canonical
    assert max(len(c) for c in choices) - min(len(c) for c in choices) <= MAX_CHOICE_SPREAD_BYTES
    for pos, choice in enumerate(choices):
        if pos != item["gold"]:
            assert choice != canonical
    return {"items": checked, "live_scale_pool": live_pool, "spread_cap": MAX_CHOICE_SPREAD_BYTES}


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
    # A missing `+` part contributes nothing: it must not fall back onto an
    # unrelated string column such as `answer` or `query`.
    assert sp.resolve_text_field(row, "problem+missing") == "P"
    assert sp.resolve_text_field(row, "missing+missing2") == ""
    assert sp.resolve_text_field({"Solution": "S"}, "solution") == "S"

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
        "doc_macro": test_doc_macro_arithmetic(),
        "humaneval": test_humaneval_choice_balance(),
        "stream": test_stream_supervision_fields(),
    }
    print(report["schema"] + " " + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
