#!/usr/bin/env python3
"""Strict numeric gate for live NIAH retrieval reports.

Consumes the JSON report written by ``scripts/wubu_longctx_1m_live.py`` and
fails closed unless the reported checkpoint cleared the chance baseline with
enough trials:

  * ``n_queries >= --min-queries`` (default 12) so the p-value is meaningful,
  * ``accuracy_pct >= --min-accuracy-pct`` (default 50.0),
  * one-sided binomial ``p_value < --alpha`` (default 0.05) recomputed here
    from ``correct`` / ``n_queries`` at the 25% four-choice chance rate, so a
    hand-edited ``p_value`` cannot make the gate pass.

A gate that is fed chance-level or under-powered numbers must exit non-zero;
that is the numeric regression that keeps NIAH marked CONFIRMED_WEAKNESS.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CHANCE_FOUR_CHOICE = 0.25
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_QUERIES = 12
DEFAULT_MIN_ACCURACY_PCT = 50.0


def binomial_upper_tail(correct: int, n: int, chance: float) -> float:
    """One-sided P(X >= correct) for X ~ Binomial(n, chance)."""
    if n <= 0:
        return 1.0
    correct = max(0, min(int(correct), int(n)))
    total = 0.0
    for k in range(correct, n + 1):
        total += math.comb(n, k) * (chance ** k) * ((1.0 - chance) ** (n - k))
    return min(1.0, max(0.0, total))


def evaluate(summary: dict, *, min_queries: int, min_accuracy_pct: float,
             alpha: float, chance: float = CHANCE_FOUR_CHOICE) -> dict:
    correct = int(summary.get("correct", 0))
    n_queries = int(summary.get("n_queries", 0))
    accuracy_pct = 100.0 * correct / n_queries if n_queries > 0 else 0.0
    p_value = binomial_upper_tail(correct, n_queries, chance)
    failures = []
    if n_queries < min_queries:
        failures.append("n_queries %d < %d (not enough trials for a meaningful "
                        "p-value)" % (n_queries, min_queries))
    if accuracy_pct < min_accuracy_pct:
        failures.append("accuracy %.2f%% < %.2f%%"
                        % (accuracy_pct, min_accuracy_pct))
    if not p_value < alpha:
        failures.append("p_value %.6g >= alpha %.4g (does not clear chance)"
                        % (p_value, alpha))
    reported_p = summary.get("p_value")
    if reported_p is not None and abs(float(reported_p) - p_value) > 1e-4:
        failures.append("reported p_value %s disagrees with recomputed %.6g"
                        % (reported_p, p_value))
    if summary.get("status") not in (None, "LIVE_ABOVE_CHANCE"):
        failures.append("status %r is not LIVE_ABOVE_CHANCE"
                        % summary.get("status"))
    return {
        "passed": not failures,
        "correct": correct,
        "n_queries": n_queries,
        "accuracy_pct": round(accuracy_pct, 4),
        "p_value": round(p_value, 8),
        "min_queries": int(min_queries),
        "min_accuracy_pct": float(min_accuracy_pct),
        "alpha": float(alpha),
        "failures": failures,
    }


def _extract_summary(report: dict) -> dict:
    if "checkpoint_niah_ruler" in report and isinstance(
            report["checkpoint_niah_ruler"], dict):
        return report["checkpoint_niah_ruler"]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--min-queries", type=int, default=DEFAULT_MIN_QUERIES)
    parser.add_argument("--min-accuracy-pct", type=float,
                        default=DEFAULT_MIN_ACCURACY_PCT)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print("ERROR: cannot read report %s: %s" % (args.report, exc),
              file=sys.stderr)
        return 2
    summary = _extract_summary(report)
    verdict = evaluate(summary, min_queries=args.min_queries,
                       min_accuracy_pct=args.min_accuracy_pct, alpha=args.alpha)
    text = json.dumps(verdict, indent=2, sort_keys=True)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
