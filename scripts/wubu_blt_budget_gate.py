#!/usr/bin/env python3
"""Compute-matched BLT quality comparison helper for Gate R.

Parses WuBu training/eval logs and reports the budgets actually consumed by a
raw byte-window run and an entropy-patched run:

  * effective byte window (the ``ctx=`` printed by the model after
    ``wubu_effective_byte_window`` scaling)
  * optimizer ``steps=`` and trained byte ``tokens=``
  * held-out validation BPC

A quality verdict is budget-aware: when the effective windows, step counts, or
token budgets differ beyond the configured tolerances the verdict is
``UNMATCHED`` and a BPC win can never be claimed.  Every threshold is
configurable via CLI or environment.

The ``--self-test`` mode proves the regression invariants:
  1. the historical mismatched raw window (64 vs 256 bytes) is detected;
  2. a matched raw control (identical window, steps and tokens) passes;
  3. a lower entropy BPC cannot bypass byte/step parity to claim BPC_WIN;
  4. ``--strict-quality`` fails closed on a matched-budget CONFIRMED_WEAKNESS
     or unmatched budget, and invalid (NaN/Inf/negative) max_bpc_regression
     values are rejected instead of silently disabling the threshold.

Exit-code contract for ``compare``:
  0  pass (default mode reports CONFIRMED_WEAKNESS without failing)
  2  budget UNMATCHED with ``--require-budget-match``
  3  throughput failure with ``--enforce-throughput``
  4  input/parse/validation error (including non-finite/negative thresholds)
  5  ``--strict-quality``: any measured BPC regression or UNMATCHED budget
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_UNMATCHED = 2
EXIT_THROUGHPUT = 3
EXIT_INPUT = 4
EXIT_QUALITY = 5

_HEADER_CTX_RE = re.compile(r"Training[^\n]*?\bctx=(\d+)")
_HEADER_TOKSTEP_RE = re.compile(r"\((\d+) tok/step\)")
_DONE_RE = re.compile(
    r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)"
)
_EVAL_RE = re.compile(
    r"OVERALL val \([^)]*\): loss=([0-9.]+)\s+BPC=([0-9.]+)"
)


def _env_float(name: str, fallback: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return fallback
    return float(raw)


def parse_train_log(text: str) -> dict:
    """Parse the header and Done line from a WuBu training log."""
    ctx_matches = _HEADER_CTX_RE.findall(text)
    tokstep_matches = _HEADER_TOKSTEP_RE.findall(text)
    done_matches = _DONE_RE.findall(text)
    if not ctx_matches or not done_matches:
        raise ValueError("missing effective ctx or Done! line in training log")
    steps_s, tokens_s, time_s, tps_s = done_matches[-1]
    steps = int(steps_s)
    tokens = int(tokens_s)
    wall = float(time_s)
    tps = float(tps_s)
    if steps <= 0 or tokens < 0 or wall < 0.0 or not math.isfinite(wall):
        raise ValueError(f"invalid training metrics steps={steps} tokens={tokens} time={wall}")
    if not math.isfinite(tps) or tps < 0.0:
        raise ValueError(f"invalid tokens/sec {tps}")
    ctx = int(ctx_matches[-1])
    tok_per_step = int(tokstep_matches[-1]) if tokstep_matches else 0
    return {
        "steps": steps,
        "tokens": tokens,
        "wall_seconds": wall,
        "tokens_per_second": tps,
        "effective_ctx": ctx,
        "tokens_per_step": tok_per_step,
    }


def parse_eval_bpc(text: str) -> float:
    """Parse the held-out BPC from a WuBu eval log."""
    matches = _EVAL_RE.findall(text)
    if not matches:
        raise ValueError("missing OVERALL val BPC line in eval log")
    bpc = float(matches[-1][1])
    if not (math.isfinite(bpc) and 0.0 < bpc < 16.0):
        raise ValueError(f"invalid eval BPC={bpc}")
    return bpc


def _rel_diff(left: float, right: float) -> float:
    scale = max(abs(left), abs(right))
    if scale == 0.0:
        return 0.0
    return abs(left - right) / scale


def _validate_tolerance(name: str, value: float) -> float:
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"invalid {name}={value} (must be finite and >= 0)")
    return value


def _validate_max_bpc_regression(value: float) -> float:
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(
            f"invalid max_bpc_regression={value} (must be finite and >= 0)"
        )
    return value


def budget_pairs(
    raw_stats: list[dict],
    ent_stats: list[dict],
    ctx_tolerance: float,
    token_tolerance: float,
    step_tolerance: float,
) -> tuple[bool, list[dict]]:
    """Compare each raw/entropy run pair; all pairs must match."""
    _validate_tolerance("ctx_tolerance", ctx_tolerance)
    _validate_tolerance("token_tolerance", token_tolerance)
    _validate_tolerance("step_tolerance", step_tolerance)
    if len(raw_stats) != len(ent_stats):
        raise ValueError("raw and entropy run counts differ")
    pairs = []
    matched = True
    for raw, ent in zip(raw_stats, ent_stats):
        ctx_diff = _rel_diff(raw["effective_ctx"], ent["effective_ctx"])
        token_diff = _rel_diff(raw["tokens"], ent["tokens"])
        step_diff = _rel_diff(raw["steps"], ent["steps"])
        pair_ok = (
            ctx_diff <= ctx_tolerance
            and token_diff <= token_tolerance
            and step_diff <= step_tolerance
        )
        matched = matched and pair_ok
        pairs.append(
            {
                "matched": pair_ok,
                "ctx_diff": ctx_diff,
                "token_diff": token_diff,
                "step_diff": step_diff,
                "raw": raw,
                "entropy": ent,
            }
        )
    return matched, pairs


def quality_verdict(
    raw_bpc: float,
    ent_bpc: float,
    matched: bool,
    max_bpc_regression: float,
) -> str:
    """Budget-aware quality verdict; unmatched can never claim BPC_WIN."""
    _validate_max_bpc_regression(max_bpc_regression)
    if not (math.isfinite(raw_bpc) and math.isfinite(ent_bpc)):
        raise ValueError(f"invalid BPC values raw={raw_bpc} entropy={ent_bpc}")
    if not matched:
        return "UNMATCHED"
    delta = ent_bpc - raw_bpc
    if delta > max_bpc_regression:
        return "CONFIRMED_WEAKNESS"
    if delta < 0.0:
        return "BPC_WIN"
    if delta > 0.0:
        return "BPC_REGRESSION_WITHIN_TOLERANCE"
    return "BPC_EQUAL"


def _aggregate(values: list[float]) -> float:
    return statistics.fmean(values)


def build_report(
    raw_stats: list[dict],
    ent_stats: list[dict],
    raw_bpcs: list[float],
    ent_bpcs: list[float],
    ctx_tolerance: float,
    token_tolerance: float,
    step_tolerance: float,
    max_bpc_regression: float,
    enforce_throughput: bool,
    min_cost_adjusted_ratio: float,
) -> dict:
    if len(raw_bpcs) == 1:
        raw_bpcs = raw_bpcs * len(raw_stats)
    if len(ent_bpcs) == 1:
        ent_bpcs = ent_bpcs * len(ent_stats)
    if len(raw_bpcs) != len(raw_stats) or len(ent_bpcs) != len(ent_stats):
        raise ValueError("eval log count must be 1 or match the training log count")

    matched, pairs = budget_pairs(
        raw_stats, ent_stats, ctx_tolerance, token_tolerance, step_tolerance
    )
    raw_bpc = _aggregate(raw_bpcs)
    ent_bpc = _aggregate(ent_bpcs)
    bpc_delta = ent_bpc - raw_bpc

    raw_bps = statistics.median(s["tokens_per_second"] for s in raw_stats)
    ent_bps = statistics.median(s["tokens_per_second"] for s in ent_stats)
    raw_score = raw_bps / raw_bpc
    ent_score = ent_bps / ent_bpc
    cost_adjusted_ratio = (ent_score / raw_score) if raw_score > 0.0 else 0.0

    verdict = quality_verdict(raw_bpc, ent_bpc, matched, max_bpc_regression)

    throughput_ok = True
    throughput_error = ""
    if enforce_throughput:
        if not (ent_bps > raw_bps):
            throughput_ok = False
            throughput_error = (
                f"entropy bytes/sec {ent_bps:.1f} <= raw {raw_bps:.1f}"
            )
        elif not (ent_score >= raw_score * min_cost_adjusted_ratio):
            throughput_ok = False
            throughput_error = (
                f"entropy BPC/wall-sec {ent_score:.1f} < {raw_score:.1f} "
                f"(cost_adjusted_ratio={cost_adjusted_ratio:.4f} < "
                f"{min_cost_adjusted_ratio:.4f})"
            )

    raw_tokens_total = sum(s["tokens"] for s in raw_stats)
    ent_tokens_total = sum(s["tokens"] for s in ent_stats)
    raw_steps_total = sum(s["steps"] for s in raw_stats)
    ent_steps_total = sum(s["steps"] for s in ent_stats)

    return {
        "budget_matched": matched,
        "pairs": pairs,
        "raw_ctx": raw_stats[0]["effective_ctx"],
        "entropy_ctx": ent_stats[0]["effective_ctx"],
        "raw_steps": raw_steps_total,
        "entropy_steps": ent_steps_total,
        "raw_tokens": raw_tokens_total,
        "entropy_tokens": ent_tokens_total,
        "steps_ratio": (
            ent_steps_total / raw_steps_total if raw_steps_total else 0.0
        ),
        "tokens_ratio": (
            ent_tokens_total / raw_tokens_total if raw_tokens_total else 0.0
        ),
        "raw_bpc": raw_bpc,
        "entropy_bpc": ent_bpc,
        "bpc_delta": bpc_delta,
        "raw_bpcs": raw_bpcs,
        "entropy_bpcs": ent_bpcs,
        "raw_bps": raw_bps,
        "entropy_bps": ent_bps,
        "raw_bpc_per_sec": raw_score,
        "entropy_bpc_per_sec": ent_score,
        "cost_adjusted_ratio": cost_adjusted_ratio,
        "quality": verdict,
        "throughput_ok": throughput_ok,
        "throughput_error": throughput_error,
        "runs": len(raw_stats),
        "ctx_tolerance": ctx_tolerance,
        "token_tolerance": token_tolerance,
        "step_tolerance": step_tolerance,
        "max_bpc_regression": max_bpc_regression,
        "min_cost_adjusted_ratio": min_cost_adjusted_ratio,
        "enforce_throughput": enforce_throughput,
    }


def format_report(report: dict, label: str) -> str:
    per_run = ""
    if report["runs"] > 1:
        per_run = (
            " raw_bpcs=" + "/".join(f"{v:.4f}" for v in report["raw_bpcs"])
            + " entropy_bpcs=" + "/".join(f"{v:.4f}" for v in report["entropy_bpcs"])
            + " raw_run_steps=" + "/".join(
                str(p["raw"]["steps"]) for p in report["pairs"]
            )
            + " entropy_run_steps=" + "/".join(
                str(p["entropy"]["steps"]) for p in report["pairs"]
            )
            + " raw_run_tokens=" + "/".join(
                str(p["raw"]["tokens"]) for p in report["pairs"]
            )
            + " entropy_run_tokens=" + "/".join(
                str(p["entropy"]["tokens"]) for p in report["pairs"]
            )
        )
    return (
        f"BLT_REPORT label={label} budget={'MATCHED' if report['budget_matched'] else 'UNMATCHED'} "
        f"raw_ctx={report['raw_ctx']} entropy_ctx={report['entropy_ctx']} "
        f"raw_steps={report['raw_steps']} entropy_steps={report['entropy_steps']} "
        f"steps_ratio={report['steps_ratio']:.4f} "
        f"raw_tokens={report['raw_tokens']} entropy_tokens={report['entropy_tokens']} "
        f"tokens_ratio={report['tokens_ratio']:.4f} "
        f"raw_bpc={report['raw_bpc']:.4f} entropy_bpc={report['entropy_bpc']:.4f} "
        f"bpc_delta={report['bpc_delta']:+.4f} "
        f"raw_bps={report['raw_bps']:.1f} entropy_bps={report['entropy_bps']:.1f} "
        f"raw_bpc_per_sec={report['raw_bpc_per_sec']:.1f} "
        f"entropy_bpc_per_sec={report['entropy_bpc_per_sec']:.1f} "
        f"cost_adjusted_ratio={report['cost_adjusted_ratio']:.4f} "
        f"quality={report['quality']} runs={report['runs']}{per_run}"
    )


def quality_exit_code(
    report: dict,
    require_budget_match: bool,
    strict_quality: bool,
) -> tuple[int, str]:
    """Map a BLT report to the documented compare exit-code contract."""
    if not report["throughput_ok"]:
        return EXIT_THROUGHPUT, "throughput"
    verdict = report["quality"]
    if verdict == "UNMATCHED":
        if require_budget_match:
            return EXIT_UNMATCHED, "budget_mismatch"
        if strict_quality:
            return EXIT_QUALITY, "strict_quality_unmatched"
        return EXIT_OK, ""
    if strict_quality and verdict not in ("BPC_WIN", "BPC_EQUAL"):
        return EXIT_QUALITY, "strict_quality_regression"
    return EXIT_OK, ""


def run_compare(args: argparse.Namespace) -> int:
    try:
        raw_stats = [parse_train_log(Path(p).read_text(errors="ignore")) for p in args.raw_train]
        ent_stats = [parse_train_log(Path(p).read_text(errors="ignore")) for p in args.ent_train]
        raw_bpcs = [parse_eval_bpc(Path(p).read_text(errors="ignore")) for p in args.raw_eval]
        ent_bpcs = [parse_eval_bpc(Path(p).read_text(errors="ignore")) for p in args.ent_eval]
        report = build_report(
            raw_stats,
            ent_stats,
            raw_bpcs,
            ent_bpcs,
            ctx_tolerance=args.ctx_tolerance,
            token_tolerance=args.token_tolerance,
            step_tolerance=args.step_tolerance,
            max_bpc_regression=args.max_bpc_regression,
            enforce_throughput=args.enforce_throughput,
            min_cost_adjusted_ratio=args.min_cost_adjusted_ratio,
        )
    except (OSError, ValueError) as exc:
        print(f"BLT_BUDGET_ERROR {exc}", file=sys.stderr)
        return EXIT_INPUT

    print(format_report(report, args.label))
    verdict = report["quality"]
    if verdict == "UNMATCHED":
        print(
            f"BLT_QUALITY=UNMATCHED label={args.label} "
            f"raw_ctx={report['raw_ctx']} entropy_ctx={report['entropy_ctx']} "
            f"raw_steps={report['raw_steps']} entropy_steps={report['entropy_steps']} "
            f"raw_tokens={report['raw_tokens']} entropy_tokens={report['entropy_tokens']} "
            f"tokens_ratio={report['tokens_ratio']:.4f} "
            f"(ctx_tolerance={report['ctx_tolerance']:.4f} "
            f"token_tolerance={report['token_tolerance']:.4f} "
            f"step_tolerance={report['step_tolerance']:.4f})",
            file=sys.stderr,
        )
    elif verdict == "CONFIRMED_WEAKNESS":
        print(
            f"BLT_QUALITY=CONFIRMED_WEAKNESS label={args.label} "
            f"raw_bpc={report['raw_bpc']:.4f} entropy_bpc={report['entropy_bpc']:.4f} "
            f"bpc_delta={report['bpc_delta']:+.4f} "
            f"(max_bpc_regression={report['max_bpc_regression']:.4f}); "
            "throughput gain is measured but held-out quality regressed",
            file=sys.stderr,
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    if not report["throughput_ok"]:
        print(f"BLT_THROUGHPUT_FAIL {report['throughput_error']}", file=sys.stderr)
    code, reason = quality_exit_code(
        report,
        require_budget_match=args.require_budget_match,
        strict_quality=args.strict_quality,
    )
    if code == EXIT_QUALITY:
        print(
            f"BLT_QUALITY_STRICT_FAIL label={args.label} quality={verdict} "
            f"bpc_delta={report['bpc_delta']:+.4f} "
            f"(max_bpc_regression={report['max_bpc_regression']:.4f} "
            f"reason={reason})",
            file=sys.stderr,
        )
    return code


def run_parse_ctx(args: argparse.Namespace) -> int:
    try:
        stats = parse_train_log(Path(args.log).read_text(errors="ignore"))
    except (OSError, ValueError) as exc:
        print(f"BLT_BUDGET_ERROR {exc}", file=sys.stderr)
        return EXIT_INPUT
    print(stats["effective_ctx"])
    return EXIT_OK


def _fixture_log(ctx: int, steps: int, tokens: int, wall: float, tps: float) -> str:
    """Build a synthetic training log matching the real WuBu log format."""
    return (
        f"[WuBu NESTED-POINCARE] Training 1000 params (4L, d=64, H=8 x B_c^8, ff=128, ctx={ctx}) "
        f"| Hive W=2, B=4 ({ctx * 4} tok/step)\n"
        f"  step {steps:5d} | tok {tokens:8d} | lr 1.00e-03 | tr 1.0000 | val 2.0000 (2.0000 BPC, PPL 4.00)\n"
        f"[WuBu] Done! steps={steps} tokens={tokens} time={wall:.2f}s ({tps:.1f} tok/s)\n"
    )


def _fixture_eval(bpc: float) -> str:
    return f"  OVERALL val (15936 tok): loss=2.0000  BPC={bpc:.4f}  PPL=4.00  max_bn2=0.50000\n"


def self_test() -> int:
    """Prove mismatched budgets are detected and can never become BPC_WIN."""
    failures: list[str] = []
    checks = 0

    def expect(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(message)

    def expect_value_error(fn, message: str) -> None:
        nonlocal checks
        checks += 1
        try:
            fn()
        except ValueError:
            return
        failures.append(message)

    tol_ctx = 0.0
    tol_token = 0.01
    tol_step = 0.0

    # 1. Historical mismatch: raw 64-byte window vs entropy 256-byte effective window.
    raw_old = parse_train_log(_fixture_log(64, 1565, 400640, 10.0, 40064.0))
    ent_old = parse_train_log(_fixture_log(256, 713, 730112, 10.0, 73011.2))
    matched_old, _ = budget_pairs([raw_old], [ent_old], tol_ctx, tol_token, tol_step)
    expect(not matched_old, "old 64-vs-256 mismatch was not detected")
    expect(
        quality_verdict(4.8397, 6.4179, matched_old, 0.0) == "UNMATCHED",
        "mismatched budget did not yield UNMATCHED quality",
    )

    # 2. Matched raw control: same effective window, steps and tokens.
    raw_matched = parse_train_log(_fixture_log(256, 100, 102400, 4.0, 25600.0))
    ent_matched = parse_train_log(_fixture_log(256, 100, 102400, 3.0, 34133.3))
    matched_ok, _ = budget_pairs([raw_matched], [ent_matched], tol_ctx, tol_token, tol_step)
    expect(matched_ok, "matched raw control did not pass the budget check")

    # 2b. The live training header may carry extra fields after ctx (e.g. win=)
    #     and the parser must still recover the effective byte window.
    win_header_log = (
        f"[WuBu FAKE] Training 1000 params (4L, d=64, H=8 x B_c^8, ff=128, ctx=32 win=16) "
        f"| Hive W=2, B=4 (128 tok/step)\n"
        f"[WuBu] Done! steps=100 tokens=102400 time=4.00s (25600.0 tok/s)\n"
    )
    win_parsed = parse_train_log(win_header_log)
    expect(win_parsed["effective_ctx"] == 32, "header with trailing win= field lost ctx parse")

    # 3. A quality claim cannot bypass byte/step parity: entropy BPC lower but
    #    raw steps/tokens differ -> still UNMATCHED, never BPC_WIN.
    raw_parity_bad = parse_train_log(_fixture_log(256, 1565, 400640, 10.0, 40064.0))
    ent_parity_bad = parse_train_log(_fixture_log(256, 713, 730112, 10.0, 73011.2))
    matched_bad, _ = budget_pairs([raw_parity_bad], [ent_parity_bad], tol_ctx, tol_token, tol_step)
    expect(not matched_bad, "step/token parity mismatch was not detected")
    expect(
        quality_verdict(5.5000, 4.0000, matched_bad, 0.0) == "UNMATCHED",
        "lower entropy BPC bypassed byte/step parity",
    )

    # 4. Matched budget with a real BPC win yields BPC_WIN; a regression yields
    #    CONFIRMED_WEAKNESS.
    expect(
        quality_verdict(5.0000, 4.5000, matched_ok, 0.0) == "BPC_WIN",
        "matched budget with lower entropy BPC did not yield BPC_WIN",
    )
    expect(
        quality_verdict(4.5000, 5.0000, matched_ok, 0.0) == "CONFIRMED_WEAKNESS",
        "matched budget with higher entropy BPC did not yield CONFIRMED_WEAKNESS",
    )

    # 5. Default mode reports CONFIRMED_WEAKNESS without failing; strict mode
    #    fails closed (non-zero) on the same matched-budget regression.
    weak_report = {
        "throughput_ok": True,
        "quality": "CONFIRMED_WEAKNESS",
        "bpc_delta": 0.5,
        "max_bpc_regression": 0.0,
    }
    win_report = {
        "throughput_ok": True,
        "quality": "BPC_WIN",
        "bpc_delta": -0.5,
        "max_bpc_regression": 0.0,
    }
    unmatched_report = {
        "throughput_ok": True,
        "quality": "UNMATCHED",
        "bpc_delta": 0.0,
        "max_bpc_regression": 0.0,
    }
    expect(
        quality_exit_code(weak_report, False, False)[0] == EXIT_OK,
        "default mode did not stay compatible with companion-verdict reporting",
    )
    expect(
        quality_exit_code(weak_report, False, True)[0] == EXIT_QUALITY,
        "strict quality did not fail closed on matched CONFIRMED_WEAKNESS",
    )
    expect(
        quality_exit_code(win_report, False, True)[0] == EXIT_OK,
        "strict quality rejected a measured matched-budget BPC_WIN",
    )
    expect(
        quality_exit_code(unmatched_report, True, True)[0] == EXIT_UNMATCHED,
        "require-budget-match did not keep its UNMATCHED exit code",
    )
    expect(
        quality_exit_code(unmatched_report, False, True)[0] == EXIT_QUALITY,
        "strict quality did not fail closed on an unmatched budget",
    )

    # 6. Fail-closed threshold validation: NaN/Inf/negative must raise.
    expect_value_error(
        lambda: quality_verdict(5.0, 4.0, True, float("nan")),
        "NaN max_bpc_regression was accepted",
    )
    expect_value_error(
        lambda: quality_verdict(5.0, 4.0, True, float("inf")),
        "Inf max_bpc_regression was accepted",
    )
    expect_value_error(
        lambda: quality_verdict(5.0, 4.0, True, -0.1),
        "negative max_bpc_regression was accepted",
    )

    if failures:
        for failure in failures:
            print(f"BLT_BUDGET_SELFTEST_FAIL {failure}", file=sys.stderr)
        return 1
    print(f"BLT_BUDGET_SELFTEST pass={checks}/{checks}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    compare = sub.add_parser("compare", help="budget-aware BLT comparison report")
    compare.add_argument("--raw-train", nargs="+", required=True)
    compare.add_argument("--ent-train", nargs="+", required=True)
    compare.add_argument("--raw-eval", nargs="+", required=True)
    compare.add_argument("--ent-eval", nargs="+", required=True)
    compare.add_argument("--label", default="blt")
    compare.add_argument(
        "--ctx-tolerance", type=float,
        default=_env_float("WUBU_BLT_CTX_TOLERANCE", 0.0),
    )
    compare.add_argument(
        "--token-tolerance", type=float,
        default=_env_float("WUBU_BLT_TOKEN_TOLERANCE", 0.01),
    )
    compare.add_argument(
        "--step-tolerance", type=float,
        default=_env_float("WUBU_BLT_STEP_TOLERANCE", 0.0),
    )
    compare.add_argument(
        "--max-bpc-regression", type=float,
        default=_env_float("WUBU_BLT_MAX_BPC_REGRESSION", 0.0),
    )
    compare.add_argument(
        "--min-cost-adjusted-ratio", type=float,
        default=_env_float("WUBU_BLT_MIN_COST_ADJUSTED_RATIO", 0.9),
    )
    compare.add_argument("--enforce-throughput", action="store_true")
    compare.add_argument("--require-budget-match", action="store_true")
    compare.add_argument(
        "--strict-quality", action="store_true",
        help="exit non-zero on any measured BPC regression or unmatched budget",
    )
    compare.add_argument("--json-out", default="")

    parse_ctx = sub.add_parser("parse-ctx", help="print the effective byte window from a training log")
    parse_ctx.add_argument("log")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--self-test":
        return self_test()
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
    except ValueError as exc:
        print(f"BLT_BUDGET_ERROR {exc}", file=sys.stderr)
        return EXIT_INPUT
    if args.command == "compare":
        return run_compare(args)
    if args.command == "parse-ctx":
        return run_parse_ctx(args)
    parser.print_help()
    return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())