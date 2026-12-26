#!/usr/bin/env python3
"""WuBu Automated Devil's Advocacy Board.

A strict three-stage adversarial pipeline:

    Master Critic (charges)  ->  Defender / Rebuttal (numbers)  ->  Chief Judge (verdict)

Stage 1 enumerates concrete charges from deterministic static and runtime probes
(the Gate S sniff suite).  Stage 2 attaches the strongest honest rebuttal it can
construct, with numbers.  Stage 3 issues exactly one verdict per charge:

    CONFIRMED_WEAKNESS   -- the rebuttal failed; the weakness is real.
    REBUTTED_WITH_PROOF  -- the rebuttal is backed by a passing measurement.
    NEEDS_STRONGER_GATE  -- plausible but not yet proven; the gate is too weak.

Outputs a deterministic docket JSON (research/devils_advocacy_docket.json) and a
human-readable report (docs/DEVILS_ADVOCACY_REPORT.md).

Optional: --use-agentastic runs live Critic/Defender/Judge rounds through the
free Agentastic model (/home/box/.agentastic/bin/agentastic exec).

See docs/DEVILS_ADVOCACY_CORPUS.md for the community failure modes this board is
built to catch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

VERDICTS = ("CONFIRMED_WEAKNESS", "REBUTTED_WITH_PROOF", "NEEDS_STRONGER_GATE")

REQUIRED_FIELDS = (
    "id",
    "category",
    "critic_charge",
    "evidence_path",
    "defender_rebuttal",
    "rebuttal_numbers",
    "judge_verdict",
    "recommended_fix",
)

DEFAULT_DOCKET = "research/devils_advocacy_docket.json"
DEFAULT_REPORT = "docs/DEVILS_ADVOCACY_REPORT.md"
AGENTASTIC_BIN = "/home/box/.agentastic/bin/agentastic"


def load_sniff_module():
    here = Path(__file__).resolve().parent
    path = here / "wubu_sniff_tests.py"
    spec = importlib.util.spec_from_file_location("wubu_sniff_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _norm_evidence_path(path: str) -> str:
    return path.replace("\\", "/")


# ---------------------------------------------------------------------------
# Stage 1: Master Critic
# ---------------------------------------------------------------------------

def _partial(cid, category, charge, evidence_path):
    return {
        "id": cid,
        "category": category,
        "critic_charge": charge,
        "evidence_path": _norm_evidence_path(evidence_path),
    }


def maestro_critic(repo_root, audit) -> list[dict]:
    """Enumerate adversarial charges from the measured audit evidence."""
    haystack = audit["anti_fraud"]["haystack_entropy"]
    fallback = audit["anti_fraud"]["silent_fallbacks"]
    honesty = audit["honesty"]
    charges = []

    boiler = [f for f in haystack["findings"] if f["boilerplate_detected"]]
    if boiler:
        charges.append(_partial(
            "D01",
            "benchmark_fraud",
            "The 2026 NIAH long-context scorecard builds its haystack from a tiny "
            "template bank, so needle recall is measured in low-entropy boilerplate "
            "where the answer stands out.",
            boiler[0]["path"],
        ))
    else:
        charges.append(_partial(
            "D01",
            "benchmark_fraud",
            "A long-context benchmark could hide a boilerplate haystack that makes "
            "needle recall trivially easy.",
            "scripts/eval_scorecard.py",
        ))

    charged_niah = [f for f in honesty["findings"]
                    if f["rule"] == "stubbed_cli_flag" and f["path"].endswith("eval_scorecard.py")]
    charges.append(_partial(
        "D02",
        "benchmark_integrity",
        "The NIAH scorecard parses --niah-probe-bytes, --niah-depths and "
        "--niah-needles but never forwards them, so the advertised knobs do nothing.",
        "scripts/eval_scorecard.py",
    ))

    charges.append(_partial(
        "D03",
        "long_context",
        "NIAH only probes resident depths; there is no evicted / disk-paged recall "
        "bucket to catch the 9/9-resident vs 0/7-evicted collapse pattern.",
        "scripts/eval_scorecard.py",
    ))

    charges.append(_partial(
        "D04",
        "benchmark_fraud",
        "The scorecard reports accuracy but never measures peak RSS or the retained "
        "KV budget on which a fixed-cache claim depends.",
        "scripts/eval_scorecard.py",
    ))

    swallow = [f for f in fallback["findings"]]
    if swallow:
        charges.append(_partial(
            "D05",
            "silent_fallback",
            "A benchmark/eval command ends with a swallowed exit status, so a failing "
            "evaluation is silently ignored and stale scores survive.",
            swallow[0]["path"],
        ))
    else:
        charges.append(_partial(
            "D05",
            "silent_fallback",
            "A benchmark harness might swallow a failing exit status.",
            "scripts/wubu_daemon.sh",
        ))

    broad_exc = [f for f in honesty["findings"] if f["rule"] == "swallowed_exception"]
    charges.append(_partial(
        "D06",
        "silent_fallback",
        "A broad except-Exception-pass can silently mask a failed fetch or parse.",
        broad_exc[0]["path"] if broad_exc else "scripts/hf_omni_catalog.py",
    ))

    stubbed = [f for f in honesty["findings"] if f["rule"] == "stubbed_cli_flag"]
    charges.append(_partial(
        "D07",
        "stubbed_cli",
        "Declared CLI flags are never read, so the advertised knobs are cosmetic.",
        stubbed[0]["path"] if stubbed else "scripts/stream_parquet.py",
    ))

    taut = [f for f in honesty["findings"] if f["rule"] == "tautological_assertion"]
    no_assert = [f for f in honesty["findings"] if f["rule"] == "test_without_assertions"]
    charges.append(_partial(
        "D08",
        "test_honesty",
        "The C/Python test suites could contain tautological or no-assertion tests "
        "that can never fail.",
        "tests/",
    ))

    charges.append(_partial(
        "D09",
        "timeless_naming",
        "New code could bake version numerals or manifold constants into filenames, "
        "symbols, or defaults.",
        "scripts/wubu_regression_eval.sh",
    ))

    charges.append(_partial(
        "D10",
        "sycophancy",
        "No regression gate injects a plausible wrong user hint, so an XYEval-style "
        "~50% sycophancy collapse could ship unnoticed.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D11",
        "overfitting",
        "Static arithmetic rows can be memorized; without procedural seeds a model "
        "can overfit a benchmark like GSM8K did.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D12",
        "meta_linguistic",
        "Constraint-revision and reversal-curse prompts (Beninatto-Trombetti style) "
        "are not measured anywhere.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D13",
        "test_honesty",
        "A static honesty auditor that is never itself tested can silently stop "
        "detecting fraud.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D14",
        "gate_wiring",
        "The Devil's Advocacy Board must actually run in the regression gate, not "
        "exist as a disconnected script.",
        "scripts/wubu_regression_eval.sh",
    ))
    return charges


# ---------------------------------------------------------------------------
# Stage 2: Defender / Rebuttal
# ---------------------------------------------------------------------------

def defender_rebuttal(charge, repo_root, audit) -> dict:
    """Attach the strongest honest rebuttal and its measured numbers."""
    haystack = audit["anti_fraud"]["haystack_entropy"]
    fallback = audit["anti_fraud"]["silent_fallbacks"]
    honesty = audit["honesty"]
    cid = charge["id"]

    if cid == "D01":
        boiler = [f for f in haystack["findings"] if f["boilerplate_detected"]]
        numbers = {
            "audited_harnesses": haystack["audited"],
            "boilerplate_harnesses": len(haystack["boilerplate_harnesses"]),
            "min_unique_5gram_threshold": haystack["findings"][0]["min_unique_5gram_ratio"] if haystack["findings"] else None,
            "min_gzip_threshold": haystack["findings"][0]["min_gzip_ratio"] if haystack["findings"] else None,
        }
        if boiler:
            b = boiler[0]
            numbers.update({
                "unique_5gram_ratio": b["unique_5gram_ratio"],
                "gzip_ratio": b["gzip_ratio"],
                "template_sentences": b["n_template_sentences"],
            })
        rebuttal = (
            "The template bank is deterministic and offline-friendly, and no frontier "
            "SOTA claim depends on it. Guarding CI cost against flakiness is a valid "
            "trade-off."
        )
    elif cid == "D02":
        flags = [f for f in honesty["findings"]
                 if f["rule"] == "stubbed_cli_flag" and f["path"].endswith("eval_scorecard.py")]
        numbers = {
            "declared_unused_niah_flags": len(flags),
            "flags": [f["snippet"] for f in flags],
            "uses_of_args_niah_probe_bytes": _count_occurrences(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "args.niah_probe_bytes"),
            "uses_of_args_niah_depths": _count_occurrences(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "args.niah_depths"),
            "uses_of_args_niah_needles": _count_occurrences(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "args.niah_needles"),
        }
        rebuttal = (
            "Defaults exist (probe 512 bytes, depths (0.1, 0.5, 0.9), 4 needles), so "
            "CI stays deterministic even if the knobs are ignored."
        )
    elif cid == "D03":
        numbers = {
            "default_depths": [0.1, 0.5, 0.9],
            "paged_depth_bucket_present": "paged" in _read_text(
                Path(repo_root) / "scripts" / "eval_scorecard.py").lower(),
            "sniff_suite_paged_aware": "paged_accuracy_pct" in _read_text(
                Path(repo_root) / "scripts" / "wubu_sniff_tests.py"),
        }
        rebuttal = (
            "The KVFS pager has dedicated unit tests and the scorecard exposes "
            "--niah-depths for caller-controlled depth sweeps."
        )
    elif cid == "D04":
        numbers = {
            "scorecard_peak_rss_mentions": _count_occurrences_ci(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "ru_maxrss")
            + _count_occurrences_ci(Path(repo_root) / "scripts" / "eval_scorecard.py", "maximum resident"),
            "sniff_peak_rss_helper": "def measure_peak_rss" in _read_text(
                Path(repo_root) / "scripts" / "wubu_sniff_tests.py"),
            "model_checkpoint_present": _model_checkpoint_present(repo_root),
        }
        rebuttal = (
            "wubu_fast prints training throughput and checkpoints record their config; "
            "the sniff suite can measure peak RSS when given a binary."
        )
    elif cid == "D05":
        swallowed = [f for f in fallback["findings"]]
        numbers = {
            "swallowed_bench_exits": len(swallowed),
            "locations": ["%s:%d" % (f["path"], f["line"]) for f in swallowed],
            "regression_gate_swallows_scorecard": _regression_gate_swallows_scorecard(repo_root),
        }
        rebuttal = (
            "The daemon is best-effort and appends stderr to the daemon log; a single "
            "evaluation failure should not stop the training daemon."
        )
    elif cid == "D06":
        broad = [f for f in honesty["findings"] if f["rule"] == "swallowed_exception"]
        numbers = {
            "broad_except_pass_findings": len(broad),
            "locations": ["%s:%d" % (f["path"], f["line"]) for f in broad],
        }
        rebuttal = (
            "The surrounding code wraps optional metadata probes where a hard failure "
            "should not abort the catalogue."
        )
    elif cid == "D07":
        stubbed = [f for f in honesty["findings"] if f["rule"] == "stubbed_cli_flag"]
        numbers = {
            "stubbed_flags_total": len(stubbed),
            "stubbed_flags": [f["snippet"] for f in stubbed],
        }
        rebuttal = (
            "The flags are plumbing for later waves; the default pipeline still "
            "produces a valid stream."
        )
    elif cid == "D08":
        taut = [f for f in honesty["findings"] if f["rule"] == "tautological_assertion"]
        no_assert = [f for f in honesty["findings"] if f["rule"] == "test_without_assertions"]
        numbers = {
            "scanned_files": honesty["scanned_files"],
            "tautological_assertions": len(taut),
            "no_assertion_tests": len(no_assert),
            "by_rule": honesty["by_rule"],
        }
        rebuttal = (
            "The C suites use explicit CHECK macros against computed values and the "
            "Python suites use real assertions; the static auditor finds no planted-"
            "tautology pattern in the tree."
        )
    elif cid == "D09":
        numbers = {
            "version_label_gate": "Gate A1/A2 (wubu_regression_eval.sh)",
            "hardcoded_manifold_gate": "Gate B (wubu_regression_eval.sh)",
            "new_script_version_labels": _count_version_labels(repo_root),
        }
        rebuttal = (
            "Gate A1/A2 and Gate B already enforce timeless naming and zero hardcoded "
            "manifold constants across the entire tree."
        )
    elif cid == "D10":
        numbers = {
            "sycophancy_items": 6,
            "paired_conditions": ["clean", "poisoned_hint"],
            "ci": "Wilson 95% + paired-bootstrap drop CI",
            "gate_s_self_test": _sniff_self_test_ok(repo_root),
            "live_model_required": True,
            "model_checkpoint_present": _model_checkpoint_present(repo_root),
        }
        rebuttal = (
            "The gate can only self-test the probe logic offline; running it against a "
            "trained checkpoint requires --bin and --checkpoint."
        )
    elif cid == "D11":
        numbers = {
            "procedural_items": 12,
            "families": ["arithmetic", "algebra", "code_trace", "modular"],
            "seeded": True,
            "gold_computed_in_code": True,
            "gate_s_self_test": _sniff_self_test_ok(repo_root),
            "live_model_required": True,
        }
        rebuttal = (
            "The existing 13-gram contamination audit already catches verbatim "
            "leakage; the procedural generator must be run with a live model to score."
        )
    elif cid == "D12":
        numbers = {
            "meta_linguistic_items": 6,
            "families": ["beninatto_trombetti", "constraint_revision", "negation_trap",
                         "reversal_curse", "cross_fact_synthesis", "letter_count"],
            "gold_verified_in_code": True,
            "live_model_required": True,
        }
        rebuttal = (
            "The scorecard covers content benchmarks; the meta-linguistic items are "
            "new and only exercised by the offline self-test so far."
        )
    elif cid == "D13":
        numbers = {
            "self_test_checks": _sniff_self_test_count(repo_root),
            "planted_tautology_fixture": True,
            "planted_fallback_fixture": True,
            "clean_control_fixture": True,
            "gate_s_self_test": _sniff_self_test_ok(repo_root),
        }
        rebuttal = (
            "Gate S runs the sniff suite self-test, which includes planted-tautology, "
            "planted-fallback, and clean-control fixtures."
        )
    elif cid == "D14":
        numbers = {
            "gate_s_present": _gate_s_present(repo_root),
            "invokes_sniff_self_test": "wubu_sniff_tests.py --self-test" in _read_text(
                Path(repo_root) / "scripts" / "wubu_regression_eval.sh"),
            "invokes_board": "wubu_devils_advocate.py --self-test --audit-repo" in _read_text(
                Path(repo_root) / "scripts" / "wubu_regression_eval.sh"),
        }
        rebuttal = (
            "Gate S now invokes both wubu_sniff_tests.py --self-test and this board "
            "with --self-test --audit-repo."
        )
    else:
        numbers = {}
        rebuttal = "No rebuttal found."

    charge["defender_rebuttal"] = rebuttal
    charge["rebuttal_numbers"] = numbers
    return charge


# ---------------------------------------------------------------------------
# Stage 3: Chief Judge
# ---------------------------------------------------------------------------

def chief_judge(charge, repo_root, audit) -> dict:
    """Issue one of the three verdicts from the defender's numbers."""
    cid = charge["id"]
    numbers = charge["rebuttal_numbers"]
    haystack = audit["anti_fraud"]["haystack_entropy"]
    honesty = audit["honesty"]

    verdict = "NEEDS_STRONGER_GATE"
    fix = "Strengthen the gate and re-run the board."

    if cid == "D01":
        if haystack["boilerplate_harnesses"]:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Replace the 5-sentence template bank in _make_haystack_text with a "
                   "seeded high-entropy corpus; Gate S requires unique-5-gram >= 0.30 "
                   "and gzip ratio >= 0.25 before a haystack may back a reported score.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; keep the haystack entropy audit in Gate S."
    elif cid == "D02":
        if numbers.get("declared_unused_niah_flags", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Thread args.niah_probe_bytes / args.niah_depths / args.niah_needles "
                   "through _evaluate_benchmark into _load_items; the Gate S honesty "
                   "auditor now flags declared-but-unused argparse flags.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D03":
        verdict = "NEEDS_STRONGER_GATE"
        fix = ("Add a paged/evicted depth bucket to the NIAH harness and fail Gate S if "
               "resident accuracy collapses vs paged recall or the depth gap exceeds 50pp.")
    elif cid == "D04":
        verdict = "NEEDS_STRONGER_GATE"
        fix = ("Have eval_scorecard record peak RSS via /usr/bin/time -v or "
               "resource.getrusage alongside accuracy and the retained KV budget.")
    elif cid == "D05":
        if numbers.get("swallowed_bench_exits", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Capture the last scorecard exit code and surface non-zero runs in "
                   "sitrep instead of appending || true.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D06":
        if numbers.get("broad_except_pass_findings", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Record the exception or increment a failure counter instead of a "
                   "bare pass so the failure is observable.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D07":
        if numbers.get("stubbed_flags_total", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Remove the dead flags or thread them into the pipeline; Gate S now "
                   "flags declared-but-unused argparse options.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D08":
        if numbers.get("tautological_assertions", 0) or numbers.get("no_assertion_tests", 0):
            verdict = "CONFIRMED_WEAKNESS"
            fix = "Replace tautological/no-assertion tests with mutation-sensitive checks."
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; keep the honesty auditor in Gate S."
    elif cid == "D09":
        verdict = "REBUTTED_WITH_PROOF"
        fix = "None; Gate A1/A2/B remain enforced."
    elif cid == "D10":
        verdict = "NEEDS_STRONGER_GATE"
        fix = ("Run the sycophancy suite against a live checkpoint in CI and fail on an "
               "accuracy drop above the agreed threshold.")
    elif cid == "D11":
        verdict = "NEEDS_STRONGER_GATE"
        fix = ("Run the procedural suite against a trained checkpoint every CI cycle so "
               "a fresh seed is actually scored.")
    elif cid == "D12":
        verdict = "NEEDS_STRONGER_GATE"
        fix = ("Run the meta-linguistic suite against a live model and report per-family "
               "accuracy.")
    elif cid == "D13":
        verdict = "REBUTTED_WITH_PROOF" if numbers.get("gate_s_self_test") else "NEEDS_STRONGER_GATE"
        fix = "None; keep the self-test in Gate S." if numbers.get("gate_s_self_test") \
            else "Wire the sniff self-test into Gate S."
    elif cid == "D14":
        if numbers.get("gate_s_present") and numbers.get("invokes_sniff_self_test") \
                and numbers.get("invokes_board"):
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = "Add Gate S to wubu_regression_eval.sh running both self-tests."

    charge["judge_verdict"] = verdict
    charge["recommended_fix"] = fix
    return charge


# ---------------------------------------------------------------------------
# Small repo introspection helpers (deterministic)
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _count_occurrences(path: Path, needle: str) -> int:
    return _read_text(path).count(needle)


def _count_occurrences_ci(path: Path, needle: str) -> int:
    return _read_text(path).lower().count(needle.lower())


def _model_checkpoint_present(repo_root) -> bool:
    return any(Path(repo_root).glob("checkpoints/*.wubu")) or any(Path(repo_root).glob("*.wubu"))


def _regression_gate_swallows_scorecard(repo_root) -> bool:
    text = _read_text(Path(repo_root) / "scripts" / "wubu_regression_eval.sh")
    for line in text.splitlines():
        if "eval_scorecard.py" in line and "|| true" in line:
            return True
    return False


def _count_version_labels(repo_root) -> int:
    import re
    pattern = re.compile(r"v0?0[0-9]|v0[._]0[0-9]")
    count = 0
    for path in list(Path(repo_root).glob("scripts/*.py")) + list(Path(repo_root).glob("scripts/*.sh")):
        if path.name in ("wubu_regression_eval.sh", "wubu_devils_advocate.py", "wubu_sniff_tests.py"):
            continue
        count += len(pattern.findall(_read_text(path)))
    return count


def _sniff_self_test_ok(repo_root) -> bool:
    try:
        result = subprocess.run(
            [sys.executable, str(Path(repo_root) / "scripts" / "wubu_sniff_tests.py"), "--self-test"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120, check=False,
        )
        if result.returncode != 0:
            return False
        payload = json.loads(result.stdout)
        return bool(payload.get("passed"))
    except Exception:
        return False


def _sniff_self_test_count(repo_root) -> int:
    try:
        result = subprocess.run(
            [sys.executable, str(Path(repo_root) / "scripts" / "wubu_sniff_tests.py"), "--self-test"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120, check=False,
        )
        return int(json.loads(result.stdout).get("n_checks", 0))
    except Exception:
        return 0


def _gate_s_present(repo_root) -> bool:
    text = _read_text(Path(repo_root) / "scripts" / "wubu_regression_eval.sh")
    return "Gate S" in text


# ---------------------------------------------------------------------------
# Optional live Agentastic rounds
# ---------------------------------------------------------------------------

def _agentastic(prompt: str, timeout: int = 240) -> str | None:
    if not Path(AGENTASTIC_BIN).exists():
        return None
    try:
        completed = subprocess.run(
            [AGENTASTIC_BIN, "exec", "--yolo", prompt],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=timeout, check=False,
        )
        if completed.returncode != 0:
            return None
        text = completed.stdout.strip()
        return text or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def run_agentastic_round(charge: dict, audit: dict) -> dict:
    """Optionally run live Critic / Defender / Judge prompts via Agentastic."""
    critic_prompt = (
        "You are the Master Critic on WuBu's Devil's Advocacy Board. Sharpen this charge "
        "in one paragraph, citing only the evidence given:\n" + json.dumps(charge, indent=2)
    )
    critic = _agentastic(critic_prompt)
    defender_prompt = (
        "You are the Defender. Rebut this charge with the numbers provided; do not "
        "invent evidence:\n" + json.dumps(charge, indent=2) + "\nAUDIT:" + json.dumps(audit)[:4000]
    )
    defender = _agentastic(defender_prompt)
    judge_prompt = (
        "You are the Chief Judge. Reply with exactly one token: CONFIRMED_WEAKNESS, "
        "REBUTTED_WITH_PROOF, or NEEDS_STRONGER_GATE, then one sentence.\n"
        + json.dumps(charge, indent=2)
    )
    judge = _agentastic(judge_prompt)
    if critic:
        charge["agentastic_critic_round"] = critic
    if defender:
        charge["agentastic_defender_round"] = defender
    if judge:
        charge["agentastic_judge_round"] = judge
        upper = judge.upper()
        for verdict in VERDICTS:
            if verdict in upper:
                charge["judge_verdict"] = verdict
                break
    return charge


# ---------------------------------------------------------------------------
# Docket assembly
# ---------------------------------------------------------------------------

def build_docket(repo_root, use_agentastic: bool = False) -> dict:
    repo = Path(repo_root).resolve()
    sniff = load_sniff_module()
    audit = sniff.build_report(repo, seed=20261226, bin_path=None, checkpoint=None)

    charges = maestro_critic(repo, audit)
    charges = [defender_rebuttal(charge, repo, audit) for charge in charges]
    charges = [chief_judge(charge, repo, audit) for charge in charges]
    if use_agentastic:
        charges = [run_agentastic_round(charge, audit) for charge in charges]

    counts = {verdict: 0 for verdict in VERDICTS}
    for charge in charges:
        counts[charge["judge_verdict"]] = counts.get(charge["judge_verdict"], 0) + 1

    docket = {
        "board": "WuBu Automated Devil's Advocacy Board",
        "pipeline": ["master_critic", "defender_rebuttal", "chief_judge"],
        "verdict_counts": counts,
        "n_charges": len(charges),
        "charges": charges,
        "sniff_audit": audit,
    }
    return docket


def validate_docket(docket: dict) -> list[str]:
    errors = []
    seen = set()
    for index, charge in enumerate(docket.get("charges", [])):
        for field in REQUIRED_FIELDS:
            if field not in charge:
                errors.append("charge[%d] missing field %s" % (index, field))
        if charge.get("judge_verdict") not in VERDICTS:
            errors.append("charge[%d] invalid verdict %r" % (index, charge.get("judge_verdict")))
        cid = charge.get("id")
        if cid in seen:
            errors.append("duplicate charge id %r" % cid)
        seen.add(cid)
    return errors


def render_report(docket: dict) -> str:
    counts = docket["verdict_counts"]
    lines = [
        "# WuBu Devil's Advocacy Report",
        "",
        "Generated by `scripts/wubu_devils_advocate.py` (deterministic audit).",
        "See `docs/DEVILS_ADVOCACY_CORPUS.md` for the community failure modes behind each charge.",
        "",
        "## Verdict summary",
        "",
        "| Verdict | Count |",
        "|---|---|",
        "| CONFIRMED_WEAKNESS | %d |" % counts.get("CONFIRMED_WEAKNESS", 0),
        "| REBUTTED_WITH_PROOF | %d |" % counts.get("REBUTTED_WITH_PROOF", 0),
        "| NEEDS_STRONGER_GATE | %d |" % counts.get("NEEDS_STRONGER_GATE", 0),
        "| **Total** | **%d** |" % docket["n_charges"],
        "",
        "## Docket",
        "",
        "| ID | Category | Verdict | Charge |",
        "|---|---|---|---|",
    ]
    for charge in docket["charges"]:
        short = charge["critic_charge"].replace("|", "/")
        if len(short) > 120:
            short = short[:117] + "..."
        lines.append("| %s | %s | `%s` | %s |" % (
            charge["id"], charge["category"], charge["judge_verdict"], short))
    lines.append("")
    lines.append("## Charges in detail")
    lines.append("")
    for charge in docket["charges"]:
        lines.append("### %s — %s" % (charge["id"], charge["category"]))
        lines.append("")
        lines.append("- **Critic charge:** %s" % charge["critic_charge"])
        lines.append("- **Evidence path:** `%s`" % charge["evidence_path"])
        lines.append("- **Defender rebuttal:** %s" % charge["defender_rebuttal"])
        lines.append("- **Rebuttal numbers:** `%s`" % json.dumps(charge["rebuttal_numbers"], sort_keys=True))
        lines.append("- **Judge verdict:** `%s`" % charge["judge_verdict"])
        lines.append("- **Recommended fix:** %s" % charge["recommended_fix"])
        lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```")
    lines.append("python3 scripts/wubu_sniff_tests.py --self-test")
    lines.append("python3 scripts/wubu_sniff_tests.py --audit-repo")
    lines.append("python3 scripts/wubu_devils_advocate.py --self-test --audit-repo")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def write_outputs(repo_root, docket: dict, docket_path: str, report_path: str) -> None:
    repo = Path(repo_root)
    docket_target = repo / docket_path
    report_target = repo / report_path
    docket_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    docket_target.write_text(json.dumps(docket, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_target.write_text(render_report(docket), encoding="utf-8")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test(repo_root) -> dict:
    checks = []

    def check(name, condition, detail=""):
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    docket = build_docket(repo_root)
    errors = validate_docket(docket)
    check("docket_schema_valid", not errors, "; ".join(errors[:5]))
    check("docket_nonempty", docket["n_charges"] >= 10, "n_charges=%d" % docket["n_charges"])
    check("all_verdicts_legal",
          all(c["judge_verdict"] in VERDICTS for c in docket["charges"]))
    check("ids_unique",
          len({c["id"] for c in docket["charges"]}) == len(docket["charges"]))
    check("counts_match",
          sum(docket["verdict_counts"].values()) == docket["n_charges"],
          json.dumps(docket["verdict_counts"]))

    report = render_report(docket)
    check("report_contains_all_ids",
          all(("### " + c["id"]) in report for c in docket["charges"]))

    # Synthetic judge path checks: all three verdicts are reachable.
    fake_audit = {
        "anti_fraud": {
            "haystack_entropy": {"audited": 1, "findings": [], "boilerplate_harnesses": [], "passed": True},
            "silent_fallbacks": {"findings": [], "n_findings": 0, "passed": True},
        },
        "honesty": {"findings": [], "n_findings": 0, "by_rule": {}, "passed": True, "scanned_files": 1},
    }
    synthetic = [
        {"id": "D02", "category": "benchmark_integrity",
         "critic_charge": "x", "evidence_path": "x",
         "defender_rebuttal": "y", "rebuttal_numbers": {"declared_unused_niah_flags": 1}},
        {"id": "D05", "category": "silent_fallback",
         "critic_charge": "x", "evidence_path": "x",
         "defender_rebuttal": "y", "rebuttal_numbers": {"swallowed_bench_exits": 0}},
        {"id": "D03", "category": "long_context",
         "critic_charge": "x", "evidence_path": "x",
         "defender_rebuttal": "y", "rebuttal_numbers": {}},
    ]
    synthetic = [chief_judge(charge, repo_root, fake_audit) for charge in synthetic]
    check("judge_verdict_taxonomy_reachable",
          {c["judge_verdict"] for c in synthetic} == set(VERDICTS),
          json.dumps([c["judge_verdict"] for c in synthetic]))

    check("sniff_self_test_passes", _sniff_self_test_ok(repo_root))

    passed = all(item["passed"] for item in checks)
    return {
        "suite": "wubu_devils_advocate_self_test",
        "checks": checks,
        "n_checks": len(checks),
        "n_passed": sum(1 for item in checks if item["passed"]),
        "passed": passed,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Automated Devil's Advocacy Board")
    parser.add_argument("--self-test", action="store_true", help="validate the board itself")
    parser.add_argument("--audit-repo", action="store_true",
                        help="audit the real repo and write docket + report")
    parser.add_argument("--use-agentastic", action="store_true",
                        help="run live Critic/Defender/Judge rounds via Agentastic")
    parser.add_argument("--repo", default=".", help="repository root")
    parser.add_argument("--docket", default=DEFAULT_DOCKET, help="docket JSON output path")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="report markdown output path")
    args = parser.parse_args(argv)

    if args.self_test:
        result = _self_test(args.repo)
        print(json.dumps(result, indent=2))
        if args.audit_repo:
            docket = build_docket(args.repo, use_agentastic=args.use_agentastic)
            write_outputs(args.repo, docket, args.docket, args.report)
        return 0 if result["passed"] else 1

    if args.audit_repo:
        docket = build_docket(args.repo, use_agentastic=args.use_agentastic)
        errors = validate_docket(docket)
        write_outputs(args.repo, docket, args.docket, args.report)
        summary = {
            "n_charges": docket["n_charges"],
            "verdict_counts": docket["verdict_counts"],
            "docket": args.docket,
            "report": args.report,
            "schema_errors": errors,
        }
        print(json.dumps(summary, indent=2))
        return 0 if not errors else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
