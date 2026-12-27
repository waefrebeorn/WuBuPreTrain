#!/usr/bin/env python3
"""Unit + planted-failing fixture tests for the Omni curation pipeline (Gate AE)."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "scripts" / "wubu_omni_curator_pipeline.py"

DEFAULT_THRESHOLDS = {
    "min_dedup_removed_pct": 15.0,
    "dedup_min_recall": 0.90,
    "dedup_max_fpr": 0.05,
    "min_lowq_rejected_pct": 80.0,
    "min_highq_retained_pct": 95.0,
    "min_sdg_rows": 64,
    "min_sniff_gain_pp": 1.0,
    "max_sniff_regress_pp": 0.5,
}


def _finite(value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def validate_report(report: dict, thresholds: dict) -> list[str]:
    problems = []
    m = report.get("metrics") or {}

    dedup = m.get("dedup") or {}
    removed = dedup.get("removed_pct")
    recall = dedup.get("recall")
    fpr = dedup.get("false_positive_rate")
    for name, value in (("dedup.removed_pct", removed), ("dedup.recall", recall),
                        ("dedup.false_positive_rate", fpr)):
        if not _finite(value):
            problems.append("missing or non-finite %s" % name)
    if _finite(removed) and float(removed) < thresholds["min_dedup_removed_pct"]:
        problems.append("dedup removed %.3f < %.3f" % (
            float(removed), thresholds["min_dedup_removed_pct"]))
    if _finite(recall) and float(recall) < thresholds["dedup_min_recall"]:
        problems.append("dedup recall %.3f < %.3f" % (
            float(recall), thresholds["dedup_min_recall"]))
    if _finite(fpr) and float(fpr) > thresholds["dedup_max_fpr"]:
        problems.append("dedup fpr %.3f > %.3f" % (
            float(fpr), thresholds["dedup_max_fpr"]))

    clf = m.get("classifier") or {}
    lr = clf.get("lowq_rejected_pct")
    hr = clf.get("highq_retained_pct")
    if not _finite(lr) or not _finite(hr):
        problems.append("missing or non-finite classifier metric")
    else:
        if float(lr) < thresholds["min_lowq_rejected_pct"]:
            problems.append("lowq rejected %.3f < %.3f" % (
                float(lr), thresholds["min_lowq_rejected_pct"]))
        if float(hr) < thresholds["min_highq_retained_pct"]:
            problems.append("highq retained %.3f < %.3f" % (
                float(hr), thresholds["min_highq_retained_pct"]))

    mm = m.get("multimodal") or {}
    if mm.get("ok") is not True:
        problems.append("multimodal curation reported problems: %s" %
                        (mm.get("problems") or "missing flag"))
    payload = report.get("multimodal_payload") or {}
    for key, field in (("images", "aesthetic_score"),
                       ("videos", "scene_segments"),
                       ("audios", "snr_db"),
                       ("audios", "speaker_count")):
        rows = payload.get(key) or []
        if not rows:
            problems.append("multimodal.%s is empty" % key)
            continue
        for row in rows:
            val = row.get(field)
            if val is None or not _finite(val):
                problems.append("multimodal.%s.%s missing or non-finite" % (key, field))
                break

    sdg = m.get("sdg") or {}
    rows = sdg.get("rows")
    dups = sdg.get("duplicate_prompts")
    invalid = sdg.get("invalid_verifications")
    if not (_finite(rows) and _finite(dups) and _finite(invalid)):
        problems.append("missing or non-finite SDG metric")
    else:
        if int(rows) < thresholds["min_sdg_rows"]:
            problems.append("sdg rows %d < %d" % (int(rows), thresholds["min_sdg_rows"]))
        if int(dups) != 0:
            problems.append("sdg duplicate prompts %d != 0" % int(dups))
        if int(invalid) != 0:
            problems.append("sdg invalid verifications %d != 0" % int(invalid))

    sniff = m.get("sniff") or {}
    deltas = sniff.get("deltas_pp") or {}
    for charge in ("D10", "D11", "D12"):
        val = deltas.get(charge)
        if not _finite(val):
            problems.append("missing or non-finite sniff delta %s" % charge)
    if all(_finite(deltas.get(c)) for c in ("D10", "D11", "D12")):
        if max(float(deltas[c]) for c in ("D10", "D11", "D12")) < thresholds["min_sniff_gain_pp"]:
            problems.append("no sniff charge improved by >= %.3f pp" %
                            thresholds["min_sniff_gain_pp"])
        if min(float(deltas[c]) for c in ("D10", "D11", "D12")) < -thresholds["max_sniff_regress_pp"]:
            problems.append("sniff charge regressed by more than %.3f pp" %
                            thresholds["max_sniff_regress_pp"])
    return problems


def run_pipeline(tmpdir: Path, seed: int) -> dict:
    out = tmpdir / "curation.json"
    proc = subprocess.run(
        [sys.executable, str(PIPELINE), "--seed", str(seed),
         "--n-docs", "160", "--out", str(out)],
        capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise AssertionError("pipeline failed: %s\n%s" % (proc.stdout, proc.stderr))
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    failures = []

    def check(cond, message):
        if not cond:
            failures.append(message)

    with tempfile.TemporaryDirectory(prefix="wubu_curator_test_") as tmp:
        report = run_pipeline(Path(tmp), 20261226)

    problems = validate_report(report, DEFAULT_THRESHOLDS)
    check(not problems, "live pipeline report failed: %s" % problems)

    # Planted-failing fixtures: every mutation below must be rejected.
    mutations = []

    m = copy.deepcopy(report)
    force = copy.deepcopy(m["metrics"])
    force["dedup"]["removed_pct"] = 5.0
    m["metrics"] = force
    mutations.append(("dedup_removed_pct_below_threshold", m, "dedup removed"))

    m = copy.deepcopy(report)
    m["metrics"]["dedup"]["recall"] = 0.40
    mutations.append(("dedup_recall_below_threshold", m, "dedup recall"))

    m = copy.deepcopy(report)
    m["metrics"]["dedup"]["false_positive_rate"] = 0.30
    mutations.append(("dedup_fpr_above_threshold", m, "dedup fpr"))

    m = copy.deepcopy(report)
    m["metrics"]["classifier"]["lowq_rejected_pct"] = 20.0
    mutations.append(("classifier_lowq_weak", m, "lowq rejected"))

    m = copy.deepcopy(report)
    m["metrics"]["classifier"]["highq_retained_pct"] = 50.0
    mutations.append(("classifier_highq_drop", m, "highq retained"))

    m = copy.deepcopy(report)
    m["multimodal_payload"]["images"][0].pop("aesthetic_score", None)
    mutations.append(("multimodal_missing_aesthetic", m, "aesthetic_score"))

    m = copy.deepcopy(report)
    m["multimodal_payload"]["audios"][0]["speaker_count"] = None
    mutations.append(("multimodal_empty_speaker_count", m, "speaker_count"))

    m = copy.deepcopy(report)
    m["metrics"]["sdg"]["rows"] = 8
    mutations.append(("sdg_too_few_rows", m, "sdg rows"))

    m = copy.deepcopy(report)
    m["metrics"]["sdg"]["duplicate_prompts"] = 1
    mutations.append(("sdg_duplicate_prompt", m, "duplicate prompts"))

    m = copy.deepcopy(report)
    m["metrics"]["sdg"]["invalid_verifications"] = 1
    mutations.append(("sdg_invalid_verification", m, "invalid verifications"))

    m = copy.deepcopy(report)
    m["metrics"]["sniff"]["deltas_pp"] = {"D10": 0.0, "D11": 0.0, "D12": 0.0}
    mutations.append(("sniff_no_gain", m, "improved"))

    m = copy.deepcopy(report)
    m["metrics"]["sniff"]["deltas_pp"]["D12"] = -2.0
    mutations.append(("sniff_regression", m, "regressed"))

    m = copy.deepcopy(report)
    del m["metrics"]["dedup"]["recall"]
    mutations.append(("missing_metric", m, "missing or non-finite"))

    m = copy.deepcopy(report)
    m["metrics"]["dedup"]["recall"] = float("nan")
    mutations.append(("non_finite_metric", m, "missing or non-finite"))

    for label, mutated, needle in mutations:
        got = validate_report(mutated, DEFAULT_THRESHOLDS)
        check(any(needle in item for item in got),
              "planted fixture not rejected: %s (violations=%s)" % (label, got))

    # The pipeline's own symbolic verifier must reject a tampered row.
    pipe_mod = importlib.util.spec_from_file_location("wubu_curator_mod", str(PIPELINE))
    mod = importlib.util.module_from_spec(pipe_mod)
    pipe_mod.loader.exec_module(mod)
    bad_row = {"verification": {"checker": "arithmetic_mul_add",
                                "a": 2, "b": 3, "c": 4, "answer": 999}}
    check(mod.verify_sdg_row(bad_row) is False,
          "planted fixture: invalid symbolic verification accepted")
    good_row = {"verification": {"checker": "arithmetic_mul_add",
                                 "a": 2, "b": 3, "c": 4, "answer": 10}}
    check(mod.verify_sdg_row(good_row) is True,
          "valid symbolic verification rejected")
    bad_mm = mod.validate_multimodal(
        [{"image_id": "x", "aesthetic_score": float("nan")}],
        [{"video_id": "v", "scene_segments": 1, "boundaries": []}],
        [{"audio_id": "a", "snr_db": 1.0, "speaker_count": 1}])
    check(any("non-finite" in item for item in bad_mm),
          "planted fixture: non-finite multimodal metadata accepted")
    check(mod.scan_for_secrets("api_key = 'abcdefghijklmnop'"),
          "planted fixture: credential pattern not detected")

    if failures:
        for failure in failures:
            sys.stderr.write("FAIL: %s\n" % failure)
        sys.stderr.write("=== test_omni_curator_pipeline: %d failed ===\n" % len(failures))
        return 1
    print("[PASS] test_omni_curator_pipeline: curation report + %d planted failing fixtures rejected"
          % len(mutations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())