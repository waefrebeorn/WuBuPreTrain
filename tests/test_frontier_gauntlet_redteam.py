#!/usr/bin/env python3
"""Phase 20 Lane 11 red-team regressions for the frontier gauntlet baseline.

These tests pin the contract that the unmerged Phase 20 Lane 9 commit
(``b8aecbd``) claims to implement but does not.  They are dormant on branches
where the Lane 9 hardening is not present (``wilson_ci95`` /
``planted_failure_check`` absent) and fail hard as soon as a lane that carries
the claimed hardening is merged unfixed.

Set ``WUBU_REDTEAM_FRONTIER_MODULE`` / ``WUBU_REDTEAM_QWEN_MODULE`` to audit an
implementation extracted from another commit, e.g.

    git show b8aecbd:scripts/wubu_frontier_gauntlet.py > /tmp/rt_frontier.py
    git show b8aecbd:scripts/wubu_qwen_eval.py        > /tmp/rt_qwen.py
    WUBU_REDTEAM_FRONTIER_MODULE=/tmp/rt_frontier.py \
    WUBU_REDTEAM_QWEN_MODULE=/tmp/rt_qwen.py \
        python3 tests/test_frontier_gauntlet_redteam.py

Confirmed weaknesses covered:

R1  frontier validator never recomputes the Wilson interval from ``correct/n``
    (a fabricated ``[0, 99]`` interval around ``1/8`` validates).
R2  frontier lm_eval adapter copies the random baseline into the
    "constant-answer" control, so the two controls are the same number.
R3  frontier validator accepts an empty ``planted_failure`` block and accepts
    ``statistical = false`` as an escape hatch on a passed suite.
R4  Qwen ``multipl_e`` computes the Wilson interval from the micro
    (correct/len(items)) denominator while reporting the macro average, so the
    score can sit outside its own interval and the validator still accepts it.
R5  Qwen compact JSONL scorecard rows carry no checkpoint digest.
R6  Qwen ``replay_manifest`` ignores the manifest's checkpoint binding: replay
    still reports PASS after the checkpoint is mutated or deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGETS_PATH = REPO_ROOT / "research" / "frontier_gauntlet_targets.json"


def _module_path(env_name: str, relative: str) -> Path:
    override = os.environ.get(env_name, "").strip()
    return Path(override) if override else REPO_ROOT / relative


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GAUNTLET = _load_module(
    "redteam_frontier_gauntlet",
    _module_path("WUBU_REDTEAM_FRONTIER_MODULE", "scripts/wubu_frontier_gauntlet.py"),
)
QWEN = _load_module(
    "redteam_qwen_eval",
    _module_path("WUBU_REDTEAM_QWEN_MODULE", "scripts/wubu_qwen_eval.py"),
)


def _frontier_hardening_present() -> bool:
    return hasattr(GAUNTLET, "wilson_ci95") and hasattr(GAUNTLET, "metric_record")


def _qwen_hardening_present() -> bool:
    return hasattr(QWEN, "planted_failure_check") and hasattr(QWEN, "wilson_ci95_bounds")


def _write_executable(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _frontier_live_report(tmp: Path):
    checkpoint = tmp / "model.wubu"
    checkpoint.write_bytes(b"WUBU-REDTEAM-CHECKPOINT" * 16)
    fake_wubuos = tmp / "wubuos"
    fake_smoke = tmp / "smoke.sh"
    _write_executable(fake_wubuos)
    _write_executable(fake_smoke)
    parser = GAUNTLET.build_parser()
    cfg = GAUNTLET.normalize_config(parser.parse_args([
        "--checkpoint", str(checkpoint),
        "--suites", "wubuos",
        "--wubuos-bin", str(fake_wubuos),
        "--wubuos-smoke-script", str(fake_smoke),
        "--artifact-dir", str(tmp / "artifacts"),
        "--scorecard-jsonl", str(tmp / "scorecard.jsonl"),
    ]))
    report = GAUNTLET.run_live(cfg, TARGETS_PATH)
    return cfg, report


def _rewrite_suite_metric(report: dict, metric: str, measured: float, detail: dict) -> dict:
    tampered = json.loads(json.dumps(report))
    tampered["suites"]["wubuos"] = {
        "suite": "wubuos",
        "status": "passed",
        "steps": [],
        "error": None,
        "metrics": {metric: measured},
        "metric_details": {metric: detail},
    }
    rebuilt = GAUNTLET.serialize_scorecard_jsonl(tampered)
    tampered["scorecard"] = {
        "schema": GAUNTLET.SCORECARD_ROW_SCHEMA,
        "rows": len(GAUNTLET.build_scorecard_records(tampered)),
        "sha256": hashlib.sha256(rebuilt).hexdigest(),
    }
    return tampered


def _wilson_detail(**overrides) -> dict:
    detail = {
        "value": 50.0,
        "source": "lm_eval",
        "statistical": True,
        "ci95": {
            "method": "wilson_score",
            "confidence": 0.95,
            "correct": 1,
            "n": 8,
            "score_pct": 12.5,
            "lower_pct": 0.0,
            "upper_pct": 99.0,
            "half_width_pp": 49.5,
        },
        "planted_failure": {
            "schema": "wubu.planted_failure/1",
            "random_baseline_pct": 10.0,
            "constant_baseline_pct": 25.0,
            "alpha": 0.05,
            "candidate_ci95_lower_pct": 0.0,
            "gate_passed": False,
            "rejected_as_planted": True,
            "reason": "fixture",
        },
    }
    detail.update(overrides)
    return detail


def _exact_wilson_detail(planted=None) -> dict:
    interval = GAUNTLET.wilson_ci95(1, 8)
    if planted is None:
        planted = GAUNTLET.metric_record(
            interval["score_pct"], 1, 8, 10.0, 25.0, "lm_eval"
        )["planted_failure"]
    return {
        "value": interval["score_pct"],
        "source": "lm_eval",
        "statistical": True,
        "ci95": interval,
        "planted_failure": planted,
    }


class FrontierWilsonValidationRedTeam(unittest.TestCase):
    def setUp(self):
        if not _frontier_hardening_present():
            self.skipTest(
                "Phase 20 Lane 9 frontier hardening (b8aecbd) is not merged; "
                "red-team contract dormant"
            )
        self._tmp = tempfile.TemporaryDirectory(prefix="wubu_rt_frontier_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_validator_recomputes_wilson_bounds_from_counts(self):
        cfg, report = _frontier_live_report(self.tmp)
        self.assertTrue(report["validation"]["passed"], report["validation"]["problems"])
        tampered = _rewrite_suite_metric(
            report, "mmlu_pro", 50.0, _wilson_detail()
        )
        problems = GAUNTLET.validate_report(
            tampered, cfg, check_validation_block=False
        )
        self.assertTrue(
            any("wilson" in problem.lower() or "bounds" in problem.lower()
                for problem in problems),
            "validator accepted [0, 99] as the Wilson interval for 1/8 at score 50%%: %r"
            % (problems,),
        )

    def test_lm_eval_constant_control_is_not_a_copy_of_random(self):
        document = {"results": {"mmlu_pro": {"acc,none": 0.40, "correct": 40, "n": 100}}}
        record = GAUNTLET.parse_lm_eval_records(document, ["mmlu_pro"])["mmlu_pro"]
        controls = record["planted_failure"]
        self.assertNotEqual(
            controls["random_baseline_pct"],
            controls["constant_baseline_pct"],
            "random and constant-answer controls collapsed to one value: %r" % (controls,),
        )

    def test_validator_rejects_missing_planted_verdict(self):
        cfg, report = _frontier_live_report(self.tmp)
        detail = _wilson_detail()
        detail["planted_failure"] = {}
        tampered = _rewrite_suite_metric(report, "mmlu_pro", 50.0, detail)
        problems = GAUNTLET.validate_report(
            tampered, cfg, check_validation_block=False
        )
        self.assertTrue(
            any("planted" in problem.lower() for problem in problems),
            "validator accepted a statistical metric with no planted verdict: %r"
            % (problems,),
        )

    def test_validator_rejects_statistical_false_escape_hatch(self):
        cfg, report = _frontier_live_report(self.tmp)
        detail = _wilson_detail()
        detail["statistical"] = False
        tampered = _rewrite_suite_metric(report, "mmlu_pro", 50.0, detail)
        problems = GAUNTLET.validate_report(
            tampered, cfg, check_validation_block=False
        )
        self.assertTrue(
            any("statistical" in problem.lower() or "wilson" in problem.lower()
                for problem in problems),
            "validator accepted statistical=false to bypass the CI/planted gate: %r"
            % (problems,),
        )

    def test_validator_rejects_planted_gate_without_controls(self):
        cfg, report = _frontier_live_report(self.tmp)
        detail = _exact_wilson_detail(planted={"gate_passed": True})
        tampered = _rewrite_suite_metric(
            report, "mmlu_pro", detail["value"], detail
        )
        problems = GAUNTLET.validate_report(
            tampered, cfg, check_validation_block=False
        )
        self.assertTrue(
            any("controls are missing" in problem for problem in problems),
            "validator accepted a planted gate with no random/constant controls: %r"
            % (problems,),
        )

    def test_validator_rejects_planted_gate_without_rejection_verdict(self):
        cfg, report = _frontier_live_report(self.tmp)
        planted = dict(_exact_wilson_detail()["planted_failure"])
        planted.pop("rejected_as_planted", None)
        detail = _exact_wilson_detail(planted=planted)
        tampered = _rewrite_suite_metric(
            report, "mmlu_pro", detail["value"], detail
        )
        problems = GAUNTLET.validate_report(
            tampered, cfg, check_validation_block=False
        )
        self.assertTrue(
            any("rejection verdict is missing" in problem for problem in problems),
            "validator accepted a planted gate without its rejection verdict: %r"
            % (problems,),
        )

    def test_validator_rejects_non_smoke_metric_relabeled_as_smoke(self):
        cfg, report = _frontier_live_report(self.tmp)
        detail = _exact_wilson_detail()
        detail["statistical"] = False
        detail["source"] = "wubuos_smoke"
        tampered = _rewrite_suite_metric(
            report, "mmlu_pro", detail["value"], detail
        )
        problems = GAUNTLET.validate_report(
            tampered, cfg, check_validation_block=False
        )
        self.assertTrue(
            any("statistical=false" in problem for problem in problems),
            "validator accepted statistical=false on a scored metric relabeled "
            "as a smoke source: %r" % (problems,),
        )


def _qwen_multipl_e_row():
    items = [{"language": "python", "prompt": "p0", "_pass": True, "task_id": "a0"}]
    for index in range(7):
        items.append({
            "language": "java",
            "prompt": "p%d" % index,
            "_pass": False,
            "task_id": "b%d" % index,
        })

    saved = {
        "load_items": QWEN.load_items,
        "audit_items": QWEN.audit_items,
        "generate_continuation": QWEN.generate_continuation,
        "run_multipl_e_item": QWEN.run_multipl_e_item,
    }
    QWEN.load_items = lambda task, n, args: (items, "offline")
    QWEN.audit_items = lambda auditor, its: {"checked": len(its), "passed": True}
    QWEN.generate_continuation = lambda *args, **kwargs: "code"
    QWEN.run_multipl_e_item = lambda item, continuation, timeout=2.0: {
        "passed": item.get("_pass", False)
    }
    try:
        args = argparse.Namespace(
            bin="wubu_fast", checkpoint="unused", live=False, timeout=2,
            ruler_context_bytes=2048, ruler_needles=2, cot_tokens=16,
            code_tokens=16, if_tokens=16, code_timeout=2.0,
        )
        return QWEN.evaluate_task("multipl_e", args, 8, None)
    finally:
        for name, value in saved.items():
            setattr(QWEN, name, value)


class QwenRedTeamScorecard(unittest.TestCase):
    def setUp(self):
        if not _qwen_hardening_present():
            self.skipTest(
                "Phase 20 Lane 9 Qwen hardening (b8aecbd) is not merged; "
                "red-team contract dormant"
            )
        self._tmp = tempfile.TemporaryDirectory(prefix="wubu_rt_qwen_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_multipl_e_wilson_denominator_matches_reported_macro_score(self):
        row = _qwen_multipl_e_row()
        self.assertEqual(row["pass_at_1"], 50.0)
        self.assertEqual(row["correct"], 1)
        self.assertEqual(row["n"], 8)
        interval = "[%r, %r]" % (row["ci95_lower_pct"], row["ci95_upper_pct"])
        self.assertGreaterEqual(row["ci95_lower_pct"], 0.0)
        self.assertLessEqual(row["ci95_upper_pct"], 100.0)
        self.assertLessEqual(
            row["ci95_lower_pct"], row["pass_at_1"],
            "macro score %r outside its own Wilson interval %s"
            % (row["pass_at_1"], interval),
        )
        self.assertLessEqual(
            row["pass_at_1"], row["ci95_upper_pct"],
            "macro score %r outside its own Wilson interval %s"
            % (row["pass_at_1"], interval),
        )

    def test_qwen_validator_rejects_score_outside_wilson_interval(self):
        row = _qwen_multipl_e_row()
        row["kind"] = "mc"
        row.pop("language_counts", None)
        row.pop("language_pass_at_1", None)
        row.pop("languages", None)
        row["correct"] = 4
        row["n"] = 8
        row["pass_at_1"] = 50.0
        micro = QWEN.wilson_ci95_bounds(4, 8)
        row["ci95_lower_pct"] = micro["lower"]
        row["ci95_upper_pct"] = micro["upper"]
        row["ci95_half_width"] = micro["half_width"]
        row["ci95_method"] = micro["method"]
        row["planted_failure"] = QWEN.planted_failure_check(
            4, 8, 0.0, 0.0, bounds=micro, score_pct=50.0
        )
        row["accuracy"] = 99.0
        with self.assertRaises(QWEN.AuditError) as raised:
            QWEN.validate_benchmark_row("mmlu_pro", row, QWEN.QwenEvalConfig())
        self.assertIn("outside its own Wilson interval", str(raised.exception))

    def test_multipl_e_requires_language_counts(self):
        row = _qwen_multipl_e_row()
        row.pop("language_counts", None)
        row.pop("language_pass_at_1", None)
        row.pop("languages", None)
        row["correct"] = 4
        row["n"] = 8
        row["pass_at_1"] = 50.0
        row["accuracy"] = 50.0
        micro = QWEN.wilson_ci95_bounds(4, 8)
        row["ci95_lower_pct"] = micro["lower"]
        row["ci95_upper_pct"] = micro["upper"]
        row["ci95_half_width"] = micro["half_width"]
        row["ci95_method"] = micro["method"]
        row["planted_failure"] = QWEN.planted_failure_check(
            4, 8, 0.0, 0.0, bounds=micro, score_pct=50.0
        )
        with self.assertRaises(QWEN.AuditError) as raised:
            QWEN.validate_benchmark_row("multipl_e", row, QWEN.QwenEvalConfig())
        self.assertIn("language counts", str(raised.exception))

    def test_multipl_e_rejects_score_not_equal_to_macro_mean(self):
        row = _qwen_multipl_e_row()
        row["language_counts"] = {
            "python": {"correct": 4, "n": 8},
            "java": {"correct": 4, "n": 8},
        }
        row["language_pass_at_1"] = {"python": 50.0, "java": 50.0}
        row["correct"] = 8
        row["n"] = 16
        row["pass_at_1"] = 60.0
        row["accuracy"] = 60.0
        row.pop("gap_pp", None)
        macro = QWEN.macro_wilson_bounds([(4, 8), (4, 8)])
        row["ci95_lower_pct"] = macro["lower"]
        row["ci95_upper_pct"] = macro["upper"]
        row["ci95_half_width"] = macro["half_width"]
        row["ci95_method"] = macro["method"]
        row["planted_failure"] = QWEN.planted_failure_check(
            8, 16, 0.0, 0.0, bounds=macro, score_pct=60.0
        )
        with self.assertRaises(QWEN.AuditError) as raised:
            QWEN.validate_benchmark_row("multipl_e", row, QWEN.QwenEvalConfig())
        self.assertIn("macro mean", str(raised.exception))

    def test_compact_scorecard_rows_bind_checkpoint_digest(self):
        report = QWEN.synthetic_report(tasks=["mmlu_pro"], n=8)
        checkpoint_sha = "a" * 64
        report.setdefault("model", {})["checkpoint_sha256_before"] = checkpoint_sha
        report_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        records, _jsonl, _digest, _hit = QWEN.emit_render_outputs(
            report, report_bytes, self.tmp / "qwen.json", QWEN.QwenEvalConfig()
        )
        self.assertTrue(records)
        for row in records:
            self.assertEqual(
                row.get("checkpoint_sha256"), checkpoint_sha,
                "scorecard row is not bound to the checkpoint digest: %r" % sorted(row),
            )

    def test_replay_rejects_mutated_checkpoint(self):
        checkpoint = self.tmp / "ck.wubu"
        checkpoint.write_bytes(b"checkpoint-data")
        binary = self.tmp / "wubu_fast"
        binary.write_bytes(b"binary")
        config = QWEN.QwenEvalConfig()
        report = QWEN.synthetic_report(tasks=["mmlu_pro", "aime24"], n=8)
        report_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        out_path = self.tmp / "qwen.json"
        records, jsonl_bytes, digest, _hit = QWEN.emit_render_outputs(
            report, report_bytes, out_path, config
        )
        compact = self.tmp / "qwen_table.jsonl"
        compact.write_bytes(jsonl_bytes)
        out_path.write_bytes(report_bytes)
        args = argparse.Namespace(bin=str(binary), checkpoint=str(checkpoint))
        manifest = QWEN.build_manifest(
            report, str(out_path), hashlib.sha256(report_bytes).hexdigest(),
            str(compact), hashlib.sha256(jsonl_bytes).hexdigest(), digest,
            args, config, ["wubu_qwen_eval.py"],
        )
        self.assertIn("checkpoint_sha256", manifest)
        self.assertTrue(manifest["checkpoint_sha256"])
        manifest_path = self.tmp / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.assertEqual(QWEN.replay_manifest(str(manifest_path), config)["replayed"], "PASS")

        checkpoint.write_bytes(b"MUTATED-checkpoint")
        with self.assertRaises(QWEN.AuditError):
            QWEN.replay_manifest(str(manifest_path), config)


if __name__ == "__main__":
    unittest.main(verbosity=2)
