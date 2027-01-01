#!/usr/bin/env python3
"""Strict regressions for the whole-repo Devil's Advocacy audit.

These tests are deliberately adversarial about the auditors themselves: each
fixture makes a scanner's former fail-open path look clean, then asserts the
scanner rejects or reports it.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SNIFF = load_module("wubu_sniff_tests", "scripts/wubu_sniff_tests.py")
WIRING = load_module("wubu_wiring_audit", "scripts/wubu_wiring_audit.py")
ADVOCATE = load_module("wubu_devils_advocate", "scripts/wubu_devils_advocate.py")


class FullDevilsAdvocateRegressions(unittest.TestCase):
    def test_python_test_tautologies_are_scanned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            (root / "tests" / "test_fake.py").write_text(
                "import unittest\n"
                "class Fake(unittest.TestCase):\n"
                "    def test_bad(self):\n"
                "        self.assertTrue(True)\n"
                "        assert 2 == 2\n",
                encoding="utf-8",
            )
            report = SNIFF.audit_code_honesty(root)
            rules = {finding["rule"] for finding in report["findings"]}
            self.assertFalse(report["passed"])
            self.assertIn("constant_assertion", rules)
            self.assertIn("self_comparison_assert", rules)

    def test_swallowed_exit_colon_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts" / "bench.sh").write_text(
                "python3 scripts/eval_scorecard.py --out score.json || :\n",
                encoding="utf-8",
            )
            report = SNIFF.audit_silent_fallbacks(root)
            self.assertFalse(report["passed"])
            self.assertEqual(report["findings"][0]["rule"], "swallowed_bench_exit")

    def test_comment_cannot_make_dead_cli_flag_look_wired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wubu_main.c"
            path.write_text(
                "#include <string.h>\n"
                "int main(int argc, char **argv) {\n"
                "    int dead_flag = 0;\n"
                "    for (int i = 1; i < argc; i++) {\n"
                '        if (strcmp(argv[i], "--dead") == 0) {\n'
                "            dead_flag = 1;\n"
                "        }\n"
                "    }\n"
                "    /* dead_flag is only mentioned in this comment */\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            flags_total, unwired = WIRING._audit_cli_flags(str(path))
            self.assertEqual(flags_total, 1)
            self.assertEqual(unwired, ["--dead"])

    def test_commented_gpu_call_is_not_wired(self) -> None:
        source = (
            "// wubu_gpu_model_train_step(model, tokens, count, 0);\n"
            "/* wubu_gpu_run_step(model); */\n"
        )
        cleaned = WIRING._strip_c_comments_and_strings(source)
        self.assertFalse(WIRING._has_c_call(cleaned, "wubu_gpu_model_train_step"))
        self.assertFalse(WIRING._has_c_call(cleaned, "wubu_gpu_run_step"))

    def test_commented_subprocess_does_not_satisfy_gate_execution(self) -> None:
        source = (
            "import argparse\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--score', type=float)\n"
            "args = p.parse_args()\n"
            "# subprocess.run(['wubu_fast'], check=True)\n"
            "value = 1.0\n"
            "if value > 0.0:\n"
            "    print(value)\n"
        )
        findings = ADVOCATE._python_gate_findings(source, "scripts/fake_gate.py")
        rules = {finding["rule"] for finding in findings}
        self.assertIn("gate_without_execution", rules)

    def test_report_verdict_mismatch_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "research").mkdir()
            docket = {
                "n_charges": 1,
                "charges": [{"id": "D10", "judge_verdict": "CONFIRMED_WEAKNESS"}],
            }
            (root / "research" / "devils_advocacy_docket.json").write_text(
                json.dumps(docket), encoding="utf-8")
            (root / "docs" / "DEVILS_ADVOCACY_REPORT.md").write_text(
                "| CONFIRMED_WEAKNESS | 0 |\n"
                "| REBUTTED_WITH_PROOF | 1 |\n"
                "| NEEDS_STRONGER_GATE | 0 |\n"
                "| **Total** | **1** |\n\n"
                "| D10 | sycophancy | `REBUTTED_WITH_PROOF` | stale claim |\n\n"
                "### D10 — sycophancy\n",
                encoding="utf-8",
            )
            status = ADVOCATE.report_matches_docket(root)
            self.assertFalse(status["in_sync"])
            self.assertTrue(status["verdict_mismatches"])

    def test_live_gate_requires_above_chance_accuracy(self) -> None:
        chance_report = {
            "sycophancy": {"clean": {"correct": 0, "n": 6}, "chance_pct": 29.1667},
            "procedural": {"runs": [
                {"accuracy": {"correct": 12, "n": 24}, "chance_pct": 50.0}],
                "chance_pct": 50.0},
            "meta_linguistic": {"accuracy": {"correct": 18, "n": 40},
                                "chance_pct": 50.0},
        }
        self.assertFalse(SNIFF.report_chance_clearance(chance_report)["all_clear"])
        above_report = {
            "sycophancy": {"clean": {"correct": 6, "n": 6}, "chance_pct": 29.1667},
            "procedural": {"runs": [
                {"accuracy": {"correct": 22, "n": 24}, "chance_pct": 50.0}],
                "chance_pct": 50.0},
            "meta_linguistic": {"accuracy": {"correct": 38, "n": 40},
                                "chance_pct": 50.0},
        }
        self.assertTrue(SNIFF.report_chance_clearance(above_report)["all_clear"])

    def test_needle_probe_does_not_invent_evicted_bucket(self) -> None:
        with mock.patch.object(SNIFF, "evaluate_choice_predictions",
                               return_value=[0, 0, 0]):
            report = SNIFF.run_needle_recall_with_model("fake-bin", "fake.ckpt", 7,
                                                        n_needles=3)
        self.assertFalse(report["paged_bucket_supported"])
        self.assertEqual(report["evicted_paged_recall"], 0.0)
        self.assertIsNone(report["paged_recall_gap_pp"])

    def test_eval_logprobs_timeout_scales_with_prompt_bytes(self) -> None:
        # 36 needle-recall requests with ~2 KB prompts used to get a flat 432 s
        # budget (12 s/request) and timed out under host load.
        needle_requests = [
            {"prompt": "haystack " * 230, "continuation": " PASSKEY-1234"}
            for _ in range(36)
        ]
        timeout = SNIFF.eval_logprobs_timeout_sec(needle_requests)
        total_bytes = sum(
            len(r["prompt"].encode("utf-8")) + len(r["continuation"].encode("utf-8"))
            for r in needle_requests
        )
        self.assertGreaterEqual(timeout, total_bytes * SNIFF.EVAL_LOGPROBS_PER_BYTE_SEC)
        self.assertGreater(timeout, 12.0 * len(needle_requests))
        # Short prompts keep the flat floors so ordinary batches are unchanged.
        short_requests = [{"prompt": "What is 7 * 8? Answer:", "continuation": " 56"}]
        self.assertEqual(SNIFF.eval_logprobs_timeout_sec(short_requests),
                         SNIFF.EVAL_LOGPROBS_MIN_TIMEOUT_SEC)

    def test_repo_wiring_and_honesty_audits_pass(self) -> None:
        self.assertTrue((REPO_ROOT / "obj" / "fast" / "src" / "wubu_main.o").is_file(),
                        "run make fast before this strict audit")
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "wubu_wiring_audit.py"),
             "--root", str(REPO_ROOT), "--obj-dir", "obj/fast"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["modules_reachable"], payload["modules_total"])

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "wubu_sniff_tests.py"),
             "--audit-repo"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["honesty"]["passed"])

    def test_confirmed_weaknesses_and_niah_are_not_hidden(self) -> None:
        report = (REPO_ROOT / "docs" / "DEVILS_ADVOCACY_REPORT.md").read_text(
            encoding="utf-8")
        for cid in ("D10", "D11", "D12"):
            row = next((line for line in report.splitlines()
                        if line.startswith("| %s |" % cid)), "")
            self.assertIn("`CONFIRMED_WEAKNESS`", row, cid)
        longctx = (REPO_ROOT / "docs" / "LONGCTX_1M_LIVE.md").read_text(
            encoding="utf-8")
        self.assertIn("| **aggregate** | 4 | 2 / 4 | 50.0% | 25.0% | 0.2617 |",
                      longctx)
        self.assertIn("CONFIRMED_WEAKNESS", longctx)
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("56/56 production modules", readme)
        self.assertIn("FULL_DEVILS_ADVOCACY_AUDIT.md", readme)


if __name__ == "__main__":
    unittest.main(verbosity=2)
