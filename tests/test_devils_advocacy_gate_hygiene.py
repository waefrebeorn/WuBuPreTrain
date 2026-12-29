#!/usr/bin/env python3
"""Regressions for Devil's Advocacy Board output hygiene.

The regression gate used to regenerate the tracked report/docket in place:
it dropped every hand-written addendum after the generated ``## Reproduce``
block and rewrote ``research/devils_advocacy_docket.json`` on every run.
These tests pin both guarantees: addenda survive regeneration and the board
audit leaves the tracked tree untouched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_BOARD_OUTPUTS = (
    "research/devils_advocacy_docket.json",
    "docs/DEVILS_ADVOCACY_REPORT.md",
)
ADDENDUM_MARKER = "## Phase 99 Lane 0 — synthetic addendum that must survive"


def load_advocate():
    spec = importlib.util.spec_from_file_location(
        "wubu_devils_advocate", REPO_ROOT / "scripts" / "wubu_devils_advocate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ADVOCATE = load_advocate()


def _docket_fixture() -> dict:
    charge = {
        "id": "D01",
        "category": "benchmark_fraud",
        "critic_charge": "synthetic charge",
        "evidence_path": "scripts/eval_scorecard.py",
        "defender_rebuttal": "synthetic rebuttal",
        "rebuttal_numbers": {"synthetic": 1},
        "judge_verdict": "CONFIRMED_WEAKNESS",
        "recommended_fix": "synthetic fix",
    }
    return {
        "board": "WuBu Automated Devil's Advocacy Board",
        "pipeline": ["master_critic", "defender_rebuttal", "chief_judge"],
        "verdict_counts": {
            "CONFIRMED_WEAKNESS": 1,
            "REBUTTED_WITH_PROOF": 0,
            "NEEDS_STRONGER_GATE": 0,
        },
        "n_charges": 1,
        "charges": [charge],
    }


class AddendaPreservation(unittest.TestCase):
    def test_write_outputs_preserves_trailing_addenda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / ADVOCATE.DEFAULT_REPORT
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                ADVOCATE.render_report(_docket_fixture())
                + "\n" + ADDENDUM_MARKER + "\n\nbody line\n",
                encoding="utf-8",
            )
            ADVOCATE.write_outputs(
                root, _docket_fixture(), ADVOCATE.DEFAULT_DOCKET, ADVOCATE.DEFAULT_REPORT)
            rewritten = report_path.read_text(encoding="utf-8")
            self.assertIn(ADDENDUM_MARKER, rewritten)
            self.assertIn("body line", rewritten)
            self.assertTrue(
                ADVOCATE.report_matches_docket(root)["in_sync"],
                "addenda must not break report/docket sync",
            )

    def test_write_outputs_creates_report_without_addenda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ADVOCATE.write_outputs(
                root, _docket_fixture(), ADVOCATE.DEFAULT_DOCKET, ADVOCATE.DEFAULT_REPORT)
            rewritten = (root / ADVOCATE.DEFAULT_REPORT).read_text(encoding="utf-8")
            self.assertNotIn(ADDENDUM_MARKER, rewritten)
            self.assertTrue(ADVOCATE.report_matches_docket(root)["in_sync"])


class RegressionGateHygiene(unittest.TestCase):
    def _gate_S_body(self) -> str:
        script = (REPO_ROOT / "scripts" / "wubu_regression_eval.sh").read_text(
            encoding="utf-8")
        match = re.search(r"^gate_S\(\) \{\n(.*?)^\}", script, re.M | re.S)
        self.assertIsNotNone(match, "gate_S function not found")
        return match.group(1)

    def test_gate_S_writes_board_outputs_to_ignored_scratch(self) -> None:
        body = self._gate_S_body()
        self.assertIn('--docket "$docket"', body)
        self.assertIn('--report "$report"', body)
        self.assertIn('local docket="${dir}/devils_advocacy_docket.json"', body)
        self.assertIn('local report="${dir}/DEVILS_ADVOCACY_REPORT.md"', body)
        for tracked in TRACKED_BOARD_OUTPUTS:
            self.assertNotIn(tracked, body,
                             "gate_S must not reference tracked path " + tracked)
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", "obj/gate_run_probe/x.json"],
            cwd=REPO_ROOT, check=False,
        )
        self.assertEqual(ignored.returncode, 0, "obj/ must stay gitignored")

    def _git_status(self) -> str:
        proc = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
        )
        return proc.stdout

    def test_board_audit_leaves_git_tree_clean(self) -> None:
        originals = {
            rel: (REPO_ROOT / rel).read_bytes() for rel in TRACKED_BOARD_OUTPUTS
        }
        before = self._git_status()
        scratch = REPO_ROOT / "obj" / ("devils_gate_hygiene_%d" % os.getpid())
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        docket = scratch / "devils_advocacy_docket.json"
        report = scratch / "DEVILS_ADVOCACY_REPORT.md"
        try:
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "wubu_devils_advocate.py"),
                 "--self-test", "--audit-repo",
                 "--docket", str(docket), "--report", str(report)],
                cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=900, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
            payload = json.loads(proc.stdout)
            self.assertTrue(payload.get("passed"), json.dumps(payload)[-2000:])
            self.assertTrue(docket.is_file(), "docket was not written to scratch")
            self.assertTrue(report.is_file(), "report was not written to scratch")
            after = self._git_status()
            self.assertEqual(before, after,
                             "board audit rewrote tracked files: " + after)
        finally:
            for rel, data in originals.items():
                (REPO_ROOT / rel).write_bytes(data)
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)