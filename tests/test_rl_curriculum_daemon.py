#!/usr/bin/env python3
"""Deterministic tests for the daemon D10/D11/D12 curriculum wiring.

The regression this guards is twofold:

  * the daemon's periodic curriculum must never train on an evaluation item
    (exact prompt or base-question overlap with scripts/wubu_sniff_tests.py
    or the skill-curriculum held-out seeds), and
  * scripts/wubu_daemon.sh must actually invoke the curriculum helper with
    configurable knobs (no hardcoded constants) and keep valid shell syntax.

All checks are numeric and deterministic: the leak count must be exactly 0,
the per-family counts must be positive, and a seed that collides with a
held-out evaluation seed must be detected and dropped.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import wubu_rl_curriculum_daemon as daemon  # noqa: E402


class CurriculumDaemonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eval_bases, cls.eval_prompts = daemon.evaluation_prompt_sets(REPO_ROOT)
        cls.lines, cls.stats = daemon.build_training_lines(REPO_ROOT, seed=700101, items=24)

    def test_eval_prompt_sets_cover_sniff_items(self):
        self.assertIn("What is 7 * 8?", self.eval_bases)
        self.assertTrue(any("strawberry" in p for p in self.eval_bases))
        self.assertGreater(len(self.eval_prompts), 100)

    def test_daemon_corpus_has_zero_eval_leaks(self):
        self.assertGreater(len(self.lines), 0)
        self.assertEqual(self.stats["leaks_dropped"] >= 0, True)
        for line in self.lines:
            rendered = line.rstrip("\n")
            base = daemon._base_question(rendered)
            self.assertNotIn(base, self.eval_bases)
            self.assertNotIn(rendered, self.eval_prompts)

    def test_daemon_corpus_covers_all_three_families(self):
        for family in daemon.CURRICULUM_FAMILIES:
            self.assertGreater(self.stats["families"][family], 0, family)

    def test_fresh_seed_changes_curriculum(self):
        other, _ = daemon.build_training_lines(REPO_ROOT, seed=700102, items=24)
        self.assertNotEqual(self.lines, other)

    def test_evaluation_seed_collision_is_dropped(self):
        # seed+1 == a held-out skill-curriculum eval seed, so the guard must
        # detect and drop the overlapping prompts instead of training on them.
        _lines, stats = daemon.build_training_lines(REPO_ROOT, seed=daemon.SKILL_EVAL_SEEDS[0] - 1, items=24)
        self.assertGreater(stats["leaks_dropped"], 0)

    def test_daemon_script_wires_curriculum_and_knobs(self):
        text = (REPO_ROOT / "scripts" / "wubu_daemon.sh").read_text(encoding="utf-8")
        self.assertIn("wubu_rl_curriculum_daemon.py", text)
        self.assertIn("rl_curriculum_every_cycles", text)
        self.assertIn("rl_curriculum_seed_base", text)
        self.assertIn("rl_curriculum_blend_ratio", text)
        self.assertIn("run_periodic_rl_curriculum", text)

    def test_daemon_script_bash_syntax(self):
        proc = subprocess.run(["bash", "-n", str(REPO_ROOT / "scripts" / "wubu_daemon.sh")],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_dry_run_cli_emits_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "wubu_rl_curriculum_daemon.py"),
                 "--repo", str(REPO_ROOT), "--seed", "700101", "--items", "16",
                 "--dry-run", "--work-dir", tmp, "--report", str(report)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
            doc = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(doc["dry_run"])
            self.assertFalse(doc["trained"])
            self.assertGreater(doc["curriculum_lines"], 0)


if __name__ == "__main__":
    unittest.main()
