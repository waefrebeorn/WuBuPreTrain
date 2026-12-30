#!/usr/bin/env python3
"""Unit tests for scripts/wubu_usable_scorecard.py (fail-closed statuses)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_module():
    path = ROOT / "scripts" / "wubu_usable_scorecard.py"
    spec = importlib.util.spec_from_file_location("wubu_usable_scorecard", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class UsableScorecardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_compare_operators(self):
        self.assertTrue(self.mod.compare(128, ">=", 64))
        self.assertFalse(self.mod.compare(16, ">=", 1024))
        self.assertTrue(self.mod.compare(0.05, "<=", 0.05))
        self.assertIsNone(self.mod.compare(None, ">=", 1))

    def test_eval_int_expr(self):
        self.assertEqual(self.mod.eval_int_expr("320u"), 320)
        self.assertEqual(
            self.mod.eval_int_expr("(2ULL * 1024ULL * 1024ULL * 1024ULL)"),
            2 * 1024 ** 3,
        )
        self.assertEqual(self.mod.eval_int_expr("(4u * 2048u)"), 8192)

    def test_missing_artifact_is_unmeasured_not_pass(self):
        targets = [
            {
                "id": "context.niah",
                "area": "context",
                "title": "niah",
                "unit": "fraction",
                "comparator": ">=",
                "target": 0.9,
                "required": True,
                "measurement": {
                    "type": "artifact",
                    "json_path": "context.niah.accuracy",
                    "min_n": 16,
                    "n_field": "context.niah.n",
                },
            }
        ]
        results = self.mod.evaluate(targets, {"artifacts": None})
        self.assertEqual(results[0]["status"], "unmeasured")
        self.assertIsNone(results[0]["current"])

    def test_small_n_artifact_is_unmeasured(self):
        targets = [
            {
                "id": "context.niah",
                "area": "context",
                "title": "niah",
                "unit": "fraction",
                "comparator": ">=",
                "target": 0.9,
                "required": True,
                "measurement": {
                    "type": "artifact",
                    "json_path": "context.niah.accuracy",
                    "min_n": 16,
                    "n_field": "context.niah.n",
                },
            }
        ]
        facts = {"artifacts": {"context": {"niah": {"accuracy": 1.0, "n": 4}}}}
        results = self.mod.evaluate(targets, facts)
        self.assertEqual(results[0]["status"], "unmeasured")

    def test_measured_artifact_passes_when_above_target(self):
        targets = [
            {
                "id": "context.niah",
                "area": "context",
                "title": "niah",
                "unit": "fraction",
                "comparator": ">=",
                "target": 0.9,
                "required": True,
                "measurement": {
                    "type": "artifact",
                    "json_path": "context.niah.accuracy",
                    "min_n": 16,
                    "n_field": "context.niah.n",
                },
            }
        ]
        facts = {"artifacts": {"context": {"niah": {"accuracy": 0.95, "n": 32}}}}
        results = self.mod.evaluate(targets, facts)
        self.assertEqual(results[0]["status"], "pass")

    def test_code_limits_from_real_headers(self):
        limits = self.mod.read_code_limits(
            [
                {"file": "include/wubu_model.h", "symbol": "WUBU_MODEL_MAX_LAYERS"},
                {"file": "include/wubu_model.h", "symbol": "WUBU_MODEL_MAX_VOCAB"},
                {"file": "include/wubu_kvfs_pager.h", "symbol": "WUBU_KVFS_PAGER_MAX_GEN"},
            ]
        )
        self.assertEqual(limits["WUBU_MODEL_MAX_LAYERS"], 16)
        self.assertEqual(limits["WUBU_MODEL_MAX_VOCAB"], 320)
        self.assertEqual(limits["WUBU_KVFS_PAGER_MAX_GEN"], 524288)

    def test_config_targets_are_well_formed(self):
        cfg = json.loads((ROOT / "config/usable_targets.json").read_text())
        ids = [t["id"] for t in cfg["targets"]]
        self.assertEqual(len(ids), len(set(ids)), "target ids must be unique")
        for target in cfg["targets"]:
            self.assertIn(target["comparator"], (">=", "<=", "==", ">", "<"))
            self.assertTrue(target["measurement"]["type"])

    def test_cli_no_binary_reports_unmeasured_only(self):
        with tempfile.TemporaryDirectory() as td:
            targets = Path(td) / "targets.json"
            targets.write_text(
                json.dumps(
                    {
                        "schema": "test/1",
                        "goal": "G7",
                        "targets": [
                            {
                                "id": "t.unmeasured",
                                "area": "test",
                                "title": "unmeasured",
                                "unit": "x",
                                "comparator": ">=",
                                "target": 1,
                                "required": True,
                                "measurement": {
                                    "type": "artifact",
                                    "json_path": "a.b",
                                },
                            }
                        ],
                    }
                )
            )
            out = Path(td) / "out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/wubu_usable_scorecard.py"),
                    "--targets",
                    str(targets),
                    "--bin",
                    str(Path(td) / "missing_bin"),
                    "--checkpoints-dir",
                    str(Path(td) / "missing_ckpts"),
                    "--artifact",
                    str(Path(td) / "missing_art.json"),
                    "--no-smoke-train",
                    "--no-kvfs-probe",
                    "--json-out",
                    str(out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("UNMEASURED", proc.stdout)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["counts"]["pass"], 0)
            self.assertEqual(payload["counts"]["unmeasured"], 1)
            self.assertEqual(payload["counts"]["required_unmeasured"], 1)


if __name__ == "__main__":
    unittest.main()
