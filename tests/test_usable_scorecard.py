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
                {"file": "include/wubu_model.h", "symbol": "WUBU_CKPT_MAX_BYTES"},
                {"file": "include/wubu_kvfs_pager.h", "symbol": "WUBU_KVFS_PAGER_MAX_GEN"},
            ]
        )
        self.assertEqual(limits["WUBU_MODEL_MAX_LAYERS"], 36)
        self.assertEqual(limits["WUBU_MODEL_MAX_VOCAB"], 32768)
        self.assertEqual(limits["WUBU_CKPT_MAX_BYTES"], 16 * 1024 ** 3)
        self.assertEqual(limits["WUBU_KVFS_PAGER_MAX_GEN"], 524288)

    def test_code_limit_status_tracks_header_value(self):
        # Exercise the evaluate() path against real config targets so the
        # status is driven by the parsed header, not a literal assertion.
        cfg = json.loads((ROOT / "config/usable_targets.json").read_text())
        targets = [
            t
            for t in cfg["targets"]
            if t["measurement"].get("type") == "code_limit"
        ]
        self.assertTrue(targets, "expected config to carry code_limit targets")
        limits = self.mod.read_code_limits(
            [
                {"file": t["measurement"]["file"], "symbol": t["measurement"]["symbol"]}
                for t in targets
            ]
        )
        results = self.mod.evaluate(targets, {"code_limits": limits})
        for result in results:
            self.assertEqual(
                result["status"],
                "pass",
                f"{result['id']} current={result['current']} target={result['target']}",
            )

        regressed = dict(limits)
        regressed["WUBU_MODEL_MAX_LAYERS"] = 16
        layer_targets = [
            t for t in targets if t["measurement"]["symbol"] == "WUBU_MODEL_MAX_LAYERS"
        ]
        results = self.mod.evaluate(layer_targets, {"code_limits": regressed})
        self.assertEqual(results[0]["status"], "fail")

    def test_config_targets_are_well_formed(self):
        cfg = json.loads((ROOT / "config/usable_targets.json").read_text())
        ids = [t["id"] for t in cfg["targets"]]
        self.assertEqual(len(ids), len(set(ids)), "target ids must be unique")
        self.mod.validate_targets(cfg)

    def test_smoke_checkpoint_architecture_is_unmeasured(self):
        targets = [
            {
                "id": "context.native_window_tokens",
                "area": "context",
                "title": "native window",
                "unit": "tokens",
                "comparator": ">=",
                "target": 1048576,
                "required": True,
                "measurement": {"type": "checkpoint_cfg", "field": "ctx_len"},
            }
        ]
        facts = {
            "checkpoint": {
                "kind": "smoke-train",
                "cfg": {"ctx_len": 128, "attn_window": 16},
            }
        }
        result = self.mod.evaluate(targets, facts)[0]
        self.assertEqual(result["status"], "unmeasured")
        self.assertIsNone(result["current"])

    def test_kvfs_probe_requires_exact_target_contract(self):
        targets = [
            {
                "id": "context.pager_needle_topk_1m",
                "area": "context",
                "title": "pager",
                "unit": "fraction",
                "comparator": ">=",
                "target": 0.99,
                "required": False,
                "measurement": {
                    "type": "kvfs_probe",
                    "field": "topk_rate",
                    "tokens": 1048576,
                    "needles": 16,
                    "topk": 1,
                },
            }
        ]
        facts = {
            "kvfs": {
                "1048576:16:1": {
                    "tokens": 1024,
                    "needles": 16,
                    "topk": 1,
                    "topk_rate": 1.0,
                },
                "topk_rate": 1.0,
            }
        }
        result = self.mod.evaluate(targets, facts)[0]
        self.assertEqual(result["status"], "unmeasured")

    def test_stream_probe_enforces_tokens_and_device(self):
        target = {
            "id": "output.stream_throughput_tok_s",
            "area": "output",
            "title": "throughput",
            "unit": "tok/s",
            "comparator": ">=",
            "target": 200.0,
            "required": True,
            "measurement": {
                "type": "stream_probe",
                "field": "tok_per_s",
                "tokens": 64,
                "device": "cuda",
            },
        }
        for stream in (
            {"requested": 32, "generated": 32, "tok_per_s": 999.0, "device": "cuda"},
            {"requested": 64, "generated": 64, "tok_per_s": 999.0, "device": "cpu"},
            {"requested": 64, "generated": 64, "tok_per_s": 999.0},
        ):
            result = self.mod.evaluate([target], {"stream": stream})[0]
            self.assertEqual(result["status"], "unmeasured", stream)

        stream = {
            "requested": 64,
            "generated": 64,
            "tok_per_s": 999.0,
            "device": "cuda",
        }
        result = self.mod.evaluate([target], {"stream": stream})[0]
        self.assertEqual(result["status"], "pass")

    def test_niah_requires_significance_not_only_accuracy(self):
        targets = [
            {
                "id": "context.multi_needle_niah_1m",
                "area": "context",
                "title": "niah",
                "unit": "fraction",
                "comparator": ">=",
                "target": 0.5,
                "required": True,
                "measurement": {
                    "type": "artifact",
                    "json_path": "context.niah_1m.accuracy",
                    "min_n": 1,
                    "n_field": "context.niah_1m.n",
                    "chance": 0.25,
                    "significance": 0.05,
                },
            }
        ]
        facts = {"artifacts": {"context": {"niah_1m": {"accuracy": 0.5, "n": 8}}}}
        result = self.mod.evaluate(targets, facts)[0]
        self.assertEqual(result["status"], "fail")
        self.assertGreaterEqual(result["p_value"], 0.05)

    def test_config_validation_rejects_malformed_measurements(self):
        def config_for(measurement):
            return {
                "schema": "test/1",
                "goal": "G7",
                "targets": [
                    {
                        "id": "t.malformed",
                        "area": "test",
                        "title": "malformed",
                        "unit": "x",
                        "comparator": ">=",
                        "target": 1,
                        "measurement": measurement,
                    }
                ],
            }

        cases = [
            {"type": "unsupported", "field": "x"},
            {
                "type": "artifact",
                "json_path": "a.b",
                "min_n": 16,
            },
            {
                "type": "artifact",
                "json_path": "a.b",
                "min_n": 16,
                "n_field": "",
            },
            {
                "type": "code_limit",
                "file": "include/does_not_exist.h",
                "symbol": "WUBU_MISSING",
            },
            {
                "type": "code_limit",
                "file": "include/wubu_model.h",
                "symbol": "WUBU_MISSING",
            },
            {
                "type": "kvfs_probe",
                "field": "topk_rate",
                "tokens": 1024,
                "needles": 16,
            },
        ]
        for measurement in cases:
            with self.subTest(measurement=measurement):
                with self.assertRaises(ValueError):
                    self.mod.validate_targets(config_for(measurement))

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
