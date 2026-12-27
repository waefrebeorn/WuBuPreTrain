#!/usr/bin/env python3
"""Fixtures and fail-closed checks for Gate AC (Parquet autoscaling).

The deterministic policy fixture is exercised end-to-end, the real binary is
exercised when ``WUBU_AUTOSCALE_TEST_LIVE=1``, and the gate is proven to fail
on planted missing metrics, non-finite values and every numeric threshold
violation.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = REPO_ROOT / "scripts" / "wubu_parquet_autoscale.py"
GATE = REPO_ROOT / "scripts" / "wubu_autoscale_gate.py"
FAST_BIN = REPO_ROOT / "wubu_fast"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wubu_autoscale_gate as gate  # noqa: E402
import wubu_parquet_autoscale as controller  # noqa: E402

REQUIRED_THRESHOLDS = (
    "loss_stall_window", "loss_floor", "degrade_window", "eff_rank_high",
    "eff_rank_low", "bn2_thresh", "fisher_high", "fisher_low",
    "energy_floor", "max_bpc_delta", "min_params", "max_params",
    "check_every",
)


def _thresholds(**overrides):
    values = {
        "min_grows": 1,
        "min_shrinks": 1,
        "stall_trigger_steps": 20,
        "max_bpc_delta": 0.02,
        "bn2_max": 0.80,
        "max_runtime_ratio": 3.0,
        "min_params": 0,
        "max_params": 0,
        "expected_parquet": "offline",
    }
    values.update(overrides)
    return values


def _fixture_report():
    cfg = controller.validate_config({})
    samples, events = controller.build_policy_fixture(cfg)
    return controller._assemble_report(
        cfg, samples, events, 0, 1.0, 1.0, 1.0,
        {"status": "skipped", "provenance": "offline", "rc": None,
         "bytes": 0, "bpc": None, "elapsed_s": 0.0},
        {"parquet": "offline", "source": "seeded-telemetry",
         "seed": cfg["seed"]},
        "fixture",
    )


class ConfigValidationTests(unittest.TestCase):
    def test_required_thresholds_are_config_driven(self) -> None:
        for key in REQUIRED_THRESHOLDS:
            self.assertIn(key, controller.CONFIG_DEFAULTS)

    def test_valid_config_roundtrips(self) -> None:
        cfg = controller.validate_config({"loss_stall_window": 3, "loss_floor": 0.1})
        self.assertEqual(cfg["loss_stall_window"], 3)
        self.assertAlmostEqual(cfg["loss_floor"], 0.1)

    def test_out_of_range_configs_reject(self) -> None:
        bad_configs = [
            {"min_params": 1000, "max_params": 100},
            {"max_params": -1},
            {"min_params": -5},
            {"loss_floor": -0.1},
            {"loss_stall_window": 0},
            {"degrade_window": 0},
            {"check_every": 0},
            {"max_bpc_delta": -0.01},
            {"max_bpc_delta": float("nan")},
            {"max_bpc_delta": float("inf")},
            {"energy_floor": 1.5},
            {"eff_rank_high": 1.2},
            {"bn2_thresh": 0.0},
            {"ffn_step": 7},
            {"unknown_threshold": 1},
        ]
        for bad in bad_configs:
            with self.subTest(bad=bad):
                with self.assertRaises(controller.ConfigError):
                    controller.validate_config(bad)

    def test_reject_fixtures_all_fail_closed(self) -> None:
        for kind, raw in controller.REJECT_FIXTURES.items():
            with self.subTest(kind=kind):
                with self.assertRaises(controller.ConfigError):
                    controller.validate_config(dict(raw))

    def test_cli_reject_fixture_returns_nonzero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CONTROLLER), "--reject-fixture"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        self.assertNotEqual(proc.returncode, 0)

    def test_cli_validate_only_accepts_and_rejects(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_autoscale_cfg_") as tmp:
            good = os.path.join(tmp, "good.json")
            bad = os.path.join(tmp, "bad.json")
            with open(good, "w", encoding="utf-8") as handle:
                json.dump({"loss_stall_window": 2, "max_bpc_delta": 0.02}, handle)
            with open(bad, "w", encoding="utf-8") as handle:
                json.dump({"min_params": 500000000, "max_params": 100}, handle)
            ok = subprocess.run(
                [sys.executable, str(CONTROLLER), "--validate-only", "--config", good],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            rejected = subprocess.run(
                [sys.executable, str(CONTROLLER), "--validate-only", "--config", bad],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertNotEqual(rejected.returncode, 0)


class DeterministicFixtureTests(unittest.TestCase):
    def test_fixture_triggers_both_directions_and_stall_window(self) -> None:
        report = _fixture_report()
        stream = report["deterministic_stream"]
        grows = [e for e in stream["events"] if e["type"] == "grow"]
        shrinks = [e for e in stream["events"] if e["type"] == "shrink"]
        self.assertGreaterEqual(len(grows), 1)
        self.assertGreaterEqual(len(shrinks), 1)
        self.assertLessEqual(report["stall_probe"]["first_grow_step"], 20)
        self.assertTrue(report["stall_probe"]["triggered"])
        for event in stream["events"]:
            self.assertTrue(math.isfinite(event["bpc_delta"]))
            self.assertLessEqual(event["bpc_delta"], 0.02)
        for sample in stream["samples"]:
            self.assertTrue(math.isfinite(sample["max_bn2"]))
            self.assertLessEqual(sample["max_bn2"], 0.80)

    def test_fixture_is_deterministic(self) -> None:
        first = _fixture_report()
        second = _fixture_report()
        self.assertEqual(first["deterministic_stream"]["events"],
                         second["deterministic_stream"]["events"])

    def test_gate_passes_fixture_report(self) -> None:
        report = _fixture_report()
        checks, violations = gate.evaluate_report(report, _thresholds())
        self.assertEqual(violations, [])
        self.assertTrue(checks)

    def test_gate_fails_missing_and_non_finite_metrics(self) -> None:
        report = _fixture_report()
        report["metrics"]["max_bn2"] = float("nan")
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("non-finite" in v for v in violations))

        report = _fixture_report()
        del report["metrics"]["runtime_ratio"]
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("runtime_ratio" in v for v in violations))

    def test_gate_fails_zero_events_and_slow_stall(self) -> None:
        report = _fixture_report()
        report["deterministic_stream"]["events"] = [
            e for e in report["deterministic_stream"]["events"] if e["type"] != "grow"]
        report["metrics"]["grow_events"] = 0
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("grow events" in v for v in violations))

        report = _fixture_report()
        report["stall_probe"]["first_grow_step"] = 99
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("first_grow_step" in v for v in violations))

    def test_gate_fails_each_numeric_threshold(self) -> None:
        report = _fixture_report()
        report["deterministic_stream"]["events"][0]["bpc_delta"] = 0.5
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("bpc_delta" in v for v in violations))

        report = _fixture_report()
        report["deterministic_stream"]["samples"][0]["max_bn2"] = 0.95
        report["metrics"]["max_bn2"] = 0.95
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("max_bn2" in v for v in violations))

        report = _fixture_report()
        report["runtime"]["ratio"] = 9.0
        report["runtime"]["autoscale_s"] = 9.0
        report["runtime"]["baseline_s"] = 1.0
        report["metrics"]["runtime_ratio"] = 9.0
        _, violations = gate.evaluate_report(report, _thresholds())
        self.assertTrue(any("max_runtime_ratio" in v for v in violations))

        report = _fixture_report()
        report["deterministic_stream"]["samples"][0]["params"] = 5
        report["metrics"]["params_min"] = 5
        _, violations = gate.evaluate_report(
            report, _thresholds(min_params=1000, max_params=200000))
        self.assertTrue(any("outside" in v for v in violations))

    def test_gate_rejects_online_provenance_without_probe(self) -> None:
        report = _fixture_report()
        report["provenance"]["parquet"] = "online"
        report["parquet_probe"]["status"] = "skipped"
        _, violations = gate.evaluate_report(report, _thresholds(expected_parquet="any"))
        self.assertTrue(any("online provenance" in v for v in violations))


class LiveOptionalTests(unittest.TestCase):
    def test_live_seeded_run(self) -> None:
        if os.environ.get("WUBU_AUTOSCALE_TEST_LIVE") != "1":
            self.skipTest("set WUBU_AUTOSCALE_TEST_LIVE=1 to run the live binary test")
        if not FAST_BIN.is_file() or not os.access(FAST_BIN, os.X_OK):
            self.skipTest("wubu_fast not built")
        with tempfile.TemporaryDirectory(prefix="wubu_autoscale_live_") as tmp:
            out = os.path.join(tmp, "report.json")
            proc = subprocess.run(
                [sys.executable, str(CONTROLLER), "--mode", "live",
                 "--parquet-mode", "offline", "--bin", str(FAST_BIN),
                 "--work-dir", os.path.join(tmp, "work"), "--out", out],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                check=False, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            report = gate.strict_load(out)
            checks, violations = gate.evaluate_report(
                report, _thresholds(expected_parquet="offline"))
            self.assertEqual(violations, [])
            self.assertGreaterEqual(report["metrics"]["grow_events"], 1)
            self.assertGreaterEqual(report["metrics"]["shrink_events"], 1)
            self.assertTrue(checks)


if __name__ == "__main__":
    unittest.main()
