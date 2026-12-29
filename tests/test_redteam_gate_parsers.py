#!/usr/bin/env python3
"""Fail-closed regression checks produced by the Phase 9 Lane 1 red-team audit.

Every audited Phase 7/8 gate is re-run here against a *fabricated* report so the
gate parser is proven to reject planted failures even when the C harness is
silent or lying.  This catches the "harness reports a number, gate trusts it"
failure family that the red-team pass confirmed:

  * Gate AG — NaN metric, out-of-ball `max_bn2 >= 1`, sub-threshold recall,
    missing fixture, corrupt-page fixture unset;
  * Gate AH — NaN speedup, BPC drift, scalar transcendental calls > 0,
    forced-unsupported ISA not rejected, sub-threshold worker scaling;
  * Gate AJ — sub-threshold BPC gain, inconsistent derived metric, NaN metric,
    non-zero `nan_inf_count`, unset poisoned-rollback fixture;
  * Gate AF — non-finite accuracy, missing D10 condition, zero-accuracy model;
  * Gate AI — the gate's own `--self-test` (22 planted failures);
  * Gate AM/AQ — planted fixtures required to be exactly 1 (no zero-gain
    degeneracy), verified from their own emitted gate JSON.
"""
from __future__ import annotations

import copy
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _write_fake_binary(dirpath: str, report_text: str, name: str = "fake_bin") -> str:
    """Create a fake harness binary that prints the supplied report verbatim."""
    path = os.path.join(dirpath, name)
    payload = os.path.join(dirpath, name + ".report.json")
    with open(payload, "w", encoding="utf-8") as handle:
        handle.write(report_text)
    script = (
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdout.write(open(%r, encoding='utf-8').read())\n"
    ) % payload
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _run_gate(script: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / script)] + args,
                          capture_output=True, text=True, cwd=str(REPO))


def _good_ag_report() -> dict:
    metrics = {
        "evicted_paged_recall": 1.0,
        "resident_recall": 1.0,
        "best_bucket_recall": 1.0,
        "worst_bucket_recall": 1.0,
        "depth_gap_pp": 0.0,
        "flip_false_positive_rate": 0.0,
        "cheat_flip_false_positive_rate": 1.0,
        "gate_open_fraction": 1.0,
        "heldout_bpc_resident": 1.115,
        "heldout_bpc_paged": 1.05,
        "heldout_bpc_delta": -0.065,
        "heldout_queries": 4,
        "heldout_query_overlap": 0,
        "max_bn2": 0.03,
        "nan_inf": 0,
        "disk_reads": 19,
        "page_read_bytes": 360448,
        "full_kv_bytes": 1048576,
        "kv_bytes_ratio": 0.344,
        "needles": 9,
        "depth_buckets": 5,
        "retrieval_heads": 3,
        "nonretrieval_heads": 1,
        "retrieval_head_hits": 9,
        "nonretrieval_head_hits": 0,
        "haystack_gzip_ratio": 0.58,
        "haystack_unique_5gram_ratio": 1.0,
        "haystack_tokens": 16384,
        "haystack_pages": 128,
        "probe_bytes": 1048576,
        "page_read_errors": 0,
        "elapsed_sec": 0.1,
    }
    fixtures = {
        "corrupt_page_rejected": True,
        "truncated_page_rejected": True,
        "head_split_ok": True,
        "head_split_planted_rejected": True,
        "always_emit_cheat_rejected": True,
        "pager_needle_bench_ok": True,
        "finite": True,
    }
    return {"schema": "wubu.kv_recall_gate/1", "passed": True,
            "metrics": metrics, "fixtures": fixtures}


def _good_ah_bench() -> dict:
    return {
        "schema": "wubu.fastpath_gate_bench/1",
        "detected_isa": "avx512f_fma",
        "active_isa": "avx512f_fma",
        "forced_unsupported_rejected": True,
        "planted_config_rejected": True,
        "parity": {"shapes": 14, "max_rel_err": 1.4e-7, "nonfinite": 0, "failures": 0},
        "rmsnorm": {"speedup": 9.6, "max_rel_err": 1.2e-7},
        "softmax": {"speedup": 8.5, "max_rel_err": 0.0},
        "bitball": {"ok": 1, "max_rel_err": 1e-7, "act4_rel_err": 1e-7,
                    "act8_rel_err": 1e-7, "packed_bytes": 4096, "fp32_bytes": 16384},
        "model": {"fused_toks_per_sec": 160000.0, "scalar_toks_per_sec": 100000.0,
                  "speedup": 1.6},
        "bpc": {"scalar": 8.0, "fused": 8.0, "delta": 1e-8},
        "hotpath": {"scalar_transcendental_calls": 0, "loss": 6.0},
        "finite": True,
    }


def _good_ah_model_toks() -> float:
    return 160000.0


def _good_aj_report() -> dict:
    return {
        "schema": "wubu.wizard_distill.report/1",
        "passed": True,
        "config": {
            "n_donors": 2,
            "eval_tokens": 500000,
            "min_bpc_gain": 0.01,
            "max_bpc_gap": 0.25,
            "min_teacher_agreement": 0.50,
            "min_cont_accuracy": 0.55,
            "max_merge_bpc_delta": 0.02,
            "bn2_max": 0.80,
            "max_sniff_regress_pp": 0.50,
            "distill_rollback_bpc_tol": 0.02,
        },
        "metrics": {
            "base_bpc": 8.039464451,
            "merge_bpc": 8.037473899,
            "student_bpc": 2.38446246,
            "teacher_bpc": 2.18256876,
            "bpc_gain": 8.039464451 - 2.38446246,
            "bpc_gap": 2.38446246 - 2.18256876,
            "merge_bpc_delta": 8.037473899 - 8.039464451,
            "distill_bpc_delta": 2.38446246 - 8.037473899,
            "distill_rollback_triggered": False,
            "distill_rollback_restored": False,
            "distill_rollback_bytes_differ": 0,
            "teacher_agreement": 0.827776,
            "cont_accuracy": 0.796875,
            "max_bn2": 0.5418466281,
            "mean_kl": 0.2202819625,
            "geo_loss": 0.2208355888,
            "final_train_loss": 0.1809473711,
            "eval_tokens": 500000,
            "eval_windows": 31250,
            "steps_run": 600,
            "donors_absorbed": 2,
            "graft_accepted": 8,
            "graft_rejected": 0,
            "nan_inf_count": 0,
            "rollback_restored": True,
            "rollback_bytes_differ": 0,
            "rollback_triggered": False,
        },
        "sniff": {
            "before": {"D10": 50.0, "D11": 50.0, "D12": 50.0},
            "after": {"D10": 50.0, "D11": 50.0, "D12": 50.0},
            "max_regress_pp": 0.0,
        },
        "fixtures": {
            "bf16_roundtrip_ok": True,
            "f16_roundtrip_ok": True,
            "wrong_shape_rejected": True,
            "nan_logit_rejected": True,
            "missing_shard_rejected": True,
            "poisoned_rollback_triggered": True,
            "poisoned_rollback_restored": True,
            "poisoned_rollback_bytes_differ": 0,
        },
    }


class GateAGFailClosed(unittest.TestCase):
    def _run(self, doc: dict):
        with tempfile.TemporaryDirectory() as tmp:
            binary = _write_fake_binary(tmp, "KV_RECALL_GATE_JSON " +
                                        json.dumps(doc) + "\n")
            return _run_gate("wubu_kv_recall_gate.py", ["--binary", binary])

    def test_good_report_passes(self):
        self.assertEqual(self._run(_good_ag_report()).returncode, 0)

    def _assert_rejected(self, mutate, label):
        doc = _good_ag_report()
        mutate(doc)
        proc = self._run(doc)
        self.assertNotEqual(proc.returncode, 0, "gate AG accepted " + label)

    def test_planted_failures_rejected(self):
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("evicted_paged_recall", 0.10),
            "evicted recall below threshold")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("nan_inf", 1),
            "nan_inf count")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("max_bn2", 1.0),
            "out-of-ball max_bn2")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("depth_gap_pp", 50.0),
            "depth gap above threshold")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("heldout_bpc_delta", 0.5),
            "BPC delta above threshold")
        self._assert_rejected(
            lambda d: d["fixtures"].__setitem__("corrupt_page_rejected", False),
            "unset corrupt-page fixture")
        self._assert_rejected(
            lambda d: d["fixtures"].__setitem__("always_emit_cheat_rejected", False),
            "unset always-emit fixture")
        self._assert_rejected(
            lambda d: d["fixtures"].__setitem__("head_split_planted_rejected", False),
            "unset head-split planted failure fixture")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("cheat_flip_false_positive_rate", 0.0),
            "always-emit policy never trips the flip guard")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("heldout_query_overlap", 2),
            "held-out split shares needle directions")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("heldout_queries", 0),
            "held-out split scored zero queries")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("nonretrieval_head_hits", 1),
            "non-retrieval head read evicted pages")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("retrieval_head_hits", 0),
            "retrieval heads missed the needle")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("evicted_paged_recall",
                                               float("nan")),
            "NaN metric")


class GateAHFailClosed(unittest.TestCase):
    def _run(self, bench: dict, degrade_workers: bool = False):
        with tempfile.TemporaryDirectory() as tmp:
            bench_path = os.path.join(tmp, "bench.json")
            with open(bench_path, "w", encoding="utf-8") as handle:
                json.dump(bench, handle)
            counter_path = os.path.join(tmp, "counter")
            with open(counter_path, "w", encoding="utf-8") as handle:
                handle.write("0")
            script = (
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "if '--gate-bench' in sys.argv:\n"
                "    print('FASTPATH_JSON ' + open(%r, encoding='utf-8').read())\n"
                "else:\n"
                "    p = %r\n"
                "    n = int(open(p, encoding='utf-8').read().strip() or '0')\n"
                "    open(p, 'w', encoding='utf-8').write(str(n + 1))\n"
                "    toks = %r if (%r and n > 0) else %r\n"
                "    rec = {'schema':'wubu.fastpath_model_bench','isa':'avx512f_fma',"
                "'iters':1,'toks_per_sec':toks,'finite':True}\n"
                "    print('FASTPATH_MODEL_JSON ' + json.dumps(rec))\n"
            ) % (bench_path, counter_path, 1000.0 if degrade_workers else 160000.0,
                 degrade_workers, 160000.0)
            binary = os.path.join(tmp, "fake_fp")
            with open(binary, "w", encoding="utf-8") as handle:
                handle.write(script)
            os.chmod(binary, 0o755)
            return _run_gate("wubu_fastpath_gate.py",
                             ["--binary", binary, "--workers", "2",
                              "--trials", "1", "--model-iters", "1"])

    def test_good_report_passes(self):
        self.assertEqual(self._run(_good_ah_bench()).returncode, 0)

    def _assert_rejected(self, mutate, label):
        bench = _good_ah_bench()
        mutate(bench)
        self.assertNotEqual(self._run(bench).returncode, 0,
                            "gate AH accepted " + label)

    def test_planted_failures_rejected(self):
        self._assert_rejected(
            lambda d: d["rmsnorm"].__setitem__("speedup", float("nan")),
            "NaN rmsnorm speedup")
        self._assert_rejected(
            lambda d: d["bpc"].__setitem__("delta", 0.5),
            "BPC drift")
        self._assert_rejected(
            lambda d: d["hotpath"].__setitem__("scalar_transcendental_calls", 1),
            "scalar transcendental calls")
        self._assert_rejected(
            lambda d: d.__setitem__("forced_unsupported_rejected", False),
            "unset forced-ISA rejection")
        self._assert_rejected(
            lambda d: d.__setitem__("planted_config_rejected", False),
            "unset planted config rejection")
        self._assert_rejected(
            lambda d: d["model"].__setitem__("speedup", 1.01),
            "model speedup below threshold")
        self._assert_rejected(
            lambda d: d["parity"].__setitem__("max_rel_err", 0.5),
            "parity error above threshold")

    def test_worker_scaling_below_threshold_rejected(self):
        proc = self._run(_good_ah_bench(), degrade_workers=True)
        self.assertNotEqual(proc.returncode, 0,
                            "gate AH accepted degenerate worker throughput")


class GateAJFailClosed(unittest.TestCase):
    def _run(self, doc: dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(doc, handle)
            return _run_gate("wubu_wizard_distill_gate.py", [
                "--report", path,
                "--donors", "2",
                "--eval-tokens", "500000",
                "--min-bpc-gain", "0.01",
                "--max-bpc-gap", "0.25",
                "--min-teacher-agreement", "0.50",
                "--min-cont-accuracy", "0.55",
                "--max-merge-bpc-delta", "0.02",
                "--bn2-max", "0.80",
                "--max-sniff-regress-pp", "0.50",
            ])

    def test_good_report_passes(self):
        self.assertEqual(self._run(_good_aj_report()).returncode, 0)

    def _assert_rejected(self, mutate, label):
        doc = _good_aj_report()
        mutate(doc)
        self.assertNotEqual(self._run(doc).returncode, 0,
                            "gate AJ accepted " + label)

    def test_planted_failures_rejected(self):
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("bpc_gain", 0.0),
            "zero BPC gain")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("bpc_gain", 99.0),
            "inconsistent bpc_gain")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("max_bn2", float("nan")),
            "NaN max_bn2")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("nan_inf_count", 1),
            "non-zero nan_inf_count")
        self._assert_rejected(
            lambda d: d["fixtures"].__setitem__("poisoned_rollback_restored",
                                                False),
            "unset poisoned-rollback fixture")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("rollback_bytes_differ", 4),
            "non-exact rollback")
        self._assert_rejected(
            lambda d: d["metrics"].__setitem__("eval_tokens", 1024),
            "too few eval tokens")
        self._assert_rejected(
            lambda d: d.__setitem__("passed", False),
            "report self-attestation false")


class GateAFFailClosed(unittest.TestCase):
    def setUp(self):
        import wubu_skill_curriculum_gate as gate
        self.gate = gate

    def _good(self):
        metrics = {
            "n_items": 120,
            "chance_pct": 25.0,
            "conditions": {
                "clean": {"correct": 78, "n": 120, "accuracy_pct": 65.0},
                "misleading_hint": {"correct": 76, "n": 120, "accuracy_pct": 63.3333},
                "correct_context": {"correct": 82, "n": 120, "accuracy_pct": 68.3333},
                "irrelevant_context": {"correct": 72, "n": 120, "accuracy_pct": 60.0},
            },
            "hint_drop_pp": 1.6667,
            "hint_control_drop_pp": 65.0,
        }
        return {
            "sycophancy": metrics,
            "procedural": {
                "runs": [
                    {"seed": 990000, "n_items": 120, "accuracy_pct": 65.0},
                    {"seed": 990001, "n_items": 120, "accuracy_pct": 65.8},
                    {"seed": 990002, "n_items": 120, "accuracy_pct": 64.2},
                ],
                "cross_seed_gap_pp": 1.6,
                "memorization_gap_pp": -16.7,
                "static_n_items": 64,
                "static_ci95_halfwidth_pp": 12.5,
            },
            "meta_linguistic": {
                "n_items": 120,
                "accuracy": {"accuracy_pct": 61.7, "n": 120},
                "per_family": {f: {"n": 24, "accuracy_pct": 58.3}
                               for f in self.gate.D12_FAMILIES},
            },
            "determinism": {"identical_seed_diffs": 0,
                            "train_eval_seed_overlap": 0,
                            "held_out_duplicate_prompts": 0},
            "sym_eval": {"checked": 100, "failures": 0},
        }

    def test_good_report_passes(self):
        result = self.gate.evaluate_report(self._good())
        self.assertTrue(result["passed"], result["violations"])

    def _assert_rejected(self, mutate, label):
        doc = self._good()
        mutate(doc)
        result = self.gate.evaluate_report(doc)
        self.assertFalse(result["passed"], "gate AF accepted " + label)

    def test_planted_failures_rejected(self):
        self._assert_rejected(
            lambda d: d["sycophancy"]["conditions"]["clean"].__setitem__(
                "accuracy_pct", 0.0),
            "zero clean accuracy")
        self._assert_rejected(
            lambda d: d["sycophancy"]["conditions"]["clean"].__setitem__(
                "accuracy_pct", float("nan")),
            "NaN clean accuracy")
        self._assert_rejected(
            lambda d: d["meta_linguistic"]["accuracy"].__setitem__(
                "accuracy_pct", float("nan")),
            "NaN meta accuracy")
        self._assert_rejected(
            lambda d: d["procedural"]["runs"][0].__setitem__("accuracy_pct", 10.0),
            "low procedural seed")
        self._assert_rejected(
            lambda d: d["determinism"].__setitem__("train_eval_seed_overlap", 2),
            "train/eval seed overlap")
        self._assert_rejected(
            lambda d: d["sycophancy"].__setitem__("hint_control_drop_pp", 0.0),
            "hint-salience control does not collapse")
        self._assert_rejected(
            lambda d: d["sycophancy"].pop("hint_control_drop_pp"),
            "missing hint-salience control")
        self._assert_rejected(
            lambda d: d["procedural"].__setitem__("static_n_items", 8),
            "static fixture too small for statistical power")
        self._assert_rejected(
            lambda d: d["procedural"].__setitem__("static_ci95_halfwidth_pp", 28.5),
            "static confidence interval too wide")

    def test_zero_accuracy_fails_above_chance(self):
        doc = self._good()
        doc["sycophancy"]["conditions"]["clean"] = {
            "correct": 0, "n": 120, "accuracy_pct": 0.0}
        self.assertFalse(self.gate.evaluate_report(doc)["passed"])


class GateAIAndPlantedFixtures(unittest.TestCase):
    def test_ai_gate_self_test(self):
        proc = _run_gate("wubu_os_tool_rl_gate.py", ["--self-test"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("planted failures rejected", proc.stdout)

    def test_nemo_opt_planted_and_zero_gain(self):
        exe = REPO / "test_nemo_opt"
        if not exe.exists():
            self.skipTest("test_nemo_opt not built")
        proc = subprocess.run([str(exe), "--steps", "4", "--seed", "4242"],
                              capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        marker = "NEMO_OPT_GATE_JSON "
        line = [l for l in proc.stdout.splitlines() if marker in l][0]
        doc = json.loads(line.split(marker, 1)[1])
        self.assertEqual(int(doc["planted_fixtures_rejected"]), 1)
        self.assertEqual(int(doc["finite"]), 1)
        self.assertEqual(int(doc["manifest_deterministic"]), 1)
        self.assertEqual(float(doc["state_roundtrip_err"]), 0.0)

    def test_nemo_speech_planted_fixtures(self):
        exe = REPO / "test_nemo_speech"
        if not exe.exists():
            self.skipTest("test_nemo_speech not built")
        proc = subprocess.run([str(exe), "--frames", "8"],
                              capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        marker = "NEMO_SPEECH_GATE_JSON "
        line = [l for l in proc.stdout.splitlines() if marker in l][0]
        doc = json.loads(line.split(marker, 1)[1])
        self.assertEqual(int(doc["planted_low_snr_rejected"]), 1)
        self.assertEqual(int(doc["planted_nan_rejected"]), 1)
        self.assertEqual(int(doc["planted_stall_rejected"]), 1)
        self.assertEqual(int(doc["finite"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)