#!/usr/bin/env python3
"""Regression checks for synthetic NIAH retrieval training + numeric gate."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = ROOT / "scripts" / "wubu_longctx_train.py"
GATE_SCRIPT = ROOT / "scripts" / "wubu_niah_gate.py"
DAEMON_SCRIPT = ROOT / "scripts" / "wubu_daemon.sh"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    train = load(TRAIN_SCRIPT, "wubu_longctx_train")
    gate = load(GATE_SCRIPT, "wubu_niah_gate")
    failures = []
    checks = [0]

    def check(name, condition, detail=""):
        checks[0] += 1
        if not condition:
            failures.append("%s: %s" % (name, detail))

    # --- Synthetic NIAH corpus generator ---------------------------------
    report = train._self_test()
    check("generator_self_test", report["passed"],
          json.dumps([c for c in report["checks"] if not c["ok"]]))

    blob_a, stats_a = train.generate(13, 6, 128, 2, 0.05, 0.95)
    blob_b, _stats_b = train.generate(13, 6, 128, 2, 0.05, 0.95)
    check("generator_deterministic", blob_a == blob_b)
    check("generator_example_count", blob_a.count("Question:") == 6,
          str(blob_a.count("Question:")))
    check("generator_example_exceeds_document",
          stats_a["max_example_bytes"] > 128,
          str(stats_a["max_example_bytes"]))
    # Every question must ask for a key that is planted in its own haystack.
    for chunk in blob_a.split("Question: ")[1:]:
        key = chunk.split("archive ", 1)[1].split("?", 1)[0]
        check("question_key_planted_%s" % key,
              ("The archive %s holds secret " % key) in blob_a)

    # Window guard: a corpus whose example is longer than the training window
    # must fail closed, because the needle and the query could never co-occur.
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "corpus.txt"
        bad = subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT), "--out", str(out),
             "--examples", "4", "--document-bytes", "512", "--needles", "3",
             "--window-bytes", "256"],
            capture_output=True, text=True, check=False)
        check("window_guard_fails_closed", bad.returncode != 0,
              "rc=%d" % bad.returncode)
        check("window_guard_wrote_nothing", not out.exists())
        good = subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT), "--out", str(out),
             "--examples", "4", "--document-bytes", "128", "--needles", "2",
             "--window-bytes", "512"],
            capture_output=True, text=True, check=False)
        check("window_guard_accepts_fitting_window",
              good.returncode == 0 and out.is_file(), good.stderr[-200:])

    # --- Strict numeric gate ---------------------------------------------
    chance_only = gate.evaluate(
        {"correct": 3, "n_queries": 12, "status": "CONFIRMED_WEAKNESS"},
        min_queries=12, min_accuracy_pct=50.0, alpha=0.05)
    check("gate_rejects_chance", not chance_only["passed"],
          json.dumps(chance_only))
    underpowered = gate.evaluate(
        {"correct": 4, "n_queries": 4, "status": "LIVE_ABOVE_CHANCE"},
        min_queries=12, min_accuracy_pct=50.0, alpha=0.05)
    check("gate_rejects_underpowered", not underpowered["passed"],
          json.dumps(underpowered))
    forged = gate.evaluate(
        {"correct": 3, "n_queries": 12, "p_value": 0.001,
         "status": "LIVE_ABOVE_CHANCE"},
        min_queries=12, min_accuracy_pct=50.0, alpha=0.05)
    check("gate_rejects_forged_p", not forged["passed"], json.dumps(forged))
    strong = gate.evaluate(
        {"correct": 9, "n_queries": 12, "p_value": 0.00039166,
         "status": "LIVE_ABOVE_CHANCE"},
        min_queries=12, min_accuracy_pct=50.0, alpha=0.05)
    check("gate_accepts_strong_result", strong["passed"], json.dumps(strong))
    # Measured live baseline (5/16, p=0.3698, contexts 512-4096, 4 needles):
    # the confirmed weakness must stay a failing gate until a real trained
    # checkpoint clears chance.
    measured_baseline = gate.evaluate(
        {"correct": 5, "n_queries": 16, "p_value": 0.36981382,
         "status": "CONFIRMED_WEAKNESS"},
        min_queries=12, min_accuracy_pct=50.0, alpha=0.05)
    check("gate_rejects_measured_baseline", not measured_baseline["passed"],
          json.dumps(measured_baseline))

    # --- Daemon wiring ----------------------------------------------------
    daemon_text = DAEMON_SCRIPT.read_text(encoding="utf-8")
    check("daemon_has_longctx_stage",
          "run_longctx_retrieval_training" in daemon_text
          and "wubu_longctx_train.py" in daemon_text)
    check("daemon_keeps_dory_and_rl_stages",
          "run_dory_mother_seed_graft" in daemon_text
          and "run_periodic_rl_curriculum" in daemon_text)
    read_cfg_fn = daemon_text[daemon_text.index("read_cfg() {"):
                               daemon_text.index("\nPYEOF\n}", daemon_text.index("read_cfg() {")) + len("\nPYEOF\n}")]
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = Path(tmpdir) / "loop_config.json"
        cfg.write_text(json.dumps({"longctx_every_cycles": 3}), encoding="utf-8")
        script = 'CFG_JSON=%s\n%s\nread_cfg 1\n' % (cfg, read_cfg_fn)
        proc = subprocess.run(["bash", "-c", script],
                              capture_output=True, text=True, check=False)
        fields = proc.stdout.strip().split("|")
        check("daemon_cfg_field_count", len(fields) == 50,
              "fields=%d stderr=%s" % (len(fields), proc.stderr[-200:]))
        if len(fields) == 50:
            check("daemon_cfg_rl_every_default", fields[20] == "5", fields[20])
            check("daemon_cfg_longctx_every", fields[41] == "3", fields[41])
            check("daemon_cfg_longctx_defaults",
                  fields[42:50] == ["200", "200", "24", "128", "2",
                                    "0.001", "4", "512"],
                  ",".join(fields[42:50]))

    # Optional live numeric regression: set WUBU_LONGCTX_MEASURE_CKPT to a
    # checkpoint that has gone through long-context retrieval training.
    live_ckpt = os.environ.get("WUBU_LONGCTX_MEASURE_CKPT", "")
    if live_ckpt and Path(live_ckpt).is_file():
        sys.path.insert(0, str(ROOT / "scripts"))
        runner = load(ROOT / "scripts" / "wubu_longctx_1m_live.py",
                      "wubu_longctx_1m_live")
        result = runner.run_checkpoint_niah_ruler(
            ROOT / "wubu_fast", Path(live_ckpt), [512, 1024, 2048], 4,
            20261227, 1800.0)
        verdict = gate.evaluate(
            {"correct": result["correct"], "n_queries": result["n_queries"],
             "status": result["status"]},
            min_queries=12, min_accuracy_pct=50.0, alpha=0.05)
        check("live_niah_clears_chance", verdict["passed"],
              json.dumps(result)[:400])

    if failures:
        for failure in failures:
            print("FAIL: %s" % failure, file=sys.stderr)
        return 1
    print("test_longctx_train: %d checks passed" % checks[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
