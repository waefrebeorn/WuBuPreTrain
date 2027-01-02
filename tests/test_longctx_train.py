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
    # Every question must ask for a key planted in its OWN haystack document,
    # and removing that needle from its own document must break the guard.
    import random as _random
    rng = _random.Random(4242)
    for index in range(4):
        built = train.build_example(rng, 128, 3, n_questions=2)
        document = built["document"]
        for target in built["targets"]:
            needle = "The archive %s holds secret %s." % (
                target["key"], target["value"])
            check("question_key_in_own_haystack_%d_%s" % (index, target["key"]),
                  needle in document, target["key"])
        target = built["targets"][0]
        needle = "The archive %s holds secret %s." % (
            target["key"], target["value"])
        mutated = document.replace(needle, "")
        check("own_haystack_guard_detects_removal_%d" % index,
              needle not in mutated
              and ("The archive %s holds secret " % target["key"]) not in mutated,
              target["key"])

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

    # --- Strict numeric gate CLI (main/--report/--out/exit codes) --------
    with tempfile.TemporaryDirectory() as tmpdir:
        report_pass = Path(tmpdir) / "pass.json"
        report_fail = Path(tmpdir) / "fail.json"
        report_pass.write_text(json.dumps({
            "checkpoint_niah_ruler": {
                "correct": 9, "n_queries": 12, "p_value": 0.00039166,
                "status": "LIVE_ABOVE_CHANCE"}}), encoding="utf-8")
        report_fail.write_text(json.dumps({
            "checkpoint_niah_ruler": {
                "correct": 5, "n_queries": 16, "p_value": 0.36981382,
                "status": "CONFIRMED_WEAKNESS"}}), encoding="utf-8")
        out_pass = Path(tmpdir) / "gate_pass.json"
        out_fail = Path(tmpdir) / "gate_fail.json"
        cli_pass = subprocess.run(
            [sys.executable, str(GATE_SCRIPT), "--report", str(report_pass),
             "--out", str(out_pass)],
            capture_output=True, text=True, check=False)
        check("gate_cli_accepts_above_chance", cli_pass.returncode == 0,
              "rc=%d %s" % (cli_pass.returncode, cli_pass.stderr[-200:]))
        check("gate_cli_writes_out_file",
              out_pass.is_file()
              and json.loads(out_pass.read_text(encoding="utf-8"))["passed"] is True)
        cli_fail = subprocess.run(
            [sys.executable, str(GATE_SCRIPT), "--report", str(report_fail),
             "--out", str(out_fail)],
            capture_output=True, text=True, check=False)
        check("gate_cli_rejects_measured_baseline", cli_fail.returncode == 1,
              "rc=%d" % cli_fail.returncode)
        check("gate_cli_fail_report_not_passed",
              out_fail.is_file()
              and json.loads(out_fail.read_text(encoding="utf-8"))["passed"] is False)
        cli_missing = subprocess.run(
            [sys.executable, str(GATE_SCRIPT),
             "--report", str(Path(tmpdir) / "missing.json")],
            capture_output=True, text=True, check=False)
        check("gate_cli_missing_report_rc2", cli_missing.returncode == 2,
              "rc=%d" % cli_missing.returncode)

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
        check("daemon_cfg_field_count", len(fields) == 51,
              "fields=%d stderr=%s" % (len(fields), proc.stderr[-200:]))
        if len(fields) == 51:
            check("daemon_cfg_rl_every_default", fields[20] == "5", fields[20])
            check("daemon_cfg_longctx_every", fields[41] == "3", fields[41])
            # Measured protocol: 1000 steps, 600 examples, doc 64, 2 needles,
            # 2 questions, window 384.
            check("daemon_cfg_longctx_defaults",
                  fields[42:51] == ["1000", "600", "24", "64", "2",
                                    "2", "0.001", "4", "384"],
                  ",".join(fields[42:51]))

    # --- Daemon run_longctx_retrieval_training wiring (argv order + gate) --
    def bash_fn(name):
        start = daemon_text.index("%s() {" % name)
        end = daemon_text.index("\n}\n", start) + len("\n}\n")
        return daemon_text[start:end]

    snippet = "\n".join([bash_fn("longctx_eval_bpc"),
                          bash_fn("longctx_niah_probe"),
                          bash_fn("run_longctx_retrieval_training")])
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        harness = tmp / "harness.sh"
        harness.write_text(
            "set -uo pipefail\n"
            "REPO_DIR=\"%s/repo\"\n"
            "CKPT=\"$REPO_DIR/checkpoints/wubu.wubu\"\n"
            "LOG_MD=\"$REPO_DIR/checkpoints/training_log.md\"\n"
            "DAEMON_LOG=\"$REPO_DIR/checkpoints/daemon.log\"\n"
            "WORKERS=1\n"
            "export ARGV_LOG=\"%s/argv.log\"\n"
            "PYGEN_LOG=\"%s/pygen.log\"\n"
            "mkdir -p \"$REPO_DIR/scripts\" \"$REPO_DIR/checkpoints\"\n"
            "touch \"$REPO_DIR/scripts/wubu_longctx_train.py\" "
            "\"$REPO_DIR/scripts/wubu_ckpt_tool.py\"\n"
            ": > \"$CKPT\"\n"
            ": > \"$LOG_MD\"\n"
            ": > \"$DAEMON_LOG\"\n"
            "cat > \"$REPO_DIR/wubu_fast\" <<'FAKEFAST'\n"
            "#!/usr/bin/env bash\n"
            "printf '%%s\\n' \"$*\" >> \"$ARGV_LOG\"\n"
            "save=\"\"; prev=\"\"\n"
            "for arg in \"$@\"; do\n"
            "  if [ \"$prev\" = \"--save\" ]; then save=\"$arg\"; fi\n"
            "  prev=\"$arg\"\n"
            "done\n"
            "if [ \"${1:-}\" = \"--eval\" ]; then\n"
            "  case \"$2\" in\n"
            "    *.longctx.tmp) echo \"OVERALL val tokens=64 BPC=$FAKE_AFTER_BPC\" ;;\n"
            "    *) echo \"OVERALL val tokens=64 BPC=$FAKE_BEFORE_BPC\" ;;\n"
            "  esac\n"
            "  exit 0\n"
            "fi\n"
            "if [ -n \"$save\" ]; then printf 'candidate' > \"$save\"; fi\n"
            "exit 0\n"
            "FAKEFAST\n"
            "chmod +x \"$REPO_DIR/wubu_fast\"\n"
            "python3() {\n"
            "  case \"${1:-}\" in\n"
            "    *wubu_longctx_train.py)\n"
            "      printf '%%s\\n' \"$*\" >> \"$PYGEN_LOG\"; return 0 ;;\n"
            "    *wubu_ckpt_tool.py) return 0 ;;\n"
            "  esac\n"
            "  case \"${3:-}\" in\n"
            "    *.longctx.tmp) echo \"$FAKE_AFTER_NIAH\" ;;\n"
            "    *) echo \"$FAKE_BEFORE_NIAH\" ;;\n"
            "  esac\n"
            "  return 0\n"
            "}\n"
            "%s\n"
            "run_longctx_retrieval_training 7 1000 600 24 64 2 0.001 4 384 2\n"
            "echo \"rc=$?\"\n" % (tmp, tmp, tmp, snippet),
            encoding="utf-8")

        # Reject: candidate improves BPC but accuracy ties (5/16 -> 5/16).
        res = subprocess.run(
            ["bash", str(harness)], capture_output=True, text=True,
            check=False,
            env={**os.environ, "FAKE_BEFORE_BPC": "1.20", "FAKE_AFTER_BPC": "1.10",
                 "FAKE_BEFORE_NIAH": "5/16", "FAKE_AFTER_NIAH": "5/16"})
        ckpt_path = tmp / "repo" / "checkpoints" / "wubu.wubu"
        check("daemon_call_exit_zero", "rc=0" in res.stdout, res.stdout[-200:])
        pygen = (tmp / "pygen.log").read_text(encoding="utf-8")
        args = pygen.split()
        def argval(flag):
            return args[args.index(flag) + 1] if flag in args else None
        # -o positions: --out, --val-out, --examples, --val-examples,
        # --document-bytes, --needles, --questions, --seed, --window-bytes
        check("daemon_wiring_examples", argval("--examples") == "600", pygen)
        check("daemon_wiring_val_examples", argval("--val-examples") == "24", pygen)
        check("daemon_wiring_doc", argval("--document-bytes") == "64", pygen)
        check("daemon_wiring_needles", argval("--needles") == "2", pygen)
        check("daemon_wiring_questions", argval("--questions") == "2", pygen)
        check("daemon_wiring_window", argval("--window-bytes") == "384", pygen)
        check("daemon_wiring_seed", argval("--seed") == str(20261229 + 7), pygen)
        argv = (tmp / "argv.log").read_text(encoding="utf-8")
        check("daemon_no_ungated_overwrite",
              ckpt_path.read_text(encoding="utf-8") == "",
              "rejected candidate replaced the checkpoint: %r"
              % ckpt_path.read_text(encoding="utf-8"))
        check("daemon_logs_rejection",
              "longctx_rejected" in (tmp / "repo" / "checkpoints"
                                     / "training_log.md").read_text(encoding="utf-8"))
        check("daemon_train_uses_questions_corpus",
              "--train" in argv and "--ctx-len 384" in argv, argv[-200:])

        # Promote: strictly better BPC and strictly better NIAH accuracy.
        (tmp / "pygen.log").write_text("", encoding="utf-8")
        (tmp / "argv.log").write_text("", encoding="utf-8")
        res = subprocess.run(
            ["bash", str(harness)], capture_output=True, text=True,
            check=False,
            env={**os.environ, "FAKE_BEFORE_BPC": "1.20", "FAKE_AFTER_BPC": "1.10",
                 "FAKE_BEFORE_NIAH": "5/16", "FAKE_AFTER_NIAH": "7/16"})
        check("daemon_promotes_real_win",
              ckpt_path.read_text(encoding="utf-8") == "candidate",
              "checkpoint not promoted: %r"
              % ckpt_path.read_text(encoding="utf-8"))

        # Invalid config (doc > window) must fail loudly, not silently.
        (tmp / "repo" / "checkpoints" / "training_log.md").write_text(
            "", encoding="utf-8")
        res = subprocess.run(
            ["bash", "-c", "set -uo pipefail; REPO_DIR=%s/repo; "
             "CKPT=$REPO_DIR/checkpoints/wubu.wubu; "
             "LOG_MD=$REPO_DIR/checkpoints/training_log.md; "
             "DAEMON_LOG=$REPO_DIR/checkpoints/daemon.log; WORKERS=1; "
             "%s\nrun_longctx_retrieval_training 7 1000 600 24 512 2 "
             "0.001 4 64 2\necho rc=$?" % (tmp, snippet)],
            capture_output=True, text=True, check=False)
        check("daemon_invalid_doc_window_fails_loudly",
              "rc=1" in res.stdout
              and "longctx_invalid_config" in (tmp / "repo" / "checkpoints"
                                               / "training_log.md").read_text(
                                                   encoding="utf-8"),
              res.stdout[-200:])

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
