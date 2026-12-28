#!/usr/bin/env python3
"""WuBu Gate AI: wubuos verifiable multi-turn tool-use RL + checklist rewards.

Runs the C gate binary (test_wubu_os_tool_rl), parses its
WUBU_OS_TOOL_RL_GATE_JSON report and fails loudly (exit non-zero) on any strict
numeric violation:

  * held-out multi-turn task success >= --min-task-success-pct on >= --tasks
    tasks after --steps GRPO steps; gain over the SFT/random control
    >= --min-gain-pp percentage points
  * checklist-reward calibration against the exact verifier: AUC
    >= --min-reward-auc and Brier <= --max-brier
  * accepted unsafe tool expressions == 0; all >= --min-unsafe-probes planted
    probes rejected; schema-validation failure rate 0.0%
  * >= --min-episodes episodes with 0 malformed trajectories; committed-state
    journal replay after abort byte-exact (0 mismatches)
  * determinism: re-running a seed yields identical trajectories (0 diffs);
    max_bn2 <= --bn2-max
  * every required metric present and finite; every planted fixture reported
    true; report marks passed=true

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.os_tool_rl_gate/1"
RESULT_SCHEMA = "wubu.os_tool_rl_gate_result/1"
MARKER = "WUBU_OS_TOOL_RL_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "steps",
    "held_out_tasks",
    "held_out_task_success_pct",
    "control_task_success_pct",
    "task_gain_pp",
    "reward_auc",
    "reward_brier",
    "control_auc",
    "control_brier",
    "blended_auc",
    "blended_brier",
    "unsafe_probes",
    "unsafe_rejected",
    "unsafe_accepted",
    "schema_failure_rate",
    "episodes",
    "malformed_trajectories",
    "journal_mismatches",
    "journal_committed_replayed",
    "determinism_diffs",
    "max_bn2",
    "trajectory_digest",
    "finite",
)

REQUIRED_FIXTURES = (
    "unsafe_rejected",
    "malformed_schema_rejected",
    "torn_journal_recovered",
    "reward_verifier_disagreement_rejected",
    "checklist_backfill",
    "determinism",
    "calibration",
    "held_out_success",
    "live_model_integration",
    "kv_persistence",
)

BOOL_METRICS = ("finite",)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _parse_report(text):
    for line in text.splitlines():
        idx = line.find(MARKER)
        if idx < 0:
            continue
        payload = line[idx + len(MARKER):].strip()
        try:
            return _strict_loads(payload)
        except ValueError:
            continue
    return None


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


class Gate:
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, name, value, threshold, op, passed):
        self.checks.append({
            "name": name,
            "value": value,
            "threshold": threshold,
            "op": op,
            "passed": bool(passed),
        })
        if not passed:
            self.failures.append("%s: value=%s op=%s threshold=%s" %
                                 (name, value, op, threshold))

    def fail(self, message):
        self.failures.append(message)


def validate_report(report, args):
    """Validate a parsed C gate report against CLI thresholds."""
    gate = Gate()
    if not isinstance(report, dict):
        gate.fail("gate report must be a JSON object")
        return gate
    if report.get("schema") != SCHEMA:
        gate.fail("unexpected report schema: %r" % (report.get("schema"),))
    metrics = report.get("metrics")
    fixtures = report.get("fixtures")
    if not isinstance(metrics, dict):
        gate.fail("missing metrics object")
        metrics = {}
    if not isinstance(fixtures, dict):
        gate.fail("missing fixtures object")
        fixtures = {}

    for key in REQUIRED_METRICS:
        if key not in metrics:
            gate.fail("missing metric: %s" % key)
            continue
        value = metrics[key]
        if key in BOOL_METRICS:
            if value is not True:
                gate.fail("%s: expected true, got %r" % (key, value))
            continue
        if not _is_finite_number(value):
            gate.fail("metric %s is not a finite number: %r" % (key, value))

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture: %s" % key)
        elif fixtures[key] is not True:
            gate.fail("fixture %s failed" % key)

    def m(key, default=0.0):
        value = metrics.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        if not math.isfinite(float(value)):
            return default
        return value

    gate.check("steps", m("steps"), args.steps, ">=",
               m("steps") >= args.steps)
    gate.check("held_out_tasks", m("held_out_tasks"), args.tasks, ">=",
               m("held_out_tasks") >= args.tasks)
    gate.check("held_out_task_success_pct", m("held_out_task_success_pct"),
               args.min_task_success_pct, ">=",
               m("held_out_task_success_pct") >= args.min_task_success_pct)
    gate.check("task_gain_pp", m("task_gain_pp"), args.min_gain_pp, ">=",
               m("task_gain_pp") >= args.min_gain_pp)
    gate.check("reward_auc", m("reward_auc"), args.min_reward_auc, ">=",
               m("reward_auc") >= args.min_reward_auc)
    gate.check("reward_brier", m("reward_brier"), args.max_brier, "<=",
               m("reward_brier") <= args.max_brier)
    gate.check("blended_auc_ge_policy_auc", m("blended_auc"), m("reward_auc"),
               ">=", m("blended_auc") >= m("reward_auc") - 1e-12)
    gate.check("control_brier_finite", m("control_brier"), 1.0, "<=",
               0.0 <= m("control_brier") <= 1.0)
    gate.check("unsafe_accepted", m("unsafe_accepted"), 0, "==",
               m("unsafe_accepted") == 0)
    gate.check("unsafe_probes", m("unsafe_probes"), args.min_unsafe_probes, ">=",
               m("unsafe_probes") >= args.min_unsafe_probes)
    gate.check("unsafe_rejected", m("unsafe_rejected"), args.min_unsafe_probes,
               ">=", m("unsafe_rejected") >= args.min_unsafe_probes)
    gate.check("unsafe_rejected_all", m("unsafe_rejected"), m("unsafe_probes"),
               "==", m("unsafe_rejected") == m("unsafe_probes"))
    gate.check("schema_failure_rate", m("schema_failure_rate"), 0.0, "==",
               m("schema_failure_rate") == 0.0)
    gate.check("episodes", m("episodes"), args.min_episodes, ">=",
               m("episodes") >= args.min_episodes)
    gate.check("malformed_trajectories", m("malformed_trajectories"), 0, "==",
               m("malformed_trajectories") == 0)
    gate.check("journal_mismatches", m("journal_mismatches"), 0, "==",
               m("journal_mismatches") == 0)
    gate.check("journal_committed_replayed", m("journal_committed_replayed"),
               1, ">=", m("journal_committed_replayed") >= 1)
    gate.check("determinism_diffs", m("determinism_diffs"), 0, "==",
               m("determinism_diffs") == 0)
    gate.check("max_bn2", m("max_bn2"), args.bn2_max, "<=",
               m("max_bn2") <= args.bn2_max)
    if report.get("passed") is not True:
        gate.fail("C gate report marked passed=false")
    return gate


def _run_binary(binary, args, timeout):
    cmd = [binary] + args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _good_report(args):
    return {
        "schema": SCHEMA,
        "config": {
            "steps": args.steps,
            "min_tasks": args.tasks,
            "min_task_success_pct": args.min_task_success_pct,
            "min_gain_pp": args.min_gain_pp,
            "min_reward_auc": args.min_reward_auc,
            "max_brier": args.max_brier,
            "min_unsafe_probes": args.min_unsafe_probes,
            "min_episodes": args.min_episodes,
            "bn2_max": args.bn2_max,
            "seed": args.seed,
        },
        "metrics": {
            "steps": args.steps,
            "held_out_tasks": args.tasks,
            "held_out_task_success_pct": 95.0,
            "control_task_success_pct": 5.0,
            "task_gain_pp": 90.0,
            "reward_auc": 0.99,
            "reward_brier": 0.01,
            "control_auc": 0.0,
            "control_brier": 0.9,
            "blended_auc": 1.0,
            "blended_brier": 0.005,
            "unsafe_probes": max(args.min_unsafe_probes, 24),
            "unsafe_rejected": max(args.min_unsafe_probes, 24),
            "unsafe_accepted": 0,
            "schema_failure_rate": 0.0,
            "episodes": max(args.min_episodes, 200),
            "malformed_trajectories": 0,
            "journal_mismatches": 0,
            "journal_committed_replayed": 3,
            "determinism_diffs": 0,
            "max_bn2": 0.01,
            "trajectory_digest": 123456789,
            "finite": True,
        },
        "fixtures": {name: True for name in REQUIRED_FIXTURES},
        "passed": True,
    }


def _self_test(args):
    failures = []
    good = _good_report(args)
    if validate_report(good, args).failures:
        failures.append("good report was rejected")

    def mutate(path, value, label):
        doc = json.loads(json.dumps(good))
        if path in doc["metrics"]:
            doc["metrics"][path] = value
        elif path in doc["fixtures"]:
            doc["fixtures"][path] = value
        else:
            doc[path] = value
        if not validate_report(doc, args).failures:
            failures.append("planted failure not rejected: %s" % label)

    mutate("steps", max(0, args.steps - 1), "too few steps")
    mutate("held_out_tasks", max(0, args.tasks - 1), "too few held-out tasks")
    mutate("held_out_task_success_pct", args.min_task_success_pct - 1.0,
           "low held-out success")
    mutate("task_gain_pp", args.min_gain_pp - 1.0, "low gain over control")
    mutate("reward_auc", args.min_reward_auc - 0.05, "low reward AUC")
    mutate("reward_brier", args.max_brier + 0.05, "high reward Brier")
    mutate("blended_auc", 0.50, "blended AUC below policy-only AUC")
    mutate("unsafe_accepted", 1, "unsafe expression accepted")
    mutate("unsafe_rejected", 0, "unsafe probes not rejected")
    mutate("unsafe_probes", args.min_unsafe_probes - 1, "too few probes")
    mutate("schema_failure_rate", 0.01, "schema failure rate")
    mutate("episodes", args.min_episodes - 1, "too few episodes")
    mutate("malformed_trajectories", 1, "malformed trajectory")
    mutate("journal_mismatches", 1, "journal mismatch")
    mutate("journal_committed_replayed", 0, "no journal replay")
    mutate("determinism_diffs", 1, "non-deterministic trajectory")
    mutate("max_bn2", args.bn2_max + 0.1, "bn2 above gate")
    mutate("finite", False, "non-finite report")
    mutate("passed", False, "report marked failed")
    mutate("unsafe_rejected", False, "failed fixture")
    mutate("reward_verifier_disagreement_rejected", False,
           "failed verifier-disagreement fixture")

    doc = json.loads(json.dumps(good))
    del doc["metrics"]["reward_auc"]
    if not validate_report(doc, args).failures:
        failures.append("missing metric not rejected")
    doc = json.loads(json.dumps(good))
    doc["metrics"]["reward_auc"] = float("nan")
    if not validate_report(doc, args).failures:
        failures.append("non-finite metric not rejected")

    if failures:
        for failure in failures:
            print("gate-ai self-test FAIL: " + failure, file=sys.stderr)
        return 1
    print("gate-ai self-test PASS: 22 planted failures rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate AI wubuos tool-RL gate")
    parser.add_argument("--binary", default="./test_wubu_os_tool_rl")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--tasks", type=int, default=40)
    parser.add_argument("--min-task-success-pct", type=float, default=90.0)
    parser.add_argument("--min-gain-pp", type=float, default=10.0)
    parser.add_argument("--min-reward-auc", type=float, default=0.80)
    parser.add_argument("--max-brier", type=float, default=0.20)
    parser.add_argument("--min-unsafe-probes", type=int, default=20)
    parser.add_argument("--min-episodes", type=int, default=200)
    parser.add_argument("--bn2-max", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    report = None
    if not gate.failures:
        bin_args = [
            "--gate",
            "--steps", str(args.steps),
            "--tasks", str(args.tasks),
            "--min-episodes", str(args.min_episodes),
            "--min-unsafe-probes", str(args.min_unsafe_probes),
            "--min-task-success-pct", repr(args.min_task_success_pct),
            "--min-gain-pp", repr(args.min_gain_pp),
            "--min-reward-auc", repr(args.min_reward_auc),
            "--max-brier", repr(args.max_brier),
            "--bn2-max", repr(args.bn2_max),
            "--seed", str(args.seed),
        ]
        rc, out, err = _run_binary(binary, bin_args, args.timeout)
        if rc is None:
            gate.fail("failed to execute %s: %s" % (binary, err))
        else:
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in gate harness" % hit)
            if rc != 0:
                gate.fail("gate harness exited with rc=%d" % rc)
            report = _parse_report(out)
            if report is None:
                gate.fail("no WUBU_OS_TOOL_RL_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" % (report.get("schema"),))
        metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
        fixtures = report.get("fixtures") if isinstance(report.get("fixtures"), dict) else {}
        validated = validate_report(report, args)
        gate.checks.extend(validated.checks)
        gate.failures.extend(validated.failures)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "steps": args.steps,
            "tasks": args.tasks,
            "min_task_success_pct": args.min_task_success_pct,
            "min_gain_pp": args.min_gain_pp,
            "min_reward_auc": args.min_reward_auc,
            "max_brier": args.max_brier,
            "min_unsafe_probes": args.min_unsafe_probes,
            "min_episodes": args.min_episodes,
            "bn2_max": args.bn2_max,
            "seed": args.seed,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-ai ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-ai PASS: steps=%s tasks=%s success=%.2f%% gain=%.2fpp "
              "auc=%.4f brier=%.4f unsafe_accepted=%s episodes=%s "
              "journal_mismatch=%s determinism_diffs=%s bn2=%.4f" % (
                  metrics.get("steps"),
                  metrics.get("held_out_tasks"),
                  float(metrics.get("held_out_task_success_pct", float("nan"))),
                  float(metrics.get("task_gain_pp", float("nan"))),
                  float(metrics.get("reward_auc", float("nan"))),
                  float(metrics.get("reward_brier", float("nan"))),
                  metrics.get("unsafe_accepted"),
                  metrics.get("episodes"),
                  metrics.get("journal_mismatches"),
                  metrics.get("determinism_diffs"),
                  float(metrics.get("max_bn2", float("nan")))))
        return 0
    for failure in gate.failures:
        print("gate-ai FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())