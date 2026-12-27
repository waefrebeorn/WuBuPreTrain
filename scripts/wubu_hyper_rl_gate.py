#!/usr/bin/env python3
"""WuBu Gate AA: sub-1B reasoning distillation + Riemannian GRPO/RLVR shaping.

Runs the C test binary (test_hyper_rl), parses its HYPER_RL_GATE_JSON report and
fails loudly (exit non-zero) on any strict numeric violation:

  * held-out pass@1 gain over flat-GRPO control >= --min-pass-gain-pp
  * max_bn2 <= --bn2-max at every step (no NaN / Inf)
  * max normalised group advantage std <= --max-adv-std; zero-variance collapse
    on a non-trivial task is rejected
  * reward-shaping wall-clock overhead <= --max-overhead-pct
  * >= --min-tasks verifiable tasks scored; zero non-verifiable rewards
  * worst-case-mode gain over mean-mode on the hardest quartile
    >= --min-worst-mode-gain-pp
  * planted fixture rejections (collapsed group, NaN state, out-of-ball state)

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.hyper_rl_gate/1"
MARKER = "HYPER_RL_GATE_JSON "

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
    "tasks_scored",
    "nonverifiable_rewards",
    "collapse_events",
    "max_bn2",
    "max_adv_std",
    "shaping_overhead_pct",
    "held_out_pass_gain_pp",
    "worst_mode_gain_pp",
    "finite",
)

REQUIRED_FIXTURES = (
    "collapsed_group_rejected",
    "nan_state_rejected",
    "out_of_ball_rejected",
    "nonverifiable_reward_rejected",
    "distill_tensor_consumed",
    "live_model_integration",
)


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


def _run_binary(binary, args, timeout):
    cmd = [binary] + args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate AA hyper RL gate")
    parser.add_argument("--binary", default="./test_hyper_rl")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--potential-scale", type=float, default=0.5)
    parser.add_argument("--worst-case-weight", type=float, default=3.0)
    parser.add_argument("--min-pass-gain-pp", type=float, default=3.0)
    parser.add_argument("--bn2-max", type=float, default=0.80)
    parser.add_argument("--max-adv-std", type=float, default=2.0)
    parser.add_argument("--max-overhead-pct", type=float, default=15.0)
    parser.add_argument("--min-tasks", type=int, default=24)
    parser.add_argument("--min-worst-mode-gain-pp", type=float, default=2.0)
    args = parser.parse_args(argv)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    report = None
    if not gate.failures:
        bin_args = [
            "--gate",
            "--steps", str(args.steps),
            "--seeds", str(args.seeds),
            "--group", str(args.group),
            "--seed", str(args.seed),
            "--curvature", repr(args.curvature),
            "--potential-scale", repr(args.potential_scale),
            "--worst-case-weight", repr(args.worst_case_weight),
            "--max-bn2", repr(args.bn2_max),
            "--max-adv-std", repr(args.max_adv_std),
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
                gate.fail("no HYPER_RL_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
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
        elif key != "finite" and isinstance(metrics[key], bool):
            gate.fail("metric %s must be numeric" % key)
        elif key != "finite" and not _is_finite_number(metrics[key]):
            gate.fail("non-finite metric: %s=%r" % (key, metrics[key]))

    if not gate.failures or all(k in metrics for k in REQUIRED_METRICS):
        def val(key):
            try:
                return float(metrics.get(key))
            except (TypeError, ValueError):
                return float("nan")

        gate.check("steps", metrics.get("steps"), args.steps, "==",
                   _is_finite_number(metrics.get("steps")) and
                   int(metrics.get("steps")) == args.steps)
        gate.check("tasks_scored", metrics.get("tasks_scored"), args.min_tasks, ">=",
                   _is_finite_number(metrics.get("tasks_scored")) and
                   val("tasks_scored") >= args.min_tasks)
        gate.check("nonverifiable_rewards", metrics.get("nonverifiable_rewards"),
                   0, "==", _is_finite_number(metrics.get("nonverifiable_rewards")) and
                   val("nonverifiable_rewards") == 0)
        gate.check("collapse_events", metrics.get("collapse_events"), 0, "==",
                   _is_finite_number(metrics.get("collapse_events")) and
                   val("collapse_events") == 0)
        gate.check("max_bn2", metrics.get("max_bn2"), args.bn2_max, "<=",
                   _is_finite_number(metrics.get("max_bn2")) and
                   val("max_bn2") <= args.bn2_max)
        gate.check("max_adv_std", metrics.get("max_adv_std"), args.max_adv_std, "<=",
                   _is_finite_number(metrics.get("max_adv_std")) and
                   val("max_adv_std") <= args.max_adv_std)
        gate.check("shaping_overhead_pct", metrics.get("shaping_overhead_pct"),
                   args.max_overhead_pct, "<=",
                   _is_finite_number(metrics.get("shaping_overhead_pct")) and
                   val("shaping_overhead_pct") <= args.max_overhead_pct)
        gate.check("held_out_pass_gain_pp", metrics.get("held_out_pass_gain_pp"),
                   args.min_pass_gain_pp, ">=",
                   _is_finite_number(metrics.get("held_out_pass_gain_pp")) and
                   val("held_out_pass_gain_pp") >= args.min_pass_gain_pp)
        gate.check("worst_mode_gain_pp", metrics.get("worst_mode_gain_pp"),
                   args.min_worst_mode_gain_pp, ">=",
                   _is_finite_number(metrics.get("worst_mode_gain_pp")) and
                   val("worst_mode_gain_pp") >= args.min_worst_mode_gain_pp)
        gate.check("finite", metrics.get("finite"), True, "==",
                   metrics.get("finite") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("planted fixture not rejected: %s=%r" % (key, fixtures.get(key)))
        else:
            gate.checks.append({
                "name": "fixture:" + key,
                "value": True,
                "threshold": True,
                "op": "==",
                "passed": True,
            })

    passed = not gate.failures
    result = {
        "schema": "wubu.hyper_rl_gate_result/1",
        "passed": passed,
        "config": {
            "steps": args.steps,
            "seeds": args.seeds,
            "group": args.group,
            "seed": args.seed,
            "curvature": args.curvature,
            "potential_scale": args.potential_scale,
            "worst_case_weight": args.worst_case_weight,
            "min_pass_gain_pp": args.min_pass_gain_pp,
            "bn2_max": args.bn2_max,
            "max_adv_std": args.max_adv_std,
            "max_overhead_pct": args.max_overhead_pct,
            "min_tasks": args.min_tasks,
            "min_worst_mode_gain_pp": args.min_worst_mode_gain_pp,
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
            print("gate-aa ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-aa PASS: held_out_gain=%.2fpp worst_mode_gain=%.2fpp "
              "max_bn2=%.4f max_adv_std=%.4f overhead=%.2f%% tasks=%s" % (
                  float(metrics.get("held_out_pass_gain_pp", float("nan"))),
                  float(metrics.get("worst_mode_gain_pp", float("nan"))),
                  float(metrics.get("max_bn2", float("nan"))),
                  float(metrics.get("max_adv_std", float("nan"))),
                  float(metrics.get("shaping_overhead_pct", float("nan"))),
                  metrics.get("tasks_scored")))
        return 0
    for failure in gate.failures:
        print("gate-aa FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
