#!/usr/bin/env python3
"""WuBu Gate AT: live verifiable RL post-training frontier.

Runs the C test binary (test_live_rl) in --gate mode, parses its
LIVE_RL_GATE_JSON report and fails loudly on any violation:

  * disjoint train / held-out suites across math, code and OS-shell domains
  * exact verifier accepts exact answers and rejects wrong / malformed / unsafe
  * the OS-shell domain executes through the WuBuOS syscall kernel
  * live GRPO training changes parameters while staying inside the ball-norm
    and KL stability bounds (finite everywhere)
  * checkpoint rollback guard restores the best snapshot on regression
  * instability (KL bound breach) rolls the model back to the best snapshot

Every threshold is a CLI flag; none is hardcoded in the check body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.live_rl_gate/1"
MARKER = "LIVE_RL_GATE_JSON "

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
    "group_size",
    "rollouts",
    "heldout_tasks",
    "max_bn2",
    "max_kl",
    "mean_kl",
    "rollbacks",
    "heldout_overall_before",
    "heldout_overall_after",
    "params_changed",
    "finite",
)

REQUIRED_FIXTURES = (
    "suite_disjoint",
    "verifier_exact",
    "verifier_reject",
    "os_kernel",
    "heldout_eval",
    "live_train",
    "rollback_guard",
    "instability_rollback",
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate AT live RL gate")
    parser.add_argument("--binary", default="./test_live_rl")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--train-tasks", type=int, default=2)
    parser.add_argument("--heldout-tasks", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-bn2", type=float, default=1.0)
    parser.add_argument("--max-kl", type=float, default=1.0)
    args = parser.parse_args(argv)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    report = None
    if not gate.failures:
        bin_args = [
            "--gate",
            "--train-tasks", str(args.train_tasks),
            "--heldout-tasks", str(args.heldout_tasks),
            "--steps", str(args.steps),
            "--seed", str(args.seed),
        ]
        try:
            proc = subprocess.run([binary] + bin_args, capture_output=True,
                                  text=True, timeout=args.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            gate.fail("failed to execute %s: %s" % (binary, exc))
        else:
            hit = _sanitizer_hit(proc.stdout + "\n" + proc.stderr)
            if hit:
                gate.fail("sanitizer finding (%s) in gate harness" % hit)
            if proc.returncode != 0:
                gate.fail("gate harness exited with rc=%d" % proc.returncode)
            report = _parse_report(proc.stdout)
            if report is None:
                gate.fail("no LIVE_RL_GATE_JSON report emitted")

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
        elif key != "finite" and key != "params_changed" and isinstance(metrics[key], bool):
            gate.fail("metric %s must be numeric" % key)
        elif key not in ("finite", "params_changed") and not _is_finite_number(metrics[key]):
            gate.fail("non-finite metric: %s=%r" % (key, metrics[key]))

    if not gate.failures or all(k in metrics for k in REQUIRED_METRICS):
        def val(key):
            try:
                return float(metrics.get(key))
            except (TypeError, ValueError):
                return float("nan")

        gate.check("steps", metrics.get("steps"), args.steps, ">=",
                   _is_finite_number(metrics.get("steps")) and
                   int(metrics.get("steps")) <= args.steps and
                   int(metrics.get("steps")) >= 1)
        gate.check("rollouts", metrics.get("rollouts"), 1, ">=",
                   _is_finite_number(metrics.get("rollouts")) and
                   val("rollouts") >= 1)
        gate.check("heldout_tasks", metrics.get("heldout_tasks"),
                   args.heldout_tasks * 3, ">=",
                   _is_finite_number(metrics.get("heldout_tasks")) and
                   val("heldout_tasks") >= args.heldout_tasks * 3)
        gate.check("max_bn2", metrics.get("max_bn2"), args.max_bn2, "<=",
                   _is_finite_number(metrics.get("max_bn2")) and
                   val("max_bn2") <= args.max_bn2)
        gate.check("mean_kl", metrics.get("mean_kl"), args.max_kl, "<=",
                   _is_finite_number(metrics.get("mean_kl")) and
                   val("mean_kl") <= args.max_kl)
        gate.check("params_changed", metrics.get("params_changed"), 1, ">=",
                   _is_finite_number(metrics.get("params_changed")) and
                   val("params_changed") >= 1)
        gate.check("finite", metrics.get("finite"), True, "==",
                   metrics.get("finite") is True)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("fixture failed: %s=%r" % (key, fixtures.get(key)))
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
        "schema": "wubu.live_rl_gate_result/1",
        "passed": passed,
        "config": {
            "train_tasks": args.train_tasks,
            "heldout_tasks": args.heldout_tasks,
            "steps": args.steps,
            "seed": args.seed,
            "max_bn2": args.max_bn2,
            "max_kl": args.max_kl,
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
            print("gate-as ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-as PASS: steps=%s rollouts=%s heldout %s->%s max_bn2=%.4f "
              "mean_kl=%.4f rollbacks=%s fixtures=8/8" % (
                  metrics.get("steps"), metrics.get("rollouts"),
                  metrics.get("heldout_overall_before"),
                  metrics.get("heldout_overall_after"),
                  float(metrics.get("max_bn2", float("nan"))),
                  float(metrics.get("mean_kl", float("nan"))),
                  metrics.get("rollbacks")))
        return 0
    for failure in gate.failures:
        print("gate-as FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
