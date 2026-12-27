#!/usr/bin/env python3
"""Fail-closed Gate AC for live bidirectional Parquet autoscaling.

Consumes the JSON report emitted by ``scripts/wubu_parquet_autoscale.py`` and
fails loudly on:

  * missing or non-finite metrics anywhere in the report
  * fewer than ``min_grows`` grow events or ``min_shrinks`` shrink events
  * a seeded stall probe that does not trigger the first grow within
    ``stall_trigger_steps``
  * post-event held-out BPC degradation above ``max_bpc_delta``
  * ``max_bn2`` above ``bn2_max`` at any telemetry sample
  * an autoscaled runtime ratio above ``max_runtime_ratio``
  * parameter counts outside ``[min_params, max_params]`` (0 = no bound)
  * a malformed/out-of-range config that is *not* rejected with a non-zero
    exit code (the reject fixture is executed live unless disabled)

Standard library only.  Every threshold is a CLI flag / environment value.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPORT_SCHEMA = "wubu.parquet.autoscale/1"
GATE_SCHEMA = "wubu.autoscale.gate/1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTROLLER = str(REPO_ROOT / "scripts" / "wubu_parquet_autoscale.py")
DEFAULT_BIN = str(REPO_ROOT / "wubu_fast")

SAMPLE_FIELDS = ("step", "bpc", "bpc_slope", "eff_rank_fraction", "max_bn2", "params")
EVENT_FIELDS = ("step", "params_before", "params_after", "bpc_before", "bpc_after", "bpc_delta")
METRIC_FIELDS = ("grow_events", "shrink_events", "first_grow_step", "max_bn2",
                 "params_min", "params_max", "max_post_event_bpc_delta",
                 "runtime_ratio", "rollbacks")


def _env_float(name, default):
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else float(raw)


def _env_int(name, default):
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else int(raw)


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def strict_load(path):
    def reject_constant(token):
        raise ValueError("non-finite JSON constant: " + token)

    with open(path, "r", encoding="utf-8") as handle:
        return json.loads(handle.read(), parse_constant=reject_constant)


def find_non_finite(node, trail="report"):
    """Return every path whose numeric value is non-finite or wrongly typed."""
    bad = []
    if isinstance(node, bool) or node is None or isinstance(node, str):
        return bad
    if isinstance(node, (int, float)):
        if not math.isfinite(float(node)):
            bad.append(trail)
        return bad
    if isinstance(node, dict):
        for key, value in node.items():
            bad.extend(find_non_finite(value, "%s.%s" % (trail, key)))
        return bad
    if isinstance(node, list):
        for index, value in enumerate(node):
            bad.extend(find_non_finite(value, "%s[%d]" % (trail, index)))
        return bad
    bad.append(trail)
    return bad


def _check_bounds(value, lo, hi):
    if lo is not None and lo > 0 and value < lo:
        return False
    if hi is not None and hi > 0 and value > hi:
        return False
    return True


def _validate_events(events, kind, thresholds, violations, checks):
    expected = "grow" if kind == "grow" else "shrink"
    count = 0
    for index, event in enumerate(events):
        prefix = "%s[%d]" % (kind, index)
        if not isinstance(event, dict):
            violations.append("%s is not an object" % prefix)
            continue
        if event.get("type") not in ("grow", "shrink"):
            violations.append("%s.type=%r is not grow|shrink" % (prefix, event.get("type")))
            continue
        if event.get("type") != expected:
            continue
        count += 1
        for field in EVENT_FIELDS:
            if field not in event:
                violations.append("%s missing %s" % (prefix, field))
            elif not _finite(event[field]):
                violations.append("%s.%s is missing or non-finite" % (prefix, field))
        if not all(_finite(event.get(f)) for f in EVENT_FIELDS):
            continue
        checks.append(prefix)
        for field in ("params_before", "params_after"):
            if not _check_bounds(float(event[field]), thresholds["min_params"],
                                 thresholds["max_params"]):
                violations.append("%s.%s=%s outside [%s, %s]" % (
                    prefix, field, event[field], thresholds["min_params"],
                    thresholds["max_params"]))
        if float(event["bpc_delta"]) > float(thresholds["max_bpc_delta"]):
            violations.append("%s.bpc_delta=%.6f > max_bpc_delta %.6f" % (
                prefix, float(event["bpc_delta"]), thresholds["max_bpc_delta"]))
    return count


def evaluate_report(report, thresholds):
    """Validate a controller report. Returns (checks, violations)."""
    checks = []
    violations = []
    if not isinstance(report, dict):
        return checks, ["report is not a JSON object"]
    if report.get("schema") != REPORT_SCHEMA:
        violations.append("bad report schema: %r" % report.get("schema"))
    for key in ("mode", "provenance", "config", "deterministic_stream",
                "stall_probe", "runtime", "parquet_probe", "metrics"):
        if key not in report:
            violations.append("missing report field %s" % key)
    if violations:
        return checks, violations

    bad = find_non_finite(report)
    if bad:
        violations.extend("non-finite/malformed numeric at " + path for path in bad[:16])
        return checks, violations

    provenance = report.get("provenance") or {}
    if provenance.get("parquet") not in ("online", "offline"):
        violations.append("provenance.parquet must be online|offline")
    if thresholds["expected_parquet"] == "offline" and provenance.get("parquet") != "offline":
        violations.append("runner is offline but report claims parquet=%r"
                          % provenance.get("parquet"))
    probe = report.get("parquet_probe") or {}
    if provenance.get("parquet") == "online":
        if probe.get("status") != "online" or probe.get("rc") != 0 or int(probe.get("bytes") or 0) <= 0:
            violations.append("online provenance lacks a successful Parquet stream probe")
    checks.append("provenance")

    stream = report.get("deterministic_stream") or {}
    samples = stream.get("samples")
    events = stream.get("events")
    if not isinstance(samples, list) or not samples:
        violations.append("deterministic_stream.samples is missing or empty")
        samples = []
    if not isinstance(events, list):
        violations.append("deterministic_stream.events is missing")
        events = []

    observed_max_bn2 = None
    observed_params_lo = None
    observed_params_hi = None
    for index, sample in enumerate(samples):
        prefix = "samples[%d]" % index
        if not isinstance(sample, dict):
            violations.append("%s is not an object" % prefix)
            continue
        for field in SAMPLE_FIELDS:
            if field not in sample:
                violations.append("%s missing %s" % (prefix, field))
            elif not _finite(sample[field]):
                violations.append("%s.%s is missing or non-finite" % (prefix, field))
        if not all(_finite(sample.get(f)) for f in SAMPLE_FIELDS):
            continue
        bn2 = float(sample["max_bn2"])
        params = int(sample["params"])
        observed_max_bn2 = bn2 if observed_max_bn2 is None else max(observed_max_bn2, bn2)
        observed_params_lo = params if observed_params_lo is None else min(observed_params_lo, params)
        observed_params_hi = params if observed_params_hi is None else max(observed_params_hi, params)
        if bn2 > float(thresholds["bn2_max"]):
            violations.append("%s.max_bn2=%.6f > bn2_max %.6f" % (prefix, bn2, thresholds["bn2_max"]))
        if params <= 0:
            violations.append("%s.params=%d is not positive" % (prefix, params))
        if not _check_bounds(float(params), thresholds["min_params"], thresholds["max_params"]):
            violations.append("%s.params=%d outside [%s, %s]" % (
                prefix, params, thresholds["min_params"], thresholds["max_params"]))
    if samples:
        checks.append("samples")

    grow_count = _validate_events(events, "grow", thresholds, violations, checks)
    shrink_count = _validate_events(events, "shrink", thresholds, violations, checks)
    if grow_count < int(thresholds["min_grows"]):
        violations.append("grow events %d < min_grows %d" % (grow_count, thresholds["min_grows"]))
    if shrink_count < int(thresholds["min_shrinks"]):
        violations.append("shrink events %d < min_shrinks %d" % (shrink_count, thresholds["min_shrinks"]))

    stall = report.get("stall_probe") or {}
    first_grow_step = stall.get("first_grow_step")
    if stall.get("triggered") is not True:
        violations.append("stall probe did not trigger")
    if not _finite(first_grow_step):
        violations.append("stall probe first_grow_step missing/non-finite")
    elif float(first_grow_step) > float(thresholds["stall_trigger_steps"]):
        violations.append("stall probe first_grow_step=%s > %s" % (
            first_grow_step, thresholds["stall_trigger_steps"]))
    else:
        checks.append("stall_probe")

    runtime = report.get("runtime") or {}
    auto_s = runtime.get("autoscale_s")
    base_s = runtime.get("baseline_s")
    ratio = runtime.get("ratio")
    if not (_finite(auto_s) and _finite(base_s) and float(auto_s) > 0 and float(base_s) > 0):
        violations.append("runtime autoscale_s/baseline_s missing or non-positive")
    elif not _finite(ratio):
        violations.append("runtime.ratio missing/non-finite")
    else:
        expected_ratio = float(auto_s) / float(base_s)
        if abs(float(ratio) - expected_ratio) > max(1e-3, 1e-3 * expected_ratio):
            violations.append("runtime.ratio %.6f inconsistent with %.6f" % (ratio, expected_ratio))
        if float(ratio) > float(thresholds["max_runtime_ratio"]):
            violations.append("runtime ratio %.4f > max_runtime_ratio %.4f" % (
                ratio, thresholds["max_runtime_ratio"]))
        checks.append("runtime")

    metrics = report.get("metrics") or {}
    for field in METRIC_FIELDS:
        if field not in metrics:
            violations.append("metrics.%s missing" % field)
        elif not _finite(metrics[field]):
            violations.append("metrics.%s non-finite" % field)
    if _is_int(metrics.get("grow_events")) and metrics["grow_events"] != grow_count:
        violations.append("metrics.grow_events=%s != counted %d" % (metrics["grow_events"], grow_count))
    if _is_int(metrics.get("shrink_events")) and metrics["shrink_events"] != shrink_count:
        violations.append("metrics.shrink_events=%s != counted %d" % (metrics["shrink_events"], shrink_count))
    if observed_max_bn2 is not None and _finite(metrics.get("max_bn2")):
        if float(metrics["max_bn2"]) + 1e-9 < observed_max_bn2:
            violations.append("metrics.max_bn2 below observed sample max")
        if float(metrics["max_bn2"]) > float(thresholds["bn2_max"]):
            violations.append("metrics.max_bn2=%.6f > bn2_max" % metrics["max_bn2"])
    if observed_params_lo is not None and _is_int(metrics.get("params_min")):
        if int(metrics["params_min"]) > observed_params_lo:
            violations.append("metrics.params_min inconsistent with samples")
    if observed_params_hi is not None and _is_int(metrics.get("params_max")):
        if int(metrics["params_max"]) < observed_params_hi:
            violations.append("metrics.params_max inconsistent with samples")
    if _finite(metrics.get("runtime_ratio")) and _finite(ratio):
        if abs(float(metrics["runtime_ratio"]) - float(ratio)) > 1e-6:
            violations.append("metrics.runtime_ratio inconsistent with runtime.ratio")
    checks.append("metrics")

    controller_cfg = report.get("config") or {}
    if not _finite(controller_cfg.get("max_bpc_delta")):
        violations.append("config.max_bpc_delta missing/non-finite")
    elif float(controller_cfg["max_bpc_delta"]) > float(thresholds["max_bpc_delta"]):
        violations.append("controller config.max_bpc_delta=%s > gate bound %s" % (
            controller_cfg["max_bpc_delta"], thresholds["max_bpc_delta"]))
    checks.append("config")

    return checks, violations


def _run_reject_fixture(controller_path):
    """Return (ok, detail). The malformed config must exit non-zero."""
    if not os.path.isfile(controller_path):
        return False, "controller not found: %s" % controller_path
    proc = subprocess.run(
        [sys.executable, controller_path, "--reject-fixture"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode == 0:
        return False, "--reject-fixture exited 0 (expected non-zero)"
    detail = "reject fixture exited rc=%d" % proc.returncode
    # Also exercise the generic JSON config validator.
    with tempfile.TemporaryDirectory(prefix="wubu_autoscale_reject_") as tmp:
        bad_path = os.path.join(tmp, "bad_config.json")
        with open(bad_path, "w", encoding="utf-8") as handle:
            handle.write('{"min_params": 500000000, "max_params": 100}')
        proc2 = subprocess.run(
            [sys.executable, controller_path, "--validate-only", "--config", bad_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc2.returncode == 0:
            return False, "malformed --config accepted (expected non-zero)"
        detail += ", bad config rc=%d" % proc2.returncode
    return True, detail


def build_parser():
    parser = argparse.ArgumentParser(description="Gate AC: Parquet autoscale")
    parser.add_argument("--report", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--controller", default=DEFAULT_CONTROLLER)
    parser.add_argument("--min-grows", type=int,
                        default=_env_int("WUBU_REG_GATE_AC_MIN_GROWS", 1))
    parser.add_argument("--min-shrinks", type=int,
                        default=_env_int("WUBU_REG_GATE_AC_MIN_SHRINKS", 1))
    parser.add_argument("--stall-trigger-steps", type=int,
                        default=_env_int("WUBU_REG_GATE_AC_STALL_TRIGGER_STEPS", 20))
    parser.add_argument("--max-bpc-delta", type=float,
                        default=_env_float("WUBU_REG_GATE_AC_MAX_BPC_DELTA", 0.02))
    parser.add_argument("--bn2-max", type=float,
                        default=_env_float("WUBU_REG_GATE_AC_BN2_MAX", 0.80))
    parser.add_argument("--max-runtime-ratio", type=float,
                        default=_env_float("WUBU_REG_GATE_AC_MAX_RUNTIME_RATIO", 3.0))
    parser.add_argument("--min-params", type=int,
                        default=_env_int("WUBU_REG_GATE_AC_MIN_PARAMS", 0))
    parser.add_argument("--max-params", type=int,
                        default=_env_int("WUBU_REG_GATE_AC_MAX_PARAMS", 0))
    parser.add_argument("--expected-parquet", choices=("any", "online", "offline"),
                        default="any")
    parser.add_argument("--skip-reject-fixture", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    thresholds = {
        "min_grows": args.min_grows,
        "min_shrinks": args.min_shrinks,
        "stall_trigger_steps": args.stall_trigger_steps,
        "max_bpc_delta": args.max_bpc_delta,
        "bn2_max": args.bn2_max,
        "max_runtime_ratio": args.max_runtime_ratio,
        "min_params": args.min_params,
        "max_params": args.max_params,
        "expected_parquet": args.expected_parquet,
    }
    try:
        report = strict_load(args.report)
    except (OSError, ValueError) as exc:
        sys.stderr.write("ERROR: cannot load report %s: %s\n" % (args.report, exc))
        return 1

    checks, violations = evaluate_report(report, thresholds)
    reject_detail = "skipped"
    if not args.skip_reject_fixture:
        ok, reject_detail = _run_reject_fixture(args.controller)
        if ok:
            checks.append("reject_fixture")
        else:
            violations.append("reject fixture: " + reject_detail)

    passed = not violations
    doc = {
        "schema": GATE_SCHEMA,
        "passed": passed,
        "checks": checks,
        "check_count": len(checks),
        "violations": violations,
        "thresholds": thresholds,
        "reject_fixture": reject_detail,
        "evidence": {
            "mode": report.get("mode"),
            "provenance": report.get("provenance"),
            "metrics": report.get("metrics"),
        },
    }
    if args.out:
        tmp = args.out + ".tmp.%d" % os.getpid()
        directory = os.path.dirname(os.path.abspath(args.out))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(doc, sort_keys=True, indent=2) + "\n")
        os.replace(tmp, args.out)
    print(json.dumps(doc, sort_keys=True))
    if not passed:
        for violation in violations:
            sys.stderr.write("FAIL: %s\n" % violation)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
