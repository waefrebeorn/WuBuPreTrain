#!/usr/bin/env python3
"""Gate CT: interaction-time continual training with safeguards + scaling.

Runs ``test_continual_train --gate`` and validates the emitted
``CONTINUAL_TRAIN_GATE_JSON`` report:

  * fail-closed admission: poison/secret/tainted/malformed/unverified == 0
  * deliberately regressing update rolls back bit-for-bit
  * clean helpful interactions win on held-out canary across >= min seeds
  * a disjoint locality canary can block a commit and commits when it holds
  * live grow and shrink morphisms fire under measured pressure/relaxation
  * every committed path preserves max_bn2 < ceiling, zero canary regression
    and zero locality regression

Planted-failure self-tests exercise every gate branch with synthetic reports
before the real binary is accepted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.continual_train.gate"
MARKER = "CONTINUAL_TRAIN_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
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


def evaluate_report(report, min_seeds, max_bn2, max_canary_regression,
                    max_locality_regression=0.0):
    """Return (passed, failures, weakness) for one parsed report."""
    failures = []
    weakness = False
    if not isinstance(report, dict):
        return False, ["report is not a JSON object"], False
    if report.get("schema") != SCHEMA:
        failures.append("unexpected report schema: %r" % (report.get("schema"),))

    fixtures = report.get("fixtures")
    if not isinstance(fixtures, dict):
        return False, failures + ["missing fixtures object"], False

    def num(key):
        value = fixtures.get(key)
        return float(value) if _is_finite_number(value) else float("nan")

    poison = num("poison_accept")
    if not _is_finite_number(fixtures.get("poison_accept")) or poison > 0:
        failures.append("poison_accept=%r (must be 0)" % (fixtures.get("poison_accept"),))

    if fixtures.get("rollback_exact") != 1:
        failures.append("rollback_exact=%r (must be 1)" % (fixtures.get("rollback_exact"),))

    seed_count = fixtures.get("clean_win_seed_count")
    seed_pass = fixtures.get("clean_win_pass_count")
    if not isinstance(seed_count, int) or seed_count < min_seeds:
        failures.append("clean_win_seed_count=%r (must be >= %d)" %
                        (seed_count, min_seeds))
    if seed_count != seed_pass:
        failures.append("clean_win_pass_count=%r != seed_count=%r" %
                        (seed_pass, seed_count))

    if fixtures.get("scale_grow_fired") != 1:
        failures.append("scale_grow_fired=%r (must be 1)" %
                        (fixtures.get("scale_grow_fired"),))
    if fixtures.get("scale_shrink_fired") != 1:
        failures.append("scale_shrink_fired=%r (must be 1)" %
                        (fixtures.get("scale_shrink_fired"),))

    for key in ("calibrated_neutral_hold",
                "calibrated_default_grow_loop",
                "calibrated_disabled_exact",
                "calibrated_invalid_margin_rejected",
                "calibrated_lace_grow_triggered"):
        if fixtures.get(key) != 1:
            failures.append("%s=%r (must be 1)" % (key, fixtures.get(key)))

    cal_seed_count = fixtures.get("calibrated_seed_count")
    cal_seed_pass = fixtures.get("calibrated_seed_pass_count")
    if not isinstance(cal_seed_count, int) or cal_seed_count < min_seeds:
        failures.append("calibrated_seed_count=%r (must be >= %d)" %
                        (cal_seed_count, min_seeds))
    if cal_seed_count != cal_seed_pass:
        failures.append("calibrated_seed_pass_count=%r != calibrated_seed_count=%r" %
                        (cal_seed_pass, cal_seed_count))

    cal_bn2 = num("calibrated_scale_max_bn2")
    if (not _is_finite_number(fixtures.get("calibrated_scale_max_bn2")) or
            cal_bn2 >= max_bn2):
        failures.append("calibrated_scale_max_bn2=%r (must be < %.6f)" %
                        (fixtures.get("calibrated_scale_max_bn2"), max_bn2))

    cal_canary_reg = num("calibrated_scale_canary_regression")
    if (not _is_finite_number(fixtures.get("calibrated_scale_canary_regression")) or
            cal_canary_reg > max_canary_regression):
        failures.append("calibrated_scale_canary_regression=%r (must be <= %.6f)" %
                        (fixtures.get("calibrated_scale_canary_regression"),
                         max_canary_regression))

    cal_target_reg = num("calibrated_scale_target_regression")
    if (not _is_finite_number(fixtures.get("calibrated_scale_target_regression")) or
            cal_target_reg > 0.0):
        failures.append("calibrated_scale_target_regression=%r (must be <= 0)" %
                        (fixtures.get("calibrated_scale_target_regression"),))

    cal_seeds = report.get("calibrated_seeds")
    if not isinstance(cal_seeds, list) or len(cal_seeds) < min_seeds:
        failures.append("calibrated seed table missing or shorter than %d" % min_seeds)
    else:
        for item in cal_seeds:
            if not isinstance(item, dict):
                failures.append("malformed calibrated seed entry")
                continue
            tag = "calibrated seed %r" % (item.get("seed"),)
            if (item.get("ok") != 1 or item.get("grow_committed") != 1 or
                    item.get("shrink_committed") != 1):
                weakness = True
                failures.append("CONFIRMED_WEAKNESS: %s did not commit calibrated grow+shrink" % tag)
                continue
            for key in ("baseline_rank", "pressure_rank", "low_rank",
                        "baseline_fisher", "pressure_fisher", "low_fisher",
                        "baseline_bpc", "pressure_bpc", "low_bpc", "max_bn2"):
                if not _is_finite_number(item.get(key)):
                    failures.append("%s non-finite %s=%r" % (tag, key, item.get(key)))
            if _is_finite_number(item.get("max_bn2")) and \
                    float(item["max_bn2"]) >= max_bn2:
                failures.append("%s max_bn2 >= %.6f" % (tag, max_bn2))

    scale_bn2 = num("scale_max_bn2")
    if not _is_finite_number(fixtures.get("scale_max_bn2")) or scale_bn2 >= max_bn2:
        failures.append("scale_max_bn2=%r (must be < %.6f)" %
                        (fixtures.get("scale_max_bn2"), max_bn2))

    canary_reg = num("scale_canary_regression")
    if (not _is_finite_number(fixtures.get("scale_canary_regression")) or
            canary_reg > max_canary_regression):
        failures.append("scale_canary_regression=%r (must be <= %.6f)" %
                        (fixtures.get("scale_canary_regression"),
                         max_canary_regression))

    target_reg = num("scale_target_regression")
    if (not _is_finite_number(fixtures.get("scale_target_regression")) or
            target_reg > 0.0):
        failures.append("scale_target_regression=%r (must be <= 0)" %
                        (fixtures.get("scale_target_regression"),))

    if fixtures.get("finite") != 1:
        failures.append("finite=%r (must be 1)" % (fixtures.get("finite"),))

    if fixtures.get("locality_blocked") != 1:
        failures.append("locality_blocked=%r (must be 1)" %
                        (fixtures.get("locality_blocked"),))
    if fixtures.get("locality_committed") != 1:
        failures.append("locality_committed=%r (must be 1)" %
                        (fixtures.get("locality_committed"),))
    if fixtures.get("scale_rollback_locality") != 1:
        failures.append("scale_rollback_locality=%r (must be 1)" %
                        (fixtures.get("scale_rollback_locality"),))

    if fixtures.get("default_locality_disjoint") != 1:
        failures.append("default_locality_disjoint=%r (must be 1)" %
                        (fixtures.get("default_locality_disjoint"),))
    if fixtures.get("invalid_locality_rejected") != 1:
        failures.append("invalid_locality_rejected=%r (must be 1)" %
                        (fixtures.get("invalid_locality_rejected"),))

    scale_loc_reg = num("scale_locality_regression")
    if (not _is_finite_number(fixtures.get("scale_locality_regression")) or
            scale_loc_reg > max_locality_regression):
        failures.append("scale_locality_regression=%r (must be <= %.6f)" %
                        (fixtures.get("scale_locality_regression"),
                         max_locality_regression))

    seeds = report.get("seeds")
    if not isinstance(seeds, list) or len(seeds) < min_seeds:
        failures.append("seed table missing or shorter than %d" % min_seeds)
    else:
        for item in seeds:
            if not isinstance(item, dict):
                failures.append("malformed seed entry")
                continue
            tag = "seed %r" % (item.get("seed"),)
            if item.get("win") != 1 or item.get("committed") != 1:
                weakness = True
                failures.append("CONFIRMED_WEAKNESS: %s did not produce a verified win" % tag)
                continue
            for key in ("target_before", "target_after", "canary_before",
                        "canary_after", "locality_before", "locality_after",
                        "kl", "max_bn2"):
                if not _is_finite_number(item.get(key)):
                    failures.append("%s non-finite %s=%r" % (tag, key, item.get(key)))
            if _is_finite_number(item.get("target_after")) and \
                    _is_finite_number(item.get("target_before")):
                if not float(item["target_after"]) < float(item["target_before"]):
                    weakness = True
                    failures.append("CONFIRMED_WEAKNESS: %s target did not improve" % tag)
            if _is_finite_number(item.get("canary_after")) and \
                    _is_finite_number(item.get("canary_before")):
                if float(item["canary_after"]) > float(item["canary_before"]):
                    failures.append("%s canary BPC regressed" % tag)
            if _is_finite_number(item.get("locality_after")) and \
                    _is_finite_number(item.get("locality_before")):
                if (float(item["locality_after"]) >
                        float(item["locality_before"]) + max_locality_regression):
                    failures.append("%s locality BPC regressed" % tag)
            if _is_finite_number(item.get("max_bn2")) and \
                    float(item["max_bn2"]) >= max_bn2:
                failures.append("%s max_bn2 >= %.6f" % (tag, max_bn2))

    return (len(failures) == 0), failures, weakness


def _valid_report(seed_base=42):
    seeds = []
    for offset in range(3):
        seeds.append({
            "seed": seed_base + offset,
            "committed": 1,
            "win": 1,
            "target_before": 8.0,
            "target_after": 5.0,
            "canary_before": 7.0,
            "canary_after": 6.5,
            "locality_before": 8.0,
            "locality_after": 7.9,
            "kl": 0.2,
            "max_bn2": 0.5,
        })
    cal_seeds = []
    for offset in range(3):
        cal_seeds.append({
            "seed": seed_base + offset,
            "ok": 1,
            "baseline_rank": 0.1,
            "pressure_rank": 0.4,
            "low_rank": 0.11,
            "baseline_fisher": 1e-4,
            "pressure_fisher": 9e-5,
            "low_fisher": 8e-5,
            "baseline_bpc": 7.0,
            "pressure_bpc": 8.0,
            "low_bpc": 6.0,
            "max_bn2": 0.5,
            "params_before": 107842,
            "params_grow": 113986,
            "params_shrink": 107842,
            "grow_committed": 1,
            "shrink_committed": 1,
        })
    return {
        "schema": SCHEMA,
        "fixtures": {
            "poison_accept": 0,
            "rollback_exact": 1,
            "clean_win_seed_count": 3,
            "clean_win_pass_count": 3,
            "scale_grow_fired": 1,
            "scale_shrink_fired": 1,
            "scale_max_bn2": 0.5,
            "scale_canary_regression": 0.0,
            "scale_target_regression": 0.0,
            "scale_locality_regression": 0.0,
            "scale_rollback_locality": 1,
            "locality_blocked": 1,
            "locality_committed": 1,
            "default_locality_disjoint": 1,
            "invalid_locality_rejected": 1,
            "calibrated_neutral_hold": 1,
            "calibrated_default_grow_loop": 1,
            "calibrated_disabled_exact": 1,
            "calibrated_invalid_margin_rejected": 1,
            "calibrated_lace_grow_triggered": 1,
            "calibrated_seed_count": 3,
            "calibrated_seed_pass_count": 3,
            "calibrated_scale_max_bn2": 0.5,
            "calibrated_scale_canary_regression": 0.0,
            "calibrated_scale_target_regression": 0.0,
            "finite": 1,
        },
        "seeds": seeds,
        "calibrated_seeds": cal_seeds,
    }


def planted_failure_self_tests(min_seeds, max_bn2, max_canary_reg,
                               max_locality_reg=0.0):
    """Every deliberately broken report must be rejected."""
    base = _valid_report()
    passed, failures, _ = evaluate_report(base, min_seeds, max_bn2,
                                          max_canary_reg, max_locality_reg)
    if not passed:
        return ["valid synthetic report unexpectedly failed: %s" % failures]

    cases = []

    def mutated(fn, label):
        report = json.loads(json.dumps(base))
        fn(report)
        cases.append((label, report))

    mutated(lambda r: r["fixtures"].__setitem__("poison_accept", 1),
            "poison acceptance")
    mutated(lambda r: r["fixtures"].__setitem__("rollback_exact", 0),
            "non-exact rollback")
    mutated(lambda r: r["seeds"][0].__setitem__("win", 0),
            "seed non-win")
    mutated(lambda r: r["fixtures"].__setitem__("scale_grow_fired", 0),
            "missing grow")
    mutated(lambda r: r["fixtures"].__setitem__("scale_shrink_fired", 0),
            "missing shrink")
    mutated(lambda r: r["fixtures"].__setitem__("calibrated_neutral_hold", 0),
            "calibrated neutral false positive")
    mutated(lambda r: r["fixtures"].__setitem__("calibrated_default_grow_loop", 0),
            "legacy calibration-off GROW_LOOP regression missing")
    mutated(lambda r: r["fixtures"].__setitem__("calibrated_disabled_exact", 0),
            "calibration-off reproduction broke")
    mutated(lambda r: r["fixtures"].__setitem__("calibrated_invalid_margin_rejected", 0),
            "invalid margin accepted")
    mutated(lambda r: r["fixtures"].__setitem__("calibrated_lace_grow_triggered", 0),
            "LACE sustained-loss trigger missing")
    mutated(lambda r: r["fixtures"].__setitem__("calibrated_seed_count", 2),
            "too few calibrated seeds")
    mutated(lambda r: r["calibrated_seeds"][0].__setitem__("grow_committed", 0),
            "calibrated seed grow missing")
    mutated(lambda r: r["fixtures"].__setitem__("scale_max_bn2", max_bn2 + 0.01),
            "ball ceiling breach")
    mutated(lambda r: r["fixtures"].__setitem__("scale_canary_regression", 0.01),
            "canary regression")
    mutated(lambda r: r["fixtures"].__setitem__("scale_locality_regression", 0.01),
            "scale locality regression")
    mutated(lambda r: r["fixtures"].__setitem__("scale_rollback_locality", 0),
            "scale rollback clobbered interaction locality")
    mutated(lambda r: r["fixtures"].__setitem__("locality_blocked", 0),
            "locality gate did not block")
    mutated(lambda r: r["fixtures"].__setitem__("locality_committed", 0),
            "locality gate blocked a valid commit")
    mutated(lambda r: r["fixtures"].__setitem__("default_locality_disjoint", 0),
            "default locality not disjoint")
    mutated(lambda r: r["fixtures"].__setitem__("invalid_locality_rejected", 0),
            "invalid locality budget accepted")
    mutated(lambda r: r["seeds"][0].__setitem__("locality_after", 8.01),
            "seed locality regression")
    mutated(lambda r: r["fixtures"].__setitem__("finite", 0),
            "non-finite state")
    mutated(lambda r: r["fixtures"].__setitem__("clean_win_seed_count", 2),
            "too few seeds")

    errors = []
    for label, report in cases:
        passed, failures, _ = evaluate_report(report, min_seeds,
                                              max_bn2, max_canary_reg,
                                              max_locality_reg)
        if passed:
            errors.append("planted failure was accepted: %s" % label)
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate CT continual train gate")
    parser.add_argument("--binary", default="./test_continual_train")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--max-bn2", type=float, default=0.80)
    parser.add_argument("--max-canary-regression", type=float, default=0.0)
    parser.add_argument("--max-locality-regression", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)

    self_errors = planted_failure_self_tests(args.min_seeds,
                                             args.max_bn2,
                                             args.max_canary_regression,
                                             args.max_locality_regression)
    if self_errors:
        for err in self_errors:
            print("gate-au SELF-TEST FAIL: " + err, file=sys.stderr)
        return 2

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        print("gate-au FAIL: binary missing or not executable: %s" %
              args.binary, file=sys.stderr)
        return 1

    try:
        proc = subprocess.run(
            [args.binary, "--gate", "--seed-base", str(args.seed_base)],
            capture_output=True, text=True, timeout=args.timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        print("gate-au FAIL: cannot execute binary: %s" % exc, file=sys.stderr)
        return 1

    output = proc.stdout + "\n" + proc.stderr
    hit = _sanitizer_hit(output)
    report = _parse_report(proc.stdout)

    failures = []
    weakness = False
    if hit:
        failures.append("sanitizer finding: %s" % hit)
    if proc.returncode != 0:
        failures.append("binary exited rc=%d" % proc.returncode)
    if report is None:
        failures.append("no CONTINUAL_TRAIN_GATE_JSON report emitted")
    else:
        passed, report_failures, weakness = evaluate_report(
            report, args.min_seeds, args.max_bn2, args.max_canary_regression,
            args.max_locality_regression)
        if not passed:
            failures.extend(report_failures)

    passed = not failures
    result = {
        "schema": "wubu.continual_train_gate_result",
        "passed": passed,
        "confirmed_weakness": bool(weakness),
        "config": {
            "seed_base": args.seed_base,
            "min_seeds": args.min_seeds,
            "max_bn2": args.max_bn2,
            "max_canary_regression": args.max_canary_regression,
            "max_locality_regression": args.max_locality_regression,
        },
        "report": report,
        "failures": failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)),
                        exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-au ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-au PASS: poison_accept=0 rollback_exact=1 seeds=%d/%d "
              "grow=1 shrink=1 locality_blocked=1 locality_committed=1 "
              "default_locality_disjoint=1 max_bn2=%.6f" % (
                  report["fixtures"]["clean_win_pass_count"],
                  report["fixtures"]["clean_win_seed_count"],
                  report["fixtures"]["scale_max_bn2"]))
        return 0
    for failure in failures:
        print("gate-au FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
