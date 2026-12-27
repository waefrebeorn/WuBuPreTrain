#!/usr/bin/env python3
"""Targeted gate for geodesic teacher-logit blending in wizard distillation.

Runs:
  1. `test_wizard_geodesic_blend --gate` for the blend primitive: reference
     parity, fail-closed rejections, rollback restoration, deterministic
     replay, and the controlled teacher-agreement gain probe.
  2. the live `wubu_wizard_train --distill` CLI in flat and geodesic modes
     (three deterministic teachers), checking both reports, held-out BPC
     parity, and replay determinism.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile


def fail(message: str) -> "NoReturn":
    sys.stderr.write("wubu_wizard_geodesic_blend_gate: FAIL: %s\n" % message)
    raise SystemExit(1)


def finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("%s is not a number: %r" % (name, value))
    out = float(value)
    if not math.isfinite(out):
        fail("%s is not finite: %r" % (name, value))
    return out


def reject_constant(token: str):
    raise ValueError("non-finite JSON constant: " + token)


def load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle, parse_constant=reject_constant)
    except (OSError, ValueError) as exc:
        fail("cannot parse %s: %s" % (path, exc))


def run(cmd, log_path):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(cmd) + "\n")
        handle.write(proc.stdout)
        handle.write(proc.stderr)
    return proc


def check_bool(doc, key, where):
    if doc.get(key) is not True:
        fail("%s.%s is not true: %r" % (where, key, doc.get(key)))


def validate_test_report(path: str) -> dict:
    doc = load_json(path)
    if doc.get("schema") != "wubu.wizard_geodesic_blend.gate/1":
        fail("unexpected test schema: %r" % (doc.get("schema"),))

    max_rel = finite(doc.get("reference_max_rel_err"), "reference_max_rel_err")
    gain = finite(doc.get("teacher_agreement_gain"), "teacher_agreement_gain")
    bpc_gap = finite(doc.get("heldout_bpc_gap"), "heldout_bpc_gap")
    det = doc.get("determinism_diff")
    if isinstance(det, bool) or not isinstance(det, int):
        fail("determinism_diff is not an integer: %r" % (det,))

    for key in ("missing_tensor_rejected", "invalid_modality_rejected",
                "non_finite_rejected", "invalid_config_rejected",
                "rollback_triggered", "rollback_restored",
                "deterministic_report"):
        check_bool(doc, key, "test")

    rb_diff = doc.get("rollback_bytes_differ")
    if isinstance(rb_diff, bool) or not isinstance(rb_diff, int) or rb_diff != 0:
        fail("rollback_bytes_differ is not zero: %r" % (rb_diff,))

    if max_rel > 1e-5:
        fail("reference_max_rel_err %.6g > 1e-5" % max_rel)
    if gain < 0.02:
        fail("teacher_agreement_gain %.6f < 0.02" % gain)
    if bpc_gap > 0.03:
        fail("heldout_bpc_gap %.6f > 0.03" % bpc_gap)
    if det != 0:
        fail("determinism_diff %d != 0" % det)
    return doc


def cli_args(exe: str, work: str, donor: str, mode: str, report: str,
             save: str):
    return [
        exe, "--distill",
        "--donor", donor,
        "--blend-mode", mode,
        "--teacher-ensemble", "3",
        "--blend-normalize", "1",
        "--steps", "24",
        "--teacher-steps", "12",
        "--teacher-batch", "2",
        "--batch", "2",
        "--rollout-len", "4",
        "--eval-tokens", "2048",
        "--sniff-items", "2",
        "--probe-count", "2",
        "--cont-len", "2",
        "--graft-steps", "2",
        "--layers", "2", "--d-model", "32", "--heads", "4",
        "--d-ff", "64", "--vocab", "256", "--ctx", "16",
        "--power-iters", "2",
        "--curvature", "0.5", "--max-norm-ratio", "0.40",
        "--eps", "1e-12",
        "--rollback-bpc-tol", "10",
        "--bn2-max", "0.80",
        "--min-bpc-gain", "-10", "--max-bpc-gap", "10",
        "--min-teacher-agreement", "0", "--min-cont-accuracy", "0",
        "--max-merge-bpc-delta", "10", "--max-sniff-regress-pp", "1000",
        "--seed", "42",
        "--report", report,
        "--save", save,
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Wizard geodesic blend gate")
    ap.add_argument("--bin", default="./wubu_wizard_train")
    ap.add_argument("--test-bin", default="./test_wizard_geodesic_blend")
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args()

    exe = os.path.abspath(args.bin)
    test_bin = os.path.abspath(args.test_bin)
    for path in (exe, test_bin):
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            fail("binary not executable: %s" % path)

    work = args.work_dir or tempfile.mkdtemp(prefix="wubu_wizard_blend_gate_")
    created = args.work_dir is None
    os.makedirs(work, exist_ok=True)
    try:
        test_json = os.path.join(work, "blend_test.json")
        tp = run([test_bin, "--gate", "--json-out", test_json],
                 os.path.join(work, "test.log"))
        if tp.returncode != 0:
            fail("test_wizard_geodesic_blend failed: %s" %
                 (tp.stderr or tp.stdout).strip())
        test_doc = validate_test_report(test_json)

        donor = os.path.join(work, "donor.safetensors")
        mk = run([
            exe, "--distill", "--make-donor", donor,
            "--layers", "2", "--d-model", "32", "--heads", "4",
            "--d-ff", "64", "--vocab", "256", "--ctx", "16",
            "--teacher-steps", "12", "--teacher-batch", "2",
            "--power-iters", "2", "--seed", "42",
        ], os.path.join(work, "make_donor.log"))
        if mk.returncode != 0:
            fail("donor synthesis failed: %s" %
                 (mk.stderr or mk.stdout).strip())

        reports = {}
        for mode in ("flat", "geodesic", "geodesic_replay"):
            actual = "geodesic" if mode == "geodesic_replay" else mode
            report = os.path.join(work, "report_%s.json" % mode)
            save = os.path.join(work, "student_%s.wubu" % mode)
            proc = run(cli_args(exe, work, donor, actual, report, save),
                       os.path.join(work, "cli_%s.log" % mode))
            if proc.returncode != 0:
                fail("CLI %s run failed: %s" %
                     (mode, (proc.stderr or proc.stdout).strip()))
            if not os.path.isfile(report):
                fail("missing report %s" % report)
            doc = load_json(report)
            if doc.get("schema") != "wubu.wizard_distill.report/1":
                fail("unexpected report schema in %s" % mode)
            if doc.get("passed") is not True:
                fail("CLI %s report did not pass" % mode)
            metrics = doc.get("metrics")
            if not isinstance(metrics, dict):
                fail("CLI %s report has no metrics" % mode)
            if metrics.get("rollback_restored") is not True:
                fail("CLI %s rollback_restored is not true" % mode)
            if metrics.get("donors_absorbed") != 1:
                fail("CLI %s donors_absorbed != 1" % mode)
            if metrics.get("teacher_ensemble") != 3:
                fail("CLI %s teacher_ensemble != 3" % mode)
            expected_mode = 2 if actual == "geodesic" else 0
            if metrics.get("blend_mode") != expected_mode:
                fail("CLI %s blend_mode != %d" % (mode, expected_mode))
            finite(metrics.get("student_bpc"), "cli.%s.student_bpc" % mode)
            finite(metrics.get("teacher_agreement"),
                   "cli.%s.teacher_agreement" % mode)
            reports[mode] = doc

        geo = reports["geodesic"]["metrics"]
        flat = reports["flat"]["metrics"]
        replay = reports["geodesic_replay"]["metrics"]
        bpc_gap = float(geo["student_bpc"]) - float(flat["student_bpc"])
        if bpc_gap > 0.03:
            fail("CLI heldout_bpc_gap %.6f > 0.03" % bpc_gap)
        cli_det = abs(float(geo["student_bpc"]) - float(replay["student_bpc"]))
        if cli_det != 0.0:
            fail("CLI geodesic replay drifted: %.6g" % cli_det)

        print("PASS wizard_geodesic_blend_gate: "
              "reference_max_rel_err=%.2e teacher_agreement_gain=%.4f "
              "heldout_bpc_gap=%.4f cli_heldout_bpc_gap=%.4f "
              "determinism_diff=%d rollback_restored=true" % (
                  float(test_doc["reference_max_rel_err"]),
                  float(test_doc["teacher_agreement_gain"]),
                  float(test_doc["heldout_bpc_gap"]),
                  bpc_gap,
                  int(test_doc["determinism_diff"])))
        return 0
    finally:
        if created:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
