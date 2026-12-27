#!/usr/bin/env python3
"""Wizard-native distillation numeric gate.

Synthesizes a deterministic teacher safetensors shard, runs the
`wubu_wizard_train` executable end-to-end, and fails loudly unless every
strict numeric gate passes:

  * held-out student BPC gain >= --min-bpc-gain over the random-init control
  * max_bn2 < --bn2-max at every step and zero NaN/Inf
  * mean teacher/student alignment KL <= --max-kl
  * safetensors BF16/F16/F32 round-trip error <= --roundtrip-max-err
    (and exact for BF16/F16)
  * distilled checkpoint reloads byte-exactly through the .wubu loader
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
    sys.stderr.write("wubu_wizard_distill_gate: FAIL: %s\n" % message)
    raise SystemExit(1)


def finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("%s is not a number: %r" % (name, value))
    out = float(value)
    if not math.isfinite(out):
        fail("%s is not finite: %r" % (name, value))
    return out


def run(cmd, log_path):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(cmd) + "\n")
        handle.write(proc.stdout)
        handle.write(proc.stderr)
    return proc


def main() -> int:
    ap = argparse.ArgumentParser(description="Wizard-native distillation gate")
    ap.add_argument("--bin", default="./wubu_wizard_train")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--curvature", type=float, default=0.5)
    ap.add_argument("--min-bpc-gain", type=float, default=0.05)
    ap.add_argument("--bn2-max", type=float, default=0.80)
    ap.add_argument("--max-kl", type=float, default=0.10)
    ap.add_argument("--roundtrip-max-err", type=float, default=1e-6)
    ap.add_argument("--teacher-dtype", choices=("f32", "f16", "bf16"), default="f32")
    args = ap.parse_args()

    exe = os.path.abspath(args.bin)
    if not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        fail("wizard train binary not executable: %s" % exe)

    work = args.work_dir or tempfile.mkdtemp(prefix="wubu_wizard_gate_")
    created = args.work_dir is None
    os.makedirs(work, exist_ok=True)
    teacher_path = os.path.join(work, "teacher.safetensors")
    ckpt_path = os.path.join(work, "student.wubu")
    report_path = os.path.join(work, "report.json")
    try:
        mk = run([
            exe, "--make-teacher", teacher_path,
            "--teacher-dtype", args.teacher_dtype,
            "--seed", str(args.seed),
            "--d-model", "32", "--layers", "2", "--heads", "4",
            "--d-ff", "64", "--ctx", "16", "--teacher-dim", "64",
        ], os.path.join(work, "make_teacher.log"))
        if mk.returncode != 0:
            fail("teacher shard synthesis failed (rc=%d): %s" %
                 (mk.returncode, (mk.stderr or mk.stdout).strip()))

        tr = run([
            exe,
            "--teacher", teacher_path,
            "--teacher-tensor", "model.embed_tokens.weight",
            "--save", ckpt_path,
            "--report", report_path,
            "--steps", str(args.steps),
            "--seed", str(args.seed),
            "--curvature", repr(args.curvature),
            "--d-model", "32", "--layers", "2", "--heads", "4",
            "--d-ff", "64", "--ctx", "16", "--teacher-dim", "64",
            "--batch", "2", "--teacher-steps", "60", "--warmup", "10",
            "--lr", "0.003", "--lr-min", "0.001",
            "--min-bpc-gain", repr(args.min_bpc_gain),
            "--bn2-max", repr(args.bn2_max),
            "--max-kl", repr(args.max_kl),
            "--roundtrip-max-err", repr(args.roundtrip_max_err),
        ], os.path.join(work, "train.log"))
        if tr.returncode != 0:
            fail("wizard train run failed (rc=%d): %s" %
                 (tr.returncode, (tr.stderr or "").strip()))

        if not os.path.isfile(report_path):
            fail("missing report JSON: %s" % report_path)
        try:
            with open(report_path, "r", encoding="utf-8") as handle:
                report = json.load(handle, parse_constant=lambda t: (_ for _ in ()).throw(
                    ValueError("non-finite JSON constant: " + t)))
        except (OSError, ValueError) as exc:
            fail("invalid report JSON: %s" % exc)

        if report.get("status") != 0:
            fail("report status is not 0: %r" % (report.get("status"),))

        control_bpc = finite(report.get("control_bpc"), "control_bpc")
        student_bpc = finite(report.get("student_bpc"), "student_bpc")
        bpc_gain = finite(report.get("bpc_gain"), "bpc_gain")
        max_bn2 = finite(report.get("max_bn2"), "max_bn2")
        absorb_bn2 = finite(report.get("absorb_max_bn2"), "absorb_max_bn2")
        mean_kl = finite(report.get("mean_kl"), "mean_kl")
        initial_kl = finite(report.get("initial_kl"), "initial_kl")
        rt_err = finite(report.get("roundtrip_max_err"), "roundtrip_max_err")
        nan_inf = finite(report.get("nan_inf_count"), "nan_inf_count")

        if nan_inf != 0.0:
            fail("non-finite events observed: nan_inf_count=%r" % nan_inf)
        if max_bn2 >= args.bn2_max:
            fail("max_bn2 %.6f >= %.6f" % (max_bn2, args.bn2_max))
        if absorb_bn2 >= args.bn2_max:
            fail("absorb_max_bn2 %.6f >= %.6f" % (absorb_bn2, args.bn2_max))
        if bpc_gain < args.min_bpc_gain:
            fail("bpc_gain %.6f < %.6f (control=%.6f student=%.6f)" %
                 (bpc_gain, args.min_bpc_gain, control_bpc, student_bpc))
        if mean_kl > args.max_kl:
            fail("mean alignment KL %.6f > %.6f (initial=%.6f)" %
                 (mean_kl, args.max_kl, initial_kl))
        if rt_err > args.roundtrip_max_err:
            fail("roundtrip error %.3e > %.3e" % (rt_err, args.roundtrip_max_err))
        if report.get("roundtrip_exact") is not True:
            fail("BF16/F16 round-trip was not exact")
        if report.get("byte_exact_reload") is not True:
            fail("distilled checkpoint did not reload byte-exactly")
        if not os.path.isfile(ckpt_path) or os.path.getsize(ckpt_path) <= 0:
            fail("checkpoint missing or empty: %s" % ckpt_path)

        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "wubu_ckpt_tool.py")
        if os.path.isfile(tool):
            vp = run([sys.executable, tool, "verify", ckpt_path],
                     os.path.join(work, "ckpt_verify.log"))
            if vp.returncode != 0:
                fail("wubu_ckpt_tool.py verify failed: %s" %
                     (vp.stderr or vp.stdout).strip())

        print("PASS wizard_distill_gate: steps=%d control_bpc=%.4f student_bpc=%.4f "
              "gain=%.4f max_bn2=%.4f mean_kl=%.4f roundtrip_err=%.2e "
              "byte_exact_reload=true" %
              (args.steps, control_bpc, student_bpc, bpc_gain, max_bn2, mean_kl, rt_err))
        return 0
    finally:
        if created:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
