#!/usr/bin/env python3
"""Wizard-native distillation numeric gates.

Two fail-closed modes share this script:

  * Gate X (`--bin`): synthesizes a deterministic teacher safetensors shard,
    runs the `wubu_wizard_train` executable end-to-end, and fails loudly
    unless every strict numeric gate passes:

      - held-out student BPC gain >= --min-bpc-gain over the random-init control
      - absorption BPC gain (base_bpc - absorbed_bpc) >=
        --min-absorb-bpc-gain, so teacher absorption itself cannot silently
        regress the loaded/warm-started student before distillation even runs
      - retention BPC gain (absorbed_bpc - student_bpc) >=
        --min-retention-bpc-gain, so a warm-started student cannot regress
        relative to the pre-distillation model
      - max_bn2 < --bn2-max at every step and zero NaN/Inf
      - mean teacher/student alignment KL <= --max-kl
      - safetensors BF16/F16/F32 round-trip error <= --roundtrip-max-err
        (and exact for BF16/F16)
      - distilled checkpoint reloads byte-exactly through the .wubu loader

  * Gate AJ (`--report`): parses the JSON report written by
    `test_wizard_distill --gate` (schema wubu.wizard_distill.report/1) and
    exits non-zero on any violation: missing or non-finite metric, failed
    numeric threshold, missing fixture, or non-bit-exact rollback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

DIGEST_HEX_CHARS = 64
ZERO_DIGEST = "0" * DIGEST_HEX_CHARS
TRAIN_RECEIPT_DIGEST_KEYS = (
    "train_sha256", "val_sha256", "teacher_sha256", "warm_start_sha256",
    "checkpoint_sha256", "config_sha256",
)


def is_hex_digest(value) -> bool:
    return (isinstance(value, str) and len(value) == DIGEST_HEX_CHARS and
            all(c in "0123456789abcdef" for c in value))


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _reject_constant(token: str):
    raise ValueError("non-finite JSON constant: " + token)


def load_strict_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle, parse_constant=_reject_constant)
    except OSError as exc:
        fail("cannot read report %s: %s" % (path, exc))
    except ValueError as exc:
        fail("invalid report JSON %s: %s" % (path, exc))


def report_metric(doc: dict, section: str, key: str) -> float:
    container = doc.get(section)
    if not isinstance(container, dict):
        fail("report is missing object %r" % (section,))
    if key not in container:
        fail("report is missing %s.%s" % (section, key))
    return finite(container[key], "%s.%s" % (section, key))


def _close_enough(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _finite_problem(value, name: str, problems: list) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append("%s is not a number: %r" % (name, value))
        return None
    out = float(value)
    if not math.isfinite(out):
        problems.append("%s is not finite: %r" % (name, value))
        return None
    return out


def validate_train_report(report, args) -> list[str]:
    """Return every Gate X violation for a parsed train report (empty == pass)."""
    problems: list[str] = []
    if not isinstance(report, dict):
        return ["report root is not a JSON object"]
    if report.get("status") != 0:
        problems.append("report status is not 0: %r" % (report.get("status"),))

    required = (
        "control_bpc", "base_bpc", "absorbed_bpc", "student_bpc", "bpc_gain",
        "absorb_bpc_gain", "min_absorb_bpc_gain",
        "retention_bpc_gain", "min_retention_bpc_gain", "max_bn2",
        "absorb_max_bn2", "mean_kl", "initial_kl", "roundtrip_max_err",
        "nan_inf_count",
    )
    values = {}
    for key in required:
        if key not in report:
            problems.append("report is missing %s" % key)
            continue
        value = _finite_problem(report[key], key, problems)
        if value is not None:
            values[key] = value

    if problems:
        return problems

    control_bpc = values["control_bpc"]
    base_bpc = values["base_bpc"]
    absorbed_bpc = values["absorbed_bpc"]
    student_bpc = values["student_bpc"]
    bpc_gain = values["bpc_gain"]
    absorb_gain = values["absorb_bpc_gain"]
    absorb_min = values["min_absorb_bpc_gain"]
    retention_gain = values["retention_bpc_gain"]
    retention_min = values["min_retention_bpc_gain"]
    max_bn2 = values["max_bn2"]
    absorb_bn2 = values["absorb_max_bn2"]
    mean_kl = values["mean_kl"]
    initial_kl = values["initial_kl"]
    rt_err = values["roundtrip_max_err"]
    nan_inf = values["nan_inf_count"]

    if not _close_enough(bpc_gain, control_bpc - student_bpc):
        problems.append(
            "bpc_gain %.10g != control_bpc - student_bpc (%.10g)"
            % (bpc_gain, control_bpc - student_bpc))
    if not _close_enough(absorb_gain, base_bpc - absorbed_bpc):
        problems.append(
            "absorb_bpc_gain %.10g != base_bpc - absorbed_bpc (%.10g)"
            % (absorb_gain, base_bpc - absorbed_bpc))
    if not _close_enough(absorb_min, float(args.min_absorb_bpc_gain)):
        problems.append(
            "min_absorb_bpc_gain %.10g disagrees with gate threshold %.10g"
            % (absorb_min, float(args.min_absorb_bpc_gain)))
    if not _close_enough(retention_gain, absorbed_bpc - student_bpc):
        problems.append(
            "retention_bpc_gain %.10g != absorbed_bpc - student_bpc (%.10g)"
            % (retention_gain, absorbed_bpc - student_bpc))
    if not _close_enough(retention_min, float(args.min_retention_bpc_gain)):
        problems.append(
            "min_retention_bpc_gain %.10g disagrees with gate threshold %.10g"
            % (retention_min, float(args.min_retention_bpc_gain)))
    if nan_inf != 0.0:
        problems.append("non-finite events observed: nan_inf_count=%r" % nan_inf)
    if max_bn2 >= args.bn2_max:
        problems.append("max_bn2 %.6f >= %.6f" % (max_bn2, args.bn2_max))
    if absorb_bn2 >= args.bn2_max:
        problems.append("absorb_max_bn2 %.6f >= %.6f" % (absorb_bn2, args.bn2_max))
    if bpc_gain < args.min_bpc_gain:
        problems.append(
            "bpc_gain %.6f < %.6f (control=%.6f student=%.6f)"
            % (bpc_gain, args.min_bpc_gain, control_bpc, student_bpc))
    if absorb_gain < args.min_absorb_bpc_gain:
        problems.append(
            "absorb_bpc_gain %.6f < %.6f (base=%.6f absorbed=%.6f)"
            % (absorb_gain, args.min_absorb_bpc_gain, base_bpc, absorbed_bpc))
    if retention_gain < args.min_retention_bpc_gain:
        problems.append(
            "retention_bpc_gain %.6f < %.6f (absorbed=%.6f student=%.6f)"
            % (retention_gain, args.min_retention_bpc_gain,
               absorbed_bpc, student_bpc))
    if mean_kl > args.max_kl:
        problems.append("mean alignment KL %.6f > %.6f (initial=%.6f)"
                        % (mean_kl, args.max_kl, initial_kl))
    if rt_err > args.roundtrip_max_err:
        problems.append("roundtrip error %.3e > %.3e"
                        % (rt_err, args.roundtrip_max_err))
    if report.get("roundtrip_exact") is not True:
        problems.append("BF16/F16 round-trip was not exact")
    if report.get("byte_exact_reload") is not True:
        problems.append("distilled checkpoint did not reload byte-exactly")

    # Training receipt fields: exact input digests, config digest and the
    # verified trace head. The Gate X run uses synthetic corpora, so their
    # digests must be the explicit zero sentinel and both flags must be true.
    for key in TRAIN_RECEIPT_DIGEST_KEYS:
        if key not in report:
            problems.append("report is missing %s" % key)
        elif not is_hex_digest(report[key]):
            problems.append(
                "report %s is not a lowercase SHA-256 hex digest: %r"
                % (key, report[key]))
    if report.get("config_sha256") == ZERO_DIGEST:
        problems.append("report config_sha256 is the zero sentinel")
    if "trace_head" not in report:
        problems.append("report is missing trace_head")
    elif report["trace_head"] != "" and not is_hex_digest(report["trace_head"]):
        problems.append(
            "report trace_head is neither empty nor a lowercase SHA-256 "
            "hex digest: %r" % (report["trace_head"],))
    expect_trace = getattr(args, "expect_trace_head", None)
    if expect_trace is not None and report.get("trace_head") != expect_trace:
        problems.append(
            "report trace_head disagrees with the requested verified trace head")
    for key in ("train_synthetic", "val_synthetic"):
        if not isinstance(report.get(key), bool):
            problems.append("report %s is not a boolean" % key)
    if report.get("train_synthetic") is not True:
        problems.append("gate run trains on a synthetic corpus; "
                        "train_synthetic must be true")
    if report.get("val_synthetic") is not True:
        problems.append("gate run validates on a synthetic corpus; "
                        "val_synthetic must be true")
    if report.get("train_sha256") not in (None, ZERO_DIGEST):
        problems.append(
            "synthetic training corpus must carry the zero train_sha256 digest")
    if report.get("val_sha256") not in (None, ZERO_DIGEST):
        problems.append(
            "synthetic validation corpus must carry the zero val_sha256 digest")

    expected_teacher = getattr(args, "expect_teacher_sha256", None)
    if expected_teacher is not None and \
            report.get("teacher_sha256") != expected_teacher:
        problems.append(
            "teacher_sha256 %r != teacher shard digest %r"
            % (report.get("teacher_sha256"), expected_teacher))
    expected_checkpoint = getattr(args, "expect_checkpoint_sha256", None)
    if expected_checkpoint is not None and \
            report.get("checkpoint_sha256") != expected_checkpoint:
        problems.append(
            "checkpoint_sha256 %r != checkpoint file digest %r"
            % (report.get("checkpoint_sha256"), expected_checkpoint))
    return problems


def self_test_train_report(args) -> int:
    """Prove the Gate X validator accepts a passing report and rejects planted
    absorption and retention regressions that still clear the random-init BPC
    gate."""
    valid = {
        "status": 0,
        "control_bpc": 8.0,
        "base_bpc": 6.0,
        "absorbed_bpc": 5.0,
        "student_bpc": 4.0,
        "bpc_gain": 4.0,
        "absorb_bpc_gain": 1.0,
        "min_absorb_bpc_gain": float(args.min_absorb_bpc_gain),
        "retention_bpc_gain": 1.0,
        "min_retention_bpc_gain": float(args.min_retention_bpc_gain),
        "max_bn2": 0.5,
        "absorb_max_bn2": 0.4,
        "mean_kl": 0.05,
        "initial_kl": 0.06,
        "roundtrip_max_err": 0.0,
        "nan_inf_count": 0.0,
        "roundtrip_exact": True,
        "byte_exact_reload": True,
    }
    teacher_digest = hashlib.sha256(b"wubu-gate-self-test-teacher").hexdigest()
    checkpoint_digest = hashlib.sha256(
        b"wubu-gate-self-test-checkpoint").hexdigest()
    trace_digest = hashlib.sha256(b"wubu-gate-self-test-trace").hexdigest()
    args.expect_teacher_sha256 = teacher_digest
    args.expect_checkpoint_sha256 = checkpoint_digest
    args.expect_trace_head = trace_digest
    valid.update({
        "train_synthetic": True,
        "val_synthetic": True,
        "train_sha256": ZERO_DIGEST,
        "val_sha256": ZERO_DIGEST,
        "teacher_sha256": teacher_digest,
        "warm_start_sha256": ZERO_DIGEST,
        "checkpoint_sha256": checkpoint_digest,
        "config_sha256": hashlib.sha256(
            b"wubu-gate-self-test-config").hexdigest(),
        "trace_head": trace_digest,
    })
    base_problems = validate_train_report(valid, args)
    if base_problems:
        fail("self-test: valid fixture rejected: %s" % base_problems[0])

    dropped_trace = dict(valid)
    dropped_trace["trace_head"] = ""
    if not any("trace_head disagrees" in p
               for p in validate_train_report(dropped_trace, args)):
        fail("self-test: dropped --trace-head in the training report was accepted")

    missing = dict(valid)
    missing.pop("retention_bpc_gain")
    if not any("retention_bpc_gain" in p
               for p in validate_train_report(missing, args)):
        fail("self-test: missing retention_bpc_gain was accepted")

    missing_absorb = dict(valid)
    missing_absorb.pop("absorb_bpc_gain")
    if not any("absorb_bpc_gain" in p
               for p in validate_train_report(missing_absorb, args)):
        fail("self-test: missing absorb_bpc_gain was accepted")

    regressed = dict(valid)
    regressed.update({
        "control_bpc": 8.24698236,
        "absorbed_bpc": 2.61285854,
        "student_bpc": 7.27152401,
        "bpc_gain": 8.24698236 - 7.27152401,
        "retention_bpc_gain": 2.61285854 - 7.27152401,
    })
    regressed_problems = validate_train_report(regressed, args)
    if not any("retention_bpc_gain" in p for p in regressed_problems):
        fail("self-test: planted retention regression was accepted")

    # Absorption regression: passes bpc_gain and retention, but the loaded
    # student regressed on the way into absorption.
    absorb_regressed = dict(valid)
    absorb_regressed.update({
        "base_bpc": 5.5,
        "absorbed_bpc": 5.6,
        "student_bpc": 4.0,
        "bpc_gain": 8.0 - 4.0,
        "absorb_bpc_gain": 5.5 - 5.6,
        "retention_bpc_gain": 5.6 - 4.0,
    })
    absorb_problems = validate_train_report(absorb_regressed, args)
    if not any("absorb_bpc_gain" in p for p in absorb_problems):
        fail("self-test: planted absorption regression was accepted")
    if any(p.startswith("bpc_gain ") or p.startswith("retention_bpc_gain ")
           for p in absorb_problems):
        fail("self-test: absorption regression fixture did not isolate the "
             "absorption gate: %s" % absorb_problems)

    # Planted tampered corpus: the synthetic corpus zero sentinel was replaced
    # by a digest, so the receipt no longer matches the corpus actually used.
    tampered_corpus = dict(valid)
    tampered_corpus["train_sha256"] = "f" * DIGEST_HEX_CHARS
    corpus_problems = validate_train_report(tampered_corpus, args)
    if not any("train_sha256" in p for p in corpus_problems):
        fail("self-test: planted tampered corpus digest was accepted")

    # Planted changed checkpoint digest: the receipt names a different
    # checkpoint file digest than the one measured on disk.
    changed_checkpoint = dict(valid)
    changed_checkpoint["checkpoint_sha256"] = ZERO_DIGEST
    checkpoint_problems = validate_train_report(changed_checkpoint, args)
    if not any("checkpoint_sha256" in p for p in checkpoint_problems):
        fail("self-test: planted changed checkpoint digest was accepted")

    # Planted malformed trace head (not a lowercase SHA-256 digest).
    bad_trace = dict(valid)
    bad_trace["trace_head"] = "not-a-digest"
    if not any("trace_head" in p for p in validate_train_report(bad_trace, args)):
        fail("self-test: malformed trace head was accepted")

    print("PASS wizard_distill_gate[self-test]: planted absorption regression "
          "(absorb_gain=%.6f < %.6f) and retention regression "
          "(retention_gain=%.6f < %.6f) rejected, passing fixture accepted; "
          "planted tampered corpus digest and changed checkpoint digest "
          "rejected" %
          (absorb_regressed["absorb_bpc_gain"], args.min_absorb_bpc_gain,
           regressed["retention_bpc_gain"], args.min_retention_bpc_gain))
    return 0


def validate_report_mode(args) -> int:
    doc = load_strict_json(args.report)
    if not isinstance(doc, dict):
        fail("report root is not a JSON object")
    if doc.get("schema") != "wubu.wizard_distill.report/1":
        fail("unexpected report schema: %r" % (doc.get("schema"),))
    if doc.get("passed") is not True:
        fail("report did not self-attest pass (passed=%r)" % (doc.get("passed"),))

    cfg = doc.get("config")
    if not isinstance(cfg, dict):
        fail("report is missing config object")
    metrics = doc.get("metrics")
    if not isinstance(metrics, dict):
        fail("report is missing metrics object")

    # Fail closed on every JSON number that the C writer did not fill in
    # (the writer emits the string "non-finite" for NaN/Inf values).
    required_metrics = (
        "base_bpc", "merge_bpc", "student_bpc", "teacher_bpc", "bpc_gain",
        "bpc_gap", "merge_bpc_delta", "teacher_agreement", "cont_accuracy",
        "max_bn2", "mean_kl", "geo_loss", "final_train_loss", "eval_tokens",
        "eval_windows", "steps_run", "donors_absorbed", "graft_accepted",
        "graft_rejected", "nan_inf_count", "rollback_restored",
        "rollback_bytes_differ", "distill_bpc_delta",
        "distill_rollback_bytes_differ", "distill_rollback_restored",
    )
    m = {}
    for key in required_metrics:
        if key not in metrics:
            fail("report is missing metric %r" % (key,))
        value = metrics[key]
        if key in ("eval_tokens", "eval_windows", "steps_run",
                   "donors_absorbed", "graft_accepted", "graft_rejected",
                   "nan_inf_count", "rollback_bytes_differ",
                   "distill_rollback_bytes_differ"):
            if isinstance(value, bool) or not isinstance(value, int):
                fail("metrics.%s is not an integer: %r" % (key, value))
            m[key] = value
        elif key in ("rollback_restored", "distill_rollback_restored"):
            if not isinstance(value, bool):
                fail("metrics.%s is not a boolean: %r" % (key, value))
            m[key] = value
        else:
            m[key] = finite(value, "metrics." + key)

    for key in ("rollback_triggered", "distill_rollback_triggered"):
        if metrics.get(key) is None:
            fail("report is missing metrics.%s" % (key,))
        if not isinstance(metrics[key], bool):
            fail("metrics.%s is not a boolean" % (key,))
        m[key] = metrics[key]

    # The report's own config block must agree with the caller's thresholds.
    cfg_defaults = {
        "n_donors": args.donors,
        "eval_tokens": args.eval_tokens,
        "min_bpc_gain": args.min_bpc_gain,
        "max_bpc_gap": args.max_bpc_gap,
        "min_teacher_agreement": args.min_teacher_agreement,
        "min_cont_accuracy": args.min_cont_accuracy,
        "max_merge_bpc_delta": args.max_merge_bpc_delta,
        "bn2_max": args.bn2_max,
        "max_sniff_regress_pp": args.max_sniff_regress_pp,
    }
    for key, expected in cfg_defaults.items():
        if key not in cfg:
            fail("report config is missing %r" % (key,))
        got = finite(cfg[key], "config." + key)
        if not _close_enough(got, float(expected), 1e-6):
            fail("report config %s=%.10g disagrees with gate threshold %.10g"
                 % (key, got, float(expected)))

    if "distill_rollback_bpc_tol" not in cfg:
        fail("report config is missing 'distill_rollback_bpc_tol'")
    distill_tol = finite(cfg["distill_rollback_bpc_tol"],
                         "config.distill_rollback_bpc_tol")
    if distill_tol < 0.0:
        fail("config.distill_rollback_bpc_tol is negative: %r" % (distill_tol,))

    # Cross-field consistency: a lie in one metric must not buy a false pass.
    if not _close_enough(m["bpc_gain"], m["base_bpc"] - m["student_bpc"]):
        fail("bpc_gain %.10g != base_bpc - student_bpc (%.10g)"
             % (m["bpc_gain"], m["base_bpc"] - m["student_bpc"]))
    if not _close_enough(m["bpc_gap"], m["student_bpc"] - m["teacher_bpc"]):
        fail("bpc_gap %.10g != student_bpc - teacher_bpc (%.10g)"
             % (m["bpc_gap"], m["student_bpc"] - m["teacher_bpc"]))
    expected_delta = 0.0 if metrics["rollback_triggered"] else (
        m["merge_bpc"] - m["base_bpc"])
    if not _close_enough(m["merge_bpc_delta"], expected_delta):
        fail("merge_bpc_delta %.10g != %.10g"
             % (m["merge_bpc_delta"], expected_delta))

    # Distillation rollback consistency: a warm-started student that regressed
    # past its post-merge baseline must have been restored bit-exactly.
    if not _close_enough(m["distill_bpc_delta"],
                         m["student_bpc"] - m["merge_bpc"]):
        fail("distill_bpc_delta %.10g != student_bpc - merge_bpc (%.10g)"
             % (m["distill_bpc_delta"], m["student_bpc"] - m["merge_bpc"]))
    if m["distill_rollback_restored"]:
        if not _close_enough(m["student_bpc"], m["merge_bpc"]):
            fail("distill_rollback_restored=true but student_bpc %.10g != "
                 "merge_bpc %.10g" % (m["student_bpc"], m["merge_bpc"]))
    elif m["distill_rollback_triggered"]:
        fail("distill_rollback_triggered=true but "
             "distill_rollback_restored=false")
    if m["distill_rollback_bytes_differ"] != 0:
        fail("distillation rollback differed by %d bytes"
             % m["distill_rollback_bytes_differ"])
    if m["student_bpc"] > m["merge_bpc"] + distill_tol + 1e-9:
        fail("student_bpc %.10g regressed past merge_bpc %.10g + "
             "distill_rollback_bpc_tol %.10g"
             % (m["student_bpc"], m["merge_bpc"], distill_tol))

    # Hard numeric thresholds (strict; never warn).
    if m["bpc_gain"] < args.min_bpc_gain:
        fail("bpc_gain %.6f < %.6f" % (m["bpc_gain"], args.min_bpc_gain))
    if m["bpc_gap"] > args.max_bpc_gap:
        fail("bpc_gap %.6f > %.6f" % (m["bpc_gap"], args.max_bpc_gap))
    if m["teacher_agreement"] < args.min_teacher_agreement:
        fail("teacher_agreement %.6f < %.6f"
             % (m["teacher_agreement"], args.min_teacher_agreement))
    if m["cont_accuracy"] < args.min_cont_accuracy:
        fail("cont_accuracy %.6f < %.6f" % (m["cont_accuracy"], args.min_cont_accuracy))
    if m["merge_bpc_delta"] > args.max_merge_bpc_delta:
        fail("merge_bpc_delta %.6f > %.6f"
             % (m["merge_bpc_delta"], args.max_merge_bpc_delta))
    if m["max_bn2"] > args.bn2_max:
        fail("max_bn2 %.6f > %.6f" % (m["max_bn2"], args.bn2_max))
    if m["nan_inf_count"] != 0:
        fail("nan_inf_count %r != 0" % (m["nan_inf_count"],))
    if m["eval_tokens"] < args.eval_tokens:
        fail("eval_tokens %r < %r" % (m["eval_tokens"], args.eval_tokens))
    if m["donors_absorbed"] < args.donors:
        fail("donors_absorbed %r < %r" % (m["donors_absorbed"], args.donors))
    if m["steps_run"] <= 0:
        fail("steps_run %r <= 0" % (m["steps_run"],))
    if m["rollback_bytes_differ"] != 0:
        fail("rollback restored %r weights with %r differing bytes"
             % (m["rollback_restored"], m["rollback_bytes_differ"]))
    if m["rollback_restored"] is not True:
        fail("rollback_restored is not true")

    sniff = doc.get("sniff")
    if not isinstance(sniff, dict):
        fail("report is missing sniff object")
    sniff_regress = report_metric(doc, "sniff", "max_regress_pp")
    if sniff_regress > args.max_sniff_regress_pp:
        fail("sniff max_regress_pp %.6f > %.6f"
             % (sniff_regress, args.max_sniff_regress_pp))
    for phase in ("before", "after"):
        values = sniff.get(phase)
        if not isinstance(values, dict):
            fail("sniff is missing object %r" % (phase,))
        for family in ("D10", "D11", "D12"):
            if family not in values:
                fail("sniff.%s is missing %s" % (phase, family))
            finite(values[family], "sniff.%s.%s" % (phase, family))

    fixtures = doc.get("fixtures")
    if not isinstance(fixtures, dict):
        fail("report is missing fixtures object")
    required_fixtures = (
        "bf16_roundtrip_ok", "f16_roundtrip_ok", "wrong_shape_rejected",
        "nan_logit_rejected", "missing_shard_rejected",
        "poisoned_rollback_triggered", "poisoned_rollback_restored",
        "planted_rollback_triggered", "planted_rollback_restored",
        "planted_geo_absorption_exercised", "planted_pre_rollback_regressed",
    )
    for key in required_fixtures:
        if key not in fixtures:
            fail("report is missing fixture %r" % (key,))
        if fixtures[key] is not True:
            fail("fixture %s did not pass (got %r)" % (key, fixtures[key]))
    for key in ("poisoned_rollback_bytes_differ", "planted_rollback_bytes_differ"):
        if key not in fixtures:
            fail("report is missing fixture %s" % key)
        diff = fixtures[key]
        if isinstance(diff, bool) or not isinstance(diff, int):
            fail("%s is not an integer: %r" % (key, diff))
        if diff != 0:
            fail("%s differed by %d bytes" % (key, diff))

    print("PASS wizard_distill_gate[report]: donors=%d eval_tokens=%d "
          "bpc_gain=%.4f bpc_gap=%.4f agreement=%.4f cont=%.4f "
          "merge_delta=%.4f max_bn2=%.4f sniff_regress_pp=%.4f" % (
              m["donors_absorbed"], m["eval_tokens"], m["bpc_gain"],
              m["bpc_gap"], m["teacher_agreement"], m["cont_accuracy"],
              m["merge_bpc_delta"], m["max_bn2"], sniff_regress))
    return 0


def _synthetic_report(base_bpc, merge_bpc, student_bpc, teacher_bpc,
                      distill_triggered, distill_restored,
                      distill_delta=None, distill_bytes_differ=0):
    if distill_delta is None:
        distill_delta = student_bpc - merge_bpc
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
            "base_bpc": base_bpc,
            "merge_bpc": merge_bpc,
            "student_bpc": student_bpc,
            "teacher_bpc": teacher_bpc,
            "bpc_gain": base_bpc - student_bpc,
            "bpc_gap": student_bpc - teacher_bpc,
            "merge_bpc_delta": merge_bpc - base_bpc,
            "teacher_agreement": 0.75,
            "cont_accuracy": 0.80,
            "max_bn2": 0.5,
            "mean_kl": 0.1,
            "geo_loss": 0.01,
            "final_train_loss": 0.1,
            "eval_tokens": 500000,
            "eval_windows": 1000,
            "steps_run": 600,
            "donors_absorbed": 2,
            "graft_accepted": 2,
            "graft_rejected": 0,
            "nan_inf_count": 0,
            "rollback_triggered": False,
            "rollback_restored": True,
            "rollback_bytes_differ": 0,
            "distill_rollback_triggered": distill_triggered,
            "distill_rollback_restored": distill_restored,
            "distill_rollback_bytes_differ": distill_bytes_differ,
            "distill_bpc_delta": distill_delta,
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
            "planted_rollback_triggered": True,
            "planted_rollback_restored": True,
            "planted_rollback_bytes_differ": 0,
            "planted_geo_absorption_exercised": True,
            "planted_pre_rollback_regressed": True,
        },
    }


def _self_test_args():
    return argparse.Namespace(
        donors=2, eval_tokens=500000, min_bpc_gain=0.01, max_bpc_gap=0.25,
        min_teacher_agreement=0.50, min_cont_accuracy=0.55,
        max_merge_bpc_delta=0.02, bn2_max=0.80, max_sniff_regress_pp=0.50,
    )


def _validate_synthetic(doc) -> int:
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         encoding="utf-8")
    try:
        json.dump(doc, handle)
        handle.close()
        ns = _self_test_args()
        ns.report = handle.name
        with open(os.devnull, "w", encoding="utf-8") as sink:
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = sink, sink
            try:
                return validate_report_mode(ns)
            except SystemExit:
                return 1
            finally:
                sys.stdout, sys.stderr = old_out, old_err
    finally:
        try:
            os.unlink(handle.name)
        except OSError:
            pass


def run_self_test() -> int:
    healthy = _synthetic_report(3.0, 2.8, 2.5, 2.3, False, False)
    if _validate_synthetic(healthy) != 0:
        fail("self-test: healthy improving report was rejected")
    old_regression = _synthetic_report(4.8, 2.0109, 4.4133, 4.30,
                                       False, False)
    if _validate_synthetic(old_regression) == 0:
        fail("self-test: old unrolled-back 4.4133 regression was accepted")
    restored = _synthetic_report(4.8, 2.0109, 2.0109, 1.9, True, True)
    if _validate_synthetic(restored) != 0:
        fail("self-test: restored report was rejected")
    lying = _synthetic_report(4.8, 2.0109, 2.2, 1.9, True, True)
    if _validate_synthetic(lying) == 0:
        fail("self-test: report claiming restoration with a different BPC "
             "was accepted")
    print("PASS wizard_distill_gate[self-test]: planted 4.4133 regression "
          "rejected; restored report accepted")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wizard-native distillation gate")
    ap.add_argument("--bin", default="./wubu_wizard_train")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--curvature", type=float, default=0.5)
    ap.add_argument("--min-bpc-gain", type=float, default=None)
    ap.add_argument("--min-absorb-bpc-gain", type=float, default=0.0)
    ap.add_argument("--min-retention-bpc-gain", type=float, default=0.0)
    ap.add_argument("--bn2-max", type=float, default=None)
    ap.add_argument("--max-kl", type=float, default=0.10)
    ap.add_argument("--roundtrip-max-err", type=float, default=1e-6)
    ap.add_argument("--teacher-dtype", choices=("f32", "f16", "bf16"), default="f32")
    ap.add_argument("--self-test", action="store_true",
                    help="planted-failure self-test for the Gate X report validator and Gate AJ rollback reports")
    # Gate AJ: validate the JSON report emitted by `test_wizard_distill --gate`.
    ap.add_argument("--report", default=None)
    ap.add_argument("--donors", type=int, default=2)
    ap.add_argument("--eval-tokens", type=int, default=500000)
    ap.add_argument("--max-bpc-gap", type=float, default=0.25)
    ap.add_argument("--min-teacher-agreement", type=float, default=0.50)
    ap.add_argument("--min-cont-accuracy", type=float, default=0.55)
    ap.add_argument("--max-merge-bpc-delta", type=float, default=0.02)
    ap.add_argument("--max-sniff-regress-pp", type=float, default=0.50)
    args = ap.parse_args()

    if args.self_test:
        if args.min_bpc_gain is None:
            args.min_bpc_gain = 0.05
        if args.bn2_max is None:
            args.bn2_max = 0.80
        if args.min_retention_bpc_gain < 0.0:
            fail("--min-retention-bpc-gain must be >= 0")
        rc = self_test_train_report(args)
        if rc != 0:
            return rc
        return run_self_test()

    if args.report is not None:
        return validate_report_mode(args)

    if args.min_bpc_gain is None:
        args.min_bpc_gain = 0.05
    if args.bn2_max is None:
        args.bn2_max = 0.80

    exe = os.path.abspath(args.bin)
    if not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        fail("wizard train binary not executable: %s" % exe)

    work = args.work_dir or tempfile.mkdtemp(prefix="wubu_wizard_gate_")
    created = args.work_dir is None
    os.makedirs(work, exist_ok=True)
    teacher_path = os.path.join(work, "teacher.safetensors")
    ckpt_path = os.path.join(work, "student.wubu")
    report_path = os.path.join(work, "report.json")
    receipt_path = os.path.join(work, "receipt.json")
    trace_head = hashlib.sha256(b"wubu_wizard_gate_trace").hexdigest()
    common_flags = [
        "--teacher", teacher_path,
        "--steps", str(args.steps),
        "--seed", str(args.seed),
        "--curvature", repr(args.curvature),
        "--d-model", "32", "--layers", "2", "--heads", "4",
        "--d-ff", "64", "--ctx", "16", "--teacher-dim", "64",
        "--batch", "2", "--teacher-steps", "60", "--warmup", "10",
        "--lr", "0.003", "--lr-min", "0.001",
        "--min-bpc-gain", repr(args.min_bpc_gain),
        "--min-absorb-bpc-gain", repr(args.min_absorb_bpc_gain),
        "--min-retention-bpc-gain", repr(args.min_retention_bpc_gain),
        "--bn2-max", repr(args.bn2_max),
        "--max-kl", repr(args.max_kl),
        "--roundtrip-max-err", repr(args.roundtrip_max_err),
    ]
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

        tr = run([exe] + common_flags + [
            "--teacher-tensor", "model.embed_tokens.weight",
            "--save", ckpt_path,
            "--report", report_path,
            "--receipt", receipt_path,
            "--trace-head", trace_head,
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

        if not os.path.isfile(ckpt_path) or os.path.getsize(ckpt_path) <= 0:
            fail("checkpoint missing or empty: %s" % ckpt_path)
        args.expect_teacher_sha256 = sha256_file(teacher_path)
        args.expect_checkpoint_sha256 = sha256_file(ckpt_path)
        args.expect_trace_head = trace_head

        problems = validate_train_report(report, args)
        if problems:
            fail(problems[0])

        control_bpc = finite(report.get("control_bpc"), "control_bpc")
        base_bpc = finite(report.get("base_bpc"), "base_bpc")
        absorbed_bpc = finite(report.get("absorbed_bpc"), "absorbed_bpc")
        student_bpc = finite(report.get("student_bpc"), "student_bpc")
        bpc_gain = finite(report.get("bpc_gain"), "bpc_gain")
        absorb_gain = finite(report.get("absorb_bpc_gain"),
                             "absorb_bpc_gain")
        retention_gain = finite(report.get("retention_bpc_gain"),
                                "retention_bpc_gain")
        max_bn2 = finite(report.get("max_bn2"), "max_bn2")
        mean_kl = finite(report.get("mean_kl"), "mean_kl")
        rt_err = finite(report.get("roundtrip_max_err"), "roundtrip_max_err")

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

        # Receipt verification: the binary must recompute every digest from
        # the files on disk and print MATCH for the untouched artifacts.
        if not os.path.isfile(receipt_path):
            fail("missing training receipt: %s" % receipt_path)
        with open(receipt_path, "r", encoding="utf-8") as handle:
            receipt = json.load(handle, parse_constant=lambda t: (_ for _ in ()).throw(
                ValueError("non-finite JSON constant: " + t)))
        if receipt.get("schema") != "wubu_wizard_train":
            fail("unexpected receipt schema: %r" % (receipt.get("schema"),))
        if receipt.get("checkpoint_sha256") != args.expect_checkpoint_sha256:
            fail("receipt checkpoint_sha256 disagrees with the checkpoint file")
        if receipt.get("trace_head") != trace_head:
            fail("receipt trace_head disagrees with the verified trace head")

        verify_cmd = [exe, "--verify-receipt", receipt_path] + common_flags + [
            "--save", ckpt_path,
            "--trace-head", trace_head,
        ]
        vr = run(verify_cmd, os.path.join(work, "verify_receipt.log"))
        if vr.returncode != 0:
            fail("receipt verification failed (rc=%d): %s" %
                 (vr.returncode, (vr.stderr or vr.stdout).strip()))

        # Planted tampered checkpoint: verification must fail closed.
        tampered_path = ckpt_path + ".tampered"
        with open(ckpt_path, "rb") as src:
            raw = bytearray(src.read())
        raw[len(raw) // 2] ^= 0x01
        with open(tampered_path, "wb") as dst:
            dst.write(raw)
        tv = run([exe, "--verify-receipt", receipt_path] + common_flags + [
            "--save", tampered_path,
            "--trace-head", trace_head,
        ], os.path.join(work, "verify_tampered.log"))
        if tv.returncode == 0:
            fail("receipt gate accepted a tampered checkpoint file")
        os.remove(tampered_path)

        print("PASS wizard_distill_gate: steps=%d control_bpc=%.4f "
              "base_bpc=%.4f absorbed_bpc=%.4f student_bpc=%.4f "
              "gain=%.4f absorb_gain=%.4f retention_gain=%.4f max_bn2=%.4f "
              "mean_kl=%.4f roundtrip_err=%.2e byte_exact_reload=true "
              "receipt=MATCH checkpoint_sha256=%s" %
              (args.steps, control_bpc, base_bpc, absorbed_bpc, student_bpc,
               bpc_gain, absorb_gain, retention_gain, max_bn2, mean_kl, rt_err,
               args.expect_checkpoint_sha256[:16]))
        return 0
    finally:
        if created:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
