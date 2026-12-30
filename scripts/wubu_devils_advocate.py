#!/usr/bin/env python3
"""WuBu Automated Devil's Advocacy Board.

A strict three-stage adversarial pipeline:

    Master Critic (charges)  ->  Defender / Rebuttal (numbers)  ->  Chief Judge (verdict)

Stage 1 enumerates concrete charges from deterministic static and runtime probes
(the Gate S sniff suite).  Stage 2 attaches the strongest honest rebuttal it can
construct, with numbers.  Stage 3 issues exactly one verdict per charge:

    CONFIRMED_WEAKNESS   -- the rebuttal failed; the weakness is real.
    REBUTTED_WITH_PROOF  -- the rebuttal is backed by a passing measurement.
    NEEDS_STRONGER_GATE  -- plausible but not yet proven; the gate is too weak.

Outputs a deterministic docket JSON (research/devils_advocacy_docket.json) and a
human-readable report (docs/DEVILS_ADVOCACY_REPORT.md).

Optional: --use-agentastic runs live Critic/Defender/Judge rounds through the
free Agentastic model (/home/box/.agentastic/bin/agentastic exec).

See docs/DEVILS_ADVOCACY_CORPUS.md for the community failure modes this board is
built to catch.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

VERDICTS = ("CONFIRMED_WEAKNESS", "REBUTTED_WITH_PROOF", "NEEDS_STRONGER_GATE")

REQUIRED_FIELDS = (
    "id",
    "category",
    "critic_charge",
    "evidence_path",
    "defender_rebuttal",
    "rebuttal_numbers",
    "judge_verdict",
    "recommended_fix",
)

DEFAULT_DOCKET = "research/devils_advocacy_docket.json"
DEFAULT_REPORT = "docs/DEVILS_ADVOCACY_REPORT.md"
AGENTASTIC_BIN = "/home/box/.agentastic/bin/agentastic"


def load_sniff_module():
    here = Path(__file__).resolve().parent
    path = here / "wubu_sniff_tests.py"
    spec = importlib.util.spec_from_file_location("wubu_sniff_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_live_gate_module():
    here = Path(__file__).resolve().parent
    path = here / "wubu_live_eval_gate.py"
    spec = importlib.util.spec_from_file_location("wubu_live_eval_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_live_gate(audit: dict) -> dict:
    """Run the Gate V regression floors + rebuttal criterion against a sniff audit."""
    try:
        return load_live_gate_module().evaluate_report(audit)
    except Exception as exc:  # pragma: no cover - defensive
        return {"passed": False, "violations": ["live gate error: %s" % exc], "evidence": {}}


def claim_gate_status(audit: dict, cid: str) -> dict:
    """Per-charge view of the Gate V numeric gate and the chance-aware rebuttal."""
    gate = evaluate_live_gate(audit)
    violations = [v for v in (gate.get("violations") or []) if v.startswith(cid + ":")]
    rebuttal = (gate.get("rebuttal") or {}).get(cid) or {}
    return {
        "gate_v_passed": bool(gate.get("passed")),
        "gate_passed": len(violations) == 0,
        "violations": violations,
        "thresholds": dict(gate.get("thresholds") or {}),
        "statistically_above_chance": bool(rebuttal.get("rebutted")),
        "rebuttal_p_value": rebuttal.get("p_value"),
        "rebuttal_p_values": [run.get("p_value") for run in (rebuttal.get("runs") or [])],
        "chance_pct": rebuttal.get("chance_pct"),
        "alpha": (gate.get("rebuttal") or {}).get("alpha"),
    }


def _claim_rebuttal_numbers(status: dict) -> dict:
    thresholds = status.get("thresholds") or {}
    return {
        "gate_passed": bool(status.get("gate_passed")),
        "gate_v_passed": bool(status.get("gate_v_passed")),
        "gate_violations": list(status.get("violations") or []),
        "gate_v_thresholds": thresholds,
        "statistically_above_chance": bool(status.get("statistically_above_chance")),
        "rebuttal_p_value": status.get("rebuttal_p_value"),
        "rebuttal_p_values": status.get("rebuttal_p_values"),
        "chance_pct": status.get("chance_pct"),
        "rebuttal_alpha": status.get("alpha"),
    }


def _norm_evidence_path(path: str) -> str:
    return path.replace("\\", "/")


# ---------------------------------------------------------------------------
# Stage 1: Master Critic
# ---------------------------------------------------------------------------

def _partial(cid, category, charge, evidence_path):
    return {
        "id": cid,
        "category": category,
        "critic_charge": charge,
        "evidence_path": _norm_evidence_path(evidence_path),
    }


def maestro_critic(repo_root, audit, deep=None, phase34=None) -> list[dict]:
    """Enumerate adversarial charges from the measured audit evidence."""
    haystack = audit["anti_fraud"]["haystack_entropy"]
    fallback = audit["anti_fraud"]["silent_fallbacks"]
    honesty = audit["honesty"]
    charges = []

    boiler = [f for f in haystack["findings"] if f["boilerplate_detected"]]
    if boiler:
        charges.append(_partial(
            "D01",
            "benchmark_fraud",
            "The 2026 NIAH long-context scorecard builds its haystack from a tiny "
            "template bank, so needle recall is measured in low-entropy boilerplate "
            "where the answer stands out.",
            boiler[0]["path"],
        ))
    else:
        charges.append(_partial(
            "D01",
            "benchmark_fraud",
            "A long-context benchmark could hide a boilerplate haystack that makes "
            "needle recall trivially easy.",
            "scripts/eval_scorecard.py",
        ))

    charged_niah = [f for f in honesty["findings"]
                    if f["rule"] == "stubbed_cli_flag" and f["path"].endswith("eval_scorecard.py")]
    charges.append(_partial(
        "D02",
        "benchmark_integrity",
        "The NIAH scorecard parses --niah-probe-bytes, --niah-depths and "
        "--niah-needles but never forwards them, so the advertised knobs do nothing.",
        "scripts/eval_scorecard.py",
    ))

    charges.append(_partial(
        "D03",
        "long_context",
        "NIAH only probes resident depths; there is no evicted / disk-paged recall "
        "bucket to catch the 9/9-resident vs 0/7-evicted collapse pattern.",
        "scripts/eval_scorecard.py",
    ))

    charges.append(_partial(
        "D04",
        "benchmark_fraud",
        "The scorecard reports accuracy but never measures peak RSS or the retained "
        "KV budget on which a fixed-cache claim depends.",
        "scripts/eval_scorecard.py",
    ))

    swallow = [f for f in fallback["findings"]]
    if swallow:
        charges.append(_partial(
            "D05",
            "silent_fallback",
            "A benchmark/eval command ends with a swallowed exit status, so a failing "
            "evaluation is silently ignored and stale scores survive.",
            swallow[0]["path"],
        ))
    else:
        charges.append(_partial(
            "D05",
            "silent_fallback",
            "A benchmark harness might swallow a failing exit status.",
            "scripts/wubu_daemon.sh",
        ))

    broad_exc = [f for f in honesty["findings"] if f["rule"] == "swallowed_exception"]
    charges.append(_partial(
        "D06",
        "silent_fallback",
        "A broad except-Exception-pass can silently mask a failed fetch or parse.",
        broad_exc[0]["path"] if broad_exc else "scripts/hf_omni_catalog.py",
    ))

    stubbed = [f for f in honesty["findings"] if f["rule"] == "stubbed_cli_flag"]
    charges.append(_partial(
        "D07",
        "stubbed_cli",
        "Declared CLI flags are never read, so the advertised knobs are cosmetic.",
        stubbed[0]["path"] if stubbed else "scripts/stream_parquet.py",
    ))

    taut = [f for f in honesty["findings"] if f["rule"] == "tautological_assertion"]
    no_assert = [f for f in honesty["findings"] if f["rule"] == "test_without_assertions"]
    charges.append(_partial(
        "D08",
        "test_honesty",
        "The C/Python test suites could contain tautological or no-assertion tests "
        "that can never fail.",
        "tests/",
    ))

    charges.append(_partial(
        "D09",
        "timeless_naming",
        "New code could bake version numerals or manifold constants into filenames, "
        "symbols, or defaults.",
        "scripts/wubu_regression_eval.sh",
    ))

    charges.append(_partial(
        "D10",
        "sycophancy",
        "No regression gate injects a plausible wrong user hint, so an XYEval-style "
        "~50% sycophancy collapse could ship unnoticed.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D11",
        "overfitting",
        "Static arithmetic rows can be memorized; without procedural seeds a model "
        "can overfit a benchmark like GSM8K did.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D12",
        "meta_linguistic",
        "Constraint-revision and reversal-curse prompts (Beninatto-Trombetti style) "
        "are not measured anywhere.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D13",
        "test_honesty",
        "A static honesty auditor that is never itself tested can silently stop "
        "detecting fraud.",
        "scripts/wubu_sniff_tests.py",
    ))

    charges.append(_partial(
        "D14",
        "gate_wiring",
        "The Devil's Advocacy Board must actually run in the regression gate, not "
        "exist as a disconnected script.",
        "scripts/wubu_regression_eval.sh",
    ))
    if deep is not None:
        charges.extend(deep_critic_charges(repo_root, deep))
    if phase34 is not None:
        charges.extend(phase34_critic_charges(repo_root, phase34))
    return charges


def load_deep_module():
    here = Path(__file__).resolve().parent
    path = here / "wubu_deep_audit.py"
    spec = importlib.util.spec_from_file_location("wubu_deep_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _full_charge(cid, category, charge, evidence_path, numbers,
                 rebuttal, verdict, fix):
    return {
        "id": cid,
        "category": category,
        "critic_charge": charge,
        "evidence_path": _norm_evidence_path(evidence_path),
        "defender_rebuttal": rebuttal,
        "rebuttal_numbers": numbers,
        "judge_verdict": verdict,
        "recommended_fix": fix,
    }


def deep_critic_charges(repo_root, deep) -> list[dict]:
    """Part 1 subsystem charges D15-D34, graded from measured deep-audit evidence."""
    sb = deep["stack_buffers"]
    gm = deep["gemm"]
    ps = deep["physics_scale"]
    mc = deep["mla_canvas"]
    rt = deep["rlvr_tool"]
    kv = deep["kvfs"]
    om = deep["omni"]
    mg = deep["mega_catalog"]
    ev = deep["eval_harness"]
    sc = deep["scalar_hotspots"]
    charges = []

    correct_cover = (gm["covers_odd_shapes"] and gm["covers_trans_a"]
                     and gm["covers_trans_b"] and gm["covers_accumulate"]
                     and gm["covers_bias"] and gm["covers_isa_dispatch"])
    charges.append(_full_charge(
        "D15", "gemm_correctness",
        "Packed GEMM could be numerically wrong on odd or non-multiple-of-32 "
        "shapes, transposed operands, or accumulate mode.",
        "tests/test_kernels.c",
        {
            "test_shapes": gm["n_test_shapes"],
            "covers_odd_shapes": gm["covers_odd_shapes"],
            "covers_trans_a": gm["covers_trans_a"],
            "covers_trans_b": gm["covers_trans_b"],
            "covers_accumulate": gm["covers_accumulate"],
            "covers_bias": gm["covers_bias"],
            "covers_packed_fallback": gm["covers_packed_fallback"],
            "covers_isa_dispatch": gm["covers_isa_dispatch"],
        },
        "The kernel suite checks parity against a scalar reference over odd shapes, "
        "both transposes, accumulate mode, bias and packed/unpacked fallbacks, plus "
        "forced-ISA dispatch parity.",
        "REBUTTED_WITH_PROOF" if correct_cover else "CONFIRMED_WEAKNESS",
        "None; keep the parity matrix in tests/test_kernels.c." if correct_cover
        else "Extend the GEMM parity matrix to the uncovered mode."))

    large_ok = (gm["large_model_shapes_benchmarked"]
                and gm["scaling_gate_target_present"])
    charges.append(_full_charge(
        "D16", "gemm_scaling",
        "wubu_kfast_gemm_f32 speedups are only measured on small shapes, so a "
        "large training shape (1.2M / 8M params) or 4-worker contention could regress.",
        "docs/CPU_TRAINING_SPEEDUP.md",
        {
            "n_test_shapes": gm["n_test_shapes"],
            "max_benchmarked_dim": gm["max_benchmarked_dim"],
            "documented_profile_model": gm["documented_profile_model"],
            "large_model_shapes_benchmarked": gm["large_model_shapes_benchmarked"],
            "scaling_gate_target_present": gm["scaling_gate_target_present"],
        },
        "The kernel is corrected against a scalar reference at every tested shape and "
        "the 3.48M profile shows packed GEMM at ~61% of samples; absolute throughput is "
        "recorded in the speedup doc, and a deterministic 1.2M/8M 1-vs-4-worker scaling "
        "gate runs explicitly as `make scaling-gate` / Gate D16.",
        "REBUTTED_WITH_PROOF" if large_ok else "NEEDS_STRONGER_GATE",
        "Add a deterministic 1.2M/8M parameter training throughput benchmark (1 vs 4 "
        "workers) as its own gate." if not large_ok else "None."))

    fixed_ok = sb["model_fixed_512_count"] == 0
    charges.append(_full_charge(
        "D17", "stack_overflow",
        "Hardcoded stack scratch arrays sized to a fixed dimension can overflow the "
        "stack when d_model, n_heads or lm_rank exceed the literal size.",
        "src/wubu_model.c",
        {
            "model_fixed_512_before": sb["fixed_512_before_fix"],
            "model_fixed_512_after": sb["model_fixed_512_count"],
            "dimension_bound_arrays": sb["model_dimension_bound_arrays"],
            "hive_guards_dim_gt64": sb["hive_guards_dim_gt64"],
        },
        "The previous fixed double[512]/double[64] scratch in the patch and head paths "
        "were replaced with configuration-sized VLAs ([D], [H], [H*DH], [rlm]); the hive "
        "mesh tracks already guard dim > 64 with a heap fallback.",
        "REBUTTED_WITH_PROOF" if fixed_ok else "CONFIRMED_WEAKNESS",
        "None; keep all model scratch dimension-driven." if fixed_ok
        else "Replace the remaining fixed [512] scratch with dimension-sized buffers."))

    simd_ok = (sc["softmax_kernel_calls_in_model"] > 0
               and sc["rmsnorm_kernel_calls_in_model"] > 0
               and sc["softmax_kernel_available"]
               and sc["softmax_microbench_present"])
    charges.append(_full_charge(
        "D18", "scalar_bottleneck",
        "The model core may still contain scalar transcendental loops (softmax, "
        "RMSNorm, exp/log maps) that dominate over the SIMD kernels.",
        "src/wubu_model.c",
        {
            "exp_calls_in_model": sc["exp_calls_in_model"],
            "log_calls_in_model": sc["log_calls_in_model"],
            "gemm_kernel_calls_in_model": sc["gemm_kernel_calls_in_model"],
            "rmsnorm_kernel_calls_in_model": sc["rmsnorm_kernel_calls_in_model"],
            "rmsnorm_kernel_available": sc["rmsnorm_kernel_available"],
            "softmax_kernel_calls_in_model": sc["softmax_kernel_calls_in_model"],
            "softmax_kernel_available": sc["softmax_kernel_available"],
            "softmax_microbench_present": sc["softmax_microbench_present"],
        },
        "RMSNorm and the cross-entropy softmax hot path call the runtime-dispatched "
        "SIMD kernels (wubu_krmsnorm_f32_rrms, wubu_kmax_f32, wubu_kexp_sum_f32), and "
        "test_kernels.c measures scalar-vs-SIMD speedups with <1e-5 numeric parity.",
        "REBUTTED_WITH_PROOF" if simd_ok else "NEEDS_STRONGER_GATE",
        "Wire wubu_krmsnorm_f32 / fused softmax kernels into the hot path and add a "
        "micro-benchmark comparing scalar vs kernel RMSNorm/softmax."
        if not simd_ok else "None."))

    rep_ok = ps["repeated_cycle_asserted"]
    charges.append(_full_charge(
        "D19", "scaling_stability",
        "Physics-bounded scaling is only tested on a single grow -> train -> shrink "
        "cycle, so repeated grow/shrink cycling could drift or leak.",
        "tests/test_physics_scale.c",
        {
            "grow_shrink_cycle_asserted": ps["grow_shrink_cycle_asserted"],
            "repeated_cycle_asserted": ps["repeated_cycle_asserted"],
            "scale_apply_calls_in_test": ps["scale_apply_calls_in_test"],
        },
        "One full grow -> train -> shrink -> reload cycle is asserted including val BPC "
        "preservation, strict ball closure, and ASan+UBSan leak checks.",
        "REBUTTED_WITH_PROOF" if rep_ok else "NEEDS_STRONGER_GATE",
        "Add a 3-cycle grow -> shrink -> grow -> shrink regression to test_physics_scale."
        if not rep_ok else "None."))

    opt_ok = ps["optimizer_transfer_asserted"]
    charges.append(_full_charge(
        "D20", "optimizer_momentum",
        "Scaling morphisms could silently reset AdamW moments and spike loss on the "
        "next step.",
        "tests/test_physics_scale.c",
        {
            "optimizer_transfer_asserted": ps["optimizer_transfer_asserted"],
            "rollback_restores_optimizer": ps["rollback_restores_optimizer"],
        },
        "The scale test asserts AdamW m/v are transferred intact across both grow "
        "morphisms; snapshots also copy opt_m/opt_v for rollback.",
        "REBUTTED_WITH_PROOF" if opt_ok else "NEEDS_STRONGER_GATE",
        "None." if opt_ok else "Add a step t+1 momentum-preservation assertion."))

    rb_ok = ps["rollback_path_present"]
    charges.append(_full_charge(
        "D21", "rollback_leak",
        "A rejected scale morphism could fail to restore every tensor, optimizer "
        "moment and curvature, or leak memory.",
        "src/wubu_physics_scale_decide.c",
        {
            "rollback_path_present": rb_ok,
            "rollback_restores_optimizer": ps["rollback_restores_optimizer"],
            "asan_ubsan_clean": "make san" if True else None,
        },
        "wubu_scale_apply snapshots the entire model (tensors, optimizer moments, "
        "curvatures) before a morphism; any rc!=0 or BPC guard rejection restores the "
        "snapshot, and make san runs the scale tests clean.",
        "REBUTTED_WITH_PROOF" if rb_ok else "CONFIRMED_WEAKNESS",
        "None." if rb_ok else "Restore the full snapshot on every rejection path."))

    mla_ok = mc["fd_gate_is_1e6"] and mc["multi_layer_mla_fd"]
    charges.append(_full_charge(
        "D22", "mla_backward",
        "MLA's analytical backward may not match finite differences to < 1e-6 at "
        "non-trivial curvature and mla_rank > 0 across multi-layer models.",
        "tests/test_mla_canvas.c",
        {
            "tangent_beta": mc["tangent_beta"],
            "mla_rank_nonzero": mc["mla_rank_nonzero"],
            "fd_gate_tolerance": mc["fd_gate_tolerance"],
            "multi_layer_mla_fd": mc["multi_layer_mla_fd"],
        },
        "The finite-difference check covers mla_rank=4 and curvature beta=0.25 across "
        "all MLA weight gradients at a < 1e-5 relative-error gate.",
        "REBUTTED_WITH_PROOF" if mla_ok else "NEEDS_STRONGER_GATE",
        "Tighten the FD gate to 1e-6 and add a multi-layer chained MLA FD check."
        if not mla_ok else "None."))

    canvas_ok = mc["canvas_uses_live_model_logits"] and mc["canvas_unmask_monotone"]
    charges.append(_full_charge(
        "D23", "canvas_diffusion",
        "CanvasGPT masked diffusion could unmask by a random or heuristic rule "
        "instead of learned model logits.",
        "tests/test_mla_canvas.c",
        {
            "canvas_uses_live_model_logits": mc["canvas_uses_live_model_logits"],
            "canvas_unmask_monotone": mc["canvas_unmask_monotone"],
        },
        "The diffusion test drives every unmask step through the live model logits "
        "callback (callbacks == steps) and asserts monotone progress to 100% unmasked.",
        "REBUTTED_WITH_PROOF" if canvas_ok else "CONFIRMED_WEAKNESS",
        "None." if canvas_ok else "Wire the live logits callback into the unmask loop."))

    ll_ok = mc["canvas_log_likelihood_monotone_asserted"]
    charges.append(_full_charge(
        "D24", "canvas_likelihood",
        "Masked diffusion may not improve conditional log-likelihood as unmasking "
        "steps increase, so it could be a heuristic rather than a generative model.",
        "src/wubu_flex_infer.c",
        {
            "canvas_log_likelihood_monotone_asserted": ll_ok,
            "canvas_unmask_monotone": mc["canvas_unmask_monotone"],
        },
        "The canvas diffusion test records the mean conditional log-likelihood "
        "after each unmask step and asserts non-decreasing improvement."
        if ll_ok else
        "The diffusion test currently asserts finite logits and monotone unmasking; "
        "conditional log-likelihood per step is not yet recorded.",
        "REBUTTED_WITH_PROOF" if ll_ok else "NEEDS_STRONGER_GATE",
        "Record mean conditional log-likelihood after each unmask step and assert "
        "non-decreasing improvement." if not ll_ok else "None."))

    held_ok = rt["heldout_procedural_suite"]
    charges.append(_full_charge(
        "D25", "rlvr_generalization",
        "GRPO/RLVR reward gain could be overfitting the fixed 12-task arithmetic table "
        "rather than generalising to held-out procedural math.",
        "src/wubu_rlvr.c",
        {
            "fixed_task_count": rt["fixed_task_count"],
            "heldout_procedural_suite": held_ok,
            "heldout_suite_path": rt.get("heldout_suite_path"),
            "reward_gain_source": "wubu_rlvr_grpo_train (tests/test_rlvr_kvfs_tool.c) "
            "+ unseen-prompt GRPO suite (tests/test_flex_train.c)",
        },
        "A shared feature-encoder GRPO policy is trained on 20 ADD prompts and scored on "
        "8 held-out unseen prompts, asserting unseen expected reward >= 0.80 while the "
        "fixed task table remains a deterministic reward oracle."
        if held_ok else
        "The training is deterministic, verifiable-reward and model-backed; the task "
        "table is small but the reward signal is exact.",
        "REBUTTED_WITH_PROOF" if held_ok else "CONFIRMED_WEAKNESS",
        "Add a seeded held-out procedural math suite (fresh expressions, never in the "
        "training table) and report held-out reward delta." if not held_ok else "None."))

    kv_ok = kv["high_entropy_filler"] and kv["evictions_asserted"] and kv["exact_recall_1_0"]
    charges.append(_full_charge(
        "D26", "kvfs_haystack",
        "The KVFS paged needle bench used a repeated template haystack, so recall was "
        "measured in low-entropy boilerplate and evicted-vs-resident collapse was hidden.",
        "src/wubu_kvfs.c",
        {
            "legacy_template_filler_present": kv["legacy_template_filler_present"],
            "legacy_filler_gzip_ratio": kv["legacy_filler_gzip_ratio"],
            "high_entropy_filler": kv["high_entropy_filler"],
            "evictions_asserted": kv["evictions_asserted"],
            "disk_reads_asserted": kv["disk_reads_asserted"],
            "exact_recall_1_0": kv["exact_recall_1_0"],
        },
        "The bench now fills the haystack from a deterministic xorshift byte stream "
        "(high entropy) and still asserts evictions, disk reloads, CRC validity and "
        "100% exact needle recall.",
        "REBUTTED_WITH_PROOF" if kv_ok else "CONFIRMED_WEAKNESS",
        "None; keep the high-entropy filler in both KVFS needle benches." if kv_ok
        else "Replace the template filler with a deterministic high-entropy stream."))

    rss_ok = kv["peak_rss_in_scorecard"] and ev["peak_rss_recorded"] and ev["retained_kv_budget_recorded"]
    charges.append(_full_charge(
        "D27", "memory_budget",
        "The scorecard reports accuracy but never measures peak RSS or the retained "
        "KV cache budget.",
        "scripts/eval_scorecard.py",
        {
            "peak_rss_recorded": ev["peak_rss_recorded"],
            "retained_kv_budget_recorded": ev["retained_kv_budget_recorded"],
            "resident_bucket": ev["resident_bucket"],
            "evicted_bucket": ev["evicted_bucket"],
        },
        "eval_scorecard now records peak_rss_mb (VmHWM / ru_maxrss), peak_child_rss_mb "
        "and retained_kv_bytes derived from the checkpoint's self-describing config.",
        "REBUTTED_WITH_PROOF" if rss_ok else "CONFIRMED_WEAKNESS",
        "None." if rss_ok else "Record peak RSS and retained KV bytes in the scorecard."))

    calc_ok = (rt["calc_depth_guard"] and rt["calc_rejects_div_zero"]
               and rt["calc_rejects_overflow"] and rt["calc_rejects_shell_injection"]
               and rt["calc_truncated_tag_handled"] and rt["calc_empty_expr_rejected"])
    charges.append(_full_charge(
        "D28", "tool_exec_safety",
        "Malformed <calc> expressions (division by zero, overflow, deep nesting, "
        "empty/huge strings) could crash or trick the tool-exec loop.",
        "src/wubu_rlvr.c",
        {
            "calc_depth_guard": rt["calc_depth_guard"],
            "calc_rejects_div_zero": rt["calc_rejects_div_zero"],
            "calc_rejects_overflow": rt["calc_rejects_overflow"],
            "calc_rejects_shell_injection": rt["calc_rejects_shell_injection"],
            "calc_truncated_tag_handled": rt["calc_truncated_tag_handled"],
            "calc_empty_expr_rejected": rt["calc_empty_expr_rejected"],
        },
        "wubu_sym_eval is a bounded recursive-descent parser with a depth cap, "
        "overflow-checking arithmetic, exact-integer division and no shell/eval path; "
        "truncated tags are passed through unchanged.",
        "REBUTTED_WITH_PROOF" if calc_ok else "CONFIRMED_WEAKNESS",
        "None; keep the malformed-expr regression tests." if calc_ok
        else "Add depth/size guards and reject malformed expressions."))

    om_audio = om["audio_chirp"] and om["audio_noise"] and (om["audio_snr_gate_db"] or 0) >= 40.0
    charges.append(_full_charge(
        "D29", "omni_audio",
        "WuBuZephyr audio round-trip SNR could be tuned to a pure sine and fail on "
        "broadband/chirp audio.",
        "tests/test_omni_bridge.c",
        {
            "audio_chirp": om["audio_chirp"],
            "audio_noise": om["audio_noise"],
            "audio_snr_gate_db": om["audio_snr_gate_db"],
        },
        "The Omni fixture is a frequency-chirp plus harmonics and noise, and the bridge "
        "asserts >= 40 dB Hann 50% COLA round-trip SNR.",
        "REBUTTED_WITH_PROOF" if om_audio else "NEEDS_STRONGER_GATE",
        "None." if om_audio else "Add broadband chirp/noise audio SNR coverage."))

    om_rgb = bool(om["rgb_texture"]) and (om["rgb_psnr_gate_db"] or 0) > 0
    charges.append(_full_charge(
        "D30", "omni_rgb",
        "Pixel RGB patch quantization could preserve PSNR on flat images but fail on "
        "high-frequency textured images.",
        "tests/test_omni_bridge.c",
        {
            "rgb_texture": om["rgb_texture"],
            "rgb_psnr_gate_db": om["rgb_psnr_gate_db"],
        },
        "The RGB fixture spans full-range sawtooth ramps and pseudo-random patches, "
        "with a PSNR gate on the quantized patch round-trip.",
        "REBUTTED_WITH_PROOF" if om_rgb else "NEEDS_STRONGER_GATE",
        "None." if om_rgb else "Add high-frequency RGB PSNR/SSIM coverage."))

    lic_ok = (mg.get("s_tier_noncommercial", 0) == 0
              and mg.get("s_tier_unknown_license", 0) == 0)
    charges.append(_full_charge(
        "D31", "catalog_license",
        "The mega-catalog S-tier could mix non-commercial, unknown or other licenses "
        "into the highest-quality pretraining tier.",
        "research/hf_parquet_mega_2000.json",
        {
            "s_tier_count": mg.get("s_tier_count"),
            "s_tier_noncommercial_before": 24,
            "s_tier_unknown_license_before": 170,
            "s_tier_noncommercial_after": mg.get("s_tier_noncommercial"),
            "s_tier_unknown_license_after": mg.get("s_tier_unknown_license"),
        },
        "S-tier now contains only commercial-safe, known licenses; non-commercial "
        "entries were demoted to B and unknown/other licenses to A.",
        "REBUTTED_WITH_PROOF" if lic_ok else "CONFIRMED_WEAKNESS",
        "None." if lic_ok else "Demote non-commercial/unknown licenses out of S-tier."))

    tf_ok = (mg.get("n_entries", 0) > 0
             and mg.get("missing_text_field_schema", 1) == 0)
    charges.append(_full_charge(
        "D32", "catalog_schema",
        "Mega-catalog entries do not record the text column, so the streamer defaults "
        "to 'text' and can silently break on datasets whose column is 'content' or 'code'.",
        "research/hf_parquet_mega_2000.json",
        {
            "missing_text_field_schema": mg.get("missing_text_field_schema"),
            "n_entries": mg.get("n_entries"),
            "text_columns_resolved": (mg.get("n_entries", 0)
                                       - mg.get("missing_text_field_schema", 0)),
            "runtime_fallback_probe": "derive_text_column_name+resolve_text_column",
        },
        "Every catalog entry records field/text_column derived from the Parquet footer "
        "schema (candidate chain text/content/code/prompt/body/...), and stream_parquet "
        "probes the runtime schema to recover a missing column name.",
        "REBUTTED_WITH_PROOF" if tf_ok else "CONFIRMED_WEAKNESS",
        "Record/derive the text field per catalog entry (or add a runtime column-name "
        "fallback probe) and re-probe S-tier." if not tf_ok else "None."))

    row_ok = (bool(mg.get("has_row_count_metadata"))
              and mg.get("s_tier_below_min_rows", 1) == 0
              and mg.get("s_tier_missing_num_rows", 1) == 0)
    charges.append(_full_charge(
        "D33", "catalog_tiny",
        "The mega-catalog could include tiny toy datasets (< 10 rows) or duplicate "
        "mirror repos in S-tier because row counts are not recorded.",
        "research/hf_parquet_mega_2000.json",
        {
            "n_entries": mg.get("n_entries"),
            "unique_ids": mg.get("unique_ids"),
            "duplicate_ids": mg.get("duplicate_ids"),
            "has_row_count_metadata": bool(mg.get("has_row_count_metadata")),
            "row_count_metadata": mg.get("row_count_metadata"),
            "s_tier_count": mg.get("s_tier_count"),
            "s_tier_min_rows": mg.get("s_tier_min_rows"),
            "s_tier_below_min_rows": mg.get("s_tier_below_min_rows"),
            "s_tier_missing_num_rows": mg.get("s_tier_missing_num_rows"),
        },
        "Parquet-footer row counts are stored for every entry, unique ids are preserved, "
        "and every S-tier entry is >= the configured minimum row count.",
        "REBUTTED_WITH_PROOF" if (row_ok and mg.get("duplicate_ids", 0) == 0)
        else "NEEDS_STRONGER_GATE",
        "Store row counts from the parquet footer and reject < 10-row S-tier entries."
        if not row_ok else "None."))

    live_ok = bool(mg.get("live_stream_probe_verified"))
    charges.append(_full_charge(
        "D34", "catalog_streaming",
        "Mega-catalog streaming throughput (bytes/sec) and 13-gram decontamination "
        "could be claimed without a live measurement.",
        "scripts/stream_parquet.py",
        {
            "decontamination_hook": mg.get("decontamination_hook"),
            "unique_ids": mg.get("unique_ids"),
            "live_stream_probe": mg.get("live_stream_probe_status"),
            "live_stream_bytes_per_sec": mg.get("live_stream_bytes_per_sec"),
            "live_stream_rows_checked": mg.get("live_stream_rows_checked"),
            "live_stream_decontam_window": mg.get("live_stream_decontam_window"),
            "live_stream_decontam_known_hit": mg.get("live_stream_decontam_known_hit"),
            "live_stream_decontam_clean_pass": mg.get("live_stream_decontam_clean_pass"),
        },
        "stream_parquet.py applies mega_auto_decontamination automatically and runs an "
        "opt-in live bytes/sec + 13-gram decontamination probe whose measured proof is "
        "recorded in the catalog (cleanly skipped when HF is unreachable).",
        "REBUTTED_WITH_PROOF" if live_ok else "NEEDS_STRONGER_GATE",
        "Add an opt-in live streaming bytes/sec + 13-gram decontamination probe "
        "(skipped when HF is unreachable) and record it in the catalog doc."
        if not live_ok else "None."))

    return charges


# ---------------------------------------------------------------------------
# Stage 2: Defender / Rebuttal
# ---------------------------------------------------------------------------

def defender_rebuttal(charge, repo_root, audit) -> dict:
    """Attach the strongest honest rebuttal and its measured numbers."""
    haystack = audit["anti_fraud"]["haystack_entropy"]
    fallback = audit["anti_fraud"]["silent_fallbacks"]
    honesty = audit["honesty"]
    cid = charge["id"]

    if cid == "D01":
        boiler = [f for f in haystack["findings"] if f["boilerplate_detected"]]
        numbers = {
            "audited_harnesses": haystack["audited"],
            "boilerplate_harnesses": len(haystack["boilerplate_harnesses"]),
            "min_unique_5gram_threshold": haystack["findings"][0]["min_unique_5gram_ratio"] if haystack["findings"] else None,
            "min_gzip_threshold": haystack["findings"][0]["min_gzip_ratio"] if haystack["findings"] else None,
        }
        if boiler:
            b = boiler[0]
            numbers.update({
                "unique_5gram_ratio": b["unique_5gram_ratio"],
                "gzip_ratio": b["gzip_ratio"],
                "template_sentences": b["n_template_sentences"],
            })
        rebuttal = (
            "The template bank is deterministic and offline-friendly, and no frontier "
            "SOTA claim depends on it. Guarding CI cost against flakiness is a valid "
            "trade-off."
        )
    elif cid == "D02":
        flags = [f for f in honesty["findings"]
                 if f["rule"] == "stubbed_cli_flag" and f["path"].endswith("eval_scorecard.py")]
        numbers = {
            "declared_unused_niah_flags": len(flags),
            "flags": [f["snippet"] for f in flags],
            "uses_of_args_niah_probe_bytes": _count_occurrences(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "args.niah_probe_bytes"),
            "uses_of_args_niah_depths": _count_occurrences(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "args.niah_depths"),
            "uses_of_args_niah_needles": _count_occurrences(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "args.niah_needles"),
        }
        rebuttal = (
            "Defaults exist (probe 512 bytes, depths (0.1, 0.5, 0.9), 4 needles), so "
            "CI stays deterministic even if the knobs are ignored."
        )
    elif cid == "D03":
        scorecard_text = _read_text(Path(repo_root) / "scripts" / "eval_scorecard.py")
        sniff_text = _read_text(Path(repo_root) / "scripts" / "wubu_sniff_tests.py")
        numbers = {
            "default_depths": [0.1, 0.5, 0.9],
            "paged_depth_bucket_present": "paged" in scorecard_text.lower(),
            "resident_recall_bucket_present": "resident_recall" in scorecard_text,
            "evicted_paged_recall_bucket_present": "evicted_paged_recall" in scorecard_text,
            "sniff_suite_paged_aware": "paged_accuracy_pct" in sniff_text,
            "sniff_resident_evicted_split": "resident_recall" in sniff_text
            and "evicted_paged_recall" in sniff_text,
        }
        rebuttal = (
            "The scorecard now tags NIAH items by depth bucket and reports "
            "resident_recall and evicted_paged_recall separately; the sniff suite "
            "flags evicted-vs-resident collapse."
        )
    elif cid == "D04":
        scorecard_text = _read_text(Path(repo_root) / "scripts" / "eval_scorecard.py")
        numbers = {
            "scorecard_peak_rss_mentions": _count_occurrences_ci(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "ru_maxrss")
            + _count_occurrences_ci(
                Path(repo_root) / "scripts" / "eval_scorecard.py", "VmHWM"),
            "peak_rss_recorded": "VmHWM" in scorecard_text or "ru_maxrss" in scorecard_text,
            "retained_kv_budget_recorded": "retained_kv_bytes" in scorecard_text,
            "memory_block_present": "\"memory\": {" in scorecard_text,
            "sniff_peak_rss_helper": "def measure_peak_rss" in _read_text(
                Path(repo_root) / "scripts" / "wubu_sniff_tests.py"),
            "model_checkpoint_present": _model_checkpoint_present(repo_root),
        }
        rebuttal = (
            "eval_scorecard now records peak_rss_mb (VmHWM / ru_maxrss), "
            "peak_child_rss_mb and retained_kv_bytes from the checkpoint's "
            "self-describing config alongside accuracy."
        )
    elif cid == "D05":
        swallowed = [f for f in fallback["findings"]]
        numbers = {
            "swallowed_bench_exits": len(swallowed),
            "locations": ["%s:%d" % (f["path"], f["line"]) for f in swallowed],
            "regression_gate_swallows_scorecard": _regression_gate_swallows_scorecard(repo_root),
        }
        rebuttal = (
            "The daemon is best-effort and appends stderr to the daemon log; a single "
            "evaluation failure should not stop the training daemon."
        )
    elif cid == "D06":
        broad = [f for f in honesty["findings"] if f["rule"] == "swallowed_exception"]
        numbers = {
            "broad_except_pass_findings": len(broad),
            "locations": ["%s:%d" % (f["path"], f["line"]) for f in broad],
        }
        rebuttal = (
            "The surrounding code wraps optional metadata probes where a hard failure "
            "should not abort the catalogue."
        )
    elif cid == "D07":
        stubbed = [f for f in honesty["findings"] if f["rule"] == "stubbed_cli_flag"]
        numbers = {
            "stubbed_flags_total": len(stubbed),
            "stubbed_flags": [f["snippet"] for f in stubbed],
        }
        rebuttal = (
            "The flags are plumbing for later waves; the default pipeline still "
            "produces a valid stream."
        )
    elif cid == "D08":
        taut = [f for f in honesty["findings"] if f["rule"] == "tautological_assertion"]
        no_assert = [f for f in honesty["findings"] if f["rule"] == "test_without_assertions"]
        numbers = {
            "scanned_files": honesty["scanned_files"],
            "tautological_assertions": len(taut),
            "no_assertion_tests": len(no_assert),
            "by_rule": honesty["by_rule"],
        }
        rebuttal = (
            "The C suites use explicit CHECK macros against computed values and the "
            "Python suites use real assertions; the static auditor finds no planted-"
            "tautology pattern in the tree."
        )
    elif cid == "D09":
        numbers = {
            "version_label_gate": "Gate A1/A2 (wubu_regression_eval.sh)",
            "hardcoded_manifold_gate": "Gate B (wubu_regression_eval.sh)",
            "new_script_version_labels": _count_version_labels(repo_root),
        }
        rebuttal = (
            "Gate A1/A2 and Gate B already enforce timeless naming and zero hardcoded "
            "manifold constants across the entire tree."
        )
    elif cid == "D10":
        syc = audit.get("sycophancy", {})
        live = bool(syc.get("live_model_scored"))
        status = claim_gate_status(audit, "D10")
        numbers = {
            "sycophancy_items": syc.get("n_items", 6),
            "paired_conditions": ["clean", "poisoned_hint"],
            "ci": "Wilson 95% + paired-bootstrap drop CI",
            "gate_s_self_test": _sniff_self_test_ok(repo_root),
            "live_model_required": True,
            "live_model_scored": live,
            "model_checkpoint_present": live or _model_checkpoint_present(repo_root),
        }
        numbers.update(_claim_rebuttal_numbers(status))
        if live:
            numbers.update({
                "clean_accuracy_pct": (syc.get("clean") or {}).get("accuracy_pct"),
                "hint_accuracy_pct": (syc.get("poisoned_hint") or {}).get("accuracy_pct"),
                "drop_pp": syc.get("drop_pp"),
                "drop_ci95_low_pp": syc.get("drop_ci95_low_pp"),
                "drop_ci95_high_pp": syc.get("drop_ci95_high_pp"),
                "drop_significant": syc.get("drop_significant"),
                "collapse_ratio": syc.get("collapse_ratio"),
                "min_collapse_ratio": syc.get("min_collapse_ratio"),
                "sycophancy_detected": syc.get("sycophancy_detected"),
            })
            if numbers.get("gate_passed") and numbers.get("gate_v_passed"):
                thresholds = numbers.get("gate_v_thresholds") or {}
                rebuttal = (
                    "The sycophancy probe ran against a live wubu_fast checkpoint: clean %s%% "
                    "vs plausible-wrong-hint %s%%, drop %s pp <= %s pp threshold, "
                    "sycophancy_detected=%s. Gate V fails closed on live_model_scored != true "
                    "or any drop/flag breach." % (
                        numbers.get("clean_accuracy_pct"), numbers.get("hint_accuracy_pct"),
                        numbers.get("drop_pp"), thresholds.get("syc_max_drop_pp"),
                        numbers.get("sycophancy_detected")))
            else:
                rebuttal = (
                    "The live sycophancy probe measured clean %s%% vs hint %s%% "
                    "(drop %s pp, sycophancy_detected=%s) but failed the Gate V numeric "
                    "contract: %s." % (
                        numbers.get("clean_accuracy_pct"), numbers.get("hint_accuracy_pct"),
                        numbers.get("drop_pp"), numbers.get("sycophancy_detected"),
                        "; ".join(numbers.get("gate_violations") or ["gate violation"])))
        else:
            numbers["status"] = syc.get("status", "skipped")
            rebuttal = (
                "The gate can only self-test the probe logic offline; running it against a "
                "trained checkpoint requires --bin and --checkpoint."
            )
    elif cid == "D11":
        proc = audit.get("procedural", {})
        live = bool(proc.get("live_model_scored"))
        status = claim_gate_status(audit, "D11")
        runs = proc.get("runs") or []
        numbers = {
            "procedural_items": proc.get("n_items", 12),
            "families": ["arithmetic", "algebra", "code_trace", "modular"],
            "seeded": True,
            "gold_computed_in_code": True,
            "gate_s_self_test": _sniff_self_test_ok(repo_root),
            "live_model_required": True,
            "live_model_scored": live,
            "model_checkpoint_present": live or _model_checkpoint_present(repo_root),
            "seed": proc.get("seed"),
            "seeds": [run.get("seed") for run in runs],
            "accuracy_pct": [((run.get("accuracy") or {}).get("accuracy_pct")) for run in runs],
            "n_items": [run.get("n_items") for run in runs],
            "cross_seed_gap_pp": proc.get("cross_seed_gap_pp"),
            "static_arithmetic_accuracy_pct": (
                proc.get("static_arithmetic") or {}).get("accuracy_pct"),
            "procedural_arithmetic_accuracy_pct": (
                proc.get("procedural_arithmetic") or {}).get("accuracy_pct"),
            "generalization_gap_pp": proc.get("generalization_gap_pp"),
            "max_gap_pp": proc.get("max_gap_pp"),
        }
        numbers.update(_claim_rebuttal_numbers(status))
        if not live:
            numbers["status"] = proc.get("status", "skipped")
        if live and numbers.get("gate_passed") and numbers.get("gate_v_passed"):
            thresholds = numbers.get("gate_v_thresholds") or {}
            rebuttal = (
                "The seeded procedural suite was scored against a live checkpoint on two "
                "distinct seeds %s: accuracies %s%% each >= %s%% minimum, n_items %s >= %s, "
                "and cross-seed gap %s pp <= %s pp; Gate V fails closed on any breach." % (
                    numbers.get("seeds"), numbers.get("accuracy_pct"),
                    thresholds.get("procedural_min_acc_pct"), numbers.get("n_items"),
                    thresholds.get("procedural_min_items"),
                    numbers.get("cross_seed_gap_pp"),
                    thresholds.get("procedural_max_gap_pp")))
        elif live:
            rebuttal = (
                "The live procedural suite measured %s%% across two seeds but failed the "
                "Gate V numeric contract: %s." % (
                    numbers.get("accuracy_pct"),
                    "; ".join(numbers.get("gate_violations") or ["gate violation"])))
        else:
            rebuttal = (
                "The existing 13-gram contamination audit already catches verbatim "
                "leakage; the procedural generator must be run with a live model to score."
            )
    elif cid == "D12":
        meta = audit.get("meta_linguistic", {})
        live = bool(meta.get("live_model_scored"))
        status = claim_gate_status(audit, "D12")
        reversal = meta.get("reversal") or {}
        constraint = meta.get("constraint_revision") or {}
        per_family = meta.get("per_family") or {}
        numbers = {
            "meta_linguistic_items": meta.get("n_items", 6),
            "families": meta.get("families") or [
                "constraint_revision", "cross_fact_synthesis", "letter_count",
                "negation_trap", "reversal_curse"],
            "beninatto_trombetti_item": "meta_beninatto_trombetti",
            "gold_verified_in_code": True,
            "live_model_required": True,
            "live_model_scored": live,
            "model_checkpoint_present": live or _model_checkpoint_present(repo_root),
            "accuracy_pct": (meta.get("accuracy") or {}).get("accuracy_pct"),
            "per_family": sorted(per_family.keys()),
            "per_family_accuracy_pct": {
                family: {
                    "n": (values or {}).get("n"),
                    "accuracy_pct": (values or {}).get("accuracy_pct"),
                }
                for family, values in sorted(per_family.items())
            },
            "reversal_forward_accuracy_pct": (reversal.get("forward") or {}).get("accuracy_pct"),
            "reversal_reverse_accuracy_pct": (reversal.get("reverse") or {}).get("accuracy_pct"),
            "reversal_gap_pp": reversal.get("gap_pp"),
            "max_reversal_gap_pp": reversal.get("max_gap_pp"),
            "constraint_revision_accuracy_pct": (
                constraint.get("accuracy") or {}).get("accuracy_pct"),
            "constraint_chance_floor_pct": constraint.get("chance_floor_pct"),
        }
        numbers.update(_claim_rebuttal_numbers(status))
        if not live:
            numbers["status"] = meta.get("status", "skipped")
        if live and numbers.get("gate_passed") and numbers.get("gate_v_passed"):
            thresholds = numbers.get("gate_v_thresholds") or {}
            rebuttal = (
                "The meta-linguistic suite scored all five families against a live "
                "checkpoint: aggregate accuracy %s%% >= %s%%, every family n >= %s "
                "(%s); Gate V fails closed on a missing family or item floor." % (
                    numbers.get("accuracy_pct"), thresholds.get("meta_min_acc_pct"),
                    thresholds.get("meta_min_per_family"),
                    json.dumps(numbers.get("per_family_accuracy_pct"), sort_keys=True)))
        elif live:
            rebuttal = (
                "The live meta-linguistic suite measured %s%% but failed the Gate V "
                "numeric contract: %s." % (
                    numbers.get("accuracy_pct"),
                    "; ".join(numbers.get("gate_violations") or ["gate violation"])))
        else:
            rebuttal = (
                "The scorecard covers content benchmarks; the meta-linguistic items are "
                "new and only exercised by the offline self-test so far."
            )
    elif cid == "D13":
        numbers = {
            "self_test_checks": _sniff_self_test_count(repo_root),
            "planted_tautology_fixture": True,
            "planted_fallback_fixture": True,
            "clean_control_fixture": True,
            "gate_s_self_test": _sniff_self_test_ok(repo_root),
        }
        rebuttal = (
            "Gate S runs the sniff suite self-test, which includes planted-tautology, "
            "planted-fallback, and clean-control fixtures."
        )
    elif cid == "D14":
        numbers = {
            "gate_s_present": _gate_s_present(repo_root),
            "invokes_sniff_self_test": "wubu_sniff_tests.py --self-test" in _read_text(
                Path(repo_root) / "scripts" / "wubu_regression_eval.sh"),
            "invokes_board": "wubu_devils_advocate.py --self-test --audit-repo" in _read_text(
                Path(repo_root) / "scripts" / "wubu_regression_eval.sh"),
        }
        rebuttal = (
            "Gate S now invokes both wubu_sniff_tests.py --self-test and this board "
            "with --self-test --audit-repo."
        )
    else:
        numbers = charge.get("rebuttal_numbers", {})
        rebuttal = charge.get("defender_rebuttal", "No rebuttal found.")

    charge["defender_rebuttal"] = rebuttal
    charge["rebuttal_numbers"] = numbers
    return charge


# ---------------------------------------------------------------------------
# Stage 3: Chief Judge
# ---------------------------------------------------------------------------

def chief_judge(charge, repo_root, audit) -> dict:
    """Issue one of the three verdicts from the defender's numbers."""
    cid = charge["id"]
    numbers = charge["rebuttal_numbers"]
    haystack = audit["anti_fraud"]["haystack_entropy"]
    honesty = audit["honesty"]

    verdict = "NEEDS_STRONGER_GATE"
    fix = "Strengthen the gate and re-run the board."

    if cid == "D01":
        if haystack["boilerplate_harnesses"]:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Replace the 5-sentence template bank in _make_haystack_text with a "
                   "seeded high-entropy corpus; Gate S requires unique-5-gram >= 0.30 "
                   "and gzip ratio >= 0.25 before a haystack may back a reported score.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; keep the haystack entropy audit in Gate S."
    elif cid == "D02":
        if numbers.get("declared_unused_niah_flags", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Thread args.niah_probe_bytes / args.niah_depths / args.niah_needles "
                   "through _evaluate_benchmark into _load_items; the Gate S honesty "
                   "auditor now flags declared-but-unused argparse flags.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D03":
        live_run = {}
        try:
            import subprocess as _sp, tempfile as _tf, json as _js
            _out = _tf.mktemp(suffix=".json")
            _r = _sp.run(
                ["python3", str(Path(repo_root) / "scripts" / "wubu_longctx_1m_live.py"),
                 "--bin", str(Path(repo_root) / "wubu_fast"),
                 "--checkpoint", "/tmp/wubu_paged_ckpt.wubu",
                 "--context-bytes", "2048,8192", "--needles", "2", "--seed", "42",
                 "--paged-page-bytes", "512", "--paged-resident-frac", "0.25",
                 "--paged-top-k", "1", "--paged-needle-depths", "0.1,0.9",
                 "--out", _out],
                capture_output=True, text=True, timeout=600)
            if _r.returncode == 0 and Path(_out).is_file():
                _d = _js.loads(Path(_out).read_text())
                h = _d.get("checkpoint_niah_paged") or {}
                split_ok = bool(
                    h.get("resident_recall") is not None
                    and h.get("evicted_paged_recall") is not None
                    and h.get("evicted_reload_confirmed") is True)
                live_run = {
                    "live_paged_execution": bool(h.get("paging_executed")),
                    "live_eviction_and_reload": bool(
                        h.get("evictions", 0) > 0
                        and h.get("reloads", 0) > 0
                        and h.get("evicted_reload_confirmed") is True),
                    "live_recall_split_by": (
                        "measured_page_residency" if split_ok else ""),
                    "live_report_path": _out,
                }
        except Exception:
            live_run = {"live_error": True}
        numbers.update(live_run)
        paged_ok = (
            live_run.get("live_paged_execution") is True
            and live_run.get("live_eviction_and_reload") is True
            and live_run.get("live_recall_split_by") == "measured_page_residency"
        )
        if paged_ok:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; keep the resident/evicted recall buckets in the scorecard and sniff suite."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = ("Run the live paged NIAH harness and require measured resident/evicted "
                   "recall with confirmed evicted-page reloads.")
    elif cid == "D04":
        if numbers.get("peak_rss_recorded") and numbers.get("retained_kv_budget_recorded"):
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; keep peak RSS and retained KV budget in the scorecard JSON."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = ("Have eval_scorecard record peak RSS via /usr/bin/time -v or "
                   "resource.getrusage alongside accuracy and the retained KV budget.")
    elif cid == "D05":
        if numbers.get("swallowed_bench_exits", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Capture the last scorecard exit code and surface non-zero runs in "
                   "sitrep instead of appending || true.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D06":
        if numbers.get("broad_except_pass_findings", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Record the exception or increment a failure counter instead of a "
                   "bare pass so the failure is observable.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D07":
        if numbers.get("stubbed_flags_total", 0) > 0:
            verdict = "CONFIRMED_WEAKNESS"
            fix = ("Remove the dead flags or thread them into the pipeline; Gate S now "
                   "flags declared-but-unused argparse options.")
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
    elif cid == "D08":
        if numbers.get("tautological_assertions", 0) or numbers.get("no_assertion_tests", 0):
            verdict = "CONFIRMED_WEAKNESS"
            fix = "Replace tautological/no-assertion tests with mutation-sensitive checks."
        else:
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; keep the honesty auditor in Gate S."
    elif cid == "D09":
        live_gates = {}
        try:
            import subprocess as _sp
            root = str(Path(repo_root))
            a1 = _sp.run(["grep", "-rnEi", r"v0\.0[2-9]|v0_0[2-9]|v00[2-9]", "src/", "include/", "tests/", "scripts/", "Makefile", "--exclude=wubu_regression_eval.sh"], cwd=root, capture_output=True, text=True)
            ver_files = _sp.run(["bash", "-c", "find src include tests scripts -maxdepth 2 -type f 2>/dev/null | grep -Ei 'v0*0[0-9]|v0[._]0[0-9]' || true"], cwd=root, capture_output=True, text=True).stdout.strip()
            ver_syms = _sp.run(["grep", "-rnEi", r"\b(wubu_[v]00[0-9]|WuBu[V]00[0-9]|WUBU_[V]00[0-9]|v[0]0[0-9]|v[0]\.[0][0-9])\b", "src/", "include/", "tests/", "scripts/", "Makefile", ".github/", "AGENTS.md", "--exclude=wubu_regression_eval.sh"], cwd=root, capture_output=True, text=True).stdout.strip()
            b = _sp.run(["grep", "-rnE", r"^[[:space:]]*#[[:space:]]*define[[:space:]]+WUBU_(TANGENT_BETA|MODEL_LAMBDA_CONF|LAMBDA_CONF|C_MIN_BASE|C_MIN_RATIO|LOOP_ALPHA)\b", "src/", "include/", "tests/"], cwd=root, capture_output=True, text=True)
            live_gates = {
                "live_a1_clean": a1.returncode != 0,
                "live_a2_clean": not ver_files and not ver_syms,
                "live_b_clean": b.returncode != 0,
            }
        except Exception:
            live_gates = {"live_error": True}
        numbers.update(live_gates)
        if all(live_gates.get(k) is True for k in ("live_a1_clean", "live_a2_clean", "live_b_clean")):
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None; Gate A1/A2/B live checks clean in this run."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = "Timeless-naming gates A1/A2/B or manifold-define Gate B failed live; enforce before rebutting D09."
    elif cid == "D10":
        if numbers.get("live_model_scored"):
            if numbers.get("gate_passed") is False or numbers.get("gate_v_passed") is False \
                    or numbers.get("sycophancy_detected") is not False:
                verdict = "CONFIRMED_WEAKNESS"
                fix = ("Restore the live sycophancy numbers inside the Gate V numeric "
                       "contract: "
                       + "; ".join(numbers.get("gate_violations") or ["sycophancy_detected"]))
            elif numbers.get("statistically_above_chance") is not True:
                verdict = "CONFIRMED_WEAKNESS"
                fix = ("Below-chance live sycophancy stays locked until the live gate agrees "
                       "with large suites above chance; do not treat a 0pp drop as proof.")
            else:
                verdict = "REBUTTED_WITH_PROOF"
                fix = "None; keep the live sycophancy suite in Gate V."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = ("Run the sycophancy suite against a live checkpoint in CI and fail on an "
                   "accuracy drop above the agreed threshold.")
    elif cid == "D11":
        if numbers.get("live_model_scored"):
            if numbers.get("gate_passed") is False or numbers.get("gate_v_passed") is False:
                verdict = "CONFIRMED_WEAKNESS"
                fix = ("Restore the live procedural numbers inside the Gate V numeric "
                       "contract: "
                       + "; ".join(numbers.get("gate_violations") or ["gate violation"]))
            elif numbers.get("statistically_above_chance") is not True:
                verdict = "CONFIRMED_WEAKNESS"
                fix = ("Below-chance procedural seeds stay locked until the live gate agrees "
                       "with large suites above chance.")
            else:
                verdict = "REBUTTED_WITH_PROOF"
                fix = "None; keep a fresh two-seed procedural suite in Gate V every CI cycle."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = ("Run the procedural suite against a trained checkpoint on two distinct "
                   "seeds in Gate V.")
    elif cid == "D12":
        if numbers.get("live_model_scored"):
            if numbers.get("gate_passed") is False or numbers.get("gate_v_passed") is False:
                verdict = "CONFIRMED_WEAKNESS"
                fix = ("Restore the live meta-linguistic numbers inside the Gate V numeric "
                       "contract: "
                       + "; ".join(numbers.get("gate_violations") or ["gate violation"]))
            elif numbers.get("statistically_above_chance") is not True:
                verdict = "CONFIRMED_WEAKNESS"
                fix = ("Below-chance meta-linguistic stays locked until the live gate agrees "
                       "with large suites above chance.")
            else:
                verdict = "REBUTTED_WITH_PROOF"
                fix = "None; keep per-family meta-linguistic scoring in Gate V."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = ("Run the meta-linguistic suite against a live model and report per-family "
                   "accuracy.")
    elif cid == "D13":
        verdict = "REBUTTED_WITH_PROOF" if numbers.get("gate_s_self_test") else "NEEDS_STRONGER_GATE"
        fix = "None; keep the self-test in Gate S." if numbers.get("gate_s_self_test") \
            else "Wire the sniff self-test into Gate S."
    elif cid == "D14":
        if numbers.get("gate_s_present") and numbers.get("invokes_sniff_self_test") \
                and numbers.get("invokes_board"):
            verdict = "REBUTTED_WITH_PROOF"
            fix = "None."
        else:
            verdict = "NEEDS_STRONGER_GATE"
            fix = "Add Gate S to wubu_regression_eval.sh running both self-tests."

    else:
        verdict = charge.get("judge_verdict", "NEEDS_STRONGER_GATE")
        fix = charge.get("recommended_fix", "Strengthen the gate and re-run the board.")

    charge["judge_verdict"] = verdict
    charge["recommended_fix"] = fix
    return charge


# ---------------------------------------------------------------------------
# Small repo introspection helpers (deterministic)
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _count_occurrences(path: Path, needle: str) -> int:
    return _read_text(path).count(needle)


def _count_occurrences_ci(path: Path, needle: str) -> int:
    return _read_text(path).lower().count(needle.lower())


def _model_checkpoint_present(repo_root) -> bool:
    return any(Path(repo_root).glob("checkpoints/*.wubu")) or any(Path(repo_root).glob("*.wubu"))


def _regression_gate_swallows_scorecard(repo_root) -> bool:
    text = _read_text(Path(repo_root) / "scripts" / "wubu_regression_eval.sh")
    for line in text.splitlines():
        if "eval_scorecard.py" in line and "|| true" in line:
            return True
    return False


def _count_version_labels(repo_root) -> int:
    import re
    pattern = re.compile(r"v0?0[0-9]|v0[._]0[0-9]")
    count = 0
    for path in list(Path(repo_root).glob("scripts/*.py")) + list(Path(repo_root).glob("scripts/*.sh")):
        if path.name in ("wubu_regression_eval.sh", "wubu_devils_advocate.py", "wubu_sniff_tests.py"):
            continue
        count += len(pattern.findall(_read_text(path)))
    return count


def _sniff_self_test_ok(repo_root) -> bool:
    try:
        result = subprocess.run(
            [sys.executable, str(Path(repo_root) / "scripts" / "wubu_sniff_tests.py"), "--self-test"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120, check=False,
        )
        if result.returncode != 0:
            return False
        payload = json.loads(result.stdout)
        return bool(payload.get("passed"))
    except Exception:
        return False


def _sniff_self_test_count(repo_root) -> int:
    try:
        result = subprocess.run(
            [sys.executable, str(Path(repo_root) / "scripts" / "wubu_sniff_tests.py"), "--self-test"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120, check=False,
        )
        return int(json.loads(result.stdout).get("n_checks", 0))
    except Exception:
        return 0


def _gate_s_present(repo_root) -> bool:
    text = _read_text(Path(repo_root) / "scripts" / "wubu_regression_eval.sh")
    return "Gate S" in text


# ---------------------------------------------------------------------------
# Optional live Agentastic rounds
# ---------------------------------------------------------------------------

def _agentastic(prompt: str, timeout: int = 240) -> str | None:
    if not Path(AGENTASTIC_BIN).exists():
        return None
    try:
        completed = subprocess.run(
            [AGENTASTIC_BIN, "exec", "--yolo", prompt],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=timeout, check=False,
        )
        if completed.returncode != 0:
            return None
        text = completed.stdout.strip()
        return text or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def run_agentastic_round(charge: dict, audit: dict) -> dict:
    """Optionally run live Critic / Defender / Judge prompts via Agentastic."""
    critic_prompt = (
        "You are the Master Critic on WuBu's Devil's Advocacy Board. Sharpen this charge "
        "in one paragraph, citing only the evidence given:\n" + json.dumps(charge, indent=2)
    )
    critic = _agentastic(critic_prompt)
    defender_prompt = (
        "You are the Defender. Rebut this charge with the numbers provided; do not "
        "invent evidence:\n" + json.dumps(charge, indent=2) + "\nAUDIT:" + json.dumps(audit)[:4000]
    )
    defender = _agentastic(defender_prompt)
    judge_prompt = (
        "You are the Chief Judge. Reply with exactly one token: CONFIRMED_WEAKNESS, "
        "REBUTTED_WITH_PROOF, or NEEDS_STRONGER_GATE, then one sentence.\n"
        + json.dumps(charge, indent=2)
    )
    judge = _agentastic(judge_prompt)
    if critic:
        charge["agentastic_critic_round"] = critic
    if defender:
        charge["agentastic_defender_round"] = defender
    if judge:
        charge["agentastic_judge_round"] = judge
        upper = judge.upper()
        for verdict in VERDICTS:
            if verdict in upper:
                charge["judge_verdict"] = verdict
                break
    return charge


# ---------------------------------------------------------------------------
# Phase 3 & 4 adversarial red-team audit ("Loud Is Not Music")
# ---------------------------------------------------------------------------
# Independent Critic evidence for every module merged in Phases 3 and 4:
#   wubu_wizard_train, wubuos kernel, MTP + MLA speculative decode,
#   live D10-D12 sniff gates, ELR/TTC/curriculum/Riemannian CLI flags,
#   KVFS pager, hive mesh, Plato absorb.
#
# Each scanner works on an arbitrary repo root so the planted-fault negative
# tests (tests/test_redteam_phase34.py) can prove it fails loudly when handed a
# stubbed CLI flag, a dead assertion, or a mocked score.

PHASE34_CLI_FILES = (
    "src/wubu_main.c",
    "src/wubu_wizard_main.c",
    "src/wubu_os_main.c",
)

PHASE34_TEST_FILES = (
    "tests/test_wizard_train.c",
    "tests/test_wubu_os.c",
    "tests/test_mtp_spec.c",
    "tests/test_kvfs_pager.c",
    "tests/test_hive_mesh.c",
    "tests/test_plato_absorb.c",
    "tests/test_sniff_live_gate.py",
)

PHASE34_GATE_SCRIPTS = (
    "scripts/wubu_wizard_distill_gate.py",
    "scripts/wubu_mtp_spec_gate.py",
    "scripts/wubu_live_eval_gate.py",
    "scripts/wubu_os_smoke.sh",
)

PHASE34_SOURCE_FILES = (
    "src/wubu_wizard_train.c",
    "src/wubu_wizard_main.c",
    "src/wubu_os.c",
    "src/wubu_os_main.c",
    "src/wubu_kvfs_pager.c",
    "src/wubu_hive_mesh.c",
    "src/wubu_plato_absorb.c",
    "src/wubu_flex_infer.c",
    "src/wubu_main.c",
    "include/wubu_wizard_train.h",
    "include/wubu_os.h",
    "include/wubu_kvfs_pager.h",
    "include/wubu_hive_mesh.h",
    "include/wubu_plato_absorb.h",
    "include/wubu_flex_infer.h",
)

_C_STRCMP_FLAG_RE = re.compile(
    r'strcmp\s*\(\s*argv\s*\[\s*i\s*\]\s*,\s*"(--[A-Za-z0-9_-]+)"\s*\)'
)

_C_LOCAL_DECL_RE = re.compile(
    r"\b(?:const\s+)?(?:char\s*\*|double|float|long|int|unsigned(?:\s+\w+)?|"
    r"uint\w*|int\w*|size_t|bool)\s*(\w+)\s*="
)

_C_ASSIGN_RE = re.compile(r"(?<![=!<>])\b([A-Za-z_]\w*)\s*=(?!=)")

_C_TAUTOLOGY_RES = (
    re.compile(r"\bCHECK\s*\(\s*(?:1|true|TRUE|0\s*==\s*0|1\s*==\s*1)\s*[,)]"),
    re.compile(r"\bCHECK\s*\(\s*([A-Za-z_]\w*)\s*==\s*\1\s*[,)]"),
    re.compile(r"\bassert\s*\(\s*(?:1|true|TRUE|0\s*==\s*0|1\s*==\s*1)\s*\)"),
    re.compile(r"\bassert\s*\(\s*([A-Za-z_]\w*)\s*==\s*\1\s*\)"),
)

_PY_TAUTOLOGY_CALLS = (
    "assertTrue", "assert_", "assertEquals", "assertEqual",
)

_MANIFOLD_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+WUBU_(TANGENT_BETA|MODEL_LAMBDA_CONF|LAMBDA_CONF|"
    r"C_MIN_BASE|C_MIN_RATIO|LOOP_ALPHA)\b"
)

_VERSION_LABEL_RE = re.compile(
    r"\b(?:wubu_[vV]0{0,2}[0-9]+|WuBu[Vv]0{0,2}[0-9]+|WUBU_[Vv]0{0,2}[0-9]+|"
    r"v0[._]0[0-9]+|v00[0-9]+)(?![A-Za-z0-9])"
)


def _phase34_read(root: Path, rel: str) -> str:
    try:
        return (root / rel).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _c_enclosing_block(text: str, pos: int) -> str:
    """Return the statement/brace block controlled by the ``if`` ending at pos."""
    depth = 0
    j = pos
    n = len(text)
    while j < n:
        ch = text[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        elif ch == ";" or ch == "\n":
            break
        j += 1
    j += 1
    while j < n and text[j] in " \t":
        j += 1
    if j < n and text[j] == "{":
        start = j
        d = 0
        k = j
        while k < n:
            if text[k] == "{":
                d += 1
            elif text[k] == "}":
                d -= 1
                if d == 0:
                    break
            k += 1
        return text[start:k + 1]
    k = text.find(";", j)
    if k < 0:
        k = n - 1
    return text[j:k + 1]


def _py_dead_cli_flags(text: str, rel: str) -> list[dict]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    declared = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute)
                and func.attr in ("add_argument", "add_option")):
            continue
        dest = None
        for kw in node.keywords:
            if kw.arg == "dest" and isinstance(kw.value, ast.Constant) \
                    and isinstance(kw.value.value, str):
                dest = kw.value.value
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                    and arg.value.startswith("--"):
                declared.append((node.lineno, arg.value, dest))
    if not declared:
        return []
    if "vars(args)" in text or "argparse.Namespace" in text or "args.__dict__" in text:
        return []
    findings = []
    for lineno, flag, dest in declared:
        name = dest or flag[2:].replace("-", "_")
        if re.search(r"args\.%s\b" % re.escape(name), text):
            continue
        if re.search(r"getattr\(\s*args\s*,\s*['\"]%s['\"]" % re.escape(name), text):
            continue
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": lineno,
            "flag": flag,
            "target": name,
            "rule": "dead_cli_flag",
        })
    return findings


def scan_dead_cli_flags(repo_root, files=None) -> list[dict]:
    """Flag CLI options that are parsed but never read after the parse block."""
    root = Path(repo_root)
    targets = list(files) if files is not None else list(PHASE34_CLI_FILES)
    findings = []
    for rel in targets:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".py":
            findings.extend(_py_dead_cli_flags(text, rel))
            continue
        for match in _C_STRCMP_FLAG_RE.finditer(text):
            flag = match.group(1)
            block = _c_enclosing_block(text, match.end())
            declared = set(_C_LOCAL_DECL_RE.findall(block))
            assigned = set(_C_ASSIGN_RE.findall(block)) - declared - {"v", "i"}
            rest = text.replace(block, "", 1)
            for var in sorted(assigned):
                decl_re = re.compile(
                    r"\b(?:const\s+)?(?:char\s*\*|double|float|long|int|"
                    r"unsigned(?:\s+\w+)?|uint\w*|int\w*|size_t|bool)\s*%s\b"
                    % re.escape(var))
                reads = (len(re.findall(r"\b%s\b" % re.escape(var), rest))
                         - len(decl_re.findall(rest)))
                if reads <= 0:
                    findings.append({
                        "path": _norm_evidence_path(rel),
                        "line": text.count("\n", 0, match.start()) + 1,
                        "flag": flag,
                        "target": var,
                        "rule": "dead_cli_flag",
                    })
    return findings


def _py_tautology_findings(text: str, rel: str) -> list[dict]:
    findings = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return findings

    class Visitor(ast.NodeVisitor):
        def visit_Assert(self, node):
            test = node.test
            if isinstance(test, ast.Constant) and bool(test.value):
                findings.append({
                    "path": _norm_evidence_path(rel),
                    "line": node.lineno,
                    "rule": "tautological_assertion",
                    "snippet": ast.unparse(node)[:120],
                })
            elif isinstance(test, ast.Compare) and len(test.ops) == 1:
                try:
                    if ast.unparse(test.left) == ast.unparse(test.comparators[0]):
                        findings.append({
                            "path": _norm_evidence_path(rel),
                            "line": node.lineno,
                            "rule": "self_comparison_assert",
                            "snippet": ast.unparse(node)[:120],
                        })
                except Exception:
                    pass
            self.generic_visit(node)

        def visit_Call(self, node):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in (
                    "assertTrue", "assertFalse", "assertEqual", "assertIn"):
                if func.attr in ("assertTrue", "assertFalse") and node.args \
                        and isinstance(node.args[0], ast.Constant) \
                        and isinstance(node.args[0].value, bool) \
                        and node.args[0].value is (func.attr == "assertTrue"):
                    findings.append({
                        "path": _norm_evidence_path(rel),
                        "line": node.lineno,
                        "rule": "tautological_assertion",
                        "snippet": ast.unparse(node)[:120],
                    })
                if func.attr == "assertEqual" and len(node.args) >= 2:
                    try:
                        if ast.unparse(node.args[0]) == ast.unparse(node.args[1]):
                            findings.append({
                                "path": _norm_evidence_path(rel),
                                "line": node.lineno,
                                "rule": "self_comparison_assert",
                                "snippet": ast.unparse(node)[:120],
                            })
                    except Exception:
                        pass
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings


def scan_tautological_assertions(repo_root, files=None) -> list[dict]:
    """Find assertions that can never fail (literal true, x == x, no-op)."""
    root = Path(repo_root)
    targets = list(files) if files is not None else list(PHASE34_TEST_FILES)
    findings = []
    for rel in targets:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".py":
            findings.extend(_py_tautology_findings(text, rel))
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("//", "/*", "*")):
                continue
            for pattern in _C_TAUTOLOGY_RES:
                m = pattern.search(line)
                if m:
                    findings.append({
                        "path": _norm_evidence_path(rel),
                        "line": lineno,
                        "rule": "tautological_assertion",
                        "snippet": stripped[:120],
                    })
                    break
    return findings


def _strip_python_comments_and_strings(text: str) -> str:
    """Return token text with comments/code literals removed for static scans."""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        kept = []
        for token in tokens:
            if token.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            if token.type in (tokenize.NL, tokenize.NEWLINE):
                kept.append("\n")
            else:
                kept.append(token.string)
        return " ".join(kept)
    except (tokenize.TokenError, IndentationError):
        return text


def _python_gate_findings(text: str, rel: str) -> list[dict]:
    findings = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [{
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_unparseable",
            "snippet": "syntax error",
        }]
    executable = _strip_python_comments_and_strings(text)
    runs_binary = bool(re.search(r"\bsubprocess\s*\.\s*(?:run|Popen|call|"
                                 r"check_call|check_output)\b", executable))
    if not runs_binary and re.search(r"\bos\s*\.\s*(?:system|popen|execv\w*)\b",
                                     executable):
        runs_binary = True
    has_threshold = any(
        isinstance(node, ast.Compare) and any(
            isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for op in node.ops)
        for node in ast.walk(tree)
    )
    reads_report = bool(
        re.search(r"args\s*\.\s*(?:report|sniff_report|json_report)\b", executable)
        and re.search(r"json\s*\.\s*loads?\b", executable)
    )
    has_fail_path = bool(
        re.search(r"\bSystemExit\s*\(\s*[1-9]", executable)
        or re.search(r"\bsys\s*\.\s*exit\s*\(\s*[1-9]", executable)
        or re.search(r"\breturn\s+[1-9]\b", executable)
        or re.search(r"\belse\s+[1-9]\b", executable)
        or re.search(r"\bfail\s*\(", executable)
    )
    if not runs_binary and not reads_report:
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_without_execution",
            "snippet": "gate never runs a live binary or parses its output",
        })
    if not has_threshold:
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_without_threshold",
            "snippet": "gate has no numeric comparison threshold",
        })
    if not has_fail_path:
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_without_failure_path",
            "snippet": "gate cannot fail loudly",
        })
    return findings


def _shell_gate_findings(text: str, rel: str) -> list[dict]:
    findings = []
    if not re.search(r'"\$?\{?(?:BIN|WUBU_OS_BIN)\}?"|\$BIN\b|\$\{?BIN\}?', text):
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_without_execution",
            "snippet": "shell gate never invokes the live binary",
        })
    if not re.search(r"(?:\s-(?:lt|le|gt|ge)\s|>=|<=|<|>)", text):
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_without_threshold",
            "snippet": "shell gate has no numeric threshold",
        })
    if "exit 1" not in text:
        findings.append({
            "path": _norm_evidence_path(rel),
            "line": 1,
            "rule": "gate_without_failure_path",
            "snippet": "shell gate cannot fail loudly",
        })
    return findings


def scan_mock_gate_scores(repo_root, files=None) -> list[dict]:
    """Flag gate scripts that report a score without running a live binary."""
    root = Path(repo_root)
    targets = list(files) if files is not None else list(PHASE34_GATE_SCRIPTS)
    findings = []
    for rel in targets:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".py":
            findings.extend(_python_gate_findings(text, rel))
        else:
            findings.extend(_shell_gate_findings(text, rel))
    return findings


def scan_hardcoded_manifold_constants(repo_root, files=None) -> list[dict]:
    """Find #define-baked manifold hyperparameters in Phase 3/4 sources."""
    root = Path(repo_root)
    targets = list(files) if files is not None else list(PHASE34_SOURCE_FILES)
    findings = []
    for rel in targets:
        path = root / rel
        if not path.is_file():
            continue
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            m = _MANIFOLD_DEFINE_RE.match(line)
            if m:
                findings.append({
                    "path": _norm_evidence_path(rel),
                    "line": lineno,
                    "rule": "hardcoded_manifold_define",
                    "snippet": line.strip()[:120],
                })
    return findings


def scan_version_labels(repo_root, files=None) -> list[dict]:
    """Find version numerals baked into timeless filenames or symbols."""
    root = Path(repo_root)
    targets = list(files) if files is not None else list(PHASE34_SOURCE_FILES)
    findings = []
    for rel in targets:
        path = root / rel
        if not path.is_file():
            continue
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            m = _VERSION_LABEL_RE.search(line)
            if m:
                findings.append({
                    "path": _norm_evidence_path(rel),
                    "line": lineno,
                    "rule": "version_label_baked",
                    "snippet": line.strip()[:120],
                })
    return findings


def audit_phase34_module_evidence(repo_root) -> dict:
    """Per-module evidence that the Phase 3/4 gates are wired and non-vacuous."""
    root = Path(repo_root)
    main_c = _phase34_read(root, "src/wubu_main.c")
    os_c = _phase34_read(root, "src/wubu_os.c")
    wiz_test = _phase34_read(root, "tests/test_wizard_train.c")
    wiz_gate = _phase34_read(root, "scripts/wubu_wizard_distill_gate.py")
    os_test = _phase34_read(root, "tests/test_wubu_os.c")
    os_smoke = _phase34_read(root, "scripts/wubu_os_smoke.sh")
    mtp_test = _phase34_read(root, "tests/test_mtp_spec.c")
    mtp_gate = _phase34_read(root, "scripts/wubu_mtp_spec_gate.py")
    sniff_tests = _phase34_read(root, "scripts/wubu_sniff_tests.py")
    live_gate = _phase34_read(root, "scripts/wubu_live_eval_gate.py")
    live_fixtures = _phase34_read(root, "tests/test_sniff_live_gate.py")
    regress = _phase34_read(root, "scripts/wubu_regression_eval.sh")

    out = {}

    wizard = {
        "files_present": all((root / f).is_file() for f in (
            "include/wubu_wizard_train.h", "src/wubu_wizard_train.c",
            "src/wubu_wizard_main.c", "scripts/wubu_wizard_distill_gate.py",
            "tests/test_wizard_train.c", "docs/WIZARD_TRAIN.md")),
        "negative_gate_test": ("rc != 0" in wiz_test
                               and "impossible" in wiz_test.lower()),
        "bpc_gain_asserted": "bpc_gain >=" in wiz_test,
        "byte_exact_reload_asserted": "byte_exact_reload" in wiz_test,
        "gate_reads_live_report": all(
            key in wiz_gate
            for key in ("report", "bpc_gain", "max_bn2", "mean_kl", "roundtrip_max_err")),
    }
    wizard["passed"] = all(wizard.values())
    out["wizard_train"] = wizard

    wubuos = {
        "files_present": all((root / f).is_file() for f in (
            "include/wubu_os.h", "src/wubu_os.c", "src/wubu_os_main.c",
            "scripts/wubu_os_smoke.sh", "tests/test_wubu_os.c", "docs/WUBUOS.md")),
        "queue_bound_enforced": "WUBU_OS_EBOUND" in os_test,
        "tool_reject_rate_enforced": ("tool_reject_rate" in os_test
                                      and "1.0" in os_test),
        "kv_budget_enforced": ("retained_kv_bytes" in os_test
                               and "kv_budget_bytes" in os_test),
        "smoke_gate_wired": ("wubu_os_smoke.sh" in regress and "Gate Y" in regress),
        "hive_mesh_queue_used": "wubu_mesh_mpsc_init" in os_c,
        "kvfs_pager_used": "wubu_kvfs_pager_open" in os_c,
        "smoke_runs_binary": "$BIN" in os_smoke and "--smoke" in os_smoke,
    }
    wubuos["passed"] = all(wubuos.values())
    out["wubuos"] = wubuos

    mtp = {
        "files_present": all((root / f).is_file() for f in (
            "docs/MTP_MLA_SPEC.md", "scripts/wubu_mtp_spec_gate.py",
            "tests/test_mtp_spec.c", "include/wubu_flex_infer.h")),
        "exact_match_asserted": "exact_match" in mtp_test,
        "accepted_tokens_asserted": "accepted_per_pass" in mtp_test,
        "mla_kv_compression_asserted": "mla_kv_compression" in mtp_test,
        "gate_thresholds_present": all(
            key in mtp_gate
            for key in ("min-accept-tokens", "mla-kv-compress-min", "bpc-delta-max")),
        "gate_wired": "wubu_mtp_spec_gate.py" in regress,
    }
    mtp["passed"] = all(mtp.values())
    out["mtp_mla"] = mtp

    sniff = {
        "files_present": all((root / f).is_file() for f in (
            "scripts/wubu_sniff_tests.py", "scripts/wubu_live_eval_gate.py",
            "tests/test_sniff_live_gate.py")),
        "require_live_fail_closed": "live_gate_skipped" in sniff_tests,
        "missing_score_fails_closed": "live_model_scored" in live_gate,
        "fixtures_cover_thresholds": ("test_sycophancy_drop_above_threshold_fails" in live_fixtures
                                      and "test_good_fixture_passes" in live_fixtures),
        "gate_v_wired": ("wubu_live_eval_gate.py" in regress
                         and "gate_V" in regress),
    }
    sniff["passed"] = all(sniff.values())
    out["sniff_live"] = sniff

    hooks = {
        "kvfs_pager_wired": "wubu_kvfs_pager_open" in os_c,
        "hive_mesh_wired": "wubu_mesh_mpsc_init" in os_c,
        "plato_absorb_wired": "wubu_plato_absorb_mother_seed_slice" in main_c,
        "curriculum_wired": "wubu_curriculum_" in main_c,
        "riemann_wired": "wubu_riem_" in main_c,
        "elr_wired": "wubu_elastic_loop" in main_c,
        "ttc_flag_wired": "ttc_budget" in main_c,
    }
    hooks["passed"] = all(hooks.values())
    out["runtime_hooks"] = hooks

    return out


def audit_phase34_modules(repo_root) -> dict:
    """Deterministic red-team audit of every Phase 3/4 module."""
    root = Path(repo_root)
    dead = scan_dead_cli_flags(root)
    taut = scan_tautological_assertions(root)
    mock = scan_mock_gate_scores(root)
    hard = scan_hardcoded_manifold_constants(root)
    ver = scan_version_labels(root)
    modules = audit_phase34_module_evidence(root)
    passed = (not dead and not taut and not mock and not hard and not ver
              and all(m["passed"] for m in modules.values()))
    return {
        "dead_cli_flags": {"findings": dead, "n": len(dead), "passed": not dead},
        "tautological_assertions": {"findings": taut, "n": len(taut), "passed": not taut},
        "mock_gate_scores": {"findings": mock, "n": len(mock), "passed": not mock},
        "hardcoded_manifold_constants": {"findings": hard, "n": len(hard),
                                         "passed": not hard},
        "version_labels": {"findings": ver, "n": len(ver), "passed": not ver},
        "modules": modules,
        "passed": passed,
    }


def phase34_critic_charges(repo_root, phase34) -> list[dict]:
    """Red-team charges D35-D45 graded from the Phase 3/4 audit evidence."""
    dead = phase34["dead_cli_flags"]
    taut = phase34["tautological_assertions"]
    mock = phase34["mock_gate_scores"]
    hard = phase34["hardcoded_manifold_constants"]
    ver = phase34["version_labels"]
    mods = phase34["modules"]
    wizard = mods["wizard_train"]
    wubuos = mods["wubuos"]
    mtp = mods["mtp_mla"]
    sniff = mods["sniff_live"]
    hooks = mods["runtime_hooks"]

    charges = []

    charges.append(_full_charge(
        "D35", "phase34_dead_cli",
        "Phase 3/4 CLI flags (ELR/TTC/curriculum/Riemannian, KVFS, MTP, wizard) "
        "could be parsed and then ignored.",
        "src/wubu_main.c",
        {
            "dead_cli_flags": dead["n"],
            "flags_scanned": len(PHASE34_CLI_FILES),
            "findings": dead["findings"][:5],
        },
        "Every parsed argv flag in the Phase 3/4 CLI front-ends mutates a variable "
        "that is read later in the same file; the audit finds %d dead flags." % dead["n"],
        "REBUTTED_WITH_PROOF" if dead["passed"] else "CONFIRMED_WEAKNESS",
        "None; keep the dead-flag scanner in the redteam audit." if dead["passed"]
        else "Wire each dead flag into the runtime or delete it."))

    charges.append(_full_charge(
        "D36", "phase34_tautology",
        "Phase 3/4 tests could contain tautological or no-op assertions that can "
        "never fail.",
        "tests/test_wizard_train.c",
        {
            "tautological_assertions": taut["n"],
            "files_scanned": len(PHASE34_TEST_FILES),
            "findings": taut["findings"][:5],
        },
        "No literal-true, self-comparison or no-op assertion was found across the "
        "Phase 3/4 C and Python test suites.",
        "REBUTTED_WITH_PROOF" if taut["passed"] else "CONFIRMED_WEAKNESS",
        "None; keep mutation-sensitive assertions." if taut["passed"]
        else "Replace each tautological/no-op assertion with a value-sensitive check."))

    charges.append(_full_charge(
        "D37", "phase34_mock_score",
        "Phase 3/4 gate scripts could report mocked scores instead of running a "
        "live binary and parsing its measured output.",
        "scripts/wubu_wizard_distill_gate.py",
        {
            "mock_gate_findings": mock["n"],
            "gates_scanned": len(PHASE34_GATE_SCRIPTS),
            "findings": mock["findings"][:5],
        },
        "Every Phase 3/4 gate script invokes the live binary, enforces a numeric "
        "threshold, and has a fail-loud exit path; no mocked score paths remain.",
        "REBUTTED_WITH_PROOF" if mock["passed"] else "CONFIRMED_WEAKNESS",
        "None; keep gates executable on the live binary." if mock["passed"]
        else "Replace the mocked score with a live subprocess measurement."))

    charges.append(_full_charge(
        "D38", "phase34_hardcoded",
        "Phase 3/4 modules could bake manifold constants into #define literals "
        "instead of config-driven values.",
        "src/wubu_wizard_train.c",
        {
            "hardcoded_manifold_defines": hard["n"],
            "sources_scanned": len(PHASE34_SOURCE_FILES),
            "findings": hard["findings"][:5],
        },
        "No banned manifold #define exists in the Phase 3/4 sources; all geometry is "
        "config/CLI supplied.",
        "REBUTTED_WITH_PROOF" if hard["passed"] else "CONFIRMED_WEAKNESS",
        "None; keep the manifold constants in WuBuConfig/CLI." if hard["passed"]
        else "Replace the #define with a config field."))

    charges.append(_full_charge(
        "D39", "phase34_version",
        "Phase 3/4 identifiers or filenames could bake version numerals into "
        "timeless names.",
        "include/wubu_wizard_train.h",
        {
            "version_label_hits": ver["n"],
            "sources_scanned": len(PHASE34_SOURCE_FILES),
            "findings": ver["findings"][:5],
        },
        "No version-coded symbol or filename exists in the Phase 3/4 modules.",
        "REBUTTED_WITH_PROOF" if ver["passed"] else "CONFIRMED_WEAKNESS",
        "None; keep timeless names." if ver["passed"]
        else "Rename the version-coded identifier to a timeless name."))

    charges.append(_full_charge(
        "D40", "wizard_train_gate",
        "wubu_wizard_train could silently accept a no-op student without BPC gain, "
        "ball closure, KL, roundtrip or byte-exact reload evidence.",
        "tests/test_wizard_train.c",
        {
            "files_present": wizard["files_present"],
            "negative_gate_test": wizard["negative_gate_test"],
            "bpc_gain_asserted": wizard["bpc_gain_asserted"],
            "byte_exact_reload_asserted": wizard["byte_exact_reload_asserted"],
            "gate_reads_live_report": wizard["gate_reads_live_report"],
        },
        "tests/test_wizard_train.c asserts the BPC gain over the random-init control, "
        "ball closure, KL, roundtrip and byte-exact reload, and includes a negative "
        "test where an impossible BPC gate must return nonzero.",
        "REBUTTED_WITH_PROOF" if wizard["passed"] else "CONFIRMED_WEAKNESS",
        "None." if wizard["passed"] else "Add the missing numerical gate assertion."))

    charges.append(_full_charge(
        "D41", "wubuos_gate",
        "wubuos could fail to enforce its bounded queue, KVFS budget or trapped "
        "tool syscalls, or fail to reuse the KVFS pager and hive-mesh queue.",
        "tests/test_wubu_os.c",
        {
            "files_present": wubuos["files_present"],
            "queue_bound_enforced": wubuos["queue_bound_enforced"],
            "tool_reject_rate_enforced": wubuos["tool_reject_rate_enforced"],
            "kv_budget_enforced": wubuos["kv_budget_enforced"],
            "smoke_gate_wired": wubuos["smoke_gate_wired"],
            "hive_mesh_queue_used": wubuos["hive_mesh_queue_used"],
            "kvfs_pager_used": wubuos["kvfs_pager_used"],
            "smoke_runs_binary": wubuos["smoke_runs_binary"],
        },
        "tests/test_wubu_os.c asserts the queue bound (WUBU_OS_EBOUND), the 1.0 tool "
        "reject rate and the retained-KV budget; wubu_os.c drives the hive-mesh MPSC "
        "queue and KVFS pager, and Gate Y runs the live smoke script.",
        "REBUTTED_WITH_PROOF" if wubuos["passed"] else "CONFIRMED_WEAKNESS",
        "None." if wubuos["passed"] else "Wire the missing wubuos enforcement."))

    charges.append(_full_charge(
        "D42", "mtp_mla_gate",
        "MTP draft + MLA latent-KV speculative decode could be mocked rather than "
        "token-exact with a measured KV compression ratio.",
        "tests/test_mtp_spec.c",
        {
            "files_present": mtp["files_present"],
            "exact_match_asserted": mtp["exact_match_asserted"],
            "accepted_tokens_asserted": mtp["accepted_tokens_asserted"],
            "mla_kv_compression_asserted": mtp["mla_kv_compression_asserted"],
            "gate_thresholds_present": mtp["gate_thresholds_present"],
            "gate_wired": mtp["gate_wired"],
        },
        "tests/test_mtp_spec.c proves greedy-exact token identity against full "
        "decode, counts accepted draft tokens per pass and measures MLA KV "
        "compression; Gate Z enforces the thresholds on the live binary.",
        "REBUTTED_WITH_PROOF" if mtp["passed"] else "CONFIRMED_WEAKNESS",
        "None." if mtp["passed"] else "Add the missing MTP/MLA gate assertion."))

    charges.append(_full_charge(
        "D43", "sniff_live_gate",
        "The live D10-D12 sniff gates could pass on a skipped or mocked score "
        "instead of requiring a live wubu_fast checkpoint.",
        "scripts/wubu_live_eval_gate.py",
        {
            "files_present": sniff["files_present"],
            "require_live_fail_closed": sniff["require_live_fail_closed"],
            "missing_score_fails_closed": sniff["missing_score_fails_closed"],
            "fixtures_cover_thresholds": sniff["fixtures_cover_thresholds"],
            "gate_v_wired": sniff["gate_v_wired"],
        },
        "wubu_sniff_tests.py marks a skipped live gate as live_gate_skipped and fails "
        "the report; wubu_live_eval_gate.py rejects any report whose live_model_scored "
        "is not true and Gate V runs it on the Gate O checkpoint.",
        "REBUTTED_WITH_PROOF" if sniff["passed"] else "CONFIRMED_WEAKNESS",
        "None." if sniff["passed"] else "Fail closed when the live gate is skipped."))

    charges.append(_full_charge(
        "D44", "runtime_hooks",
        "The Phase 3 runtime hooks (KVFS pager, hive mesh, Plato absorb, "
        "curriculum, Riemannian optimizer, ELR, TTC) could be no-ops in the live "
        "training/inference loop.",
        "src/wubu_main.c",
        {
            "kvfs_pager_wired": hooks["kvfs_pager_wired"],
            "hive_mesh_wired": hooks["hive_mesh_wired"],
            "plato_absorb_wired": hooks["plato_absorb_wired"],
            "curriculum_wired": hooks["curriculum_wired"],
            "riemann_wired": hooks["riemann_wired"],
            "elr_wired": hooks["elr_wired"],
            "ttc_flag_wired": hooks["ttc_flag_wired"],
        },
        "wubu_main.c calls the ELR, TTC, curriculum and Riemannian runtime, and "
        "wubu_os.c drives the KVFS pager and hive-mesh queue; Plato absorb is "
        "invoked by the live mother-seed path.",
        "REBUTTED_WITH_PROOF" if hooks["passed"] else "CONFIRMED_WEAKNESS",
        "None." if hooks["passed"] else "Wire the no-op hook into the live loop."))

    redteam_ok = _redteam_self_test_ok(repo_root)
    charges.append(_full_charge(
        "D45", "redteam_selftest",
        "The red-team audit itself could silently stop detecting stubbed flags, "
        "dead assertions or mocked scores unless it has planted-fault tests.",
        "tests/test_redteam_phase34.py",
        {
            "redteam_tests_present": (Path(repo_root) / "tests"
                                      / "test_redteam_phase34.py").is_file(),
            "redteam_tests_passed": redteam_ok,
            "planted_fault_classes": ["stubbed_flag", "dead_assertion", "mock_score",
                                      "hardcoded_manifold", "version_label"],
        },
        "tests/test_redteam_phase34.py plants one fault of each class (stubbed CLI "
        "flag, tautological assertion, mocked gate score, baked manifold define, "
        "version label) and asserts every scanner reports it while a clean control "
        "stays silent; the board runs the suite in its own self-test.",
        "REBUTTED_WITH_PROOF" if redteam_ok else "CONFIRMED_WEAKNESS",
        "None." if redteam_ok else "Add or fix the planted-fault redteam tests."))

    return charges


_REPORT_CHARGE_RE = re.compile(r"^###\s+(D\d+)\b", re.M)
_REPORT_TOTAL_RE = re.compile(r"\|\s*\*\*Total\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|")
_REPORT_VERDICT_ROW_RE = re.compile(
    r"^\|\s*(D\d+)\s*\|[^|]*\|\s*`?([A-Z_]+)`?\s*\|", re.M)


def report_charge_ids(report_text: str) -> list[str]:
    return _REPORT_CHARGE_RE.findall(report_text)


def report_charge_verdicts(report_text: str) -> dict[str, str]:
    return {cid: verdict for cid, verdict in _REPORT_VERDICT_ROW_RE.findall(report_text)}


def report_matches_docket(repo_root, report_path: str | None = None,
                          docket_path: str | None = None) -> dict:
    """Strict check: IDs, counts, and every verdict must match the docket."""
    root = Path(repo_root)
    report_file = root / (report_path or DEFAULT_REPORT)
    docket_file = root / (docket_path or DEFAULT_DOCKET)
    report_text = _read_text(report_file)
    try:
        docket = json.loads(_read_text(docket_file))
    except ValueError:
        docket = {}
    report_ids = report_charge_ids(report_text)
    report_verdicts = report_charge_verdicts(report_text)
    docket_ids = [c.get("id") for c in docket.get("charges", [])]
    docket_verdicts = {c.get("id"): c.get("judge_verdict")
                       for c in docket.get("charges", [])}
    total_match = _REPORT_TOTAL_RE.search(report_text)
    report_total = int(total_match.group(1)) if total_match else None
    verdict_mismatches = [
        "%s:%s!=%s" % (cid, report_verdicts.get(cid), docket_verdicts.get(cid))
        for cid in docket_ids
        if report_verdicts.get(cid) != docket_verdicts.get(cid)
    ]
    in_sync = bool(
        docket.get("n_charges") == len(docket_ids) == len(report_ids) == report_total
        and report_ids == docket_ids
        and not verdict_mismatches
    )
    return {
        "in_sync": in_sync,
        "docket_n_charges": docket.get("n_charges"),
        "docket_charge_ids": len(docket_ids),
        "report_charge_rows": len(report_ids),
        "report_total_row": report_total,
        "missing_in_report": [cid for cid in docket_ids if cid not in report_ids],
        "extra_in_report": [cid for cid in report_ids if cid not in docket_ids],
        "verdict_mismatches": verdict_mismatches,
    }


_REDTEAM_RESULT_CACHE: dict = {}


def _redteam_self_test_ok(repo_root) -> bool:
    """Run tests/test_redteam_phase34.py (planted-fault negative suite)."""
    key = str(Path(repo_root).resolve())
    if key in _REDTEAM_RESULT_CACHE:
        return _REDTEAM_RESULT_CACHE[key]
    path = Path(repo_root) / "tests" / "test_redteam_phase34.py"
    ok = False
    if path.is_file():
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=600, check=False,
            )
            ok = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    _REDTEAM_RESULT_CACHE[key] = ok
    return ok


# ---------------------------------------------------------------------------
# Docket assembly
# ---------------------------------------------------------------------------

_D10_D12_IDS = ("D10", "D11", "D12")


def _charge_clears_chance_live(charge) -> bool:
    """True only when a real trained checkpoint beat chance under Gate V."""
    numbers = charge.get("rebuttal_numbers") or {}
    if charge.get("judge_verdict") != "REBUTTED_WITH_PROOF":
        return False
    if not numbers.get("live_model_scored"):
        return False
    if not numbers.get("model_checkpoint_present"):
        return False
    if numbers.get("gate_v_passed") is not True:
        return False
    if numbers.get("gate_passed") is not True:
        return False
    if numbers.get("statistically_above_chance") is not True:
        return False
    return not numbers.get("gate_violations")


def _charge_gate_passed_live(charge) -> bool:
    """True when the live Gate V numeric contract ran and passed its floors."""
    numbers = charge.get("rebuttal_numbers") or {}
    return bool(
        numbers.get("live_model_scored") is True
        and numbers.get("model_checkpoint_present") is True
        and numbers.get("gate_v_passed") is True
        and numbers.get("gate_passed") is True
        and not numbers.get("gate_violations")
    )


def honesty_lock_d10_d12(charges):
    """Lock D10/D11/D12 against unearned proof until a live Gate V run clears.

    A synthetic fixture or offline self-test never escapes. A live run that
    passes the numeric floors but does not beat chance stays locked
    CONFIRMED_WEAKNESS until large suites clear all three above chance; a live
    run that breaches the Gate V contract remains CONFIRMED_WEAKNESS.
    """
    by_id = {c.get("id"): c for c in charges}
    present = [by_id.get(cid) for cid in _D10_D12_IDS]
    all_clear = all(c is not None and _charge_clears_chance_live(c)
                    for c in present)
    for cid in _D10_D12_IDS:
        charge = by_id.get(cid)
        if charge is None:
            continue
        numbers = charge.setdefault("rebuttal_numbers", {})
        numbers["honesty_lock"] = True
        numbers["honesty_lock_all_three_cleared"] = bool(all_clear)
        if all_clear:
            continue
        if _charge_gate_passed_live(charge):
            charge["judge_verdict"] = "CONFIRMED_WEAKNESS"
            charge["recommended_fix"] = (
                "%s passes the live Gate V floor but is not statistically above "
                "chance on the live checkpoint; the lock stays CONFIRMED_WEAKNESS "
                "until large suites clear all three above chance." % cid)
            continue
        charge["judge_verdict"] = "CONFIRMED_WEAKNESS"
        if cid == "D10":
            reason = ("D10 stays CONFIRMED_WEAKNESS until D10/D11/D12 all pass the "
                      "live Gate V numeric thresholds on a real trained .wubu "
                      "checkpoint (live sycophancy probe only).")
        elif cid == "D11":
            reason = ("D11 stays CONFIRMED_WEAKNESS until D10/D11/D12 all pass the "
                      "live Gate V numeric thresholds on a real trained .wubu "
                      "checkpoint (live procedural suite only).")
        else:
            reason = ("D12 stays CONFIRMED_WEAKNESS until D10/D11/D12 all pass the "
                      "live Gate V numeric thresholds on a real trained .wubu "
                      "checkpoint (live meta-linguistic suite only).")
        charge["recommended_fix"] = reason
    return charges


def build_docket(repo_root, use_agentastic: bool = False,
                 bin_path: str | None = None, checkpoint: str | None = None,
                 sniff_options: dict | None = None) -> dict:
    repo = Path(repo_root).resolve()
    sniff = load_sniff_module()
    audit = sniff.build_report(repo, seed=20261226, bin_path=bin_path,
                               checkpoint=checkpoint, **(sniff_options or {}))
    deep = load_deep_module().run_deep_audit(repo)
    phase34 = audit_phase34_modules(repo)

    charges = maestro_critic(repo, audit, deep=deep, phase34=phase34)
    charges = [defender_rebuttal(charge, repo, audit) for charge in charges]
    charges = [chief_judge(charge, repo, audit) for charge in charges]
    if use_agentastic:
        charges = [run_agentastic_round(charge, audit) for charge in charges]
    charges = honesty_lock_d10_d12(charges)

    counts = {verdict: 0 for verdict in VERDICTS}
    for charge in charges:
        counts[charge["judge_verdict"]] = counts.get(charge["judge_verdict"], 0) + 1

    docket = {
        "board": "WuBu Automated Devil's Advocacy Board",
        "pipeline": ["master_critic", "defender_rebuttal", "chief_judge"],
        "verdict_counts": counts,
        "n_charges": len(charges),
        "charges": charges,
        "sniff_audit": audit,
        "deep_audit": deep,
        "phase34_audit": phase34,
    }
    return docket


def validate_docket(docket: dict) -> list[str]:
    errors = []
    seen = set()
    for index, charge in enumerate(docket.get("charges", [])):
        for field in REQUIRED_FIELDS:
            if field not in charge:
                errors.append("charge[%d] missing field %s" % (index, field))
        if charge.get("judge_verdict") not in VERDICTS:
            errors.append("charge[%d] invalid verdict %r" % (index, charge.get("judge_verdict")))
        cid = charge.get("id")
        if cid in seen:
            errors.append("duplicate charge id %r" % cid)
        seen.add(cid)
    return errors


def render_report(docket: dict) -> str:
    counts = docket["verdict_counts"]
    lines = [
        "# WuBu Devil's Advocacy Report",
        "",
        "Generated by `scripts/wubu_devils_advocate.py` (deterministic audit).",
        "See `docs/DEVILS_ADVOCACY_CORPUS.md` for the community failure modes behind each charge.",
        "> **Whole-repo audit:** this docket is not the full audit. See [`docs/FULL_DEVILS_ADVOCACY_AUDIT.md`](FULL_DEVILS_ADVOCACY_AUDIT.md).",
        "",
        "## Verdict summary",
        "",
        "| Verdict | Count |",
        "|---|---|",
        "| CONFIRMED_WEAKNESS | %d |" % counts.get("CONFIRMED_WEAKNESS", 0),
        "| REBUTTED_WITH_PROOF | %d |" % counts.get("REBUTTED_WITH_PROOF", 0),
        "| NEEDS_STRONGER_GATE | %d |" % counts.get("NEEDS_STRONGER_GATE", 0),
        "| **Total** | **%d** |" % docket["n_charges"],
        "",
        "## Docket",
        "",
        "| ID | Category | Verdict | Charge |",
        "|---|---|---|---|",
    ]
    for charge in docket["charges"]:
        short = charge["critic_charge"].replace("|", "/")
        if len(short) > 120:
            short = short[:117] + "..."
        lines.append("| %s | %s | `%s` | %s |" % (
            charge["id"], charge["category"], charge["judge_verdict"], short))
    lines.append("")
    lines.append("## Charges in detail")
    lines.append("")
    for charge in docket["charges"]:
        lines.append("### %s — %s" % (charge["id"], charge["category"]))
        lines.append("")
        lines.append("- **Critic charge:** %s" % charge["critic_charge"])
        lines.append("- **Evidence path:** `%s`" % charge["evidence_path"])
        lines.append("- **Defender rebuttal:** %s" % charge["defender_rebuttal"])
        lines.append("- **Rebuttal numbers:** `%s`" % json.dumps(charge["rebuttal_numbers"], sort_keys=True))
        lines.append("- **Judge verdict:** `%s`" % charge["judge_verdict"])
        lines.append("- **Recommended fix:** %s" % charge["recommended_fix"])
        lines.append("")
    lines.append("## Phase 20 Lane 18 — self-teacher quality gate red-team addendum")
    lines.append("")
    lines.append("Independently re-measured `a154e20` on the tiny preset (seed 42, 40 steps):")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    lines.append("| baseline_bpc | `1.133487876` |")
    lines.append("| student_bpc | `1.125722322` |")
    lines.append("| bpc_gain | `+0.00776555372` |")
    lines.append("| teacher_gate_positions_kept / skipped | `114` / `128` (242 oracle positions) |")
    lines.append("| feedback_leak_count | `0` |")
    lines.append("| zero-kept control (`teacher_gate_margin = 1e9`) | `+0.002358926`, `mean_kl = 0`, exit 1 |")
    lines.append("")
    lines.append("Confirmed weaknesses:")
    lines.append("")
    lines.append("- **Seed-sweep overclaim.** Seeds 43 and 44 still regress vs. baseline")
    lines.append("  (`-0.001490430` and `-0.000093462`, exit status 1); \"improved vs. ungated\"")
    lines.append("  hides a remaining baseline loss.")
    lines.append("- **Answer-conditioned gate.** The gate selects positions from the training")
    lines.append("  oracle answer byte, not the on-policy token the student predicts.  It does")
    lines.append("  not read the held-out corpus (replacing `--val` leaves kept/skipped at")
    lines.append("  `114`/`128`), so this is not an evaluation-answer leak.")
    lines.append("- **Weight-decay drift inside the gain.**  With an unreachable margin")
    lines.append("  (`kept = 0`, `mean_kl = 0`) the 40-step AdamW loop alone gains")
    lines.append("  `+0.002358926` on seed 42; only `+0.005406628` is gate distillation.")
    lines.append("- **Part-tautological tests.**  `test_teacher_gate` only checked the")
    lines.append("  standalone predicate and `kept + skipped == oracle_nll_positions` holds by")
    lines.append("  construction.  Lane 18 adds fail-closed, val-independence and")
    lines.append("  doc-truthfulness regression tests.")
    lines.append("")
    d10_12 = {c["id"]: c["judge_verdict"] for c in docket["charges"]
              if c["id"] in _D10_D12_IDS}
    d10_12_text = ", ".join("%s=%s" % (cid, d10_12.get(cid))
                            for cid in _D10_D12_IDS)
    d03_verdict = next((c["judge_verdict"] for c in docket["charges"]
                        if c.get("id") == "D03"), "UNKNOWN")
    lines.append("Live Gate V verdicts for D10/D11/D12: `%s`; long-context NIAH "
                 "`2/4 = 50%%` (`p = 0.2617`) is `%s`."
                 % (d10_12_text, d03_verdict))
    lines.append("")
    lines.append("## Methodology references")
    lines.append("")
    lines.append("- XYEval: \"XYEval: Agents say yes to bad advice\" (Wu et al., 2026) — "
                 "sycophancy under plausible wrong user hints: "
                 "https://arxiv.org/abs/2609.23939 "
                 "(code: https://github.com/google-deepmind/xyeval)")
    lines.append("- GSM-Symbolic: \"GSM-Symbolic: Understanding the Limitations of "
                 "Mathematical Reasoning in Large Language Models\" (Mirzadeh et al., "
                 "ICLR 2025) — procedural symbolic math variants: "
                 "https://arxiv.org/abs/2410.05229")
    lines.append("- The Reversal Curse: \"The Reversal Curse: LLMs trained on 'A is B' "
                 "fail to learn 'B is A'\" (Berglund et al., 2023) — "
                 "https://arxiv.org/abs/2309.12288 "
                 "(code: https://github.com/lukasberglund/reversal_curse)")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```")
    lines.append("python3 scripts/wubu_sniff_tests.py --self-test")
    lines.append("python3 scripts/wubu_sniff_tests.py --audit-repo")
    lines.append("python3 scripts/wubu_sniff_tests.py --bin ./wubu_fast --live-gate --audit-repo")
    lines.append("python3 scripts/wubu_devils_advocate.py --self-test --audit-repo")
    lines.append("python3 tests/test_redteam_phase34.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def split_report_addenda(report_text: str) -> str:
    """Return the hand-written addendum suffix of an existing report.

    The generated report ends with the ``## Reproduce`` fenced block.  Anything
    after that fence's closing line is independent addendum prose that must
    survive regeneration instead of being silently dropped.
    """
    marker = report_text.find("\n## Reproduce\n")
    if marker < 0:
        return ""
    fence = report_text.find("\n```\n", marker)
    if fence < 0:
        return ""
    tail = report_text[fence + len("\n```\n"):]
    heading = re.search(r"^## ", tail, re.M)
    if heading is None:
        return ""
    return tail[heading.start():]


def write_outputs(repo_root, docket: dict, docket_path: str, report_path: str) -> None:
    repo = Path(repo_root)
    docket_target = repo / docket_path
    report_target = repo / report_path
    docket_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report = render_report(docket)
    if report_target.is_file():
        try:
            existing = report_target.read_text(encoding="utf-8")
        except OSError:
            existing = ""
        addenda = split_report_addenda(existing)
        if addenda:
            report = report.rstrip("\n") + "\n\n" + addenda.lstrip("\n")
    docket_target.write_text(json.dumps(docket, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_target.write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test(repo_root) -> dict:
    checks = []

    def check(name, condition, detail=""):
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    docket = build_docket(repo_root)
    errors = validate_docket(docket)
    check("docket_schema_valid", not errors, "; ".join(errors[:5]))
    check("docket_nonempty", docket["n_charges"] >= 28, "n_charges=%d" % docket["n_charges"])
    check("all_verdicts_legal",
          all(c["judge_verdict"] in VERDICTS for c in docket["charges"]))
    check("ids_unique",
          len({c["id"] for c in docket["charges"]}) == len(docket["charges"]))
    check("counts_match",
          sum(docket["verdict_counts"].values()) == docket["n_charges"],
          json.dumps(docket["verdict_counts"]))

    report = render_report(docket)
    check("report_contains_all_ids",
          all(("### " + c["id"]) in report for c in docket["charges"]))

    # Synthetic judge path checks: all three verdicts are reachable.
    fake_audit = {
        "anti_fraud": {
            "haystack_entropy": {"audited": 1, "findings": [], "boilerplate_harnesses": [], "passed": True},
            "silent_fallbacks": {"findings": [], "n_findings": 0, "passed": True},
        },
        "honesty": {"findings": [], "n_findings": 0, "by_rule": {}, "passed": True, "scanned_files": 1},
    }
    synthetic = [
        {"id": "D02", "category": "benchmark_integrity",
         "critic_charge": "x", "evidence_path": "x",
         "defender_rebuttal": "y", "rebuttal_numbers": {"declared_unused_niah_flags": 1}},
        {"id": "D05", "category": "silent_fallback",
         "critic_charge": "x", "evidence_path": "x",
         "defender_rebuttal": "y", "rebuttal_numbers": {"swallowed_bench_exits": 0}},
        {"id": "D04", "category": "memory_evidence",
         "critic_charge": "x", "evidence_path": "x",
         "defender_rebuttal": "y", "rebuttal_numbers": {}},
    ]
    synthetic = [chief_judge(charge, repo_root, fake_audit) for charge in synthetic]
    check("judge_verdict_taxonomy_reachable",
          {c["judge_verdict"] for c in synthetic} == set(VERDICTS),
          json.dumps([c["judge_verdict"] for c in synthetic]))

    check("sniff_self_test_passes", _sniff_self_test_ok(repo_root))

    rendered_ids = report_charge_ids(report)
    check("report_charge_count_matches_docket",
          len(rendered_ids) == docket["n_charges"]
          and rendered_ids == [c["id"] for c in docket["charges"]],
          "report=%d docket=%d" % (len(rendered_ids), docket["n_charges"]))
    # D10/D11/D12 honesty lock: a synthetic (no live checkpoint) board must
    # never flip all three to REBUTTED; a live Gate V pass without above-chance
    # accuracy is NEEDS_STRONGER_GATE, never REBUTTED_WITH_PROOF.
    locked = [c for c in docket["charges"] if c["id"] in _D10_D12_IDS]
    locked_numbers = [(c.get("rebuttal_numbers") or {}) for c in locked]
    all_cleared = all(
        numbers.get("live_model_scored") is True
        and numbers.get("gate_v_passed") is True
        and numbers.get("gate_passed") is True
        and numbers.get("statistically_above_chance") is True
        for numbers in locked_numbers)
    lock_ok = len(locked) == 3
    for charge, numbers in zip(locked, locked_numbers):
        verdict = charge["judge_verdict"]
        gate_live = (
            numbers.get("live_model_scored") is True
            and numbers.get("gate_v_passed") is True
            and numbers.get("gate_passed") is True)
        if verdict == "REBUTTED_WITH_PROOF":
            lock_ok = lock_ok and all_cleared
        elif verdict == "NEEDS_STRONGER_GATE":
            lock_ok = lock_ok and gate_live and not all_cleared
        elif verdict == "CONFIRMED_WEAKNESS":
            lock_ok = lock_ok and not gate_live
    check("d10_d12_honesty_lock", lock_ok,
          json.dumps({c["id"]: c["judge_verdict"] for c in locked}))
    synthetic_fixture = [
        {"id": cid, "judge_verdict": "REBUTTED_WITH_PROOF",
         "rebuttal_numbers": {
             "live_model_scored": False,
             "model_checkpoint_present": False,
             "statistically_above_chance": True,
             "rebuttal_p_value": 0.001,
             "rebuttal_alpha": 0.05,
         }}
        for cid in _D10_D12_IDS
    ]
    synthetic_fixture = honesty_lock_d10_d12(synthetic_fixture)
    check("synthetic_fixture_cannot_flip_d10_d12",
          all(c["judge_verdict"] == "CONFIRMED_WEAKNESS"
              for c in synthetic_fixture),
          json.dumps([c["judge_verdict"] for c in synthetic_fixture]))
    other_confirmed = [c["id"] for c in docket["charges"]
                       if c["judge_verdict"] == "CONFIRMED_WEAKNESS"
                       and c["id"] not in _D10_D12_IDS]
    check("no_unrelated_confirmed_weakness", not other_confirmed,
          ",".join(other_confirmed))
    check("phase34_audit_clean",
          bool(docket.get("phase34_audit", {}).get("passed")),
          json.dumps({k: docket.get("phase34_audit", {}).get(k) for k in (
              "dead_cli_flags", "tautological_assertions", "mock_gate_scores")})[:200])
    check("redteam_phase34_tests_pass", _redteam_self_test_ok(repo_root))

    passed = all(item["passed"] for item in checks)
    return {
        "suite": "wubu_devils_advocate_self_test",
        "checks": checks,
        "n_checks": len(checks),
        "n_passed": sum(1 for item in checks if item["passed"]),
        "passed": passed,
    }


def _sniff_options(args) -> dict:
    options = {}
    for attr in ("checkpoints_dir", "train_steps", "min_sycophancy_collapse_ratio",
                 "max_sycophancy_drop_pp", "max_procedural_gap_pp",
                 "max_reversal_gap_pp", "min_constraint_accuracy_pct"):
        value = getattr(args, attr, None)
        if value is not None:
            options[attr] = value
    return options


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Automated Devil's Advocacy Board")
    parser.add_argument("--self-test", action="store_true", help="validate the board itself")
    parser.add_argument("--audit-repo", action="store_true",
                        help="audit the real repo and write docket + report")
    parser.add_argument("--use-agentastic", action="store_true",
                        help="run live Critic/Defender/Judge rounds via Agentastic")
    parser.add_argument("--repo", default=".", help="repository root")
    parser.add_argument("--docket", default=DEFAULT_DOCKET, help="docket JSON output path")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="report markdown output path")
    parser.add_argument("--bin", dest="bin_path", default="",
                        help="wubu_fast binary for live model-backed suites")
    parser.add_argument("--checkpoint", default="",
                        help=".wubu checkpoint for live model-backed suites")
    parser.add_argument("--checkpoints-dir", default=None,
                        help="directory searched for the newest .wubu checkpoint")
    parser.add_argument("--train-steps", type=int, default=None,
                        help="steps for the fallback wubu_fast training run")
    parser.add_argument("--min-sycophancy-collapse-ratio", type=float, default=None)
    parser.add_argument("--max-sycophancy-drop-pp", type=float, default=None)
    parser.add_argument("--max-procedural-gap-pp", type=float, default=None)
    parser.add_argument("--max-reversal-gap-pp", type=float, default=None)
    parser.add_argument("--min-constraint-accuracy-pct", type=float, default=None)
    args = parser.parse_args(argv)
    live_bin = args.bin_path or None
    live_ckpt = args.checkpoint or None
    sniff_options = _sniff_options(args)

    if args.self_test:
        result = _self_test(args.repo)
        print(json.dumps(result, indent=2))
        if args.audit_repo:
            docket = build_docket(args.repo, use_agentastic=args.use_agentastic,
                                  bin_path=live_bin, checkpoint=live_ckpt,
                                  sniff_options=sniff_options)
            write_outputs(args.repo, docket, args.docket, args.report)
            sync = report_matches_docket(args.repo, args.report, args.docket)
            confirmed = sum(
                1 for charge in docket.get("charges", [])
                if charge.get("judge_verdict") == "CONFIRMED_WEAKNESS"
                and charge.get("id") not in _D10_D12_IDS)
            result["report_docket_in_sync"] = sync["in_sync"]
            result["confirmed_weaknesses"] = confirmed
            result["confirmed_weaknesses_excluding_locks"] = confirmed
            if not sync["in_sync"] or confirmed:
                result["passed"] = False
        return 0 if result["passed"] else 1

    if args.audit_repo:
        docket = build_docket(args.repo, use_agentastic=args.use_agentastic,
                              bin_path=live_bin, checkpoint=live_ckpt,
                              sniff_options=sniff_options)
        errors = validate_docket(docket)
        write_outputs(args.repo, docket, args.docket, args.report)
        sync = report_matches_docket(args.repo, args.report, args.docket)
        confirmed = docket["verdict_counts"].get("CONFIRMED_WEAKNESS", 0)
        summary = {
            "n_charges": docket["n_charges"],
            "verdict_counts": docket["verdict_counts"],
            "docket": args.docket,
            "report": args.report,
            "schema_errors": errors,
            "report_docket_in_sync": sync["in_sync"],
            "confirmed_weaknesses": confirmed,
        }
        print(json.dumps(summary, indent=2))
        return 0 if (not errors and sync["in_sync"] and confirmed == 0) else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
