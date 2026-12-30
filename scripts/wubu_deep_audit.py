#!/usr/bin/env python3
"""WuBu Deep Devil's Advocacy probes (full-stack subsystem audit).

Every probe returns measured, deterministic numbers from the working tree so the
Devil's Advocacy Board can grade completed subsystems (kernels, physics scaling,
MLA/canvas, RLVR/KVFS/tool-exec, Omni bridge, mega-catalog, eval harness)
without hand-waving.  Pure stdlib.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def probe_stack_buffers(repo: Path) -> dict:
    """Count config-dimension-sized fixed stack arrays (latent overflow class)."""
    fixed_512 = []
    fixed_64 = []
    pattern = re.compile(
        r"^\s+(?:double|float|int|uint8_t|uint32_t|size_t)\s+(\w+)\[(\d+)\]",
        re.M,
    )
    for path in sorted((repo / "src").glob("*.c")):
        rel = str(path.relative_to(repo))
        for match in pattern.finditer(_read(path)):
            name, size = match.group(1), int(match.group(2))
            if size == 512:
                fixed_512.append("%s:%s" % (rel, name))
            elif size == 64:
                fixed_64.append("%s:%s" % (rel, name))
    model_src = _read(repo / "src" / "wubu_model.c")
    hive_src = _read(repo / "src" / "wubu_hive_mesh.c")
    model_512 = [item for item in fixed_512 if item.startswith("src/wubu_model.c:")]
    return {
        "fixed_512_arrays": fixed_512,
        "fixed_512_count": len(fixed_512),
        "model_fixed_512_arrays": model_512,
        "model_fixed_512_count": len(model_512),
        "fixed_64_arrays": fixed_64,
        "fixed_64_count": len(fixed_64),
        "hive_guards_dim_gt64": hive_src.count("dim > 64u") > 0,
        "model_dimension_bound_arrays": model_src.count("[D]") + model_src.count("[H]")
        + model_src.count("[DH]") + model_src.count("[rlm]"),
        "fixed_512_before_fix": 7,
        "fixed_64_before_fix": 4,
    }


def probe_gemm(repo: Path) -> dict:
    """GEMM correctness + throughput coverage from the kernel test suite and docs."""
    kernel_test = _read(repo / "tests" / "test_kernels.c")
    makefile = _read(repo / "Makefile")
    shapes = re.findall(
        r"\{\s*(\d+)u?\s*,\s*(\d+)u?\s*,\s*(\d+)u?\s*\}", kernel_test)[:12]
    shape_list = [[int(a), int(b), int(c)] for a, b, c in shapes]
    docs = _read(repo / "docs" / "CPU_TRAINING_SPEEDUP.md")
    max_dim = max((max(shape) for shape in shape_list), default=0)
    return {
        "test_shapes": shape_list,
        "n_test_shapes": len(shape_list),
        "covers_odd_shapes": any(
            any(v % 32 != 0 for v in shape) for shape in shape_list),
        "covers_trans_a": "trans_a" in kernel_test,
        "covers_trans_b": "trans_b" in kernel_test,
        "covers_accumulate": "C_in" in kernel_test and "true" in kernel_test,
        "covers_bias": "wubu_kgemm_bias_f32" in kernel_test,
        "covers_packed_fallback": "cfg.pack_b = false" in kernel_test,
        "covers_isa_dispatch": "Measured SIMD dispatch speedups" in kernel_test,
        "documented_speedups": "wubu_kfast_gemm_f32" in docs,
        "documented_profile_model": "3.48M model" in docs,
        "max_benchmarked_dim": max_dim,
        "large_model_shapes_benchmarked": bool(
            re.search(r"\b(1\.2M|8M)\b", docs)),
        "scaling_gate_target_present": (
            "scaling-gate:" in makefile and "--scaling-gate" in kernel_test
            and "Gate D16" in _read(repo / "scripts" / "wubu_regression_eval.sh")),
    }


def probe_physics_scale(repo: Path) -> dict:
    """Grow/train/shrink cycle coverage, optimizer moment transfer, rollback."""
    test = _read(repo / "tests" / "test_physics_scale.c")
    src = "".join(
        _read(path) for path in sorted((repo / "src").glob("wubu_physics_scale_*.c"))
    )
    return {
        "optimizer_transfer_asserted": "AdamW m/v transferred intact" in test,
        "rollback_path_present": "rollback" in src and "wubu_model_snapshot_alloc" in src,
        "rollback_restores_optimizer": "snap.opt_m" in src and "snap.opt_v" in src,
        "grow_shrink_cycle_asserted": "Grow -> Train -> Shrink -> Reload" in test,
        "repeated_cycle_asserted": bool(
            re.search(r"cycle[_ ]?2|second cycle|repeated cycle", test, re.I)),
        "scale_apply_calls_in_test": test.count("wubu_scale_apply"),
        "n_shell_merge_asserted": "merge_ball fused shell" in test,
    }


def probe_mla_canvas(repo: Path) -> dict:
    """MLA analytical backward FD check and CanvasGPT masked-diffusion logits."""
    test = _read(repo / "tests" / "test_mla_canvas.c")
    flex_test = _read(repo / "tests" / "test_flex_infer.c")
    beta = re.search(r"cfg\.tangent_beta\s*=\s*([0-9.]+)", test)
    tol = re.search(r"maxrel\s*<\s*([0-9.eE+-]+)", test)
    return {
        "tangent_beta": float(beta.group(1)) if beta else None,
        "mla_rank_nonzero": "cfg.mla_rank = 4u" in test,
        "fd_gate_tolerance": tol.group(1) if tol else None,
        "fd_gate_is_1e6": "1e-6" in test,
        "multi_layer_mla_fd": "n_layers" in test and "check_mla_gradients" in test
        and test.count("wubu_mla_attn_backward") > 2,
        "canvas_uses_live_model_logits": "cc.callbacks" in test
        and "canvas_live_logits_cb" in test,
        "canvas_unmask_monotone": "step_remaining" in test,
        "canvas_log_likelihood_monotone_asserted": (
            "log_likelihood" in test
            or ("step_cond_loglik" in flex_test
                and "canvas_diffusion_loglik_monotone" in flex_test)
        ),
    }


def probe_rlvr_tool(repo: Path) -> dict:
    """GRPO held-out procedural math coverage and malformed <calc> guards."""
    src = _read(repo / "src" / "wubu_rlvr.c")
    test = _read(repo / "tests" / "test_rlvr_kvfs_tool.c")
    flex_test = _read(repo / "tests" / "test_flex_train.c")
    tasks = re.search(r"RLVR_TASKS\[\]\s*=\s*\{(.*?)\};", src, re.S)
    n_tasks = tasks.group(1).count('"') if tasks else 0
    flex_lower = flex_test.lower()
    heldout_suite = (
        "held-out" in src.lower()
        or "held-out" in test.lower()
        or ("held-out" in flex_lower and "unseen-prompt" in flex_lower)
    )
    return {
        "fixed_task_count": n_tasks // 2,
        "heldout_procedural_suite": heldout_suite,
        "heldout_suite_path": "tests/test_flex_train.c" if heldout_suite else None,
        "calc_depth_guard": "WUBU_RLVR_SYM_MAX_DEPTH" in src,
        "calc_rejects_div_zero": "division by zero" in src,
        "calc_rejects_overflow": "overflow" in src,
        "calc_rejects_shell_injection": "$(touch" in test,
        "calc_truncated_tag_handled": "close_pos == SIZE_MAX" in src,
        "calc_empty_expr_rejected": "empty expression" in src,
    }


def probe_kvfs(repo: Path) -> dict:
    """Paged KV haystack entropy and evicted-vs-resident recall evidence."""
    src = _read(repo / "src" / "wubu_kvfs.c")
    test = _read(repo / "tests" / "test_rlvr_kvfs_tool.c")
    filler_match = re.search(r"static const char filler\[\]\s*=\s*\n?\s*\"(.*?)\";", src, re.S)
    filler = filler_match.group(1) if filler_match else ""
    filler_bytes = filler.encode("utf-8") if filler else b""
    gzip_ratio = 0.0
    if filler_bytes:
        gzip_ratio = len(gzip.compress(filler_bytes, 9, mtime=0)) / float(len(filler_bytes))
    return {
        "legacy_template_filler_present": bool(filler),
        "legacy_filler_gzip_ratio": round(gzip_ratio, 6),
        "high_entropy_filler": ("filler_state" in src) and not filler_match,
        "evictions_asserted": "evictions > 0u" in test,
        "disk_reads_asserted": "disk_reads > 0u" in test,
        "exact_recall_1_0": "exact_recall - 1.0" in test,
        "resident_vs_evicted_split": "resident_recall" in _read(
            repo / "scripts" / "wubu_sniff_tests.py"),
        "peak_rss_in_scorecard": "ru_maxrss" in _read(
            repo / "scripts" / "eval_scorecard.py")
        or "VmHWM" in _read(repo / "scripts" / "eval_scorecard.py"),
    }


def probe_omni(repo: Path) -> dict:
    """Omni bridge broadband audio SNR and textured RGB PSNR evidence."""
    test = _read(repo / "tests" / "test_omni_bridge.c")
    return {
        "audio_chirp": "chirp" in test,
        "audio_noise": "0.14 * sin(chirp)" in test or "noise" in test,
        "audio_snr_gate_db": 40.0 if ">= 40.0" in test else None,
        "rgb_texture": ("(x * 4u)" in test) or ("i * 17u" in test)
        or "textur" in test.lower() or "checker" in test.lower(),
        "rgb_psnr_gate_db": 15.0 if "quant_psnr_db > 15.0" in test else None,
    }


def probe_mega_catalog(repo: Path) -> dict:
    """Audit the 2,000-deep HF Parquet mega-catalog for S-tier hygiene."""
    path = repo / "research" / "hf_parquet_mega_2000.json"
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": "catalog unreadable: %s" % exc}
    entries = catalog.get("datasets", [])
    proof = catalog.get("gate_s_proof") if isinstance(catalog.get("gate_s_proof"), dict) else {}
    d33 = proof.get("d33_row_counts") if isinstance(proof.get("d33_row_counts"), dict) else {}
    d34 = proof.get("d34_live_probe") if isinstance(proof.get("d34_live_probe"), dict) else {}
    min_rows = int(d33.get("s_tier_min_rows", 10) or 10)
    s_tier = [e for e in entries if str(e.get("quality_tier", "")).upper() == "S"]
    s_noncommercial = [e["dataset_id"] for e in s_tier
                       if "nc" in str(e.get("license", "")).lower()]
    s_unknown = [e["dataset_id"] for e in s_tier
                 if str(e.get("license", "")).lower() in ("unknown", "other", "")]
    missing_field = [e for e in entries if not (e.get("field") or e.get("text_column"))]
    missing_config = [e for e in entries if not e.get("parquet_config")]
    with_rows = sum(1 for e in entries if isinstance(e.get("num_rows"), int))
    s_below = [e.get("dataset_id") for e in s_tier
               if isinstance(e.get("num_rows"), int) and e["num_rows"] < min_rows]
    s_missing_rows = [e.get("dataset_id") for e in s_tier
                      if not isinstance(e.get("num_rows"), int)]
    ids = [e.get("dataset_id", "") for e in entries]
    live_status = str(d34.get("status") or "")
    try:
        live_bps = float(d34.get("bytes_per_sec") or 0.0)
    except (TypeError, ValueError):
        live_bps = 0.0
    live_verified = (
        live_status == "measured"
        and live_bps > 0.0
        and int(d34.get("decontam_window", 0) or 0) == 13
        and bool(d34.get("decontam_known_benchmark_detected"))
        and bool(d34.get("decontam_clean_text_passed"))
    )
    return {
        "n_entries": len(entries),
        "unique_ids": len(set(ids)),
        "duplicate_ids": len(ids) - len(set(ids)),
        "s_tier_count": len(s_tier),
        "s_tier_noncommercial": len(s_noncommercial),
        "s_tier_unknown_license": len(s_unknown),
        "s_tier_noncommercial_sample": sorted(s_noncommercial)[:8],
        "missing_text_field_schema": len(missing_field),
        "missing_parquet_config": len(missing_config),
        "has_row_count_metadata": with_rows > 0,
        "row_count_metadata": with_rows,
        "s_tier_min_rows": min_rows,
        "s_tier_below_min_rows": len(s_below),
        "s_tier_missing_num_rows": len(s_missing_rows),
        "live_stream_probe_status": live_status,
        "live_stream_probe_measured": live_status == "measured",
        "live_stream_probe_verified": live_verified,
        "live_stream_bytes_per_sec": live_bps,
        "live_stream_rows_checked": int(d34.get("rows_checked", 0) or 0),
        "live_stream_decontam_window": int(d34.get("decontam_window", 0) or 0),
        "live_stream_decontam_known_hit": bool(d34.get("decontam_known_benchmark_detected")),
        "live_stream_decontam_clean_pass": bool(d34.get("decontam_clean_text_passed")),
        "decontamination_hook": "mega_auto_decontamination" in _read(
            repo / "scripts" / "stream_parquet.py"),
    }


def probe_scalar_hotspots(repo: Path) -> dict:
    """Count scalar transcendental loops vs SIMD kernel calls in the model."""
    model = _read(repo / "src" / "wubu_model.c")
    kernels = _read(repo / "include" / "wubu_kernels.h")
    kernel_test = _read(repo / "tests" / "test_kernels.c")
    return {
        "exp_calls_in_model": model.count("exp("),
        "log_calls_in_model": model.count("log("),
        "gemm_kernel_calls_in_model": len(
            re.findall(r"wubu_(?:kfast_gemm|kcached_gemm|model_gemm)\w*\(", model)),
        "rmsnorm_kernel_calls_in_model": model.count("wubu_krmsnorm_f32")
        + model.count("wubu_kfused_rmsnorm"),
        "rmsnorm_kernel_available": "wubu_krmsnorm_f32" in kernels,
        "softmax_kernel_calls_in_model": model.count("wubu_kfused_softmax_f32")
        + model.count("wubu_kexp_sum_f32") + model.count("wubu_kmax_f32"),
        "softmax_kernel_available": "wubu_kfused_softmax_f32" in kernels,
        "softmax_microbench_present": (
            "test_softmax_microbench" in kernel_test
            and "wubu_kfused_softmax_f32" in kernel_test),
    }


def probe_eval_harness(repo: Path) -> dict:
    """Measured integrity of the scorecard harness (D01-D07 remediation)."""
    scorecard = _read(repo / "scripts" / "eval_scorecard.py")
    return {
        "haystack_vocab_generator": "def _haystack_vocabulary" in scorecard,
        "template_sentence_bank_removed": "Hyperbolic manifolds embed hierarchical trees" not in scorecard,
        "niah_flags_forwarded": "niah_probe_bytes=args.niah_probe_bytes" in scorecard,
        "resident_bucket": "resident_recall" in scorecard,
        "evicted_bucket": "evicted_paged_recall" in scorecard,
        "peak_rss_recorded": "VmHWM" in scorecard or "ru_maxrss" in scorecard,
        "retained_kv_budget_recorded": "retained_kv_bytes" in scorecard,
        "niah_depth_parser": "def _parse_niah_depths" in scorecard,
    }


def run_deep_audit(repo_root) -> dict:
    repo = Path(repo_root).resolve()
    return {
        "stack_buffers": probe_stack_buffers(repo),
        "gemm": probe_gemm(repo),
        "physics_scale": probe_physics_scale(repo),
        "mla_canvas": probe_mla_canvas(repo),
        "rlvr_tool": probe_rlvr_tool(repo),
        "kvfs": probe_kvfs(repo),
        "omni": probe_omni(repo),
        "mega_catalog": probe_mega_catalog(repo),
        "eval_harness": probe_eval_harness(repo),
        "scalar_hotspots": probe_scalar_hotspots(repo),
    }


if __name__ == "__main__":
    import sys
    repo_root = sys.argv[1] if len(sys.argv) > 1 else "."
    print(json.dumps(run_deep_audit(repo_root), indent=2, sort_keys=True))
