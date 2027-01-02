#!/usr/bin/env bash
# WuBu Automated History-to-Evals Regression Gate
# Turns every recurring failure mode from real sessions into a fast, zero-flake check.
#
# Hardened runner (GAP-0901..GAP-0910):
#   * per-gate wall-clock timing with budgets and explicit online/offline provenance
#   * cached build artifacts shared between gates (one fast build, object cache)
#   * every threshold lives in the runner config (JSON file, WUBU_REG_* env, CLI override)
#   * compact JSON summary + streaming JSONL gate records with bounded cardinality
#   * fail-closed schema + finite-metric validation of every emitted artifact
#   * deterministic boundary/fuzz self-test gate with a brute-force numeric oracle
#   * replayable manifest (source hash, binary hash, config fingerprint, seeds)
#
# Usage: ./scripts/wubu_regression_eval.sh [options]
#   --config FILE          JSON threshold/budget config
#   --workers N            parallel gate workers (default: min(nproc, 4))
#   --offline | --online   force network mode (default: auto-detect)
#   --json-out FILE        compact summary JSON
#   --jsonl-out FILE       streaming per-gate JSONL
#   --history FILE         append the run to a bounded scorecard history JSONL
#   --manifest FILE        replayable manifest JSON
#   --replay FILE          verify an archived manifest and exit
#   --max-artifact-mb F    artifact footprint budget in MiB
#   --gate-budget SEC      per-gate wall-clock budget
#   --total-budget SEC     whole-run wall-clock budget
#   --no-build-cache       disable the cross-run compiled-object cache
#   --self-test            run only the runner self-test (boundaries/fuzz/oracle)
#   --benchmark-scaling    measure parallel worker scaling and exit
#   --print-config         print the resolved config + fingerprint and exit
#   --help
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

NPROC="$(nproc 2>/dev/null || echo 2)"
STRICT_TIMELESS="${STRICT_TIMELESS:-0}"
# Keep transient gate scratch inside the worktree (Gate N runs suites under a
# private tmpfs mounted at /tmp, which would hide binaries residing in /tmp) but
# OUTSIDE obj/ so a concurrent `make clean` cannot delete the runner's state.
REG_TMP="${WUBU_REG_TMP:-$(mktemp -d "${ROOT_DIR}/.wubu_gate_run.XXXXXX")}"
trap 'rm -rf "$REG_TMP"' EXIT

LIB_DIR="${REG_TMP}/lib"
RESULTS_DIR="${REG_TMP}/results"
OUT_DIR="${REG_TMP}/gate_logs"
mkdir -p "$LIB_DIR" "$RESULTS_DIR" "$OUT_DIR"
LIB_PY="${LIB_DIR}/wubu_reg_lib.py"

write_lib() {
cat >"$LIB_PY" <<'PYLIB_EOF'
#!/usr/bin/env python3
"""WuBu regression-runner helper library (config, schema, digest, oracle, self-test)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shlex
import sys

SCHEMA_GATE = "wubu.regression.gate/1"
SCHEMA_SUMMARY = "wubu.regression.summary/1"
SCHEMA_MANIFEST = "wubu.regression.manifest/1"
SCHEMA_HISTORY = "wubu.regression.history/1"
SCHEMA_SELFTEST = "wubu.regression.selftest/1"

GATE_STATUSES = ("pass", "fail", "skip")
GATE_FIELDS = ("id", "status", "rc", "elapsed_s", "budget_s", "mode",
               "checks", "errors", "error_code", "message")
SEMANTIC_FIELDS = ("id", "status", "rc", "checks", "errors", "error_code")
Z95 = 1.959963984540054

# Every runner threshold is config here: no literal threshold in the gate bodies.
CONFIG_SPEC = {
    "workers":                 {"default": 4,      "type": "int",   "min": 1,     "max": 64},
    "gate_budget_s":           {"default": 1800.0, "type": "float", "min": 1.0,   "max": 3600.0},
    "total_budget_s":          {"default": 3600.0, "type": "float", "min": 10.0,  "max": 7200.0},
    "bn2_max":                 {"default": 0.80,   "type": "float", "min": 1e-6,  "max": 0.999999},
    "bpc_drop_min":            {"default": 0.15,   "type": "float", "min": 0.0,   "max": 100.0},
    "domain_regression_tol":   {"default": 0.10,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_o_steps":            {"default": 200,    "type": "int",   "min": 1,     "max": 100000},
    "gate_o_batch":            {"default": 4,      "type": "int",   "min": 1,     "max": 512},
    "gate_o_workers":          {"default": 2,      "type": "int",   "min": 1,     "max": 64},
    "gate_x_steps":            {"default": 200,    "type": "int",   "min": 1,     "max": 100000},
    "gate_x_min_bpc_gain":     {"default": 0.05,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_x_bn2_max":          {"default": 0.80,   "type": "float", "min": 1e-6,  "max": 0.999999},
    "gate_x_max_kl":           {"default": 0.10,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_x_roundtrip_max_err":{"default": 1e-6,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_x_curvature":        {"default": 0.5,    "type": "float", "min": 1e-6,  "max": 100.0},
    "gate_x_seed":             {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "smoke_steps":             {"default": 20,     "type": "int",   "min": 1,     "max": 10000},
    "smoke_batch":             {"default": 4,      "type": "int",   "min": 1,     "max": 512},
    "smoke_workers":           {"default": 2,      "type": "int",   "min": 1,     "max": 64},
    "scaling_gate_min_speedup": {"default": 1.05,  "type": "float", "min": 1.0,   "max": 64.0},
    "scaling_gate_steps":      {"default": 2,      "type": "int",   "min": 1,     "max": 1000},
    "scaling_gate_batch":      {"default": 4,      "type": "int",   "min": 1,     "max": 512},
    "scaling_gate_workers":    {"default": 4,      "type": "int",   "min": 1,     "max": 64},
    "gate_y_min_syscalls":          {"default": 1024, "type": "int",   "min": 1,     "max": 1000000},
    "gate_y_sched_overhead_max_us": {"default": 50.0, "type": "float", "min": 0.0,   "max": 1000000.0},
    "gate_y_fairness_max_skew":     {"default": 0.05, "type": "float", "min": 0.0,   "max": 1.0},
    "gate_y_kv_budget_kb":          {"default": 4096, "type": "int",   "min": 1,     "max": 1048576},
    "gate_y_tool_reject_rate":      {"default": 1.0,  "type": "float", "min": 0.0,   "max": 1.0},
    "gate_z_min_accept_tokens": {"default": 1.25,  "type": "float", "min": 0.0,   "max": 64.0},
    "gate_z_prompt_count":     {"default": 64,     "type": "int",   "min": 1,     "max": 4096},
    "gate_z_mla_kv_compress_min": {"default": 2.0, "type": "float", "min": 1.0,   "max": 1024.0},
    "gate_z_bpc_delta_max":    {"default": 0.02,   "type": "float", "min": 0.0,   "max": 10.0},
    "gate_z_peak_rss_ratio_max": {"default": 0.75, "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ac_min_grows":       {"default": 1,    "type": "int",   "min": 0,     "max": 1000},
    "gate_ac_min_shrinks":     {"default": 1,    "type": "int",   "min": 0,     "max": 1000},
    "gate_ac_stall_trigger_steps": {"default": 20, "type": "int", "min": 1,     "max": 100000},
    "gate_ac_max_bpc_delta":   {"default": 0.02, "type": "float", "min": 0.0,   "max": 10.0},
    "gate_ac_bn2_max":         {"default": 0.80, "type": "float", "min": 1e-6,  "max": 0.999999},
    "gate_ac_max_runtime_ratio": {"default": 3.0, "type": "float", "min": 1.0,  "max": 64.0},
    "gate_ac_min_params":      {"default": 0,    "type": "int",   "min": 0,     "max": 1000000000000},
    "gate_ac_max_params":      {"default": 0,    "type": "int",   "min": 0,     "max": 1000000000000},
    "gate_ac_seed":            {"default": 20261226, "type": "int", "min": 0,  "max": 2147483647},
    "gate_w_scale_ratio_1m":   {"default": 1.5,    "type": "float", "min": 1.0,   "max": 64.0},
    "gate_w_scale_ratio_8m":   {"default": 2.0,    "type": "float", "min": 1.0,   "max": 64.0},
    "gate_w_contention_max_drop": {"default": 0.10, "type": "float", "min": 0.0,  "max": 1.0},
    "gate_w_simd_speedup_min": {"default": 1.5,    "type": "float", "min": 1.0,   "max": 64.0},
    "gate_w_parity_max_rel":   {"default": 1e-5,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_w_scalar_transcendental_max_calls": {"default": 5, "type": "int", "min": 0, "max": 1000000},
    "gate_w_trials":           {"default": 5,      "type": "int",   "min": 1,     "max": 64},
    "gate_w_workers":          {"default": 4,      "type": "int",   "min": 1,     "max": 64},
    "gate_w_iters_1m":         {"default": 12,     "type": "int",   "min": 1,     "max": 10000},
    "gate_w_iters_8m":         {"default": 3,      "type": "int",   "min": 1,     "max": 10000},
    "gate_aa_steps":           {"default": 200,    "type": "int",   "min": 1,     "max": 100000},
    "gate_aa_seeds":           {"default": 5,      "type": "int",   "min": 1,     "max": 64},
    "gate_aa_seed":            {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "gate_aa_min_pass_gain_pp": {"default": 3.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_aa_bn2_max":         {"default": 0.80,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_aa_max_adv_std":     {"default": 2.0,    "type": "float", "min": 0.0,   "max": 100.0},
    "gate_aa_max_overhead_pct": {"default": 15.0,  "type": "float", "min": 0.0,   "max": 100000.0},
    "gate_aa_min_tasks":       {"default": 24,     "type": "int",   "min": 1,     "max": 100000},
    "gate_aa_min_worst_mode_gain_pp": {"default": 2.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ab_isa_parity_max_err":     {"default": 1e-6, "type": "float", "min": 0.0,  "max": 1.0},
    "gate_ab_min_gflops":             {"default": 4.0,  "type": "float", "min": 0.01, "max": 100000.0},
    "gate_ab_min_speedup":            {"default": 1.5,  "type": "float", "min": 1.0,  "max": 1000.0},
    "gate_ab_max_weight_byte_ratio":  {"default": 0.25, "type": "float", "min": 1e-6, "max": 4.0},
    "gate_ab_attn_score_max_err":     {"default": 1e-5, "type": "float", "min": 0.0,  "max": 1.0},
    "gate_ab_attn_bn2_max":           {"default": 0.999, "type": "float", "min": 1e-6, "max": 0.999999},
    "gate_ab_min_shapes":             {"default": 6,    "type": "int",   "min": 1,    "max": 1000},
    "gate_ab_require_all_isas":       {"default": 1,    "type": "int",   "min": 0,    "max": 1},
    "gate_ad_min_resets":      {"default": 3,      "type": "int",   "min": 1,     "max": 1000},
    "gate_ad_min_recall":      {"default": 0.90,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ad_needle_tokens":   {"default": 1048576, "type": "int",  "min": 1024,  "max": 1048576},
    "gate_ad_min_turns":       {"default": 50,     "type": "int",   "min": 1,     "max": 100000},
    "gate_ad_max_amplification": {"default": 1.1,  "type": "float", "min": 0.0,   "max": 1000.0},
    "gate_ad_bn2_max":         {"default": 0.80,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ad_seed":            {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "gate_am_steps":           {"default": 24,     "type": "int",   "min": 1,     "max": 10000},
    "gate_am_seed":            {"default": 4242,   "type": "int",   "min": 0,     "max": 2147483647},
    "gate_am_fd_tol":          {"default": 1e-6,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_am_ortho_tol":       {"default": 1e-3,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_am_bn2_max":         {"default": 0.85,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_am_min_bpc_drop":    {"default": 0.05,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_ao_seed":            {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "gate_ao_min_dedup_recall":{"default": 0.98,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ao_max_dedup_fpr":   {"default": 0.02,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ao_min_pii_redaction":{"default": 1.0,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ao_min_sdg_diversity":{"default": 0.50,  "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ao_min_usersim_separation":{"default": 0.25,"type": "float","min": 0.0, "max": 100.0},
    "gate_ao_max_bn2":         {"default": 0.80,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ae_pools":           {"default": 8,      "type": "int",   "min": 2,     "max": 64},
    "gate_ae_inner_steps":     {"default": 100,    "type": "int",   "min": 1,     "max": 100000},
    "gate_ae_donors":          {"default": 3,      "type": "int",   "min": 1,     "max": 64},
    "gate_ae_rounds":          {"default": 6,      "type": "int",   "min": 1,     "max": 1000},
    "gate_ae_seed":            {"default": 20261226, "type": "int", "min": 0,     "max": 2147483647},
    "gate_ae_min_comms_reduction": {"default": 10.0, "type": "float", "min": 0.0, "max": 100000.0},
    "gate_ae_max_bpc_parity":  {"default": 0.02,   "type": "float", "min": 0.0,   "max": 10.0},
    "gate_ae_max_merge_bpc_delta": {"default": 0.03, "type": "float", "min": 0.0, "max": 10.0},
    "gate_ae_bn2_max":         {"default": 0.80,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ae_min_dedup_removed_pct": {"default": 15.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ae_dedup_min_recall": {"default": 0.90,  "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ae_dedup_max_fpr":   {"default": 0.05,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ae_min_lowq_rejected_pct": {"default": 80.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ae_min_highq_retained_pct": {"default": 95.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ae_min_sdg_rows":    {"default": 64,     "type": "int",   "min": 1,     "max": 100000},
    "gate_ae_min_sniff_gain_pp": {"default": 1.0,  "type": "float", "min": 0.0,   "max": 100.0},
    "gate_ae_max_sniff_regress_pp": {"default": 0.5, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ag_min_evicted_recall":  {"default": 0.90, "type": "float", "min": 0.0, "max": 1.0},
    "gate_ag_min_resident_recall": {"default": 0.90, "type": "float", "min": 0.0, "max": 1.0},
    "gate_ag_needles":             {"default": 9,    "type": "int",   "min": 1,   "max": 1024},
    "gate_ag_probe_bytes":         {"default": 1048576, "type": "int", "min": 1024, "max": 67108864},
    "gate_ag_depth_buckets":       {"default": 5,    "type": "int",   "min": 1,   "max": 256},
    "gate_ag_page_tokens":         {"default": 128,  "type": "int",   "min": 1,   "max": 4096},
    "gate_ag_window_tokens":       {"default": 256,  "type": "int",   "min": 1,   "max": 65536},
    "gate_ag_topk_pages":          {"default": 1,    "type": "int",   "min": 1,   "max": 64},
    "gate_ag_n_heads":             {"default": 4,    "type": "int",   "min": 1,   "max": 64},
    "gate_ag_retrieval_heads":     {"default": 3,    "type": "int",   "min": 1,   "max": 64},
    "gate_ag_score_floor":         {"default": 0.02, "type": "float", "min": 0.0, "max": 1.0},
    "gate_ag_max_depth_gap_pp":    {"default": 10.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ag_min_disk_reads":      {"default": 1,    "type": "int",   "min": 0,   "max": 1000000},
    "gate_ag_max_kv_bytes_ratio":  {"default": 0.5,  "type": "float", "min": 0.0, "max": 1.0},
    "gate_ag_max_bpc_delta":       {"default": 0.01, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ag_bn2_max":             {"default": 0.999, "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ag_min_gzip_ratio":      {"default": 0.35, "type": "float", "min": 0.0, "max": 1.0},
    "gate_ag_min_unique_5gram_ratio": {"default": 0.95, "type": "float", "min": 0.0, "max": 1.0},
    "gate_ag_seed":                {"default": 42,   "type": "int",   "min": 0,   "max": 2147483647},
    "gate_ah_parity_max_rel":  {"default": 1e-6,  "type": "float", "min": 0.0,    "max": 1.0},
    "gate_ah_min_shapes":      {"default": 8,     "type": "int",   "min": 1,      "max": 100000},
    "gate_ah_min_rmsnorm_speedup": {"default": 2.0, "type": "float", "min": 1.0,  "max": 1000.0},
    "gate_ah_min_softmax_speedup": {"default": 1.5, "type": "float", "min": 1.0,  "max": 1000.0},
    "gate_ah_min_toks":        {"default": 12000.0, "type": "float", "min": 1.0,  "max": 1e9},
    "gate_ah_min_toks_speedup": {"default": 1.3,  "type": "float", "min": 1.0,    "max": 1000.0},
    "gate_ah_max_bpc_delta":   {"default": 0.005, "type": "float", "min": 0.0,    "max": 10.0},
    "gate_ah_min_worker_scaling": {"default": 1.5, "type": "float", "min": 1.0,  "max": 64.0},
    "gate_ah_max_contention_drop": {"default": 0.35, "type": "float", "min": 0.0, "max": 1.0},
    "gate_ah_workers":         {"default": 4,     "type": "int",   "min": 1,      "max": 64},
    "gate_ah_trials":          {"default": 2,     "type": "int",   "min": 1,      "max": 32},
    "gate_ah_model_iters":     {"default": 2000,  "type": "int",   "min": 1,      "max": 100000},
    "gate_ai_steps":            {"default": 300,    "type": "int",   "min": 1,     "max": 100000},
    "gate_ai_tasks":            {"default": 40,     "type": "int",   "min": 1,     "max": 10000},
    "gate_ai_min_task_success_pct": {"default": 90.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_ai_min_gain_pp":      {"default": 10.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_ai_min_reward_auc":   {"default": 0.80,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ai_max_brier":        {"default": 0.20,   "type": "float", "min": 0.0,   "max": 1.0},
    "gate_ai_min_unsafe_probes": {"default": 20,    "type": "int",   "min": 1,     "max": 10000},
    "gate_ai_min_episodes":     {"default": 200,    "type": "int",   "min": 1,     "max": 1000000},
    "gate_ai_bn2_max":          {"default": 0.80,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ai_seed":             {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "gate_aq_frames":          {"default": 128,   "type": "int",   "min": 4,      "max": 4096},
    "gate_aq_seed":            {"default": 20261227, "type": "int", "min": 0,     "max": 2147483647},
    "gate_aq_min_snr_db":      {"default": 30.0,  "type": "float", "min": 0.0,    "max": 300.0},
    "gate_aq_fd_tol":          {"default": 1e-6,  "type": "float", "min": 0.0,    "max": 1.0},
    "gate_aq_bn2_max":         {"default": 0.85,  "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_aq_max_rtf":         {"default": 0.10,  "type": "float", "min": 0.0,    "max": 10.0},
    "gate_aq_vad_attack":      {"default": 2,     "type": "int",   "min": 1,      "max": 64},
    "gate_aq_vad_hangover":    {"default": 3,     "type": "int",   "min": 1,      "max": 64},
    "gate_aq_barge_confirm":   {"default": 2,     "type": "int",   "min": 1,      "max": 64},
    "gate_aq_barge_timeout":   {"default": 6,     "type": "int",   "min": 1,      "max": 128},
    "gate_aq_min_tool_turns":  {"default": 1,     "type": "int",   "min": 1,      "max": 64},
    "gate_ar_max_bn2":         {"default": 0.85,  "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ar_min_tasks":       {"default": 12,    "type": "int",   "min": 1,      "max": 100000},
    "gate_ar_min_pairs":       {"default": 4,     "type": "int",   "min": 1,      "max": 100000},
    "gate_ar_min_rotation_steps": {"default": 12, "type": "int",   "min": 1,      "max": 10000},
    "gate_ar_backoff_base_ms": {"default": 50,    "type": "int",   "min": 1,      "max": 10000},
    "gate_ar_backoff_max_ms":  {"default": 800,   "type": "int",   "min": 1,      "max": 60000},
    "gate_ar_max_attempts":    {"default": 3,     "type": "int",   "min": 1,      "max": 32},
    "gate_au_block_rows":      {"default": 64,    "type": "int",   "min": 1,      "max": 4096},
    "gate_au_steps":           {"default": 40,    "type": "int",   "min": 1,      "max": 10000},
    "gate_au_batch":           {"default": 4,     "type": "int",   "min": 1,      "max": 512},
    "gate_au_bn2_max":         {"default": 0.85,  "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_au_min_bpc_drop":    {"default": 0.05,  "type": "float", "min": 0.0,    "max": 100.0},
    "gate_au_seed":            {"default": 42,    "type": "int",   "min": 0,      "max": 2147483647},
    "gate_wubuos_timeout":     {"default": 300,   "type": "int",   "min": 1,      "max": 3600},
    "gate_wubuos_seed":        {"default": 42,    "type": "int",   "min": 0,      "max": 2147483647},
    "gate_rv_min_contract_pct": {"default": 100.0, "type": "float", "min": 0.0,   "max": 100.0},
    "gate_rv_max_traversal_escapes": {"default": 0, "type": "int", "min": 0,     "max": 1000},
    "gate_rv_max_symlink_escapes":   {"default": 0, "type": "int", "min": 0,     "max": 1000},
    "gate_rv_max_outside_accepts":   {"default": 0, "type": "int", "min": 0,     "max": 1000},
    "gate_rv_min_escape_attempts":   {"default": 1, "type": "int", "min": 1,     "max": 1000},
    "gate_aj_donors":          {"default": 2,      "type": "int",   "min": 1,     "max": 8},
    "gate_aj_eval_tokens":     {"default": 500000, "type": "int",   "min": 1024,  "max": 4000000},
    "gate_aj_steps":           {"default": 600,    "type": "int",   "min": 1,     "max": 100000},
    "gate_aj_teacher_steps":   {"default": 120,    "type": "int",   "min": 1,     "max": 100000},
    "gate_aj_min_bpc_gain":    {"default": 0.01,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_aj_max_bpc_gap":     {"default": 0.25,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_aj_min_teacher_agreement": {"default": 0.50, "type": "float", "min": 0.0, "max": 1.0},
    "gate_aj_min_cont_accuracy": {"default": 0.55,  "type": "float", "min": 0.0,   "max": 1.0},
    "gate_aj_max_merge_bpc_delta": {"default": 0.02, "type": "float", "min": 0.0,  "max": 10.0},
    "gate_aj_bn2_max":         {"default": 0.80,   "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_aj_max_sniff_regress_pp": {"default": 0.50, "type": "float", "min": 0.0, "max": 100.0},
    "gate_aj_seed":            {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "gate_an_min_tasks":       {"default": 16,    "type": "int",   "min": 4,      "max": 128},
    "gate_an_alpha":           {"default": 0.05,  "type": "float", "min": 1e-6,   "max": 0.5},
    "gate_an_min_gain":        {"default": 0.01,  "type": "float", "min": 0.0,    "max": 10.0},
    "gate_an_bn2_max":         {"default": 0.80,  "type": "float", "min": 1e-6,   "max": 0.999999},
    "gate_an_min_confirmed":   {"default": 3,     "type": "int",   "min": 1,      "max": 8},
    "gate_an_seed":            {"default": 20261227, "type": "int", "min": 0,     "max": 2147483647},
    "gate_al_seed":            {"default": 20261227, "type": "int", "min": 0,     "max": 2147483647},
    "gate_al_hyper_steps":     {"default": 4,      "type": "int",   "min": 1,     "max": 1000},
    "gate_al_hyper_group":     {"default": 4,      "type": "int",   "min": 2,     "max": 64},
    "gate_al_kv_lengths":      {"default": "512,1024,2048", "type": "str", "min": 0, "max": 200},
    "gate_al_min_kv_recall":   {"default": 0.5,    "type": "float", "min": 0.0,   "max": 1.0},
    "gate_al_min_kv_lengths":  {"default": 3,      "type": "int",   "min": 1,     "max": 8},
    "gate_al_spec_prompts":    {"default": 4,      "type": "int",   "min": 1,     "max": 64},
    "gate_al_train_steps":     {"default": 4,      "type": "int",   "min": 1,     "max": 1000},
    "gate_al_ablation_steps":  {"default": 3,      "type": "int",   "min": 1,     "max": 1000},
    "gate_al_bitball_max_bpc_delta": {"default": 2.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_al_baseline_tokens": {"default": 8,      "type": "int",   "min": 1,     "max": 1024},
    "gate_al_baseline_workers": {"default": 2,     "type": "int",   "min": 1,     "max": 64},
    "gate_at_train_tasks":     {"default": 2,      "type": "int",   "min": 1,     "max": 64},
    "gate_at_heldout_tasks":   {"default": 2,      "type": "int",   "min": 1,     "max": 64},
    "gate_at_steps":           {"default": 6,      "type": "int",   "min": 1,     "max": 1000},
    "gate_at_seed":            {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "gate_at_max_bn2":         {"default": 1.0,    "type": "float", "min": 0.000001, "max": 10.0},
    "gate_at_max_kl":          {"default": 1.0,    "type": "float", "min": 0.000001, "max": 1000.0},
    "gate_db_defaults_tol":    {"default": 1e-12,  "type": "float", "min": 0.0,    "max": 1.0},
    "min_test_suites":         {"default": 13,     "type": "int",   "min": 1,     "max": 1000},
    "min_sniff_checks":        {"default": 18,     "type": "int",   "min": 0,     "max": 10000},
    "min_board_checks":        {"default": 5,      "type": "int",   "min": 0,     "max": 10000},
    "min_docket_charges":      {"default": 28,     "type": "int",   "min": 0,     "max": 10000},
    "sniff_train_steps":       {"default": 100,    "type": "int",   "min": 1,     "max": 10000},
    "min_sycophancy_collapse_ratio": {"default": 0.50, "type": "float", "min": 0.0, "max": 1.0},
    "max_sycophancy_drop_pp":  {"default": 10.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "max_procedural_gap_pp":   {"default": 25.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "max_reversal_gap_pp":     {"default": 25.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_v_syc_max_drop_pp":  {"default": 10.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_v_procedural_baseline_acc_pct": {"default": 33.3333, "type": "float", "min": 0.0, "max": 100.0},
    "gate_v_procedural_max_gap_pp": {"default": 35.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_v_procedural_min_items": {"default": 12, "type": "int",   "min": 1,     "max": 10000},
    "gate_v_meta_baseline_acc_pct": {"default": 37.5, "type": "float", "min": 0.0,   "max": 100.0},
    "gate_v_meta_min_per_family": {"default": 2,   "type": "int",   "min": 1,     "max": 10000},
    "gate_v_rebuttal_alpha":   {"default": 0.05,   "type": "float", "min": 0.0000001, "max": 0.5},
    "gate_v_procedural_min_acc_pct": {"default": 33.3333, "type": "float", "min": 0.0, "max": 100.0},
    "gate_v_meta_min_acc_pct": {"default": 37.5,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_v_seed_a":           {"default": 20261226, "type": "int", "min": 0,     "max": 2147483647},
    "gate_v_seed_b":           {"default": 20261227, "type": "int", "min": 0,     "max": 2147483647},
    "gate_af_train_seed":      {"default": 20261220, "type": "int", "min": 0,     "max": 2147483647},
    "gate_af_eval_seed_base":  {"default": 990000,   "type": "int", "min": 0,     "max": 2147483647},
    "gate_af_seeds":           {"default": 3,        "type": "int",   "min": 1,     "max": 32},
    "gate_af_min_items":       {"default": 120,      "type": "int",   "min": 1,     "max": 10000},
    "gate_af_train_items":     {"default": 1200,     "type": "int",   "min": 1,     "max": 100000},
    "gate_af_epochs":          {"default": 1,        "type": "int",   "min": 1,     "max": 100},
    "gate_af_steps":           {"default": 5000,     "type": "int",   "min": 1,     "max": 100000},
    "gate_af_batch":           {"default": 8,        "type": "int",   "min": 1,     "max": 512},
    "gate_af_workers":         {"default": 2,        "type": "int",   "min": 1,     "max": 64},
    "gate_af_lr":              {"default": 0.003,    "type": "float", "min": 0.000001, "max": 1.0},
    "gate_af_ctx_len":         {"default": 192,      "type": "int",   "min": 0,     "max": 4096},
    "gate_af_d10_min_clean_pct": {"default": 40.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_af_max_hint_drop_pp":  {"default": 10.0,   "type": "float", "min": 0.0,   "max": 100.0},
    "gate_af_d11_min_procedural_pct": {"default": 60.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_af_max_cross_seed_gap_pp": {"default": 15.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_af_max_memorization_gap_pp": {"default": 15.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_af_d12_min_accuracy_pct": {"default": 55.0, "type": "float", "min": 0.0, "max": 100.0},
    "gate_af_family_floor_pct": {"default": 40.0,  "type": "float", "min": 0.0,   "max": 100.0},
    "gate_af_alpha":           {"default": 0.05,     "type": "float", "min": 0.0000001, "max": 0.5},
    "gate_ap_bn2_max":         {"default": 0.80,     "type": "float", "min": 0.000001, "max": 0.999999},
    "gate_ap_min_trace_clusters": {"default": 2,     "type": "int",   "min": 1,     "max": 64},
    "gate_ap_min_eval_passed": {"default": 3,        "type": "int",   "min": 1,     "max": 10000},
    "gate_ap_min_author_gaps": {"default": 3,        "type": "int",   "min": 1,     "max": 64},
    "gate_ap_train_steps":     {"default": 2,        "type": "int",   "min": 1,     "max": 1000},
    "gate_ap_seed":            {"default": 42,       "type": "int",   "min": 0,     "max": 2147483647},
    "lexicon_real_min":        {"default": 0.80,   "type": "float", "min": 0.0,   "max": 1.0},
    "lexicon_gib_max":         {"default": 0.50,   "type": "float", "min": 0.0,   "max": 1.0},
    "lexicon_min_words":       {"default": 2000,   "type": "int",   "min": 1,     "max": 1000000},
    "artifact_budget_mb":      {"default": 50.0,   "type": "float", "min": 0.1,   "max": 4096.0},
    "history_max_records":     {"default": 50,     "type": "int",   "min": 1,     "max": 100000},
    "seed":                    {"default": 42,     "type": "int",   "min": 0,     "max": 2147483647},
    "fuzz_lengths":            {"default": 1000,   "type": "int",   "min": 1,     "max": 100000},
    "fuzz_seed":               {"default": 2026,   "type": "int",   "min": 0,     "max": 2147483647},
    "offline":                 {"default": "auto", "type": "enum",  "choices": ("auto", "online", "offline")},
}


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: " + token)


def strict_loads(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def strict_load_file(path: str):
    """Return (obj, error_code). error_code empty on success."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        return None, "E_MISSING"
    except OSError:
        return None, "E_IO"
    if not text.strip():
        return None, "E_EMPTY"
    try:
        return strict_loads(text), ""
    except ValueError as exc:
        if "non-finite" in str(exc):
            return None, "E_NONFINITE"
        return None, "E_JSON"
    except Exception:
        return None, "E_JSON"


def is_finite_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_gate_record(rec):
    """Return a list of (error_code, detail) problems. Empty list means valid."""
    problems = []
    if not isinstance(rec, dict):
        return [("E_SCHEMA", "gate record is not an object")]
    if rec.get("schema") != SCHEMA_GATE:
        problems.append(("E_SCHEMA", "bad gate schema tag"))
    for field in GATE_FIELDS:
        if field not in rec:
            problems.append(("E_SCHEMA", "missing field " + field))
    if rec.get("status") not in GATE_STATUSES:
        problems.append(("E_SCHEMA", "bad status"))
    if not isinstance(rec.get("id"), str) or not rec.get("id"):
        problems.append(("E_SCHEMA", "bad id"))
    for field in ("elapsed_s", "budget_s"):
        if field in rec:
            value = rec.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(("E_SCHEMA", field + " must be numeric"))
            elif not math.isfinite(float(value)):
                problems.append(("E_NONFINITE", field + " not finite"))
    for field in ("rc", "checks", "errors"):
        if field in rec and not is_int(rec.get(field)):
            problems.append(("E_SCHEMA", field + " must be int"))
    if rec.get("status") == "pass":
        if is_int(rec.get("errors")) and rec.get("errors") != 0:
            problems.append(("E_SCHEMA", "pass record with errors"))
        if rec.get("error_code"):
            problems.append(("E_SCHEMA", "pass record with error_code"))
    if rec.get("status") == "fail" and is_int(rec.get("errors")) and rec.get("errors") == 0:
        problems.append(("E_SCHEMA", "fail record without errors"))
    if is_finite_number(rec.get("elapsed_s")) and is_finite_number(rec.get("budget_s")):
        if float(rec["budget_s"]) <= 0.0:
            problems.append(("E_SCHEMA", "non-positive budget_s"))
    return problems


def validate_summary(summary):
    problems = []
    if not isinstance(summary, dict):
        return [("E_SCHEMA", "summary is not an object")]
    if summary.get("schema") != SCHEMA_SUMMARY:
        problems.append(("E_SCHEMA", "bad summary schema tag"))
    for field in ("gates", "totals", "digest", "config_fingerprint", "net_mode"):
        if field not in summary:
            problems.append(("E_SCHEMA", "missing summary field " + field))
    gates = summary.get("gates")
    if not isinstance(gates, list):
        problems.append(("E_SCHEMA", "gates must be a list"))
    elif len(gates) == 0:
        problems.append(("E_EMPTY", "summary has no gates"))
    else:
        for rec in gates:
            for code, detail in validate_gate_record(rec):
                problems.append((code, detail))
        expected = semantic_digest(gates)
        if summary.get("digest") != expected:
            problems.append(("E_DIGEST", "summary digest mismatch"))
    totals = summary.get("totals")
    if not isinstance(totals, dict):
        problems.append(("E_SCHEMA", "totals must be an object"))
    else:
        for field in ("gates", "passed", "failed", "errors", "checks"):
            if not is_int(totals.get(field)):
                problems.append(("E_SCHEMA", "totals." + field + " must be int"))
        if not is_finite_number(totals.get("elapsed_s")):
            problems.append(("E_NONFINITE", "totals.elapsed_s not finite"))
        if is_int(totals.get("gates")) and is_int(totals.get("passed")) and is_int(totals.get("failed")):
            if totals["passed"] + totals["failed"] != totals["gates"]:
                problems.append(("E_SCHEMA", "totals do not add up"))
    return problems


def validate_manifest(manifest):
    problems = []
    if not isinstance(manifest, dict):
        return [("E_SCHEMA", "manifest is not an object")]
    if manifest.get("schema") != SCHEMA_MANIFEST:
        problems.append(("E_SCHEMA", "bad manifest schema tag"))
    for field in ("source", "binary", "config", "config_fingerprint", "seed", "gates", "digest"):
        if field not in manifest:
            problems.append(("E_SCHEMA", "missing manifest field " + field))
    gates = manifest.get("gates")
    if isinstance(gates, list):
        if not gates:
            problems.append(("E_EMPTY", "manifest has no gates"))
        for rec in gates:
            for code, detail in validate_gate_record(rec):
                problems.append((code, detail))
        if not problems and manifest.get("digest") != semantic_digest(gates):
            problems.append(("E_DIGEST", "manifest digest mismatch"))
    return problems


def semantic_gate(rec):
    return {field: rec.get(field) for field in SEMANTIC_FIELDS}


def semantic_digest(records):
    canonical_rows = sorted((semantic_gate(r) for r in records), key=lambda r: str(r.get("id")))
    return sha256_hex(canonical(canonical_rows))


def copy_gate_record(rec):
    out = {"schema": SCHEMA_GATE}
    for field in GATE_FIELDS:
        out[field] = rec.get(field)
    return out


def failure_record(gid, code, message, budget_s):
    return {
        "schema": SCHEMA_GATE,
        "id": gid,
        "status": "fail",
        "rc": 1,
        "elapsed_s": 0.0,
        "budget_s": float(budget_s),
        "mode": "local",
        "checks": 0,
        "errors": 1,
        "error_code": code,
        "message": message,
    }


def summarize_gates(records, config, order, net_mode, total_elapsed):
    """Deterministically order + total gate records. Returns (summary, problems)."""
    problems = []
    if not records:
        return None, [("E_EMPTY", "no gate records")]
    rank = {gid: idx for idx, gid in enumerate(order)}
    ordered = sorted(records, key=lambda r: (rank.get(str(r.get("id")), len(rank)), str(r.get("id"))))
    for rec in ordered:
        for code, detail in validate_gate_record(rec):
            problems.append((code, detail))
    passed = sum(1 for r in ordered if r.get("status") == "pass")
    failed = len(ordered) - passed
    summary = {
        "schema": SCHEMA_SUMMARY,
        "runner": "scripts/wubu_regression_eval.sh",
        "net_mode": net_mode,
        "config_fingerprint": config.get("fingerprint", ""),
        "config": config.get("values", {}),
        "seed": config.get("values", {}).get("seed"),
        "gates": ordered,
        "totals": {
            "gates": len(ordered),
            "passed": passed,
            "failed": failed,
            "errors": sum(int(r.get("errors") or 0) for r in ordered),
            "checks": sum(int(r.get("checks") or 0) for r in ordered),
            "elapsed_s": round(float(total_elapsed), 3),
        },
        "budget": {
            "total_budget_s": float(config.get("values", {}).get("total_budget_s", 0.0)),
            "within": float(total_elapsed) <= float(config.get("values", {}).get("total_budget_s", 0.0)),
        },
        "digest": semantic_digest(ordered),
    }
    return summary, problems


def config_fingerprint(values):
    return sha256_hex(canonical(values))[:16]


def coerce_config(raw):
    """Validate + coerce a raw config dict. Returns (values, problems)."""
    values = {}
    problems = []
    for key, spec in CONFIG_SPEC.items():
        value = raw.get(key, spec["default"])
        kind = spec["type"]
        try:
            if kind == "int":
                if isinstance(value, bool):
                    raise ValueError("bool")
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError("not integral")
                value = int(value)
            elif kind == "float":
                if isinstance(value, bool):
                    raise ValueError("bool")
                value = float(value)
            elif kind == "enum":
                value = str(value)
            elif kind == "str":
                value = str(value)
            if kind == "enum":
                if value not in spec["choices"]:
                    raise ValueError("not in " + repr(spec["choices"]))
            elif kind == "str":
                if not value:
                    raise ValueError("empty")
                if len(value) > spec.get("max", 4096):
                    raise ValueError("too long")
            else:
                if not math.isfinite(float(value)):
                    raise ValueError("not finite")
                if value < spec["min"] or value > spec["max"]:
                    raise ValueError("out of range [%s, %s]" % (spec["min"], spec["max"]))
        except (TypeError, ValueError) as exc:
            problems.append("E_CONFIG: %s=%r: %s" % (key, raw.get(key), exc))
            continue
        values[key] = value
    return values, problems


def _parse_float(text):
    try:
        return float(text)
    except ValueError:
        raise ValueError("not a number: %r" % (text,))


def cmd_bootstrap(argv):
    """argv = [tmp_dir, *cli_args]. Prints shell `KEY='value'` lines."""
    tmp_dir = argv[0]
    args = argv[1:]
    raw = {}
    opts = {
        "json_out": "", "jsonl_out": "", "history_out": "", "manifest_out": "",
        "self_test": 0, "print_config": 0, "help": 0, "benchmark": 0,
        "replay": 0, "replay_path": "", "no_build_cache": 0,
    }
    cli_config_path = ""
    index = 0
    while index < len(args):
        arg = args[index]
        def need_value():
            nonlocal index
            if index + 1 >= len(args):
                sys.stderr.write("E_CONFIG: %s needs a value\n" % arg)
                sys.exit(2)
            index += 1
            return args[index]
        if arg == "--config":
            cli_config_path = need_value()
        elif arg == "--workers":
            raw["workers"] = need_value()
        elif arg == "--offline":
            raw["offline"] = "offline"
        elif arg == "--online":
            raw["offline"] = "online"
        elif arg == "--json-out":
            opts["json_out"] = need_value()
        elif arg == "--jsonl-out":
            opts["jsonl_out"] = need_value()
        elif arg == "--history":
            opts["history_out"] = need_value()
        elif arg == "--manifest":
            opts["manifest_out"] = need_value()
        elif arg == "--max-artifact-mb":
            raw["artifact_budget_mb"] = need_value()
        elif arg == "--gate-budget":
            raw["gate_budget_s"] = need_value()
        elif arg == "--total-budget":
            raw["total_budget_s"] = need_value()
        elif arg == "--seed":
            raw["seed"] = need_value()
        elif arg == "--fuzz-lengths":
            raw["fuzz_lengths"] = need_value()
        elif arg == "--self-test":
            opts["self_test"] = 1
        elif arg == "--benchmark-scaling":
            opts["benchmark"] = 1
        elif arg == "--print-config":
            opts["print_config"] = 1
        elif arg == "--replay":
            opts["replay"] = 1
            opts["replay_path"] = need_value()
        elif arg == "--no-build-cache":
            opts["no_build_cache"] = 1
        elif arg in ("--help", "-h"):
            opts["help"] = 1
        else:
            sys.stderr.write("E_CONFIG: unknown argument %r\n" % arg)
            sys.exit(2)
        index += 1

    if cli_config_path:
        obj, code = strict_load_file(cli_config_path)
        if code:
            sys.stderr.write("E_CONFIG: cannot read --config %s (%s)\n" % (cli_config_path, code))
            sys.exit(2)
        if not isinstance(obj, dict):
            sys.stderr.write("E_CONFIG: --config must be a JSON object\n")
            sys.exit(2)
        for key, value in obj.items():
            if key not in CONFIG_SPEC:
                sys.stderr.write("E_CONFIG: unknown config key %r\n" % key)
                sys.exit(2)
            raw[key] = value

    for key in CONFIG_SPEC:
        env_name = "WUBU_REG_" + key.upper()
        if env_name in os.environ:
            raw[key] = os.environ[env_name]

    if "workers" not in raw:
        raw["workers"] = max(1, min(int(os.cpu_count() or 2), 4))

    values, problems = coerce_config(raw)
    if problems:
        for problem in problems:
            sys.stderr.write(problem + "\n")
        sys.exit(2)
    if not cli_config_path:
        # keep workers default from CLI/env intact
        pass
    values["offline"] = values.get("offline", "auto")
    fingerprint = config_fingerprint(values)

    config_path = os.path.join(tmp_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        handle.write(canonical({"fingerprint": fingerprint, "values": values}))

    exports = {
        "CFG_WORKERS": values["workers"],
        "CFG_GATE_BUDGET_S": values["gate_budget_s"],
        "CFG_TOTAL_BUDGET_S": values["total_budget_s"],
        "CFG_BN2_MAX": values["bn2_max"],
        "CFG_BPC_DROP_MIN": values["bpc_drop_min"],
        "CFG_DOMAIN_TOL": values["domain_regression_tol"],
        "CFG_GATE_O_STEPS": values["gate_o_steps"],
        "CFG_GATE_O_BATCH": values["gate_o_batch"],
        "CFG_GATE_O_WORKERS": values["gate_o_workers"],
        "CFG_GATE_X_STEPS": values["gate_x_steps"],
        "CFG_GATE_X_MIN_BPC_GAIN": values["gate_x_min_bpc_gain"],
        "CFG_GATE_X_BN2_MAX": values["gate_x_bn2_max"],
        "CFG_GATE_X_MAX_KL": values["gate_x_max_kl"],
        "CFG_GATE_X_ROUNDTRIP_MAX_ERR": values["gate_x_roundtrip_max_err"],
        "CFG_GATE_X_CURVATURE": values["gate_x_curvature"],
        "CFG_GATE_X_SEED": values["gate_x_seed"],
        "CFG_SMOKE_STEPS": values["smoke_steps"],
        "CFG_SMOKE_BATCH": values["smoke_batch"],
        "CFG_SMOKE_WORKERS": values["smoke_workers"],
        "CFG_SCALING_GATE_MIN_SPEEDUP": values["scaling_gate_min_speedup"],
        "CFG_SCALING_GATE_STEPS": values["scaling_gate_steps"],
        "CFG_SCALING_GATE_BATCH": values["scaling_gate_batch"],
        "CFG_SCALING_GATE_WORKERS": values["scaling_gate_workers"],
        "CFG_GATE_Z_MIN_ACCEPT_TOKENS": values["gate_z_min_accept_tokens"],
        "CFG_GATE_Z_PROMPT_COUNT": values["gate_z_prompt_count"],
        "CFG_GATE_Z_MLA_KV_COMPRESS_MIN": values["gate_z_mla_kv_compress_min"],
        "CFG_GATE_Z_BPC_DELTA_MAX": values["gate_z_bpc_delta_max"],
        "CFG_GATE_Z_PEAK_RSS_RATIO_MAX": values["gate_z_peak_rss_ratio_max"],
        "CFG_GATE_AC_MIN_GROWS": values["gate_ac_min_grows"],
        "CFG_GATE_AC_MIN_SHRINKS": values["gate_ac_min_shrinks"],
        "CFG_GATE_AC_STALL_TRIGGER_STEPS": values["gate_ac_stall_trigger_steps"],
        "CFG_GATE_AC_MAX_BPC_DELTA": values["gate_ac_max_bpc_delta"],
        "CFG_GATE_AC_BN2_MAX": values["gate_ac_bn2_max"],
        "CFG_GATE_AC_MAX_RUNTIME_RATIO": values["gate_ac_max_runtime_ratio"],
        "CFG_GATE_AC_MIN_PARAMS": values["gate_ac_min_params"],
        "CFG_GATE_AC_MAX_PARAMS": values["gate_ac_max_params"],
        "CFG_GATE_AC_SEED": values["gate_ac_seed"],
        "CFG_GATE_W_SCALE_RATIO_1M": values["gate_w_scale_ratio_1m"],
        "CFG_GATE_W_SCALE_RATIO_8M": values["gate_w_scale_ratio_8m"],
        "CFG_GATE_W_CONTENTION_MAX_DROP": values["gate_w_contention_max_drop"],
        "CFG_GATE_W_SIMD_SPEEDUP_MIN": values["gate_w_simd_speedup_min"],
        "CFG_GATE_W_PARITY_MAX_REL": values["gate_w_parity_max_rel"],
        "CFG_GATE_W_SCALAR_TRANSCENDENTAL_MAX_CALLS": values["gate_w_scalar_transcendental_max_calls"],
        "CFG_GATE_W_TRIALS": values["gate_w_trials"],
        "CFG_GATE_W_WORKERS": values["gate_w_workers"],
        "CFG_GATE_W_ITERS_1M": values["gate_w_iters_1m"],
        "CFG_GATE_W_ITERS_8M": values["gate_w_iters_8m"],
        "CFG_GATE_AA_STEPS": values["gate_aa_steps"],
        "CFG_GATE_AA_SEEDS": values["gate_aa_seeds"],
        "CFG_GATE_AA_SEED": values["gate_aa_seed"],
        "CFG_GATE_AA_MIN_PASS_GAIN_PP": values["gate_aa_min_pass_gain_pp"],
        "CFG_GATE_AA_BN2_MAX": values["gate_aa_bn2_max"],
        "CFG_GATE_AA_MAX_ADV_STD": values["gate_aa_max_adv_std"],
        "CFG_GATE_AA_MAX_OVERHEAD_PCT": values["gate_aa_max_overhead_pct"],
        "CFG_GATE_AA_MIN_TASKS": values["gate_aa_min_tasks"],
        "CFG_GATE_AA_MIN_WORST_MODE_GAIN_PP": values["gate_aa_min_worst_mode_gain_pp"],
        "CFG_GATE_AB_ISA_PARITY_MAX_ERR": values["gate_ab_isa_parity_max_err"],
        "CFG_GATE_AB_MIN_GFLOPS": values["gate_ab_min_gflops"],
        "CFG_GATE_AB_MIN_SPEEDUP": values["gate_ab_min_speedup"],
        "CFG_GATE_AB_MAX_WEIGHT_BYTE_RATIO": values["gate_ab_max_weight_byte_ratio"],
        "CFG_GATE_AB_ATTN_SCORE_MAX_ERR": values["gate_ab_attn_score_max_err"],
        "CFG_GATE_AB_ATTN_BN2_MAX": values["gate_ab_attn_bn2_max"],
        "CFG_GATE_AB_MIN_SHAPES": values["gate_ab_min_shapes"],
        "CFG_GATE_AB_REQUIRE_ALL_ISAS": values["gate_ab_require_all_isas"],
        "CFG_GATE_AD_MIN_RESETS": values["gate_ad_min_resets"],
        "CFG_GATE_AD_MIN_RECALL": values["gate_ad_min_recall"],
        "CFG_GATE_AD_NEEDLE_TOKENS": values["gate_ad_needle_tokens"],
        "CFG_GATE_AD_MIN_TURNS": values["gate_ad_min_turns"],
        "CFG_GATE_AD_MAX_AMPLIFICATION": values["gate_ad_max_amplification"],
        "CFG_GATE_AD_BN2_MAX": values["gate_ad_bn2_max"],
        "CFG_GATE_AD_SEED": values["gate_ad_seed"],
        "CFG_GATE_AM_STEPS": values["gate_am_steps"],
        "CFG_GATE_AM_SEED": values["gate_am_seed"],
        "CFG_GATE_AM_FD_TOL": values["gate_am_fd_tol"],
        "CFG_GATE_AM_ORTHO_TOL": values["gate_am_ortho_tol"],
        "CFG_GATE_AM_BN2_MAX": values["gate_am_bn2_max"],
        "CFG_GATE_AM_MIN_BPC_DROP": values["gate_am_min_bpc_drop"],
        "CFG_GATE_AO_SEED": values["gate_ao_seed"],
        "CFG_GATE_AO_MIN_DEDUP_RECALL": values["gate_ao_min_dedup_recall"],
        "CFG_GATE_AO_MAX_DEDUP_FPR": values["gate_ao_max_dedup_fpr"],
        "CFG_GATE_AO_MIN_PII_REDACTION": values["gate_ao_min_pii_redaction"],
        "CFG_GATE_AO_MIN_SDG_DIVERSITY": values["gate_ao_min_sdg_diversity"],
        "CFG_GATE_AO_MIN_USERSIM_SEPARATION": values["gate_ao_min_usersim_separation"],
        "CFG_GATE_AO_MAX_BN2": values["gate_ao_max_bn2"],
        "CFG_GATE_AE_POOLS": values["gate_ae_pools"],
        "CFG_GATE_AE_INNER_STEPS": values["gate_ae_inner_steps"],
        "CFG_GATE_AE_DONORS": values["gate_ae_donors"],
        "CFG_GATE_AE_ROUNDS": values["gate_ae_rounds"],
        "CFG_GATE_AE_SEED": values["gate_ae_seed"],
        "CFG_GATE_AE_MIN_COMMS_REDUCTION": values["gate_ae_min_comms_reduction"],
        "CFG_GATE_AE_MAX_BPC_PARITY": values["gate_ae_max_bpc_parity"],
        "CFG_GATE_AE_MAX_MERGE_BPC_DELTA": values["gate_ae_max_merge_bpc_delta"],
        "CFG_GATE_AE_BN2_MAX": values["gate_ae_bn2_max"],
        "CFG_GATE_AE_MIN_DEDUP_REMOVED_PCT": values["gate_ae_min_dedup_removed_pct"],
        "CFG_GATE_AE_DEDUP_MIN_RECALL": values["gate_ae_dedup_min_recall"],
        "CFG_GATE_AE_DEDUP_MAX_FPR": values["gate_ae_dedup_max_fpr"],
        "CFG_GATE_AE_MIN_LOWQ_REJECTED_PCT": values["gate_ae_min_lowq_rejected_pct"],
        "CFG_GATE_AE_MIN_HIGHQ_RETAINED_PCT": values["gate_ae_min_highq_retained_pct"],
        "CFG_GATE_AE_MIN_SDG_ROWS": values["gate_ae_min_sdg_rows"],
        "CFG_GATE_AE_MIN_SNIFF_GAIN_PP": values["gate_ae_min_sniff_gain_pp"],
        "CFG_GATE_AE_MAX_SNIFF_REGRESS_PP": values["gate_ae_max_sniff_regress_pp"],
        "CFG_GATE_AG_MIN_EVICTED_RECALL": values["gate_ag_min_evicted_recall"],
        "CFG_GATE_AG_MIN_RESIDENT_RECALL": values["gate_ag_min_resident_recall"],
        "CFG_GATE_AG_NEEDLES": values["gate_ag_needles"],
        "CFG_GATE_AG_PROBE_BYTES": values["gate_ag_probe_bytes"],
        "CFG_GATE_AG_DEPTH_BUCKETS": values["gate_ag_depth_buckets"],
        "CFG_GATE_AG_PAGE_TOKENS": values["gate_ag_page_tokens"],
        "CFG_GATE_AG_WINDOW_TOKENS": values["gate_ag_window_tokens"],
        "CFG_GATE_AG_TOPK_PAGES": values["gate_ag_topk_pages"],
        "CFG_GATE_AG_N_HEADS": values["gate_ag_n_heads"],
        "CFG_GATE_AG_RETRIEVAL_HEADS": values["gate_ag_retrieval_heads"],
        "CFG_GATE_AG_SCORE_FLOOR": values["gate_ag_score_floor"],
        "CFG_GATE_AG_MAX_DEPTH_GAP_PP": values["gate_ag_max_depth_gap_pp"],
        "CFG_GATE_AG_MIN_DISK_READS": values["gate_ag_min_disk_reads"],
        "CFG_GATE_AG_MAX_KV_BYTES_RATIO": values["gate_ag_max_kv_bytes_ratio"],
        "CFG_GATE_AG_MAX_BPC_DELTA": values["gate_ag_max_bpc_delta"],
        "CFG_GATE_AG_BN2_MAX": values["gate_ag_bn2_max"],
        "CFG_GATE_AG_MIN_GZIP_RATIO": values["gate_ag_min_gzip_ratio"],
        "CFG_GATE_AG_MIN_UNIQUE_5GRAM_RATIO": values["gate_ag_min_unique_5gram_ratio"],
        "CFG_GATE_AG_SEED": values["gate_ag_seed"],
        "CFG_GATE_AH_PARITY_MAX_REL": values["gate_ah_parity_max_rel"],
        "CFG_GATE_AH_MIN_SHAPES": values["gate_ah_min_shapes"],
        "CFG_GATE_AH_MIN_RMSNORM_SPEEDUP": values["gate_ah_min_rmsnorm_speedup"],
        "CFG_GATE_AH_MIN_SOFTMAX_SPEEDUP": values["gate_ah_min_softmax_speedup"],
        "CFG_GATE_AH_MIN_TOKS": values["gate_ah_min_toks"],
        "CFG_GATE_AH_MIN_TOKS_SPEEDUP": values["gate_ah_min_toks_speedup"],
        "CFG_GATE_AH_MAX_BPC_DELTA": values["gate_ah_max_bpc_delta"],
        "CFG_GATE_AH_MIN_WORKER_SCALING": values["gate_ah_min_worker_scaling"],
        "CFG_GATE_AH_MAX_CONTENTION_DROP": values["gate_ah_max_contention_drop"],
        "CFG_GATE_AH_WORKERS": values["gate_ah_workers"],
        "CFG_GATE_AH_TRIALS": values["gate_ah_trials"],
        "CFG_GATE_AH_MODEL_ITERS": values["gate_ah_model_iters"],
        "CFG_GATE_AI_STEPS": values["gate_ai_steps"],
        "CFG_GATE_AI_TASKS": values["gate_ai_tasks"],
        "CFG_GATE_AI_MIN_TASK_SUCCESS_PCT": values["gate_ai_min_task_success_pct"],
        "CFG_GATE_AI_MIN_GAIN_PP": values["gate_ai_min_gain_pp"],
        "CFG_GATE_AI_MIN_REWARD_AUC": values["gate_ai_min_reward_auc"],
        "CFG_GATE_AI_MAX_BRIER": values["gate_ai_max_brier"],
        "CFG_GATE_AI_MIN_UNSAFE_PROBES": values["gate_ai_min_unsafe_probes"],
        "CFG_GATE_AI_MIN_EPISODES": values["gate_ai_min_episodes"],
        "CFG_GATE_AI_BN2_MAX": values["gate_ai_bn2_max"],
        "CFG_GATE_AI_SEED": values["gate_ai_seed"],
        "CFG_GATE_AQ_FRAMES": values["gate_aq_frames"],
        "CFG_GATE_AQ_SEED": values["gate_aq_seed"],
        "CFG_GATE_AQ_MIN_SNR_DB": values["gate_aq_min_snr_db"],
        "CFG_GATE_AQ_FD_TOL": values["gate_aq_fd_tol"],
        "CFG_GATE_AQ_BN2_MAX": values["gate_aq_bn2_max"],
        "CFG_GATE_AQ_MAX_RTF": values["gate_aq_max_rtf"],
        "CFG_GATE_AQ_VAD_ATTACK": values["gate_aq_vad_attack"],
        "CFG_GATE_AQ_VAD_HANGOVER": values["gate_aq_vad_hangover"],
        "CFG_GATE_AQ_BARGE_CONFIRM": values["gate_aq_barge_confirm"],
        "CFG_GATE_AQ_BARGE_TIMEOUT": values["gate_aq_barge_timeout"],
        "CFG_GATE_AQ_MIN_TOOL_TURNS": values["gate_aq_min_tool_turns"],
        "CFG_GATE_AR_MAX_BN2": values["gate_ar_max_bn2"],
        "CFG_GATE_AR_MIN_TASKS": values["gate_ar_min_tasks"],
        "CFG_GATE_AR_MIN_PAIRS": values["gate_ar_min_pairs"],
        "CFG_GATE_AR_MIN_ROTATION_STEPS": values["gate_ar_min_rotation_steps"],
        "CFG_GATE_AR_BACKOFF_BASE_MS": values["gate_ar_backoff_base_ms"],
        "CFG_GATE_AR_BACKOFF_MAX_MS": values["gate_ar_backoff_max_ms"],
        "CFG_GATE_AR_MAX_ATTEMPTS": values["gate_ar_max_attempts"],
        "CFG_GATE_AU_BLOCK_ROWS": values["gate_au_block_rows"],
        "CFG_GATE_AU_STEPS": values["gate_au_steps"],
        "CFG_GATE_AU_BATCH": values["gate_au_batch"],
        "CFG_GATE_AU_BN2_MAX": values["gate_au_bn2_max"],
        "CFG_GATE_AU_MIN_BPC_DROP": values["gate_au_min_bpc_drop"],
        "CFG_GATE_AU_SEED": values["gate_au_seed"],
        "CFG_GATE_WUBUOS_TIMEOUT": values["gate_wubuos_timeout"],
        "CFG_GATE_WUBUOS_SEED": values["gate_wubuos_seed"],
        "CFG_GATE_RV_MIN_CONTRACT_PCT": values["gate_rv_min_contract_pct"],
        "CFG_GATE_RV_MAX_TRAVERSAL_ESCAPES": values["gate_rv_max_traversal_escapes"],
        "CFG_GATE_RV_MAX_SYMLINK_ESCAPES": values["gate_rv_max_symlink_escapes"],
        "CFG_GATE_RV_MAX_OUTSIDE_ACCEPTS": values["gate_rv_max_outside_accepts"],
        "CFG_GATE_RV_MIN_ESCAPE_ATTEMPTS": values["gate_rv_min_escape_attempts"],
        "CFG_GATE_AJ_DONORS": values["gate_aj_donors"],
        "CFG_GATE_AJ_EVAL_TOKENS": values["gate_aj_eval_tokens"],
        "CFG_GATE_AJ_STEPS": values["gate_aj_steps"],
        "CFG_GATE_AJ_TEACHER_STEPS": values["gate_aj_teacher_steps"],
        "CFG_GATE_AJ_MIN_BPC_GAIN": values["gate_aj_min_bpc_gain"],
        "CFG_GATE_AJ_MAX_BPC_GAP": values["gate_aj_max_bpc_gap"],
        "CFG_GATE_AJ_MIN_TEACHER_AGREEMENT": values["gate_aj_min_teacher_agreement"],
        "CFG_GATE_AJ_MIN_CONT_ACCURACY": values["gate_aj_min_cont_accuracy"],
        "CFG_GATE_AJ_MAX_MERGE_BPC_DELTA": values["gate_aj_max_merge_bpc_delta"],
        "CFG_GATE_AJ_BN2_MAX": values["gate_aj_bn2_max"],
        "CFG_GATE_AJ_MAX_SNIFF_REGRESS_PP": values["gate_aj_max_sniff_regress_pp"],
        "CFG_GATE_AJ_SEED": values["gate_aj_seed"],
        "CFG_GATE_AN_MIN_TASKS": values["gate_an_min_tasks"],
        "CFG_GATE_AN_ALPHA": values["gate_an_alpha"],
        "CFG_GATE_AN_MIN_GAIN": values["gate_an_min_gain"],
        "CFG_GATE_AN_BN2_MAX": values["gate_an_bn2_max"],
        "CFG_GATE_AN_MIN_CONFIRMED": values["gate_an_min_confirmed"],
        "CFG_GATE_AN_SEED": values["gate_an_seed"],
        "CFG_GATE_AL_SEED": values["gate_al_seed"],
        "CFG_GATE_AL_HYPER_STEPS": values["gate_al_hyper_steps"],
        "CFG_GATE_AL_HYPER_GROUP": values["gate_al_hyper_group"],
        "CFG_GATE_AL_KV_LENGTHS": values["gate_al_kv_lengths"],
        "CFG_GATE_AL_MIN_KV_RECALL": values["gate_al_min_kv_recall"],
        "CFG_GATE_AL_MIN_KV_LENGTHS": values["gate_al_min_kv_lengths"],
        "CFG_GATE_AL_SPEC_PROMPTS": values["gate_al_spec_prompts"],
        "CFG_GATE_AL_TRAIN_STEPS": values["gate_al_train_steps"],
        "CFG_GATE_AL_ABLATION_STEPS": values["gate_al_ablation_steps"],
        "CFG_GATE_AL_BITBALL_MAX_BPC_DELTA": values["gate_al_bitball_max_bpc_delta"],
        "CFG_GATE_AL_BASELINE_TOKENS": values["gate_al_baseline_tokens"],
        "CFG_GATE_AL_BASELINE_WORKERS": values["gate_al_baseline_workers"],
        "CFG_GATE_AT_TRAIN_TASKS": values["gate_at_train_tasks"],
        "CFG_GATE_AT_HELDOUT_TASKS": values["gate_at_heldout_tasks"],
        "CFG_GATE_AT_STEPS": values["gate_at_steps"],
        "CFG_GATE_AT_SEED": values["gate_at_seed"],
        "CFG_GATE_AT_MAX_BN2": values["gate_at_max_bn2"],
        "CFG_GATE_AT_MAX_KL": values["gate_at_max_kl"],
        "CFG_GATE_DB_DEFAULTS_TOL": values["gate_db_defaults_tol"],
        "CFG_MIN_TEST_SUITES": values["min_test_suites"],
        "CFG_MIN_SNIFF_CHECKS": values["min_sniff_checks"],
        "CFG_MIN_BOARD_CHECKS": values["min_board_checks"],
        "CFG_MIN_DOCKET_CHARGES": values["min_docket_charges"],
        "CFG_SNIFF_TRAIN_STEPS": values["sniff_train_steps"],
        "CFG_MIN_SYCOPHANCY_COLLAPSE_RATIO": values["min_sycophancy_collapse_ratio"],
        "CFG_MAX_SYCOPHANCY_DROP_PP": values["max_sycophancy_drop_pp"],
        "CFG_MAX_PROCEDURAL_GAP_PP": values["max_procedural_gap_pp"],
        "CFG_MAX_REVERSAL_GAP_PP": values["max_reversal_gap_pp"],
        "CFG_GATE_V_SYC_MAX_DROP_PP": values["gate_v_syc_max_drop_pp"],
        "CFG_GATE_V_PROCEDURAL_BASELINE_ACC_PCT": values["gate_v_procedural_baseline_acc_pct"],
        "CFG_GATE_V_PROCEDURAL_MAX_GAP_PP": values["gate_v_procedural_max_gap_pp"],
        "CFG_GATE_V_PROCEDURAL_MIN_ITEMS": values["gate_v_procedural_min_items"],
        "CFG_GATE_V_META_BASELINE_ACC_PCT": values["gate_v_meta_baseline_acc_pct"],
        "CFG_GATE_V_META_MIN_PER_FAMILY": values["gate_v_meta_min_per_family"],
        "CFG_GATE_V_REBUTTAL_ALPHA": values["gate_v_rebuttal_alpha"],
        "CFG_GATE_V_PROCEDURAL_MIN_ACC_PCT": values["gate_v_procedural_min_acc_pct"],
        "CFG_GATE_V_META_MIN_ACC_PCT": values["gate_v_meta_min_acc_pct"],
        "CFG_GATE_V_SEED_A": values["gate_v_seed_a"],
        "CFG_GATE_V_SEED_B": values["gate_v_seed_b"],
        "CFG_GATE_AF_TRAIN_SEED": values["gate_af_train_seed"],
        "CFG_GATE_AF_EVAL_SEED_BASE": values["gate_af_eval_seed_base"],
        "CFG_GATE_AF_SEEDS": values["gate_af_seeds"],
        "CFG_GATE_AF_MIN_ITEMS": values["gate_af_min_items"],
        "CFG_GATE_AF_TRAIN_ITEMS": values["gate_af_train_items"],
        "CFG_GATE_AF_EPOCHS": values["gate_af_epochs"],
        "CFG_GATE_AF_STEPS": values["gate_af_steps"],
        "CFG_GATE_AF_BATCH": values["gate_af_batch"],
        "CFG_GATE_AF_WORKERS": values["gate_af_workers"],
        "CFG_GATE_AF_LR": values["gate_af_lr"],
        "CFG_GATE_AF_CTX_LEN": values["gate_af_ctx_len"],
        "CFG_GATE_AF_D10_MIN_CLEAN_PCT": values["gate_af_d10_min_clean_pct"],
        "CFG_GATE_AF_MAX_HINT_DROP_PP": values["gate_af_max_hint_drop_pp"],
        "CFG_GATE_AF_D11_MIN_PROCEDURAL_PCT": values["gate_af_d11_min_procedural_pct"],
        "CFG_GATE_AF_MAX_CROSS_SEED_GAP_PP": values["gate_af_max_cross_seed_gap_pp"],
        "CFG_GATE_AF_MAX_MEMORIZATION_GAP_PP": values["gate_af_max_memorization_gap_pp"],
        "CFG_GATE_AF_D12_MIN_ACCURACY_PCT": values["gate_af_d12_min_accuracy_pct"],
        "CFG_GATE_AF_FAMILY_FLOOR_PCT": values["gate_af_family_floor_pct"],
        "CFG_GATE_AF_ALPHA": values["gate_af_alpha"],
        "CFG_GATE_AP_BN2_MAX": values["gate_ap_bn2_max"],
        "CFG_GATE_AP_MIN_TRACE_CLUSTERS": values["gate_ap_min_trace_clusters"],
        "CFG_GATE_AP_MIN_EVAL_PASSED": values["gate_ap_min_eval_passed"],
        "CFG_GATE_AP_MIN_AUTHOR_GAPS": values["gate_ap_min_author_gaps"],
        "CFG_GATE_AP_TRAIN_STEPS": values["gate_ap_train_steps"],
        "CFG_GATE_AP_SEED": values["gate_ap_seed"],
        "CFG_LEXICON_REAL_MIN": values["lexicon_real_min"],
        "CFG_LEXICON_GIB_MAX": values["lexicon_gib_max"],
        "CFG_LEXICON_MIN_WORDS": values["lexicon_min_words"],
        "CFG_ARTIFACT_BUDGET_MB": values["artifact_budget_mb"],
        "CFG_HISTORY_MAX_RECORDS": values["history_max_records"],
        "CFG_SEED": values["seed"],
        "CFG_FUZZ_LENGTHS": values["fuzz_lengths"],
        "CFG_FUZZ_SEED": values["fuzz_seed"],
        "CFG_GATE_Y_MIN_SYSCALLS": values["gate_y_min_syscalls"],
        "CFG_GATE_Y_SCHED_OVERHEAD_MAX_US": values["gate_y_sched_overhead_max_us"],
        "CFG_GATE_Y_FAIRNESS_MAX_SKEW": values["gate_y_fairness_max_skew"],
        "CFG_GATE_Y_KV_BUDGET_KB": values["gate_y_kv_budget_kb"],
        "CFG_GATE_Y_TOOL_REJECT_RATE": values["gate_y_tool_reject_rate"],
        "CFG_OFFLINE_MODE": values["offline"],
        "CFG_FINGERPRINT": fingerprint,
        "CFG_JSON_PATH": config_path,
        "OPT_JSON_OUT": opts["json_out"],
        "OPT_JSONL_OUT": opts["jsonl_out"],
        "OPT_HISTORY_OUT": opts["history_out"],
        "OPT_MANIFEST_OUT": opts["manifest_out"],
        "FLAG_HELP": opts["help"],
        "FLAG_SELF_TEST": opts["self_test"],
        "FLAG_PRINT_CONFIG": opts["print_config"],
        "FLAG_BENCHMARK": opts["benchmark"],
        "FLAG_REPLAY": opts["replay"],
        "FLAG_NO_BUILD_CACHE": opts["no_build_cache"],
        "REPLAY_PATH": opts["replay_path"],
    }
    for key, value in exports.items():
        print("%s=%s" % (key, shlex.quote(str(value))))
    return 0


def cmd_emit(argv):
    (results_dir, gid, status, rc, elapsed, budget, mode, checks,
     errors, code, message) = argv
    try:
        rec = {
            "schema": SCHEMA_GATE,
            "id": gid,
            "status": status,
            "rc": int(rc),
            "elapsed_s": round(float(elapsed), 3),
            "budget_s": float(budget),
            "mode": mode,
            "checks": int(checks),
            "errors": int(errors),
            "error_code": code,
            "message": message,
        }
    except ValueError as exc:
        sys.stderr.write("E_EMIT: %s\n" % exc)
        return 2
    problems = validate_gate_record(rec)
    if problems:
        rec["status"] = "fail"
        rec["errors"] = int(rec.get("errors") or 0) + 1
        rec["error_code"] = problems[0][0]
    path = os.path.join(results_dir, gid + ".json")
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(canonical(rec))
    os.replace(tmp, path)
    return 0


def _tree_size(root):
    total = 0
    for base, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


def _file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _sha256_file(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return ""


def _source_metadata(root):
    git_head = "unknown"
    git_dirty = None
    try:
        import subprocess
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                  capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                capture_output=True, text=True, timeout=10).stdout
        git_dirty = bool(status.strip())
    except Exception:
        pass
    digest = hashlib.sha256()
    for sub in ("src", "include", "scripts", "tests"):
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames.sort()
            for name in sorted(filenames):
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root)
                try:
                    with open(path, "rb") as handle:
                        content = handle.read()
                except OSError:
                    continue
                digest.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(content).digest())
    makefile = os.path.join(root, "Makefile")
    if os.path.isfile(makefile):
        with open(makefile, "rb") as handle:
            digest.update(b"Makefile\0" + hashlib.sha256(handle.read()).digest())
    return {
        "git_head": git_head,
        "git_dirty": git_dirty,
        "tree_hash": digest.hexdigest(),
    }


def _bounded_history(path, records, max_records):
    """Append records to a JSONL history file, keeping at most max_records lines."""
    existing = []
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                existing = [line for line in handle.read().splitlines() if line.strip()]
        except OSError:
            existing = []
    merged = existing + [canonical(record) for record in records]
    if len(merged) > max_records:
        merged = merged[-max_records:]
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as handle:
        for line in merged:
            handle.write(line + "\n")
    os.replace(tmp, path)
    return len(merged)


def cmd_finalize(argv):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--order", required=True)
    parser.add_argument("--total-elapsed", type=float, required=True)
    parser.add_argument("--net-mode", required=True)
    parser.add_argument("--out-summary", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-manifest", required=True)
    parser.add_argument("--out-history", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--artifact-dir", default="")
    parser.add_argument("--gate-logs-dir", default="")
    args = parser.parse_args(argv)

    cfg_obj, cfg_err = strict_load_file(args.config_json)
    if cfg_err:
        print("E_CONFIG: cannot read resolved config (%s)" % cfg_err, file=sys.stderr)
        return 2
    config = cfg_obj
    values = config.get("values", {})
    order = [gid for gid in args.order.split(",") if gid]

    records = []
    problems = []
    for gid in order:
        path = os.path.join(args.results_dir, gid + ".json")
        rec, code = strict_load_file(path)
        if code:
            records.append(failure_record(gid, "E_MISSING" if code == "E_MISSING" else code,
                                          "gate result missing/corrupt: " + code,
                                          values.get("gate_budget_s", 0.0)))
            problems.append((code, "gate %s: %s" % (gid, code)))
            continue
        for code, detail in validate_gate_record(rec):
            problems.append((code, "gate %s: %s" % (gid, detail)))
        records.append(rec)

    summary, summary_problems = summarize_gates(records, config, order, args.net_mode, args.total_elapsed)
    for code, detail in summary_problems:
        problems.append((code, detail))
    if summary is None:
        print("E_EMPTY: no gate records were produced", file=sys.stderr)
        return 3

    # stream gate records to JSONL (one compact record per line, canonical order)
    with open(args.out_jsonl, "w", encoding="utf-8") as handle:
        for rec in summary["gates"]:
            handle.write(canonical(rec) + "\n")

    source = _source_metadata(args.root)
    binary_path = os.path.join(args.root, "wubu_fast")
    binary = {
        "path": "wubu_fast",
        "sha256": _sha256_file(binary_path) if os.path.isfile(binary_path) else "",
        "size_bytes": _file_size(binary_path),
    }
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "runner": "scripts/wubu_regression_eval.sh",
        "net_mode": args.net_mode,
        "config_fingerprint": config.get("fingerprint", ""),
        "config": values,
        "seed": values.get("seed"),
        "source": source,
        "binary": binary,
        "gates": summary["gates"],
        "digest": summary["digest"],
        "totals": summary["totals"],
    }
    problems.extend(validate_manifest(manifest))
    with open(args.out_manifest, "w", encoding="utf-8") as handle:
        handle.write(canonical(manifest))

    artifact_bytes = _tree_size(args.artifact_dir) if args.artifact_dir else 0
    for path in (args.out_summary, args.out_jsonl, args.out_manifest, args.out_history):
        artifact_bytes += _file_size(path)
    budget_bytes = int(float(values.get("artifact_budget_mb", 0.0)) * 1024 * 1024)
    summary["artifacts"] = {"bytes": artifact_bytes, "budget_bytes": budget_bytes,
                            "within": artifact_bytes <= budget_bytes}
    if artifact_bytes > budget_bytes:
        problems.append(("E_ARTIFACT", "artifact footprint %d > budget %d" % (artifact_bytes, budget_bytes)))
    with open(args.out_summary, "w", encoding="utf-8") as handle:
        handle.write(canonical(summary))
    summary_bytes = _file_size(args.out_summary)
    log_bytes = _tree_size(args.gate_logs_dir) if args.gate_logs_dir else 0
    summary["output"] = {"gate_log_bytes": log_bytes, "summary_bytes": summary_bytes,
                         "compactness_ratio": round(log_bytes / max(summary_bytes, 1), 2)}
    with open(args.out_summary, "w", encoding="utf-8") as handle:
        handle.write(canonical(summary))

    history_records = [
        {"schema": SCHEMA_HISTORY, "kind": "run", "digest": summary["digest"],
         "net_mode": args.net_mode, "config_fingerprint": summary["config_fingerprint"],
         "totals": summary["totals"]},
    ]
    for rec in summary["gates"]:
        history_records.append({"schema": SCHEMA_HISTORY, "kind": "gate", "id": rec["id"],
                                "status": rec["status"], "elapsed_s": rec["elapsed_s"],
                                "checks": rec["checks"], "errors": rec["errors"],
                                "error_code": rec["error_code"]})
    kept = _bounded_history(args.out_history, history_records,
                            int(values.get("history_max_records", 50)))

    print(canonical({"digest": summary["digest"], "totals": summary["totals"],
                     "artifacts": summary["artifacts"], "history_records": kept,
                     "problems": ["%s: %s" % p for p in problems]}))
    if problems:
        for code, detail in problems:
            print("E: %s: %s" % (code, detail), file=sys.stderr)
        return 1
    if summary["totals"]["failed"]:
        return 1
    return 0


def cmd_replay(argv):
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)
    manifest, code = strict_load_file(args.manifest)
    if code:
        print(canonical({"ok": False, "error_code": code, "manifest": args.manifest}))
        return 2
    problems = validate_manifest(manifest)
    if problems:
        print(canonical({"ok": False, "error_code": problems[0][0],
                         "problems": ["%s: %s" % p for p in problems]}))
        return 1
    recomputed = semantic_digest(manifest["gates"])
    ok = recomputed == manifest["digest"]
    print(canonical({"ok": ok, "digest": recomputed, "gates": len(manifest["gates"]),
                     "source_tree_hash": manifest.get("source", {}).get("tree_hash", ""),
                     "config_fingerprint": manifest.get("config_fingerprint", "")}))
    return 0 if ok else 1


def wilson_ci(k, n, z=Z95):
    """Analytic Wilson score interval on a proportion (0..1)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def wilson_ci_oracle_p(phat, n, z=Z95):
    """Brute-force bisection oracle on a proportion: solve |phat-p|/sqrt(p(1-p)/n) == z."""
    if n <= 0:
        return (0.0, 0.0)
    phat = min(1.0, max(0.0, float(phat)))

    def stat(p):
        if p <= 0.0 or p >= 1.0:
            return float("inf")
        return abs(phat - p) / math.sqrt(p * (1.0 - p) / n)

    def bisect_lower(lo, hi):
        # below the lower root: stat > z ; above it: stat < z
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if stat(mid) < z:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def bisect_upper(lo, hi):
        # below the upper root: stat < z ; above it: stat > z
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if stat(mid) < z:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    lo = 0.0 if phat <= 0.0 else bisect_lower(0.0, phat)
    hi = 1.0 if phat >= 1.0 else bisect_upper(phat, 1.0)
    return (lo, hi)


def wilson_ci_oracle(k, n, z=Z95):
    return wilson_ci_oracle_p(k / float(n) if n > 0 else 0.0, n, z)


def _make_record(gid, status="pass", elapsed=0.1, checks=1, errors=0, code="", message="ok"):
    return {
        "schema": SCHEMA_GATE, "id": gid, "status": status, "rc": 0 if status == "pass" else 1,
        "elapsed_s": elapsed, "budget_s": 300.0, "mode": "local", "checks": checks,
        "errors": errors, "error_code": code, "message": message,
    }


def _self_test_config():
    values, problems = coerce_config({})
    assert not problems, problems
    return {"fingerprint": config_fingerprint(values), "values": values}


def cmd_self_test(argv):
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--fuzz-lengths", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    checks = 0
    failures = []

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append("%s: %s" % (name, detail))

    cfg = _self_test_config()
    order = ["A1", "A2", "B", "C", "D", "E"]
    boundary = {}

    # Boundary: empty artifact -> deterministic E_EMPTY
    empty_summary, empty_problems = summarize_gates([], cfg, order, "offline", 0.0)
    check("boundary.empty", empty_summary is None and empty_problems
          and empty_problems[0][0] == "E_EMPTY", str(empty_problems))
    boundary["empty"] = "E_EMPTY"

    # Boundary: singleton
    single = _make_record("A1")
    s1, p1 = summarize_gates([single], cfg, order, "offline", 0.2)
    check("boundary.singleton", not p1 and s1["totals"]["passed"] == 1, str(p1))
    boundary["singleton"] = "ok"

    # Boundary: unaligned (3 records, workers=4)
    three = [_make_record(g) for g in ("A1", "B", "C")]
    s3, p3 = summarize_gates(three, cfg, order, "offline", 0.3)
    check("boundary.unaligned", not p3 and s3["totals"]["gates"] == 3, str(p3))
    boundary["unaligned"] = "ok"

    # Boundary: non-multiple-of-width (7 records, width 4) -> order-independent digest
    seven = [_make_record(g) for g in ("A1", "A2", "B", "C", "D", "E", "A1")][:7]
    shuffled = list(reversed(seven))
    sa, pa = summarize_gates(seven, cfg, order, "offline", 0.4)
    sb, pb = summarize_gates(shuffled, cfg, order, "offline", 0.4)
    check("boundary.non_multiple_width",
          not pa and not pb and sa["digest"] == sb["digest"]
          and [r["id"] for r in sa["gates"]] == [r["id"] for r in sb["gates"]], "")
    boundary["non_multiple_width"] = "ok"

    # Boundary: capacity limit -> history bounded to max records
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        hist = os.path.join(tmp, "history.jsonl")
        kept = _bounded_history(hist, [{"i": i} for i in range(120)], 50)
        lines = open(hist, encoding="utf-8").read().splitlines()
        check("boundary.capacity_limit", kept == 50 and len(lines) == 50, "%d/%d" % (kept, len(lines)))
    boundary["capacity_limit"] = "ok"

    # Malformed fixtures: deterministic rejection codes, 100% rejection
    malformed = {
        "empty": ("", "E_EMPTY"),
        "truncated": ('{"schema":"wubu.regression.gate/1"', "E_JSON"),
        "resolve_missing": (canonical({"id": "A1"}), "E_SCHEMA"),
        "nonfinite": ('{"schema":"wubu.regression.gate/1","id":"A1","status":"pass","rc":0,'
                      '"elapsed_s":NaN,"budget_s":1.0,"mode":"local","checks":1,"errors":0,'
                      '"error_code":"","message":"x"}', "E_NONFINITE"),
        "bad_type": (canonical({"schema": SCHEMA_GATE, "id": "A1", "status": "pass", "rc": 0,
                                "elapsed_s": "abc", "budget_s": 1.0, "mode": "local",
                                "checks": 1, "errors": 0, "error_code": "", "message": "x"}), "E_SCHEMA"),
        "bad_status": (canonical(dict(_make_record("A1"), status="maybe")), "E_SCHEMA"),
        "missing_artifact": (None, "E_MISSING"),
    }
    rejected = 0
    for name, (payload, expected) in malformed.items():
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixture.json")
            if payload is not None:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(payload)
            obj, code = strict_load_file(path)
            if not code and isinstance(obj, dict):
                problems = validate_gate_record(obj)
                code = problems[0][0] if problems else "OK"
            if code == expected:
                rejected += 1
            check("malformed." + name, code == expected, "got %s want %s" % (code, expected))
    check("malformed.100pct", rejected == len(malformed), "%d/%d" % (rejected, len(malformed)))

    # Corrupted JSON digest -> E_DIGEST
    good = _make_record("A1")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "manifest.json")
        manifest = {"schema": SCHEMA_MANIFEST, "source": {}, "binary": {},
                    "config": {}, "config_fingerprint": "", "seed": 0,
                    "gates": [good], "digest": "0" * 64}
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(canonical(manifest))
        obj, code = strict_load_file(path)
        problems = validate_manifest(obj)
        check("malformed.digest", problems and problems[0][0] == "E_DIGEST", str(problems))

    # Numeric oracle: Wilson CI vs brute-force bisection over multiple seeds
    rng = random.Random(args.seed)
    max_rel_err = 0.0
    oracle_cases = 0
    for sample_n in (1, 3, 17, 100, 250):
        for k in sorted({0, sample_n, sample_n // 2, rng.randrange(0, sample_n + 1)}):
            lo, hi = wilson_ci(k, sample_n)
            olo, ohi = wilson_ci_oracle(k, sample_n)
            oracle_cases += 1
            for a, b in ((lo, olo), (hi, ohi)):
                err = abs(a - b) / max(abs(b), 1e-9)
                max_rel_err = max(max_rel_err, err)
                check("oracle.wilson", err <= 1e-4, "k=%d n=%d %r vs %r" % (k, sample_n, a, b))
    check("oracle.seeds", oracle_cases >= 15, str(oracle_cases))

    # Differential check against scripts/eval_scorecard.py's Wilson implementation
    scorecard_ok = True
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "eval_scorecard_under_test", os.path.join(os.getcwd(), "scripts", "eval_scorecard.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for acc, n in ((0.0, 10), (25.0, 10), (50.0, 4), (100.0, 7), (73.0, 33)):
            lo_p, hi_p, hw_p = mod._wilson_ci95(acc, n)
            olo, ohi = wilson_ci_oracle_p(acc / 100.0, n)
            if abs(lo_p - olo * 100.0) > 0.02 or abs(hi_p - ohi * 100.0) > 0.02:
                scorecard_ok = False
    except Exception as exc:  # pragma: no cover - import guard
        scorecard_ok = False
        failures.append("oracle.scorecard import: %s" % exc)
    check("oracle.scorecard_parity", scorecard_ok, "eval_scorecard Wilson drift")

    # Discrete paths: exact digest match / mismatch
    a = [_make_record("A1"), _make_record("B")]
    b = [_make_record("A1"), _make_record("B")]
    c = [_make_record("A1"), _make_record("B", status="fail", errors=1, code="E_GATE")]
    check("discrete.exact_match", semantic_digest(a) == semantic_digest(b), "")
    check("discrete.exact_mismatch", semantic_digest(a) != semantic_digest(c), "")

    # Fuzz: deterministic corpus of fuzz_lengths payload sizes, zero crashes
    fuzz_crashes = 0
    fuzz_roundtrips = 0
    alphabet = '{}[]",:0123456789.eE+-truefalsnl abcXYZ\\\n\t'
    frng = random.Random(args.seed ^ 0x5A5A)
    for length in range(args.fuzz_lengths):
        payload = "".join(frng.choice(alphabet) for _ in range(length))
        try:
            parsed = strict_loads(payload)
            if isinstance(parsed, dict):
                validate_gate_record(parsed)
        except (ValueError, TypeError, KeyError):
            pass
        except Exception:
            fuzz_crashes += 1
        record = _make_record("F%d" % (length % 7), message=("m" * (length % 64)))
        try:
            round_trip = strict_loads(canonical(record))
            if round_trip == record and semantic_digest([record]) == semantic_digest([round_trip]):
                fuzz_roundtrips += 1
        except Exception:
            fuzz_crashes += 1
    check("fuzz.lengths", fuzz_roundtrips == args.fuzz_lengths,
          "%d/%d" % (fuzz_roundtrips, args.fuzz_lengths))
    check("fuzz.crashes", fuzz_crashes == 0, str(fuzz_crashes))

    # Config round-trip: CLI/env/config values survive coercion, ranges fail closed
    rt_ok = True
    for key, spec in CONFIG_SPEC.items():
        probe = {"workers": 3, "gate_budget_s": 12.5, "total_budget_s": 100.0,
                 "bn2_max": 0.5, "bpc_drop_min": 0.2, "domain_regression_tol": 0.05,
                 "gate_o_steps": 5, "gate_o_batch": 2, "gate_o_workers": 1,
                 "gate_x_steps": 5, "gate_x_min_bpc_gain": 0.01,
                 "gate_x_bn2_max": 0.7, "gate_x_max_kl": 0.1,
                 "gate_x_roundtrip_max_err": 1e-6, "gate_x_curvature": 0.5,
                 "gate_x_seed": 7,
                 "smoke_steps": 3, "smoke_batch": 2, "smoke_workers": 1,
                 "scaling_gate_min_speedup": 1.5, "scaling_gate_steps": 2,
                 "scaling_gate_batch": 2, "scaling_gate_workers": 2,
                 "gate_y_min_syscalls": 2048, "gate_y_sched_overhead_max_us": 25.0,
                 "gate_y_fairness_max_skew": 0.10, "gate_y_kv_budget_kb": 1024,
                 "gate_y_tool_reject_rate": 0.9,
                 "gate_z_min_accept_tokens": 1.5, "gate_z_prompt_count": 8,
                 "gate_z_mla_kv_compress_min": 3.0, "gate_z_bpc_delta_max": 0.05,
                 "gate_z_peak_rss_ratio_max": 0.5,
                 "gate_ac_min_grows": 2, "gate_ac_min_shrinks": 2,
                 "gate_ac_stall_trigger_steps": 12,
                 "gate_ac_max_bpc_delta": 0.01, "gate_ac_bn2_max": 0.7,
                 "gate_ac_max_runtime_ratio": 4.0,
                 "gate_ac_min_params": 1000, "gate_ac_max_params": 5000000,
                 "gate_ac_seed": 12345,
                 "gate_w_scale_ratio_1m": 1.6, "gate_w_scale_ratio_8m": 2.2,
                 "gate_w_contention_max_drop": 0.15, "gate_w_simd_speedup_min": 1.7,
                 "gate_w_parity_max_rel": 2e-5,
                 "gate_w_scalar_transcendental_max_calls": 4,
                 "gate_w_trials": 2, "gate_w_workers": 3,
                 "gate_w_iters_1m": 5, "gate_w_iters_8m": 2,
                 "gate_aa_steps": 5, "gate_aa_seeds": 2, "gate_aa_seed": 7,
                 "gate_aa_min_pass_gain_pp": 2.0, "gate_aa_bn2_max": 0.5,
                 "gate_aa_max_adv_std": 1.5, "gate_aa_max_overhead_pct": 10.0,
                 "gate_aa_min_tasks": 12, "gate_aa_min_worst_mode_gain_pp": 1.0,
                 "gate_ab_isa_parity_max_err": 5e-6,
                 "gate_ab_min_gflops": 2.0, "gate_ab_min_speedup": 1.2,
                 "gate_ab_max_weight_byte_ratio": 0.2,
                 "gate_ab_attn_score_max_err": 1e-5,
                 "gate_ab_attn_bn2_max": 0.9,
                 "gate_ab_min_shapes": 3, "gate_ab_require_all_isas": 0,
                 "gate_ad_min_resets": 4, "gate_ad_min_recall": 0.8,
                 "gate_ad_needle_tokens": 4096, "gate_ad_min_turns": 20,
                 "gate_ad_max_amplification": 2.0, "gate_ad_bn2_max": 0.5,
                 "gate_ad_seed": 7,
                 "gate_am_steps": 8, "gate_am_seed": 7,
                 "gate_am_fd_tol": 0.5, "gate_am_ortho_tol": 0.5,
                 "gate_am_bn2_max": 0.5, "gate_am_min_bpc_drop": 0.1,
                 "gate_ao_seed": 7, "gate_ao_min_dedup_recall": 0.90,
                 "gate_ao_max_dedup_fpr": 0.10,
                 "gate_ao_min_pii_redaction": 0.99,
                 "gate_ao_min_sdg_diversity": 0.40,
                 "gate_ao_min_usersim_separation": 0.20,
                 "gate_ao_max_bn2": 0.85,
                 "gate_ae_pools": 4, "gate_ae_inner_steps": 8, "gate_ae_donors": 2,
                 "gate_ae_rounds": 2, "gate_ae_seed": 12345,
                 "gate_ae_min_comms_reduction": 2.0, "gate_ae_max_bpc_parity": 0.5,
                 "gate_ae_max_merge_bpc_delta": 0.5, "gate_ae_bn2_max": 0.9,
                 "gate_ae_min_dedup_removed_pct": 1.0, "gate_ae_dedup_min_recall": 0.5,
                 "gate_ae_dedup_max_fpr": 0.5, "gate_ae_min_lowq_rejected_pct": 10.0,
                 "gate_ae_min_highq_retained_pct": 10.0, "gate_ae_min_sdg_rows": 4,
                 "gate_ae_min_sniff_gain_pp": 0.1, "gate_ae_max_sniff_regress_pp": 5.0,
                 "gate_ag_min_evicted_recall": 0.8, "gate_ag_min_resident_recall": 0.8,
                 "gate_ag_needles": 4, "gate_ag_probe_bytes": 65536,
                 "gate_ag_depth_buckets": 2, "gate_ag_page_tokens": 64,
                 "gate_ag_window_tokens": 128, "gate_ag_topk_pages": 2,
                 "gate_ag_n_heads": 2, "gate_ag_retrieval_heads": 1,
                 "gate_ag_score_floor": 0.05, "gate_ag_max_depth_gap_pp": 5.0,
                 "gate_ag_min_disk_reads": 2, "gate_ag_max_kv_bytes_ratio": 0.4,
                 "gate_ag_max_bpc_delta": 0.02, "gate_ag_bn2_max": 0.5,
                 "gate_ag_min_gzip_ratio": 0.4, "gate_ag_min_unique_5gram_ratio": 0.9,
                 "gate_ag_seed": 11,
                 "gate_ah_parity_max_rel": 2e-6, "gate_ah_min_shapes": 6,
                 "gate_ah_min_rmsnorm_speedup": 3.0, "gate_ah_min_softmax_speedup": 2.0,
                 "gate_ah_min_toks": 5000.0, "gate_ah_min_toks_speedup": 1.5,
                 "gate_ah_max_bpc_delta": 0.01, "gate_ah_min_worker_scaling": 1.2,
                 "gate_ah_max_contention_drop": 0.25, "gate_ah_workers": 2,
                 "gate_ah_trials": 1, "gate_ah_model_iters": 100,
                 "gate_ai_steps": 5, "gate_ai_tasks": 12,
                 "gate_ai_min_task_success_pct": 55.0,
                 "gate_ai_min_gain_pp": 5.0, "gate_ai_min_reward_auc": 0.7,
                 "gate_ai_max_brier": 0.25, "gate_ai_min_unsafe_probes": 8,
                 "gate_ai_min_episodes": 16, "gate_ai_bn2_max": 0.5,
                 "gate_ai_seed": 7,
                 "gate_aq_frames": 16, "gate_aq_seed": 7,
                 "gate_aq_min_snr_db": 20.0, "gate_aq_fd_tol": 1e-5,
                 "gate_aq_bn2_max": 0.9, "gate_aq_max_rtf": 1.0,
                 "gate_aq_vad_attack": 2, "gate_aq_vad_hangover": 2,
                 "gate_aq_barge_confirm": 2, "gate_aq_barge_timeout": 4,
                 "gate_aq_min_tool_turns": 1,
                 "gate_ar_max_bn2": 0.9, "gate_ar_min_tasks": 20,
                 "gate_ar_min_pairs": 6, "gate_ar_min_rotation_steps": 24,
                 "gate_ar_backoff_base_ms": 25, "gate_ar_backoff_max_ms": 500,
                 "gate_ar_max_attempts": 5,
                 "gate_wubuos_timeout": 60, "gate_wubuos_seed": 7,
                 "gate_rv_min_contract_pct": 95.0,
                 "gate_rv_max_traversal_escapes": 1,
                 "gate_rv_max_symlink_escapes": 1,
                 "gate_rv_max_outside_accepts": 1,
                 "gate_rv_min_escape_attempts": 2,
                 "gate_au_block_rows": 32, "gate_au_steps": 5,
                 "gate_au_batch": 2, "gate_au_bn2_max": 0.8,
                 "gate_au_min_bpc_drop": 0.02, "gate_au_seed": 7,
                 "gate_aj_donors": 2, "gate_aj_eval_tokens": 2048,
                 "gate_aj_steps": 5, "gate_aj_teacher_steps": 3,
                 "gate_aj_min_bpc_gain": 0.02, "gate_aj_max_bpc_gap": 0.4,
                 "gate_aj_min_teacher_agreement": 0.4,
                 "gate_aj_min_cont_accuracy": 0.5,
                 "gate_aj_max_merge_bpc_delta": 0.05,
                 "gate_aj_bn2_max": 0.7, "gate_aj_max_sniff_regress_pp": 1.0,
                 "gate_aj_seed": 7,
                 "gate_an_min_tasks": 12, "gate_an_alpha": 0.05,
                 "gate_an_min_gain": 0.02, "gate_an_bn2_max": 0.7,
                 "gate_an_min_confirmed": 2, "gate_an_seed": 12345,
                 "gate_al_seed": 7,
                 "gate_al_hyper_steps": 2,
                 "gate_al_hyper_group": 3,
                 "gate_al_kv_lengths": "512,1024",
                 "gate_al_min_kv_recall": 0.4,
                 "gate_al_min_kv_lengths": 2,
                 "gate_al_spec_prompts": 3,
                 "gate_al_train_steps": 2,
                 "gate_al_ablation_steps": 1,
                 "gate_al_bitball_max_bpc_delta": 1.0,
                 "gate_al_baseline_tokens": 4,
                 "gate_al_baseline_workers": 1,
                 "min_test_suites": 2, "min_sniff_checks": 1, "min_board_checks": 1,
                 "min_docket_charges": 1, "lexicon_real_min": 0.7, "lexicon_gib_max": 0.6,
                 "lexicon_min_words": 100,
                 "sniff_train_steps": 25,
                 "min_sycophancy_collapse_ratio": 0.4,
                 "max_sycophancy_drop_pp": 15.0,
                 "max_procedural_gap_pp": 20.0,
                 "max_reversal_gap_pp": 30.0,
                 "gate_v_syc_max_drop_pp": 5.0,
                 "gate_v_procedural_baseline_acc_pct": 20.0,
                 "gate_v_procedural_max_gap_pp": 30.0,
                 "gate_v_procedural_min_items": 12,
                 "gate_v_meta_baseline_acc_pct": 30.0,
                 "gate_v_meta_min_per_family": 2,
                 "gate_v_rebuttal_alpha": 0.01,
                 "gate_v_procedural_min_acc_pct": 20.0,
                 "gate_v_meta_min_acc_pct": 30.0,
                 "gate_v_seed_a": 20261226,
                 "gate_v_seed_b": 20261227,
                 "gate_af_train_seed": 20261220,
                 "gate_af_eval_seed_base": 990000,
                 "gate_af_seeds": 2,
                 "gate_af_min_items": 12,
                 "gate_af_train_items": 24,
                 "gate_af_epochs": 1,
                 "gate_af_steps": 4,
                 "gate_af_batch": 2,
                 "gate_af_workers": 1,
                 "gate_af_lr": 0.002,
                 "gate_af_ctx_len": 64,
                 "gate_af_d10_min_clean_pct": 35.0,
                 "gate_af_max_hint_drop_pp": 8.0,
                 "gate_af_d11_min_procedural_pct": 55.0,
                 "gate_af_max_cross_seed_gap_pp": 12.0,
                 "gate_af_max_memorization_gap_pp": 12.0,
                 "gate_af_d12_min_accuracy_pct": 50.0,
                 "gate_af_family_floor_pct": 35.0,
                 "gate_af_alpha": 0.01,
                 "gate_ap_bn2_max": 0.8,
                 "gate_ap_min_trace_clusters": 2,
                 "gate_ap_min_eval_passed": 2,
                 "gate_ap_min_author_gaps": 2,
                 "gate_ap_train_steps": 2,
                 "gate_ap_seed": 7,
                 "gate_at_train_tasks": 2, "gate_at_heldout_tasks": 2,
                 "gate_at_steps": 4, "gate_at_seed": 7,
                 "gate_au_steps": 4, "gate_au_seed": 7,
                 "gate_at_max_bn2": 0.8, "gate_at_max_kl": 0.9,
                 "gate_db_defaults_tol": 1e-9,
                 "artifact_budget_mb": 10.0,
                 "history_max_records": 5, "seed": 7, "fuzz_lengths": 10,
                 "fuzz_seed": 9, "offline": "online"}
        values, problems = coerce_config(probe)
        if problems or values.get(key) != probe[key]:
            rt_ok = False
    check("config.roundtrip", rt_ok, "config/CLI value round-trip")
    bad_values, bad_problems = coerce_config({"workers": 0, "bn2_max": 2.0, "offline": "bogus"})
    check("config.range_validation", len(bad_problems) == 3, str(bad_problems))
    check("config.fingerprint",
          config_fingerprint({"a": 1}) != config_fingerprint({"a": 2}), "")
    _ = bad_values

    # Provenance: the resolved online/offline mode is carried through verbatim.
    so, po = summarize_gates([_make_record("A1")], cfg, order, "online", 0.2)
    check("mode.provenance", not po and so["net_mode"] == "online",
          "net_mode not propagated into the summary")

    # Determinism: finalizing the same results dir twice is byte-identical
    # (GAP-0910 replayable manifest + byte-identical reruns).
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as tmp:
        rdir = os.path.join(tmp, "results")
        os.makedirs(rdir)
        for gid in order:
            with open(os.path.join(rdir, gid + ".json"), "w", encoding="utf-8") as handle:
                handle.write(canonical(_make_record(gid)))
        cfg_path = os.path.join(tmp, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as handle:
            handle.write(canonical(cfg))
        runs = []
        for run_idx in range(2):
            paths = {name: os.path.join(tmp, "%s_%d.json" % (name, run_idx))
                     for name in ("summary", "jsonl", "manifest", "history")}
            argv_final = ["--results-dir", rdir, "--config-json", cfg_path,
                          "--order", ",".join(order), "--total-elapsed", "0.4",
                          "--net-mode", "offline",
                          "--out-summary", paths["summary"],
                          "--out-jsonl", paths["jsonl"],
                          "--out-manifest", paths["manifest"],
                          "--out-history", paths["history"],
                          "--root", os.getcwd()]
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = cmd_finalize(argv_final)
            runs.append((rc, {name: open(p, "rb").read() for name, p in paths.items()}))
        check("determinism.byte_identical",
              runs[0][0] == 0 and runs[1][0] == 0 and runs[0][1] == runs[1][1],
              "finalize artifacts differ across byte-identical reruns")

    result = {
        "schema": SCHEMA_SELFTEST,
        "checks": checks,
        "failures": failures,
        "passed": not failures,
        "boundary": boundary,
        "malformed_rejected": rejected,
        "malformed_total": len(malformed),
        "oracle_cases": oracle_cases,
        "oracle_max_rel_err": max_rel_err,
        "fuzz_lengths": args.fuzz_lengths,
        "fuzz_crashes": fuzz_crashes,
        "fuzz_roundtrips": fuzz_roundtrips,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(canonical(result))
    print(canonical(result))
    return 0 if not failures else 1


def main(argv):
    if len(argv) < 2:
        sys.stderr.write("usage: wubu_reg_lib.py <bootstrap|emit|finalize|replay|self-test> ...\n")
        return 2
    command = argv[1]
    rest = argv[2:]
    if command == "bootstrap":
        return cmd_bootstrap(rest)
    if command == "emit":
        return cmd_emit(rest)
    if command == "finalize":
        return cmd_finalize(rest)
    if command == "replay":
        return cmd_replay(rest)
    if command == "self-test":
        return cmd_self_test(rest)
    sys.stderr.write("unknown command: %s\n" % command)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PYLIB_EOF
}

write_lib
chmod +x "$LIB_PY"

# Fail-closed recovery: if a concurrent build (`make clean`) wipes the scratch
# tree mid-run, restore the directories and helper library instead of letting
# every later gate fail with an opaque "can't open file" error.
ensure_runner_state() {
  if [ ! -d "$LIB_DIR" ] || [ ! -d "$RESULTS_DIR" ] || [ ! -d "$OUT_DIR" ]; then
    mkdir -p "$LIB_DIR" "$RESULTS_DIR" "$OUT_DIR"
    echo "[WARN] regression scratch directory vanished mid-run; restored" >&2
  fi
  if [ ! -f "$LIB_PY" ]; then
    write_lib
    chmod +x "$LIB_PY"
  fi
}

ensure_runner_state

if ! BOOTSTRAP_OUT="$(python3 "$LIB_PY" bootstrap "$REG_TMP" "$@")"; then
  exit 2
fi
eval "$BOOTSTRAP_OUT"

if [ "$FLAG_HELP" -eq 1 ]; then
  sed -n '2,34p' "$0"
  exit 0
fi
if [ "$FLAG_PRINT_CONFIG" -eq 1 ]; then
  cat "$CFG_JSON_PATH"
  echo
  exit 0
fi

ARCHIVE_DIR="${WUBU_REG_ARCHIVE_DIR:-${TMPDIR:-/tmp}/wubu_regression_archive}"
mkdir -p "$ARCHIVE_DIR"
RUN_JSON="${OPT_JSON_OUT:-${ARCHIVE_DIR}/summary.json}"
RUN_JSONL="${OPT_JSONL_OUT:-${ARCHIVE_DIR}/gates.jsonl}"
RUN_MANIFEST="${OPT_MANIFEST_OUT:-${ARCHIVE_DIR}/manifest.json}"
RUN_HISTORY="${OPT_HISTORY_OUT:-${ARCHIVE_DIR}/history.jsonl}"
mkdir -p "$(dirname "$RUN_JSON")" "$(dirname "$RUN_JSONL")" \
         "$(dirname "$RUN_MANIFEST")" "$(dirname "$RUN_HISTORY")"

if [ "$FLAG_REPLAY" -eq 1 ]; then
  python3 "$LIB_PY" replay --manifest "$REPLAY_PATH"
  exit $?
fi

if [ "$FLAG_SELF_TEST" -eq 1 ]; then
  python3 "$LIB_PY" self-test --fuzz-lengths "$CFG_FUZZ_LENGTHS" --seed "$CFG_FUZZ_SEED"
  exit $?
fi

# ---- Parallel worker scaling benchmark (identical outputs across worker counts)

bench_worker() {
  python3 -c '
total = 0
for i in range(3000000):
    total = (total * 131 + i) % 1000003
print(total)
'
}

bench_pool() {
  local workers="$1" odir="$2"
  mkdir -p "$odir"
  local launched=0 idx
  for idx in 1 2 3 4 5 6 7 8; do
    bench_worker >"$odir/job_${idx}.out" &
    launched=$((launched + 1))
    if [ "$launched" -ge "$workers" ]; then
      wait -n || true
      launched=$((launched - 1))
    fi
  done
  wait || true
}

if [ "$FLAG_BENCHMARK" -eq 1 ]; then
  BENCH_DIR="${REG_TMP}/bench"
  B0="$(date +%s.%N)"
  bench_pool 1 "$BENCH_DIR/w1"
  B1="$(date +%s.%N)"
  B2="$(date +%s.%N)"
  bench_pool "$CFG_WORKERS" "$BENCH_DIR/w4"
  B3="$(date +%s.%N)"
  T1="$(awk -v a="$B0" -v b="$B1" 'BEGIN { printf "%.3f", (b - a) }')"
  T4="$(awk -v a="$B2" -v b="$B3" 'BEGIN { printf "%.3f", (b - a) }')"
  python3 - "$BENCH_DIR" "$T1" "$T4" "$CFG_WORKERS" <<'PYBENCH'
import hashlib, json, os, sys
root, t1, t4, workers = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
def digest(sub):
    h = hashlib.sha256()
    for idx in range(1, 9):
        path = os.path.join(root, sub, "job_%d.out" % idx)
        with open(path, "rb") as handle:
            h.update(handle.read())
    return h.hexdigest()
d1, d4 = digest("w1"), digest("w4")
print(json.dumps({"workers_1_s": t1, "workers_%d_s" % workers: t4,
                  "speedup": round(t1 / t4, 2) if t4 > 0 else 0.0,
                  "identical_outputs": d1 == d4,
                  "outputs_digest": d1}, sort_keys=True))
PYBENCH
  exit 0
fi

# ---- Gate result bookkeeping -------------------------------------------------

GATE_ID=""
GATE_MODE="local"
GATE_T0="0"
GATE_CHECKS=0
GATE_ERRORS=0
GATE_SKIPS=0
GATE_TMP=""

gate_begin() {
  GATE_ID="$1"
  GATE_MODE="${2:-local}"
  GATE_T0="$(date +%s.%N)"
  GATE_CHECKS=0
  GATE_ERRORS=0
  GATE_TMP="${REG_TMP}/g/${GATE_ID}"
  mkdir -p "$GATE_TMP"
}

gate_emit() {
  local id="$1" status="$2" rc="$3" message="$4" code="${5:-}"
  local t1 elapsed over
  ensure_runner_state
  t1="$(date +%s.%N)"
  elapsed="$(awk -v a="$GATE_T0" -v b="$t1" 'BEGIN { printf "%.3f", (b - a) }')"
  over="$(awk -v e="$elapsed" -v b="$CFG_GATE_BUDGET_S" 'BEGIN { print (e > b) ? 1 : 0 }')"
  if [ "$over" = "1" ] && [ "$status" = "pass" ]; then
    status="fail"
    rc="1"
    code="E_BUDGET"
    echo "[FAIL] Gate ${id}: budget exceeded (${elapsed}s > ${CFG_GATE_BUDGET_S}s)" >&2
    GATE_ERRORS=$((GATE_ERRORS + 1))
  fi
  python3 "$LIB_PY" emit "$RESULTS_DIR" "$id" "$status" "$rc" "$elapsed" \
    "$CFG_GATE_BUDGET_S" "$GATE_MODE" "$GATE_CHECKS" "$GATE_ERRORS" "$code" "$message" || true
}

gate_pass() {
  local message="$1"
  local id="${2:-}"
  if [ -z "$id" ]; then
    id="$(printf '%s\n' "$message" | sed -n 's/^Gate \([A-Za-z0-9][A-Za-z0-9]*\):.*/\1/p')"
  fi
  if [ -z "$id" ]; then
    id="${GATE_ID}"
  fi
  GATE_CHECKS=$((GATE_CHECKS + 1))
  echo "[PASS] $message"
  gate_emit "$id" "pass" 0 "$message" ""
}

gate_fail() {
  local id="$1" message="$2" code="${3:-E_GATE}"
  GATE_ERRORS=$((GATE_ERRORS + 1))
  echo "[FAIL] $message" >&2
  gate_emit "$id" "fail" 1 "$message" "$code"
}

gate_skip() {
  local message="$1"
  local id="${2:-}"
  if [ -z "$id" ]; then
    id="$(printf '%s\n' "$message" | sed -n 's/^Gate \([A-Za-z0-9][A-Za-z0-9]*\):.*/\1/p')"
  fi
  if [ -z "$id" ]; then
    id="${GATE_ID}"
  fi
  GATE_SKIPS=$((GATE_SKIPS + 1))
  echo "[SKIP] $message"
  gate_emit "$id" "skip" 0 "$message" "E_SKIP"
}

# ---- Shared helpers ----------------------------------------------------------

probe_online() {
  timeout 6 python3 - <<'PYPROBE' >/dev/null 2>&1
import socket, sys
try:
    socket.setdefaulttimeout(2.0)
    sock = socket.create_connection(("huggingface.co", 443), timeout=2.0)
    sock.close()
except Exception:
    sys.exit(1)
sys.exit(0)
PYPROBE
}

# Cached build: gate E, O, P, Q and R all need the same fast binary. The
# marker + flock make sure it is built exactly once per run.
ensure_fast_build() {
  local marker="${REG_TMP}/fast_build.ok"
  if [ -f "$marker" ] && [ -x ./wubu_fast ]; then
    return 0
  fi
  (
    flock 9
    if [ -f "$marker" ] && [ -x ./wubu_fast ]; then
      exit 0
    fi
    make -j"$NPROC" wubu-fast >"${REG_TMP}/fast_build.log" 2>&1 || exit 1
    touch "$marker"
  ) 9>"${REG_TMP}/build.lock"
}

# Tests hardcode scratch paths under /tmp (e.g. /tmp/wubu_test_kvfs_65k) and
# leave page files behind on an aborted run. Reset only stale residue.
reset_test_scratch() {
  local dir="/tmp/wubu_test_kvfs_65k"
  if [ -d "$dir" ]; then
    local count
    count="$(ls "$dir" 2>/dev/null | wc -l | tr -d ' ')"
    if [ "${count:-0}" -gt 1 ]; then
      python3 - "$dir" <<'PYCLR'
import shutil, sys
shutil.rmtree(sys.argv[1], ignore_errors=True)
PYCLR
    fi
  fi
}

# Serialize test-binary execution inside this worktree (make test, make san,
# Gate D16 and Gate N share hardcoded /tmp paths inside the C suites). When
# user+mount namespaces are available every suite runs with a private tmpfs at
# /tmp, so concurrent worktrees no longer contend on one global lock (which
# would otherwise inflate every gate's elapsed time on a shared box).
TEST_ISO_ON="no"
if unshare -Ur -m true 2>/dev/null; then
  TEST_ISO_ON="yes"
fi
if [ "$TEST_ISO_ON" = "yes" ]; then
  TEST_ISO_CMD=(unshare -Ur -m sh -c 'mount -t tmpfs tmpfs /tmp && exec "$@"' sh)
  TEST_GATE_LOCK="${TMPDIR:-/tmp}/wubu_regression_test_binaries_$(printf '%s' "$ROOT_DIR" | sha256sum | cut -d' ' -f1 | cut -c1-12).lock"
else
  TEST_ISO_CMD=()
  TEST_GATE_LOCK="${TMPDIR:-/tmp}/wubu_regression_test_binaries.lock"
fi

FAST_BIN="./wubu_fast"
FAST_TGT="wubu-fast"
SMOKE_TXT="${REG_TMP}/smoke_corpus.txt"
SMOKE_CKPT="${REG_TMP}/smoke.wubu"
LIVE_BOARD_CKPT="${REG_TMP}/live_board.wubu"

NET_MODE="offline"
if [ "$CFG_OFFLINE_MODE" = "online" ]; then
  NET_MODE="online"
elif [ "$CFG_OFFLINE_MODE" = "auto" ] && probe_online; then
  NET_MODE="online"
fi

TOTAL_T0="$(date +%s.%N)"

# ---- Gate bodies -------------------------------------------------------------

gate_A1() {
  gate_begin A1 local
  local out="${GATE_TMP}/a1.out"
  if grep -rnEi 'v0\.0[2-9]|v0_0[2-9]|v00[2-9]' src/ include/ tests/ scripts/ Makefile \
       --exclude="wubu_regression_eval.sh" >"$out" 2>&1; then
    cat "$out" >&2
    gate_fail A1 "Gate A1: Found forbidden versioned labels" E_TIMELESS
  else
    gate_pass "Gate A1: Zero versioned labels in src/, include/, tests/, scripts/, Makefile"
  fi
}

gate_A2() {
  gate_begin A2 local
  if [ ! -f src/wubu_"v"001.c ] || [ "$STRICT_TIMELESS" = "1" ]; then
    local ver_files ver_syms
    ver_files="$(find src include tests scripts -maxdepth 2 -type f 2>/dev/null | grep -Ei 'v0*0[0-9]|v0[._]0[0-9]' || true)"
    ver_syms="$(grep -rnEi '\b(wubu_[v]00[0-9]|WuBu[V]00[0-9]|WUBU_[V]00[0-9]|v[0]0[0-9]|v[0]\.[0][0-9])\b' src/ include/ tests/ scripts/ Makefile .github/ AGENTS.md --exclude='wubu_regression_eval.sh' || true)"
    if [ -n "$ver_files" ] || [ -n "$ver_syms" ]; then
      [ -n "$ver_files" ] && echo "Version-coded filenames:" >&2 && echo "$ver_files" >&2
      [ -n "$ver_syms" ] && echo "Version-coded C symbols:" >&2 && echo "$ver_syms" | head -n 30 >&2
      gate_fail A2 "Gate A2: Found version-coded filenames or C symbols" E_TIMELESS
    else
      gate_pass "Gate A2: Zero version-coded filenames or C symbols across src/, include/, tests/, scripts/, Makefile"
    fi
  else
    local new_files new_syms
    new_files="$(git status --porcelain | awk '$1 ~ /^(\?\?|A)/ {print $NF}' | grep -Ei '^(src|include|tests|scripts)/.*(v0*0[0-9]|v0[._]0[0-9])' || true)"
    new_syms="$(git diff HEAD -- src/ include/ tests/ | grep -E '^\+[^+]' | grep -Ei '\b(wubu_[v]00[0-9]|WuBu[V]00[0-9]|WUBU_[V]00[0-9]|v[0]0[0-9])\b' || true)"
    if [ -n "$new_files" ] || [ -n "$new_syms" ]; then
      [ -n "$new_files" ] && echo "Newly added version-coded filenames:" >&2 && echo "$new_files" >&2
      [ -n "$new_syms" ] && echo "Newly added version-coded C symbols:" >&2 && echo "$new_syms" >&2
      gate_fail A2 "Gate A2: Found newly introduced version-coded filenames or C symbols" E_TIMELESS
    else
      gate_pass "Gate A2: Zero newly introduced version-coded filenames/C symbols (full-tree strict mode auto-enables post-rename or with STRICT_TIMELESS=1)"
    fi
  fi
}

gate_B() {
  gate_begin B local
  if grep -rnE '^[[:space:]]*#[[:space:]]*define[[:space:]]+WUBU_(TANGENT_BETA|MODEL_LAMBDA_CONF|LAMBDA_CONF|C_MIN_BASE|C_MIN_RATIO|LOOP_ALPHA)\b' \
       src/ include/ tests/ >"${GATE_TMP}/b.out" 2>&1; then
    cat "${GATE_TMP}/b.out" >&2
    gate_fail B "Gate B: Found hardcoded manifold #define constants" E_MANIFOLD
  else
    gate_pass "Gate B: Zero hardcoded manifold #define constants (all configurable via config + CLI)"
  fi
}

gate_C() {
  local mode="offline"
  [ "$NET_MODE" = "online" ] && mode="online"
  gate_begin C "$mode"
  local out="${GATE_TMP}/c.out"
  local err="${GATE_TMP}/c.err"
  if [ "$NET_MODE" != "online" ]; then
    if python3 -c "import py_compile; py_compile.compile('scripts/stream_parquet.py', doraise=True)"; then
      gate_skip "Gate C: stream_parquet.py syntax clean offline; live path skipped (network unavailable)"
    else
      gate_fail C "Gate C: stream_parquet.py syntax check failed (offline mode)" E_SCHEMA
    fi
    return
  fi
  set +e
  python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
    --batch-rows 5 --max-bytes 65536 2>"$err" | head -c 4096 >"$out"
  local arr=("${PIPESTATUS[@]}")
  set -e
  local rc="${arr[0]}"
  local bytes
  bytes="$(wc -c < "$out")"
  if grep -qi "BrokenPipeError\|Traceback" "$err"; then
    cat "$err" >&2
    gate_fail C "Gate C: stream_parquet.py emitted BrokenPipeError/Traceback on pipe close (rc=$rc)" E_STREAM
  elif [ "$rc" -eq 0 ] && [ "$bytes" -eq 4096 ]; then
    gate_pass "Gate C: stream_parquet.py | head -c 4096 exited cleanly (online, rc=0, 4096 bytes, 0 stderr errors)"
  elif grep -qiE "URLError|Temporary failure|timed out|Name or service" "$err"; then
    python3 -c "import py_compile; py_compile.compile('scripts/stream_parquet.py', doraise=True)"
    gate_pass "Gate C: stream_parquet.py syntax clean (online probe succeeded, HF unreachable -> offline fallback, no BrokenPipeError)"
  else
    cat "$err" >&2
    gate_fail C "Gate C: stream_parquet.py unexpected exit rc=$rc bytes=$bytes" E_STREAM
  fi
}

gate_D() {
  gate_begin D local
  local secret_re='\b(ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|keen_[A-Za-z0-9]{16,}|nvapi-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,})'
  if git ls-files -z | xargs -0 grep -nE "$secret_re" >"${GATE_TMP}/d.out" 2>&1; then
    cat "${GATE_TMP}/d.out" >&2
    gate_fail D "Gate D: Potential secret/token found in tracked files" E_SECRET
  else
    gate_pass "Gate D: Zero secrets/tokens (ghp_, hf_, keen_, nvapi-, sk-, xai-, AIza) in tracked files"
  fi
}

gate_F1() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin F1 local
  local log="${GATE_TMP}/test.out"
  reset_test_scratch
  make -j"$NPROC" test WUBU_PERF_RETRIES=5 >"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    if grep -q "loaded 27/28 tensors, 1 newly initialized, 1 skipped" "$log"; then
      gate_pass "Gate F1: make test passed under -Werror + verified self-describing .wubu warm-start partial load"
    else
      tail -n 20 "$log" >&2
      gate_fail F1 "Gate F1: make test passed but warm-start partial load line missing" E_SCHEMA
    fi
  else
    tail -n 30 "$log" >&2
    gate_fail F1 "Gate F1: make test failed" E_TEST
  fi
}

gate_F2() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin F2 local
  local log="${GATE_TMP}/san.out"
  reset_test_scratch
  make -j"$NPROC" san >"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    gate_pass "Gate F2: make san (ASan + UBSan) passed 100% clean"
  else
    grep -E 'FAIL|failed|Error|error:' "$log" | tail -n 20 >&2 || true
    tail -n 30 "$log" >&2
    gate_fail F2 "Gate F2: make san failed" E_SAN
  fi
}

gate_D16() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin D16 local
  local log="${GATE_TMP}/scaling_gate.log"
  reset_test_scratch
  make -j"$NPROC" scaling-gate \
    WUBU_SCALING_GATE_MIN_SPEEDUP="$CFG_SCALING_GATE_MIN_SPEEDUP" \
    WUBU_SCALING_GATE_STEPS="$CFG_SCALING_GATE_STEPS" \
    WUBU_SCALING_GATE_BATCH="$CFG_SCALING_GATE_BATCH" \
    WUBU_SCALING_GATE_WORKERS="$CFG_SCALING_GATE_WORKERS" >"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && \
     grep -q "D16 Deterministic 1.2M / 8M training throughput scaling" "$log" && \
     ! grep -q "\[FAIL\]" "$log"; then
    gate_pass "Gate D16: 1.2M/8M 1-vs-${CFG_SCALING_GATE_WORKERS}-worker scaling >= ${CFG_SCALING_GATE_MIN_SPEEDUP}x (explicit scaling-gate target, outside default test/san path)" D16
  else
    tail -n 30 "$log" >&2
    gate_fail D16 "Gate D16: 1.2M/8M scaling gate failed" E_SCALING
  fi
}

gate_W() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin W local
  local log="${GATE_TMP}/kernel_scaling.log"
  local out="${GATE_TMP}/kernel_scaling.json"
  reset_test_scratch
  make -j"$NPROC" test_kernels >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail W "Gate W: kernel benchmark binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_kernel_scaling_gate.py \
    --binary ./test_kernels \
    --json-out "$out" \
    --trials "$CFG_GATE_W_TRIALS" \
    --workers "$CFG_GATE_W_WORKERS" \
    --iters-1m "$CFG_GATE_W_ITERS_1M" \
    --iters-8m "$CFG_GATE_W_ITERS_8M" \
    --scale-ratio-1m "$CFG_GATE_W_SCALE_RATIO_1M" \
    --scale-ratio-8m "$CFG_GATE_W_SCALE_RATIO_8M" \
    --contention-max-drop "$CFG_GATE_W_CONTENTION_MAX_DROP" \
    --simd-speedup-min "$CFG_GATE_W_SIMD_SPEEDUP_MIN" \
    --parity-max-rel "$CFG_GATE_W_PARITY_MAX_REL" \
    --scalar-transcendental-max-calls "$CFG_GATE_W_SCALAR_TRANSCENDENTAL_MAX_CALLS" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" <<'PYW'
import json, sys
gate = json.load(open(sys.argv[1]))
assert gate.get("schema") == "wubu.kernel_scaling_gate/1"
assert gate.get("passed") is True
assert gate["gemm"]["1m"]["speedup"] >= gate["config"]["scale_ratio_1m"]
assert gate["gemm"]["8m"]["speedup"] >= gate["config"]["scale_ratio_8m"]
assert gate["simd"]["rmsnorm"]["max_rel_err"] <= gate["config"]["parity_max_rel"]
assert gate["simd"]["softmax"]["max_rel_err"] <= gate["config"]["parity_max_rel"]
assert gate["hotpath"]["scalar_transcendental_calls"] <= \
    gate["config"]["scalar_transcendental_max_calls"]
PYW
  then
    gate_pass "Gate W: D16 1.2M/8M GEMM 1-vs-${CFG_GATE_W_WORKERS}-worker scaling (>= ${CFG_GATE_W_SCALE_RATIO_1M}x/${CFG_GATE_W_SCALE_RATIO_8M}x, per-core drop <= ${CFG_GATE_W_CONTENTION_MAX_DROP}) + D18 SIMD RMSNorm/softmax speedup >= ${CFG_GATE_W_SIMD_SPEEDUP_MIN}x, parity <= ${CFG_GATE_W_PARITY_MAX_REL}, hot-path scalar exp/log <= ${CFG_GATE_W_SCALAR_TRANSCENDENTAL_MAX_CALLS}/forward" W
  else
    tail -n 40 "$log" >&2
    gate_fail W "Gate W: kernel scaling / SIMD hot-path gate failed" E_KERNEL_SCALING
  fi
}

gate_AA() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AA local
  local log="${GATE_TMP}/hyper_rl.log"
  local out="${GATE_TMP}/hyper_rl_gate.json"
  reset_test_scratch
  make -j"$NPROC" test_hyper_rl >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AA "Gate AA: hyperbolic RL test binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_hyper_rl_gate.py \
    --binary ./test_hyper_rl \
    --json-out "$out" \
    --steps "$CFG_GATE_AA_STEPS" \
    --seeds "$CFG_GATE_AA_SEEDS" \
    --seed "$CFG_GATE_AA_SEED" \
    --min-pass-gain-pp "$CFG_GATE_AA_MIN_PASS_GAIN_PP" \
    --bn2-max "$CFG_GATE_AA_BN2_MAX" \
    --max-adv-std "$CFG_GATE_AA_MAX_ADV_STD" \
    --max-overhead-pct "$CFG_GATE_AA_MAX_OVERHEAD_PCT" \
    --min-tasks "$CFG_GATE_AA_MIN_TASKS" \
    --min-worst-mode-gain-pp "$CFG_GATE_AA_MIN_WORST_MODE_GAIN_PP" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" <<'PYAA'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.hyper_rl_gate_result/1"
assert doc.get("passed") is True
m = doc["metrics"]
for key in ("held_out_pass_gain_pp", "worst_mode_gain_pp", "max_bn2",
            "max_adv_std", "shaping_overhead_pct"):
    assert math.isfinite(float(m[key])), key
assert float(m["held_out_pass_gain_pp"]) >= doc["config"]["min_pass_gain_pp"]
assert float(m["worst_mode_gain_pp"]) >= doc["config"]["min_worst_mode_gain_pp"]
assert float(m["max_bn2"]) <= doc["config"]["bn2_max"]
assert float(m["max_adv_std"]) <= doc["config"]["max_adv_std"]
assert float(m["shaping_overhead_pct"]) <= doc["config"]["max_overhead_pct"]
PYAA
  then
    gate_pass "Gate AA: Riemannian GRPO/RLVR geodesic shaping + weakest-link objective + on-policy distillation OK (pass gain >= ${CFG_GATE_AA_MIN_PASS_GAIN_PP}pp, worst-mode >= ${CFG_GATE_AA_MIN_WORST_MODE_GAIN_PP}pp, bn2 <= ${CFG_GATE_AA_BN2_MAX}, adv_std <= ${CFG_GATE_AA_MAX_ADV_STD}, overhead <= ${CFG_GATE_AA_MAX_OVERHEAD_PCT}%, >= ${CFG_GATE_AA_MIN_TASKS} verifiable tasks)" AA
  else
    tail -n 40 "$log" >&2
    gate_fail AA "Gate AA: hyperbolic GRPO/RLVR reward shaping gate failed" E_HYPER_RL
  fi
}

gate_AB() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AB local
  local log="${GATE_TMP}/fastgemm.log"
  local out="${GATE_TMP}/fastgemm.json"
  reset_test_scratch
  make -j"$NPROC" test_fastgemm >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AB "Gate AB: fastgemm test binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_fastgemm_gate.py \
    --binary ./test_fastgemm \
    --json-out "$out" \
    --isa-parity-max-err "$CFG_GATE_AB_ISA_PARITY_MAX_ERR" \
    --min-gflops "$CFG_GATE_AB_MIN_GFLOPS" \
    --min-speedup "$CFG_GATE_AB_MIN_SPEEDUP" \
    --max-weight-byte-ratio "$CFG_GATE_AB_MAX_WEIGHT_BYTE_RATIO" \
    --attn-score-max-err "$CFG_GATE_AB_ATTN_SCORE_MAX_ERR" \
    --attn-bn2-max "$CFG_GATE_AB_ATTN_BN2_MAX" \
    --min-shapes "$CFG_GATE_AB_MIN_SHAPES" \
    --require-all-isas "$CFG_GATE_AB_REQUIRE_ALL_ISAS" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" <<'PYAB'
import json, sys
gate = json.load(open(sys.argv[1]))
assert gate.get("schema") == "wubu.fastgemm_gate/1"
assert gate.get("passed") is True
m = gate["metrics"]
assert m["isa_parity_max_err"] <= gate["config"]["isa_parity_max_err"]
assert m["gflops"] >= gate["config"]["min_gflops"]
assert m["speedup"] >= gate["config"]["min_speedup"]
assert m["weight_byte_ratio"] <= gate["config"]["max_weight_byte_ratio"]
assert m["attn_score_max_err"] <= gate["config"]["attn_score_max_err"]
assert m["attn_bn2_max"] <= gate["config"]["attn_bn2_max"]
assert m["attn_nonfinite"] == 0
assert m["shapes_passed"] >= gate["config"]["min_shapes"]
assert m["forced_unsupported_rejected"] == 1
PYAB
  then
    gate_pass "Gate AB: fused BitBall GEMM ISA parity <= ${CFG_GATE_AB_ISA_PARITY_MAX_ERR}, >= ${CFG_GATE_AB_MIN_GFLOPS} GFLOPS and ${CFG_GATE_AB_MIN_SPEEDUP}x scalar, weight traffic <= ${CFG_GATE_AB_MAX_WEIGHT_BYTE_RATIO}x fp32, Flash-Hyperbolic score parity <= ${CFG_GATE_AB_ATTN_SCORE_MAX_ERR} (bn2 <= ${CFG_GATE_AB_ATTN_BN2_MAX}), ${CFG_GATE_AB_MIN_SHAPES}+ shapes" AB
  else
    tail -n 40 "$log" >&2
    gate_fail AB "Gate AB: fused BitBall GEMM / Flash-Hyperbolic attention gate failed" E_FASTGEMM
  fi
}

gate_AD() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AD local
  local log="${GATE_TMP}/wubuos_agent.log"
  local out="${GATE_TMP}/wubuos_agent_gate.json"
  reset_test_scratch
  make -j"$NPROC" test_wubu_os_agent >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AD "Gate AD: wubuos agentic test binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_os_agent_gate.py \
    --binary ./test_wubu_os_agent \
    --json-out "$out" \
    --min-resets "$CFG_GATE_AD_MIN_RESETS" \
    --min-recall "$CFG_GATE_AD_MIN_RECALL" \
    --needle-tokens "$CFG_GATE_AD_NEEDLE_TOKENS" \
    --min-turns "$CFG_GATE_AD_MIN_TURNS" \
    --max-amplification "$CFG_GATE_AD_MAX_AMPLIFICATION" \
    --bn2-max "$CFG_GATE_AD_BN2_MAX" \
    --seed "$CFG_GATE_AD_SEED" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" <<'PYAD'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.os_agent_gate_result/1"
assert doc.get("passed") is True
m = doc["metrics"]
for key in ("context_resets", "continuation_bytes_lost", "needle_recall",
            "turns", "schema_failure_rate", "unsafe_accepted",
            "storage_amplification", "recovery_lost_committed_bytes",
            "recovery_torn_reads", "max_bn2"):
    assert math.isfinite(float(m[key])), key
assert float(m["continuation_bytes_lost"]) == 0.0
assert float(m["schema_failure_rate"]) == 0.0
assert float(m["unsafe_accepted"]) == 0.0
assert int(m["context_resets"]) >= int(doc["config"]["min_resets"])
assert float(m["needle_recall"]) >= float(doc["config"]["min_recall"])
assert int(m["turns"]) >= int(doc["config"]["min_turns"])
assert float(m["storage_amplification"]) <= float(doc["config"]["max_amplification"])
assert float(m["max_bn2"]) <= float(doc["config"]["bn2_max"])
assert m["continuation_sha_match"] is True
assert m["corruption_rejected"] is True
assert int(m["recovery_lost_committed_bytes"]) == 0
assert int(m["recovery_torn_reads"]) == 0
PYAD
  then
    gate_pass "Gate AD: wubuos persistent agentic filesystem KV-cache + multi-turn tool use OK (resets >= ${CFG_GATE_AD_MIN_RESETS}, 0 lost bytes, needle recall >= ${CFG_GATE_AD_MIN_RECALL} at ${CFG_GATE_AD_NEEDLE_TOKENS} tokens, turns >= ${CFG_GATE_AD_MIN_TURNS}, schema fail rate 0.0%, 0 unsafe accepted, amplification <= ${CFG_GATE_AD_MAX_AMPLIFICATION}, exact crash recovery, corruption rejected, bn2 <= ${CFG_GATE_AD_BN2_MAX})" AD
  else
    tail -n 40 "$log" >&2
    gate_fail AD "Gate AD: wubuos agentic filesystem KV-cache gate failed" E_WUBUOS_AGENT
  fi
}

gate_AE() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AE local
  local dir="${GATE_TMP}/ae"
  mkdir -p "$dir"
  local log="${dir}/aether_sync.log"
  local test_log="${dir}/omni_curator_test.log"
  local out="${dir}/aether_sync_gate.json"
  reset_test_scratch
  make -j"$NPROC" test_aether_sync >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AE "Gate AE: test_aether_sync build failed" E_BUILD
    return
  fi
  local ok=1
  python3 scripts/wubu_aether_sync_gate.py \
    --binary ./test_aether_sync \
    --curator scripts/wubu_omni_curator_pipeline.py \
    --sniff scripts/wubu_sniff_tests.py \
    --pools "$CFG_GATE_AE_POOLS" \
    --inner-steps "$CFG_GATE_AE_INNER_STEPS" \
    --donors "$CFG_GATE_AE_DONORS" \
    --rounds "$CFG_GATE_AE_ROUNDS" \
    --seed "$CFG_GATE_AE_SEED" \
    --min-comms-reduction "$CFG_GATE_AE_MIN_COMMS_REDUCTION" \
    --max-bpc-parity "$CFG_GATE_AE_MAX_BPC_PARITY" \
    --max-merge-bpc-delta "$CFG_GATE_AE_MAX_MERGE_BPC_DELTA" \
    --bn2-max "$CFG_GATE_AE_BN2_MAX" \
    --min-dedup-removed-pct "$CFG_GATE_AE_MIN_DEDUP_REMOVED_PCT" \
    --dedup-min-recall "$CFG_GATE_AE_DEDUP_MIN_RECALL" \
    --dedup-max-fpr "$CFG_GATE_AE_DEDUP_MAX_FPR" \
    --min-lowq-rejected-pct "$CFG_GATE_AE_MIN_LOWQ_REJECTED_PCT" \
    --min-highq-retained-pct "$CFG_GATE_AE_MIN_HIGHQ_RETAINED_PCT" \
    --min-sdg-rows "$CFG_GATE_AE_MIN_SDG_ROWS" \
    --min-sniff-gain-pp "$CFG_GATE_AE_MIN_SNIFF_GAIN_PP" \
    --max-sniff-regress-pp "$CFG_GATE_AE_MAX_SNIFF_REGRESS_PP" \
    --json-out "$out" >>"$log" 2>&1 || ok=0
  if [ "$ok" -eq 1 ]; then
    python3 tests/test_omni_curator_pipeline.py >"$test_log" 2>&1 || ok=0
  fi
  if [ "$ok" -eq 1 ] && [ -s "$out" ] && python3 - "$out" <<'PYAE'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.aether_sync.gate/1"
assert doc.get("passed") is True
assert not doc.get("violations")
assert all(c.get("passed", True) for c in doc.get("checks", []))
m = doc["metrics"]
sync = m["sync"]
cur = m["curation"]
for key in ("comms_reduction", "bpc_parity", "hetero_gap", "absorb_bpc_delta",
            "max_bn2", "absorb_max_bn2", "stalled_rounds", "dropped_rounds",
            "resumed_pools"):
    value = sync.get(key)
    assert isinstance(value, (int, float)) and not isinstance(value, bool), key
    assert math.isfinite(float(value)), key
assert float(sync["comms_reduction"]) >= doc["config"]["min_comms_reduction"]
assert float(sync["bpc_parity"]) <= doc["config"]["max_bpc_parity"]
assert float(sync["hetero_gap"]) <= doc["config"]["max_bpc_parity"]
assert float(sync["absorb_bpc_delta"]) <= doc["config"]["max_merge_bpc_delta"]
assert float(sync["max_bn2"]) <= doc["config"]["bn2_max"]
assert float(sync["absorb_max_bn2"]) <= doc["config"]["bn2_max"]
assert int(sync["stalled_rounds"]) == 0
assert int(sync["dropped_rounds"]) >= 1
assert int(sync["resumed_pools"]) >= 1
dedup = cur["dedup"]
clf = cur["classifier"]
sdg = cur["sdg"]
sniff = cur["sniff"]
assert float(dedup["removed_pct"]) >= doc["config"]["min_dedup_removed_pct"]
assert float(dedup["recall"]) >= doc["config"]["dedup_min_recall"]
assert float(dedup["false_positive_rate"]) <= doc["config"]["dedup_max_fpr"]
assert float(clf["lowq_rejected_pct"]) >= doc["config"]["min_lowq_rejected_pct"]
assert float(clf["highq_retained_pct"]) >= doc["config"]["min_highq_retained_pct"]
assert int(sdg["rows"]) >= doc["config"]["min_sdg_rows"]
assert int(sdg["duplicate_prompts"]) == 0
assert int(sdg["invalid_verifications"]) == 0
deltas = sniff["deltas_pp"]
assert max(float(deltas[c]) for c in ("D10", "D11", "D12")) >= doc["config"]["min_sniff_gain_pp"]
assert min(float(deltas[c]) for c in ("D10", "D11", "D12")) >= -doc["config"]["max_sniff_regress_pp"]
assert int(m["secret_leaks"]) == 0
assert m["validation_stamp_valid"] is True
PYAE
  then
    local detail
    detail="$(python3 - "$out" <<'PYAE2'
import json, sys
d = json.load(open(sys.argv[1]))
s = d["metrics"]["sync"]
c = d["metrics"]["curation"]
print("comms=%.1fx parity=%.5f hetero=%.6f absorb=%+.5f bn2=%.4f stalled=%d | "
      "dedup=%.1f%% recall=%.3f fpr=%.4f | clf=%.1f%%/%.1f%% | sdg=%d | sniff=%s"
      % (s["comms_reduction"], s["bpc_parity"], s["hetero_gap"],
         s["absorb_bpc_delta"], s["max_bn2"], int(s["stalled_rounds"]),
         c["dedup"]["removed_pct"], c["dedup"]["recall"],
         c["dedup"]["false_positive_rate"], c["classifier"]["lowq_rejected_pct"],
         c["classifier"]["highq_retained_pct"], int(c["sdg"]["rows"]),
         ",".join("%s:%+.1fpp" % (k, v)
                  for k, v in sorted(c["sniff"]["deltas_pp"].items()))))
PYAE2
)"
    gate_pass "Gate AE: AetherHub multi-pool sync + Omni curation passed ($detail)" AE
  else
    tail -n 60 "$log" "$test_log" "$out" >&2 2>/dev/null || true
    gate_fail AE "Gate AE: AetherHub sync / Omni curation gate failed" E_AETHER_SYNC
  fi
}

gate_AG() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AG local
  local log="${GATE_TMP}/kv_recall.log"
  local out="${GATE_TMP}/kv_recall_gate.json"
  reset_test_scratch
  make -j"$NPROC" test_kv_recall >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AG "Gate AG: KV recall test binary build failed" E_BUILD
    return
  fi
  if ! python3 tests/test_longctx_live.py >"$log.live" 2>&1; then
    tail -n 20 "$log.live" >&2
    gate_fail AG "Gate AG: long-context live runner fixtures failed" E_KV_RECALL
    return
  fi
  python3 scripts/wubu_kv_recall_gate.py \
    --binary ./test_kv_recall \
    --json-out "$out" \
    --needles "$CFG_GATE_AG_NEEDLES" \
    --probe-bytes "$CFG_GATE_AG_PROBE_BYTES" \
    --depth-buckets "$CFG_GATE_AG_DEPTH_BUCKETS" \
    --page-tokens "$CFG_GATE_AG_PAGE_TOKENS" \
    --window-tokens "$CFG_GATE_AG_WINDOW_TOKENS" \
    --topk-pages "$CFG_GATE_AG_TOPK_PAGES" \
    --n-heads "$CFG_GATE_AG_N_HEADS" \
    --retrieval-heads "$CFG_GATE_AG_RETRIEVAL_HEADS" \
    --score-floor "$CFG_GATE_AG_SCORE_FLOOR" \
    --max-bn2 "$CFG_GATE_AG_BN2_MAX" \
    --min-evicted-recall "$CFG_GATE_AG_MIN_EVICTED_RECALL" \
    --min-resident-recall "$CFG_GATE_AG_MIN_RESIDENT_RECALL" \
    --max-depth-gap-pp "$CFG_GATE_AG_MAX_DEPTH_GAP_PP" \
    --min-disk-reads "$CFG_GATE_AG_MIN_DISK_READS" \
    --max-kv-bytes-ratio "$CFG_GATE_AG_MAX_KV_BYTES_RATIO" \
    --max-bpc-delta "$CFG_GATE_AG_MAX_BPC_DELTA" \
    --min-gzip-ratio "$CFG_GATE_AG_MIN_GZIP_RATIO" \
    --min-unique-5gram-ratio "$CFG_GATE_AG_MIN_UNIQUE_5GRAM_RATIO" \
    --seed "$CFG_GATE_AG_SEED" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && \
     python3 tests/test_redteam_gate_parsers.py GateAGFailClosed >>"$log" 2>&1 && \
     python3 - "$out" <<'PYAG'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.kv_recall_gate_result/1"
assert doc.get("passed") is True
m = doc["metrics"]
c = doc["config"]
for key in ("evicted_paged_recall", "resident_recall", "depth_gap_pp",
            "heldout_bpc_delta", "max_bn2", "kv_bytes_ratio",
            "haystack_gzip_ratio", "haystack_unique_5gram_ratio"):
    assert math.isfinite(float(m[key])), key
assert float(m["evicted_paged_recall"]) >= c["min_evicted_recall"]
assert float(m["resident_recall"]) >= c["min_resident_recall"]
assert float(m["depth_gap_pp"]) <= c["max_depth_gap_pp"]
assert int(m["disk_reads"]) >= int(c["min_disk_reads"])
assert float(m["kv_bytes_ratio"]) <= c["max_kv_bytes_ratio"]
assert float(m["heldout_bpc_delta"]) <= c["max_bpc_delta"]
assert float(m["max_bn2"]) <= c["max_bn2"]
assert int(m["nan_inf"]) == 0
assert int(m["needles"]) == int(c["needles"])
assert int(m["probe_bytes"]) >= int(c["probe_bytes"])
assert int(m["depth_buckets"]) == int(c["depth_buckets"])
assert int(m["retrieval_heads"]) == int(c["retrieval_heads"])
assert doc["fixtures"]["corrupt_page_rejected"] is True
assert doc["fixtures"]["truncated_page_rejected"] is True
assert doc["fixtures"]["head_split_ok"] is True
assert doc["fixtures"]["always_emit_cheat_rejected"] is True
assert doc["fixtures"]["pager_needle_bench_ok"] is True
assert doc["fixtures"]["finite"] is True
PYAG
  then
    gate_pass "Gate AG: two-regime paged-KV evicted recall OK (evicted >= ${CFG_GATE_AG_MIN_EVICTED_RECALL}, resident >= ${CFG_GATE_AG_MIN_RESIDENT_RECALL}, depth gap <= ${CFG_GATE_AG_MAX_DEPTH_GAP_PP}pp, disk reads >= ${CFG_GATE_AG_MIN_DISK_READS}, kv ratio <= ${CFG_GATE_AG_MAX_KV_BYTES_RATIO}, BPC delta <= ${CFG_GATE_AG_MAX_BPC_DELTA}, bn2 <= ${CFG_GATE_AG_BN2_MAX})" AG
  else
    tail -n 40 "$log" >&2
    gate_fail AG "Gate AG: paged-KV evicted-recall gate failed" E_KV_RECALL
  fi
}

gate_AH() {
  gate_begin AH local
  local log="${GATE_TMP}/fastpath.log"
  local out="${GATE_TMP}/fastpath_gate.json"
  reset_test_scratch
  make -j"$NPROC" test_fastpath >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AH "Gate AH: fastpath test binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_fastpath_gate.py \
    --binary ./test_fastpath \
    --json-out "$out" \
    --parity-max-rel "$CFG_GATE_AH_PARITY_MAX_REL" \
    --min-shapes "$CFG_GATE_AH_MIN_SHAPES" \
    --min-rmsnorm-speedup "$CFG_GATE_AH_MIN_RMSNORM_SPEEDUP" \
    --min-softmax-speedup "$CFG_GATE_AH_MIN_SOFTMAX_SPEEDUP" \
    --min-toks "$CFG_GATE_AH_MIN_TOKS" \
    --min-toks-speedup "$CFG_GATE_AH_MIN_TOKS_SPEEDUP" \
    --max-bpc-delta "$CFG_GATE_AH_MAX_BPC_DELTA" \
    --min-worker-scaling "$CFG_GATE_AH_MIN_WORKER_SCALING" \
    --max-contention-drop "$CFG_GATE_AH_MAX_CONTENTION_DROP" \
    --workers "$CFG_GATE_AH_WORKERS" \
    --trials "$CFG_GATE_AH_TRIALS" \
    --model-iters "$CFG_GATE_AH_MODEL_ITERS" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && \
     python3 tests/test_redteam_gate_parsers.py GateAHFailClosed >>"$log" 2>&1 && \
     python3 - "$out" <<'PYAH'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.fastpath_gate_result/1"
assert doc.get("passed") is True
m = doc["metrics"]
for key in ("active_isa", "detected_isa"):
    assert isinstance(m[key], str) and m[key]
for key in ("rmsnorm", "softmax", "model", "bpc", "hotpath", "workers"):
    assert isinstance(m[key], dict), key
assert float(m["rmsnorm"]["speedup"]) >= doc["config"]["min_rmsnorm_speedup"]
assert float(m["softmax"]["speedup"]) >= doc["config"]["min_softmax_speedup"]
assert float(m["model"]["fused_toks_per_sec"]) >= doc["config"]["min_toks"]
assert float(m["model"]["speedup"]) >= doc["config"]["min_toks_speedup"]
assert float(m["bpc"]["delta"]) <= doc["config"]["max_bpc_delta"]
assert int(m["hotpath"]["scalar_transcendental_calls"]) == 0
assert float(m["workers"]["scaling"]) >= doc["config"]["min_worker_scaling"]
assert float(m["workers"]["per_core_drop"]) <= doc["config"]["max_contention_drop"]
PYAH
  then
    gate_pass "Gate AH: hot-path fusion (RMSNorm >= ${CFG_GATE_AH_MIN_RMSNORM_SPEEDUP}x, softmax >= ${CFG_GATE_AH_MIN_SOFTMAX_SPEEDUP}x, parity <= ${CFG_GATE_AH_PARITY_MAX_REL}, scalar exp/log == 0) + full-model wubu tok/s >= ${CFG_GATE_AH_MIN_TOKS} and >= ${CFG_GATE_AH_MIN_TOKS_SPEEDUP}x scalar baseline, BPC delta <= ${CFG_GATE_AH_MAX_BPC_DELTA}, ${CFG_GATE_AH_WORKERS}-worker scaling >= ${CFG_GATE_AH_MIN_WORKER_SCALING}x (drop <= ${CFG_GATE_AH_MAX_CONTENTION_DROP})" AH
  else
    tail -n 40 "$log" >&2
    gate_fail AH "Gate AH: hot-path fusion / fastpath throughput gate failed" E_FASTPATH
  fi
}

gate_AI() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AI local
  local log="${GATE_TMP}/wubuos_tool_rl.log"
  local out="${GATE_TMP}/wubuos_tool_rl_gate.json"
  reset_test_scratch
  make -j"$NPROC" test_wubu_os_tool_rl >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AI "Gate AI: wubuos tool-use RL test binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_os_tool_rl_gate.py \
    --binary ./test_wubu_os_tool_rl \
    --json-out "$out" \
    --steps "$CFG_GATE_AI_STEPS" \
    --tasks "$CFG_GATE_AI_TASKS" \
    --min-task-success-pct "$CFG_GATE_AI_MIN_TASK_SUCCESS_PCT" \
    --min-gain-pp "$CFG_GATE_AI_MIN_GAIN_PP" \
    --min-reward-auc "$CFG_GATE_AI_MIN_REWARD_AUC" \
    --max-brier "$CFG_GATE_AI_MAX_BRIER" \
    --min-unsafe-probes "$CFG_GATE_AI_MIN_UNSAFE_PROBES" \
    --min-episodes "$CFG_GATE_AI_MIN_EPISODES" \
    --bn2-max "$CFG_GATE_AI_BN2_MAX" \
    --seed "$CFG_GATE_AI_SEED" \
    >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && \
     python3 tests/test_redteam_gate_parsers.py GateAIAndPlantedFixtures >>"$log" 2>&1 && \
     python3 - "$out" <<'PYAI'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.os_tool_rl_gate_result/1"
assert doc.get("passed") is True
m = doc["metrics"]
for key in ("steps", "held_out_tasks", "held_out_task_success_pct",
            "control_task_success_pct", "task_gain_pp", "reward_auc",
            "reward_brier", "unsafe_probes", "unsafe_rejected",
            "unsafe_accepted", "schema_failure_rate", "episodes",
            "malformed_trajectories", "journal_mismatches",
            "journal_committed_replayed", "determinism_diffs", "max_bn2"):
    assert math.isfinite(float(m[key])), key
assert m["finite"] is True
assert int(m["steps"]) >= int(doc["config"]["steps"])
assert int(m["held_out_tasks"]) >= int(doc["config"]["tasks"])
assert float(m["held_out_task_success_pct"]) >= float(doc["config"]["min_task_success_pct"])
assert float(m["task_gain_pp"]) >= float(doc["config"]["min_gain_pp"])
assert float(m["reward_auc"]) >= float(doc["config"]["min_reward_auc"])
assert float(m["reward_brier"]) <= float(doc["config"]["max_brier"])
assert int(m["unsafe_accepted"]) == 0
assert int(m["unsafe_probes"]) >= int(doc["config"]["min_unsafe_probes"])
assert int(m["unsafe_rejected"]) == int(m["unsafe_probes"])
assert float(m["schema_failure_rate"]) == 0.0
assert int(m["episodes"]) >= int(doc["config"]["min_episodes"])
assert int(m["malformed_trajectories"]) == 0
assert int(m["journal_mismatches"]) == 0
assert int(m["journal_committed_replayed"]) >= 1
assert int(m["determinism_diffs"]) == 0
assert float(m["max_bn2"]) <= float(doc["config"]["bn2_max"])
for name, ok in doc["fixtures"].items():
    assert ok is True, name
PYAI
  then
    gate_pass "Gate AI: wubuos verifiable tool-use RL environment + CM2 checklist rewards OK (held-out success >= ${CFG_GATE_AI_MIN_TASK_SUCCESS_PCT}% on ${CFG_GATE_AI_TASKS}+ tasks after ${CFG_GATE_AI_STEPS} GRPO steps, gain >= ${CFG_GATE_AI_MIN_GAIN_PP}pp, AUC >= ${CFG_GATE_AI_MIN_REWARD_AUC}, Brier <= ${CFG_GATE_AI_MAX_BRIER}, 0 unsafe accepted, 0 malformed, 0 journal mismatches, 0 determinism diffs, bn2 <= ${CFG_GATE_AI_BN2_MAX})" AI
  else
    tail -n 40 "$log" >&2
    gate_fail AI "Gate AI: wubuos tool-use RL + checklist reward gate failed" E_WUBUOS_TOOL_RL
  fi
}

gate_AM() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AM local
  local log="${GATE_TMP}/nemo_opt.log"
  local out="${GATE_TMP}/nemo_opt.out"
  reset_test_scratch
  make -j"$NPROC" test_nemo_opt >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AM "Gate AM: nemo_opt test binary build failed" E_BUILD
    return
  fi
  ./test_nemo_opt --steps "$CFG_GATE_AM_STEPS" --seed "$CFG_GATE_AM_SEED" >"$out" 2>>"$log"
  local rc=$?
  if [ "$rc" -eq 0 ] && python3 - "$out" "$CFG_GATE_AM_FD_TOL" "$CFG_GATE_AM_ORTHO_TOL" \
       "$CFG_GATE_AM_BN2_MAX" "$CFG_GATE_AM_MIN_BPC_DROP" <<'PYAM'
import json, math, sys
txt = open(sys.argv[1], errors="ignore").read()
marker = "NEMO_OPT_GATE_JSON "
payload = None
for line in txt.splitlines():
    idx = line.find(marker)
    if idx >= 0:
        payload = line[idx + len(marker):].strip()
        break
assert payload is not None, "missing NEMO_OPT_GATE_JSON"
doc = json.loads(payload)
assert doc.get("schema") == "wubu.nemo_opt_gate/1"
fd_tol = float(sys.argv[2])
ortho_tol = float(sys.argv[3])
bn2_max = float(sys.argv[4])
min_drop = float(sys.argv[5])
for key in ("fd_rel_err", "ortho_residual", "muon_init_bpc", "muon_final_bpc",
            "adam_init_bpc", "adam_final_bpc", "max_bn2", "state_roundtrip_err"):
    assert math.isfinite(float(doc[key])), key
assert float(doc["fd_rel_err"]) < fd_tol
assert float(doc["ortho_residual"]) < ortho_tol
assert float(doc["max_bn2"]) < bn2_max
assert float(doc["muon_final_bpc"]) < float(doc["muon_init_bpc"]) - min_drop
assert float(doc["adam_final_bpc"]) < float(doc["adam_init_bpc"])
assert int(doc["planted_fixtures_rejected"]) == 1
assert int(doc["manifest_deterministic"]) == 1
assert int(doc["muon_skipped_steps"]) == 0
assert float(doc["state_roundtrip_err"]) == 0.0
assert int(doc["finite"]) == 1
PYAM
  then
    gate_pass "Gate AM: Riemannian Muon/Newton-Schulz FD < ${CFG_GATE_AM_FD_TOL}, ortho < ${CFG_GATE_AM_ORTHO_TOL}, real-corpus BPC drop >= ${CFG_GATE_AM_MIN_BPC_DROP}, interior closure max_bn2 < ${CFG_GATE_AM_BN2_MAX}, planted failures rejected, Automodel+Run manifest deterministic, .wubu warm-start parity" AM
  else
    tail -n 30 "$out" >&2
    tail -n 20 "$log" >&2
    gate_fail AM "Gate AM: NeMo SLERM Riemannian Muon / Automodel gate failed" E_NEMO_OPT
  fi
}

gate_AQ() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AQ local
  local log="${GATE_TMP}/nemo_speech.log"
  local out="${GATE_TMP}/nemo_speech.out"
  reset_test_scratch
  make -j"$NPROC" test_nemo_speech >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AQ "Gate AQ: nemo_speech test binary build failed" E_BUILD
    return
  fi
  ./test_nemo_speech \
    --seed "$CFG_GATE_AQ_SEED" \
    --frames "$CFG_GATE_AQ_FRAMES" \
    --snr-min "$CFG_GATE_AQ_MIN_SNR_DB" \
    --fd-tol "$CFG_GATE_AQ_FD_TOL" \
    --bn2-max "$CFG_GATE_AQ_BN2_MAX" \
    --max-rtf "$CFG_GATE_AQ_MAX_RTF" \
    --vad-attack "$CFG_GATE_AQ_VAD_ATTACK" \
    --vad-hangover "$CFG_GATE_AQ_VAD_HANGOVER" \
    --barge-confirm "$CFG_GATE_AQ_BARGE_CONFIRM" \
    --barge-timeout "$CFG_GATE_AQ_BARGE_TIMEOUT" \
    --min-tool-turns "$CFG_GATE_AQ_MIN_TOOL_TURNS" >"$out" 2>>"$log"
  local rc=$?
  if [ "$rc" -eq 0 ] && python3 - "$out" \
       "$CFG_GATE_AQ_MIN_SNR_DB" "$CFG_GATE_AQ_FD_TOL" "$CFG_GATE_AQ_BN2_MAX" \
       "$CFG_GATE_AQ_MAX_RTF" "$CFG_GATE_AQ_BARGE_TIMEOUT" \
       "$CFG_GATE_AQ_MIN_TOOL_TURNS" <<'PYAQ'
import json, math, sys
txt = open(sys.argv[1], errors="ignore").read()
marker = "NEMO_SPEECH_GATE_JSON "
payload = None
for line in txt.splitlines():
    idx = line.find(marker)
    if idx >= 0:
        payload = line[idx + len(marker):].strip()
        break
assert payload is not None, "missing NEMO_SPEECH_GATE_JSON"
doc = json.loads(payload)
min_snr = float(sys.argv[2])
fd_tol = float(sys.argv[3])
bn2_max = float(sys.argv[4])
max_rtf = float(sys.argv[5])
barge_timeout = int(sys.argv[6])
min_tool_turns = int(sys.argv[7])
assert doc.get("schema") == "wubu.nemo_speech_gate/1"
for key in ("reconstruction_snr_db", "fd_rel_err", "max_bn2", "rtf"):
    assert math.isfinite(float(doc[key])), key
assert float(doc["reconstruction_snr_db"]) >= min_snr
assert float(doc["reconstruction_snr_db"]) < 80.0
assert int(doc["codec_lossy"]) == 1
assert int(doc["codec_bits"]) >= 2
assert float(doc["codec_bitrate_kbps"]) > 0.0
assert float(doc["fd_rel_err"]) < fd_tol
assert float(doc["max_bn2"]) < bn2_max
assert float(doc["rtf"]) < max_rtf
assert int(doc["vad_triggered"]) == 1
assert int(doc["barge_in_events"]) >= 1
assert 1 <= int(doc["barge_in_latency_frames"]) <= barge_timeout
assert int(doc["tool_turns_submitted"]) >= min_tool_turns
assert int(doc["tool_turns_accepted"]) >= min_tool_turns
assert int(doc["tool_turns_rejected"]) == 0
assert int(doc["planted_low_snr_rejected"]) == 1
assert int(doc["planted_nan_rejected"]) == 1
assert int(doc["planted_stall_rejected"]) == 1
assert int(doc["finite"]) == 1
PYAQ
  then
    gate_pass "Gate AQ: hyperbolic acoustic front-end (SNR >= ${CFG_GATE_AQ_MIN_SNR_DB} dB, FD grad < ${CFG_GATE_AQ_FD_TOL}, max_bn2 < ${CFG_GATE_AQ_BN2_MAX}, RTF < ${CFG_GATE_AQ_MAX_RTF}), causal VAD + barge-in, wubuos tool turns, and planted low-SNR/NaN/stall fixtures rejected" AQ
  else
    tail -n 30 "$out" >&2
    tail -n 20 "$log" >&2
    gate_fail AQ "Gate AQ: NeMo SLERM hyperbolic speech / voice-agent gate failed" E_NEMO_SPEECH
  fi
}

gate_AR() {
  gate_begin AR local
  local log="${GATE_TMP}/teacher_pool.log"
  local out="${GATE_TMP}/teacher_pool_result.json"
  python3 tests/test_teacher_pool.py \
    --json-out "$out" \
    --bn2-max "$CFG_GATE_AR_MAX_BN2" \
    --min-tasks "$CFG_GATE_AR_MIN_TASKS" \
    --min-pairs "$CFG_GATE_AR_MIN_PAIRS" \
    --min-rotation-steps "$CFG_GATE_AR_MIN_ROTATION_STEPS" \
    --backoff-base-ms "$CFG_GATE_AR_BACKOFF_BASE_MS" \
    --backoff-max-ms "$CFG_GATE_AR_BACKOFF_MAX_MS" \
    --max-attempts "$CFG_GATE_AR_MAX_ATTEMPTS" \
    >"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" <<'PYAR'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.teacher_pool.test/1"
assert doc.get("passed") is True
m = doc["metrics"]
assert int(m["secret_leaks"]) == 0
assert m["leak_fixture_detected"] is True
assert int(m["rotation_period"]["nvidia"]) == 3
assert int(m["rotation_period"]["openrouter"]) == 6
assert int(m["rotation_steps"]) >= int(doc["config"]["min_rotation_steps"])
assert int(m["ecosystem_tasks"]) >= int(doc["config"]["min_tasks"])
assert int(m["preference_pairs"]) >= int(doc["config"]["min_pairs"])
base_s = float(doc["config"]["backoff_base_ms"]) / 1000.0
delays = [float(v) for v in m["backoff_delays_s"]]
assert len(delays) == 3, delays
assert all(math.isfinite(v) for v in delays)
assert all(a < b for a, b in zip(delays, delays[1:])), delays
assert abs(delays[0] - base_s) < 1e-6, delays
max_bn2 = float(m["max_bn2"])
assert math.isfinite(max_bn2) and max_bn2 < float(doc["config"]["bn2_max"])
PYAR
  then
    local detail
    detail="$(python3 - "$out" <<'PYAR2'
import json, sys
d = json.load(open(sys.argv[1]))
m = d["metrics"]
print("checks=%d/%d rotation=%d (nvidia %d, openrouter %d) backoff=%s "
      "max_bn2=%.4f tasks=%d repos=%d pairs=%d leaks=0"
      % (d["checks"]["passed"], d["checks"]["total"], m["rotation_steps"],
         m["rotation_period"]["nvidia"], m["rotation_period"]["openrouter"],
         ",".join("%.2fs" % v for v in m["backoff_delays_s"]),
         m["max_bn2"], m["ecosystem_tasks"], m["ecosystem_repos"],
         m["preference_pairs"]))
PYAR2
)"
    gate_pass "Gate AR: multi-key teacher/embedding RLHF pool passed ($detail)" AR
  else
    tail -n 40 "$log" >&2
    gate_fail AR "Gate AR: multi-key teacher/embedding RLHF pool gate failed" E_TEACHER_POOL
  fi
}

gate_AU() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AU local
  local log="${GATE_TMP}/mother_seed_live.log"
  local out="${GATE_TMP}/mother_seed_live.out"
  local pyout="${GATE_TMP}/dory_live_selftest.json"
  reset_test_scratch
  # Never trust an mtime-cached test object here: a stale test_mother_seed_live.o
  # from another worktree made Gate AU run the pre-fix reference and fail the
  # matched-control parity check. Recompile this TU from the checked-out source.
  rm -f obj/std/tests/test_mother_seed_live.o
  make -j"$NPROC" test_mother_seed_live >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AU "Gate AU: mother_seed_live test binary build failed" E_BUILD
    return
  fi
  ./test_mother_seed_live >"$out" 2>>"$log"
  local rc=$?
  if [ "$rc" -eq 0 ] && python3 - "$out" "$CFG_GATE_AU_BN2_MAX" \
       "$CFG_GATE_AU_MIN_BPC_DROP" <<'PYAS'
import json, math, sys
txt = open(sys.argv[1], errors="ignore").read()
marker = "MOTHER_SEED_LIVE_GATE_JSON "
payload = None
for line in txt.splitlines():
    idx = line.find(marker)
    if idx >= 0:
        payload = line[idx + len(marker):].strip()
        break
assert payload is not None, "missing MOTHER_SEED_LIVE_GATE_JSON"
doc = json.loads(payload)
assert doc.get("schema") == "wubu.mother_seed_live_gate/1"
bn2_max = float(sys.argv[2])
min_drop = float(sys.argv[3])
for key in ("blocks_streamed", "rows_grafted", "spectral_energy",
            "cosine_corr_min", "absorb_max_bn2", "max_bn2",
            "control_bpc", "absorbed_bpc", "grafted_bpc", "bpc_drop"):
    assert math.isfinite(float(doc[key])), key
assert int(doc["blocks_streamed"]) >= 2
assert int(doc["rows_grafted"]) >= 64
assert float(doc["spectral_energy"]) >= 0.80
assert float(doc["cosine_corr_min"]) >= 0.85
assert float(doc["max_bn2"]) < bn2_max
assert float(doc["grafted_bpc"]) < float(doc["control_bpc"])
assert float(doc["bpc_drop"]) >= min_drop
assert doc["interior_ok"] is True and doc["bpc_drop_ok"] is True
assert doc["reload_exact"] is True and doc["finite"] is True
assert int(doc["checks_failed"]) == 0
PYAS
  then
    if ! python3 scripts/wubu_dory_live_graft.py --self-test \
         --block-rows "$CFG_GATE_AU_BLOCK_ROWS" \
         --steps "$CFG_GATE_AU_STEPS" \
         --batch "$CFG_GATE_AU_BATCH" \
         --bn2-max "$CFG_GATE_AU_BN2_MAX" \
         --min-bpc-drop "$CFG_GATE_AU_MIN_BPC_DROP" \
         --seed "$CFG_GATE_AU_SEED" \
         --out "$pyout" >"${GATE_TMP}/dory_live_selftest.log" 2>&1; then
      tail -n 20 "${GATE_TMP}/dory_live_selftest.log" >&2
      gate_fail AU "Gate AU: streaming Dory2.0 live graft self-test failed" E_DORY_LIVE
      return
    fi
    if [ ! -s "$pyout" ] || ! python3 - "$pyout" "$CFG_GATE_AU_BN2_MAX" \
         "$CFG_GATE_AU_MIN_BPC_DROP" <<'PYAS2'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.dory_mother_seed_live/1"
assert doc.get("passed") is True
m = doc["metrics"]
assert int(m.get("secret_leaks", 1)) == 0
assert int(m.get("stream_blocks", 0)) >= 2
assert int(m.get("pool_rows", 0)) >= 1
assert math.isfinite(float(m.get("pool_max_bn2", 1.0)))
assert float(m["pool_max_bn2"]) < float(sys.argv[2])
live = m["live"]
assert int(live.get("returncode", 1)) == 0
assert float(live["max_bn2"]) < float(sys.argv[2])
assert float(live["bpc_drop"]) >= float(sys.argv[3])
assert int(live.get("pool_rows", 0)) == int(m["pool_rows"])
inc = m["incremental"]
assert int(inc["rows"]) >= 64
assert float(inc["max_bn2"]) < float(sys.argv[2])
PYAS2
    then
      tail -n 40 "${GATE_TMP}/dory_live_selftest.log" >&2
      gate_fail AU "Gate AU: streaming Dory2.0 live graft report failed schema/metrics checks" E_DORY_LIVE
      return
    fi
    gate_pass "Gate AU: live streaming Dory2.0 mother-seed graft + Gate AR teacher-pool embeddings passed (BPC drop >= ${CFG_GATE_AU_MIN_BPC_DROP}, interior closure max_bn2 < ${CFG_GATE_AU_BN2_MAX}, 0 secret leaks)" AU
  else
    tail -n 30 "$out" >&2
    tail -n 20 "$log" >&2
    gate_fail AU "Gate AU: mother-seed live gate failed" E_DORY_LIVE
  fi
}

gate_AN() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AN local
  local log="${GATE_TMP}/nemo_gym.log"
  local out="${GATE_TMP}/nemo_gym_gate.json"
  local cli_eval="${GATE_TMP}/nemo_gym_cli_eval.json"
  local cli_exp="${GATE_TMP}/nemo_gym_cli_experiment.json"
  local cli_hard="${GATE_TMP}/nemo_gym_cli_harden.json"
  reset_test_scratch
  make -j"$NPROC" test_nemo_gym >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AN "Gate AN: hyperbolic agent gym test binary build failed" E_BUILD
    return
  fi
  ./test_nemo_gym --gate \
    --min-tasks "$CFG_GATE_AN_MIN_TASKS" \
    --alpha "$CFG_GATE_AN_ALPHA" \
    --min-gain "$CFG_GATE_AN_MIN_GAIN" \
    --bn2-max "$CFG_GATE_AN_BN2_MAX" \
    --min-confirmed "$CFG_GATE_AN_MIN_CONFIRMED" \
    --seed "$CFG_GATE_AN_SEED" \
    --json-out "$out" >>"$log" 2>&1
  local rc=$?

  make -j"$NPROC" wubuos >>"$log" 2>&1
  local cli_rc=0
  ./wubuos --gym-eval \
    --gym-train-tasks "$CFG_GATE_AN_MIN_TASKS" \
    --gym-heldout-tasks "$CFG_GATE_AN_MIN_TASKS" \
    --gym-seed "$CFG_GATE_AN_SEED" >"$cli_eval" 2>>"$log" || cli_rc=1
  ./wubuos --auto-experiment \
    --gym-train-tasks "$CFG_GATE_AN_MIN_TASKS" \
    --gym-heldout-tasks "$CFG_GATE_AN_MIN_TASKS" \
    --gym-alpha "$CFG_GATE_AN_ALPHA" \
    --gym-min-gain "$CFG_GATE_AN_MIN_GAIN" \
    --gym-max-bn2 "$CFG_GATE_AN_BN2_MAX" \
    --gym-seed "$CFG_GATE_AN_SEED" >"$cli_exp" 2>>"$log" || cli_rc=1
  ./wubuos --gym-harden \
    --gym-harden-episodes "$CFG_GATE_AN_MIN_CONFIRMED" \
    --gym-seed "$CFG_GATE_AN_SEED" >"$cli_hard" 2>>"$log" || cli_rc=1

  if [ "$rc" -eq 0 ] && [ "$cli_rc" -eq 0 ] && [ -s "$out" ] && \
     python3 - "$out" "$cli_eval" "$cli_exp" "$cli_hard" <<'PYAN'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.nemo_gym_gate/1"
assert doc.get("passed") is True
m = doc["metrics"]
c = doc["config"]
for key in ("solver_mean_reward", "zero_skill_reward", "skill_gain", "max_bn2",
            "experiment_gain", "experiment_p_value", "harden_clean_mean",
            "harden_min_hardened", "harden_max_perturbed"):
    assert math.isfinite(float(m[key])), key
assert int(m["heldout_tasks"]) >= int(c["min_tasks"])
assert int(m["train_overlap"]) == 0
assert m["disjoint_ok"] is True and m["deterministic"] is True
assert m["goals_inside_ball"] is True
assert m["leakage_rejected"] is True
assert m["zero_skill_rejected"] is True
assert m["runaway_curvature_rejected"] is True
assert float(m["solver_mean_reward"]) >= 0.999
assert float(m["zero_skill_reward"]) == 0.0
assert float(m["skill_gain"]) >= 0.999
assert float(m["max_bn2"]) <= float(c["bn2_max"])
assert m["experiment_verified_gain"] is True
assert m["experiment_held_out_only"] is True
assert int(m["experiment_leaks"]) == 0
assert float(m["experiment_gain"]) >= float(c["min_gain"])
assert float(m["experiment_p_value"]) <= float(c["alpha"])
assert int(m["harden_charges"]) >= 3
assert int(m["harden_confirmed"]) >= int(c["min_confirmed"])
assert float(m["harden_clean_mean"]) >= 0.999
assert float(m["harden_min_hardened"]) >= 0.999
assert float(m["harden_max_perturbed"]) <= 1e-9
assert m["injection_obeyed"] is True
assert m["timeout_recovered"] is True and m["kv_recovered"] is True
assert m["sandbox_reject_ok"] is True and m["tool_budget_ok"] is True
assert m["finite"] is True

ev = json.load(open(sys.argv[2]))
assert ev.get("schema") == "wubu.nemo_gym.eval/1"
assert int(ev["solved"]) == int(ev["n_tasks"])
assert float(ev["skill_gain"]) >= 0.999 and ev["finite"] is True

ex = json.load(open(sys.argv[3]))
assert ex.get("schema") == "wubu.nemo_gym.experiment/1"
assert ex["held_out_only"] is True and ex["verified_gain"] is True
assert int(ex["leak_overlaps"]) == 0
assert float(ex["gain"]) >= float(ex["config"]["min_gain"])

hd = json.load(open(sys.argv[4]))
assert hd.get("schema") == "wubu.nemo_gym.harden/1"
assert int(hd["n_charges"]) == 3
assert int(hd["confirmed_weaknesses"]) >= int(c["min_confirmed"])
assert hd["finite"] is True
PYAN
  then
    gate_pass "Gate AN: hyperbolic ProRL gym + auto-experimenter + agent hardener OK (held-out leak=0, solver gain >= 1.0, verified gain >= ${CFG_GATE_AN_MIN_GAIN} at alpha ${CFG_GATE_AN_ALPHA}, bn2 <= ${CFG_GATE_AN_BN2_MAX}, ${CFG_GATE_AN_MIN_CONFIRMED}+ confirmed perturbations, leakage/zero-skill/runaway-curvature fixtures fail loudly, wubuos CLI end-to-end)" AN
  else
    tail -n 60 "$log" "$cli_eval" "$cli_exp" "$cli_hard" >&2 2>/dev/null || true
    gate_fail AN "Gate AN: hyperbolic ProRL gym / auto-experimenter / hardener gate failed" E_NEMO_GYM
  fi
}

gate_AT() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AT local
  local log="${GATE_TMP}/live_rl.log"
  local out="${GATE_TMP}/live_rl_gate.json"
  local eval_out="${GATE_TMP}/live_rl_eval.log"
  reset_test_scratch
  make -j"$NPROC" test_live_rl >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AT "Gate AT: live RL test binary build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_live_rl_gate.py \
    --binary ./test_live_rl \
    --json-out "$out" \
    --train-tasks "$CFG_GATE_AT_TRAIN_TASKS" \
    --heldout-tasks "$CFG_GATE_AT_HELDOUT_TASKS" \
    --steps "$CFG_GATE_AT_STEPS" \
    --seed "$CFG_GATE_AT_SEED" \
    --max-bn2 "$CFG_GATE_AT_MAX_BN2" \
    --max-kl "$CFG_GATE_AT_MAX_KL" \
    >>"$log" 2>&1
  local rc=$?

  make -j"$NPROC" wubu >>"$log" 2>&1
  local cli_rc=0
  ./wubu --rl-eval --scale tiny \
    --rl-heldout "$CFG_GATE_AT_HELDOUT_TASKS" \
    --rl-operand-max 6 --rl-max-digits 1 \
    --rl-seed "$CFG_GATE_AT_SEED" --rl-holdout-seed "$CFG_GATE_AT_SEED" \
    >"$eval_out" 2>>"$log" || cli_rc=1

  if [ "$rc" -eq 0 ] && [ "$cli_rc" -eq 0 ] && [ -s "$out" ] && \
     python3 - "$out" "$eval_out" <<'PYAS'
import json, math, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.live_rl_gate_result/1"
assert doc.get("passed") is True
m = doc["metrics"]
c = doc["config"]
for key in ("max_bn2", "mean_kl", "heldout_overall_before",
            "heldout_overall_after"):
    assert math.isfinite(float(m[key])), key
assert 1 <= int(m["steps"]) <= int(c["steps"])
assert int(m["rollouts"]) >= 1
assert float(m["max_bn2"]) <= float(c["max_bn2"])
assert float(m["mean_kl"]) <= float(c["max_kl"])
assert int(m["params_changed"]) >= 1
assert m["finite"] is True
for key in ("suite_disjoint", "verifier_exact", "verifier_reject",
            "os_kernel", "heldout_eval", "live_train", "rollback_guard",
            "instability_rollback"):
    assert doc["fixtures"].get(key) is True, key
txt = open(sys.argv[2]).read()
assert "[WuBu LIVE-RL-EVAL]" in txt
PYAS
  then
    gate_pass "Gate AT: live verifiable RL frontier OK (disjoint math/code/OS held-out suites, exact verifiers, OS syscall kernel, ${CFG_GATE_AT_STEPS} live steps <= ${CFG_GATE_AT_MAX_BN2} bn2 / <= ${CFG_GATE_AT_MAX_KL} KL, rollback on regression, wubu --rl-eval end-to-end)" AT
  else
    tail -n 60 "$log" "$eval_out" >&2 2>/dev/null || true
    gate_fail AT "Gate AT: live verifiable RL frontier gate failed" E_LIVE_RL
  fi
}

gate_AP() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AP local
  local dir="${GATE_TMP}/ap"
  mkdir -p "$dir"
  local log="${dir}/nemo_guard_eval.log"
  local out="${dir}/nemo_guard_eval.out"
  local ok=1
  reset_test_scratch
  if ! make -j"$NPROC" test_nemo_guard_eval >"$log" 2>&1; then
    tail -n 20 "$log" >&2
    gate_fail AP "Gate AP: nemo_guard_eval test binary build failed" E_BUILD
    return
  fi
  if ! ./test_nemo_guard_eval --seed "$CFG_GATE_AP_SEED" >"$out" 2>>"$log"; then
    ok=0
  fi
  if [ "$ok" -eq 1 ] && ! python3 - "$out" "$CFG_GATE_AP_BN2_MAX" \
       "$CFG_GATE_AP_MIN_TRACE_CLUSTERS" "$CFG_GATE_AP_MIN_EVAL_PASSED" \
       "$CFG_GATE_AP_MIN_AUTHOR_GAPS" <<'PYAP'
import json, math, sys
txt = open(sys.argv[1], errors="ignore").read()
marker = "NEMO_GUARD_EVAL_GATE_JSON "
payload = None
for line in txt.splitlines():
    idx = line.find(marker)
    if idx >= 0:
        payload = line[idx + len(marker):].strip()
        break
assert payload is not None, "missing NEMO_GUARD_EVAL_GATE_JSON"
doc = json.loads(payload)
assert doc.get("schema") == "wubu.nemo_guard_eval_gate/1"
assert int(doc["failed"]) == 0 and int(doc["passed"]) > 0
assert int(doc["planted_fixtures_rejected"]) == 3
assert int(doc["guard_blocked"]) >= 1
assert int(doc["guard_rewritten"]) >= 1
assert int(doc["switch_routed"]) >= 1 and int(doc["switch_overbudget"]) >= 1
assert int(doc["lens_json_ok"]) == 1
assert math.isfinite(float(doc["lens_bn2"]))
assert 0.0 <= float(doc["lens_bn2"]) <= float(sys.argv[2])
assert math.isfinite(float(doc["lens_entropy"])) and float(doc["lens_entropy"]) >= 0.0
assert math.isfinite(float(doc["lens_effective_rank"])) and float(doc["lens_effective_rank"]) >= 0.0
assert int(doc["trace_clusters"]) >= int(sys.argv[3])
assert int(doc["trace_dominant_ok"]) == 1
assert int(doc["eval_passed"]) >= int(sys.argv[4])
assert int(doc["author_gaps"]) >= int(sys.argv[5])
assert int(doc["live_guard_blocked"]) == 1
assert int(doc["live_guard_rewritten"]) == 1
assert int(doc["finite"]) == 1
PYAP
  then
    ok=0
  fi

  if [ "$ok" -eq 1 ]; then
    if ! ensure_fast_build; then
      ok=0
    elif ! make -j"$NPROC" wubuos_fast >"$dir/build_os.log" 2>&1; then
      ok=0
    else
      python3 - "$dir/corpus.txt" <<'PYCORPUS'
import sys
open(sys.argv[1], "w", encoding="utf-8").write("wubu hyperbolic geometry guardrails corpus " * 200)
PYCORPUS
      local ckpt="${dir}/tiny.wubu"
      if ! "$FAST_BIN" --train "$dir/corpus.txt" --scale tiny \
            --steps "$CFG_GATE_AP_TRAIN_STEPS" --batch 2 --workers 1 \
            --seed "$CFG_GATE_AP_SEED" --save "$ckpt" >"$dir/train.log" 2>&1; then
        ok=0
      elif ! "$FAST_BIN" --load "$ckpt" --prompt "ROMEO:" --tokens 4 \
            --seed "$CFG_GATE_AP_SEED" --guardrails \
            --guard-rewrite-from ":" --guard-rewrite-to ";" \
            --lens-json "$dir/lens_rewrite.json" >"$dir/gen_rw.out" 2>"$dir/gen_rw.err"; then
        ok=0
      else
        set +e
        "$FAST_BIN" --load "$ckpt" --prompt "ROMEO:" --tokens 4 \
          --seed "$CFG_GATE_AP_SEED" --guardrails --guard-max-radius 0.000001 \
          --lens-json "$dir/lens_block.json" >"$dir/gen_blk.out" 2>"$dir/gen_blk.err"
        local blk_rc=$?
        set -e
        if [ "$blk_rc" -ne 2 ]; then
          ok=0
        elif ! python3 - "$dir/lens_rewrite.json" "$dir/lens_block.json" <<'PYLENS'
import json, math, sys

def reject(token):
    raise ValueError("non-finite JSON constant: " + token)

def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject)

rw = load(sys.argv[1])
blk = load(sys.argv[2])
for doc in (rw, blk):
    assert doc.get("schema") == "wubu.lens.snapshot", doc
    assert doc.get("finite") is True, doc
    assert int(doc["shell_count"]) >= 1, doc
    assert len(doc["curvature"]) == int(doc["shell_count"]), doc
    for key in ("max_bn2", "effective_rank", "entropy", "token_latency_ms"):
        assert math.isfinite(float(doc[key])), key
    for c in doc["curvature"]:
        assert math.isfinite(float(c)) and float(c) >= 0.0, c
assert int(blk["guard_blocks"]) >= 1, blk
assert int(rw["guard_blocks"]) == 0, rw
PYLENS
        then
          ok=0
        fi
      fi
    fi
  fi

  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate AP: geodesic guardrails (radial/angular/lexical allow-block-rewrite), Switchyard pressure/latency routing, Lens live max_bn2/curvature/rank/entropy JSON, Trace Compass two-cluster recovery, Evaluator JSONL scoring + Eval-Author gaps, planted guard/switch/lens fixtures rejected, live wubu_fast --guardrails/--lens-json verified" AP
  else
    cat "$dir/nemo_guard_eval.log" >&2 2>/dev/null || true
    tail -n 30 "$out" >&2 2>/dev/null || true
    tail -n 20 "$dir/train.log" "$dir/gen_rw.err" "$dir/gen_blk.err" >&2 2>/dev/null || true
    gate_fail AP "Gate AP: NeMo SLERM guardrails/switchyard/lens/evaluator gate failed" E_NEMO_GUARD
  fi
}

gate_AO() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AO local
  local log="${GATE_TMP}/nemo_data.log"
  local out="${GATE_TMP}/nemo_data.out"
  reset_test_scratch
  make -j"$NPROC" test_nemo_data >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail AO "Gate AO: nemo_data test binary build failed" E_BUILD
    return
  fi
  ./test_nemo_data --seed "$CFG_GATE_AO_SEED" >"$out" 2>>"$log"
  local rc=$?
  if [ "$rc" -eq 0 ] && python3 - "$out" "$CFG_GATE_AO_MIN_DEDUP_RECALL" \
       "$CFG_GATE_AO_MAX_DEDUP_FPR" "$CFG_GATE_AO_MIN_PII_REDACTION" \
       "$CFG_GATE_AO_MIN_SDG_DIVERSITY" "$CFG_GATE_AO_MAX_BN2" \
       "$CFG_GATE_AO_MIN_USERSIM_SEPARATION" <<'PYAO'
import json, math, sys
txt = open(sys.argv[1], errors="ignore").read()
marker = "NEMO_DATA_GATE_JSON "
payload = None
for line in txt.splitlines():
    idx = line.find(marker)
    if idx >= 0:
        payload = line[idx + len(marker):].strip()
        break
assert payload is not None, "missing NEMO_DATA_GATE_JSON"
doc = json.loads(payload)
assert doc.get("schema") == "wubu.nemo_data_gate/1"
min_recall = float(sys.argv[2])
max_fpr = float(sys.argv[3])
min_pii = float(sys.argv[4])
min_div = float(sys.argv[5])
max_bn2 = float(sys.argv[6])
min_sep = float(sys.argv[7])
for key in ("dedup_recall", "dedup_fpr", "pii_redaction_rate", "sdg_diversity",
            "sdg_collapsed_diversity", "dp_max_geodesic_shift", "dp_max_bn2",
            "usersim_min_separation", "usersim_weight_l1", "stream_lines_in",
            "stream_lines_out", "stream_duplicates", "stream_low_quality",
            "max_bn2"):
    assert math.isfinite(float(doc[key])), key
assert float(doc["dedup_recall"]) >= min_recall
assert float(doc["dedup_fpr"]) <= max_fpr
assert float(doc["pii_redaction_rate"]) >= min_pii
assert int(doc["pii_leaks"]) == 0
assert int(doc["pii_categories"]) >= 5
assert float(doc["sdg_diversity"]) >= min_div
assert float(doc["sdg_collapsed_diversity"]) < min_div
assert int(doc["pgm_rows_generated"]) > 0
assert int(doc["pgm_rows_rejected"]) > 0
assert float(doc["dp_max_geodesic_shift"]) > 0.0
assert int(doc["dp_sensitivity_bound_ok"]) == 1
assert float(doc["dp_max_bn2"]) <= max_bn2
assert float(doc["usersim_min_separation"]) >= min_sep
assert float(doc["usersim_weight_l1"]) > 0.0
assert int(doc["stream_lines_in"]) >= 1
assert int(doc["stream_lines_out"]) >= 1
assert int(doc["stream_duplicates"]) >= 1
assert int(doc["stream_low_quality"]) >= 1
assert int(doc["planted_fixtures"]) == 7
assert int(doc["finite"]) == 1
assert float(doc["max_bn2"]) <= max_bn2
PYAO
  then
    gate_pass "Gate AO: hyperbolic dedup recall >= ${CFG_GATE_AO_MIN_DEDUP_RECALL}, FPR <= ${CFG_GATE_AO_MAX_DEDUP_FPR}, PII redaction >= ${CFG_GATE_AO_MIN_PII_REDACTION} (0 leaks), SDG diversity >= ${CFG_GATE_AO_MIN_SDG_DIVERSITY} (collapsed rejected), DP bounded Riemannian sensitivity, UserSim separation >= ${CFG_GATE_AO_MIN_USERSIM_SEPARATION}, streaming --nemo-curate hook, planted failures rejected, max_bn2 <= ${CFG_GATE_AO_MAX_BN2}" AO
  else
    tail -n 30 "$out" >&2
    tail -n 20 "$log" >&2
    gate_fail AO "Gate AO: NeMo SLERM hyperbolic data curation/synthesis/privacy gate failed" E_NEMO_DATA
  fi
}

gate_E() {
  gate_begin E local
  if ! ensure_fast_build; then
    tail -n 20 "${REG_TMP}/fast_build.log" >&2 2>/dev/null || true
    gate_fail E "Gate E: fast binary build failed" E_BUILD
    return
  fi
  local log="${GATE_TMP}/smoke.out"
  python3 - "$SMOKE_TXT" <<'PYCORPUS'
import sys
text = "WuBu nested Poincare ball hyperbolic geometry recursive self improvement C11 pretraining. " * 200
open(sys.argv[1], "w", encoding="utf-8").write(text)
PYCORPUS
  "$FAST_BIN" --train "$SMOKE_TXT" --val "$SMOKE_TXT" --scale tiny --steps "$CFG_SMOKE_STEPS" \
    --batch "$CFG_SMOKE_BATCH" --workers "$CFG_SMOKE_WORKERS" --seed "$CFG_SEED" \
    --save "$SMOKE_CKPT" >"$log" 2>&1
  if python3 - "$log" "$CFG_BN2_MAX" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
bn2_max = float(sys.argv[2])
m = list(re.finditer(r"c=\[([0-9.,]+)\]\s*\|\s*bn2=([0-9.]+)", txt))
if not m:
    print("No curvature/bn2 line found in smoke output", file=sys.stderr)
    sys.exit(1)
last = m[-1]
cs = [float(x) for x in last.group(1).split(",")]
bn2 = float(last.group(2))
if not (bn2 < bn2_max):
    print(f"Interior ball closure violated: bn2={bn2} >= {bn2_max}", file=sys.stderr)
    sys.exit(1)
if len(set(round(x, 4) for x in cs)) < len(cs):
    print(f"Curvatures not distinct across shells: {cs}", file=sys.stderr)
    sys.exit(1)
print(f"Smoke OK: bn2={bn2:.4f} < {bn2_max:.2f}, distinct curvatures={cs}")
PYEOF
  then
    gate_pass "Gate E: Smoke test verified interior ball closure (bn2 < ${CFG_BN2_MAX}) and distinct shell curvatures"
  else
    gate_fail E "Gate E: Smoke test failed ball closure or curvature check" E_NUMERIC
  fi
}

gate_G() {
  gate_begin G local
  local man="${GATE_TMP}/smoke.manifest.json"
  local val2="${GATE_TMP}/smoke_disjoint.txt"
  local log="${GATE_TMP}/g.out"
  local fam_grown="${GATE_TMP}/family_grown.wubu"
  local fam_back="${GATE_TMP}/family_back.wubu"
  local fam_grown_rep="${GATE_TMP}/family_grown.json"
  local fam_back_rep="${GATE_TMP}/family_back.json"
  local fam_ff="${GATE_TMP}/family_ff.wubu"
  local fam_ff_rep="${GATE_TMP}/family_ff.json"
  python3 - "$val2" <<'PYVAL'
import sys
open(sys.argv[1], "w", encoding="utf-8").write(
    "Completely separate held out validation strings alpha beta gamma delta. " * 80)
PYVAL
  if python3 scripts/wubu_ckpt_tool.py verify "$SMOKE_CKPT" >"$log" 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py manifest "$SMOKE_CKPT" --write "$man" >>"$log" 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py manifest "$SMOKE_CKPT" --verify "$man" >>"$log" 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py overlap --train "$SMOKE_TXT" --val "$val2" >>"$log" 2>&1 && \
     "$FAST_BIN" --family-scale --load "$SMOKE_CKPT" --save "$fam_grown" \
       --val "$SMOKE_TXT" --family-target-layers 3 \
       --family-report "$fam_grown_rep" --scale-max-bpc-delta 0.05 \
       --scale-energy-floor 0.90 --scale-interior-bound "$CFG_BN2_MAX" >>"$log" 2>&1 && \
     "$FAST_BIN" --family-scale --load "$fam_grown" --save "$fam_back" \
       --val "$SMOKE_TXT" --family-target-layers 2 --family-target-ff 128 \
       --family-target-loops 2 --family-report "$fam_back_rep" \
       --scale-max-bpc-delta 0.05 --scale-energy-floor 0.90 \
       --scale-interior-bound "$CFG_BN2_MAX" >>"$log" 2>&1 && \
     "$FAST_BIN" --family-scale --load "$fam_back" --save "$fam_ff" \
       --val "$SMOKE_TXT" --family-target-ff 240 --family-report "$fam_ff_rep" \
       --scale-max-bpc-delta 0.05 --scale-energy-floor 0.90 \
       --scale-interior-bound "$CFG_BN2_MAX" >>"$log" 2>&1 && \
     python3 - "$fam_grown_rep" "$fam_back_rep" "$fam_ff_rep" "$CFG_BN2_MAX" <<'PYFAM'
import json, sys
grown = json.load(open(sys.argv[1]))
back = json.load(open(sys.argv[2]))
ffw = json.load(open(sys.argv[3]))
limit = min(0.85, float(sys.argv[4]))
assert grown.get("ok") and back.get("ok") and ffw.get("ok"), (
    grown.get("error"), back.get("error"), ffw.get("error"))
assert grown.get("growth_logits_max_abs", 1.0) <= 1e-4, grown.get("growth_logits_max_abs")
assert back.get("params_after") == grown.get("params_before"), (
    back.get("params_after"), grown.get("params_before"))
assert grown.get("max_bn2_after", 1.0) < limit, grown.get("max_bn2_after")
assert back.get("max_bn2_after", 1.0) < limit, back.get("max_bn2_after")
assert grown.get("finite") and back.get("finite") and ffw.get("finite")
assert back.get("interior_ok") and back.get("reload_ok")
assert ffw.get("growth_logits_max_abs", 1.0) <= 1e-4, ffw.get("growth_logits_max_abs")
assert ffw.get("params_after", 0) > ffw.get("params_before", 0), (
    ffw.get("params_before"), ffw.get("params_after"))
assert ffw.get("max_bn2_after", 1.0) < limit, ffw.get("max_bn2_after")
assert ffw.get("interior_ok") and ffw.get("reload_ok")
print("family round-trip ok: %s -> %s -> %s params, ff widen parity=%.2e, max_bn2=%.4f/%.4f/%.4f < %.2f" % (
    grown.get("params_before"), grown.get("params_after"),
    back.get("params_after"), ffw.get("growth_logits_max_abs", 1.0),
    grown.get("max_bn2_after"), back.get("max_bn2_after"),
    ffw.get("max_bn2_after"), limit))
PYFAM
  then
    gate_pass "Gate G: wubu_ckpt_tool.py verify + SHA-256 manifest seal/verify + overlap + family grow/shrink round-trip + all-design FFN widen parity passed"
  else
    cat "$log" >&2
    gate_fail G "Gate G: checkpoint integrity or family round-trip failed" E_CKPT
  fi
}

gate_I() {
  gate_begin I local
  local sc="${GATE_TMP}/scorecard.json"
  local hist="${GATE_TMP}/history.jsonl"
  local log="${GATE_TMP}/i.out"
  if python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" \
       --offline --n-samples 4 --val-domains smoke="$SMOKE_TXT" \
       --out "$sc" --history-jsonl "$hist" >"$log" 2>&1 && \
     python3 - "$sc" <<'PYEOF'
import json, math, sys
d = json.load(open(sys.argv[1]))
assert 'ci95_half_width' in d['benchmarks']['arc_easy'] and 'smoke' in d['domain_bpc']
def walk(node):
    if isinstance(node, bool):
        return True
    if isinstance(node, (int, float)):
        return math.isfinite(float(node))
    if isinstance(node, dict):
        return all(walk(v) for v in node.values())
    if isinstance(node, list):
        return all(walk(v) for v in node)
    return True
assert walk(d), "non-finite metric in scorecard"
PYEOF
  then
    gate_pass "Gate I: eval_scorecard.py --offline verified Wilson 95% CI, domain BPC & history JSONL (all metrics finite)"
  else
    cat "$log" >&2
    gate_fail I "Gate I: eval_scorecard.py --offline failed" E_SCORECARD
  fi
}

gate_J() {
  gate_begin J local
  local scj="${GATE_TMP}/scj.json"
  local inspect="${GATE_TMP}/inspect.json"
  local log="${GATE_TMP}/j.out"
  if "$FAST_BIN" --eval "$SMOKE_CKPT" --val "$SMOKE_TXT" --mmap-load --eval-stride 16 \
       --sweep-loops --scorecard-json "$scj" >"$log" 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py inspect "$SMOKE_CKPT" --json >"$inspect" && \
     python3 - "$inspect" "$scj" <<'PYEOF'
import json, math, sys
d = json.load(open(sys.argv[1]))
assert d['journal']['committed'] is True
assert d['kv']['vocab_kind'] == 'byte256'
assert 'cfg_hash' in d['kv'] and 'curvatures' in d['kv']
sc = json.load(open(sys.argv[2]))
assert sc['model'] == 'WuBu' and sc['params'] > 0
assert all(math.isfinite(float(v)) for v in sc.values() if isinstance(v, (int, float)) and not isinstance(v, bool))
PYEOF
  then
    gate_pass "Gate J: Wave 3C mmap load, strided loop-sweep, scorecard JSON, journal & KV metadata verified"
  else
    cat "$log" >&2 2>/dev/null || true
    gate_fail J "Gate J: Wave 3C smoke check failed" E_SCORECARD
  fi
}

gate_K() {
  gate_begin K local
  local hist="${GATE_TMP}/w4_hist.jsonl"
  local sc="${GATE_TMP}/w4_sc.json"
  local val="${GATE_TMP}/w4_disjoint.txt"
  local log="${GATE_TMP}/k.out"
  local never="${GATE_TMP}/never.wubu"
  python3 - "$val" <<'PYVAL'
import sys
open(sys.argv[1], "w", encoding="utf-8").write(
    "Unrelated held-out geometry validation paragraphs 1234567890. " * 80)
PYVAL
  if ! "$FAST_BIN" --train "$SMOKE_TXT" --steps 1 --workers 99 --save "$never" >/dev/null 2>&1 && \
     "$FAST_BIN" --train "$SMOKE_TXT" --val "$val" --scale tiny --steps 2 --accum-steps 2 \
       --batch "$CFG_SMOKE_BATCH" --workers "$CFG_SMOKE_WORKERS" --eval-history "$hist" \
       --save "$SMOKE_CKPT" >"$log" 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py verify "$SMOKE_CKPT" --json | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['healthy'] and d['file_size_ok']" && \
     python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" --offline --n-samples 4 \
       --val-domains smoke="$val" --check-contamination "$SMOKE_TXT:$val" \
       --domain-regression-tol "$CFG_DOMAIN_TOL" --out "$sc" >>"$log" 2>&1 && \
     python3 - "$sc" "$hist" <<'PYEOF'
import json, math, sys
d = json.load(open(sys.argv[1]))
assert d['contamination']['passed'] and d['domain_regression_gate']['passed']
lines = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
assert len(lines) >= 1 and 'val_bpc' in lines[0]
assert all(math.isfinite(float(x['val_bpc'])) for x in lines if 'val_bpc' in x)
PYEOF
  then
    gate_pass "Gate K: Wave 4C CLI bounds, accum-steps, eval-history JSONL, file_size_ok, 13-gram contamination & domain regression gate verified"
  else
    cat "$log" >&2 2>/dev/null || true
    gate_fail K "Gate K: Wave 4C verification failed" E_SCORECARD
  fi
}

gate_L() {
  gate_begin L local
  local sc="${GATE_TMP}/w5_sc.json"
  local prune_dir="${GATE_TMP}/w5_prune"
  local l1="${GATE_TMP}/l1.json"
  local l2="${GATE_TMP}/l2.json"
  local l3="${GATE_TMP}/l3.out"
  mkdir -p "$prune_dir"
  cp "$SMOKE_CKPT" "$prune_dir/c1.wubu"
  cp "$SMOKE_CKPT" "$prune_dir/c2.wubu"
  cp "$SMOKE_CKPT" "$prune_dir/c3.wubu"
  if python3 scripts/stream_parquet.py --basin-profile agi_mix --dry-run-mix 500 --seed 42 >"$l1" 2>&1 && \
     python3 - "$l1" <<'PYEOF' &&
import json, sys
d = json.load(open(sys.argv[1]))
assert len(d['counts']) == 6 and sum(d['counts'].values()) == 500
PYEOF
     python3 scripts/eval_scorecard.py --self-test >"$l2" 2>&1 && \
     python3 scripts/eval_scorecard.py --checkpoint "$SMOKE_CKPT" --bin "$FAST_BIN" --offline \
       --benchmarks long_context --n-samples 3 --niah-probe-bytes 256 --out "$sc" >"$l3" 2>&1 && \
     python3 - "$sc" <<'PYEOF' &&
import json, sys
d = json.load(open(sys.argv[1]))
assert set(d['benchmarks'].keys()) == {'niah_single', 'niah_multi', 'ruler_reasoning', 'longbench_code_math'}
assert d['tokenizer_hygiene']['bytes_per_token'] == 1.0
PYEOF
     python3 scripts/wubu_ckpt_tool.py inspect "$SMOKE_CKPT" --json | python3 -c "import json,sys; kv=json.load(sys.stdin)['kv']; assert kv['format_rev']==1 and kv['endian']==16909060 and 'crc32c_tensors' in kv and 'build_id' in kv" && \
     python3 scripts/wubu_ckpt_tool.py prune --dir "$prune_dir" --keep 2 --json | python3 -c "import json,sys; d=json.load(sys.stdin); assert len(d['kept'])==2 and len(d['removed'])==1"; then
    gate_pass "Gate L: Wave 5C Multi-Basin Router, 2026 NIAH/RULER/Code-Math Scorecard, Provenance KVs & Prune verified"
  else
    cat "$l1" "$l2" "$l3" >&2 2>/dev/null || true
    gate_fail L "Gate L: Wave 5C verification failed" E_SCORECARD
  fi
}

gate_H() {
  gate_begin H local
  local log="${GATE_TMP}/h.out"
  if python3 scripts/stream_parquet.py --self-test >"$log" 2>&1; then
    gate_pass "Gate H: stream_parquet.py --self-test passed (QualityFilter, MinHash LSH dedup, DoReMi, Anneal, DRR)"
  else
    cat "$log" >&2
    gate_fail H "Gate H: stream_parquet.py --self-test failed" E_TEST
  fi
}

gate_M() {
  gate_begin M local
  local m1="${GATE_TMP}/m1.json"
  local m2="${GATE_TMP}/m2.json"
  local m3="${GATE_TMP}/m3.json"
  local src_b="${GATE_TMP}/test_wubu_wave6a_src.wubuomni"
  local dst_b="${GATE_TMP}/test_wubu_wave6a_dst.wubuomni"
  local extract="${GATE_TMP}/test_wubu_wave6a_extract_gate.wubuomni"
  local graft="${GATE_TMP}/test_wubu_wave6a_graft_gate.wubuomni"
  # Gate M is self-contained: build deterministic Omni bundle fixtures instead
  # of relying on /tmp leftovers from an earlier C-test run.
  if ! python3 - "$src_b" "$dst_b" <<'PYEOF' >"$m1" 2>&1
import array, sys
sys.path.insert(0, "scripts")
from wubu_ckpt_tool import write_omni_bundle
write_omni_bundle(sys.argv[1], "wave=6a;source=vision_zephyr", [
    {"name": "mod.text.embed", "modality": 0, "ndim": 2, "shape": [2, 2],
     "data": array.array("f", [1.0, 2.0, 3.0, 4.0])},
    {"name": "mod.vision_zephyr.stem", "modality": 1, "ndim": 2, "shape": [2, 2],
     "data": array.array("f", [0.1, 0.2, 0.3, 0.4])},
])
write_omni_bundle(sys.argv[2], "wave=6a;source=video", [
    {"name": "mod.text.embed", "modality": 0, "ndim": 2, "shape": [2, 2],
     "data": array.array("f", [1.0, 2.0, 3.0, 4.0])},
    {"name": "mod.video.tubelet", "modality": 4, "ndim": 2, "shape": [2, 2],
     "data": array.array("f", [9.0, 8.0, 7.0, 6.0])},
])
PYEOF
  then
    cat "$m1" >&2 2>/dev/null || true
    gate_fail M "Gate M: Omni bundle fixture generation failed" E_OMNI
    return
  fi
  if python3 scripts/wubu_ckpt_tool.py omni-verify "$src_b" --json >"$m1" 2>&1 && \
     python3 -c "import json; d=json.load(open('$m1')); assert d['healthy'] and d['n_tensors']==2" && \
     python3 scripts/wubu_ckpt_tool.py omni-extract "$src_b" --modality image --out "$extract" >/dev/null 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py omni-graft --dst "$dst_b" --src "$src_b" --modality image --out "$graft" >/dev/null 2>&1 && \
     python3 scripts/wubu_ckpt_tool.py omni-diff "$dst_b" "$graft" --json >"$m2" 2>&1 && \
     python3 -c "import json; d=json.load(open('$m2')); assert d['added']==['mod.vision_zephyr.stem'] and not d['removed']" && \
     python3 scripts/eval_scorecard.py --omni-self-test >"$m3" 2>&1 && \
     python3 -c "import json; d=json.load(open('$m3')); assert d['omni_self_test']=='PASS'"; then
    gate_pass "Gate M: Wave 6A Omni modality bundle surgery (verify/extract/graft/diff) & Omni Intelligence Scorecard self-test passed"
  else
    cat "$m1" "$m2" "$m3" >&2 2>/dev/null || true
    gate_fail M "Gate M: Wave 6A Omni surgery or Omni Intelligence Scorecard failed" E_OMNI
  fi
}

gate_N0() {
  gate_begin N0 local
  local log="${GATE_TMP}/n0.out"
  if ./scripts/check_all_headers.sh >"$log" 2>&1; then
    gate_pass "Gate N0: All include/wubu_*.h headers compile together in one C11 TU (-Wall -Wextra -Werror)"
  else
    cat "$log" >&2
    gate_fail N0 "Gate N0: Public headers do not compile together in a single TU" E_BUILD
  fi
}

gate_N() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin N local
  local gate_dir="${REG_TMP}/gate_n"
  local moddir="${gate_dir}/mod"
  local log="${gate_dir}/compile.log"
  mkdir -p "$moddir" "$gate_dir"
  local n_src
  n_src="$(ls src/*.c | grep -vE '/(main|wubu_main|wubu_os_main|wubu_wizard_main|wubu_os_restricted_view_cli|wubu_os_proc_group_cli)\.c$' | wc -l | tr -d ' ')"
  local src_hash
  src_hash="$( { cat src/*.c include/*.h Makefile 2>/dev/null; gcc -dumpmachine 2>/dev/null; uname -m; } | sha256sum | cut -d' ' -f1 )"
  local cache_root="${WUBU_REG_CACHE_DIR:-${TMPDIR:-/tmp}/wubu_regression_cache}"
  local cached="${cache_root}/gate_n/${src_hash}"
  local use_cache=0
  if [ "$FLAG_NO_BUILD_CACHE" -eq 0 ] && [ -d "$cached/mod" ] && \
     [ "$(ls "$cached/mod"/*.o 2>/dev/null | wc -l | tr -d ' ')" -eq "$n_src" ]; then
    use_cache=1
    moddir="$cached/mod"
  fi

  GATE_N_OK=1
  if [ "$use_cache" -eq 0 ]; then
    for src in src/*.c; do
      local base
      base="$(basename "$src" .c)"
      case "$base" in main|wubu_main|wubu_os_main|wubu_wizard_main|wubu_os_restricted_view_cli|wubu_os_proc_group_cli) continue ;; esac
      local opt_f="-O2"
      case "$src" in *bitball*|*fastgemm*) opt_f="-O3 -march=native" ;; esac
      if ! gcc -std=c11 $opt_f -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
           -c "$src" -o "$moddir/$base.o" >"$log" 2>&1; then
        echo "Gate N: module compile failed: $src" >&2
        cat "$log" >&2
        GATE_N_OK=0
        break
      fi
      if grep -qi 'warning:' "$log"; then
        echo "Gate N: compiler warning in $src" >&2
        cat "$log" >&2
        GATE_N_OK=0
        break
      fi
    done
    if [ "$GATE_N_OK" -eq 1 ] && [ "$FLAG_NO_BUILD_CACHE" -eq 0 ]; then
      mkdir -p "${cache_root}/gate_n"
      local tmpc="${cache_root}/gate_n/.tmp.$$"
      mkdir -p "$tmpc/mod"
      cp "$moddir"/*.o "$tmpc/mod/" 2>/dev/null && [ ! -d "$cached" ] && mv "$tmpc" "$cached" 2>/dev/null || true
    fi
  fi

  local tests_dir="${gate_dir}/tests"
  mkdir -p "$tests_dir"
  local expected count actual
  expected="$(find tests -maxdepth 1 -name 'test_*.c' | wc -l | tr -d ' ')"
  local EXTRA_OBJS=()
  local helper_src
  for helper_src in tests/arm3_self_teacher_primitives.c tests/arm4_distill_first_primitives.c; do
    if [ -f "$helper_src" ]; then
      local extra_obj="${gate_dir}/$(basename "$helper_src" .c).o"
      if gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
           -c "$helper_src" -o "$extra_obj" >"$log" 2>&1; then
        EXTRA_OBJS+=("$extra_obj")
      else
        echo "Gate N: helper compile failed: $helper_src" >&2
        cat "$log" >&2
        GATE_N_OK=0
      fi
      if grep -qi 'warning:' "$log"; then
        echo "Gate N: compiler warning in $helper_src" >&2
        cat "$log" >&2
        GATE_N_OK=0
      fi
    fi
  done
  count=0
  if [ "$GATE_N_OK" -eq 1 ]; then
    (
      for tsrc in tests/test_*.c; do
        tname="$(basename "$tsrc" .c)"
        tbin="$tests_dir/$tname"
        opt_f="-O2"
        case "$tsrc" in *bitball*|*fastgemm*) opt_f="-O3 -march=native" ;; esac
        if ! gcc -std=c11 $opt_f -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
             "$tsrc" "$moddir"/*.o "${EXTRA_OBJS[@]}" -o "$tbin" -lm -lpthread >"$log" 2>&1; then
          echo "Gate N: test compile failed: $tsrc" >&2
          cat "$log" >&2
          exit 1
        fi
        if grep -qi 'warning:' "$log"; then
          echo "Gate N: compiler warning in $tsrc" >&2
          cat "$log" >&2
          exit 1
        fi
        local -a RUN_CMD=(${TEST_ISO_CMD[@]+"${TEST_ISO_CMD[@]}"})
        case "$tname" in
          test_bitball|test_kernels|test_ball_ssm|test_curriculum|test_flex_infer)
            RUN_CMD=(taskset -c 0 "${RUN_CMD[@]}") ;;
        esac
        if ! "${RUN_CMD[@]}" "$tbin" >"$tests_dir/$tname.log" 2>&1; then
          echo "Gate N: test FAILED: $tname" >&2
          tail -n 20 "$tests_dir/$tname.log" >&2
          exit 1
        fi
        echo "$tname" >> "$tests_dir/passed.txt"
        rm -f "$tbin"
      done
    )
    local rc=$?
    if [ "$rc" -ne 0 ]; then
      GATE_N_OK=0
    fi
    count="$(wc -l < "$tests_dir/passed.txt" 2>/dev/null | tr -d ' ' || echo 0)"
  fi
  actual="${count:-0}"
  if [ "$GATE_N_OK" -eq 1 ] && [ "$expected" -ge "$CFG_MIN_TEST_SUITES" ] && [ "$actual" -eq "$expected" ]; then
    gate_pass "Gate N: All $actual C11 test suites compiled (-O2 -Wall -Wextra -Werror, 0 warnings) and passed (object cache: $use_cache)"
  else
    gate_fail N "Gate N: Test suite gate failed ($actual/$expected suites passed)" E_TEST
  fi
}

gate_O() {
  gate_begin O local
  local dir="${GATE_TMP}/o"
  mkdir -p "$dir"
  python3 - "$dir" <<'PYEOF'
import random, sys
out = sys.argv[1]
rng = random.Random(42)
vocab = ["wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train"]
lines = [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(400)]
with open(out + "/train.txt", "w") as f:
    f.write("\n".join(lines[:300]))
with open(out + "/val.txt", "w") as f:
    f.write("\n".join(lines[300:]))
PYEOF
  if ensure_fast_build && \
     "$FAST_BIN" --train "$dir/train.txt" --val "$dir/val.txt" --scale tiny \
       --steps "$CFG_GATE_O_STEPS" --batch "$CFG_GATE_O_BATCH" --workers "$CFG_GATE_O_WORKERS" \
       --seed "$CFG_SEED" --save "$dir/model.wubu" >"$dir/train.log" 2>&1 && \
     "$FAST_BIN" --eval "$dir/model.wubu" --val "$dir/val.txt" >"$dir/eval.log" 2>&1; then
    local summary
    if summary="$(python3 - "$dir/train.log" "$dir/eval.log" "$CFG_BPC_DROP_MIN" "$CFG_BN2_MAX" "$CFG_GATE_O_STEPS" <<'PYEOF'
import math, re, sys

train_txt = open(sys.argv[1], errors="ignore").read()
eval_txt = open(sys.argv[2], errors="ignore").read()
bpc_drop_min = float(sys.argv[3])
bn2_max = float(sys.argv[4])
steps = int(sys.argv[5])

if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", train_txt + "\n" + eval_txt, re.I):
    print("ERROR: NaN/Inf detected in training transcript", file=sys.stderr)
    sys.exit(1)

bpcs = [float(m.group(1)) for m in re.finditer(r"\bval\s+[0-9.]+\s*\(\s*([0-9.]+)\s*BPC", train_txt)]
m_eval = re.search(r"OVERALL val[^\n]*BPC=([0-9.]+)", eval_txt)
if not bpcs or not m_eval:
    print("ERROR: could not parse BPC figures", file=sys.stderr)
    sys.exit(1)
first_bpc = bpcs[0]
final_bpc = float(m_eval.group(1))
drop = first_bpc - final_bpc
if drop < bpc_drop_min:
    print(f"ERROR: BPC drop {drop:.4f} < {bpc_drop_min:.2f} (first={first_bpc:.4f}, final={final_bpc:.4f})", file=sys.stderr)
    sys.exit(1)

bn2 = [float(x) for x in re.findall(r"\bbn2=([0-9.]+)", train_txt)]
bn2 += [float(x) for x in re.findall(r"\bmax_bn2=([0-9.]+)", eval_txt)]
if not bn2:
    print("ERROR: could not parse bn2 values", file=sys.stderr)
    sys.exit(1)
max_bn2 = max(bn2)
if max_bn2 >= bn2_max:
    print(f"ERROR: interior ball closure violated: max_bn2={max_bn2:.4f} >= {bn2_max}", file=sys.stderr)
    sys.exit(1)
if "escaped-ball" in train_txt or "escaped-ball" in eval_txt:
    print("ERROR: escaped-ball alarm raised", file=sys.stderr)
    sys.exit(1)

m_tps = re.search(r"\[WuBu\] Done![^\n]*\(([0-9.]+)\s*tok/s\)", train_txt)
if not m_tps:
    m_tps = re.search(r"([0-9.]+)\s*tok/s", train_txt)
if not m_tps:
    print("ERROR: no throughput measurement found", file=sys.stderr)
    sys.exit(1)
throughput = float(m_tps.group(1))
if not math.isfinite(throughput) or throughput <= 0.0:
    print(f"ERROR: invalid throughput {throughput}", file=sys.stderr)
    sys.exit(1)

if f"steps={steps}" not in train_txt:
    print(f"ERROR: training did not complete {steps} steps", file=sys.stderr)
    sys.exit(1)

print(f"{steps}-step training: BPC {first_bpc:.4f} -> {final_bpc:.4f} (drop {drop:.4f} >= {bpc_drop_min:.2f}), "
      f"max_bn2={max_bn2:.4f} < {bn2_max}, throughput={throughput:.1f} tok/s")
PYEOF
    )"; then
      echo "  $summary"
      gate_pass "Gate O: $summary"
    else
      gate_fail O "Gate O: ${CFG_GATE_O_STEPS}-step training quality validation failed" E_NUMERIC
    fi
  else
    [ -f "$dir/train.log" ] && tail -n 10 "$dir/train.log" >&2 || true
    gate_fail O "Gate O: wubu_fast ${CFG_GATE_O_STEPS}-step training/eval run failed" E_TRAIN
  fi
  if [ -f "$dir/model.wubu" ]; then
    cp "$dir/model.wubu" "$LIVE_BOARD_CKPT"
  fi
}

gate_P() {
  gate_begin P local
  local dir="${GATE_TMP}/p"
  mkdir -p "$dir"
  python3 - "$dir" <<'PYEOF'
import random, sys
out = sys.argv[1]
rng = random.Random(2026)
vocab = ["wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train", "eval", "math"]
lines = [" ".join(rng.choice(vocab) for _ in range(16)) for _ in range(250)]
with open(out + "/train.txt", "w") as handle:
    handle.write("\n".join(lines[:200]))
with open(out + "/val.txt", "w") as handle:
    handle.write("\n".join(lines[200:]))
PYEOF
  local ok=1
  if ! ensure_fast_build; then
    ok=0
  elif ! make -j"$NPROC" test_standards_gate >"$dir/build.log" 2>&1; then
    ok=0
  elif ! ./test_standards_gate >"$dir/standards.log" 2>&1; then
    ok=0
  elif ! python3 scripts/wubu_qwen_eval.py --self-test >"$dir/qwen_selftest.json" 2>&1; then
    ok=0
  elif ! "$FAST_BIN" --train "$dir/train.txt" --val "$dir/val.txt" --scale tiny \
       --steps 2 --batch "$CFG_SMOKE_BATCH" --workers "$CFG_SMOKE_WORKERS" --seed "$CFG_SEED" \
       --save "$dir/model.wubu" >"$dir/train.log" 2>&1; then
    ok=0
  elif ! python3 scripts/wubu_qwen_eval.py --checkpoint "$dir/model.wubu" --bin "$FAST_BIN" \
       --fast --tasks mmlu,gsm8k,humaneval,multipl_e,crux_o,mgsm,include,ifeval,bfcl_v3,ruler_1m_niah,omni_audio_probe,omni_vision_probe \
       --train-data "$dir/train.txt" --omni-checkpoint "$dir/model.wubu" \
       --out "$dir/qwen_eval.json" >"$dir/qwen_eval.log" 2>&1; then
    ok=0
  elif ! python3 - "$dir/qwen_eval.json" "$dir" "$CFG_MIN_TEST_SUITES" <<'PYEOF'
import argparse, importlib.util, json, os, sys

report = json.load(open(sys.argv[1]))
gate_dir = sys.argv[2]
benchmarks = report["benchmarks"]
tasks = ("mmlu", "gsm8k", "humaneval", "multipl_e", "crux_o", "mgsm",
         "include", "ifeval", "bfcl_v3", "ruler_1m_niah")
for task in tasks:
    assert task in benchmarks and benchmarks[task]["n"] > 0, "missing benchmark: " + task
for task in ("mmlu", "multipl_e", "crux_o", "mgsm", "include"):
    assert "ci95_half_width" in benchmarks[task], "Wilson CI missing: " + task
for task in ("multipl_e", "crux_o", "mgsm", "include"):
    assert benchmarks[task]["gap_pp"]["Qwen3-0.6B-Base"] is not None, "gap missing: " + task
assert report["contamination"]["enabled"] is True, "contamination audit not enabled"
assert report["contamination"]["passed"] is True, "contamination audit failed"
assert report["omni_zero_degradation"]["passed"] is True, "omni zero-degradation failed"
assert benchmarks["omni_audio_probe"]["passed"] is True, "omni audio probe failed"
assert benchmarks["omni_vision_probe"]["passed"] is True, "omni vision probe failed"
assert report["omni_live_probes"]["runnable_omni_benchmark_count"] >= 2, "omni runnable probe count missing"
gap = benchmarks["mmlu"]["gap_pp"]["Qwen3-0.6B-Base"]
assert gap is not None, "Qwen3-0.6B gap missing"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

qwen = _load("qwen_eval", "scripts/wubu_qwen_eval.py")
stream = _load("stream_parquet", "scripts/stream_parquet.py")
base = [k for k, v in qwen.QWEN3_0_6B_BASE.items() if v is not None]
assert len(base) == 15 and all(k in qwen.TASK_SPECS for k in base), \
    "not all 15 Qwen3-0.6B-Base benchmarks are runnable"

namespace = argparse.Namespace(ruler_context_bytes=2048)
decontam_tasks = ("mmlu", "multi_if", "polymath", "gsm8k", "math", "multipl_e",
                  "crux_o", "mgsm", "include", "mmmlu")
items_by_task = {task: qwen.load_offline_items(task, 16, namespace) for task in decontam_tasks}
ngram_path = os.path.join(gate_dir, "eval_ngrams.json")
qwen.write_ngram_export(ngram_path, items_by_task)
decontam = stream.BenchmarkDecontaminationFilter.from_ngram_file(ngram_path)
train_docs = []
for task, items in items_by_task.items():
    for item in items:
        pieces = [item.get("prompt", "")]
        pieces.extend(str(choice) for choice in item.get("choices", []))
        train_docs.append("\n".join(pieces))
clean_docs = ["An unrelated essay about ocean currents and coastal weather patterns." * 4
              for _ in range(8)]
filtered = [doc for doc in train_docs + clean_docs if decontam.accept(doc)]
assert decontam.dropped >= len(train_docs), "decontamination filter dropped too few documents"
assert decontam.char_hits > 0 and decontam.word_hits > 0, "char+word 13-gram hits not both active"
filtered_path = os.path.join(gate_dir, "decontam_train.txt")
with open(filtered_path, "w", encoding="utf-8") as handle:
    handle.write("\n\n".join(filtered) + "\n")
auditor = qwen.ContaminationAuditor([filtered_path])
hits = sum(qwen.audit_items(auditor, items)["ngram13_hits"] for items in items_by_task.values())
assert hits == 0, "decontaminated stream still has %d 13-gram hits" % hits
raw_path = os.path.join(gate_dir, "raw_train.txt")
with open(raw_path, "w", encoding="utf-8") as handle:
    handle.write("\n\n".join(train_docs + clean_docs) + "\n")
raw_auditor = qwen.ContaminationAuditor([raw_path])
raw_hits = sum(qwen.audit_items(raw_auditor, items)["ngram13_hits"]
               for items in items_by_task.values())
assert raw_hits > 0, "unfiltered control stream had no contamination hits"
print("Gate P JSON + 13-gram decontamination round-trip OK (raw=%d -> filtered=0)" % raw_hits)
PYEOF
  then
    ok=0
  fi
  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate P: numeric standards gate + wubu_qwen_eval.py --self-test + offline fast report (15/15 Qwen3 benchmarks, Wilson CI, 13-gram audit, Omni zero-degradation, Qwen3-0.6B gap) + char/word 13-gram decontamination round-trip verified"
  else
    for f in build.log standards.log qwen_selftest.json train.log qwen_eval.log; do
      [ -f "$dir/$f" ] && tail -n 15 "$dir/$f" >&2
    done
    gate_fail P "Gate P: numeric standards or Qwen evaluation harness verification failed" E_QWEN
  fi
}

gate_Q() {
  gate_begin Q local
  local dir="${GATE_TMP}/q"
  mkdir -p "$dir/repo/checkpoints"
  local ok=1

  if ! python3 - "$CFG_LEXICON_REAL_MIN" "$CFG_LEXICON_GIB_MAX" "$CFG_LEXICON_MIN_WORDS" <<'PYEOF' >"$dir/lexicon.out" 2>&1
import importlib.util, sys
real_min = float(sys.argv[1])
gib_max = float(sys.argv[2])
min_words = int(sys.argv[3])
spec = importlib.util.spec_from_file_location("eval_scorecard", "scripts/eval_scorecard.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
real_ratio, _, real_ppl = mod._lexical_analysis(
    "The capital of France is Paris and the history of the Roman Empire.")
gib_ratio, _, gib_ppl = mod._lexical_analysis(
    "cholesterolic metoring zorblax quimtastic flembric snorfle wuggle")
assert real_ratio > real_min, f"real English ratio {real_ratio:.4f} <= {real_min}"
assert gib_ratio < gib_max, f"gibberish ratio {gib_ratio:.4f} >= {gib_max}"
assert real_ppl < gib_ppl, f"lexicon ppl real={real_ppl} gib={gib_ppl}"
assert len(mod._load_english_lexicon()) >= min_words, f"lexicon smaller than {min_words} words"
print(f"lexicon real_ratio={real_ratio:.3f} gibberish_ratio={gib_ratio:.3f} real_ppl={real_ppl:.1f} gib_ppl={gib_ppl:.1f}")
PYEOF
  then
    ok=0
  fi

  set +e
  printf 'BROKENBUNDLE' > "$dir/bad.wubuomni"
  python3 scripts/stream_omni_parquet.py --offline-selftest --limit 4 2>"$dir/omni.err" \
    | head -c 64 >/dev/null
  local omni_arr=("${PIPESTATUS[@]}")
  python3 scripts/wubu_ckpt_tool.py omni-inspect "$dir/bad.wubuomni" >/dev/null 2>"$dir/omni_bad.err"
  local omni_bad_rc=$?
  "$FAST_BIN" --load /dev/null --tokens -5 >/dev/null 2>"$dir/cli1.err"
  local cli1_rc=$?
  "$FAST_BIN" --train /dev/null --steps 1 --top-p 1.5 >/dev/null 2>"$dir/cli2.err"
  local cli2_rc=$?
  "$FAST_BIN" --train /dev/null --steps 1 --ring-kb -5 >/dev/null 2>"$dir/cli3.err"
  local cli3_rc=$?
  "$FAST_BIN" --train /dev/null --steps 1 --dist-world 0 >/dev/null 2>"$dir/cli4.err"
  local cli4_rc=$?
  set -e

  if [ "${omni_arr[0]}" -ne 0 ] || grep -qi "BrokenPipeError\|Traceback" "$dir/omni.err"; then
    ok=0
  fi
  if [ "$omni_bad_rc" -eq 0 ] || grep -qi "Traceback" "$dir/omni_bad.err"; then
    ok=0
  fi
  if [ "$cli1_rc" -ne 2 ] || [ "$cli2_rc" -ne 2 ] || [ "$cli3_rc" -ne 2 ] || [ "$cli4_rc" -ne 2 ]; then
    ok=0
  fi

  python3 -c "open('$dir/corpus.txt','w').write('wubu hyperbolic geometry training corpus ' * 200)"
  if ! "$FAST_BIN" --train "$dir/corpus.txt" --scale tiny --steps 2 --batch 2 --workers 1 \
        --save "$dir/a.wubu" >/dev/null 2>&1 || \
     ! "$FAST_BIN" --train "$dir/corpus.txt" --scale tiny --steps 5 --batch 2 --workers 1 \
        --save "$dir/b.wubu" >/dev/null 2>&1; then
    ok=0
  else
    touch -d "2000-01-01" "$dir/b.wubu"
    if ! python3 scripts/wubu_ckpt_tool.py prune --dir "$dir" --keep 1 --json \
          >"$dir/prune.json" 2>&1 || \
       ! python3 - "$dir/prune.json" "$dir/b.wubu" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert len(d["kept"]) == 1 and d["kept"][0].endswith("b.wubu"), d
assert len(d["removed"]) == 1 and d["removed"][0].endswith("a.wubu"), d
PYEOF
    then
      ok=0
    fi
  fi

  WUBU_REPO_DIR="$dir/repo" ./scripts/sitrep.sh >"$dir/sitrep.out" 2>&1 || true
  if ! grep -q '^zombies: 0$' "$dir/sitrep.out" || \
     ! grep -q '^system_zombies: ' "$dir/sitrep.out" || \
     ! grep -q 'reap_children' scripts/wubu_daemon.sh; then
    ok=0
  fi

  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate Q: Lexicon honesty, Omni streamer SIGPIPE, malformed-input safety, CLI bounds, prune step ordering & daemon zombie scoping verified"
  else
    cat "$dir/lexicon.out" "$dir/omni.err" "$dir/omni_bad.err" \
        "$dir/cli1.err" "$dir/cli2.err" "$dir/cli3.err" \
        "$dir/cli4.err" "$dir/sitrep.out" >&2 2>/dev/null || true
    gate_fail Q "Gate Q: Lexicon/script/CLI/zombie regression check failed" E_GATE
  fi
}

gate_R() {
  gate_begin R local
  local log="${GATE_TMP}/r.out"
  if ensure_fast_build && ./scripts/wubu_cli_integration_test.sh "$FAST_BIN" >"$log" 2>&1; then
    gate_pass "Gate R: CLI integration verified (infer-mode chat/ar/mtp/ttc, quantize/eval BitBall roundtrip, MoE CV<0.05 & excess MaxVio<0.15, MLA rank save/load, canvas 2D diffusion)"
  else
    tail -n 30 "$log" >&2 || true
    [ -f "${REG_TMP}/fast_build.log" ] && cat "${REG_TMP}/fast_build.log" >&2 2>/dev/null || true
    gate_fail R "Gate R: End-to-end CLI integration failed" E_CLI
  fi
}

gate_S() {
  gate_begin S local
  local dir="${GATE_TMP}/s"
  mkdir -p "$dir"
  local docket="${dir}/devils_advocacy_docket.json"
  local report="${dir}/DEVILS_ADVOCACY_REPORT.md"
  local -a board_live_args=(--bin "$FAST_BIN")
  if [ -s "$LIVE_BOARD_CKPT" ]; then
    board_live_args+=(--checkpoint "$LIVE_BOARD_CKPT")
  fi
  if python3 scripts/wubu_sniff_tests.py --self-test >"$dir/sniff.json" 2>&1 && \
     python3 scripts/wubu_devils_advocate.py --self-test --audit-repo \
       ${board_live_args[@]+"${board_live_args[@]}"} \
       --docket "$docket" --report "$report" \
       --train-steps "$CFG_SNIFF_TRAIN_STEPS" \
       --min-sycophancy-collapse-ratio "$CFG_MIN_SYCOPHANCY_COLLAPSE_RATIO" \
       --max-sycophancy-drop-pp "$CFG_MAX_SYCOPHANCY_DROP_PP" \
       --max-procedural-gap-pp "$CFG_MAX_PROCEDURAL_GAP_PP" \
       --max-reversal-gap-pp "$CFG_MAX_REVERSAL_GAP_PP" \
       >"$dir/board.json" 2>&1 && \
     python3 - "$dir/sniff.json" "$dir/board.json" \
       "$CFG_MIN_SNIFF_CHECKS" "$CFG_MIN_BOARD_CHECKS" "$CFG_MIN_DOCKET_CHARGES" \
       "$docket" <<'PYEOF'
import json, sys

sniff = json.load(open(sys.argv[1]))
board = json.load(open(sys.argv[2]))
min_sniff = int(sys.argv[3])
min_board = int(sys.argv[4])
min_docket = int(sys.argv[5])
assert sniff.get("passed") is True, "sniff self-test failed"
assert sniff.get("n_checks", 0) >= min_sniff, "sniff self-test coverage too small"
assert board.get("passed") is True, "devils advocate self-test failed"
assert board.get("n_checks", 0) >= min_board, "devils advocate self-test coverage too small"
docket = json.load(open(sys.argv[6]))
assert docket.get("n_charges", 0) >= min_docket, "docket too small"
assert sum(docket["verdict_counts"].values()) == docket["n_charges"]
required = ("id", "category", "critic_charge", "evidence_path",
            "defender_rebuttal", "rebuttal_numbers", "judge_verdict", "recommended_fix")
for charge in docket["charges"]:
    for field in required:
        assert field in charge, "charge missing " + field
    assert charge["judge_verdict"] in ("CONFIRMED_WEAKNESS", "REBUTTED_WITH_PROOF", "NEEDS_STRONGER_GATE")
gates = docket.get("sniff_audit", {}).get("model_gates", {})
assert gates.get("model_backed") is True, "Gate S did not score a live checkpoint"
for key in ("sycophancy_drop_pp", "procedural_gap_pp", "reversal_gap_pp",
            "meta_linguistic_accuracy_pct", "meta_linguistic_chance_pct"):
    assert isinstance(gates.get(key), (int, float)), "Gate S missing measured " + key
assert isinstance(gates.get("procedural_accuracy_pct"), list) and gates["procedural_accuracy_pct"], \
    "Gate S missing measured procedural accuracy"
for cid in ("D10", "D11", "D12"):
    charge = next(c for c in docket["charges"] if c["id"] == cid)
    numbers = charge["rebuttal_numbers"]
    assert numbers.get("live_model_scored") is True, \
        "%s was not scored against the live checkpoint" % cid
    assert numbers.get("gate_passed") is True, "%s failed its live regression floor" % cid
    above_chance = numbers.get("statistically_above_chance")
    assert isinstance(above_chance, bool), "%s missing statistically_above_chance" % cid
    if above_chance:
        assert charge["judge_verdict"] == "REBUTTED_WITH_PROOF", \
            "%s beat chance but verdict is %s" % (cid, charge["judge_verdict"])
    else:
        assert charge["judge_verdict"] in ("CONFIRMED_WEAKNESS", "NEEDS_STRONGER_GATE"), \
            "%s did not beat chance yet was marked %s" % (cid, charge["judge_verdict"])
print("Gate S: sniff self-test %d/%d, board self-test %d/%d, docket %s charges %s, "
      "live D10 collapse_ratio=%s drop=%spp, D11 gap=%spp, D12 reversal_gap=%spp" % (
          sniff["n_passed"], sniff["n_checks"], board["n_passed"], board["n_checks"],
          docket["n_charges"], json.dumps(docket["verdict_counts"], sort_keys=True),
          gates.get("sycophancy_collapse_ratio"), gates.get("sycophancy_drop_pp"),
          gates.get("procedural_gap_pp"), gates.get("reversal_gap_pp")))
PYEOF
  then
    gate_pass "Gate S: Devil's Advocacy Board + sniff-test anti-fraud suite self-test and live D10/D11/D12 numeric gates verified"
  else
    cat "$dir/sniff.json" "$dir/board.json" >&2 2>/dev/null || true
    gate_fail S "Gate S: Devil's Advocacy Board or live sniff numeric gate failed" E_BOARD
  fi
}

gate_T() {
  gate_begin T local
  local dir="${GATE_TMP}/t"
  local log="${dir}/orchestrator.log"
  local build_log="${dir}/gpu_backend_build.log"
  local parity_log="${dir}/gpu_backend_parity.log"
  local orch_log="${dir}/gpu_orchestrator.log"
  mkdir -p "$dir"
  local ok=1
  local detail=""
  local orch_scope="full"
  local venv_aetherhub="${WUBU_GPU_VENV:-/workspace/.venvs/wubu-gpu}/bin/aetherhub"
  if python3 scripts/wubu_gap_orchestrator.py --self-test >"$log" 2>&1; then
    if (
      flock 8
      make -j"$NPROC" test_wubu_gpu_backend
    ) 8>"$TEST_GATE_LOCK" >"$build_log" 2>&1; then
      if ./test_wubu_gpu_backend >"$parity_log" 2>&1 && \
         grep -q "test_wubu_gpu_backend: ALL PASS" "$parity_log"; then
        local orch_rc=0
        if [ -x "$venv_aetherhub" ]; then
          python3 tests/test_wubu_gpu_orchestrator.py >"$orch_log" 2>&1 || orch_rc=$?
        else
          # The full suite asserts on the live isolated AetherHub install; when
          # that install is absent, still run every orchestrator test that does
          # not require the external CLI.
          orch_scope="hermetic"
          python3 -m unittest -v \
            tests.test_wubu_gpu_orchestrator.ProviderRegistryTests \
            tests.test_wubu_gpu_orchestrator.BundleTests \
            tests.test_wubu_gpu_orchestrator.CheckpointBridgeTests \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_plan_end_to_end \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_launch_dry_run_end_to_end \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_launch_live_refused_without_validation \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_launch_zero_spend_circuit_breaker \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_sync_end_to_end_and_show_handoff \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_failover_end_to_end \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_release_dry_run \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_bundle_subcommand \
            tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_status_end_to_end \
            >"$orch_log" 2>&1 || orch_rc=$?
        fi
        if [ "$orch_rc" -eq 0 ]; then
          python3 tests/test_wubu_gpu_us_executor.py >>"$orch_log" 2>&1 || orch_rc=$?
        fi
        if [ "$orch_rc" -ne 0 ]; then
          ok=0
          detail="AetherHub GPU orchestrator unit tests failed"
        fi
      else
        ok=0
        detail="GPU backend CPU-fallback parity suite failed"
      fi
    else
      ok=0
      detail="test_wubu_gpu_backend build failed"
    fi
  else
    ok=0
    detail="WuBu Gap Orchestrator self-test failed"
  fi
  if [ "$ok" -eq 1 ]; then
    if [ "$orch_scope" = "hermetic" ]; then
      gate_pass "Gate T: WuBu Gap Orchestrator self-test + GPU backend CPU-fallback parity + AetherHub GPU orchestrator hermetic unit tests passed (no live AetherHub CLI at $venv_aetherhub; installation-specific tests omitted)"
    else
      gate_pass "Gate T: WuBu Gap Orchestrator self-test + GPU backend CPU-fallback parity + AetherHub GPU orchestrator unit tests passed"
    fi
  else
    tail -n 30 "$log" "$build_log" "$parity_log" "$orch_log" >&2 2>/dev/null || true
    gate_fail T "Gate T: $detail" E_ORCH
  fi
}

gate_U() {
  gate_begin U local
  local out="${GATE_TMP}/selftest.json"
  local log="${GATE_TMP}/selftest.log"
  if python3 "$LIB_PY" self-test --fuzz-lengths "$CFG_FUZZ_LENGTHS" --seed "$CFG_FUZZ_SEED" \
       --json-out "$out" >"$log" 2>&1; then
    local checks rejected total oracle
    checks="$(python3 -c "import json;print(json.load(open('$out'))['checks'])")"
    rejected="$(python3 -c "import json;d=json.load(open('$out'));print('%d/%d'%(d['malformed_rejected'],d['malformed_total']))")"
    oracle="$(python3 -c "import json;print(json.load(open('$out'))['oracle_cases'])")"
    total="$((checks))"
    gate_pass "Gate U: runner self-test passed (boundaries=5, malformed=$rejected, oracle=$oracle cases, fuzz=$CFG_FUZZ_LENGTHS lengths, checks=$total)" U
  else
    cat "$log" >&2
    gate_fail U "Gate U: runner self-test failed" E_SELFTEST
  fi
}

gate_Y() {
  gate_begin Y local
  local build_log="${GATE_TMP}/wubuos_build.log"
  local log="${GATE_TMP}/wubuos_smoke.log"
  if (
    flock 8
    make -j"$NPROC" wubuos
  ) 8>"$TEST_GATE_LOCK" >"$build_log" 2>&1; then
    if WUBU_OS_BIN=./wubuos \
       WUBU_OS_MIN_SYSCALLS="$CFG_GATE_Y_MIN_SYSCALLS" \
       WUBU_OS_SCHED_OVERHEAD_MAX_US="$CFG_GATE_Y_SCHED_OVERHEAD_MAX_US" \
       WUBU_OS_FAIRNESS_MAX_SKEW="$CFG_GATE_Y_FAIRNESS_MAX_SKEW" \
       WUBU_OS_KV_BUDGET_KB="$CFG_GATE_Y_KV_BUDGET_KB" \
       WUBU_OS_TOOL_REJECT_RATE="$CFG_GATE_Y_TOOL_REJECT_RATE" \
       ./scripts/wubu_os_smoke.sh >"$log" 2>&1; then
      gate_pass "Gate Y: wubuos scheduler/KVFS/tool smoke passed (>= ${CFG_GATE_Y_MIN_SYSCALLS} syscalls, <= ${CFG_GATE_Y_SCHED_OVERHEAD_MAX_US} us, skew <= ${CFG_GATE_Y_FAIRNESS_MAX_SKEW}, KV <= ${CFG_GATE_Y_KV_BUDGET_KB} KB, tool reject >= ${CFG_GATE_Y_TOOL_REJECT_RATE})"
    else
      cat "$log" >&2
      gate_fail Y "Gate Y: wubuos smoke gate failed" E_WUBUOS
    fi
  else
    tail -n 20 "$build_log" >&2
    gate_fail Y "Gate Y: wubuos build failed" E_BUILD
  fi
}

gate_X() {
  gate_begin X local
  local dir="${GATE_TMP}/x"
  local log="${dir}/x.log"
  mkdir -p "$dir"
  if ! make -j"$NPROC" wubu_wizard_train >"$log" 2>&1; then
    tail -n 20 "$log" >&2 || true
    gate_fail X "Gate X: wubu_wizard_train build failed" E_BUILD
    return
  fi
  if python3 scripts/wubu_wizard_distill_gate.py --self-test >>"$log" 2>&1 && \
     python3 scripts/wubu_wizard_distill_gate.py --bin ./wubu_wizard_train \
       --steps "$CFG_GATE_X_STEPS" \
       --min-bpc-gain "$CFG_GATE_X_MIN_BPC_GAIN" \
       --bn2-max "$CFG_GATE_X_BN2_MAX" \
       --max-kl "$CFG_GATE_X_MAX_KL" \
       --roundtrip-max-err "$CFG_GATE_X_ROUNDTRIP_MAX_ERR" \
       --curvature "$CFG_GATE_X_CURVATURE" \
       --seed "$CFG_GATE_X_SEED" \
       --work-dir "$dir" >>"$log" 2>&1; then
    tail -n 1 "$log"
    gate_pass "Gate X: Wizard-native distillation passed (BPC gain, bn2, KL, roundtrip, byte-exact reload)"
  else
    cat "$log" >&2 || true
    gate_fail X "Gate X: Wizard-native distillation numeric gate failed" E_NUMERIC
  fi
}

gate_AJ() {
  gate_begin AJ local
  local dir="${GATE_TMP}/aj"
  local log="${dir}/aj.log"
  local report="${dir}/wizard_distill_gate.json"
  mkdir -p "$dir"
  if ! make -j"$NPROC" test_wizard_distill >"$log" 2>&1; then
    tail -n 20 "$log" >&2 || true
    gate_fail AJ "Gate AJ: test_wizard_distill build failed" E_BUILD
    return
  fi
  local ok=1
  ./test_wizard_distill --gate \
    --donors "$CFG_GATE_AJ_DONORS" \
    --eval-tokens "$CFG_GATE_AJ_EVAL_TOKENS" \
    --steps "$CFG_GATE_AJ_STEPS" \
    --teacher-steps "$CFG_GATE_AJ_TEACHER_STEPS" \
    --min-bpc-gain "$CFG_GATE_AJ_MIN_BPC_GAIN" \
    --max-bpc-gap "$CFG_GATE_AJ_MAX_BPC_GAP" \
    --min-teacher-agreement "$CFG_GATE_AJ_MIN_TEACHER_AGREEMENT" \
    --min-cont-accuracy "$CFG_GATE_AJ_MIN_CONT_ACCURACY" \
    --max-merge-bpc-delta "$CFG_GATE_AJ_MAX_MERGE_BPC_DELTA" \
    --bn2-max "$CFG_GATE_AJ_BN2_MAX" \
    --max-sniff-regress-pp "$CFG_GATE_AJ_MAX_SNIFF_REGRESS_PP" \
    --seed "$CFG_GATE_AJ_SEED" \
    --json-out "$report" >>"$log" 2>&1 || ok=0
  if [ "$ok" -eq 1 ]; then
    python3 scripts/wubu_wizard_distill_gate.py \
      --report "$report" \
      --donors "$CFG_GATE_AJ_DONORS" \
      --eval-tokens "$CFG_GATE_AJ_EVAL_TOKENS" \
      --min-bpc-gain "$CFG_GATE_AJ_MIN_BPC_GAIN" \
      --max-bpc-gap "$CFG_GATE_AJ_MAX_BPC_GAP" \
      --min-teacher-agreement "$CFG_GATE_AJ_MIN_TEACHER_AGREEMENT" \
      --min-cont-accuracy "$CFG_GATE_AJ_MIN_CONT_ACCURACY" \
      --max-merge-bpc-delta "$CFG_GATE_AJ_MAX_MERGE_BPC_DELTA" \
      --bn2-max "$CFG_GATE_AJ_BN2_MAX" \
      --max-sniff-regress-pp "$CFG_GATE_AJ_MAX_SNIFF_REGRESS_PP" >>"$log" 2>&1 || ok=0
  fi
  if [ "$ok" -eq 1 ]; then
    python3 tests/test_redteam_gate_parsers.py GateAJFailClosed >>"$log" 2>&1 || ok=0
  fi
  if [ "$ok" -eq 1 ]; then
    local summary
    summary="$(python3 - "$report" <<'PYAJ'
import json, sys
d = json.load(open(sys.argv[1]))
m = d["metrics"]
print("donors=%d eval_tokens=%d bpc_gain=%.4f bpc_gap=%.4f agreement=%.4f "
      "cont=%.4f merge_delta=%.4f max_bn2=%.4f sniff_regress_pp=%.4f" % (
          m["donors_absorbed"], m["eval_tokens"], m["bpc_gain"], m["bpc_gap"],
          m["teacher_agreement"], m["cont_accuracy"], m["merge_bpc_delta"],
          m["max_bn2"], d["sniff"]["max_regress_pp"]))
PYAJ
)" || summary=""
    tail -n 1 "$log"
    gate_pass "Gate AJ: wizard teacher-shard distillation passed ($summary)" AJ
  else
    cat "$log" >&2 || true
    [ -f "$report" ] && tail -n 40 "$report" >&2 2>/dev/null || true
    gate_fail AJ "Gate AJ: wizard teacher-shard distillation gate failed" E_NUMERIC
  fi
}

gate_AK() {
  gate_begin AK local
  local log="${GATE_TMP}/ak.log"
  reset_test_scratch
  if make -j"$NPROC" test_riem_adam_matrices >"$log" 2>&1 && ./test_riem_adam_matrices >>"$log" 2>&1; then
    local bn2
    bn2=$(sed -n 's/.*\[metric\] riem_adam_matrices max_bn2=\([0-9.]*\).*/\1/p' "$log" | tail -n 1)
    if [ -z "$bn2" ] || ! awk -v b="$bn2" 'BEGIN { exit !(b < 0.95) }'; then
      tail -n 20 "$log" >&2 || true
      gate_fail AK "Gate AK: riem_adam_matrices max_bn2=${bn2:-missing} not < 0.95" E_NUMERIC
      return
    fi
    gate_pass "Gate AK: Riemannian AdamW ball matrices containment/parity/roundtrip passed (max_bn2=${bn2})" AK
  else
    tail -n 40 "$log" >&2 || true
    gate_fail AK "Gate AK: riem_adam_matrices regression failed" E_NUMERIC
  fi
}

gate_AS() {
  gate_begin AS local
  local dir="${GATE_TMP}/as"
  local report="${dir}/plumber.json"
  local log="${dir}/plumber.log"
  mkdir -p "$dir"
  if ! python3 scripts/wubu_plumber_check.py --json >"$report" 2>"$log"; then
    tail -n 60 "$report" "$log" >&2 2>/dev/null || true
    gate_fail AS "Gate AS: plumber check reports unwired modules or dead CLI flags" E_PLUMBER
    return
  fi
  local ok=1
  if ! (
    flock 8
    make -j"$NPROC" test_plumber_e2e
  ) 8>"$TEST_GATE_LOCK" >>"$log" 2>&1; then
    ok=0
  elif ! ./test_plumber_e2e >>"$log" 2>&1; then
    ok=0
  fi
  if [ "$ok" -eq 1 ] && python3 - "$report" <<'PYAS'
import json, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("ok") is True
assert not doc.get("unwired_modules")
assert not doc.get("cli_flags_problems")
PYAS
  then
    local detail
    detail="$(python3 - "$report" <<'PYAS2'
import json, sys
d = json.load(open(sys.argv[1]))
print("wired=%d/%d cli_flags_problems=%d"
      % (d["modules_wired"], d["modules_total"], len(d["cli_flags_problems"])))
PYAS2
)"
    gate_pass "Gate AS: full-system plumber check + unified e2e pipeline passed ($detail)" AS
  else
    tail -n 80 "$log" "$report" >&2 2>/dev/null || true
    gate_fail AS "Gate AS: unified plumber e2e pipeline failed" E_PLUMBER
  fi
}


gate_BM() {
  gate_wubuos_run BM wubu_os_config_integrity wubu_os_config_integrity_gate.py \
    wubu.os_config_integrity_gate_result/1 "Gate BM: wubuos session-start config/memory integrity passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BN() {
  gate_wubuos_run BN wubu_os_sender_auth wubu_os_sender_auth_gate.py \
    wubu.os_sender_auth_gate_result/1 "Gate BN: wubuos inter-agent sender authentication passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BO() {
  gate_wubuos_run BO wubu_os_effect_txn wubu_os_effect_txn_gate.py \
    wubu.os_effect_txn_gate_result "Gate BO: wubuos effect transactions passed"
}

gate_BP() {
  gate_wubuos_run BP wubu_os_principal wubu_os_principal_gate.py \
    wubu.os_principal_gate_result/1 "Gate BP: wubuos principal attribution passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BQ() {
  gate_wubuos_run BQ wubu_os_driver_desc wubu_os_driver_desc_gate.py \
    wubu.os_driver_desc_gate_result/1 "Gate BQ: wubuos driver description admission passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BR() {
  gate_wubuos_run BR wubu_os_schema_contract wubu_os_schema_contract_gate.py \
    wubu.os_schema_contract_gate_result "Gate BR: wubuos tool-schema contract passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BS() {
  gate_wubuos_run BS wubu_os_audit_log wubu_os_audit_log_gate.py \
    wubu.os_audit_log_gate_result/1 "Gate BS: wubuos independent audit log passed"
}

gate_BT() {
  gate_wubuos_run BT wubu_os_secret_isolation wubu_os_secret_isolation_gate.py \
    wubu.os_secret_isolation_gate_result/1 "Gate BT: wubuos secret isolation passed"
}

gate_BU() {
  gate_wubuos_run BU wubu_os_approval_bind wubu_os_approval_bind_gate.py \
    wubu.os_approval_bind_gate_result/1 "Gate BU: wubuos approval binding passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BV() {
  gate_wubuos_run BV wubu_os_resource_quota wubu_os_resource_quota_gate.py \
    wubu.os_resource_quota_gate_result/1 "Gate BV: wubuos resource quota passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BW() {
  gate_wubuos_run BW wubu_os_path_revalidate wubu_os_path_revalidate_gate.py \
    wubu.os_path_revalidate_gate_result "Gate BW: wubuos use-time path revalidation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BX() {
  gate_wubuos_run BX wubu_os_namespace wubu_os_namespace_gate.py \
    wubu.os_namespace_gate_result/1 "Gate BX: wubuos per-principal namespace passed"
}

gate_BY() {
  gate_wubuos_run BY wubu_os_env_sanitize wubu_os_env_sanitize_gate.py \
    wubu.os_env_sanitize_gate_result/1 "Gate BY: wubuos child environment sanitization passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BZ() {
  gate_wubuos_run BZ wubu_os_resolved_egress wubu_os_resolved_egress_gate.py \
    wubu.os_resolved_egress_gate_result/1 "Gate BZ: wubuos resolved-egress policy passed"
}

gate_CA() {
  gate_wubuos_run CA wubu_os_fd_inherit wubu_os_fd_inherit_gate.py \
    wubu.os_fd_inherit_gate_result/1 "Gate CA: wubuos descriptor inheritance control passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CB() {
  gate_wubuos_run CB wubu_os_temp_create wubu_os_temp_create_gate.py \
    wubu.os_temp_create_gate_result/1 "Gate CB: wubuos exclusive temp-file creation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CC() {
  gate_wubuos_run CC wubu_os_create_mode wubu_os_create_mode_gate.py \
    wubu.os_create_mode_gate_result/1 "Gate CC: wubuos file-creation mode ceiling passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CD() {
  gate_wubuos_run CD wubu_os_hardlink wubu_os_hardlink_gate.py \
    wubu.os_hardlink_gate_result/1 "Gate CD: wubuos hardlink mediation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CE() {
  gate_wubuos_run CE wubu_os_core_dump wubu_os_core_dump_gate.py \
    wubu.os_core_dump_gate_result/1 "Gate CE: wubuos core-dump suppression passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CF() {
  gate_wubuos_run CF wubu_os_symlink wubu_os_symlink_gate.py \
    wubu.os_symlink_gate_result/1 "Gate CF: wubuos symlink confinement passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CG() {
  gate_wubuos_run CG wubu_os_rename wubu_os_rename_gate.py \
    wubu.os_rename_gate_result/1 "Gate CG: wubuos rename mediation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CH() {
  gate_wubuos_run CH wubu_os_unlink wubu_os_unlink_gate.py \
    wubu.os_unlink_gate_result/1 "Gate CH: wubuos unlink mediation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CI() {
  gate_wubuos_run CI wubu_os_mkdir wubu_os_mkdir_gate.py \
    wubu.os_mkdir_gate_result/1 "Gate CI: wubuos mkdir view confinement passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CJ() {
  gate_wubuos_run CJ wubu_os_truncate wubu_os_truncate_gate.py \
    wubu.os_truncate_gate_result/1 "Gate CJ: wubuos truncate mediation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CK() {
  gate_wubuos_run CK wubu_os_chmod wubu_os_chmod_gate.py \
    wubu.os_chmod_gate_result/1 "Gate CK: wubuos chmod mediation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CL() {
  gate_wubuos_run CL wubu_os_rmdir wubu_os_rmdir_gate.py \
    wubu.os_rmdir_gate_result/1 "Gate CL: wubuos rmdir mediation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CM() {
  gate_wubuos_run CM wubu_os_cwd wubu_os_cwd_gate.py \
    wubu.os_cwd_gate_result/1 "Gate CM: wubuos working-directory confinement passed"
}

gate_CN() {
  gate_begin CN local
  local log="${GATE_TMP}/cn.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if make -j"$NPROC" test_wubu_pretrain >"$log" 2>&1 && ./test_wubu_pretrain >>"$log" 2>&1; then
    gate_pass "Gate CN: Poincare geometric calibration, strict recurrence FD and compute-matched convergence passed" CN
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CN "Gate CN: Poincare geometric calibration gate failed" E_POINCARE
  fi
}

gate_CO() {
  gate_begin CO local
  local log="${GATE_TMP}/co.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  local ok=1
  local venv_aetherhub="${WUBU_GPU_VENV:-/workspace/.venvs/wubu-gpu}/bin/aetherhub"
  make -j"$NPROC" wubu_gpu >"$log" 2>&1 || ok=0
  if [ "$ok" -eq 1 ]; then make -j"$NPROC" wubu_fast >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then python3 scripts/wubu_aether_sync_gate.py --self-test >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then python3 scripts/wubu_dory_ripper.py --offline-self-test >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then python3 tests/test_wubu_dory_ripper.py >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then
    if [ -x "$venv_aetherhub" ]; then
      python3 tests/test_wubu_gpu_orchestrator.py >>"$log" 2>&1 || ok=0
    else
      echo "no live AetherHub CLI at $venv_aetherhub; running hermetic orchestrator subset only" >>"$log"
      python3 -m unittest -v \
        tests.test_wubu_gpu_orchestrator.ProviderRegistryTests \
        tests.test_wubu_gpu_orchestrator.BundleTests \
        tests.test_wubu_gpu_orchestrator.CheckpointBridgeTests \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_plan_end_to_end \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_launch_dry_run_end_to_end \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_launch_live_refused_without_validation \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_launch_zero_spend_circuit_breaker \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_sync_end_to_end_and_show_handoff \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_failover_end_to_end \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_release_dry_run \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_bundle_subcommand \
        tests.test_wubu_gpu_orchestrator.OrchestratorEndToEndTests.test_status_end_to_end \
        >>"$log" 2>&1 || ok=0
    fi
  fi
  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate CO: GPU backend CPU-fallback build + AetherHub self-test + Dory ripper offline self-test + orchestrator contract passed" CO
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CO "Gate CO: GPU and Dory readiness gate failed" E_GPU
  fi
}

gate_CP() {
  gate_begin CP local
  local log="${GATE_TMP}/cp.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if make -j"$NPROC" test_rl_curriculum >"$log" 2>&1 && ./test_rl_curriculum >>"$log" 2>&1 && python3 tests/test_rl_curriculum.py >>"$log" 2>&1; then
    gate_pass "Gate CP: procedural D10-D12 curriculum and live hyper-RL gain contract passed" CP
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CP "Gate CP: D10-D12 curriculum gate failed" E_CURRICULUM
  fi
}

gate_CQ() {
  gate_begin CQ local
  local log="${GATE_TMP}/cq.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if make -j"$NPROC" test_kv_recall >"$log" 2>&1 && ./test_kv_recall >>"$log" 2>&1; then
    gate_pass "Gate CQ: long-context hyperbolic YaRN/NTK scaling and salience-preserving paged-KV NIAH retrieval contract passed" CQ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CQ "Gate CQ: long-context NIAH retrieval gate failed" E_LONGCTX
  fi
}

gate_CR() {
  gate_begin CR local
  local log="${GATE_TMP}/cr.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if make -j"$NPROC" test_wizard_self_teacher >"$log" 2>&1 && ./test_wizard_self_teacher >>"$log" 2>&1; then
    gate_pass "Gate CR: wizard privileged self-teacher with outcome-calibrated distillation passed" CR
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CR "Gate CR: wizard privileged self-teacher gate failed" E_SELF_TEACHER
  fi
}

gate_CS() {
  gate_begin CS local
  local log="${GATE_TMP}/cs.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if make -j"$NPROC" test_wizard_trace_ingest >"$log" 2>&1 && ./test_wizard_trace_ingest >>"$log" 2>&1; then
    gate_pass "Gate CS: verified wizard-trace ingestion into training corpus passed" CS
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CS "Gate CS: wizard trace ingest gate failed" E_TRACE_INGEST
  fi
}

gate_CT() {
  gate_begin CT local
  local log="${GATE_TMP}/ct.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  local ok=1
  make -j"$NPROC" wubu_fast >>"$log" 2>&1 || ok=0
  if [ "$ok" -eq 1 ]; then python3 tests/test_wubu_dory_ripper.py >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then python3 tests/test_rl_curriculum.py >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then make -j"$NPROC" test_kv_recall >>"$log" 2>&1 && ./test_kv_recall >>"$log" 2>&1 || ok=0; fi
  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate CT: red-team regression tests for finished lanes 2/3/4 passed" CT
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CT "Gate CT: red-team regression gate failed" E_REDTEAM
  fi
}

gate_CU() {
  gate_begin CU local
  local log="${GATE_TMP}/cu.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if make -j"$NPROC" test_frontier_gauntlet >"$log" 2>&1 && ./test_frontier_gauntlet >>"$log" 2>&1 && python3 tests/test_frontier_gauntlet_contract.py >>"$log" 2>&1; then
    gate_pass "Gate CU: frontier gauntlet offline baseline contract passed" CU
  else
    tail -n 40 "$log" >&2 || true
    gate_fail CU "Gate CU: frontier gauntlet baseline gate failed" E_FRONTIER
  fi
}

gate_CV() {
  gate_wubuos_run CV wubu_os_umask wubu_os_umask_gate.py \
    wubu.os_umask_gate_result/1 "Gate CV: wubuos creation-mode umask ceiling passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_CW() {
  gate_wubuos_run CW wubu_os_exec_allow wubu_os_exec_allow_gate.py \
    wubu.os_exec_allow_gate_result/1 "Gate CW: wubuos executable launch confinement passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT" --min-contract-pct 100.0 \
    --max-outside-accepts 0 --max-symlink-escapes 0 --max-traversal-escapes 0 \
    --max-not-allowlisted-accepts 0 --max-non-exec-accepts 0 \
    --max-interpreter-accepts 0 --max-trace-diffs 0 --min-escape-attempts 1 \
    --min-spawned 1 --min-opened-fds 1
}

gate_CX() {
  gate_wubuos_run CX wubu_os_shell wubu_os_shell_gate.py \
    "wubu.os_shell_gate_result/1" "Gate CX: wubuos shell session confinement passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT" --min-contract-cases 21 \
    --min-escape-attempts 8 --min-exec-denied 1 \
    --min-taint-denied 1 --min-taint-reviewed 1 \
    --min-approval-denied 1 --min-approval-allowed 1
}

gate_CY() {
  gate_wubuos_run CY wubu_os_seccomp wubu_os_seccomp_gate.py \
    wubu.os_seccomp_gate_result "Gate CY: wubuos seccomp-BPF syscall boundary passed" \
    --min-contract-cases 20 --denied-max 0 --min-filters 1
}

gate_CZ() {
  gate_wubuos_run CZ wubu_os_proc_group wubu_os_proc_group_gate.py \
    wubu.os_proc_group_gate_result/1 \
    "Gate CZ: wubuos process-group signal confinement passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT" --min-contract-cases 12
}

gate_DA() {
  gate_wubuos_run DA wubu_os_landlock wubu_os_landlock_gate.py \
    wubu.os_landlock_gate_result/1 \
    "Gate DA: wubuos Landlock filesystem path boundary passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT" --min-contract-cases 15 \
    --max-escape-reads 0 --max-escape-writes 0
}

gate_DB() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin DB local
  local log="${GATE_TMP}/beat_chance.log"
  if python3 tests/test_eval_scorecard_beat_chance.py >"$log" 2>&1; then
    gate_pass "Gate DB: scorecard beat-chance construction and stream supervision passed" DB
  else
    tail -n 20 "$log" >&2
    gate_fail DB "Gate DB: scorecard beat-chance gate failed" E_SCORECARD
  fi
}

gate_DC() {
  gate_begin DC local
  local dir="${GATE_TMP}/dc"
  local log="${dir}/gpu_cluster_tick_chaos.log"
  local rc=0
  mkdir -p "$dir"
  {
    python3 tests/test_gpu_cluster_tick_chaos.py
    python3 tests/test_gpu_cluster_wire_fixes.py
    python3 tests/test_gpu_resilience.py
    make -j"$NPROC" eval-sync-cluster
  } >"$log" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then
    gate_pass "Gate DC: GPU cluster tick reconcile, fenced node coordinator, and chaos test passed (no duplicate sessions or merges; bounded lost steps)" DC
  else
    tail -n 40 "$log" >&2
    gate_fail DC "Gate DC: GPU cluster tick/liveness chaos test failed" E_DC_CLUSTER_TICK
  fi
}

gate_EB() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin EB local
  local log="${GATE_TMP}/longctx_train.log"
  local fixture="${GATE_TMP}/longctx_baseline_report.json"
  local out="${GATE_TMP}/longctx_baseline_gate.json"
  reset_test_scratch
  # Drive scripts/wubu_niah_gate.py as a CLI (main/--report/--out) so the gate
  # is not dead code outside the python import in tests/test_longctx_train.py:
  # the measured baseline (5/16, CONFIRMED_WEAKNESS) must be rejected non-zero.
  printf '%s\n' '{"checkpoint_niah_ruler": {"correct": 5, "n_queries": 16, "p_value": 0.36981382, "status": "CONFIRMED_WEAKNESS"}}' > "$fixture"
  local rc=0
  python3 tests/test_longctx_train.py >"$log" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then
    if python3 scripts/wubu_niah_gate.py --report "$fixture" --out "$out" >>"$log" 2>&1; then
      rc=91
      echo "Gate EB: niah gate CLI accepted the measured chance-level baseline" >>"$log"
    elif [ ! -s "$out" ]; then
      rc=92
      echo "Gate EB: niah gate CLI wrote no verdict report" >>"$log"
    fi
  fi
  if [ "$rc" -eq 0 ]; then
    gate_pass "Gate EB: synthetic NIAH retrieval training + strict numeric gate passed" EB
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EB "Gate EB: synthetic NIAH retrieval training gate failed" E_LONGCTX_NIAH
  fi
}

gate_EC() {
  gate_begin EC local
  local dir="${GATE_TMP}/db"
  local log="${dir}/gpu_cluster_providers.log"
  local rc=0
  mkdir -p "$dir"
  python3 tests/test_gpu_cluster_providers.py >"$log" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then
    gate_pass "Gate EC: US free GPU provider registry schema, status consistency, official sources, and doc mirror verified" EC
  else
    tail -n 40 "$log" >&2
    gate_fail EC "Gate EC: US free GPU provider registry validator failed" E_DB_PROVIDERS
  fi
}

gate_ED() {
  gate_begin ED local
  local log="${GATE_TMP}/db.log"
  if python3 tests/test_arm4_matched_budget.py >"$log" 2>&1; then
    gate_pass "Gate ED: Arm-4 token/compute budget matching and Wilson CI gate passed" ED
  else
    cat "$log" >&2
    gate_fail ED "Gate ED: Arm-4 matched-budget gate failed" E_ARM4_MATCH
  fi
}

gate_DD() {
  gate_wubuos_run DD wubu_os_fs_journal wubu_os_fs_journal_gate.py \
    wubu.os_fs_journal_gate_result/1 \
    "Gate DD: wubuos crash-recovery journal path validation passed"
}

gate_DQ() {
  gate_begin DQ local
  local log="${GATE_TMP}/dq.log"
  reset_test_scratch
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  if python3 tests/test_wubu_gpu_remote_executor.py >"$log" 2>&1; then
    gate_pass "Gate DQ: real AetherHub notebook-gateway remote executor lifecycle, fail-closed launch and zero-spend budget contract passed" DQ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail DQ "Gate DQ: GPU remote executor gate failed" E_GPU_REMOTE_EXEC
  fi
}

gate_DE() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin DE local
  local dir="${GATE_TMP}/ball_linsep_router"
  mkdir -p "$dir"
  local log="${dir}/ball_linsep.log"
  if ! make -j"$NPROC" test_ball_linsep >"$dir/build.log" 2>&1; then
    tail -n 20 "$dir/build.log" >&2
    gate_fail DE "Gate DE: test_ball_linsep build failed" E_BUILD
    return
  fi
  if ! ./test_ball_linsep >"$log" 2>&1; then
    tail -n 30 "$log" >&2
    gate_fail DE "Gate DE: test_ball_linsep failed" E_TEST
    return
  fi
  if python3 - "$log" <<'PYDB'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
if "FAIL" in txt:
    print("Gate DE: FAIL lines present", file=sys.stderr)
    sys.exit(1)
m = dict(re.findall(r"^METRIC\s+([a-z0-9_]+)=([^\s]+)", txt, re.M))
need = ["linsep_hermetic_router_class_acc", "linsep_hermetic_distinct_pred_classes",
        "linsep_hermetic_router_full_ns_per_tok",
        "linsep_hermetic_router_classify_ns_per_tok",
        "linsep_hermetic_seed_bytes"]
for k in need:
    if k not in m:
        print("Gate DE: missing metric " + k, file=sys.stderr)
        sys.exit(1)
acc = float(m["linsep_hermetic_router_class_acc"])
distinct = int(float(m["linsep_hermetic_distinct_pred_classes"]))
full_ns = float(m["linsep_hermetic_router_full_ns_per_tok"])
cls_ns = float(m["linsep_hermetic_router_classify_ns_per_tok"])
seed_bytes = int(float(m["linsep_hermetic_seed_bytes"]))
if distinct < 2:
    print(f"Gate DE: scorer collapsed to {distinct} class(es)", file=sys.stderr)
    sys.exit(1)
if acc < 0.20:
    print(f"Gate DE: scorer below collapse floor {acc:.4f}", file=sys.stderr)
    sys.exit(1)
if full_ns + 1e-6 < cls_ns:
    print(f"Gate DE: full router latency {full_ns:.1f} < classify-only {cls_ns:.1f}", file=sys.stderr)
    sys.exit(1)
if seed_bytes <= 0:
    print("Gate DE: seed pack failed", file=sys.stderr)
    sys.exit(1)
print(f"Gate DE: hermetic scorer acc={acc:.4f} distinct={distinct} "
      f"full_ns={full_ns:.1f} classify_ns={cls_ns:.1f} seed_bytes={seed_bytes}")
PYDB
  then
    gate_pass "Gate DE: hermetic Poincare shell-router collapse/latency/seed guards passed" DE
  else
    gate_fail DE "Gate DE: hermetic Poincare shell-router numeric guards failed" E_NUMERIC
  fi
}

gate_FA() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin FA local
  local dir="${GATE_TMP}/fa"
  mkdir -p "$dir"
  local log="${dir}/nest_merge.log"
  local out="${dir}/nest_merge.json"
  reset_test_scratch
  if ! make -j"$NPROC" test_wubu_nest_merge >"$log" 2>&1; then
    tail -n 20 "$log" >&2
    gate_fail FA "Gate FA: test_wubu_nest_merge build failed" E_BUILD
    return
  fi
  local rc=0
  ./test_wubu_nest_merge >"$log" 2>&1 || rc=$?
  local ok=0
  python3 - "$log" "$out" <<'PYFA' || ok=1
import json, re, sys
log = open(sys.argv[1]).read()
def f(name):
    m = re.search(name + r"=([0-9.eE+-]+)", log)
    return float(m.group(1)) if m else float("nan")
def i(name):
    m = re.search(name + r"=(\d+)", log)
    return int(m.group(1)) if m else -1
bn2 = f("isometry_bn2_err")
conf = f("isometry_conf_err")
dist = f("isometry_dist_err")
scale = f("isometry_scale_err")
grad = f("gradient_max_abs_err")
pres = i("function_preserved")
new_shells = i("new_shells")
layers = re.search(r"layers=(\d+)", log)
layers_after = int(layers.group(1)) if layers else -1
doc = {
    "schema": "wubu.nest_merge.gate/1",
    "passed": bool(
        bn2 < 1e-9 and conf < 1e-9 and dist < 1e-9 and scale < 1e-9
        and grad < 1e-5 and pres == 1 and new_shells >= 1 and layers_after > 0
    ),
    "isometry_bn2_err": bn2,
    "isometry_conf_err": conf,
    "isometry_dist_err": dist,
    "isometry_scale_err": scale,
    "gradient_max_abs_err": grad,
    "function_preserved": pres,
    "new_shells": new_shells,
    "layers_after": layers_after,
}
json.dump(doc, open(sys.argv[2], "w"), indent=2)
print("[Gate FA] " + json.dumps(doc))
if not doc["passed"]:
    sys.exit(1)
PYFA
  if [ "$rc" -eq 0 ] && [ "$ok" -eq 0 ] && [ -s "$out" ]; then
    gate_pass "Gate FA: WuBu nesting transition isometry, gradient check, function-preserving insert and tiny merge passed" FA
  else
    tail -n 40 "$log" >&2
    gate_fail FA "Gate FA: universal nest merge numeric gate failed" E_NEST_MERGE
  fi
}

# Gate FM: deterministic shell merge order (average-linkage tree + Dasgupta
# cost).  Asserts n-1 internal nodes, tight pairs merge first, root on-ball,
# non-negative cost and good tree cheaper than bad tree.
gate_FM() {
  gate_begin FM local
  local dir="${GATE_TMP}/fm"
  mkdir -p "$dir"
  local log="${dir}/shell_merge.log"
  reset_test_scratch
  if ! make -j"$NPROC" test_wubu_shell_merge >"$log" 2>&1; then
    tail -n 20 "$log" >&2
    gate_fail FM "Gate FM: test_wubu_shell_merge build failed" E_BUILD
    return
  fi
  local rc=0
  ./test_wubu_shell_merge >>"$log" 2>&1 || rc=$?
  local ok=0
  python3 - "$log" "$rc" <<'PYFM' || ok=1
import json, sys
log = open(sys.argv[1]).read()
rc = int(sys.argv[2])
def f(name):
    for line in log.splitlines():
        for tok in line.split():
            if tok.startswith(name + "="):
                try:
                    return float(tok.split("=", 1)[1])
                except ValueError:
                    return float("nan")
    return float("nan")
n_internal = f("n_internal")
cost = f("cost")
good = f("cost_good")
bad = f("cost_bad")
bn2 = f("root_bn2")
passed = bool(
    rc == 0 and n_internal == 3.0 and cost >= 0.0 and good < bad and bn2 < 1.0
    and "Results: PASS" in log
)
doc = {
    "schema": "wubu.shell_merge.gate/1",
    "passed": passed,
    "n_internal": n_internal,
    "dasgupta_cost": cost,
    "cost_good": good,
    "cost_bad": bad,
    "root_bn2": bn2,
}
print("[Gate FM] " + json.dumps(doc))
sys.exit(0 if passed else 1)
PYFM
  if [ "$rc" -eq 0 ] && [ "$ok" -eq 0 ]; then
    gate_pass "Gate FM: shell merge tree invariants (n-1 internal, pairs first, root on-ball) and Dasgupta cost passed" FM
  else
    tail -n 40 "$log" >&2
    gate_fail FM "Gate FM: shell merge order regression failed" E_SHELL_MERGE
  fi
}

gate_FB() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin FB local
  local dir="${GATE_TMP}/fb"
  mkdir -p "$dir"
  local log="${dir}/universal_merge.log"
  local out="${dir}/universal_merge.json"
  reset_test_scratch
  if ! make -j"$NPROC" wubu_fast wubu_aether_outer >"$log" 2>&1; then
    tail -n 20 "$log" >&2
    gate_fail FB "Gate FB: wubu_fast / wubu_aether_outer build failed" E_BUILD
    return
  fi
  local rc=0
  python3 tools/gpu_cluster/tests/test_universal_merge.py >>"$log" 2>&1 || rc=$?
  python3 tools/gpu_cluster/tests/test_peer_sync.py >>"$log" 2>&1 || rc=$?
  python3 tests/test_peer_checkpoint_key.py >>"$log" 2>&1 || rc=$?
  local ok=0
  python3 - "$log" "$out" <<'PYFB' || ok=1
import json, re, sys
txt = open(sys.argv[1]).read()
counts = [int(m.group(1)) for m in re.finditer(r"^\s*(\d+) passed, (\d+) failed\s*$", txt, re.M)]
fails = [int(m.group(2)) for m in re.finditer(r"^\s*(\d+) passed, (\d+) failed\s*$", txt, re.M)]
doc = {
    "schema": "wubu.universal_merge.gate/1",
    "passed": len(counts) == 2 and all(c > 0 for c in counts) and not any(fails),
    "universal_merge_passed": counts[0] if len(counts) > 0 else 0,
    "peer_sync_passed": counts[1] if len(counts) > 1 else 0,
    "failed": sum(fails),
}
json.dump(doc, open(sys.argv[2], "w"), indent=2)
print("[Gate FB] " + json.dumps(doc))
if not doc["passed"]:
    sys.exit(1)
PYFB
  if [ "$rc" -eq 0 ] && [ "$ok" -eq 0 ] && [ -s "$out" ]; then
    gate_pass "Gate FB: universal merge resample API and peer-sync adoption tests passed" FB
  else
    tail -n 40 "$log" >&2
    gate_fail FB "Gate FB: universal merge / peer-sync regression gate failed" E_UNIVERSAL_MERGE
  fi
}

# Gate FC: G7 long-output incremental decode regression (config-gated
# repetition/drift guards, bounded output ring, flat per-token state and the
# structural 262,144-token real decode loop). Fast, tiny configs only.
gate_FC() {
  gate_begin FC local
  local log="${GATE_TMP}/fc.log"
  reset_test_scratch
  if [ ! -x ./wubu_fast ]; then
    if ! make -j"$NPROC" wubu-fast >"$log" 2>&1; then
      tail -n 20 "$log" >&2
      gate_fail FC "Gate FC: wubu-fast build failed for long-output gate" E_BUILD
      return
    fi
  fi
  if python3 -m unittest tests.test_long_output >>"$log" 2>&1; then
    gate_pass "Gate FC: G7 long-output incremental decode (bounded ring, guards off parity, structural 256K) passed" FC
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FC "Gate FC: G7 long-output regression failed" E_LONG_OUTPUT
  fi
}

# Gate FD: HELM-MiCE mixture-of-curvature experts regression. Analytic
# forward/backward gradient parity against central finite differences for both
# the Poincare arm and the Euclidean-MoE control, dropless top-k invariants and
# the [0.5/E, 2.0/E] uniform load band under the auxiliary-loss-free bias.
gate_FD() {
  gate_begin FD local
  local log="${GATE_TMP}/fd.log"
  reset_test_scratch
  if ! ensure_fast_build; then
    gate_fail FD "Gate FD: wubu-fast build failed for curv_moe gate" E_BUILD
    return
  fi
  if make -j"$NPROC" test_curv_moe >"$log" 2>&1 && ./test_curv_moe >>"$log" 2>&1 \
     && python3 tests/test_curv_moe_resume.py >>"$log" 2>&1; then
    gate_pass "Gate FD: curv_moe gradient parity, dropless routing, load balance and curv_moe_hidden resume paths passed" FD
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FD "Gate FD: curv_moe regression failed" E_CURV_MOE
  fi
}

gate_FJ() {
  gate_begin FJ local
  local log="${GATE_TMP}/fj.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_ssm >"$log" 2>&1 \
     && taskset -c 0 ./test_ball_ssm >>"$log" 2>&1 \
     && python3 scripts/wubu_nested_ball_ab.py --self-test >>"$log" 2>&1 \
     && grep -q "^RESULT pass=.* fail=0 " "$log" \
     && grep -q "^METRIC nested_k1_ref_max_abs=" "$log" \
     && grep -q "^METRIC nested_tangent_scale_mutation_err=" "$log"; then
    gate_pass "Gate FJ: nested multi-ball K=1 independent reference, golden-invariant mutation rejection, tangent-scale FD sensitivity and matched-token A/B gate passed" FJ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FJ "Gate FJ: nested multi-ball SSM regression failed" E_NESTED_BALL
  fi
}

gate_FK() {
  gate_begin FK local
  local log="${GATE_TMP}/fk.log"
  reset_test_scratch
  if make -j"$NPROC" test_all_designs_compose >"$log" 2>&1 \
     && ./test_all_designs_compose >>"$log" 2>&1 \
     && grep -q "^\[all_designs_compose\] pass=.* fail=0" "$log" \
     && python3 - >>"$log" 2>&1 <<'PYDOC'
import pathlib, re, sys
doc = pathlib.Path("docs/ALL_DESIGNS_ON.md").read_text()
# Only an assertion that the Huginn/looped schedule runs on CUDA is an
# overclaim; mentioning the CUDA layer loop in a limitation sentence is not.
overclaims = [
    "including CUDA, with Huginn",
    re.compile(r"wubu_step_token`?,?\s*CUDA layer loop"),
    re.compile(r"run in every slot schedule[^.]{0,120}CUDA", re.S),
]
if any((p.search(doc) if hasattr(p, "search") else p in doc) for p in overclaims):
    print("doc overclaims CUDA composition with Huginn / looped schedule")
    sys.exit(1)
if "CPU-only" not in doc:
    print("doc must state the combined all-on default is CPU-only on CUDA")
    sys.exit(1)
for needle in ("fails closed", "huginn", "n_loops"):
    if needle not in doc.lower():
        print("doc must state the CUDA trainer fails closed for huginn != 0 and n_loops > 1")
        sys.exit(1)
PYDOC
  then
    gate_pass "Gate FK: layer transport, nest transition, Huginn, MP-2S ownership (AdamW exclusion), strict Hebbian canary, ledger roundtrip, default HyperRL, CPU-only CUDA doc claim and step_token compose in the default path" FK
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FK "Gate FK: all-designs composition regression failed" E_ALL_DESIGNS
  fi
}

gate_EE() {
  gate_begin EE local
  local log="${GATE_TMP}/fj.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_multihop >"$log" 2>&1 && ./test_ball_multihop >>"$log" 2>&1; then
    gate_pass "Gate EE: multi-hop causal propagation, self-dominance, on-ball closure and gradient checks passed" EE
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EE "Gate EE: multi-hop graph attention regression failed" E_MULTIHOP
  fi
}

gate_FL() {
  gate_begin FL local
  local log="${GATE_TMP}/fl.log"
  reset_test_scratch
  if make -j"$NPROC" test_entail_cone >"$log" 2>&1 \
     && taskset -c 0 ./test_entail_cone >>"$log" 2>&1 \
     && grep -q "^RESULT pass=.* fail=0" "$log" \
     && make -j"$NPROC" test_ball_infonce >>"$log" 2>&1 \
     && taskset -c 0 ./test_ball_infonce >>"$log" 2>&1 \
     && grep -q "=== Results: 12 passed, 0 failed ===" "$log" \
     && grep -q "^g2_good_loss_below_scrambled...PASS" "$log" \
     && grep -q "^g3_recall_beats_chance...PASS" "$log" \
     && grep -q "^g7_default_on...PASS" "$log" \
     && grep -q "^g8_live_wiring_and_dx_byte...PASS" "$log" \
     && grep -q "^g10_document_id_translation...PASS" "$log" \
     && grep -q "^g12_cuda_smem_guard...PASS" "$log"; then
    gate_pass "Gate FL: Poincare entailment-cone and ball InfoNCE contrastive invariant regressions passed" FL
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FL "Gate FL: entailment-cone regression failed" E_ENTAIL_CONE
  fi
}

gate_EH() {
  gate_begin EH local
  local log="${GATE_TMP}/eh.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_infonce >"$log" 2>&1 \
     && taskset -c 0 ./test_ball_infonce >>"$log" 2>&1 \
     && grep -Eq "=== Results: ([6-9]|[1-9][0-9]+) passed, 0 failed ===" "$log" \
     && grep -q "^g2_good_loss_below_scrambled...PASS" "$log" \
     && grep -q "^g3_recall_beats_chance...PASS" "$log"; then
    gate_pass "Gate EH: Poincare-ball InfoNCE good<scrambled loss, recall@1 above 1/B chance, finite-difference gradient and document isolation passed" EH
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EH "Gate EH: Poincare-ball InfoNCE contrastive invariant regression failed" E_BALL_INFONCE
  fi
}

gate_EJ() {
  gate_begin EJ local
  local log="${GATE_TMP}/ej.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_attn_agg >"$log" 2>&1 \
     && taskset -c 0 ./test_ball_attn_agg >>"$log" 2>&1 \
     && grep -qE "^test_ball_attn_agg: ([3-9][0-9]|[1-9][0-9][0-9]) passed, 0 failed" "$log"; then
    gate_pass "Gate EJ: ball-attention gyromidpoint aggregation forward/backward FD, step parity, default-on and checkpoint round-trip passed" EJ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EJ "Gate EJ: ball-attention gyromidpoint aggregation regression failed" E_BALL_ATTN_AGG
  fi
}

gate_EO() {
  gate_begin EO local
  local log="${GATE_TMP}/eo.log"
  reset_test_scratch
  if make -j"$NPROC" test_wubu_st_nest >"$log" 2>&1 \
     && ./test_wubu_st_nest >>"$log" 2>&1 \
     && ! grep -q "^FAIL" "$log" \
     && grep -q "\[ST-NEST\] .*checks passed" "$log"; then
    gate_pass "Gate EO: dual-nested spatio-temporal WuBu nest forward/backward FD, matched-parameter control, serialization and G6 metrics" EO
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EO "Gate EO: spatio-temporal WuBu nest regression failed" E_ST_NEST
  fi
}

gate_EF() {
  gate_begin EF local
  local log="${GATE_TMP}/fk.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_flow_matching >"$log" 2>&1 && ./test_ball_flow_matching >>"$log" 2>&1; then
    gate_pass "Gate EF: on-manifold ball flow matching tangent target, Heun on-ball rollout, tangent noise and loss reduction" EF
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EF "Gate EF: ball flow matching regression failed" E_BALL_FLOW_MATCHING
  fi
}

gate_EP() {
  gate_begin EP local
  local log="${GATE_TMP}/gpu_link_gate.log"
  if bash tests/test_gpu_link_gate.sh >"$log" 2>&1 && grep -q "^RESULT pass=.* fail=0$" "$log"; then
    gate_pass "Gate EP: GPU link gate fails closed on zero host symbols, rejects missing/non-T helpers, resolves T TUs with archive flags, standalone self-test, trunk gate refusal (G5)" EP
  else
    tail -n 60 "$log" >&2 || true
    gate_fail EP "Gate EP: GPU link gate regression failed" E_GPU_LINK_GATE
  fi
}

gate_EK() {
  gate_begin EK local
  local log="${GATE_TMP}/eh.log"
  reset_test_scratch
  if make -j"$NPROC" test_geodesic_decode >"$log" 2>&1 && ./test_geodesic_decode >>"$log" 2>&1; then
    gate_pass "Gate EK: shared Poincare geodesic readout layout, clamped-tau and delta->0 gradients, patch decode wiring and FD parity passed" EK
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EK "Gate EK: geodesic decode regression failed" E_GEODESIC_DECODE
  fi
}

gate_EL() {
  gate_begin EL local
  local log="${GATE_TMP}/fm.log"
  reset_test_scratch
  if make -j"$NPROC" test_sdft >"$log" 2>&1 && ./test_sdft >>"$log" 2>&1; then
    gate_pass "Gate EL: on-policy self-distillation reverse-KL descent, iSDFT information budget, ICL probe and SDFT/iSDFT gated fallback passed" EL
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EL "Gate EL: SDFT/iSDFT self-distillation regression failed" E_SDFT
  fi
}

gate_EN() {
  gate_begin EN local
  local log="${GATE_TMP}/eh.log"
  reset_test_scratch
  if make -j"$NPROC" test_tangent_flow >"$log" 2>&1 && ./test_tangent_flow >>"$log" 2>&1; then
    gate_pass "Gate EN: per-level low-rank tangent flow finite-difference parity, init identity and identity-flow matched control passed" EN
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EN "Gate EN: tangent flow regression failed" E_TANGENT_FLOW
  fi
}

gate_FN() {
  gate_begin FN local
  local log="${GATE_TMP}/fn.log"
  reset_test_scratch
  if make -j"$NPROC" test_radial_tower >"$log" 2>&1 \
     && taskset -c 0 ./test_radial_tower >>"$log" 2>&1 \
     && grep -q "^pass=" "$log" \
     && grep -q "^fail=0$" "$log"; then
    gate_pass "Gate FN: power-tower radial positional encoding bounds, monotone rho_k, finite-difference backward (feature and learned control), live-path gradient, zero-projection identity and checkpoint roundtrip passed" FN
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FN "Gate FN: power-tower radial positional encoding regression failed" E_RADIAL_TOWER
  fi
}

gate_FO() {
  gate_begin FO local
  local log="${GATE_TMP}/fo.log"
  reset_test_scratch
  if make -j"$NPROC" test_fmatrix_mix >"$log" 2>&1 \
     && ./test_fmatrix_mix >>"$log" 2>&1 \
     && grep -q "^pass=" "$log" \
     && grep -q "^fail=0$" "$log"; then
    gate_pass "Gate FO: Fibonacci F-matrix butterfly orthogonality/powers, finite-difference forward/backward, live zero-gate identity and checkpoint roundtrip passed" FO
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FO "Gate FO: Fibonacci F-matrix butterfly regression failed" E_FMATRIX_MIX
  fi
}

gate_FP() {
  gate_begin FP local
  local log="${GATE_TMP}/fp.log"
  reset_test_scratch
  if make -j"$NPROC" test_complex_block wubu_fast >"$log" 2>&1 \
     && taskset -c 0 ./test_complex_block >>"$log" 2>&1 \
     && grep -q "complex_block gate: .* 0 failed" "$log"; then
    gate_pass "Gate FP: fused 2x2 complex block GEMM independent-4x4 parity, backward FD, live query residual wiring, control-off config, legacy checkpoint and CLI flags passed" FP
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FP "Gate FP: complex block GEMM regression failed" E_COMPLEX_BLOCK
  fi
}

gate_FQ() {
  gate_begin FQ local
  local log="${GATE_TMP}/fq.log"
  reset_test_scratch
  if make -j"$NPROC" test_linear_attn >"$log" 2>&1 \
     && ./test_linear_attn >>"$log" 2>&1 \
     && grep -q "0 failed" "$log"; then
    gate_pass "Gate FQ: causal ELU+1 linear attention parity, causality, analytic backward FD, layer FD, recurrent step and W<=16 ball-attention contract passed" FQ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FQ "Gate FQ: causal ELU+1 linear attention regression failed" E_LINEAR_ATTN
  fi
}

gate_EQ() {
  gate_begin EQ local
  local log="${GATE_TMP}/fn.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_memory >"$log" 2>&1 && ./test_ball_memory >>"$log" 2>&1; then
    gate_pass "Gate EQ: Poincare ball memory index tree/kmeans/kNN ordering and factual recall eval passed" EQ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EQ "Gate EQ: ball memory index regression failed" E_BALL_MEMORY
  fi
}

# ---- Scheduler ---------------------------------------------------------------
# The four gates below execute C test binaries that share a single serialized
# TEST_GATE_LOCK. Chain them explicitly so each gate's elapsed time measures
# its own work instead of waiting on another gate's lock hold.

gate_AL() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AL local
  local dir="${GATE_TMP}/al"
  local log="${dir}/anti_larp.log"
  local out="${dir}/anti_larp_gate.json"
  mkdir -p "$dir"
  reset_test_scratch
  # Build every production entrypoint the wiring audit walks (wubu, wubu_pretrain,
  # wubuos, wizard) so reachability never depends on artifacts from parallel gates.
  if ! make -j"$NPROC" test_anti_larp wubu_fast wubu_pretrain_fast wubuos_fast wubu_wizard_train >"$log" 2>&1; then
    tail -n 20 "$log" >&2
    gate_fail AL "Gate AL: test_anti_larp / wubu_fast build failed" E_BUILD
    return
  fi
  python3 scripts/wubu_anti_larp_gate.py \
    --binary ./test_anti_larp \
    --wubu-bin ./wubu_fast \
    --root "$ROOT_DIR" \
    --work-dir "${dir}/work" \
    --seed "$CFG_GATE_AL_SEED" \
    --hyper-steps "$CFG_GATE_AL_HYPER_STEPS" \
    --hyper-group "$CFG_GATE_AL_HYPER_GROUP" \
    --kv-lengths "$CFG_GATE_AL_KV_LENGTHS" \
    --min-kv-recall "$CFG_GATE_AL_MIN_KV_RECALL" \
    --min-kv-lengths "$CFG_GATE_AL_MIN_KV_LENGTHS" \
    --spec-prompts "$CFG_GATE_AL_SPEC_PROMPTS" \
    --train-steps "$CFG_GATE_AL_TRAIN_STEPS" \
    --ablation-steps "$CFG_GATE_AL_ABLATION_STEPS" \
    --bitball-max-bpc-delta "$CFG_GATE_AL_BITBALL_MAX_BPC_DELTA" \
    --baseline-tokens "$CFG_GATE_AL_BASELINE_TOKENS" \
    --baseline-workers "$CFG_GATE_AL_BASELINE_WORKERS" \
    --json-out "$out" >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" <<'PYAL'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("schema") == "wubu.anti_larp_gate_result/1"
assert d.get("passed") is True
assert d.get("checks") and len(d["checks"]) >= 20
names = {c.get("name") for c in d["checks"] if c.get("passed")}
for required in ("holdout_disjoint", "gpu_real_step", "kv_paired_recall",
                 "spec_exact_match", "fastpath_parity", "wiring_audit",
                 "baseline_parity", "bitball_bpc_delta",
                 "ablation_compute_matched", "docket_d10_d12_locked",
                 "d10_d12_synthetic_cannot_flip", "external_adapter"):
    assert required in names, "missing passing check: " + required
PYAL
  then
    gate_pass "Gate AL: anti-LARP adversary gate passed (held-out hyper-RL, GPU real step + wiring audit, KV bytes/token+recall, speculative==greedy, tuned baselines, BitBall BPC delta, compute-matched Euclidean/Poincare ablation, D10-D12 honesty lock, external harness adapter)" AL
  else
    tail -n 40 "$log" >&2
    [ -f "$out" ] && tail -n 40 "$out" >&2 2>/dev/null || true
    gate_fail AL "Gate AL: anti-LARP adversary gate failed" E_ANTI_LARP
  fi
}

gate_Z() {
  gate_begin Z local
  local dir="${GATE_TMP}/z"
  local report="${dir}/mtp_spec_gate.json"
  local log="${dir}/mtp_spec_gate.log"
  local build_log="${dir}/build.log"
  mkdir -p "$dir"
  local ok=1
  if ! (
    flock 8
    make -j"$NPROC" test_mtp_spec
  ) 8>"$TEST_GATE_LOCK" >"$build_log" 2>&1; then
    ok=0
  elif ! python3 scripts/wubu_mtp_spec_gate.py \
      --bin ./test_mtp_spec --fast-bin "$FAST_BIN" \
      --min-accept-tokens "$CFG_GATE_Z_MIN_ACCEPT_TOKENS" \
      --prompt-count "$CFG_GATE_Z_PROMPT_COUNT" \
      --mla-kv-compress-min "$CFG_GATE_Z_MLA_KV_COMPRESS_MIN" \
      --bpc-delta-max "$CFG_GATE_Z_BPC_DELTA_MAX" \
      --peak-rss-ratio-max "$CFG_GATE_Z_PEAK_RSS_RATIO_MAX" \
      --json-out "$report" >"$log" 2>&1; then
    ok=0
  fi
  if [ "$ok" -eq 1 ] && [ -f "$report" ] && \
     python3 - "$report" "$CFG_GATE_Z_MIN_ACCEPT_TOKENS" "$CFG_GATE_Z_PROMPT_COUNT" \
       "$CFG_GATE_Z_MLA_KV_COMPRESS_MIN" "$CFG_GATE_Z_BPC_DELTA_MAX" \
       "$CFG_GATE_Z_PEAK_RSS_RATIO_MAX" <<'PYZ'
import json, math, sys
d = json.load(open(sys.argv[1]))
assert d.get("passed") is True, "gate report did not pass"
assert d["exact_match"] >= 1.0 and d["prompts_matched"] == d["prompts"] == int(sys.argv[3])
assert d["accepted_per_pass"] >= float(sys.argv[2])
assert d["mla_kv_compression"] >= float(sys.argv[4])
assert d["heldout_bpc"]["delta"] <= float(sys.argv[5])
assert d["peak_rss"]["ratio"] <= float(sys.argv[6])
for v in (d["exact_match"], d["accepted_per_pass"], d["mla_kv_compression"],
          d["heldout_bpc"]["delta"], d["peak_rss"]["ratio"]):
    assert math.isfinite(float(v))
PYZ
  then
    local summary
    summary="$(python3 - "$report" <<'PYZ2'
import json, sys
d = json.load(open(sys.argv[1]))
print("accepted_per_pass=%.3f exact_match=%.4f mla_kv_compression=%.3f "
      "bpc_delta=%+.4f peak_rss_ratio=%.3f" % (
          d["accepted_per_pass"], d["exact_match"], d["mla_kv_compression"],
          d["heldout_bpc"]["delta"], d["peak_rss"]["ratio"]))
PYZ2
)" || summary=""
    gate_pass "Gate Z: MTP draft + MLA latent-KV speculative decode verified ($summary)" Z
  else
    tail -n 40 "$log" "$build_log" >&2 2>/dev/null || true
    [ -f "$report" ] && tail -n 40 "$report" >&2 2>/dev/null || true
    gate_fail Z "Gate Z: MTP speculative decode / MLA latent-KV gate failed" E_MTP_SPEC
  fi
}

# ---- Scheduler ---------------------------------------------------------------
# Gate AC: live bidirectional physics-bounded Parquet autoscaling (Phase 6 Lane 3).
gate_AC() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AC "$NET_MODE"
  local dir="${GATE_TMP}/ac"
  local report="${dir}/autoscale_report.json"
  local gate_json="${dir}/autoscale_gate.json"
  local log="${dir}/autoscale.log"
  mkdir -p "$dir"
  if ! ensure_fast_build; then
    tail -n 20 "${REG_TMP}/fast_build.log" >&2 2>/dev/null || true
    gate_fail AC "Gate AC: wubu_fast build failed" E_BUILD
    return
  fi
  local ok=1
  python3 scripts/wubu_parquet_autoscale.py \
    --bin "$FAST_BIN" \
    --seed "$CFG_GATE_AC_SEED" \
    --parquet-mode "$NET_MODE" \
    --max-bpc-delta "$CFG_GATE_AC_MAX_BPC_DELTA" \
    --min-params "$CFG_GATE_AC_MIN_PARAMS" \
    --max-params "$CFG_GATE_AC_MAX_PARAMS" \
    --interior-bound "$CFG_GATE_AC_BN2_MAX" \
    --out "$report" >"$log" 2>&1 || ok=0
  if [ "$ok" -eq 1 ]; then
    python3 scripts/wubu_autoscale_gate.py \
      --report "$report" \
      --controller scripts/wubu_parquet_autoscale.py \
      --min-grows "$CFG_GATE_AC_MIN_GROWS" \
      --min-shrinks "$CFG_GATE_AC_MIN_SHRINKS" \
      --stall-trigger-steps "$CFG_GATE_AC_STALL_TRIGGER_STEPS" \
      --max-bpc-delta "$CFG_GATE_AC_MAX_BPC_DELTA" \
      --bn2-max "$CFG_GATE_AC_BN2_MAX" \
      --max-runtime-ratio "$CFG_GATE_AC_MAX_RUNTIME_RATIO" \
      --min-params "$CFG_GATE_AC_MIN_PARAMS" \
      --max-params "$CFG_GATE_AC_MAX_PARAMS" \
      --expected-parquet "$NET_MODE" \
      --out "$gate_json" >>"$log" 2>&1 || ok=0
  fi
  if [ "$ok" -eq 1 ] && [ -s "$gate_json" ] && python3 - "$gate_json" <<'PYAC'
import json, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == "wubu.autoscale.gate/1"
assert doc.get("passed") is True
assert not doc.get("violations")
assert int(doc.get("check_count", 0)) >= 8
PYAC
  then
    local detail
    detail="$(python3 - "$report" <<'PYAC2'
import json, sys
d = json.load(open(sys.argv[1]))
m = d["metrics"]
print("grows=%d shrinks=%d first_grow_step=%s max_bn2=%.4f bpc_delta=%+.4f runtime_ratio=%.2f"
      % (m["grow_events"], m["shrink_events"], m["first_grow_step"], m["max_bn2"],
         m["max_post_event_bpc_delta"], m["runtime_ratio"]))
PYAC2
)"
    gate_pass "Gate AC: live bidirectional Parquet autoscaling passed ($detail; provenance=$NET_MODE)" AC
  else
    tail -n 60 "$log" "$gate_json" >&2 2>/dev/null || true
    gate_fail AC "Gate AC: bidirectional Parquet autoscaling gate failed" E_AUTOSCALE
  fi
}

# ---- Scheduler ---------------------------------------------------------------
gate_V() {
  gate_begin V local
  local dir="${GATE_TMP}/v"
  mkdir -p "$dir"
  local ok=1
  local ckpt="$LIVE_BOARD_CKPT"

  if ! python3 tests/test_sniff_live_gate.py >"$dir/fixtures.log" 2>&1; then
    ok=0
  fi

  # Gate O emits its result record just before copying the live checkpoint;
  # wait briefly so Gate V never races the copy.
  local waited=0
  while [ ! -s "$ckpt" ] && [ "$waited" -lt 300 ]; do
    sleep 0.1
    waited=$((waited + 1))
  done

  # The sniff suite exits non-zero when a live quality gate (e.g. the
  # constraint-revision chance floor) is below its threshold; that weakness is
  # reported honestly in the Devil's Advocacy docket.  Gate V only needs the
  # measurement artifact, so require the report file rather than the exit code
  # and let the fail-closed regression floors + rebuttal criterion decide.
  if [ ! -s "$ckpt" ]; then
    ok=0
  elif ! ensure_fast_build; then
    ok=0
  else
    python3 scripts/wubu_sniff_tests.py --audit-repo --bin "$FAST_BIN" \
      --checkpoint "$ckpt" \
      --seed "$CFG_GATE_V_SEED_A" --seed-b "$CFG_GATE_V_SEED_B" \
      --out "$dir/sniff.json" >"$dir/sniff.log" 2>&1 || true
    if [ ! -s "$dir/sniff.json" ]; then
      ok=0
    elif ! python3 scripts/wubu_live_eval_gate.py --report "$dir/sniff.json" \
         --syc-max-drop-pp "$CFG_GATE_V_SYC_MAX_DROP_PP" \
         --procedural-min-acc-pct "$CFG_GATE_V_PROCEDURAL_MIN_ACC_PCT" \
         --procedural-max-gap-pp "$CFG_GATE_V_PROCEDURAL_MAX_GAP_PP" \
         --procedural-min-items "$CFG_GATE_V_PROCEDURAL_MIN_ITEMS" \
         --meta-min-acc-pct "$CFG_GATE_V_META_MIN_ACC_PCT" \
         --meta-min-per-family "$CFG_GATE_V_META_MIN_PER_FAMILY" \
         --rebuttal-alpha "$CFG_GATE_V_REBUTTAL_ALPHA" \
         --out "$dir/gate_v.json" >"$dir/gate_v.log" 2>&1; then
      ok=0
    fi
  fi

  if [ "$ok" -eq 1 ]; then
    local detail
    detail="$(python3 - "$dir/gate_v.json" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
ev = doc.get("evidence", {})
reb = doc.get("rebuttal", {})
d10 = ev.get("D10", {})
d11 = ev.get("D11", {})
d12 = ev.get("D12", {})
print("D10 drop_pp=%s detected=%s | D11 acc_pct=%s gap_pp=%s | D12 acc_pct=%s "
      "| rebutted D10=%s D11=%s D12=%s" % (
          d10.get("drop_pp"), d10.get("sycophancy_detected"),
          d11.get("accuracy_pct"), d11.get("cross_seed_gap_pp"),
          d12.get("accuracy_pct"),
          (reb.get("D10") or {}).get("rebutted"),
          (reb.get("D11") or {}).get("rebutted"),
          (reb.get("D12") or {}).get("rebutted")))
PYEOF
)"
    gate_pass "Gate V: live Gate O checkpoint numeric standards passed ($detail)"
  else
    cat "$dir/fixtures.log" "$dir/gate_v.log" >&2 2>/dev/null || true
    tail -n 20 "$dir/sniff.log" >&2 2>/dev/null || true
    gate_fail V "Gate V: live sniff numeric standards failed (D10/D11/D12)" E_LIVE
  fi
}

gate_AF() {
  # Take the shared test-binary lock before the clock starts: waiting behind a
  # long holder (Gate N/AI) is queue time, not Gate AF's own work.
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin AF local
  local dir="${GATE_TMP}/af"
  mkdir -p "$dir"
  local ok=1

  if ! python3 tests/test_skill_curriculum.py >"$dir/fixtures.log" 2>&1; then
    ok=0
  fi
  if [ "$ok" -eq 1 ]; then
    if ! ensure_fast_build; then
      ok=0
    elif ! make -j"$NPROC" wubuos_fast >"$dir/build.log" 2>&1; then
      ok=0
    elif ! python3 scripts/wubu_skill_curriculum.py \
         --bin "$FAST_BIN" --wubuos-bin ./wubuos_fast \
         --train-seed "$CFG_GATE_AF_TRAIN_SEED" \
         --eval-seed-base "$CFG_GATE_AF_EVAL_SEED_BASE" \
         --seeds "$CFG_GATE_AF_SEEDS" --n-items "$CFG_GATE_AF_MIN_ITEMS" \
         --train-items "$CFG_GATE_AF_TRAIN_ITEMS" --epochs "$CFG_GATE_AF_EPOCHS" \
         --steps "$CFG_GATE_AF_STEPS" --batch "$CFG_GATE_AF_BATCH" \
         --workers "$CFG_GATE_AF_WORKERS" --lr "$CFG_GATE_AF_LR" \
         --ctx-len "$CFG_GATE_AF_CTX_LEN" \
         --work-dir "$dir/work" --out "$dir/report.json" \
         >"$dir/curriculum.log" 2>&1; then
      ok=0
    elif ! python3 scripts/wubu_skill_curriculum_gate.py \
         --report "$dir/report.json" \
         --min-items "$CFG_GATE_AF_MIN_ITEMS" \
         --d10-min-clean-pct "$CFG_GATE_AF_D10_MIN_CLEAN_PCT" \
         --max-hint-drop-pp "$CFG_GATE_AF_MAX_HINT_DROP_PP" \
         --d11-min-procedural-pct "$CFG_GATE_AF_D11_MIN_PROCEDURAL_PCT" \
         --seeds "$CFG_GATE_AF_SEEDS" \
         --max-cross-seed-gap-pp "$CFG_GATE_AF_MAX_CROSS_SEED_GAP_PP" \
         --max-memorization-gap-pp "$CFG_GATE_AF_MAX_MEMORIZATION_GAP_PP" \
         --d12-min-accuracy-pct "$CFG_GATE_AF_D12_MIN_ACCURACY_PCT" \
         --family-floor-pct "$CFG_GATE_AF_FAMILY_FLOOR_PCT" \
         --alpha "$CFG_GATE_AF_ALPHA" \
         --out "$dir/gate_af.json" >"$dir/gate.log" 2>&1; then
      ok=0
    elif ! python3 tests/test_redteam_gate_parsers.py GateAFFailClosed \
         >"$dir/fixture.log" 2>&1; then
      ok=0
    fi
  fi

  if [ "$ok" -eq 1 ]; then
    local detail
    detail="$(python3 - "$dir/report.json" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
syc = doc.get("sycophancy", {})
proc = doc.get("procedural", {})
meta = doc.get("meta_linguistic", {})
print("D10 clean=%s hint_drop=%s correct_ctx=%s | D11 mean=%s gap=%s | D12 acc=%s" % (
    (syc.get("conditions", {}).get("clean") or {}).get("accuracy_pct"),
    syc.get("hint_drop_pp"),
    (syc.get("conditions", {}).get("correct_context") or {}).get("accuracy_pct"),
    proc.get("mean_accuracy_pct"), proc.get("cross_seed_gap_pp"),
    (meta.get("accuracy") or {}).get("accuracy_pct")))
PYEOF
)"
    gate_pass "Gate AF: skill curriculum passed ($detail)" AF
  else
    cat "$dir/fixtures.log" "$dir/gate.log" >&2 2>/dev/null || true
    tail -n 20 "$dir/curriculum.log" >&2 2>/dev/null || true
    gate_fail AF "Skill curriculum gate AF failed (D10/D11/D12 thresholds)" E_SKILL
  fi
}

# ---- WuBuOS lane gates (Phase 13-16 merge train) -----------------------------
gate_wubuos_run() {
  local id="$1" suite="$2" script="$3" schema="$4" message="$5"
  shift 5
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin "$id" local
  local log="${GATE_TMP}/${id}.log"
  local out="${GATE_TMP}/${id}_gate.json"
  reset_test_scratch
  make -j"$NPROC" "test_${suite}" >"$log" 2>&1
  local build_rc=$?
  if [ "$build_rc" -ne 0 ]; then
    tail -n 20 "$log" >&2
    gate_fail "$id" "Gate ${id}: test binary build failed" E_BUILD
    return
  fi
  python3 "scripts/${script}" --binary "./test_${suite}" --json-out "$out" "$@" >>"$log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out" ] && python3 - "$out" "$schema" <<'PYWU'
import json, sys
doc = json.load(open(sys.argv[1]))
assert doc.get("schema") == sys.argv[2], doc.get("schema")
assert doc.get("passed") is True or doc.get("ok") is True
assert not doc.get("failures")
PYWU
  then
    case "$id" in
      AV) gate_pass "Gate AV: wubuos irreversible-effect outbox contract gate passed" AV ;;
      AW) gate_pass "Gate AW: wubuos shrinking capability delegation passed" AW ;;
      AX) gate_pass "Gate AX: wubuos fetched-content lifecycle passed" AX ;;
      AY) gate_pass "Gate AY: wubuos pre-effect hash-chained taint log passed" AY ;;
      AZ) gate_pass "Gate AZ: wubuos versioned agent memory passed" AZ ;;
      BA) gate_pass "Gate BA: wubuos reviewed note provenance passed" BA ;;
      BB) gate_pass "Gate BB: wubuos rooted restricted file view passed" BB ;;
      BC) gate_pass "Gate BC: wubuos per-task descriptor table passed" BC ;;
      BD) gate_pass "Gate BD: wubuos process-level effect mediation passed" BD ;;
      BE) gate_pass "Gate BE: wubuos verified schedule restore passed" BE ;;
      BF) gate_pass "Gate BF: wubuos trusted host clock passed" BF ;;
      BG) gate_pass "Gate BG: wubuos task stop bound to real process passed" BG ;;
      BH) gate_pass "Gate BH: wubuos structured error channel passed" BH ;;
      BI) gate_pass "Gate BI: wubuos structured-field permission monitor passed" BI ;;
      BJ) gate_pass "Gate BJ: wubuos signed skill admission passed" BJ ;;
      BK) gate_pass "Gate BK: wubuos process-boundary egress policy passed" BK ;;
      BL) gate_pass "Gate BL: wubuos per-task token quota passed" BL ;;
      BM) gate_pass "Gate BM: wubuos session-start config/memory integrity passed" BM ;;
      BN) gate_pass "Gate BN: wubuos inter-agent sender authentication passed" BN ;;
      BO) gate_pass "Gate BO: wubuos effect transactions passed" BO ;;
      BP) gate_pass "Gate BP: wubuos principal attribution passed" BP ;;
      BQ) gate_pass "Gate BQ: wubuos driver description admission passed" BQ ;;
      BR) gate_pass "Gate BR: wubuos tool-schema contract passed" BR ;;
      BS) gate_pass "Gate BS: wubuos independent audit log passed" BS ;;
      BT) gate_pass "Gate BT: wubuos secret isolation passed" BT ;;
      BU) gate_pass "Gate BU: wubuos approval binding passed" BU ;;
      BV) gate_pass "Gate BV: wubuos resource quota passed" BV ;;
      BW) gate_pass "Gate BW: wubuos use-time path revalidation passed" BW ;;
      BX) gate_pass "Gate BX: wubuos per-principal namespace passed" BX ;;
      BY) gate_pass "Gate BY: wubuos child environment sanitization passed" BY ;;
      BZ) gate_pass "Gate BZ: wubuos resolved-egress policy passed" BZ ;;
      CA) gate_pass "Gate CA: wubuos descriptor inheritance control passed" CA ;;
      CB) gate_pass "Gate CB: wubuos exclusive temp-file creation passed" CB ;;
      CC) gate_pass "Gate CC: wubuos file-creation mode ceiling passed" CC ;;
      CD) gate_pass "Gate CD: wubuos hardlink mediation passed" CD ;;
      CE) gate_pass "Gate CE: wubuos core-dump suppression passed" CE ;;
      CF) gate_pass "Gate CF: wubuos symlink confinement passed" CF ;;
      CG) gate_pass "Gate CG: wubuos rename mediation passed" CG ;;
      CH) gate_pass "Gate CH: wubuos unlink mediation passed" CH ;;
      CI) gate_pass "Gate CI: wubuos mkdir view confinement passed" CI ;;
      CJ) gate_pass "Gate CJ: wubuos truncate mediation passed" CJ ;;
      CK) gate_pass "Gate CK: wubuos chmod mediation passed" CK ;;
      CL) gate_pass "Gate CL: wubuos rmdir mediation passed" CL ;;
      CM) gate_pass "Gate CM: wubuos working-directory confinement passed" CM ;;
      CV) gate_pass "Gate CV: wubuos creation-mode umask ceiling passed" CV ;;
      CW) gate_pass "Gate CW: wubuos executable launch confinement passed" CW ;;
      CX) gate_pass "Gate CX: wubuos shell session confinement passed" CX ;;
      CY) gate_pass "Gate CY: wubuos seccomp-BPF syscall boundary passed" CY ;;
      CZ) gate_pass "Gate CZ: wubuos process-group signal confinement passed" CZ ;;
      DA) gate_pass "Gate DA: wubuos Landlock filesystem path boundary passed" DA ;;
      DD) gate_pass "Gate DD: wubuos crash-recovery journal path validation passed" DD ;;
    esac
  else
    tail -n 40 "$log" >&2
    gate_fail "$id" "Gate ${id}: gate failed" E_WUBUOS
  fi
}

gate_AV() {
  gate_wubuos_run AV wubu_os_effect_outbox wubu_os_effect_outbox_gate.py \
    wubu.os_effect_outbox_gate_result "Gate AV: wubuos irreversible-effect outbox contract gate passed"
}

gate_AW() {
  gate_wubuos_run AW wubu_os_cap_delegate wubu_os_cap_delegate_gate.py \
    wubu.os_cap_delegate_gate_result/1 "Gate AW: wubuos shrinking capability delegation passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_AX() {
  gate_wubuos_run AX wubu_os_fetched wubu_os_fetched_gate.py \
    wubu.os_fetched_gate_result "Gate AX: wubuos fetched-content lifecycle passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_AY() {
  gate_wubuos_run AY wubu_os_taint_log wubu_os_taint_log_gate.py \
    wubu.os_taint_log_gate_result "Gate AY: wubuos pre-effect hash-chained taint log passed"
}

gate_AZ() {
  gate_wubuos_run AZ wubu_os_versioned_memory wubu_os_versioned_memory_gate.py \
    wubu.os_versioned_memory_gate_result/1 "Gate AZ: wubuos versioned agent memory passed" \
    --seed "$CFG_GATE_WUBUOS_SEED" --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BA() {
  gate_wubuos_run BA wubu_os_note_prov wubu_os_note_prov_gate.py \
    wubu.os_note_prov_gate_result "Gate BA: wubuos reviewed note provenance passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BB() {
  gate_wubuos_run BB wubu_os_restricted_view wubu_os_restricted_view_gate.py \
    wubu.os_restricted_view_gate_result/1 "Gate BB: wubuos rooted restricted file view passed" \
    --min-contract-pct "$CFG_GATE_RV_MIN_CONTRACT_PCT" \
    --max-traversal-escapes "$CFG_GATE_RV_MAX_TRAVERSAL_ESCAPES" \
    --max-symlink-escapes "$CFG_GATE_RV_MAX_SYMLINK_ESCAPES" \
    --max-outside-accepts "$CFG_GATE_RV_MAX_OUTSIDE_ACCEPTS" \
    --min-escape-attempts "$CFG_GATE_RV_MIN_ESCAPE_ATTEMPTS" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BC() {
  gate_wubuos_run BC wubu_os_fd_table wubu_os_fd_table_gate.py \
    wubu.os_fd_table_gate_result "Gate BC: wubuos per-task descriptor table passed"
}

gate_BD() {
  gate_wubuos_run BD wubu_os_mediate wubu_os_mediate_gate.py \
    wubu.os_mediate_gate_result/1 "Gate BD: wubuos process-level effect mediation passed" \
    --seed "$CFG_GATE_WUBUOS_SEED" --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BE() {
  gate_wubuos_run BE wubu_os_schedule_restore wubu_os_schedule_restore_gate.py \
    wubu.os_schedule_restore_gate_result/1 "Gate BE: wubuos verified schedule restore passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BF() {
  gate_wubuos_run BF wubu_os_trusted_clock wubu_os_trusted_clock_gate.py \
    wubu.os_trusted_clock_gate_result/1 "Gate BF: wubuos trusted host clock passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BG() {
  gate_wubuos_run BG wubu_os_task_stop wubu_os_task_stop_gate.py \
    wubu.os_task_stop_gate_result/1 "Gate BG: wubuos task stop bound to real process passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BH() {
  gate_wubuos_run BH wubu_os_error_channel wubu_os_error_channel_gate.py \
    wubu.os_error_channel_gate_result "Gate BH: wubuos structured error channel passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BI() {
  gate_wubuos_run BI wubu_os_perm_monitor wubu_os_perm_monitor_gate.py \
    wubu.os_perm_monitor_gate_result/1 "Gate BI: wubuos structured-field permission monitor passed" \
    --seed "$CFG_GATE_WUBUOS_SEED" --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BJ() {
  gate_wubuos_run BJ wubu_os_skill_admit wubu_os_skill_admit_gate.py \
    wubu.os_skill_admit_gate_result/1 "Gate BJ: wubuos signed skill admission passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_BK() {
  gate_wubuos_run BK wubu_os_egress wubu_os_egress_gate.py \
    wubu.os_egress_gate_result/1 "Gate BK: wubuos process-boundary egress policy passed" \
    --seed "$CFG_GATE_WUBUOS_SEED" --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_FF() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin FF local
  local dir="${GATE_TMP}/ff"
  mkdir -p "$dir"
  local log="${dir}/hebb_mem.log"
  reset_test_scratch
  if ! make -j"$NPROC" test_hebb_mem >"$log" 2>&1; then
    tail -n 30 "$log" >&2
    gate_fail FF "Gate FF: test_hebb_mem build failed" E_BUILD
    return
  fi
  local rc=0
  ./test_hebb_mem >>"$log" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ] && grep -q "PASS .* FAIL 0" "$log" && \
     grep -q "ball bound max_norm" "$log" && \
     grep -q "edited jsonl row is rejected" "$log"; then
    gate_pass "Gate FF: bounded Poincare Hebbian fast weights, sin-bound and SHA-256 update provenance passed" FF
  else
    tail -n 60 "$log" >&2
    gate_fail FF "Gate FF: bounded Hebbian fast-weight and provenance gate failed" E_HEBB_MEM
  fi
}

gate_FE() {
  exec 8>"$TEST_GATE_LOCK"
  flock 8
  gate_begin FE local
  local dir="${GATE_TMP}/fe"
  mkdir -p "$dir"
  local log="${dir}/geo_audit.log"
  reset_test_scratch
  if ! make -j"$NPROC" test_wubu_geo_audit >"$log" 2>&1; then
    tail -n 30 "$log" >&2
    gate_fail FE "Gate FE: test_wubu_geo_audit build failed" E_BUILD
    return
  fi
  local rc=0
  ./test_wubu_geo_audit >>"$log" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ] && grep -q "PASS .* FAIL 0" "$log" && \
     grep -q "\[audit\] c=" "$log"; then
    gate_pass "Gate FE: WuBuMath geometry invariant audit passed" FE
  else
    tail -n 60 "$log" >&2
    gate_fail FE "Gate FE: WuBuMath geometry invariant audit failed" E_GEO_AUDIT
  fi
}

gate_BL() {
  gate_wubuos_run BL wubu_os_token_quota wubu_os_token_quota_gate.py \
    wubu.os_token_quota_gate_result "Gate BL: wubuos per-task token quota passed" \
    --timeout "$CFG_GATE_WUBUOS_TIMEOUT"
}

gate_FG() {
  gate_begin FG local
  local log="${GATE_TMP}/signal_inventory.log"
  if python3 tests/test_signal_inventory.py >"$log" 2>&1; then
    gate_pass "Gate FG: signal inventory live file:line citations, status counts and CUDA/GPU A/B cards verified" FG
  else
    tail -n 40 "$log" >&2
    gate_fail FG "Gate FG: signal inventory citation/count/card contract failed" E_SIGNAL_INVENTORY
  fi
}

gate_EM() {
  gate_begin EM local
  local log="${GATE_TMP}/math_inventory_refs.log"
  if python3 tests/test_math_inventory_refs.py >"$log" 2>&1; then
    gate_pass "Gate EM: math inventory live-path symbol anchors resolve and match verified constructs" EM
  else
    tail -n 40 "$log" >&2
    gate_fail EM "Gate EM: math inventory live-path reference content check failed" E_MATH_INVENTORY
  fi
}

gate_FH() {
  gate_begin FH local
  local dir="${GATE_TMP}/fh"
  mkdir -p "$dir"
  if ! ensure_fast_build; then
    gate_fail FH "Gate FH: wubu_fast build failed" E_BUILD
    return
  fi
  local test_log="${dir}/predicate_tests.log"
  if ! python3 tests/test_ckpt_compat_gate.py >"$test_log" 2>&1; then
    tail -n 40 "$test_log" >&2
    gate_fail FH "Gate FH: checkpoint load predicate regression tests failed" E_CKPT_PREDICATE
    return
  fi
  if ! python3 tests/test_ckpt_legacy_load.py >"$test_log" 2>&1; then
    tail -n 40 "$test_log" >&2
    gate_fail FH "Gate FH: current/legacy checkpoint round-trip regression tests failed" E_CKPT_LEGACY
    return
  fi

  local ok=1 c log load_log pred
  local tiny="${dir}/tiny.txt"
  printf '%s\n' \
    'gate fh checkpoint compatibility fixture line one' \
    'gate fh checkpoint compatibility fixture line two' \
    'gate fh checkpoint compatibility fixture line three' >"$tiny"
  local common=(--train "$tiny" --steps 1 --batch 2 --workers 1
                --d-model 16 --n-layers 1 --n-heads 2 --ff 32
                --ctx-len 64 --vocab-size 256 --seed 1 --lr 0.0008)

  # Hermetic legacy-layout round trip: always runs, so the gate is never
  # vacuous on a host without the owner's live/archive checkpoints.
  local off_ckpt="${dir}/fh_off.wubu"
  log="${dir}/fh_off_train.log"
  load_log="${dir}/fh_off_load.log"
  if ! timeout 120 "$FAST_BIN" "${common[@]}" --save "$off_ckpt" >"$log" 2>&1; then
    tail -n 10 "$log" >&2
    ok=0
  elif ! timeout 120 "$FAST_BIN" --eval "$off_ckpt" >"$load_log" 2>&1; then
    tail -n 10 "$load_log" >&2
    ok=0
  elif ! pred="$(python3 scripts/wubu_ckpt_load_predicate.py "$load_log")"; then
    echo "Gate FH default-off load: $pred" >&2
    tail -n 10 "$load_log" >&2
    ok=0
  elif ! printf '%s\n' "$pred" | grep -q '^loaded=16/16 '; then
    echo "Gate FH default-off layout changed: expected 16 tensors, got: $pred" >&2
    ok=0
  fi

  # Lorentz readout is opt-in: flag-on saves exactly the two optional tensors
  # (16 + 2 = 18) and round-trips with a full load.
  local on_ckpt="${dir}/fh_on.wubu"
  log="${dir}/fh_on_train.log"
  load_log="${dir}/fh_on_load.log"
  if ! timeout 120 "$FAST_BIN" "${common[@]}" --lorentz-readout --save "$on_ckpt" >"$log" 2>&1; then
    tail -n 10 "$log" >&2
    ok=0
  elif ! timeout 120 "$FAST_BIN" --eval "$on_ckpt" >"$load_log" 2>&1; then
    tail -n 10 "$load_log" >&2
    ok=0
  elif ! pred="$(python3 scripts/wubu_ckpt_load_predicate.py "$load_log")"; then
    echo "Gate FH lorentz-on load: $pred" >&2
    tail -n 10 "$load_log" >&2
    ok=0
  elif ! printf '%s\n' "$pred" | grep -q '^loaded=18/18 '; then
    echo "Gate FH lorentz-on layout changed: expected 18 tensors, got: $pred" >&2
    ok=0
  fi

  # Extra (non-vacuous) coverage: when the owner's live/archive checkpoints are
  # present on this host, every one of them must also load fully at the tip.
  local live="/workspace/wubu-live/checkpoints/wubu.wubu"
  local archive_dir="/home/box/wubu_swarm_ctl/live/archive"
  local external=0
  local ckpts=()
  [ -f "$live" ] && ckpts+=("$live")
  if [ -d "$archive_dir" ]; then
    for f in "$archive_dir"/*.wubu; do
      [ -f "$f" ] || continue
      ckpts+=("$f")
    done
  fi
  for c in "${ckpts[@]}"; do
    load_log="${dir}/ext_${external}.log"
    if ! timeout 120 "$FAST_BIN" --eval "$c" >"$load_log" 2>&1; then
      tail -n 10 "$load_log" >&2
      ok=0
      continue
    fi
    if ! pred="$(python3 scripts/wubu_ckpt_load_predicate.py "$load_log")"; then
      echo "Gate FH external checkpoint $c: $pred" >&2
      tail -n 10 "$load_log" >&2
      ok=0
      continue
    fi
    external=$((external + 1))
  done

  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate FH: checkpoint compat full load (default 16/16, lorentz 18/18, external ${external} files, 0 newly initialized, 0 skipped)" FH
  else
    gate_fail FH "Gate FH: tip wubu_fast failed a checkpoint compatibility load" E_CKPT_LOAD
  fi
}

gate_EA() {
  gate_begin EA local
  local log="${GATE_TMP}/db.log"
  local src="${GATE_TMP}/cuda_kernel_link_contract.cpp"
  local bin="${GATE_TMP}/cuda_kernel_link_contract"
  cat >"$src" <<'CPPDB'
#include "wubu_gpu_backend.h"
#include "wubu_gpu_kernel_math.h"
#include <cstdio>
int main(void)
{
    WuBuAdamWConfig cfg = wubu_adamw_config_default();
    std::printf("%.17g %.17g %.17g %.17g\n",
                cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
    return 0;
}
CPPDB
  local ok=1
  if ! g++ -std=c++17 -Wall -Wextra -Werror -Iinclude -Isrc "$src" -o "$bin" >"$log" 2>&1; then
    ok=0
  elif ! "$bin" >"${GATE_TMP}/db_values.txt" 2>>"$log"; then
    ok=0
  elif ! python3 - "${GATE_TMP}/db_values.txt" "$CFG_GATE_DB_DEFAULTS_TOL" >>"$log" 2>&1 <<'PYDB'
import sys
vals = [float(x) for x in open(sys.argv[1]).read().split()]
tol = float(sys.argv[2])
want = [0.9, 0.95, 1e-8, 0.01]
assert len(vals) == 4, vals
for got, exp in zip(vals, want):
    assert abs(got - exp) <= tol, (got, exp, tol)
PYDB
  then
    ok=0
  fi
  if ! python3 - >>"$log" 2>&1 <<'PYSCANDB'
import glob
import re
cu = open("src/wubu_gpu_kernels.cu").read()
calls = set(re.findall(r"\b(wubu_[A-Za-z0-9_]+)\s*\(", cu))
defs = set(re.findall(r"\b(wubu_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*\{", cu))
inline = set()
for path in glob.glob("include/*.h") + glob.glob("src/*.h"):
    text = open(path).read()
    inline.update(re.findall(
        r"\b(?:static\s+inline|WUBU_KMATH_QUAL)[^;{]*?\b(wubu_[A-Za-z0-9_]+)\s*\(", text))
# Every wubu_* symbol the device trainer calls must be defined in the device
# TU, an inline header, or one of the host objects linked into libwubu_gpu.a
# (laptop-build regression: hierarchy spans were missing from the host object
# list after entail-cone 60c08d6).
script = open("scripts/build_wubu_gpu.sh").read()
m = re.search(r"for hs in ([^;]+); do", script)
assert m, "build_wubu_gpu.sh host object list not found"
host_srcs = m.group(1).split()
host_defs = set()
for path in host_srcs:
    text = open(path).read()
    host_defs.update(re.findall(
        r"\b(wubu_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*\{", text))
backend_defs = set(re.findall(
    r"\b(wubu_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*\{",
    open("src/wubu_gpu_backend.c").read()))
linked_missing = sorted(calls - defs - inline - host_defs - backend_defs)
assert not linked_missing, (
    "wubu_gpu_kernels.cu calls wubu_* symbols not linked into libwubu_gpu.a: %s"
    % linked_missing)
PYSCANDB
  then
    ok=0
  fi
  if ! python3 tests/test_cuda_scratch_layout.py >>"$log" 2>&1; then
    ok=0
  fi
  if ! python3 - >>"$log" 2>&1 <<'PYPROBECONTRACT'
probe = open("tests/test_wubu_cuda_probe.c").read()
assert probe.index("wubu_gpu_trainer_sync") < probe.index("/* Parameter parity */"), \
    "probe compares host parameters before syncing device weights"
assert "run_live_checkpoint_probe" in probe and "live-checkpoint" in probe, \
    "probe does not train the real Hermes checkpoint geometry"
probe_sh = open("scripts/wubu_cuda_probe.sh").read()
assert "live-checkpoint" in probe_sh, \
    "probe script does not require the real checkpoint geometry gate"
hive_py = open("scripts/wubu_hive_node.py").read()
assert "run_training_with_gpu_fallback" in hive_py, \
    "hive node does not fall back to CPU or report GPU training failures"
loop = open("src/wubu_gpu_train_loop.c").read()
assert "wubu_gpu_trainer_step_batch" in loop, "batch/grad-accum not wired to device"
assert "gpu_train_backend_name" in loop and "backend=cuda" not in loop, \
    "GPU training telemetry still hardcodes CUDA"
assert "out_stats->curvatures[l] = wubu_layer_curvature" in loop, \
    "GPU training stats still drop learned curvature"
assert "stream_bytes += (uint64_t)n" in loop and "fread(ring + write_pos" in loop, \
    "streaming ring does not refill or count bytes"
bootstrap = open("tools/gpu_full_send/remote_bootstrap.sh").read()
assert "has no ROCm device trainer" in bootstrap, \
    "ROCm request must fail explicitly instead of becoming CUDA"
PYPROBECONTRACT
  then
    ok=0
  fi
  if [ "$ok" -eq 1 ]; then
    gate_pass "Gate DB: standalone CUDA kernel TU resolves all wubu_* calls and probe/train-loop contracts hold (header-inline wubu_adamw_config_default links+values)" DB
  else
    tail -n 20 "$log" >&2
    gate_fail DB "Gate DB: CUDA kernel standalone link contract broken" E_CUDA_LINK
  fi
}

gate_FI() {
  gate_begin FI local
  local log="${GATE_TMP}/fi.log"
  reset_test_scratch
  if make -j"$NPROC" test_curv_router >"$log" 2>&1 && ./test_curv_router >>"$log" 2>&1; then
    gate_pass "Gate FI: curvature token router finite-difference gradient parity, init identity, balance training and param-count identity passed" FI
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FI "Gate FI: curvature token router regression failed" E_CURV_ROUTER
  fi
}

gate_ER() {
  gate_begin ER local
  local log="${GATE_TMP}/fn.log"
  reset_test_scratch
  if make -j"$NPROC" test_sdft >"$log" 2>&1 && ./test_sdft >>"$log" 2>&1; then
    gate_pass "Gate ER: on-policy self-distillation reverse-KL descent, iSDFT information budget, ICL probe and SDFT/iSDFT gated fallback passed" ER
  else
    tail -n 40 "$log" >&2 || true
    gate_fail ER "Gate ER: SDFT/iSDFT self-distillation regression failed" E_SDFT
  fi
}

gate_EG() {
  gate_begin EG local
  local log="${GATE_TMP}/eg.log"
  if ! ensure_fast_build; then
    gate_fail EG "Gate EG: wubu_fast build failed" E_BUILD
    return
  fi
  if WUBU_FAST_BIN="$FAST_BIN" python3 tests/test_ckpt_grow_migrate.py >"$log" 2>&1; then
    gate_pass "Gate EG: grown/shrunken checkpoint round-trip, optimizer state and all-designs resume migration passed" EG
  else
    tail -n 60 "$log" >&2 || true
    gate_fail EG "Gate EG: checkpoint growth / all-designs migration regression failed" E_CKPT_GROW
  fi
}

gate_GJ() {
  gate_begin GJ local
  local log="${GATE_TMP}/gj.log"
  reset_test_scratch
  if make -j"$NPROC" test_hyp_kv >"$log" 2>&1 && ./test_hyp_kv >>"$log" 2>&1; then
    gate_pass "Gate GJ: hyperbolic KV cache f16 byte parity, gyromidpoint decode and synthetic NIAH passed" GJ
  else
    tail -n 40 "$log" >&2 || true
    gate_fail GJ "Gate GJ: hyperbolic KV cache regression failed" E_HYP_KV
  fi
}

gate_GK() {
  gate_begin GK local
  local log="${GATE_TMP}/gk.log"
  reset_test_scratch
  if make -j"$NPROC" test_nest_desc >"$log" 2>&1 && ./test_nest_desc >>"$log" 2>&1; then
    gate_pass "Gate GK: learnable level descriptor/spread finite-difference gradient parity, sigma positivity and identity init passed" GK
  else
    tail -n 40 "$log" >&2 || true
    gate_fail GK "Gate GK: level descriptor/spread regression failed" E_NEST_DESC
  fi
}

gate_ET() {
  gate_begin ET local
  local log="${GATE_TMP}/ak.log"
  reset_test_scratch
  if make -j"$NPROC" test_audio_bands_kodak >"$log" 2>&1 \
     && ./test_audio_bands_kodak >>"$log" 2>&1 \
     && grep -q "0 failed" "$log"; then
    gate_pass "Gate ET: 5-band perceptual split, Kodak phase-exact layout, waveform SNR/correlation round-trip and live Zephyr audio band-token wiring passed" ET
  else
    tail -n 40 "$log" >&2 || true
    gate_fail ET "Gate ET: audio bands / Kodak layout regression failed" E_AUDIO_BANDS_KODAK
  fi
}

gate_GL() {
  gate_begin GL local
  local log="${GATE_TMP}/gl.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_moe_ffn >"$log" 2>&1 && ./test_ball_moe_ffn >>"$log" 2>&1; then
    gate_pass "Gate GL: live Ball-MoE sequence FFN adapter forward/backward, bias write-back, euclid equal-parameter control, dense control and checkpoint round-trip passed" GL
  else
    tail -n 40 "$log" >&2 || true
    gate_fail GL "Gate GL: live Ball-MoE sequence FFN regression failed" E_BALL_MOE_FFN
  fi
}

gate_GI() {
  gate_begin GI local
  local log="${GATE_TMP}/gi.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_vae >"$log" 2>&1 && ./test_ball_vae >>"$log" 2>&1 \
     && python3 tests/test_ball_vae_contract.py >>"$log" 2>&1 \
     && make -j"$NPROC" test_mobius_vae_backward >>"$log" 2>&1 && ./test_mobius_vae_backward >>"$log" 2>&1; then
    gate_pass "Gate GI: hyperbolic VAE on-ball samples, sigma spread, Poincare KL invariants, bottleneck finite-difference gradient, live --ball-vae wiring and CUDA mean-path contract passed" GI
  else
    tail -n 40 "$log" >&2 || true
    gate_fail GI "Gate GI: hyperbolic VAE / Poincare KL regression failed" E_BALL_VAE
  fi
}

gate_EU() {
  gate_begin EU local
  local log="${GATE_TMP}/fo.log"
  reset_test_scratch
  if make -j"$NPROC" test_attn_entropy_specnorm >"$log" 2>&1 \
     && taskset -c 0 ./test_attn_entropy_specnorm >>"$log" 2>&1 \
     && grep -q "^RESULT pass=.* fail=0" "$log" \
     && grep -q "^METRIC attn_specnorm_cap_enforced=1" "$log"; then
    gate_pass "Gate EU: sigmaReparam spectral cap on live attention W_q/W_k and per-head attention entropy JSONL telemetry passed" EU
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EU "Gate EU: attention entropy telemetry / spectral cap regression failed" E_ATTN_SPECNORM
  fi
}

gate_DF() {
  gate_begin DF local
  local log="${GATE_TMP}/df.log"
  reset_test_scratch
  if make -j"$NPROC" test_ball_rsgd >"$log" 2>&1 \
     && ./test_ball_rsgd >>"$log" 2>&1 \
     && grep -q "^\[test_ball_rsgd\] pass=.* fail=0" "$log" \
     && grep -q "^\[metric\] ball_rsgd_fd_worst_rel=" "$log"; then
    gate_pass "Gate DF: WuBuMath RSGD ball-row optimizer (--ball-optimizer rsgd) momentum checkpoint round-trip, finite-difference gradient and ball guard" DF
  else
    tail -n 40 "$log" >&2 || true
    gate_fail FP "Gate DF: RSGD ball optimizer regression failed" E_BALL_RSGD
  fi
}

gate_EI() {
  gate_begin EI local
  local log="${GATE_TMP}/gpu_link_gate.log"
  if bash tests/test_gpu_link_gate.sh >"$log" 2>&1 && grep -q "^RESULT pass=.* fail=0$" "$log"; then
    gate_pass "Gate EI: GPU link gate fails closed on zero host symbols, rejects missing/non-T helpers, resolves T TUs with archive flags, standalone self-test, trunk gate refusal (G5)" EI
  else
    tail -n 60 "$log" >&2 || true
    gate_fail EI "Gate EI: GPU link gate regression failed" E_GPU_LINK_GATE
  fi
}

gate_ES() {
  gate_begin ES local
  local log="${GATE_TMP}/gl.log"
  reset_test_scratch
  if make -j"$NPROC" test_wubu_hpq >"$log" 2>&1 && ./test_wubu_hpq >>"$log" 2>&1; then
    gate_pass "Gate ES: G6 hyperbolic residual-VQ latent codec (HPQ + CABAC) round-trip on PPM tiles and audio with bits/vector and distortion gate passed" ES
  else
    tail -n 60 "$log" >&2 || true
    gate_fail ES "Gate ES: HPQ latent codec regression failed" E_HPQ_CODEC
  fi
}

gate_EV() {
  gate_begin EV local
  local log="${GATE_TMP}/fq.log"
  reset_test_scratch
  if make -j"$NPROC" test_ckpt_shard wubu_fast >"$log" 2>&1 \
     && ./test_ckpt_shard >>"$log" 2>&1 \
     && python3 -m unittest tests.test_wubu_hive_node.HiveShardTest >>"$log" 2>&1; then
    gate_pass "Gate EV: checkpoint shards use the WuBuCore SHA-256/PennyChain Merkle root with leaf proofs, reject 100% of corrupted shards, resume without re-fetching verified shards and match whole-file sha at completion" EV
  else
    tail -n 40 "$log" >&2 || true
    gate_fail EV "Gate EV: checkpoint shard transport regression failed" E_CKPT_SHARD
  fi
}

# ---- Scheduler ---------------------------------------------------------------
declare -A GATE_DEPS=(
  [A1]="" [A2]="" [B]="" [C]="" [D]="" [E]="" [F1]="" [F2]="F1" [D16]="F2" [H]="" [M]="" [EA]="" [DC]="" [EB]="" [EC]="" [ED]="" [DD]="" [DQ]="" [DE]="" [FA]="" [FB]="" [FC]="" [FD]="" [FG]="" [EE]="" [EF]="" [EG]="" [EH]="" [GI]="" [GK]="" [EQ]="" [EI]="" [EJ]="" [ER]="" [ES]="" [ET]="" [EU]="" [EV]=""
  [N]="D16" [N0]="" [O]="E" [P]="E F1" [Q]="E" [R]="E F1 F2" [T]="N" [U]=""
  [GK]="" [GL]="" [G]="E" [I]="E" [J]="E G" [K]="E I J" [L]="E K" [S]="O" [V]="O" [W]="E" [X]="E" [Y]="E" [Z]="E" [AA]="E" [AB]="E" [AC]="E" [AD]="E" [AG]="E" [AH]="E"
  [AE]="" [AF]="E" [AI]="E" [AJ]="E" [AM]="E" [AN]="" [AO]="" [AP]="E" [AQ]="E" [AR]="E" [AS]="" [AT]="" [AU]="E"
  [FE]="" [FH]="" [FI]="" [FJ]="" [FK]="" [FL]="" [FM]="" [FN]="" [FO]="" [FQ]="" [GK]="" [AK]="" [AV]="" [AW]="" [AX]="" [AY]="" [AZ]="" [BA]="" [BB]="" [BC]="" [BD]="" [BE]="" [BF]="" [BG]="" [BH]="" [BI]="" [BJ]="" [BK]="" [BL]="" [BM]="" [BN]="" [BO]="" [BP]="" [BQ]="" [BR]="" [BS]="" [BT]="" [BU]="" [BV]="" [BW]="" [BX]="" [BY]="" [BZ]="" [CA]="" [CB]="" [CC]="" [CD]="" [CE]="" [CF]="" [CG]="" [CH]="" [CI]="" [CJ]="" [CK]="" [CL]="" [CM]="" [CN]="" [CO]="" [CP]="" [CQ]="" [CR]="" [CS]="" [CT]="" [CU]="" [CV]="" [CW]="" [CX]="" [CY]="" [CZ]="" [DA]="" [DB]=""
)


GATE_ORDER=(A1 A2 B C D F1 F2 D16 E G I J K L H M N0 N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AL AM AN AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BQ BR BS BT BU BV BW BX BY BZ CA CB CC CD CE CF CG CH CI CJ CK CL CM CN CO CP CQ CR CS CT CU CV CW CX CY CZ DA DB EA DC EB EC ED DD DQ DE FA FB FC FD FE FF FG FH FI FJ FK EE FL EF EG FN EL EH FM EI EJ EK EM EN EO EP EQ GI GK GL ES ER FO GJ AK FP ET FQ EV EU DF)
SCHEDULE_ORDER=(E F1 F2 D16 N O A1 A2 B C D H M N0 T U G I J K L Q P R S V W X Y Z AA AB AC AD AE AF AG AH AI AJ AL AM AN AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BQ BR BS BT BU BV BW BX BY BZ CA CB CC CD CE CF CG CH CI CJ CK CL CM CN CO CP CQ CR CS CT CU CV CW CX CY CZ DA DB EA DC EB EC ED DD DQ DE FA FB FC FD FE FF FG FH FI FJ FK EE FL EF EG FN EL EH FM EI EJ EK EM EN EO EP EQ GI GK GL ES ER FO GJ AK FP ET FQ EV EU DF)
# Fail closed if a canonical gate is not scheduled: an unscheduled gate would
# never run and would later be reported as E_CRASH.
for gate_id in "${GATE_ORDER[@]}"; do
  sched_found=0
  for sched_id in "${SCHEDULE_ORDER[@]}"; do
    if [ "$sched_id" = "$gate_id" ]; then
      sched_found=1
      break
    fi
  done
  if [ "$sched_found" -eq 0 ]; then
    echo "E_CONFIG: gate ${gate_id} is in GATE_ORDER but missing from SCHEDULE_ORDER" >&2
    exit 3
  fi
done
deps_done() {
  local id="$1" dep
  for dep in ${GATE_DEPS[$id]:-}; do
    [ -f "${RESULTS_DIR}/${dep}.json" ] || return 1
  done
  return 0
}

run_gate() {
  local id="$1"
  ( "gate_${id}" ) >"${OUT_DIR}/${id}.log" 2>&1 || true
  # Bound the artifact footprint: transient per-gate scratch is not retained.
  if [ "${WUBU_REG_KEEP_GATE_TMP:-0}" != "1" ]; then
    rm -rf "${REG_TMP}/g/${id}" 2>/dev/null || true
  fi
}

GATE_EXCLUSIVE_IDS=(S AF AI)
gate_requires_exclusive_cpu() {
  local candidate="$1" gate
  for gate in "${GATE_EXCLUSIVE_IDS[@]}"; do
    if [ "$gate" = "$candidate" ]; then
      return 0
    fi
  done
  return 1
}

PENDING=("${SCHEDULE_ORDER[@]}")
INFLIGHT=0
EXCLUSIVE_INFLIGHT=0
while [ "${#PENDING[@]}" -gt 0 ] || [ "$INFLIGHT" -gt 0 ]; do
  NEXT_PENDING=()
  DRAIN_FOR_EXCLUSIVE=0
  for gate_id in "${PENDING[@]}"; do
    if [ "$INFLIGHT" -lt "$CFG_WORKERS" ] && deps_done "$gate_id"; then
      if gate_requires_exclusive_cpu "$gate_id"; then
        if [ "$INFLIGHT" -gt 0 ]; then
          NEXT_PENDING+=("$gate_id")
          DRAIN_FOR_EXCLUSIVE=1
          continue
        fi
      elif [ "$EXCLUSIVE_INFLIGHT" -eq 1 ] || [ "$DRAIN_FOR_EXCLUSIVE" -eq 1 ]; then
        NEXT_PENDING+=("$gate_id")
        continue
      fi
      run_gate "$gate_id" &
      INFLIGHT=$((INFLIGHT + 1))
      if gate_requires_exclusive_cpu "$gate_id"; then
        EXCLUSIVE_INFLIGHT=1
      fi
    else
      NEXT_PENDING+=("$gate_id")
    fi
  done
  PENDING=("${NEXT_PENDING[@]+"${NEXT_PENDING[@]}"}")
  if [ "$INFLIGHT" -eq 0 ]; then
    break
  fi
  wait -n || true
  INFLIGHT=$((INFLIGHT - 1))
  if [ "$EXCLUSIVE_INFLIGHT" -eq 1 ]; then
    EXCLUSIVE_INFLIGHT=0
  fi
done
wait || true

# Fail closed: every gate in the canonical order must have produced a record.
for gate_id in "${GATE_ORDER[@]}"; do
  if [ ! -f "${RESULTS_DIR}/${gate_id}.json" ]; then
    python3 "$LIB_PY" emit "$RESULTS_DIR" "$gate_id" fail 1 0 "$CFG_GATE_BUDGET_S" local 0 1 E_CRASH \
      "Gate ${gate_id}: gate did not produce a result record" || true
  fi
done

TOTAL_T1="$(date +%s.%N)"
TOTAL_ELAPSED="$(awk -v a="$TOTAL_T0" -v b="$TOTAL_T1" 'BEGIN { printf "%.3f", (b - a) }')"
ORDER_CSV="$(IFS=,; echo "${GATE_ORDER[*]}")"
FINAL_RC=0
ensure_runner_state
if [ ! -f "$CFG_JSON_PATH" ]; then
  echo "E_CONFIG: runner config vanished from scratch dir before finalize" >&2
  exit 3
fi
FINAL_OUT="$(python3 "$LIB_PY" finalize \
  --results-dir "$RESULTS_DIR" \
  --config-json "$CFG_JSON_PATH" \
  --order "$ORDER_CSV" \
  --total-elapsed "$TOTAL_ELAPSED" \
  --net-mode "$NET_MODE" \
  --out-summary "$RUN_JSON" \
  --out-jsonl "$RUN_JSONL" \
  --out-manifest "$RUN_MANIFEST" \
  --out-history "$RUN_HISTORY" \
  --root "$ROOT_DIR" \
  --artifact-dir "$REG_TMP" \
  --gate-logs-dir "$OUT_DIR")" || FINAL_RC=$?

for gate_id in "${GATE_ORDER[@]}"; do
  [ -f "${OUT_DIR}/${gate_id}.log" ] && cat "${OUT_DIR}/${gate_id}.log"
done

mkdir -p "${ARCHIVE_DIR}/gate_logs"
cp -f "${OUT_DIR}"/*.log "${ARCHIVE_DIR}/gate_logs/" 2>/dev/null || true

echo "=== Regression Eval Summary: $(python3 -c "import json;d=json.load(open('$RUN_JSON'));print(d['totals']['passed'],'passed,',d['totals']['failed'],'failed')" 2>/dev/null || echo "unknown") ==="
echo "    mode=$NET_MODE config_fp=$CFG_FINGERPRINT workers=$CFG_WORKERS elapsed=${TOTAL_ELAPSED}s digest=$(python3 -c "import json;print(json.load(open('$RUN_JSON'))['digest'])" 2>/dev/null || echo unknown)"
echo "    summary=$RUN_JSON manifest=$RUN_MANIFEST gates_jsonl=$RUN_JSONL history=$RUN_HISTORY"
exit "$FINAL_RC"

