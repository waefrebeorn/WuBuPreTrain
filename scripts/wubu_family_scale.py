#!/usr/bin/env python3
"""Unified ~ WuBu ~ model-family scaling driver and SHA-256 manifest generator.

Grows or shrinks any self-describing ``.wubu`` base checkpoint to data-driven
compute/memory tiers using the physics-bounded morphisms exposed by
``wubu_fast --family-scale``.  Each tier is materialized from the base
checkpoint, independently evaluated, and recorded in a SHA-256 provenance
manifest together with an exact parameter / estimated FLOP / estimated VRAM /
measured BPC / logits-parity table.

The driver never edits the ``-o`` output path in place: checkpoints are written
to a work directory first, validated, then atomically renamed into place.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import wubu_ckpt_tool as ckpt_tool  # noqa: E402

TARGET_SCHEMA = "wubu.family.targets"
MANIFEST_SCHEMA = "wubu.family.scale.manifest"
REPORT_SCHEMA = "wubu.family.scale.report"
MIB = 1024.0 * 1024.0

EVAL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
    r"\s+max_bn2=([0-9.]+)"
)
EVAL_HEAD_RE = re.compile(
    r"params=(\d+) \((\d+)L, d=(\d+), H=(\d+), ff=(\d+), ctx=(\d+)(?: win=\d+)?\)"
)

ARCH_KEYS = (
    "n_layers", "d_model", "n_heads", "d_ff", "vocab_size", "ctx_len",
    "euclidean_mode", "n_loops", "attn_window", "mla_rank", "mla_rope_dim",
    "delta_mem", "delta_rank", "delta_slow_mix", "tie_embeddings",
    "bigram_emb", "ngram_buckets", "patch_size", "patch_mode",
    "patch_ctx_scale", "mtp_steps", "mtp_tie_head", "mtp_seq",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def atomic_replace(src: Path, dst: Path) -> None:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst)


def derive_arch_config(info: dict) -> dict:
    kv = info.get("kv", {})
    out = {}
    for key in ARCH_KEYS:
        if key in kv:
            out[key] = kv[key]
    out.setdefault("n_loops", 1)
    out.setdefault("attn_window", 0)
    out.setdefault("mla_rank", 0)
    out.setdefault("mla_rope_dim", 0)
    out.setdefault("delta_mem", 0)
    out.setdefault("delta_rank", 0)
    out.setdefault("tie_embeddings", 0)
    out.setdefault("patch_size", 1)
    out.setdefault("patch_mode", 0)
    out.setdefault("vocab_size", 256)
    out.setdefault("ctx_len", 1)
    out.setdefault("n_heads", 1)
    return out


def param_count_from_info(info: dict) -> int:
    total = 0
    for tensor in info.get("tensors", []):
        name = str(tensor.get("name", ""))
        if name.startswith("opt.") or name.startswith("ema."):
            continue
        total += int(tensor.get("n_elems", 0))
    return total


def inspect_checkpoint(path: Path) -> dict:
    info = ckpt_tool.parse_wubu_checkpoint(str(path), load_tensor_data=False)
    if not info.get("healthy"):
        raise RuntimeError(
            "checkpoint is unhealthy: %s (errors=%s)" % (path, info.get("errors"))
        )
    arch = derive_arch_config(info)
    params = param_count_from_info(info)
    return {
        "path": str(path.resolve()),
        "file": path.name,
        "file_size": int(info["file_size"]),
        "sha256": info["sha256"],
        "tensor_manifest_sha256": info.get("tensor_manifest_sha256"),
        "fnv1a": info.get("fnv1a_stored"),
        "healthy": True,
        "params": params,
        "arch": arch,
        "curvatures": info.get("kv", {}).get("curvatures", []),
        "step": int(info.get("step") or 0),
        "tokens_seen": int(info.get("tokens_seen") or 0),
    }


def estimate_flops_per_token(arch: dict) -> dict:
    """Deterministic dominant-matmul FLOPs estimate from the checkpoint config.

    This includes linear projections, FFN gate/up/down, local/global attention
    score matmuls, recurrent DeltaNet projections where enabled, the LM head
    projection, and active loop depth.  Elementwise geometry/rmsnorm ops are
    intentionally excluded and documented as estimate caveats.
    """
    D = int(arch.get("d_model", 0))
    F = int(arch.get("d_ff", 0))
    L = int(arch.get("n_layers", 0))
    V = int(arch.get("vocab_size", 256))
    H = max(1, int(arch.get("n_heads", 1)))
    T = max(1, int(arch.get("ctx_len", 1)))
    K = max(1, int(arch.get("n_loops", 1)))

    layer = 0
    layer += 2 * D * D        # w_in
    layer += 2 * D * D        # w_decay
    layer += 2 * D * D        # w_out
    layer += 6 * D * F        # w_gate, w_up, w_down
    layer += 8 * D            # causal byte convolution
    attn_window = int(arch.get("attn_window", 0))
    if attn_window > 0:
        layer += 8 * D * D    # q, k, v, o projections
        window = min(T, attn_window)
        layer += 4 * D * window  # qk^T + weighted values
        mla_rank = int(arch.get("mla_rank", 0))
        if mla_rank > 0:
            rope = int(arch.get("mla_rope_dim", 0)) or max(1, mla_rank // 2)
            layer += 2 * (mla_rank * D + D * mla_rank + D * mla_rank + rope * D)
    if int(arch.get("delta_mem", 0)):
        rank = int(arch.get("delta_rank", 0)) or max(1, D // H)
        rank = min(32, rank)
        dr = H * rank
        layer += 2 * (4 * dr * D + D * dr)
    if int(arch.get("per_head_curv", 0)):
        layer += 2 * H
    lm_head = 2 * D * V
    if int(arch.get("tie_embeddings", 0)):
        lm_head //= 2
    forward = K * L * layer + lm_head
    return {
        "flops_per_token_forward": int(forward),
        "flops_per_token_train_step": int(forward * 3),
        "assumptions": {
            "loop_depth": K,
            "attention_window_effective": min(T, attn_window) if attn_window > 0 else 0,
            "excludes": "elementwise hyperbolic geometry, RMSNorm, softmax, sampling",
        },
    }


def estimate_memory(arch: dict, params: int, memory_model: dict) -> dict:
    bpp = float(memory_model.get("bytes_per_parameter", 4.0))
    overhead_mb = float(memory_model.get("runtime_overhead_mb", 0.0))
    acts = float(memory_model.get("activation_tensors_per_layer", 8.0))
    D = int(arch.get("d_model", 0))
    F = int(arch.get("d_ff", 0))
    L = int(arch.get("n_layers", 0))
    H = max(1, int(arch.get("n_heads", 1)))
    T = max(1, int(arch.get("ctx_len", 1)))
    weights = params * bpp
    state = 0.0
    attn_window = int(arch.get("attn_window", 0))
    if attn_window > 0:
        mla_rank = int(arch.get("mla_rank", 0))
        if mla_rank > 0:
            rope = int(arch.get("mla_rope_dim", 0)) or max(1, mla_rank // 2)
            per_token = mla_rank + rope
        else:
            per_token = 2 * D
        state += L * T * per_token * bpp
    else:
        state += 2 * D * bpp
    if int(arch.get("delta_mem", 0)):
        rank = int(arch.get("delta_rank", 0)) or max(1, D // H)
        state += H * min(32, rank) * min(32, rank) * bpp
    if int(arch.get("patch_size", 1)) > 1 or int(arch.get("patch_mode", 0)):
        P = int(arch.get("patch_size", 1)) or 1
        if int(arch.get("patch_mode", 0)):
            P = max(P, 2)
        state += 4 * P * D * bpp
    activations = L * T * (D + F) * bpp * acts
    inference_bytes = weights + state + activations
    # Training keeps weights + gradients + two AdamW moments (4 copies total).
    train_bytes = 4.0 * weights + state + 2.0 * activations
    return {
        "weights_bytes": int(weights),
        "weights_mb": round(weights / MIB, 6),
        "recurrent_state_mb": round(state / MIB, 6),
        "activation_estimate_mb": round(activations / MIB, 6),
        "estimated_inference_vram_mb": round(inference_bytes / MIB + overhead_mb, 6),
        "estimated_training_vram_mb": round(train_bytes / MIB + overhead_mb, 6),
    }


def parse_eval_output(text: str) -> dict:
    out = {}
    match = EVAL_RE.search(text)
    if match:
        out.update({
            "val_tokens": int(match.group(1)),
            "loss": float(match.group(2)),
            "bpc": float(match.group(3)),
            "ppl": float(match.group(4)),
            "max_bn2": float(match.group(5)),
        })
    head = EVAL_HEAD_RE.search(text)
    if head:
        out.update({
            "eval_params": int(head.group(1)),
            "n_layers": int(head.group(2)),
            "d_model": int(head.group(3)),
            "n_heads": int(head.group(4)),
            "d_ff": int(head.group(5)),
            "ctx_len": int(head.group(6)),
        })
    return out


def run_subprocess(cmd, timeout):
    started = time.monotonic()
    proc = subprocess.run(
        cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout
    )
    elapsed = time.monotonic() - started
    return proc.returncode, proc.stdout, proc.stderr, elapsed


def run_eval(binary: str, checkpoint: Path, val_path: Path, timeout: int) -> dict:
    cmd = [binary, "--eval", str(checkpoint), "--val", str(val_path)]
    rc, out, err, elapsed = run_subprocess(cmd, timeout)
    parsed = parse_eval_output(out + "\n" + err)
    parsed.update({
        "returncode": rc,
        "elapsed_seconds": round(elapsed, 3),
        "command": cmd,
    })
    if rc != 0 or "bpc" not in parsed:
        parsed["error"] = (err or out)[-2000:]
    return parsed


def load_targets(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    if cfg.get("schema") != TARGET_SCHEMA:
        raise SystemExit("ERROR: target config schema must be %r" % TARGET_SCHEMA)
    if not isinstance(cfg.get("targets"), list) or not cfg["targets"]:
        raise SystemExit("ERROR: target config has no targets")
    return cfg


def target_param_budget(target: dict, cfg: dict, base_flops: dict,
                        base_params: int) -> tuple:
    """Resolve an explicit or budget-derived target parameter count."""
    if target.get("target_params"):
        return int(target["target_params"]), "explicit"
    if target.get("target_layers") or target.get("target_ff") or target.get("target_loops"):
        return 0, "explicit_dimensions"
    budgets = []
    memory_model = cfg.get("memory_model", {})
    if target.get("memory_budget_mb"):
        avail = max(0.0, float(target["memory_budget_mb"]) - float(
            memory_model.get("runtime_overhead_mb", 0.0)))
        fraction = float(memory_model.get("weights_fraction_for_budget_solve", 1.0))
        bpp = float(memory_model.get("bytes_per_parameter", 4.0))
        budgets.append(int(avail * MIB * fraction / max(bpp, 1e-9)))
    if target.get("flops_budget_per_token"):
        base_f = max(1.0, float(base_flops["flops_per_token_forward"]))
        per_param = base_f / max(1.0, float(base_params))
        budgets.append(int(float(target["flops_budget_per_token"]) / per_param))
    if budgets:
        return max(1, min(budgets)), "derived_from_budget"
    return 0, "unset"


def build_family_command(binary: str, base_path: Path, out_path: Path, val_path: Path,
                         target: dict, target_params: int, cfg: dict,
                         override: dict, report_path: Path) -> list:
    defaults = dict(cfg.get("defaults", {}))
    defaults.update({k: v for k, v in override.items() if v is not None})
    cmd = [
        binary, "--family-scale",
        "--load", str(base_path),
        "--save", str(out_path),
        "--val", str(val_path),
        "--family-report", str(report_path),
        "--scale-max-bpc-delta", str(defaults.get("scale_max_bpc_delta", 0.05)),
        "--scale-energy-floor", str(defaults.get("scale_energy_floor", 0.99)),
        "--scale-interior-bound", str(defaults.get("scale_interior_bound", 0.80)),
        "--scale-min-d-ff", str(defaults.get("scale_min_d_ff", 64)),
        "--scale-ffn-step", str(defaults.get("scale_ffn_step", 16)),
        "--family-tolerance", str(defaults.get("family_tolerance", 0.05)),
    ]
    if target_params:
        cmd += ["--family-target-params", str(int(target_params))]
    for key, flag in (
        ("target_layers", "--family-target-layers"),
        ("target_ff", "--family-target-ff"),
        ("target_loops", "--family-target-loops"),
    ):
        if target.get(key):
            cmd += [flag, str(int(target[key]))]
    return cmd


def checkpoint_row(name: str, label: str, status: str, info: dict, metrics: dict,
                   cfg: dict, memory_model: dict, target: dict) -> dict:
    arch = info["arch"]
    flops = estimate_flops_per_token(arch)
    mem = estimate_memory(arch, info["params"], memory_model)
    bpc = metrics.get("bpc")
    max_bn2 = metrics.get("max_bn2")
    memory_budget = target.get("memory_budget_mb")
    flops_budget = target.get("flops_budget_per_token")
    budget_ok = True
    if memory_budget is not None:
        budget_ok = budget_ok and mem["estimated_inference_vram_mb"] <= float(memory_budget)
    if flops_budget is not None:
        budget_ok = budget_ok and flops["flops_per_token_forward"] <= float(flops_budget)
    row = {
        "name": name,
        "label": label,
        "status": status,
        "checkpoint": info["file"],
        "sha256": info["sha256"],
        "n_layers": int(arch.get("n_layers", 0)),
        "d_model": int(arch.get("d_model", 0)),
        "n_heads": int(arch.get("n_heads", 0)),
        "d_ff": int(arch.get("d_ff", 0)),
        "ctx_len": int(arch.get("ctx_len", 0)),
        "n_loops": int(arch.get("n_loops", 1) or 1),
        "params": int(info["params"]),
        "weights_mb": mem["weights_mb"],
        "estimated_inference_vram_mb": mem["estimated_inference_vram_mb"],
        "estimated_training_vram_mb": mem["estimated_training_vram_mb"],
        "flops_per_token_forward_estimate": flops["flops_per_token_forward"],
        "flops_per_token_train_estimate": flops["flops_per_token_train_step"],
        "memory_budget_mb": memory_budget,
        "flops_budget_per_token": flops_budget,
        "budget_ok": budget_ok,
        "bpc": bpc,
        "max_bn2": max_bn2,
        "growth_logits_max_abs": metrics.get("growth_logits_max_abs"),
        "reload_logits_max_abs": metrics.get("reload_logits_max_abs"),
        "reload_bpc_delta": metrics.get("reload_bpc_delta"),
        "tolerance": float(cfg.get("defaults", {}).get("family_tolerance", 0.05)),
    }
    return row


def process_target(binary: str, base_path: Path, base_info: dict, val_path: Path,
                   cfg: dict, target: dict, out_dir: Path, work_dir: Path,
                   override: dict, do_roundtrip: bool, keep_roundtrip: bool,
                   timeout: int) -> dict:
    name = target["name"]
    label = target.get("label", name)
    memory_model = cfg.get("memory_model", {})
    base_flops = estimate_flops_per_token(base_info["arch"])
    target_params, target_source = target_param_budget(
        target, cfg, base_flops, base_info["params"]
    )
    entry = {
        "name": name,
        "label": label,
        "tier": target.get("tier", "custom"),
        "description": target.get("description", ""),
        "status": "pending",
        "target": dict(target),
        "target_params_resolved": target_params,
        "target_params_source": target_source,
        "parent_sha256": base_info["sha256"],
    }
    if target_params == 0 and not (
        target.get("target_layers") or target.get("target_ff") or target.get("target_loops")
    ):
        entry["status"] = "skipped"
        entry["reason"] = "no target_params, target dimensions, or usable budget"
        return entry

    tmp_ckpt = work_dir / ("%s.scaled.tmp.wubu" % name)
    report_path = work_dir / ("%s.scale.report.json" % name)
    for stale in (tmp_ckpt, report_path):
        try:
            stale.unlink()
        except FileNotFoundError:
            pass
    cmd = build_family_command(
        binary, base_path, tmp_ckpt, val_path, target, target_params,
        cfg, override, report_path
    )
    rc, out, err, elapsed = run_subprocess(cmd, timeout)
    entry["wubu_fast_command"] = cmd
    entry["wubu_fast_elapsed_seconds"] = round(elapsed, 3)
    entry["wubu_fast_returncode"] = rc

    report = {}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError:
            report = {}
    entry["scale_report"] = report
    if rc != 0 or not report.get("ok") or not tmp_ckpt.exists():
        entry["status"] = "failed"
        entry["error"] = (report.get("error") or (err or out)[-2000:] or
                          "wubu_fast family-scale failed rc=%d" % rc)
        return entry

    try:
        tmp_info = inspect_checkpoint(tmp_ckpt)
    except RuntimeError as exc:
        entry["status"] = "failed"
        entry["error"] = str(exc)
        return entry
    eval_res = run_eval(binary, tmp_ckpt, val_path, timeout)
    entry["eval"] = eval_res
    interior_limit = float(override.get("scale_interior_bound") or
                           cfg.get("defaults", {}).get("scale_interior_bound", 0.80))
    hard_bn2_limit = float(cfg.get("defaults", {}).get("max_bn2_limit", 0.85))
    interior_limit = min(interior_limit, hard_bn2_limit)
    checks = {
        "wubu_fast_ok": rc == 0 and report.get("ok") is True,
        "checkpoint_healthy": bool(tmp_info.get("healthy")),
        "eval_ok": eval_res.get("returncode") == 0 and "bpc" in eval_res,
        "finite": bool(report.get("finite")),
        "interior_ok": bool(report.get("interior_ok")) and
                       float(report.get("max_bn2_after", 99.0)) < interior_limit,
        "bpc_guard_ok": bool(report.get("bpc_guard_ok")),
        "growth_parity_ok": bool(report.get("growth_parity_ok")),
        "reload_ok": bool(report.get("reload_ok")),
        "within_tolerance": bool(report.get("plan", {}).get("within_tolerance", True)),
    }
    eval_bpc = eval_res.get("bpc")
    eval_bn2 = eval_res.get("max_bn2")
    if eval_bn2 is not None:
        checks["eval_bn2_below_limit"] = float(eval_bn2) < interior_limit
    else:
        checks["eval_bn2_below_limit"] = False
    entry["checks"] = checks

    final_ckpt = out_dir / ("%s.wubu" % name)
    metrics = {
        "bpc": eval_bpc if eval_bpc is not None else report.get("bpc_after"),
        "max_bn2": eval_bn2 if eval_bn2 is not None else report.get("max_bn2_after"),
        "growth_logits_max_abs": report.get("growth_logits_max_abs"),
        "reload_logits_max_abs": report.get("reload_logits_max_abs"),
        "reload_bpc_delta": report.get("reload_bpc_delta"),
    }
    row = checkpoint_row(name, label, "materialized", tmp_info, metrics,
                         cfg, memory_model, target)
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        entry["status"] = "failed"
        entry["error"] = "checks failed: " + ", ".join(failed)
        entry["row"] = row
        return entry

    atomic_replace(tmp_ckpt, final_ckpt)
    final_info = inspect_checkpoint(final_ckpt)
    entry["status"] = "materialized"
    entry["output"] = {
        "path": str(final_ckpt.resolve()),
        "file": final_ckpt.name,
        "file_size": final_info["file_size"],
        "sha256": final_info["sha256"],
        "tensor_manifest_sha256": final_info["tensor_manifest_sha256"],
        "params": final_info["params"],
        "parent_sha256": base_info["sha256"],
    }
    entry["metrics"] = {
        "params": final_info["params"],
        "params_before": base_info["params"],
        "param_ratio": round(final_info["params"] / max(1, base_info["params"]), 6),
        "bpc_before": report.get("bpc_before"),
        "bpc_after": report.get("bpc_after"),
        "bpc_delta": report.get("bpc_delta"),
        "max_bn2_before": report.get("max_bn2_before"),
        "max_bn2_after": report.get("max_bn2_after"),
        "effective_rank_before": report.get("effective_rank_before"),
        "effective_rank_after": report.get("effective_rank_after"),
        "null_space_before": report.get("null_space_before"),
        "null_space_after": report.get("null_space_after"),
        "growth_logits_max_abs": report.get("growth_logits_max_abs"),
        "reload_logits_max_abs": report.get("reload_logits_max_abs"),
        "reload_bpc_delta": report.get("reload_bpc_delta"),
    }
    row = checkpoint_row(name, label, "materialized", final_info, metrics,
                         cfg, memory_model, target)
    entry["row"] = row

    if do_roundtrip:
        base_arch = base_info["arch"]
        rt_target = {
            "target_layers": int(base_arch.get("n_layers", 1)),
            "target_ff": int(base_arch.get("d_ff", 8)),
            "target_loops": int(base_arch.get("n_loops", 1) or 1),
        }
        rt_tmp = work_dir / ("%s.roundtrip.tmp.wubu" % name)
        rt_report_path = work_dir / ("%s.roundtrip.report.json" % name)
        rt_cmd = build_family_command(
            binary, final_ckpt, rt_tmp, val_path, rt_target, 0,
            cfg, override, rt_report_path
        )
        rt_rc, rt_out, rt_err, rt_elapsed = run_subprocess(rt_cmd, timeout)
        rt_report = {}
        if rt_report_path.exists():
            try:
                rt_report = json.loads(rt_report_path.read_text(encoding="utf-8"))
            except ValueError:
                rt_report = {}
        rt_checks = {
            "wubu_fast_ok": rt_rc == 0 and rt_report.get("ok") is True,
            "params_restored": rt_report.get("params_after") == base_info["params"],
            "finite": bool(rt_report.get("finite")),
            "interior_ok": bool(rt_report.get("interior_ok")) and
                           float(rt_report.get("max_bn2_after", 99.0)) < interior_limit,
            "bpc_guard_ok": bool(rt_report.get("bpc_guard_ok")),
            "reload_ok": bool(rt_report.get("reload_ok")),
        }
        rt_entry = {
            "command": rt_cmd,
            "elapsed_seconds": round(rt_elapsed, 3),
            "returncode": rt_rc,
            "report": rt_report,
            "checks": rt_checks,
            "ok": all(rt_checks.values()),
        }
        if rt_tmp.exists() and keep_roundtrip:
            rt_keep = out_dir / ("%s.roundtrip.wubu" % name)
            atomic_replace(rt_tmp, rt_keep)
            rt_entry["kept_checkpoint"] = str(rt_keep.resolve())
            rt_entry["kept_sha256"] = sha256_file(rt_keep)
        elif rt_tmp.exists():
            try:
                rt_tmp.unlink()
            except OSError:
                pass
        entry["roundtrip"] = rt_entry
        if not rt_entry["ok"]:
            entry["status"] = "roundtrip_failed"
            entry["error"] = "roundtrip checks failed: " + ", ".join(
                key for key, value in rt_checks.items() if not value
            )
    return entry


def csv_text(rows) -> str:
    if not rows:
        return ""
    fields = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        clean = {}
        for key, value in row.items():
            if isinstance(value, float):
                clean[key] = "%.8g" % value
            else:
                clean[key] = value
        writer.writerow(clean)
    return buf.getvalue()


def markdown_table(rows) -> str:
    if not rows:
        return ""
    fields = list(rows[0].keys())
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        values = []
        for key in fields:
            value = row.get(key)
            if isinstance(value, float):
                values.append("%.6g" % value)
            elif value is None:
                values.append("-")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Scale a WuBu base checkpoint across data-driven family tiers."
    )
    parser.add_argument("--base", required=True, help="base .wubu checkpoint")
    parser.add_argument("--val", required=True, help="validation/calibration text")
    parser.add_argument("--bin", default="./wubu_fast", help="wubu_fast binary")
    parser.add_argument("--targets", default="research/wubu_family_targets.json",
                        help="family target JSON config")
    parser.add_argument("--only", default="",
                        help="comma-separated target names to materialize")
    parser.add_argument("--out-dir", default="checkpoints/family",
                        help="directory for generated checkpoints and tables")
    parser.add_argument("--manifest", default="",
                        help="manifest path (default: <out-dir>/family_manifest.json)")
    parser.add_argument("--table", default="",
                        help="CSV table path (default: <out-dir>/family_table.csv)")
    parser.add_argument("--markdown", default="",
                        help="Markdown table path (default: <out-dir>/family_table.md)")
    parser.add_argument("--work-dir", default="",
                        help="scratch directory for staged checkpoints")
    parser.add_argument("--max-target-params", type=int, default=None,
                        help="skip default-selected tiers larger than this budget")
    parser.add_argument("--roundtrip", action="store_true",
                        help="scale each target back to the base dimensions")
    parser.add_argument("--keep-roundtrip", action="store_true",
                        help="keep round-trip checkpoints in --out-dir")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="per-command timeout in seconds")
    for flag in ("scale-max-bpc-delta", "scale-energy-floor",
                 "scale-interior-bound", "scale-min-d-ff", "scale-ffn-step",
                 "family-tolerance"):
        parser.add_argument("--%s" % flag, type=float, default=None)
    args = parser.parse_args(argv)

    binary = str(Path(args.bin).resolve())
    if not Path(binary).is_file() or not os.access(binary, os.X_OK):
        print("ERROR: wubu_fast binary not found/executable: %s" % binary, file=sys.stderr)
        return 2

    base_path = Path(args.base).resolve()
    val_path = Path(args.val).resolve()
    targets_path = Path(args.targets)
    if not targets_path.is_absolute():
        targets_path = (REPO_ROOT / targets_path).resolve()
    if not base_path.is_file():
        print("ERROR: base checkpoint missing: %s" % base_path, file=sys.stderr)
        return 2
    if not val_path.is_file():
        print("ERROR: validation data missing: %s" % val_path, file=sys.stderr)
        return 2
    if not targets_path.is_file():
        print("ERROR: target config missing: %s" % targets_path, file=sys.stderr)
        return 2

    cfg = load_targets(targets_path)
    base_info = inspect_checkpoint(base_path)
    base_eval = run_eval(binary, base_path, val_path, args.timeout)
    base_flops = estimate_flops_per_token(base_info["arch"])

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(
        tempfile.mkdtemp(prefix="wubu_family_scale_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    override = {
        "scale_max_bpc_delta": args.scale_max_bpc_delta,
        "scale_energy_floor": args.scale_energy_floor,
        "scale_interior_bound": args.scale_interior_bound,
        "scale_min_d_ff": args.scale_min_d_ff,
        "scale_ffn_step": args.scale_ffn_step,
        "family_tolerance": args.family_tolerance,
    }
    only = [item.strip() for item in args.only.split(",") if item.strip()]
    known = {target["name"] for target in cfg["targets"]}
    unknown = [name for name in only if name not in known]
    if unknown:
        print("ERROR: unknown target(s): %s" % ", ".join(unknown), file=sys.stderr)
        return 2
    max_target = args.max_target_params
    if max_target is None:
        max_target = cfg.get("default_materialize_limit_params")

    entries = []
    table_rows = [
        checkpoint_row(
            "base", "Base checkpoint", "base", base_info,
            {
                "bpc": base_eval.get("bpc"),
                "max_bn2": base_eval.get("max_bn2"),
                "growth_logits_max_abs": 0.0,
                "reload_logits_max_abs": 0.0,
                "reload_bpc_delta": 0.0,
            },
            cfg, cfg.get("memory_model", {}), {}
        )
    ]

    for target in cfg["targets"]:
        name = target["name"]
        if only and name not in only:
            continue
        if not only and max_target and int(target.get("target_params", 0)) > int(max_target) \
                and not (target.get("target_layers") or target.get("target_ff") or
                         target.get("target_loops")):
            entries.append({
                "name": name,
                "label": target.get("label", name),
                "tier": target.get("tier", "custom"),
                "status": "skipped",
                "reason": "target_params %s exceeds max_materialize_limit_params %s" % (
                    target.get("target_params"), max_target),
                "target": dict(target),
                "parent_sha256": base_info["sha256"],
            })
            print("[family] skipping %s (params %s > limit %s)" % (
                name, target.get("target_params"), max_target), file=sys.stderr)
            continue
        print("[family] scaling %s ..." % name, file=sys.stderr)
        entry = process_target(
            binary, base_path, base_info, val_path, cfg, target,
            out_dir, work_dir, override, args.roundtrip,
            args.keep_roundtrip, args.timeout
        )
        entries.append(entry)
        if entry.get("row"):
            table_rows.append(entry["row"])
        print("[family] %s -> %s params=%s bpc=%s max_bn2=%s" % (
            name, entry.get("status"),
            entry.get("row", {}).get("params"),
            entry.get("row", {}).get("bpc"),
            entry.get("row", {}).get("max_bn2"),
        ), file=sys.stderr)

    manifest_path = Path(args.manifest).resolve() if args.manifest else (
        out_dir / "family_manifest.json")
    table_path = Path(args.table).resolve() if args.table else (
        out_dir / "family_table.csv")
    md_path = Path(args.markdown).resolve() if args.markdown else (
        out_dir / "family_table.md")

    failed = [entry for entry in entries if entry.get("status") not in
              ("materialized", "skipped")]
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "scripts/wubu_family_scale.py",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "base": {
            "path": base_info["path"],
            "file": base_info["file"],
            "file_size": base_info["file_size"],
            "sha256": base_info["sha256"],
            "tensor_manifest_sha256": base_info["tensor_manifest_sha256"],
            "fnv1a": base_info["fnv1a"],
            "healthy": base_info["healthy"],
            "params": base_info["params"],
            "arch": base_info["arch"],
            "curvatures": base_info["curvatures"],
            "step": base_info["step"],
            "tokens_seen": base_info["tokens_seen"],
            "eval": base_eval,
            "flops": base_flops,
            "memory": estimate_memory(
                base_info["arch"], base_info["params"],
                cfg.get("memory_model", {})
            ),
        },
        "targets_config": {
            "path": str(targets_path),
            "sha256": sha256_file(targets_path),
            "defaults": cfg.get("defaults", {}),
            "memory_model": cfg.get("memory_model", {}),
        },
        "entries": entries,
        "table": {
            "columns": list(table_rows[0].keys()) if table_rows else [],
            "rows": table_rows,
        },
        "totals": {
            "selected": len(entries),
            "materialized": sum(e.get("status") == "materialized" for e in entries),
            "skipped": sum(e.get("status") == "skipped" for e in entries),
            "failed": len(failed),
        },
        "caveats": [
            "Parameter counts and SHA-256 hashes are exact for the emitted checkpoints.",
            "FLOPs and VRAM are deterministic estimates from the self-describing architecture; see memory_model.notes.",
            "Sub-1B CPU runs validate the scaling mechanics, not frontier language quality.",
            "A scaled checkpoint inherits the quality ceiling of its base checkpoint; capacity expansion is not new pretraining.",
        ],
    }

    atomic_write_text(table_path, csv_text(table_rows))
    atomic_write_text(md_path, markdown_table(table_rows))
    atomic_write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    atomic_write_text(str(manifest_path) + ".sha256",
                      "%s  %s\n" % (manifest_sha, manifest_path.name))

    print("wrote %s" % manifest_path)
    print("wrote %s" % table_path)
    print("wrote %s" % md_path)
    if failed:
        print("ERROR: %d target(s) failed" % len(failed), file=sys.stderr)
        return 1
    if not args.work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
