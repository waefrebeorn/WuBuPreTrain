#!/usr/bin/env bash
# WuBu public-header isolation gate.
#
# Single source of truth for the header list and the safety/regression gate
# list (the embedded manifest). For every public include/wubu_*.h we compile an
# isolated translation unit (-std=c11 -Wall -Wextra -Werror) and also keep the
# historical check that all headers compile together in one C11 TU.
#
# Modes:
#   (default)            verify manifest, compile each header standalone + all together
#   --manifest           print the canonical manifest JSON
#   --verify-manifest    verify manifest matches include/ and the regression script
#   --self-test          boundary / fuzz / malformed-fixture / differential self-test
#   --json               emit a compact machine-readable result document
#   --archive PATH       write a replayable run archive
#   --replay PATH        re-run and compare against a previous archive
#
# Exit codes are deterministic: 0 ok, 10 header-manifest drift, 11 gate-manifest
# drift, 12 standalone header compile failure, 13 combined TU failure,
# 14 malformed input / self-test failure, 15 artifact budget exceeded,
# 16 invalid config.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export WUBU_REPO_ROOT="$ROOT_DIR"
cd "$ROOT_DIR"

exec python3 - "$@" <<'WUBU_HEADER_GATE_PY'
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("WUBU_REPO_ROOT", os.getcwd())).resolve()
INCLUDE_DIR = ROOT / "include"
REGRESSION_SCRIPT = ROOT / "scripts" / "wubu_regression_eval.sh"

MANIFEST_SCHEMA = "wubu-header-gate-manifest"
RESULT_SCHEMA = "wubu-header-gate-result"
ARCHIVE_SCHEMA = "wubu-header-gate-archive"

EXIT_OK = 0
EXIT_HEADER_MANIFEST_DRIFT = 10
EXIT_GATE_MANIFEST_DRIFT = 11
EXIT_HEADER_COMPILE_FAILED = 12
EXIT_COMBINED_TU_FAILED = 13
EXIT_MALFORMED_INPUT = 14
EXIT_BUDGET_EXCEEDED = 15
EXIT_INVALID_CONFIG = 16

CC_FLAGS = ("-std=c11", "-Wall", "-Wextra", "-Werror")
STDERR_TAIL_BYTES = 2048

# One manifest feeds both the header isolation gate and scripts/safety_check.sh.
MANIFEST = {
    "schema": MANIFEST_SCHEMA,
    "headers": [
        "wubu_aether_sync.h",
        "wubu_ball_attn.h",
        "wubu_ball_linsep.h",
        "wubu_ball_lora.h",
        "wubu_ball_memory.h",
        "wubu_ball_moe.h",
        "wubu_ball_moe_ffn.h",
        "wubu_ball_ssm.h",
        "wubu_ball_ttc.h",
        "wubu_bands.h",
        "wubu_bench.h",
        "wubu_bitball.h",
        "wubu_block_probe.h",
        "wubu_byte_patch.h",
        "wubu_cabac.h",
        "wubu_cli_wiring.h",
        "wubu_codec.h",
        "wubu_complex_block.h",
        "wubu_continual_train.h",
        "wubu_curriculum.h",
        "wubu_curv_moe.h",
        "wubu_curv_router.h",
        "wubu_elastic_loop.h",
        "wubu_euclidparam.h",
        "wubu_f16_bits.h",
        "wubu_fastgemm.h",
        "wubu_fastpath.h",
        "wubu_flex_infer.h",
        "wubu_flex_train.h",
        "wubu_geo_audit.h",
        "wubu_hebb_mem.h",
        "wubu_hive.h",
        "wubu_hive_mesh.h",
        "wubu_hpq.h",
        "wubu_huginn.h",
        "wubu_hyp_kv.h",
        "wubu_hyper_rl.h",
        "wubu_ingest.h",
        "wubu_kernels.h",
        "wubu_kodak.h",
        "wubu_kv_recall.h",
        "wubu_kvfs.h",
        "wubu_kvfs_pager.h",
        "wubu_live_rl.h",
        "wubu_llb.h",
        "wubu_loxorel.h",
        "wubu_model.h",
        "wubu_mother_seed_live.h",
        "wubu_mp2s.h",
        "wubu_multihop.h",
        "wubu_nemo_data.h",
        "wubu_nemo_guard_eval.h",
        "wubu_nemo_gym.h",
        "wubu_nemo_opt.h",
        "wubu_nemo_speech.h",
        "wubu_nest_boundary.h",
        "wubu_nest_desc.h",
        "wubu_nest_merge.h",
        "wubu_nest_rot.h",
        "wubu_omni.h",
        "wubu_omni_canvas.h",
        "wubu_omni_reason.h",
        "wubu_omni_systems.h",
        "wubu_omni_unify.h",
        "wubu_omni_world.h",
        "wubu_opt.h",
        "wubu_os.h",
        "wubu_os_agent.h",
        "wubu_os_approval_bind.h",
        "wubu_os_audit_log.h",
        "wubu_os_cap_delegate.h",
        "wubu_os_chmod.h",
        "wubu_os_config_integrity.h",
        "wubu_os_core_dump.h",
        "wubu_os_create_mode.h",
        "wubu_os_cwd.h",
        "wubu_os_driver_desc.h",
        "wubu_os_effect_outbox.h",
        "wubu_os_effect_txn.h",
        "wubu_os_egress.h",
        "wubu_os_env_sanitize.h",
        "wubu_os_error_channel.h",
        "wubu_os_exec_allow.h",
        "wubu_os_fd_inherit.h",
        "wubu_os_fd_table.h",
        "wubu_os_fetched.h",
        "wubu_os_fs_journal.h",
        "wubu_os_hardlink.h",
        "wubu_os_landlock.h",
        "wubu_os_mediate.h",
        "wubu_os_mkdir.h",
        "wubu_os_namespace.h",
        "wubu_os_note_prov.h",
        "wubu_os_path_revalidate.h",
        "wubu_os_perm_monitor.h",
        "wubu_os_principal.h",
        "wubu_os_proc_group.h",
        "wubu_os_rename.h",
        "wubu_os_resolved_egress.h",
        "wubu_os_resource_quota.h",
        "wubu_os_restricted_view.h",
        "wubu_os_resume.h",
        "wubu_os_rmdir.h",
        "wubu_os_schedule_restore.h",
        "wubu_os_schema_contract.h",
        "wubu_os_seccomp.h",
        "wubu_os_secret_isolation.h",
        "wubu_os_sender_auth.h",
        "wubu_os_shell.h",
        "wubu_os_skill_admit.h",
        "wubu_os_step_perm.h",
        "wubu_os_symlink.h",
        "wubu_os_taint_log.h",
        "wubu_os_task_stop.h",
        "wubu_os_temp_create.h",
        "wubu_os_token_quota.h",
        "wubu_os_tool_rl.h",
        "wubu_os_train_wiring.h",
        "wubu_os_truncate.h",
        "wubu_os_trusted_clock.h",
        "wubu_os_umask.h",
        "wubu_os_unlink.h",
        "wubu_os_versioned_memory.h",
        "wubu_physics_scale.h",
        "wubu_physics_scale_internal.h",
        "wubu_plato_absorb.h",
        "wubu_plato_key.h",
        "wubu_pretrain.h",
        "wubu_quat_interp.h",
        "wubu_radial_tower.h",
        "wubu_register.h",
        "wubu_riemann_opt.h",
        "wubu_rl_curriculum.h",
        "wubu_rlvr.h",
        "wubu_shell_merge.h",
        "wubu_space.h",
        "wubu_speech_duplex.h",
        "wubu_sphere_layers.h",
        "wubu_st_nest.h",
        "wubu_tangent_flow.h",
        "wubu_tiling.h",
        "wubu_vision.h",
        "wubu_wizard_distill.h",
        "wubu_wizard_shard.h",
        "wubu_wizard_trace_ingest.h",
        "wubu_wizard_train.h",
        "wubu_fmatrix_mix.h",
        "wubu_linear_attn.h",
        "wubu_ckpt_shard.h",
    ],
    "regression_gates": [
        "A1",
        "A2",
        "AA",
        "AB",
        "AC",
        "AD",
        "AE",
        "AF",
        "AG",
        "AH",
        "AI",
        "AJ",
        "AK",
        "AL",
        "AM",
        "AN",
        "AO",
        "AP",
        "AQ",
        "AR",
        "AS",
        "AT",
        "AU",
        "AV",
        "AW",
        "AX",
        "AY",
        "AZ",
        "B",
        "BA",
        "BB",
        "BC",
        "BD",
        "BE",
        "BF",
        "BG",
        "BH",
        "BI",
        "BJ",
        "BK",
        "BL",
        "BM",
        "BN",
        "BO",
        "BP",
        "BQ",
        "BR",
        "BS",
        "BT",
        "BU",
        "BV",
        "BW",
        "BX",
        "BY",
        "BZ",
        "C",
        "CA",
        "CB",
        "CC",
        "CD",
        "CE",
        "CF",
        "CG",
        "CH",
        "CI",
        "CJ",
        "CK",
        "CL",
        "CM",
        "CN",
        "CO",
        "CP",
        "CQ",
        "CR",
        "CS",
        "CT",
        "CU",
        "CV",
        "CW",
        "CX",
        "CY",
        "CZ",
        "D",
        "D16",
        "DA",
        "DB",
        "DC",
        "DD",
        "DE",
        "DQ",
        "E",
        "EA",
        "EB",
        "EC",
        "ED",
        "EE",
        "EF",
        "EG",
        "EH",
        "EI",
        "EJ",
        "EK",
        "EL",
        "EM",
        "EN",
        "EO",
        "EP",
        "EQ",
        "ER",
        "F1",
        "F2",
        "FA",
        "FB",
        "FC",
        "FD",
        "FE",
        "FF",
        "FG",
        "FH",
        "FI",
        "FJ",
        "FK",
        "FL",
        "FM",
        "FN",
        "G",
        "GI",
        "GK",
        "H",
        "I",
        "J",
        "K",
        "L",
        "M",
        "N",
        "N0",
        "O",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "U",
        "V",
        "W",
        "X",
        "Y",
        "Z",
        "FO",
        "GL",
        "GJ",
        "FP",
        "ES",
        "ET",
        "EU",
        "DF",
        "FQ",
        "EV",
    ],
    "safety_gates": [
        {"id": "S1", "kind": "script", "path": "scripts/check_all_headers.sh", "args": ["--json"], "env": {}},
        {"id": "S2", "kind": "make", "target": "test", "env": {}},
        {"id": "S3", "kind": "make", "target": "san", "env": {}},
        {"id": "S4", "kind": "script", "path": "scripts/wubu_regression_eval.sh", "args": [], "env": {"STRICT_TIMELESS": "1"}},
        {"id": "S5", "kind": "python", "path": "scripts/stream_parquet.py", "args": ["--self-test"], "env": {}},
        {"id": "S6", "kind": "python", "path": "scripts/eval_scorecard.py", "args": ["--self-test"], "env": {}},
        {"id": "S7", "kind": "python", "path": "scripts/wubu_ckpt_tool.py", "args": ["--self-test"], "env": {}},
        {"id": "S8", "kind": "script", "path": "scripts/safety_check.sh", "args": ["--self-test"], "env": {}},
    ],
    "thresholds": {
        "jobs": 4,
        "compile_timeout_seconds": 60,
        "gate_timeout_seconds": 3600.0,
        "artifact_budget_bytes": 50 * 1024 * 1024,
        "fuzz_max_length": 1000,
        "seed": 42,
        "stderr_tail_bytes": 2048,
        "log_tail_bytes": 4096,
        "history_max_entries": 128,
    },
}

CONFIG_RANGES = {
    "jobs": (1, 1024),
    "compile_timeout_seconds": (0.0, 3600.0),
    "gate_timeout_seconds": (1.0, 86400.0),
    "artifact_budget_bytes": (1024, 1 << 30),
    "fuzz_max_length": (1, 100000),
    "seed": (0, (1 << 32) - 1),
    "stderr_tail_bytes": (128, 1 << 16),
    "log_tail_bytes": (128, 1 << 16),
    "history_max_entries": (1, 10000),
}

BENCHMARK_WORKER_COUNTS = (1, 2, 4)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def emit_error(code, message, **details):
    payload = {"schema": "wubu-gate-error", "ok": False, "error_code": code, "message": message}
    payload.update(details)
    sys.stderr.write(canonical(payload) + "\n")
    raise SystemExit(code)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def load_json_artifact(path):
    """Return (obj, error_code, message); error_code is 0 on success."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return None, EXIT_MALFORMED_INPUT, "cannot read artifact: %s" % exc
    if not raw.strip():
        return None, EXIT_MALFORMED_INPUT, "empty artifact"
    try:
        obj = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, EXIT_MALFORMED_INPUT, "corrupted JSON artifact: %s" % exc
    if not isinstance(obj, dict):
        return None, EXIT_MALFORMED_INPUT, "artifact root must be a JSON object"
    return obj, 0, ""


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_result_document(doc):
    """Validate a header-gate result document; return a list of problem strings."""
    problems = []
    required = (
        "schema", "manifest_digest", "config_fingerprint", "headers_total",
        "headers_ok", "failures", "combined_tu_ok", "cache_hits",
        "duration_ms", "summary_digest",
    )
    for key in required:
        if key not in doc:
            problems.append("missing key: %s" % key)
    if problems:
        return problems
    if doc["schema"] != RESULT_SCHEMA:
        problems.append("unexpected schema: %r" % (doc["schema"],))
    if not isinstance(doc["failures"], list):
        problems.append("failures must be a list")
    if not isinstance(doc["combined_tu_ok"], bool):
        problems.append("combined_tu_ok must be a boolean")
    if not _is_finite_number(doc["duration_ms"]) or float(doc["duration_ms"]) < 0.0:
        problems.append("duration_ms must be a finite non-negative number")
    for key in ("headers_total", "headers_ok", "cache_hits"):
        if isinstance(doc[key], bool) or not isinstance(doc[key], int) or doc[key] < 0:
            problems.append("%s must be a non-negative integer" % key)
    return problems


# ---------------------------------------------------------------------------
# Config (manifest thresholds + env config file + CLI override), range-validated
# ---------------------------------------------------------------------------

def resolve_config(args):
    cfg = dict(MANIFEST["thresholds"])

    env_path = os.environ.get("WUBU_GATE_CONFIG", "").strip()
    if env_path:
        overrides, code, message = load_json_artifact(env_path)
        if code:
            emit_error(EXIT_INVALID_CONFIG, "WUBU_GATE_CONFIG: %s" % message)
        for key, value in overrides.items():
            if key not in CONFIG_RANGES:
                emit_error(EXIT_INVALID_CONFIG, "unknown config key: %s" % key, key=key)
            cfg[key] = value

    if args.jobs is not None:
        cfg["jobs"] = args.jobs
    if args.timeout is not None:
        cfg["compile_timeout_seconds"] = args.timeout
    if args.budget_bytes is not None:
        cfg["artifact_budget_bytes"] = args.budget_bytes
    if args.fuzz_max is not None:
        cfg["fuzz_max_length"] = args.fuzz_max
    if args.seed is not None:
        cfg["seed"] = args.seed

    for key, (low, high) in CONFIG_RANGES.items():
        value = cfg.get(key)
        if key in ("compile_timeout_seconds", "gate_timeout_seconds"):
            upper_open = key == "compile_timeout_seconds"
            ok = _is_finite_number(value) and (
                low < float(value) <= high if upper_open else low <= float(value) <= high)
            if not ok:
                emit_error(EXIT_INVALID_CONFIG, "%s out of range (%s, %s]" % (key, low, high), key=key, value=str(value))
            cfg[key] = float(value)
        else:
            if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
                emit_error(EXIT_INVALID_CONFIG, "%s out of range [%s, %s]" % (key, low, high), key=key, value=str(value))

    cfg["fingerprint"] = sha256_text(canonical({
        k: cfg[k] for k in sorted(CONFIG_RANGES) }))
    return cfg


# ---------------------------------------------------------------------------
# Manifest verification (headers on disk + regression gate ids)
# ---------------------------------------------------------------------------

def detect_headers():
    return sorted(p.name for p in INCLUDE_DIR.glob("wubu_*.h"))


def detect_regression_gates():
    text = REGRESSION_SCRIPT.read_text(encoding="utf-8")
    seen = []
    for match in re.finditer(r'^gate_([A-Z]+[0-9]*)\(\)', text, re.M):
        gate = match.group(1)
        if gate not in seen:
            seen.append(gate)
    return seen


def detect_scheduler_orders():
    text = REGRESSION_SCRIPT.read_text(encoding="utf-8")
    orders = {}
    for name in ("GATE_ORDER", "SCHEDULE_ORDER"):
        match = re.search(rf'^{name}=\(([^)]*)\)', text, re.M)
        orders[name] = match.group(1).split() if match else []
    return orders


def verify_manifest():
    problems = []
    disk_headers = detect_headers()
    manifest_headers = list(MANIFEST["headers"])
    if disk_headers != manifest_headers:
        missing = sorted(set(manifest_headers) - set(disk_headers))
        extra = sorted(set(disk_headers) - set(manifest_headers))
        problems.append({
            "code": EXIT_HEADER_MANIFEST_DRIFT,
            "message": "header list drifted from include/wubu_*.h",
            "missing_from_disk": missing,
            "missing_from_manifest": extra,
        })

    disk_gates = detect_regression_gates()
    manifest_gates = list(MANIFEST["regression_gates"])
    if sorted(disk_gates) != sorted(manifest_gates):
        extra = sorted(set(disk_gates) - set(manifest_gates))
        missing = sorted(set(manifest_gates) - set(disk_gates))
        problems.append({
            "code": EXIT_GATE_MANIFEST_DRIFT,
            "message": "regression gate list drifted from scripts/wubu_regression_eval.sh",
            "missing_from_manifest": extra,
            "missing_from_disk": missing,
        })

    orders = detect_scheduler_orders()
    for name in ("GATE_ORDER", "SCHEDULE_ORDER"):
        missing = sorted(set(manifest_gates) - set(orders[name]))
        extra = sorted(set(orders[name]) - set(manifest_gates))
        if missing or extra:
            problems.append({
                "code": EXIT_GATE_MANIFEST_DRIFT,
                "message": f"manifest gates drifted from {name} in scripts/wubu_regression_eval.sh",
                "missing_from_scheduler": missing,
                "missing_from_manifest": extra,
            })

    ids = [g.get("id") for g in MANIFEST["safety_gates"]]
    if len(ids) != len(set(ids)) or not ids or any(not isinstance(i, str) or not i for i in ids):
        problems.append({
            "code": EXIT_MALFORMED_INPUT,
            "message": "safety gate ids must be unique non-empty strings",
        })
    return problems


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------

def toolchain_identity(cc):
    try:
        proc = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=10)
        first = (proc.stdout or proc.stderr or "").strip().splitlines()
        return first[0] if first else cc
    except (OSError, subprocess.SubprocessError):
        return cc


def compile_source(source, include_dirs, timeout, cc, tail_bytes=STDERR_TAIL_BYTES):
    fd, path = tempfile.mkstemp(suffix=".c")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(source)
        cmd = [cc] + list(CC_FLAGS)
        for inc in include_dirs:
            cmd.append("-I%s" % inc)
        cmd += ["-fsyntax-only", path]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": 124, "stderr_tail": "timeout after %ss" % timeout}
        except OSError as exc:
            return {"ok": False, "exit_code": 127, "stderr_tail": str(exc)}
        err = (proc.stderr or "")[-max(1, int(tail_bytes)):]
        return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "stderr_tail": err}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _cache_dir(explicit):
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("TMPDIR", "/tmp")) / "wubu_header_gate_cache"


def _header_cache_entry(cache_dir, key):
    path = cache_dir / ("%s.json" % key)
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if entry.get("key") == key and entry.get("ok") is True:
        return entry
    return None


def compile_standalone(header_name, include_dir, timeout, cc, cc_identity, cache_dir,
                       tail_bytes=STDERR_TAIL_BYTES):
    source_path = Path(include_dir) / header_name
    try:
        header_text = source_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"header": header_name, "ok": False, "cached": False, "exit_code": 2,
                "stderr_tail": "cannot read header: %s" % exc}
    key = sha256_text(canonical({
        "kind": "standalone", "header": header_name, "body": header_text,
        "cc": cc_identity, "flags": list(CC_FLAGS),
    }))
    if cache_dir is not None:
        hit = _header_cache_entry(cache_dir, key)
        if hit is not None:
            return {"header": header_name, "ok": True, "cached": True, "exit_code": 0, "stderr_tail": ""}

    source = '#include "%s"\nint main(void) { return 0; }\n' % header_name
    outcome = compile_source(source, [include_dir], timeout, cc, tail_bytes)

    if outcome["ok"] and cache_dir is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_dir / ("%s.json.tmp.%d" % (key, os.getpid()))
            tmp.write_text(canonical({"key": key, "ok": True}), encoding="utf-8")
            os.replace(tmp, cache_dir / ("%s.json" % key))
        except OSError:
            pass

    return {"header": header_name, "ok": outcome["ok"], "cached": False,
            "exit_code": outcome["exit_code"], "stderr_tail": outcome["stderr_tail"]}


def compile_all_standalone(headers, include_dir, cfg, cc, cc_identity, cache_dir):
    results = []
    jobs = max(1, min(int(cfg["jobs"]), len(headers) or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(compile_standalone, name, include_dir, cfg["compile_timeout_seconds"],
                        cc, cc_identity, cache_dir, cfg["stderr_tail_bytes"]): name
            for name in headers
        }
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["header"])
    return results


def compile_combined(headers, include_dir, cfg, cc):
    lines = ["/* generated: all public WuBu headers in one TU */"]
    lines += ['#include "%s"' % name for name in headers]
    lines.append("int main(void) { return 0; }")
    return compile_source("\n".join(lines) + "\n", [include_dir],
                          cfg["compile_timeout_seconds"], cc, cfg["stderr_tail_bytes"])


def run_benchmark_scaling(headers, include_dir, cfg, cc, cc_identity):
    """Measure wall-clock scaling across worker counts with cache disabled.

    Results are compared byte-for-byte (header order + ok flags) across worker
    counts so parallel execution can never change the deterministic output.
    """
    curve = []
    reference = None
    baseline_ms = None
    for workers in BENCHMARK_WORKER_COUNTS:
        local_cfg = dict(cfg)
        local_cfg["jobs"] = workers
        started = time.monotonic()
        results = compile_all_standalone(headers, include_dir, local_cfg, cc, cc_identity, None)
        elapsed_ms = max(1, int((time.monotonic() - started) * 1000))
        signature = [(r["header"], r["ok"]) for r in results]
        if reference is None:
            reference = signature
            baseline_ms = elapsed_ms
        elif signature != reference:
            emit_error(EXIT_MALFORMED_INPUT, "benchmark scaling changed results",
                       workers=workers)
        curve.append({
            "workers": workers,
            "elapsed_ms": elapsed_ms,
            "speedup": round(float(baseline_ms) / float(elapsed_ms), 3),
        })
    best = max(item["speedup"] for item in curve) if curve else 0.0
    return {
        "schema": "wubu-header-gate-scaling",
        "ok": all(ok for _name, ok in reference),
        "headers_total": len(headers),
        "curve": curve,
        "max_speedup": best,
        "results_identical": True,
    }


def append_history_jsonl(path, record, max_entries):
    """Append one compact record to a bounded-cardinality history JSONL."""
    target = Path(path)
    lines = []
    try:
        if target.exists():
            lines = [line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        lines = []
    lines.append(canonical(record))
    if len(lines) > max_entries:
        lines = lines[-max_entries:]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp.%d" % os.getpid())
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return len(lines)


# ---------------------------------------------------------------------------
# Result / archive handling
# ---------------------------------------------------------------------------

def build_summary(cfg, manifest_digest, results, combined, duration_ms):
    deterministic = {
        "schema": RESULT_SCHEMA,
        "manifest_digest": manifest_digest,
        "config_fingerprint": cfg["fingerprint"],
        "headers": [{"header": r["header"], "ok": r["ok"]} for r in results],
        "combined_tu_ok": combined["ok"],
    }
    summary = {
        "schema": RESULT_SCHEMA,
        "ok": all(r["ok"] for r in results) and combined["ok"],
        "manifest_digest": manifest_digest,
        "config_fingerprint": cfg["fingerprint"],
        "headers_total": len(results),
        "headers_ok": sum(1 for r in results if r["ok"]),
        "failures": [r["header"] for r in results if not r["ok"]],
        "combined_tu_ok": combined["ok"],
        "cache_hits": sum(1 for r in results if r["cached"]),
        "duration_ms": duration_ms,
        "summary_digest": sha256_text(canonical(deterministic)),
    }
    summary["artifact_bytes"] = len(canonical(summary)) + len(canonical(results))
    return summary


def source_hash():
    digest = hashlib.sha256()
    paths = ["scripts/check_all_headers.sh"] + ["include/%s" % name for name in MANIFEST["headers"]]
    for rel in paths:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        path = ROOT / rel
        if path.exists():
            digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def build_archive(cfg, manifest_digest, results, combined, summary):
    return {
        "schema": ARCHIVE_SCHEMA,
        "manifest_digest": manifest_digest,
        "config_fingerprint": cfg["fingerprint"],
        "config": {k: cfg[k] for k in sorted(CONFIG_RANGES)},
        "seeds": [cfg["seed"]],
        "source_hash": source_hash(),
        "toolchain": {
            "cc": toolchain_identity(os.environ.get("CC", "gcc")),
            "python": platform.python_version(),
        },
        "results": [{"header": r["header"], "ok": r["ok"]} for r in results],
        "combined_tu_ok": combined["ok"],
        "summary_digest": summary["summary_digest"],
    }


def archive_bytes_ok(payload, cfg):
    size = len(canonical(payload))
    if size > cfg["artifact_budget_bytes"]:
        emit_error(EXIT_BUDGET_EXCEEDED, "artifact exceeds budget",
                   artifact_bytes=size, budget_bytes=cfg["artifact_budget_bytes"])
    return size


# ---------------------------------------------------------------------------
# Self-test (boundary, fuzz, differential, malformed fixtures)
# ---------------------------------------------------------------------------

def plan_batches(items, width):
    if width < 1:
        raise ValueError("width must be >= 1")
    return [list(items[i:i + width]) for i in range(0, len(items), width)]


def plan_batches_reference(items, width):
    out = []
    cursor = 0
    total = len(items)
    while cursor < total:
        end = min(cursor + width, total)
        out.append(list(items[cursor:end]))
        cursor = end
    return out


def trim_tail(payload, cap):
    if cap <= 0:
        return ""
    return payload[-cap:]


def pseudo_random_floats(seed, count):
    state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    values = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        values.append(((state >> 11) & ((1 << 53) - 1)) / float(1 << 53))
    return values


def run_self_test(cfg):
    failures = []
    fuzz_max = int(cfg["fuzz_max_length"])
    names = ["wubu_synthetic_%d.h" % i for i in range(fuzz_max)]

    # Planner boundary + deterministic fuzz over every length 0..fuzz_max.
    for width in (1, 2, 3, 7, 16, 31):
        for length in range(0, fuzz_max + 1):
            got = plan_batches(names[:length], width)
            ref = plan_batches_reference(names[:length], width)
            flat = [item for batch in got for item in batch]
            if got != ref or flat != names[:length]:
                failures.append("planner mismatch at length=%d width=%d" % (length, width))
                break

    # Capacity-limit boundaries: width == length, width > length, huge width,
    # empty input, and the scalar fallback error for width < 1.
    for width in (1, 3, fuzz_max):
        empty = plan_batches([], width)
        if empty != []:
            failures.append("empty planner result for width=%d" % width)
        exact = plan_batches(names[:width], width)
        if exact != [names[:width]]:
            failures.append("capacity-limit batch mismatch at width=%d" % width)
        over = plan_batches(names[:2], width + 5)
        if over != [names[:2]]:
            failures.append("oversized width mismatch at width=%d" % (width + 5))
    for bad_width in (0, -1, -1000):
        try:
            plan_batches(names[:3], bad_width)
            failures.append("invalid width accepted: %d" % bad_width)
        except ValueError:
            pass

    # Tail truncation fuzz: never exceeds the cap and always keeps the suffix.
    for length in range(0, fuzz_max + 1):
        payload = "x" * length
        cap = length % 37
        trimmed = trim_tail(payload, cap)
        if len(trimmed) > cap or (cap and not trimmed.endswith(payload[-cap:])):
            failures.append("tail trim mismatch at length=%d cap=%d" % (length, cap))
            break

    # Numeric differential oracle over multiple seeds (tolerance 1e-4).
    for seed in range(0, 8):
        values = pseudo_random_floats(seed, 257)
        reference = math.fsum(values) / len(values)
        candidate = sum(values) / len(values)
        rel = abs(candidate - reference) / max(1e-12, abs(reference))
        if not math.isfinite(rel) or rel > 1e-4:
            failures.append("numeric differential exceeded tolerance at seed=%d rel=%r" % (seed, rel))

    # Malformed fixtures must be rejected (no false passes).
    malformed_fixtures = [
        ("empty", ""),
        ("truncated", '{"schema": "wubu-header-gate-result"'),
        ("non_finite", '{"schema": "wubu-header-gate-result", "duration_ms": NaN}'),
        ("not_object", "[1, 2, 3]"),
        ("missing_keys", '{"schema": "wubu-header-gate-result"}'),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for label, raw in malformed_fixtures:
            path = Path(tmpdir) / ("bad_%s.json" % label)
            path.write_text(raw, encoding="utf-8")
            obj, code, _message = load_json_artifact(path)
            if code == 0:
                if label == "missing_keys":
                    problems = validate_result_document(obj)
                    if not problems:
                        failures.append("malformed fixture accepted: %s" % label)
                else:
                    failures.append("malformed fixture accepted: %s" % label)

        # Boundary compile shapes: empty, singleton, unaligned, non-multiple width.
        inc = Path(tmpdir) / "inc"
        inc.mkdir()
        shapes = {
            "empty.h": "",
            "newline.h": "\n",
            "unaligned_three.h": "/*x*/\n",
            "unaligned_seven.h": "/*1234*/\n",
            "non_multiple_width.h": "/* 17 bytes! */\n",
            "singleton.h": "int wubu_synthetic_singleton_value;\n",
        }
        for name, body in shapes.items():
            (inc / name).write_text(body, encoding="utf-8")
        cc = os.environ.get("CC", "gcc")
        cc_identity = toolchain_identity(cc)
        compiled = compile_all_standalone(
            sorted(shapes), inc, cfg, cc, cc_identity, cache_dir=None)
        for item in compiled:
            if not item["ok"]:
                failures.append("boundary header failed to compile: %s" % item["header"])

        broken = inc / "broken.h"
        broken.write_text("/* unterminated comment\n", encoding="utf-8")
        bad = compile_all_standalone(["broken.h"], inc, cfg, cc, cc_identity, cache_dir=None)[0]
        if bad["ok"]:
            failures.append("malformed header was accepted: broken.h")

        # History JSONL must stay bounded and emit one canonical record per run.
        hist = Path(tmpdir) / "history.jsonl"
        cap = int(cfg["history_max_entries"])
        for index in range(cap + 7):
            kept = append_history_jsonl(hist, {"schema": "wubu-header-gate-history", "n": index}, cap)
            if kept > cap:
                failures.append("history cardinality exceeded cap at %d" % index)
                break
        rows = [line for line in hist.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != min(cap + 7, cap):
            failures.append("history line count drifted: %d" % len(rows))
        if rows and json.loads(rows[-1]).get("n") != cap + 6:
            failures.append("history last record not newest")

    if failures:
        emit_error(EXIT_MALFORMED_INPUT, "check_all_headers self-test failed", failures=failures[:20])

    print("[PASS] check_all_headers.sh self-test: planner fuzz 0..%d, tail fuzz, "
          "numeric tolerance <= 1e-4, malformed fixtures rejected, boundary compile shapes ok" % fuzz_max)
    return EXIT_OK


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description="WuBu public-header isolation gate")
    parser.add_argument("--manifest", action="store_true", help="print canonical manifest JSON")
    parser.add_argument("--verify-manifest", action="store_true", help="verify manifest only")
    parser.add_argument("--self-test", action="store_true", help="run boundary/fuzz/differential self-test")
    parser.add_argument("--json", action="store_true", help="emit compact JSON result")
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--budget-bytes", type=int, default=None)
    parser.add_argument("--fuzz-max", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--archive", default=None, help="write replayable archive JSON")
    parser.add_argument("--replay", default=None, help="replay and compare against an archive JSON")
    parser.add_argument("--history-jsonl", default=None,
                        help="append one bounded compact counter record per run")
    parser.add_argument("--benchmark-scaling", action="store_true",
                        help="measure compile wall-clock scaling across worker counts")
    return parser


def main(argv):
    args = build_parser().parse_args(argv)

    if args.manifest:
        sys.stdout.write(canonical(MANIFEST) + "\n")
        return EXIT_OK

    cfg = resolve_config(args)

    if args.self_test:
        return run_self_test(cfg)

    problems = verify_manifest()
    if problems:
        emit_error(problems[0]["code"], problems[0]["message"], problems=problems)

    if args.verify_manifest:
        payload = {
            "schema": "wubu-header-manifest-verification",
            "ok": True,
            "manifest_digest": sha256_text(canonical(MANIFEST)),
            "headers_total": len(MANIFEST["headers"]),
            "regression_gates_total": len(MANIFEST["regression_gates"]),
            "safety_gates_total": len(MANIFEST["safety_gates"]),
        }
        if args.json:
            sys.stdout.write(canonical(payload) + "\n")
        else:
            print("[PASS] manifest verified: %d headers, %d regression gates, %d safety gates" % (
                payload["headers_total"], payload["regression_gates_total"], payload["safety_gates_total"]))
        return EXIT_OK

    if args.benchmark_scaling:
        headers = list(MANIFEST["headers"])
        cc = os.environ.get("CC", "gcc")
        cc_identity = toolchain_identity(cc)
        payload = run_benchmark_scaling(headers, INCLUDE_DIR, cfg, cc, cc_identity)
        if args.json:
            sys.stdout.write(canonical(payload) + "\n")
        else:
            curve = ", ".join("%dw=%dms(x%.2f)" % (item["workers"], item["elapsed_ms"], item["speedup"])
                              for item in payload["curve"])
            print("[PASS] header compile scaling (%d headers, cache disabled): %s" % (
                payload["headers_total"], curve))
            print("max_speedup=%.2f" % payload["max_speedup"])
        return EXIT_OK if payload["ok"] else EXIT_HEADER_COMPILE_FAILED

    headers = list(MANIFEST["headers"])
    manifest_digest = sha256_text(canonical(MANIFEST))
    cc = os.environ.get("CC", "gcc")
    cc_identity = toolchain_identity(cc)
    cache_dir = None if args.no_cache or args.cache_dir == "" else _cache_dir(args.cache_dir)

    started = time.monotonic()
    results = compile_all_standalone(headers, INCLUDE_DIR, cfg, cc, cc_identity, cache_dir)
    combined = compile_combined(headers, INCLUDE_DIR, cfg, cc)
    duration_ms = int((time.monotonic() - started) * 1000)
    summary = build_summary(cfg, manifest_digest, results, combined, duration_ms)

    if args.history_jsonl:
        append_history_jsonl(args.history_jsonl, {
            "schema": "wubu-header-gate-history",
            "manifest_digest": manifest_digest,
            "config_fingerprint": cfg["fingerprint"],
            "headers_total": summary["headers_total"],
            "headers_ok": summary["headers_ok"],
            "error_total": summary["headers_total"] - summary["headers_ok"],
            "combined_tu_ok": summary["combined_tu_ok"],
            "cache_hits": summary["cache_hits"],
            "duration_ms": summary["duration_ms"],
            "artifact_bytes": summary["artifact_bytes"],
            "summary_digest": summary["summary_digest"],
        }, cfg["history_max_entries"])

    if args.replay:
        archived, code, message = load_json_artifact(args.replay)
        if code:
            emit_error(code, "replay: %s" % message)
        if archived.get("schema") != ARCHIVE_SCHEMA:
            emit_error(EXIT_MALFORMED_INPUT, "replay: unexpected archive schema")
        if archived.get("manifest_digest") != manifest_digest:
            emit_error(EXIT_HEADER_MANIFEST_DRIFT, "replay: manifest digest differs from archive")
        expected = {item["header"]: item["ok"] for item in archived.get("results", [])}
        actual = {item["header"]: item["ok"] for item in results}
        if expected != actual or archived.get("combined_tu_ok") != combined["ok"]:
            emit_error(EXIT_HEADER_COMPILE_FAILED, "replay: results differ from archive",
                       expected=expected, actual=actual)

    if args.archive:
        archive = build_archive(cfg, manifest_digest, results, combined, summary)
        size = archive_bytes_ok(archive, cfg)
        Path(args.archive).write_text(canonical(archive) + "\n", encoding="utf-8")
        summary["archive_bytes"] = size

    if summary["artifact_bytes"] > cfg["artifact_budget_bytes"]:
        emit_error(EXIT_BUDGET_EXCEEDED, "result artifact exceeds budget",
                   artifact_bytes=summary["artifact_bytes"],
                   budget_bytes=cfg["artifact_budget_bytes"])

    if summary["headers_ok"] != summary["headers_total"]:
        if args.json:
            sys.stdout.write(canonical(summary) + "\n")
        else:
            for item in results:
                if not item["ok"]:
                    sys.stderr.write("[FAIL] %s: %s\n" % (item["header"], item["stderr_tail"].strip()))
        emit_error(EXIT_HEADER_COMPILE_FAILED, "standalone header compile failed",
                   failures=summary["failures"])
    if not combined["ok"]:
        if args.json:
            sys.stdout.write(canonical(summary) + "\n")
        else:
            sys.stderr.write("[FAIL] combined TU: %s\n" % combined["stderr_tail"].strip())
        emit_error(EXIT_COMBINED_TU_FAILED, "combined header TU failed")

    if args.json:
        sys.stdout.write(canonical(summary) + "\n")
    else:
        print("[PASS] header manifest verified (%d headers, %d regression gates, %d safety gates)" % (
            len(headers), len(MANIFEST["regression_gates"]), len(MANIFEST["safety_gates"])))
        print("[PASS] all %d public wubu_*.h headers compile standalone (-std=c11 -Wall -Wextra -Werror, %d cached)" % (
            len(headers), summary["cache_hits"]))
        print("[PASS] all %d public wubu_*.h headers compile together in one C11 TU" % len(headers))
        print("summary_sha256=%s" % summary["summary_digest"])
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
WUBU_HEADER_GATE_PY
