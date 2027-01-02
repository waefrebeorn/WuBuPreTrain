#!/usr/bin/env python3
"""WuBu efficiency / Pareto measurement harness.

Every WuBu training arm reports through this harness so that comparisons are
made at matched budget on the same (accuracy, energy, latency, resident memory)
Pareto surface.

Two modes:

``measure``
    Given a ``.wubu`` checkpoint, the ``wubu_fast`` binary, a validation text
    file, a seed and a token budget, emit one JSON record with:

    * ``params`` / checkpoint bytes / disk footprint / peak resident RSS
    * per-token prefill and decode latency (median after a >2-sigma outlier
      filter over configurable warmups/trials; defaults 10/50)
    * throughput, CPU-seconds per token, energy per token
    * held-out ``val_bpc``
    * git commit

    Timing is pinned to explicit physical cores (SMT siblings excluded via
    ``/sys/devices/system/cpu/*/topology/thread_siblings_list``). The cpufreq
    governor is recorded when readable. Nothing claims to have been applied
    unless it was actually applied and verified.

``compare``
    Given 2+ records, refuse (nonzero exit) unless they share the same
    ``seed`` / ``tokens`` / ``params_budget`` measurement budget, the
    checkpoint's actual training ``tokens_seen`` (and recorded training seed
    when present), the same validation file digest, and the same comparison
    protocol (binary digest, energy source, pinning, governor, outlier sigma,
    prefill mode). Then report Pareto dominance on ``(val_bpc, energy_per_token, latency_per_token,
    resident_bytes)`` (all lower-is-better) against the chosen baseline. A
    candidate only "wins" by dominating that baseline -- dominating a third
    arm is never enough, and the baseline is never a WIN. Each dimension is
    compared with a configurable relative tolerance (``--noise-sigma``) derived
    from the robust per-trial spread so rerunning the same checkpoint does not
    produce a spurious WIN or loss.

Prefill is reported as ``sequential_single_token`` because ``wubu_fast`` has
no batched prefill path and steps one byte at a time through ``wubu_step_token``.

Stdlib Python 3 only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA_RECORD = "wubu.efficiency_pareto.record/1"
SCHEMA_COMPARE = "wubu.efficiency_pareto.compare/1"
SCHEMA_BENCH = "wubu.bench_json/1"

PARETO_DIMS = ("val_bpc", "energy_per_token", "latency_per_token", "resident_bytes")
REQUIRED_BUDGET_FIELDS = ("seed", "tokens", "prefill_tokens", "decode_tokens",
                          "warmups", "trials", "tokens_seen")
OPTIONAL_BUDGET_FIELDS = ("params_budget", "train_seed")
BUDGET_FIELDS = REQUIRED_BUDGET_FIELDS + OPTIONAL_BUDGET_FIELDS

WUBU_CKPT_MAGIC = b"WUBUWUBU"
WUBU_CKPT_HEADER_FMT = "<8sIIQQddQ"
WUBU_CKPT_HEADER_SIZE = struct.calcsize(WUBU_CKPT_HEADER_FMT)
WUBU_KV_U64 = 5
TRAIN_SEED_KEYS = ("train_seed", "training_seed", "init_seed", "model_seed", "seed")
FALLBACK_TRAIN_SEED_KEYS = ("shuffle_seed",)

DEFAULT_BIN = "./wubu_fast"
DEFAULT_SEED = 42
DEFAULT_TOKENS = 64
DEFAULT_PREFILL_TOKENS = 64
DEFAULT_WARMUPS = 10
DEFAULT_TRIALS = 50
DEFAULT_SIGMA = 2.0
DEFAULT_NOISE_SIGMA = 2.0
DEFAULT_WATTS_PER_CORE = 15.0
DEFAULT_CORES = 1

_RAPL_ROOT = "/sys/class/powercap"
_CPU_ROOT = "/sys/devices/system/cpu"


# --------------------------------------------------------------------------
# Small file / system helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_seed_kvs(handle, n_kv: int) -> dict[str, int]:
    seeds: dict[str, int] = {}
    wanted = set(TRAIN_SEED_KEYS) | set(FALLBACK_TRAIN_SEED_KEYS)
    for _ in range(n_kv):
        raw_len = handle.read(4)
        if len(raw_len) != 4:
            break
        (klen,) = struct.unpack("<I", raw_len)
        key = handle.read(klen).decode("utf-8", errors="replace")
        meta = handle.read(8)
        if len(meta) != 8:
            break
        vtype, vlen = struct.unpack("<II", meta)
        if key in wanted and vtype == WUBU_KV_U64 and vlen == 8:
            payload = handle.read(8)
            if len(payload) == 8:
                seeds[key] = int(struct.unpack("<Q", payload)[0])
        else:
            handle.seek(vlen, os.SEEK_CUR)
    return seeds


def read_checkpoint_metadata(path: Path) -> dict:
    """Read the checkpoint's recorded training provenance without loading weights.

    ``tokens_seen`` comes from the fixed .wubu header (or a ``.meta.json``
    sidecar when no .wubu header is present). A recorded training seed is
    looked up in the KV metadata, preferring explicit ``train_seed`` keys and
    falling back to a non-zero ``shuffle_seed``. Fields that were never
    recorded stay ``None`` rather than being guessed.
    """
    meta = {
        "tokens_seen": None,
        "train_seed": None,
        "train_seed_key": None,
        "source": None,
    }
    if not path.is_file():
        return meta
    try:
        with open(path, "rb") as handle:
            header = handle.read(WUBU_CKPT_HEADER_SIZE)
            if len(header) == WUBU_CKPT_HEADER_SIZE:
                (magic, n_kv, _n_tensors, _step, tokens_seen, _best_bpc,
                 _last_loss, _checksum) = struct.unpack(WUBU_CKPT_HEADER_FMT, header)
                if magic == WUBU_CKPT_MAGIC:
                    meta["tokens_seen"] = int(tokens_seen)
                    meta["source"] = "wubu_header_kv"
                    seeds = _read_seed_kvs(handle, int(n_kv))
                    for key in TRAIN_SEED_KEYS + FALLBACK_TRAIN_SEED_KEYS:
                        value = seeds.get(key)
                        if value:
                            meta["train_seed"] = int(value)
                            meta["train_seed_key"] = key
                            break
    except (OSError, struct.error):
        pass

    sidecar = Path(str(path) + ".meta.json")
    if meta["tokens_seen"] is None or meta["train_seed"] is None:
        try:
            doc = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, dict):
            if meta["tokens_seen"] is None and isinstance(doc.get("tokens_seen"), int):
                meta["tokens_seen"] = int(doc["tokens_seen"])
                meta["source"] = "sidecar"
            if meta["train_seed"] is None:
                for key in TRAIN_SEED_KEYS + FALLBACK_TRAIN_SEED_KEYS:
                    value = doc.get(key)
                    if isinstance(value, int) and value:
                        meta["train_seed"] = int(value)
                        meta["train_seed_key"] = key
                        break
    return meta


def robust_relative_spread(samples: list[float]) -> float:
    """Robust relative trial spread: ``1.4826 * MAD / median``.

    Returns 0.0 for fewer than three finite samples or a non-positive median.
    """
    vals = [float(v) for v in samples if math.isfinite(float(v))]
    if len(vals) < 3:
        return 0.0
    med = statistics.median(vals)
    if med <= 0.0:
        return 0.0
    mad = statistics.median([abs(v - med) for v in vals])
    return (1.4826 * mad) / med


def parse_cpu_list(text: str) -> list[int]:
    """Parse a Linux CPU list such as ``0,4`` or ``0-3,8``."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, _, hi = part.partition("-")
            try:
                lo_i, hi_i = int(lo), int(hi)
            except ValueError:
                continue
            if hi_i >= lo_i:
                cpus.extend(range(lo_i, hi_i + 1))
        else:
            try:
                cpus.append(int(part))
            except ValueError:
                continue
    return cpus


def detect_physical_cores(cpu_root: str = _CPU_ROOT) -> list[int] | None:
    """Return one representative CPU per physical core, SMT siblings excluded.

    Reads ``topology/thread_siblings_list`` for each CPU; the lowest sibling in
    each set is the physical-core representative. ``None`` means the topology
    files were unavailable, so SMT exclusion could not be guaranteed.
    """
    try:
        entries = sorted(
            name for name in os.listdir(cpu_root) if name.startswith("cpu") and name[3:].isdigit()
        )
    except OSError:
        return None
    reps: set[int] = set()
    for name in entries:
        path = os.path.join(cpu_root, name, "topology", "thread_siblings_list")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                siblings = parse_cpu_list(handle.read())
        except OSError:
            continue
        if siblings:
            reps.add(min(siblings))
    if not reps:
        return None
    return sorted(reps)


def read_governor(core: int, cpu_root: str = _CPU_ROOT) -> dict:
    path = os.path.join(cpu_root, "cpu%d" % core, "cpufreq", "scaling_governor")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return {"value": handle.read().strip(), "readable": True, "path": path}
    except OSError:
        return {"value": None, "readable": False, "path": path}


def apply_governor(core: int, name: str, cpu_root: str = _CPU_ROOT) -> dict:
    path = os.path.join(cpu_root, "cpu%d" % core, "cpufreq", "scaling_governor")
    result = {"requested": name, "applied": False, "error": None}
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(name)
        result["applied"] = True
    except OSError as exc:
        result["error"] = str(exc)
    return result


def current_affinity() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return []


def pin_to_physical_cores(requested: int, cpu_root: str = _CPU_ROOT) -> dict:
    """Pin this process (and inherited children) to explicit physical cores."""
    info = {
        "requested_cores": int(requested),
        "applied": False,
        "cores": [],
        "smt_siblings_excluded": False,
        "source": "thread_siblings_list",
        "reason": None,
    }
    if requested <= 0:
        info["reason"] = "pinning disabled (requested_cores <= 0)"
        return info
    if not hasattr(os, "sched_setaffinity"):
        info["reason"] = "os.sched_setaffinity unavailable on this platform"
        return info

    allowed = set(current_affinity())
    physical = detect_physical_cores(cpu_root)
    if physical is None:
        info["source"] = "unavailable"
        info["reason"] = "thread_siblings_list unavailable; cannot exclude SMT siblings"
        return info
    candidates = [cpu for cpu in physical if not allowed or cpu in allowed]
    if not candidates:
        candidates = physical
    chosen = candidates[:requested]
    if not chosen:
        info["reason"] = "no physical cores available"
        return info
    try:
        os.sched_setaffinity(0, set(chosen))
    except OSError as exc:
        info["reason"] = "sched_setaffinity failed: %s" % exc
        return info
    now = set(current_affinity())
    if now == set(chosen):
        info["applied"] = True
        info["cores"] = chosen
        info["smt_siblings_excluded"] = True
    else:
        info["cores"] = sorted(now)
        info["reason"] = "affinity did not take effect: %s != %s" % (sorted(now), chosen)
    return info


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def filtered_median(samples: list[float], sigma: float = DEFAULT_SIGMA) -> tuple[float, int, int]:
    """Median after dropping samples more than ``sigma`` standard deviations out.

    Returns ``(median, kept_count, dropped_count)``. Single-pass filter.
    """
    vals = [float(v) for v in samples if math.isfinite(float(v))]
    if not vals:
        raise ValueError("no finite samples to summarize")
    n = len(vals)
    if n < 3 or sigma <= 0.0:
        return statistics.median(vals), n, 0
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    if sd <= 0.0:
        return statistics.median(vals), n, 0
    kept = [v for v in vals if abs(v - mean) <= sigma * sd]
    if not kept:
        kept = vals
    return statistics.median(kept), len(kept), n - len(kept)


# --------------------------------------------------------------------------
# Energy measurement
# --------------------------------------------------------------------------

def rapl_energy_files() -> list[str]:
    if not os.path.isdir(_RAPL_ROOT):
        return []
    files: list[str] = []
    for name in sorted(os.listdir(_RAPL_ROOT)):
        path = os.path.join(_RAPL_ROOT, name, "energy_uj")
        if os.path.isfile(path) and os.access(path, os.R_OK):
            files.append(path)
    return files


def read_rapl_uj(files: list[str]) -> float | None:
    if not files:
        return None
    total = 0.0
    ok = False
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                total += float(handle.read().strip())
            ok = True
        except (OSError, ValueError):
            continue
    return total if ok else None


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

def _run(cmd: list[str], cwd: Path, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False,
    )


def _git_commit(repo: Path) -> dict:
    commit = ""
    dirty = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), encoding="utf-8",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo), encoding="utf-8",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if status.returncode == 0:
            dirty = bool(status.stdout.strip())
    except OSError:
        pass
    return {"commit": commit or None, "dirty": dirty}


def _stage_checkpoint(checkpoint: Path, workdir: Path) -> tuple[Path, str, int]:
    """Copy the checkpoint read-only, verify the copy, return (copy, sha, bytes)."""
    before = sha256_file(checkpoint)
    staged = workdir / checkpoint.name
    shutil.copyfile(checkpoint, staged)
    os.chmod(staged, 0o444)
    after = sha256_file(staged)
    if after != before:
        raise RuntimeError("checkpoint copy digest mismatch: %s != %s" % (after, before))
    sidecar = Path(str(checkpoint) + ".meta.json")
    if sidecar.is_file():
        staged_sidecar = Path(str(staged) + ".meta.json")
        shutil.copyfile(sidecar, staged_sidecar)
        os.chmod(staged_sidecar, 0o444)
    return staged, after, staged.stat().st_size


def _val_bpc(binary: Path, checkpoint: Path, val: Path, repo: Path,
             extra_args: list[str] | None = None) -> float:
    cmd = [str(binary), "--eval", str(checkpoint), "--val", str(val)]
    if extra_args:
        cmd.extend(extra_args)
    proc = _run(cmd, cwd=repo, timeout=1800)
    text = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError("wubu_fast --eval failed (rc=%d): %s" % (proc.returncode, text[-2000:]))
    match = re.search(r"OVERALL val \([^)]*\):[^\n]*BPC=([0-9.eE+-]+)", text)
    if not match:
        raise RuntimeError("could not parse OVERALL val BPC from wubu_fast output")
    value = float(match.group(1))
    if not math.isfinite(value):
        raise RuntimeError("parsed val BPC is not finite")
    return value


def measure(checkpoint: Path, binary: Path, val: Path, repo: Path, seed: int,
            tokens: int, prefill_tokens: int, warmups: int, trials: int,
            cores: int, watts_per_core: float, outlier_sigma: float,
            params_budget: int | None, label: str | None,
            governor: str | None = None,
            extra_args: list[str] | None = None) -> dict:
    """Measure one checkpoint and return its Pareto record."""
    for path, what in ((checkpoint, "checkpoint"), (binary, "binary"), (val, "val file")):
        if not path.is_file():
            raise FileNotFoundError("missing %s: %s" % (what, path))
    if tokens <= 0 or prefill_tokens <= 0 or trials <= 0:
        raise ValueError("tokens, prefill_tokens and trials must be positive")
    if warmups < 0:
        raise ValueError("warmups must be >= 0")

    pinning = pin_to_physical_cores(cores)
    pinned_cores = pinning.get("cores") or []
    core_for_governor = pinned_cores[0] if pinned_cores else 0
    gov_observation = read_governor(core_for_governor)
    governor_info = {
        "core": core_for_governor,
        "value": gov_observation["value"],
        "readable": gov_observation["readable"],
        "applied": False,
        "error": None,
    }
    if governor:
        applied = apply_governor(core_for_governor, governor)
        governor_info["requested"] = governor
        governor_info["applied"] = applied["applied"]
        governor_info["error"] = applied["error"]
        after = read_governor(core_for_governor)
        governor_info["value"] = after["value"]

    workdir = Path(tempfile.mkdtemp(prefix="wubu_efficiency_"))
    try:
        staged_ckpt, ckpt_sha, ckpt_bytes = _stage_checkpoint(checkpoint, workdir)
        ckpt_meta = read_checkpoint_metadata(staged_ckpt)

        bench_cmd = [
            str(binary), "--bench-json", "--load", str(staged_ckpt),
            "--val", str(val), "--seed", str(seed),
            "--bench-warmups", str(warmups),
            "--bench-trials", str(trials),
            "--bench-prefill-tokens", str(prefill_tokens),
            "--bench-decode-tokens", str(tokens),
        ]
        if extra_args:
            bench_cmd.extend(extra_args)
        rapl_files = rapl_energy_files()
        rapl_before = read_rapl_uj(rapl_files)
        children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        bench_proc = _run(bench_cmd, cwd=repo, timeout=3600)
        children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        rapl_after = read_rapl_uj(rapl_files)
        bench_text = bench_proc.stdout + bench_proc.stderr
        if bench_proc.returncode != 0:
            raise RuntimeError("wubu_fast --bench-json failed (rc=%d): %s"
                               % (bench_proc.returncode, bench_text[-2000:]))
        bench_doc = _parse_bench_json(bench_proc.stdout)
        if bench_doc.get("schema") != SCHEMA_BENCH:
            raise RuntimeError("unexpected bench schema: %r" % bench_doc.get("schema"))
        if not bench_doc.get("finite", False):
            raise RuntimeError("wubu_fast --bench-json reported non-finite logits")

        process_cpu_seconds = (
            (children_after.ru_utime + children_after.ru_stime)
            - (children_before.ru_utime + children_before.ru_stime)
        )

        val_bpc = _val_bpc(binary, staged_ckpt, val, repo, extra_args)

        prefill_median, prefill_kept, prefill_dropped = filtered_median(
            bench_doc["prefill_ms_per_token"], outlier_sigma)
        decode_median, decode_kept, decode_dropped = filtered_median(
            bench_doc["decode_ms_per_token"], outlier_sigma)

        measured_tokens = trials * (prefill_tokens + tokens)
        bench_cpu_seconds = float(bench_doc.get("cpu_seconds", 0.0))
        cpu_seconds_per_token = bench_cpu_seconds / measured_tokens

        rapl_delta_uj = None
        if rapl_before is not None and rapl_after is not None and rapl_after >= rapl_before:
            rapl_delta_uj = rapl_after - rapl_before
        if rapl_delta_uj is not None:
            energy_joules = rapl_delta_uj / 1e6
            energy_source = "rapl"
            energy_per_token = energy_joules / measured_tokens
        else:
            energy_source = "estimate"
            energy_per_token = cpu_seconds_per_token * watts_per_core
            energy_joules = energy_per_token * measured_tokens

        binary_bytes = binary.stat().st_size
        prefill_mode = str(bench_doc.get("prefill_mode", "sequential_single_token"))
        prefill_batched = bool(bench_doc.get("prefill_batched", False))
        prefill_rel_spread = robust_relative_spread(bench_doc["prefill_ms_per_token"])
        decode_rel_spread = robust_relative_spread(bench_doc["decode_ms_per_token"])
        record = {
            "schema": SCHEMA_RECORD,
            "label": label or checkpoint.name,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git": _git_commit(repo),
            "binary": {
                "path": str(binary),
                "sha256": sha256_file(binary),
                "bytes": binary_bytes,
            },
            "checkpoint": {
                "source_path": str(checkpoint),
                "sha256": ckpt_sha,
                "bytes": ckpt_bytes,
                "read_only_copy": True,
            },
            "checkpoint_meta": ckpt_meta,
            "val": {
                "path": str(val),
                "sha256": sha256_file(val),
                "bytes": val.stat().st_size,
            },
            "budget": {
                "seed": seed,
                "tokens": tokens,
                "params_budget": params_budget,
                "prefill_tokens": prefill_tokens,
                "decode_tokens": tokens,
                "warmups": warmups,
                "trials": trials,
                "tokens_seen": ckpt_meta["tokens_seen"],
                "train_seed": ckpt_meta["train_seed"],
            },
            "prefill": {
                "mode": prefill_mode,
                "batched": prefill_batched,
                "tokens": prefill_tokens,
                "note": (
                    "batched prefill forward pass"
                    if prefill_batched
                    else "sequential single-token stateful steps (wubu_step_token); not a batched forward pass"
                ),
            },
            "noise": {
                "method": "1.4826 * MAD / median over raw per-trial samples",
                "decode_rel_spread": decode_rel_spread,
                "prefill_rel_spread": prefill_rel_spread,
                "relative": {
                    "val_bpc": 0.0,
                    "energy_per_token": max(decode_rel_spread, prefill_rel_spread),
                    "latency_per_token": decode_rel_spread,
                    "resident_bytes": 0.0,
                },
            },
            "params": int(bench_doc["params"]),
            "val_bpc": val_bpc,
            "latency": {
                "units": "ms_per_token",
                "prefill_ms_per_token": prefill_median,
                "decode_ms_per_token": decode_median,
                "prefill_ms_per_token_raw": bench_doc["prefill_ms_per_token"],
                "decode_ms_per_token_raw": bench_doc["decode_ms_per_token"],
                "outlier_sigma": outlier_sigma,
                "prefill_kept": prefill_kept,
                "prefill_dropped": prefill_dropped,
                "decode_kept": decode_kept,
                "decode_dropped": decode_dropped,
                "warmups": warmups,
                "trials": trials,
            },
            "latency_per_token": decode_median,
            "prefill_latency_per_token": prefill_median,
            "throughput_tokens_per_sec": 1000.0 / decode_median,
            "prefill_throughput_tokens_per_sec": 1000.0 / prefill_median,
            "resident_bytes": int(bench_doc["peak_rss_bytes"]),
            "disk_footprint_bytes": ckpt_bytes + binary_bytes,
            "cpu_seconds": bench_cpu_seconds,
            "process_cpu_seconds": process_cpu_seconds,
            "tokens_measured": measured_tokens,
            "cpu_seconds_per_token": cpu_seconds_per_token,
            "energy_per_token": energy_per_token,
            "energy_joules": energy_joules,
            "energy_source": energy_source,
            "energy_watts_per_core": watts_per_core if energy_source == "estimate" else None,
            "energy_rapl_files": rapl_files if energy_source == "rapl" else None,
            "pinning": pinning,
            "governor": governor_info,
        }
        return record
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _parse_bench_json(stdout: str) -> dict:
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and SCHEMA_BENCH in line:
            return json.loads(line)
    raise RuntimeError("no bench_json payload found in wubu_fast stdout")


# --------------------------------------------------------------------------
# Pareto comparison
# --------------------------------------------------------------------------

class BudgetMismatch(RuntimeError):
    pass


def _record_label(record: dict) -> str:
    return str(record.get("label") or record.get("checkpoint", {}).get("source_path") or "arm")


def _pareto_vector(record: dict) -> dict[str, float]:
    vector: dict[str, float] = {}
    for key in PARETO_DIMS:
        value = record.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("record %s is missing a finite %s" % (_record_label(record), key))
        vector[key] = float(value)
    return vector


def _record_rel_spread(record: dict, dim: str) -> float:
    """Relative per-dimension noise derived from stored trial spread."""
    noise = record.get("noise")
    if isinstance(noise, dict):
        rel = noise.get("relative")
        if isinstance(rel, dict):
            value = rel.get(dim)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return max(0.0, float(value))
    latency = record.get("latency")
    if isinstance(latency, dict):
        if dim == "latency_per_token":
            raw = latency.get("decode_ms_per_token_raw")
            if isinstance(raw, list):
                return robust_relative_spread(raw)
        if dim == "energy_per_token":
            spreads = []
            for key in ("decode_ms_per_token_raw", "prefill_ms_per_token_raw"):
                raw = latency.get(key)
                if isinstance(raw, list):
                    spreads.append(robust_relative_spread(raw))
            if spreads:
                return max(spreads)
    return 0.0


def _pair_rel_tolerance(a: dict, b: dict, dim: str, noise_sigma: float) -> float:
    if noise_sigma <= 0.0:
        return 0.0
    return float(noise_sigma) * max(_record_rel_spread(a, dim), _record_rel_spread(b, dim))


def dominates(a: dict, b: dict, noise_sigma: float = DEFAULT_NOISE_SIGMA) -> bool:
    """True iff ``a`` is no worse than ``b`` on every dim and strictly better on one.

    Each dimension is compared with a relative tolerance derived from the
    trial spread recorded in ``noise`` (or the raw per-trial latency arrays):
    ``a`` must be better than ``b * (1 - tol)`` to count as strictly better and
    worse than ``b * (1 + tol)`` to count as worse. ``noise_sigma = 0`` reduces
    this to exact numeric dominance.
    """
    va, vb = _pareto_vector(a), _pareto_vector(b)
    no_worse = True
    strictly_better = False
    for key in PARETO_DIMS:
        tol = _pair_rel_tolerance(a, b, key, noise_sigma)
        if va[key] > vb[key] * (1.0 + tol):
            no_worse = False
        if va[key] < vb[key] * (1.0 - tol):
            strictly_better = True
    return no_worse and strictly_better


def _dim_signal(record: dict, base: dict, dim: str, noise_sigma: float) -> str:
    value = float(record[dim])
    base_value = float(base[dim])
    tol = _pair_rel_tolerance(record, base, dim, noise_sigma)
    if value < base_value * (1.0 - tol):
        return "better"
    if value > base_value * (1.0 + tol):
        return "worse"
    return "same"


REQUIRED_PROVENANCE_FIELDS = (
    "binary.sha256",
    "energy_source",
    "pinning.applied",
    "governor.applied",
    "latency.outlier_sigma",
    "prefill.mode",
    "prefill.batched",
)
COMPARISON_PROVENANCE_FIELDS = REQUIRED_PROVENANCE_FIELDS + (
    "energy_watts_per_core",
    "pinning.cores",
    "governor.requested",
)


def _comparison_provenance(record: dict) -> dict:
    """Protocol fields that must match before any Pareto comparison."""
    binary = record.get("binary")
    binary = binary if isinstance(binary, dict) else {}
    pinning = record.get("pinning")
    pinning = pinning if isinstance(pinning, dict) else {}
    governor = record.get("governor")
    governor = governor if isinstance(governor, dict) else {}
    latency = record.get("latency")
    latent = latency if isinstance(latency, dict) else {}
    prefill = record.get("prefill")
    prefill = prefill if isinstance(prefill, dict) else {}
    return {
        "binary.sha256": binary.get("sha256"),
        "energy_source": record.get("energy_source"),
        "energy_watts_per_core": record.get("energy_watts_per_core"),
        "pinning.applied": pinning.get("applied"),
        "pinning.cores": pinning.get("cores"),
        "governor.applied": governor.get("applied"),
        "governor.requested": governor.get("requested"),
        "latency.outlier_sigma": latent.get("outlier_sigma"),
        "prefill.mode": prefill.get("mode"),
        "prefill.batched": prefill.get("batched"),
    }


def check_matched_budget(records: list[dict]) -> None:
    if len(records) < 2:
        raise BudgetMismatch("compare needs at least 2 records")
    for record in records:
        budget = record.get("budget")
        if not isinstance(budget, dict):
            raise BudgetMismatch("record %s has no budget block" % _record_label(record))
        for field in BUDGET_FIELDS:
            if field not in budget:
                raise BudgetMismatch(
                    "budget field missing: %s is absent from record %s"
                    % (field, _record_label(record))
                )
        for field in REQUIRED_BUDGET_FIELDS:
            if budget.get(field) is None:
                raise BudgetMismatch(
                    "budget field missing: %s is null in record %s"
                    % (field, _record_label(record))
                )
    base = records[0]["budget"]
    for record in records[1:]:
        budget = record["budget"]
        for field in BUDGET_FIELDS:
            if budget.get(field) != base.get(field):
                raise BudgetMismatch(
                    "budget mismatch on %s: %r vs %r (records must match measurement "
                    "budget, checkpoint tokens_seen and recorded training seed)"
                    % (field, base.get(field), budget.get(field))
                )
    base_val = records[0].get("val")
    if not isinstance(base_val, dict) or not base_val.get("sha256"):
        raise BudgetMismatch(
            "record %s has no validation file digest" % _record_label(records[0])
        )
    for record in records[1:]:
        val = record.get("val")
        if (not isinstance(val, dict) or not val.get("sha256")
                or val.get("sha256") != base_val.get("sha256")
                or val.get("bytes") != base_val.get("bytes")):
            raise BudgetMismatch(
                "validation file differs: %r (%r bytes) vs %r (%r bytes)"
                % (base_val.get("sha256"), base_val.get("bytes"),
                   val.get("sha256") if isinstance(val, dict) else None,
                   val.get("bytes") if isinstance(val, dict) else None)
            )
    base_prov = _comparison_provenance(records[0])
    for record in records:
        prov = _comparison_provenance(record)
        for field in REQUIRED_PROVENANCE_FIELDS:
            if prov.get(field) is None:
                raise BudgetMismatch(
                    "comparison provenance missing: %s is absent from record %s"
                    % (field, _record_label(record))
                )
    for record in records[1:]:
        prov = _comparison_provenance(record)
        for field in COMPARISON_PROVENANCE_FIELDS:
            if prov.get(field) != base_prov.get(field):
                raise BudgetMismatch(
                    "comparison provenance mismatch on %s: %r vs %r "
                    "(records must share binary, energy source, pinning, governor, "
                    "outlier filter and prefill protocol)"
                    % (field, base_prov.get(field), prov.get(field))
                )


def compare_records(records: list[dict], baseline_index: int = 0,
                    noise_sigma: float = DEFAULT_NOISE_SIGMA) -> dict:
    """Pareto-compare matched-budget records against the chosen baseline.

    A candidate is a ``WIN`` only when it Pareto-dominates the chosen baseline
    (dominating a third arm is never sufficient), and the baseline itself is
    never a ``WIN``. Differences smaller than the trial-spread-derived noise
    tolerance are treated as ties.
    """
    check_matched_budget(records)
    n = len(records)
    for record in records:
        _pareto_vector(record)
    if not (0 <= baseline_index < n):
        raise ValueError("baseline index out of range")
    base = records[baseline_index]

    results = []
    for i, record in enumerate(records):
        dominated_by = [j for j in range(n)
                        if j != i and dominates(records[j], record, noise_sigma)]
        dominates_list = [j for j in range(n)
                          if j != i and dominates(record, records[j], noise_sigma)]
        if i == baseline_index:
            status = "NOT A WIN"
            if dominated_by:
                reason = "baseline (never a WIN); dominated by %s" % ", ".join(
                    _record_label(records[j]) for j in dominated_by)
            else:
                reason = "baseline (never a WIN)"
        else:
            beats_baseline = dominates(record, base, noise_sigma)
            loses_to_baseline = dominates(base, record, noise_sigma)
            if beats_baseline:
                status = "WIN"
                reason = "dominates baseline %s" % _record_label(base)
            elif loses_to_baseline:
                status = "NOT A WIN"
                reason = "dominated by baseline %s" % _record_label(base)
            else:
                signals = {dim: _dim_signal(record, base, dim, noise_sigma)
                           for dim in PARETO_DIMS}
                efficiency_dims = ("energy_per_token", "latency_per_token", "resident_bytes")
                accuracy_better = signals["val_bpc"] == "better"
                efficiency_better = any(signals[dim] == "better" for dim in efficiency_dims)
                any_better = any(signal == "better" for signal in signals.values())
                any_worse = any(signal == "worse" for signal in signals.values())
                if not any_better and not any_worse:
                    status = "NOT A WIN"
                    reason = ("within noise tolerance vs %s (no measurable difference)"
                              % _record_label(base))
                elif accuracy_better and not efficiency_better:
                    status = "NOT A WIN"
                    reason = ("accuracy-only (no efficiency improvement beyond noise vs %s)"
                              % _record_label(base))
                elif efficiency_better and not accuracy_better:
                    status = "NOT A WIN"
                    reason = ("efficiency-only (no accuracy improvement beyond noise vs %s)"
                              % _record_label(base))
                else:
                    status = "NOT A WIN"
                    reason = ("mixed tradeoff (no Pareto dominance vs %s)"
                              % _record_label(base))
        results.append({
            "label": _record_label(record),
            "status": status,
            "reason": reason,
            "dominated_by": [_record_label(records[j]) for j in dominated_by],
            "dominates": [_record_label(records[j]) for j in dominates_list],
            "vector": _pareto_vector(record),
        })

    front = [r["label"] for r in results if not r["dominated_by"]]
    return {
        "schema": SCHEMA_COMPARE,
        "dims": list(PARETO_DIMS),
        "lower_is_better": True,
        "baseline": _record_label(base),
        "noise_sigma": float(noise_sigma),
        "budget": records[0].get("budget", {}),
        "pareto_front": front,
        "results": results,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _write_json(path: str | None, document: dict) -> None:
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if path:
        Path(path).write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)


def cmd_measure(args: argparse.Namespace) -> int:
    repo = Path(__file__).resolve().parents[1]
    extra_args = list(args.extra_arg or [])
    binary = Path(args.bin)
    if not binary.is_absolute():
        binary = (repo / binary).resolve() if not binary.exists() else binary.resolve()
    record = measure(
        checkpoint=Path(args.checkpoint).resolve(),
        binary=binary,
        val=Path(args.val).resolve(),
        repo=repo,
        seed=args.seed,
        tokens=args.tokens,
        prefill_tokens=args.prefill_tokens,
        warmups=args.warmups,
        trials=args.trials,
        cores=args.cores,
        watts_per_core=args.watts_per_core,
        outlier_sigma=args.outlier_sigma,
        params_budget=args.params_budget,
        extra_args=extra_args,
        label=args.label,
        governor=args.governor,
    )
    _write_json(args.out, record)
    if args.out:
        print("wubu_efficiency_pareto: wrote %s (val_bpc=%.4f energy_per_token=%.6g "
              "latency_per_token=%.4g ms resident_bytes=%d energy_source=%s)"
              % (args.out, record["val_bpc"], record["energy_per_token"],
                 record["latency_per_token"], record["resident_bytes"],
                 record["energy_source"]))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    records = []
    for path in args.records:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema") != SCHEMA_RECORD:
            print("compare ERROR: %s is not a %s record" % (path, SCHEMA_RECORD), file=sys.stderr)
            return 2
        records.append(record)
    baseline_index = 0
    if args.baseline:
        labels = [_record_label(r) for r in records]
        if args.baseline in labels:
            baseline_index = labels.index(args.baseline)
        else:
            try:
                baseline_index = int(args.baseline)
            except ValueError:
                print("compare ERROR: unknown baseline %r" % args.baseline, file=sys.stderr)
                return 2
    try:
        report = compare_records(records, baseline_index=baseline_index,
                                 noise_sigma=args.noise_sigma)
    except BudgetMismatch as exc:
        print("compare ERROR: %s" % exc, file=sys.stderr)
        return 2

    print("Pareto compare (lower is better): %s" % ", ".join(PARETO_DIMS))
    budget = report["budget"]
    print("matched budget: seed=%s tokens=%s params_budget=%s prefill_tokens=%s "
          "decode_tokens=%s warmups=%s trials=%s tokens_seen=%s train_seed=%s"
          % tuple(budget.get(field) for field in BUDGET_FIELDS))
    print("baseline=%s noise_sigma=%.3g" % (report["baseline"], report["noise_sigma"]))
    for res in report["results"]:
        vec = res["vector"]
        print("%-32s val_bpc=%.5f energy_per_token=%.6g latency_per_token=%.5g ms "
              "resident_bytes=%d" % (res["label"], vec["val_bpc"], vec["energy_per_token"],
                                     vec["latency_per_token"], int(vec["resident_bytes"])))
        print("    %s: %s" % (res["status"], res["reason"]))
    print("pareto_front: %s" % ", ".join(report["pareto_front"]))
    if args.out:
        _write_json(args.out, report)
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("measure", help="measure one checkpoint and emit one JSON record")
    m.add_argument("--checkpoint", required=True)
    m.add_argument("--bin", default=DEFAULT_BIN)
    m.add_argument("--val", required=True)
    m.add_argument("--seed", type=int, default=DEFAULT_SEED)
    m.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                   help="decode token budget per trial (default %d)" % DEFAULT_TOKENS)
    m.add_argument("--prefill-tokens", type=int, default=DEFAULT_PREFILL_TOKENS)
    m.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    m.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    m.add_argument("--cores", type=int, default=DEFAULT_CORES)
    m.add_argument("--watts-per-core", type=float, default=DEFAULT_WATTS_PER_CORE)
    m.add_argument("--outlier-sigma", type=float, default=DEFAULT_SIGMA)
    m.add_argument("--params-budget", type=int, default=None)
    m.add_argument("--label", default=None)
    m.add_argument("--governor", default=None,
                   help="optional cpufreq governor to attempt to apply (recorded honestly)")
    m.add_argument("--extra-arg", action="append", default=[],
                   help="extra CLI argument appended to the bench and eval commands (repeatable)")
    m.add_argument("--out", default=None)
    m.set_defaults(func=cmd_measure)

    c = sub.add_parser("compare", help="Pareto-compare matched-budget records")
    c.add_argument("records", nargs="+")
    c.add_argument("--baseline", default=None)
    c.add_argument("--noise-sigma", type=float, default=DEFAULT_NOISE_SIGMA,
                   help="multiplier on the robust trial-spread relative noise "
                        "tolerance; 0 disables tolerance (default %.1f)" % DEFAULT_NOISE_SIGMA)
    c.add_argument("--out", default=None)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, RuntimeError) as exc:
        print("wubu_efficiency_pareto ERROR: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
