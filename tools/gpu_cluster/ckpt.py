"""Checkpoint validation helpers backed by scripts/wubu_ckpt_tool.py."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CKPT_TOOL_PATH = _REPO_ROOT / "scripts" / "wubu_ckpt_tool.py"
_CKPT_TOOL = None

GEOMETRY_KV_KEYS = (
    "d_model",
    "n_layers",
    "n_heads",
    "d_ff",
    "vocab_size",
    "ctx_len",
    "n_loops",
    "euclidean_mode",
    "mla_rank",
    "ssm_mask",
    "mtp_steps",
    "patch_size",
    "delta_mem",
    "tie_embeddings",
    "ffn_act",
)


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be parsed or fails validation."""


def _load_tool():
    global _CKPT_TOOL
    if _CKPT_TOOL is None:
        spec = importlib.util.spec_from_file_location(
            "wubu_ckpt_tool_sync_cluster", str(_CKPT_TOOL_PATH))
        if spec is None or spec.loader is None:
            raise CheckpointError(f"cannot load {_CKPT_TOOL_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CKPT_TOOL = module
    return _CKPT_TOOL


def inspect_checkpoint(path: str | Path, *, workers: int = 1) -> dict[str, Any]:
    tool = _load_tool()
    try:
        info = tool.parse_wubu_checkpoint(
            str(path), load_tensor_data=False, workers=max(1, int(workers)))
    except Exception as exc:  # CkptError and parse errors must fail closed.
        raise CheckpointError(f"{path}: {exc}") from exc
    return info


def summarize(info: dict[str, Any], *, path: str | None = None) -> dict[str, Any]:
    kv = info.get("kv") or {}
    tensors = []
    for tensor in info.get("tensors") or []:
        tensors.append({
            "name": str(tensor.get("name")),
            "n_elems": int(tensor.get("n_elems") or 0),
            "l2_norm": float(tensor.get("l2_norm") or 0.0),
            "min": float(tensor.get("min") or 0.0),
            "max": float(tensor.get("max") or 0.0),
            "nan_count": int(tensor.get("nan_count") or 0),
            "inf_count": int(tensor.get("inf_count") or 0),
            "sha256": tensor.get("sha256"),
        })
    return {
        "path": str(path if path is not None else info.get("path")),
        "healthy": bool(info.get("healthy")),
        "checksum_ok": bool(info.get("checksum_ok")),
        "crc32c_ok": bool(info.get("crc32c_ok", True)),
        "errors": list(info.get("errors") or []),
        "sha256": str(info.get("sha256") or ""),
        "file_size": int(info.get("file_size") or 0),
        "step": int(info.get("step") or 0),
        "tokens_seen": int(info.get("tokens_seen") or 0),
        "best_val_bpc": float(info.get("best_val_bpc") or 0.0),
        "last_train_loss": float(info.get("last_train_loss") or 0.0),
        "n_tensors": int(info.get("n_tensors") or 0),
        "total_elems": int(info.get("total_elems") or 0),
        "total_nans": int(info.get("total_nans") or 0),
        "total_infs": int(info.get("total_infs") or 0),
        "trailing_bytes": int(info.get("trailing_bytes") or 0),
        "tensor_manifest_sha256": str(info.get("tensor_manifest_sha256") or ""),
        "geometry": {key: kv.get(key) for key in GEOMETRY_KV_KEYS if key in kv},
        "tensors": tensors,
    }


def summarize_checkpoint(path: str | Path, *, workers: int = 1) -> dict[str, Any]:
    return summarize(inspect_checkpoint(path, workers=workers), path=str(path))


def validate_summary(summary: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if not summary.get("healthy"):
        reasons.append("checkpoint_not_healthy")
    if not summary.get("checksum_ok"):
        reasons.append("checksum_mismatch")
    if not summary.get("crc32c_ok", True):
        reasons.append("crc32c_mismatch")
    if int(summary.get("n_tensors") or 0) <= 0:
        reasons.append("empty_checkpoint")
    if int(summary.get("total_nans") or 0) > 0:
        reasons.append("nan_tensor")
    if int(summary.get("total_infs") or 0) > 0:
        reasons.append("inf_tensor")
    if int(summary.get("trailing_bytes") or 0) > 0:
        reasons.append("trailing_bytes")
    if summary.get("errors"):
        reasons.append("checkpoint_errors")
    for tensor in summary.get("tensors") or []:
        if int(tensor.get("nan_count") or 0) > 0:
            reasons.append(f"nan_tensor:{tensor.get('name')}")
            break
        if int(tensor.get("inf_count") or 0) > 0:
            reasons.append(f"inf_tensor:{tensor.get('name')}")
            break
    return reasons


def geometry_mismatches(base: dict[str, Any], delta: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if int(base.get("n_tensors") or 0) != int(delta.get("n_tensors") or 0):
        reasons.append("tensor_count_mismatch")
    if int(base.get("total_elems") or 0) != int(delta.get("total_elems") or 0):
        reasons.append("total_elems_mismatch")
    base_shapes = [(t.get("name"), int(t.get("n_elems") or 0))
                   for t in base.get("tensors") or []]
    delta_shapes = [(t.get("name"), int(t.get("n_elems") or 0))
                    for t in delta.get("tensors") or []]
    if base_shapes != delta_shapes:
        reasons.append("tensor_shapes_mismatch")
    base_geo = base.get("geometry") or {}
    delta_geo = delta.get("geometry") or {}
    for key in GEOMETRY_KV_KEYS:
        if key in base_geo or key in delta_geo:
            if base_geo.get(key) != delta_geo.get(key):
                reasons.append(f"geometry_mismatch:{key}")
    return reasons


def poison_reasons(
    base: dict[str, Any],
    delta: dict[str, Any],
    *,
    max_param_growth: float,
    norm_floor: float = 8.0,
) -> list[str]:
    """Flag checkpoints whose per-tensor norm exploded relative to the base."""
    reasons: list[str] = []
    if not (max_param_growth > 0.0) or not math.isfinite(max_param_growth):
        return ["invalid_max_param_growth"]
    delta_by_name = {t.get("name"): t for t in delta.get("tensors") or []}
    for tensor in base.get("tensors") or []:
        name = tensor.get("name")
        other = delta_by_name.get(name)
        if other is None:
            reasons.append(f"missing_tensor:{name}")
            continue
        base_l2 = abs(float(tensor.get("l2_norm") or 0.0))
        delta_l2 = abs(float(other.get("l2_norm") or 0.0))
        if not math.isfinite(delta_l2):
            reasons.append(f"non_finite_norm:{name}")
            continue
        limit = max(base_l2 * float(max_param_growth), norm_floor)
        if delta_l2 > limit:
            reasons.append(f"poison_norm:{name}")
            break
    return reasons


def load_tensor_arrays(path: str | Path) -> dict[str, Any]:
    info = _load_tool().parse_wubu_checkpoint(
        str(path), load_tensor_data=True, workers=1)
    arrays = info.get("_arrays")
    if not isinstance(arrays, dict):
        raise CheckpointError(f"{path}: tensor arrays unavailable")
    return arrays


def delta_norm_ratio(base_path: str | Path, delta_path: str | Path) -> float:
    """Return ||delta - base||_2 / max(||base||_2, eps) over all parameters."""
    base_arrays = load_tensor_arrays(base_path)
    delta_arrays = load_tensor_arrays(delta_path)
    if set(base_arrays) != set(delta_arrays):
        raise CheckpointError("checkpoint tensor sets do not match")
    base_sq = 0.0
    diff_sq = 0.0
    for name, arr in base_arrays.items():
        other = delta_arrays[name]
        if len(arr) != len(other):
            raise CheckpointError(f"tensor length mismatch for {name}")
        for i in range(len(arr)):
            b = float(arr[i])
            d = float(other[i])
            base_sq += b * b
            diff = d - b
            diff_sq += diff * diff
    denom = math.sqrt(base_sq)
    if denom < 1e-8:
        denom = 1e-8
    return math.sqrt(diff_sq) / denom


def validate_delta_summary(
    base: dict[str, Any],
    delta: dict[str, Any],
    *,
    max_param_growth: float,
    require_tokens_progress: bool = True,
    delta_norm_ratio: float | None = None,
    max_delta_ratio: float = 4.0,
    norm_floor: float = 8.0,
) -> list[str]:
    reasons = validate_summary(delta)
    reasons.extend(geometry_mismatches(base, delta))
    if delta_norm_ratio is not None:
        if not math.isfinite(delta_norm_ratio) or delta_norm_ratio > max_delta_ratio:
            reasons.append("poison_delta_norm")
    reasons.extend(poison_reasons(
        base, delta, max_param_growth=max_param_growth, norm_floor=norm_floor))
    if require_tokens_progress:
        if int(delta.get("tokens_seen") or 0) < int(base.get("tokens_seen") or 0):
            reasons.append("tokens_seen_regressed")
    return reasons


def tensor_digest(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_tensors": summary.get("n_tensors"),
        "total_elems": summary.get("total_elems"),
        "tensor_manifest_sha256": summary.get("tensor_manifest_sha256"),
        "geometry": summary.get("geometry"),
    }
