"""Wrapper around the C ``wubu_aether_outer`` DiLoCo outer-optimizer helper."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

from .protocol import OuterSpec, strict_loads


class OuterError(RuntimeError):
    """Raised when the outer optimizer rejects or fails a merge."""


def build_outer_command(
    outer_bin: str | os.PathLike[str],
    *,
    base_path: str | os.PathLike[str],
    deltas: list[dict[str, Any]],
    out_path: str | os.PathLike[str],
    outer: OuterSpec,
    step_add: int,
    tokens_add: int,
    round_id: int,
    velocity_in: str | os.PathLike[str] | None = None,
    velocity_out: str | os.PathLike[str] | None = None,
    json_out: str | os.PathLike[str] | None = None,
    best_val_bpc: float | None = None,
    last_train_loss: float | None = None,
    tokens_per_worker: int | None = None,
    inner_steps: int | None = None,
) -> list[str]:
    cmd: list[str] = [
        str(outer_bin),
        "--base", str(base_path),
        "--out", str(out_path),
        "--round", str(int(round_id)),
        "--outer-lr", repr(float(outer.outer_lr)),
        "--momentum", repr(float(outer.momentum)),
        "--staleness-decay", repr(float(outer.staleness_decay)),
        "--consensus-blend", repr(float(outer.consensus_blend)),
        "--curvature", repr(float(outer.curvature)),
        "--max-bn2", repr(float(outer.max_bn2)),
        "--eps", repr(float(outer.eps)),
        "--max-tangent-norm", repr(float(outer.max_tangent_norm)),
        "--max-staleness", str(int(outer.max_staleness)),
        "--max-delta-ratio", repr(float(outer.max_delta_ratio)),
        "--max-update-ratio", repr(float(outer.max_update_ratio)),
        "--max-abs-param", repr(float(outer.max_abs_param)),
        "--blend-mode", str(outer.blend_mode),
        "--blend-alpha", repr(float(outer.blend_alpha)),
        "--step-add", str(int(step_add)),
        "--tokens-add", str(int(tokens_add)),
        "--tokens-per-worker", str(int(tokens_per_worker if tokens_per_worker is not None else outer.tokens_per_worker or 1)),
        "--inner-steps", str(int(inner_steps if inner_steps is not None else outer.inner_steps or 1)),
    ]
    for delta in deltas:
        path = str(delta["path"])
        if "," in path:
            raise OuterError(f"comma is not allowed in delta path: {path!r}")
        weight = float(delta.get("weight", 1.0))
        staleness = float(delta.get("staleness", 0.0))
        cmd.extend(["--delta", f"{path},{weight!r},{staleness!r}"])
    if velocity_in:
        cmd.extend(["--velocity-in", str(velocity_in)])
    if velocity_out:
        cmd.extend(["--velocity-out", str(velocity_out)])
    if json_out:
        cmd.extend(["--json-out", str(json_out)])
    if best_val_bpc is not None:
        cmd.extend(["--best-val-bpc", repr(float(best_val_bpc))])
    if last_train_loss is not None:
        cmd.extend(["--last-train-loss", repr(float(last_train_loss))])
    return cmd


def run_outer(
    outer_bin: str | os.PathLike[str],
    *,
    base_path: str | os.PathLike[str],
    deltas: list[dict[str, Any]],
    out_path: str | os.PathLike[str],
    outer: OuterSpec,
    step_add: int = 1,
    tokens_add: int = 0,
    round_id: int = 0,
    velocity_in: str | os.PathLike[str] | None = None,
    velocity_out: str | os.PathLike[str] | None = None,
    json_out: str | os.PathLike[str] | None = None,
    best_val_bpc: float | None = None,
    last_train_loss: float | None = None,
    tokens_per_worker: int | None = None,
    inner_steps: int | None = None,
    shape_agnostic: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    report_path = Path(json_out) if json_out else Path(str(out_path) + ".outer.json")
    if shape_agnostic:
        try:
            from scripts import wubu_universal_merge as universal_merge
        except ImportError as exc:
            raise OuterError(
                f"shape-agnostic merge wrapper unavailable: {exc}") from exc
        report_path.parent.mkdir(parents=True, exist_ok=True)
        result = universal_merge.merge(
            base_path,
            deltas,
            out_path,
            outer_bin=outer_bin,
            outer_spec=outer,
            step_add=step_add,
            tokens_add=tokens_add,
            round_id=round_id,
            velocity_in=velocity_in,
            velocity_out=velocity_out,
            json_out=report_path,
            best_val_bpc=best_val_bpc,
            last_train_loss=last_train_loss,
            tokens_per_worker=tokens_per_worker,
            inner_steps=inner_steps,
            timeout=timeout,
        )
        if not result.get("accepted"):
            reasons = [str(r) for r in result.get("reasons") or []]
            payload = {
                key: value for key, value in result.items() if key != "report"
            }
            payload["accepted"] = 0
            payload["rejected_count"] = len(deltas)
            payload["reasons"] = reasons
            try:
                tmp_report = report_path.with_name(f".{report_path.name}.tmp")
                tmp_report.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
                os.replace(tmp_report, report_path)
            except OSError:
                pass
            raise OuterError(
                f"shape-agnostic merge rejected: {','.join(reasons)}")
        report = result.get("report")
        if not isinstance(report, dict):
            report = {"accepted": len(deltas), "rejected_count": 0}
        report = dict(report)
        report["merge_mode"] = result.get("mode")
        return report
    cmd = build_outer_command(
        outer_bin,
        base_path=base_path,
        deltas=deltas,
        out_path=out_path,
        outer=outer,
        step_add=step_add,
        tokens_add=tokens_add,
        round_id=round_id,
        velocity_in=velocity_in,
        velocity_out=velocity_out,
        json_out=report_path,
        best_val_bpc=best_val_bpc,
        last_train_loss=last_train_loss,
        tokens_per_worker=tokens_per_worker,
        inner_steps=inner_steps,
    )
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=str(Path(outer_bin).resolve().parent)
        )
    except subprocess.TimeoutExpired as exc:
        raise OuterError(f"outer optimizer timed out after {timeout}s") from exc
    except OSError as exc:
        raise OuterError(f"cannot execute outer optimizer {outer_bin}: {exc}") from exc
    if proc.returncode != 0:
        raise OuterError(
            f"outer optimizer failed rc={proc.returncode}: "
            f"{(proc.stderr or proc.stdout)[-2000:]}"
        )
    if not report_path.is_file():
        raise OuterError("outer optimizer produced no JSON report")
    try:
        report = strict_loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OuterError(f"cannot parse outer report: {exc}") from exc
    if not isinstance(report, dict):
        raise OuterError("outer report is not a JSON object")
    return report
