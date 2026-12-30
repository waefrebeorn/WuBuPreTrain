#!/usr/bin/env python3
"""Write the remote bootstrap sitrep and result JSON from a finished session.

The RNG state is read from the saved checkpoint's ``sampler_rng`` key rather
than copied from the launch seed. If the checkpoint cannot be parsed the field
is left empty so the supervisor fails closed on an unverifiable upload.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

SCHEMA_SITREP = "wubu.gpu_full_send.sitrep"
SCHEMA_BOOTSTRAP_RESULT = "wubu.gpu_full_send.bootstrap_result"
DONE_RE = re.compile(
    r"\[WuBu\] Done! steps=(\d+) tokens=(\d+) time=[0-9.]+s \(([0-9.]+) tok/s\)"
)


def read_checkpoint_kv(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse a ``.wubu`` checkpoint header and return its KV metadata."""
    tool_path = Path(__file__).resolve().parents[2] / "scripts" / "wubu_ckpt_tool.py"
    spec = importlib.util.spec_from_file_location("wubu_ckpt_tool_sitrep", tool_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load checkpoint tool at {tool_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    info = module.parse_wubu_checkpoint(str(path), load_tensor_data=False)
    return dict(info.get("kv") or {})


def parse_train_log(path: str | os.PathLike[str]) -> tuple[int, int, float]:
    step = 0
    tokens = 0
    tokens_per_second = 0.0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = DONE_RE.search(line)
                if match:
                    step = int(match.group(1))
                    tokens = int(match.group(2))
                    tokens_per_second = float(match.group(3))
    except OSError:
        pass
    return step, tokens, tokens_per_second


def build_sitrep(
    *,
    save: str | os.PathLike[str],
    train_log: str | os.PathLike[str],
    seed: int,
    shard: str,
    train_rc: int,
    attempts: int,
    gpu_util: float,
    checkpoint_sha: str = "",
) -> dict[str, Any]:
    del seed  # the sitrep records the checkpoint's real RNG, never the seed
    del train_rc, attempts
    step, tokens, tokens_per_second = parse_train_log(train_log)
    kv: dict[str, Any] = {}
    if Path(save).is_file():
        try:
            kv = read_checkpoint_kv(save)
        except Exception:  # noqa: BLE001 - fail closed below
            kv = {}
    if step == 0 and "schedule_steps_done" in kv:
        try:
            step = int(kv["schedule_steps_done"])
        except (TypeError, ValueError):
            step = 0
    rng_state = kv.get("sampler_rng")
    if not isinstance(rng_state, (int, float, str)):
        rng_state = None
    payload: dict[str, Any] = {
        "schema": SCHEMA_SITREP,
        "step": step,
        "tokens_seen": tokens,
        "tokens_per_second": tokens_per_second,
        "gpu_utilization": float(gpu_util or 0.0),
        "optimizer_state": "has_opt_state" in kv and bool(kv.get("has_opt_state")),
        "rng_state": rng_state,
        "rng_source": "checkpoint:sampler_rng" if rng_state is not None else "",
        "data_offsets": {shard or "shard-0": tokens},
        "checkpoint_sha256": checkpoint_sha,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return payload


def build_bootstrap_result(
    *,
    sitrep: dict[str, Any],
    save: str | os.PathLike[str],
    backend: str,
    requested_backend: str,
    cpu_features: str,
    steps: int,
    stage: str,
    train_rc: int,
    attempts: int,
) -> dict[str, Any]:
    try:
        size = os.path.getsize(save)
    except OSError:
        size = 0
    payload = {
        "schema": SCHEMA_BOOTSTRAP_RESULT,
        "checkpoint": str(save),
        "checkpoint_bytes": size,
        "checkpoint_sha256": sitrep.get("checkpoint_sha256", ""),
        "backend": backend,
        "requested_backend": requested_backend,
        "cpu_features": cpu_features,
        "steps": int(steps),
        "stage": stage,
        "returncode": int(train_rc),
        "attempts": int(attempts),
        "step": sitrep.get("step", 0),
        "tokens_seen": sitrep.get("tokens_seen", 0),
        "tokens_per_second": sitrep.get("tokens_per_second", 0.0),
        "gpu_utilization": sitrep.get("gpu_utilization", 0.0),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if int(train_rc) != 0:
        payload["failure_reason"] = f"bootstrap_exit_{int(train_rc)}"
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", required=True)
    parser.add_argument("--train-log", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--requested-backend", default="")
    parser.add_argument("--cpu-features", default="unknown")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--stage", default="")
    parser.add_argument("--train-rc", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=0)
    parser.add_argument("--gpu-util", type=float, default=0.0)
    parser.add_argument("--checkpoint-sha", default="")
    parser.add_argument("--shard", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    sitrep = build_sitrep(
        save=args.save,
        train_log=args.train_log,
        seed=args.seed,
        shard=args.shard,
        train_rc=args.train_rc,
        attempts=args.attempts,
        gpu_util=args.gpu_util,
        checkpoint_sha=args.checkpoint_sha,
    )
    _write_json(Path(args.train_log).parent / "sitrep.json", sitrep)
    result = build_bootstrap_result(
        sitrep=sitrep,
        save=args.save,
        backend=args.backend,
        requested_backend=args.requested_backend,
        cpu_features=args.cpu_features,
        steps=args.steps,
        stage=args.stage,
        train_rc=args.train_rc,
        attempts=args.attempts,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
