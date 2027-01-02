"""Shared state layout, checksums, atomic IO and data structures.

Keeps the wire format transport-agnostic: every backend stores the same keys
and JSON payloads, so a local-directory run and a Hugging Face repo run share
one coordinator/worker implementation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable

from . import (
    SCHEMA_CLUSTER,
    SCHEMA_DELTA,
    SCHEMA_HEARTBEAT,
    SCHEMA_LEASE,
    SCHEMA_NODE,
    SCHEMA_ROUND,
)

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1
DEFAULT_CHUNK_SIZE = 1024 * 1024


class ProtocolError(RuntimeError):
    """Raised when cluster state violates the wire contract."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def utc_epoch() -> float:
    return time.time()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fnv1a64(data: bytes, offset: int = FNV_OFFSET) -> int:
    h = offset
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & MASK64
    return h


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def atomic_write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ProtocolError(f"expected JSON object in {path}")
    return data


def strict_loads(text: str) -> Any:
    def reject_constant(token: str):
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(text, parse_constant=reject_constant)


def finite(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


class Layout:
    """Canonical transport keys for every cluster artifact."""

    CLUSTER = "cluster.json"
    DONE = "final/done.json"
    FINAL_REPORT = "final/report.json"
    CURRENT_MODEL = "current/model.wubu"
    CURRENT_META = "current/model.json"
    COORDINATOR_LOCK = "locks/coordinator.json"

    @staticmethod
    def node(node_id: str) -> str:
        return f"membership/nodes/{node_id}.json"

    @staticmethod
    def heartbeat(node_id: str) -> str:
        return f"heartbeats/{node_id}.json"

    @staticmethod
    def shard(index: int) -> str:
        return f"shards/shard_{index:03d}.txt"

    @staticmethod
    def round_manifest(round_id: int) -> str:
        return f"rounds/{round_id:04d}/manifest.json"

    @staticmethod
    def lease(round_id: int, node_id: str) -> str:
        return f"rounds/{round_id:04d}/leases/{node_id}.json"

    @staticmethod
    def delta(round_id: int, node_id: str) -> str:
        return f"rounds/{round_id:04d}/deltas/{node_id}.wubu"

    @staticmethod
    def delta_meta(round_id: int, node_id: str) -> str:
        return f"rounds/{round_id:04d}/deltas/{node_id}.json"

    @staticmethod
    def merged(round_id: int) -> str:
        return f"rounds/{round_id:04d}/merged.wubu"

    @staticmethod
    def gate(round_id: int) -> str:
        return f"rounds/{round_id:04d}/gate.json"

    @staticmethod
    def committed(round_id: int) -> str:
        return f"rounds/{round_id:04d}/committed.json"

    @staticmethod
    def result(round_id: int) -> str:
        return f"rounds/{round_id:04d}/result.json"

    @staticmethod
    def requests(round_id: int) -> str:
        return f"rounds/{round_id:04d}/requests"


@dataclass
class TrainingSpec:
    """Real wubu_fast training configuration shared by workers and baselines."""

    steps: int = 8
    batch: int = 4
    lr: float = 0.003
    seed: int = 7
    scale: str = "tiny"
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 2
    ctx_len: int = 32
    d_ff: int = 64
    checkpoint_every_steps: int = 0
    extra_args: list[str] = field(default_factory=list)

    def geometry_args(self) -> list[str]:
        args = [
            "--scale", str(self.scale),
            "--d-model", str(self.d_model),
            "--n-layers", str(self.n_layers),
            "--n-heads", str(self.n_heads),
            "--ctx-len", str(self.ctx_len),
            "--ff", str(self.d_ff),
        ]
        args.extend(str(x) for x in self.extra_args)
        return args

    def train_args(self, train_path: str, save_path: str, *, resume_path: str | None,
                   steps: int | None = None, val_path: str | None = None) -> list[str]:
        args = [
            "--train", str(train_path),
            "--steps", str(self.steps if steps is None else steps),
            "--batch", str(self.batch),
            "--lr", repr(self.lr),
            "--seed", str(self.seed),
            "--workers", "1",
            *self.geometry_args(),
            "--save", str(save_path),
        ]
        if resume_path:
            args.extend(["--resume", str(resume_path)])
        if val_path:
            args.extend(["--val", str(val_path)])
        return args

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSpec":
        known = {f for f in cls.__dataclass_fields__ if f != "extra_args"}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "extra_args" in data and isinstance(data["extra_args"], list):
            kwargs["extra_args"] = [str(x) for x in data["extra_args"]]
        return cls(**kwargs)


@dataclass
class OuterSpec:
    """DiLoCo-style outer optimizer configuration passed to the C helper."""

    outer_lr: float = 1.0
    momentum: float = 0.0
    staleness_decay: float = 0.0
    consensus_blend: float = 0.0
    curvature: float = 1e-8
    max_bn2: float = 0.9
    eps: float = 1e-9
    max_tangent_norm: float = 1.0
    max_staleness: int = 2
    max_delta_ratio: float = 4.0
    max_tensor_growth: float = 8.0
    max_tensor_floor: float = 8.0
    max_update_ratio: float = 2.0
    max_abs_param: float = 1e6
    tokens_per_worker: int = 0
    inner_steps: int = 1
    blend_mode: str = "einstein"
    blend_alpha: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OuterSpec":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


def make_cluster_config(
    *,
    binary: str,
    outer_bin: str,
    corpus_sha256: str,
    val_path: str,
    val_sha256: str,
    shards: list[dict[str, Any]],
    label_shards: list[dict[str, Any]],
    initial_ckpt_sha256: str,
    initial_bpc: float,
    initial_summary: dict[str, Any],
    training: TrainingSpec,
    outer: OuterSpec,
    rounds: int,
    min_workers: int,
    expected_nodes: int,
    lease_ttl: float,
    heartbeat_interval: float,
    round_deadline: float,
    join_window: float,
    gate_tolerance: float,
    provider_accounts: dict[str, str],
    tdp_watts: float,
    val_domains: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_CLUSTER,
        "binary": binary,
        "outer_bin": outer_bin,
        "corpus_sha256": corpus_sha256,
        "val_sha256": val_sha256,
        "val_domains": val_domains or {},
        "shards": shards,
        "label_shards": label_shards,
        "initial_ckpt_sha256": initial_ckpt_sha256,
        "initial_bpc": initial_bpc,
        "initial_model": initial_summary,
        "training": training.to_dict(),
        "outer": outer.to_dict(),
        "rounds": rounds,
        "min_workers": min_workers,
        "expected_nodes": expected_nodes,
        "lease_ttl": lease_ttl,
        "heartbeat_interval": heartbeat_interval,
        "round_deadline": round_deadline,
        "join_window": join_window,
        "gate_tolerance": gate_tolerance,
        "provider_accounts": provider_accounts,
        "tdp_watts": tdp_watts,
        "created_at": utc_now(),
    }


def make_node_record(
    *,
    node_id: str,
    provider: str,
    account: str,
    pid: int,
    capacity: int = 1,
    host: str | None = None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_NODE,
        "node_id": node_id,
        "provider": provider,
        "account": account,
        "pid": pid,
        "capacity": capacity,
        "host": host or os.uname().nodename,
        "status": "joining",
        "joined_at": utc_now(),
        "joined_epoch": utc_epoch(),
    }


def make_heartbeat(
    *,
    node_id: str,
    provider: str,
    account: str,
    status: str,
    round_id: int,
    work_units: int = 0,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_HEARTBEAT,
        "node_id": node_id,
        "provider": provider,
        "account": account,
        "status": status,
        "round": round_id,
        "work_units": work_units,
        "pid": os.getpid(),
        "ts": utc_now(),
        "ts_epoch": utc_epoch(),
    }


def make_lease(
    *,
    node_id: str,
    round_id: int,
    lease_id: str,
    base_sha256: str,
    shard: str,
    lease_ttl: float,
    role: str = "worker",
) -> dict[str, Any]:
    now = utc_epoch()
    return {
        "schema": SCHEMA_LEASE,
        "lease_id": lease_id,
        "node_id": node_id,
        "round": round_id,
        "role": role,
        "base_sha256": base_sha256,
        "shard": shard,
        "acquired_epoch": now,
        "heartbeat_epoch": now,
        "expires_epoch": now + lease_ttl,
        "status": "active",
    }


def make_delta_meta(
    *,
    round_id: int,
    node_id: str,
    base_sha256: str,
    delta_sha256: str,
    size_bytes: int,
    shard_key: str,
    shard_sha256: str,
    summary: dict[str, Any],
    training: TrainingSpec,
    steps: int,
    tokens_seen: int,
    steps_done: int,
    train_seconds: float,
    cpu_seconds: float,
    pid: int,
    provider: str,
    account: str,
    resumed_from: str | None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_DELTA,
        "round": round_id,
        "node_id": node_id,
        "base_sha256": base_sha256,
        "sha256": delta_sha256,
        "size_bytes": size_bytes,
        "shard_key": shard_key,
        "shard_sha256": shard_sha256,
        "checkpoint": summary,
        "training": training.to_dict(),
        "steps": steps,
        "steps_done": steps_done,
        "tokens_seen": tokens_seen,
        "train_seconds": train_seconds,
        "cpu_seconds": cpu_seconds,
        "pid": pid,
        "provider": provider,
        "account": account,
        "resumed_from": resumed_from,
        "created_at": utc_now(),
    }


def make_round_manifest(
    *,
    round_id: int,
    base_key: str,
    base_sha256: str,
    assignments: dict[str, dict[str, Any]],
    training: TrainingSpec,
    outer: OuterSpec,
    min_workers: int,
    lease_ttl: float,
    deadline_epoch: float,
    provider_accounts: dict[str, str],
    tokens_per_worker: int,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_ROUND,
        "round": round_id,
        "base_key": base_key,
        "base_sha256": base_sha256,
        "assignments": assignments,
        "training": training.to_dict(),
        "outer": outer.to_dict(),
        "min_workers": min_workers,
        "lease_ttl": lease_ttl,
        "deadline_epoch": deadline_epoch,
        "deadline": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                  time.gmtime(deadline_epoch)),
        "provider_accounts": provider_accounts,
        "tokens_per_worker": tokens_per_worker,
        "created_at": utc_now(),
    }


def parse_transport_spec(spec: str) -> tuple[str, str]:
    """Parse ``local:<path>`` or ``hf:<owner>/<repo>`` into (kind, value)."""
    if not spec or ":" not in spec:
        raise ProtocolError(
            "transport must be 'local:<dir>' or 'hf:<owner>/<repo>'")
    kind, value = spec.split(":", 1)
    kind = kind.strip().lower()
    value = value.strip()
    if kind not in ("local", "hf") or not value:
        raise ProtocolError(
            f"unsupported transport spec: {spec!r}")
    return kind, value


def account_allowed(
    *,
    provider: str,
    account: str,
    provider_accounts: dict[str, str],
) -> tuple[bool, str]:
    """Enforce one account per provider; reject mismatched/unknown accounts."""
    expected = provider_accounts.get(provider)
    if expected is None:
        return False, f"provider {provider!r} is not configured for this cluster"
    if account != expected:
        return False, (
            f"account mismatch for provider {provider!r}: "
            f"cluster allows one account per provider"
        )
    return True, "ok"


def summarize_membership(nodes: Iterable[dict[str, Any]]) -> dict[str, str]:
    accounts: dict[str, set[str]] = {}
    for node in nodes:
        provider = str(node.get("provider", ""))
        account = str(node.get("account", ""))
        accounts.setdefault(provider, set()).add(account)
    return {p: ",".join(sorted(a)) for p, a in accounts.items()}


def node_heartbeat_fresh(
    heartbeat: dict[str, Any] | None,
    *,
    now: float,
    lease_ttl: float,
) -> bool:
    if not heartbeat:
        return False
    ts = heartbeat.get("ts_epoch")
    if not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
        return False
    return (now - float(ts)) <= float(lease_ttl)
