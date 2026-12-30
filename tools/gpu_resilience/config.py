"""Configurable policy for live-synced GPU training resilience.

Nothing here is a fixed training hyperparameter: every threshold below can be
overridden from JSON (``load_config``) or environment variables, and the
defaults are operational starting points documented in
``docs/GPU_RESILIENCE_PLAN.md``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
from typing import Any


PROVIDER_KAGGLE = "kaggle_dual_t4"
PROVIDER_COLAB = "colab_t4"
PROVIDER_CPU = "cpu"


@dataclass(frozen=True)
class NodeSpec:
    """One training node and the shard range it owns initially."""

    name: str
    provider: str
    shard_count: int = 1
    max_session_sec: float = 9 * 3600.0
    account_id: str = "default"


@dataclass(frozen=True)
class ProviderQuota:
    """Per-provider free-tier allowance. Enforced, never circumvented."""

    provider: str
    max_sessions: int = 2
    max_gpu_hours: float = 30.0
    window_sec: float = 7 * 24 * 3600.0
    cooldown_sec: float = 600.0
    stagger_sec: float = 0.0
    account_id: str = "default"


@dataclass(frozen=True)
class ResilienceConfig:
    """All resilience knobs; override via JSON or ``WUBU_RESILIENCE_*`` env."""

    nodes: tuple[NodeSpec, ...] = (
        NodeSpec(name="kaggle", provider=PROVIDER_KAGGLE, shard_count=2),
        NodeSpec(name="colab", provider=PROVIDER_COLAB, shard_count=2),
        NodeSpec(name="cpu", provider=PROVIDER_CPU, shard_count=2, max_session_sec=0.0),
    )
    providers: tuple[ProviderQuota, ...] = (
        ProviderQuota(provider=PROVIDER_KAGGLE, stagger_sec=0.0),
        ProviderQuota(provider=PROVIDER_COLAB, stagger_sec=6 * 3600.0),
        ProviderQuota(
            provider=PROVIDER_CPU,
            max_sessions=1_000_000,
            max_gpu_hours=1_000_000.0,
            window_sec=0.0,
            cooldown_sec=0.0,
            stagger_sec=0.0,
        ),
    )

    # Asynchronous quorum (fraction of currently live nodes, never of dead).
    # 0.5 lets one of two live nodes commit when the peer is silent, so a
    # vanished session never blocks the round; fencing guards state safety.
    node_ttl_sec: float = 90.0
    quorum_fraction: float = 0.5
    min_live_nodes: int = 1

    # Fenced leases.
    lease_ttl_sec: float = 120.0
    lease_renew_sec: float = 30.0

    # Checkpoint cadence (Young/Daly) bounds.
    checkpoint_min_interval_sec: float = 60.0
    checkpoint_max_interval_sec: float = 3600.0
    default_checkpoint_cost_sec: float = 10.0
    default_failure_interval_sec: float = 3600.0
    restart_cost_sec: float = 0.0
    failure_interval_ema: float = 0.3
    checkpoint_cost_ema: float = 0.3

    # Atomic checkpoints.
    keep_generations: int = 3

    # Planned handoff before a session deadline.
    handoff_safety_margin_sec: float = 300.0
    min_work_window_sec: float = 120.0

    # Relaunch, circuit breaker, CPU fallback.
    backoff_base_sec: float = 5.0
    backoff_max_sec: float = 300.0
    backoff_jitter: float = 0.25
    capacity_retry_sec: float = 300.0
    breaker_failure_threshold: int = 3
    breaker_open_sec: float = 120.0
    cpu_fallback_provider: str = PROVIDER_CPU

    # Durable state.
    state_namespace: str = "wubu-training"
    state_dir: str = ""
    hf_state_repo: str = ""
    hf_state_revision: str = "main"

    # Deterministic jitter seed (tests may pass their own rng).
    rng_seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def provider(self, name: str) -> ProviderQuota:
        for quota in self.providers:
            if quota.provider == name:
                return quota
        raise KeyError(f"unknown provider quota: {name}")

    def node(self, name: str) -> NodeSpec:
        for node in self.nodes:
            if node.name == name:
                return node
        raise KeyError(f"unknown node: {name}")

    def with_overrides(self, **changes: Any) -> "ResilienceConfig":
        return replace(self, **changes)


def _parse_config(payload: dict[str, Any]) -> ResilienceConfig:
    nodes_raw = payload.pop("nodes", None)
    providers_raw = payload.pop("providers", None)
    valid = {f for f in ResilienceConfig.__dataclass_fields__}
    unknown = set(payload) - valid
    if unknown:
        raise ValueError(f"unknown resilience config keys: {sorted(unknown)}")
    cfg = ResilienceConfig(**{k: payload[k] for k in payload if k in valid})
    if nodes_raw is not None:
        cfg = replace(
            cfg,
            nodes=tuple(
                NodeSpec(**node) if isinstance(node, dict) else node for node in nodes_raw
            ),
        )
    if providers_raw is not None:
        cfg = replace(
            cfg,
            providers=tuple(
                ProviderQuota(**quota) if isinstance(quota, dict) else quota
                for quota in providers_raw
            ),
        )
    return cfg


def load_config(path: str | os.PathLike[str] | None = None) -> ResilienceConfig:
    """Load a JSON config and apply ``WUBU_RESILIENCE_*`` environment overrides."""
    payload: dict[str, Any] = {}
    if path is not None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("resilience config must be a JSON object")
    cfg = _parse_config(payload) if payload else ResilienceConfig()

    env_map = {
        "WUBU_RESILIENCE_STATE_DIR": "state_dir",
        "WUBU_RESILIENCE_HF_REPO": "hf_state_repo",
        "WUBU_RESILIENCE_HF_REVISION": "hf_state_revision",
        "WUBU_RESILIENCE_NAMESPACE": "state_namespace",
        "WUBU_RESILIENCE_LEASE_TTL": ("lease_ttl_sec", float),
        "WUBU_RESILIENCE_NODE_TTL": ("node_ttl_sec", float),
        "WUBU_RESILIENCE_KEEP_GENERATIONS": ("keep_generations", int),
        "WUBU_RESILIENCE_CHECKPOINT_MIN": ("checkpoint_min_interval_sec", float),
        "WUBU_RESILIENCE_CHECKPOINT_MAX": ("checkpoint_max_interval_sec", float),
        "WUBU_RESILIENCE_CAPACITY_RETRY": ("capacity_retry_sec", float),
        "WUBU_RESILIENCE_RNG_SEED": ("rng_seed", int),
    }
    changes: dict[str, Any] = {}
    for env_name, target in env_map.items():
        value = os.environ.get(env_name)
        if value is None:
            continue
        if isinstance(target, tuple):
            field_name, cast = target
            changes[field_name] = cast(value)
        else:
            changes[target] = value
    if changes:
        cfg = replace(cfg, **changes)
    return cfg
