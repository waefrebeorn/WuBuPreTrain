"""WuBu GPU resilience layer for live-synced dual-node training.

This package is intentionally decoupled from ``tools/gpu_full_send`` and
``tools/gpu_cluster`` so later lanes can wire it in without touching them.
Every operational knob is data (see :mod:`tools.gpu_resilience.config`) and
every time-dependent decision goes through an injectable clock so the
fault-injection tests are deterministic.

Public surface:
  config       - configurable node/provider/quota/cadence policies
  clock        - real and deterministic fake clocks
  store        - durable coordinator state (local dir, Hugging Face repo)
  lease        - fenced leases with monotonic epochs
  quorum       - asynchronous live-node quorum
  checkpoint   - atomic two-phase checkpoints with checksums and N-generation keep
  cadence      - Young/Daly checkpoint interval from measured cost and failure rate
  handoff      - planned pre-deadline save and release
  quota        - per-provider quota ledger and staggered scheduling
  relaunch     - backoff+jitter, circuit breaker, CPU fallback and handback
  assignment   - dead-node shard and data-offset reassignment
  coordinator  - wiring + durable resume across coordinator restarts
"""

from __future__ import annotations

from .assignment import AssignmentPlan, ShardAssigner, ShardAssignment
from .cadence import (
    CadencePolicy,
    CheckpointCadence,
    young_daly_interval,
    young_interval,
)
from .checkpoint import CheckpointManager, CheckpointManifest
from .clock import Clock, FakeClock, SystemClock
from .config import (
    NodeSpec,
    ProviderQuota,
    ResilienceConfig,
    load_config,
)
from .coordinator import (
    CoordinatorError,
    ResilienceCoordinator,
    StaleEpochError,
)
from .handoff import HandoffController, HandoffDecision
from .lease import Lease, LeaseDenied, LeaseError, LeaseManager
from .quorum import AsyncQuorum, NodeReport, QuorumStatus, RoundCommit
from .quota import (
    MultiAccountError,
    QuotaEntry,
    QuotaError,
    QuotaExceeded,
    QuotaLedger,
    StaggeredScheduler,
)
from .relaunch import (
    BackoffPolicy,
    CircuitBreaker,
    LaunchDecision,
    RelaunchManager,
)
from .store import (
    HuggingFaceRepoStore,
    LocalDirStore,
    MemoryStore,
    StateStore,
    StoreError,
    store_from_config,
)

__all__ = [
    "Clock",
    "FakeClock",
    "SystemClock",
    "NodeSpec",
    "ProviderQuota",
    "ResilienceConfig",
    "load_config",
    "StateStore",
    "LocalDirStore",
    "HuggingFaceRepoStore",
    "MemoryStore",
    "StoreError",
    "store_from_config",
    "Lease",
    "LeaseManager",
    "LeaseError",
    "LeaseDenied",
    "AsyncQuorum",
    "NodeReport",
    "QuorumStatus",
    "RoundCommit",
    "CheckpointManifest",
    "CheckpointManager",
    "CadencePolicy",
    "CheckpointCadence",
    "young_interval",
    "young_daly_interval",
    "HandoffController",
    "HandoffDecision",
    "QuotaEntry",
    "QuotaError",
    "QuotaExceeded",
    "MultiAccountError",
    "QuotaLedger",
    "StaggeredScheduler",
    "BackoffPolicy",
    "CircuitBreaker",
    "LaunchDecision",
    "RelaunchManager",
    "ShardAssignment",
    "AssignmentPlan",
    "ShardAssigner",
    "ResilienceCoordinator",
    "CoordinatorError",
    "StaleEpochError",
]
