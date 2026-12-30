"""Coordinator wiring: quorum + leases + checkpoints + cadence + handoff + quota.

This is the small facade a later lane wires into the live training loop. All
durable decisions go through the external ``StateStore`` (local directory or
Hugging Face repo) so a restarted or a different coordinator can resume:
leadership epoch, last committed generation/step/token offset, shard
assignments, cadence measurements, quota ledger, and circuit breakers.

Safety: every state mutation runs through the coordinator's fenced lease. A
zombie coordinator with an older epoch gets ``StaleEpochError`` and cannot
overwrite newer state (no split brain).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .assignment import AssignmentPlan, ShardAssigner
from .cadence import CadencePolicy, CheckpointCadence
from .checkpoint import CheckpointManager, CheckpointManifest
from .clock import Clock, SystemClock
from .config import ResilienceConfig
from .handoff import HandoffController, HandoffDecision
from .lease import Lease, LeaseManager
from .quorum import AsyncQuorum, NodeReport, RoundCommit
from .quota import QuotaLedger, StaggeredScheduler
from .relaunch import LaunchDecision, RelaunchManager
from .store import StateStore, store_from_config


COORDINATOR_SCHEMA = "wubu.gpu_resilience.coordinator"
LEADERSHIP_RESOURCE = "coordinator"


class CoordinatorError(RuntimeError):
    """Base error for coordinator state transitions."""


class StaleEpochError(CoordinatorError):
    """This coordinator's lease epoch lost ownership; refuse to write."""


@dataclass
class CoordinatorSnapshot:
    coordinator_id: str
    epoch: int
    generation: int
    step: int
    token_offset: int
    assignments: AssignmentPlan
    updated_at: float


class ResilienceCoordinator:
    """Facade over the resilience components; safe to recreate after a restart."""

    @classmethod
    def from_config(
        cls,
        config: ResilienceConfig,
        *,
        checkpoint_root: str | os.PathLike[str],
        clock: Clock | None = None,
        coordinator_id: str = "coordinator",
    ) -> "ResilienceCoordinator":
        """Build a coordinator whose state store is selected by ``config``."""
        return cls(
            config,
            store_from_config(config),
            clock,
            checkpoint_root=checkpoint_root,
            coordinator_id=coordinator_id,
        )

    def __init__(
        self,
        config: ResilienceConfig,
        store: StateStore,
        clock: Clock | None = None,
        *,
        checkpoint_root: str | os.PathLike[str],
        coordinator_id: str = "coordinator",
    ) -> None:
        self.config = config
        self.store = store
        self.clock = clock or SystemClock()
        self.coordinator_id = coordinator_id
        self.state_key = f"{config.state_namespace}/coordinator.json"

        node_names = [node.name for node in config.nodes]
        self.quorum = AsyncQuorum(
            node_names,
            self.clock,
            node_ttl_sec=config.node_ttl_sec,
            quorum_fraction=config.quorum_fraction,
            min_live_nodes=config.min_live_nodes,
        )
        self.leases = LeaseManager(
            store,
            self.clock,
            namespace=config.state_namespace,
            lease_ttl_sec=config.lease_ttl_sec,
        )
        self.checkpoints = CheckpointManager(
            checkpoint_root,
            keep_generations=config.keep_generations,
            clock=self.clock,
        )
        self.cadence = CheckpointCadence(
            CadencePolicy(
                min_interval_sec=config.checkpoint_min_interval_sec,
                max_interval_sec=config.checkpoint_max_interval_sec,
                default_checkpoint_cost_sec=config.default_checkpoint_cost_sec,
                default_failure_interval_sec=config.default_failure_interval_sec,
                restart_cost_sec=config.restart_cost_sec,
                checkpoint_cost_ema=config.checkpoint_cost_ema,
                failure_interval_ema=config.failure_interval_ema,
            ),
            self.clock,
        )
        self.handoff = HandoffController(
            self.clock,
            safety_margin_sec=config.handoff_safety_margin_sec,
            min_work_window_sec=config.min_work_window_sec,
        )
        self.quota = QuotaLedger(config.providers, self.clock)
        self.scheduler = StaggeredScheduler(config.providers, self.clock)
        self.quota.set_window_anchor(
            lambda provider, now: self.scheduler.quota_window_anchor(provider, now)
        )
        self.relaunch = RelaunchManager(config, self.clock)
        self.shard_count = max(1, sum(node.shard_count for node in config.nodes))
        self.assigner = ShardAssigner(self.shard_count)

        self.lease: Lease | None = None
        self.epoch = 0
        self.generation = 0
        self.step = 0
        self.token_offset = 0
        self.assignments = self.assigner.initial([node.name for node in config.nodes])
        self.updated_at = 0.0
        self.restored = False
        self._restore()

    # -- durable state -------------------------------------------------

    def _restore(self) -> None:
        raw = self.leases.read_fenced(self.state_key)
        if raw is None:
            return
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            return
        self.epoch = int(payload.get("epoch", 0))
        self.generation = int(payload.get("generation", 0))
        self.step = int(payload.get("step", 0))
        self.token_offset = int(payload.get("token_offset", 0))
        self.updated_at = float(payload.get("updated_at", 0.0))
        assignments = payload.get("assignments")
        if isinstance(assignments, dict):
            try:
                plan = AssignmentPlan.from_dict(assignments)
                self.assigner.validate(plan)
                self.assignments = plan
            except Exception:
                pass
        cadence = payload.get("cadence")
        if isinstance(cadence, dict):
            self.cadence.restore(cadence)
        quota = payload.get("quota")
        if isinstance(quota, dict):
            self.quota = QuotaLedger.from_snapshot(self.config.providers, quota, self.clock)
        relaunch = payload.get("relaunch")
        if isinstance(relaunch, dict):
            self.relaunch.restore(relaunch)
        scheduler = payload.get("scheduler")
        if isinstance(scheduler, dict):
            self.scheduler.restore(scheduler)
        self.restored = True

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": COORDINATOR_SCHEMA,
            "coordinator_id": self.coordinator_id,
            "epoch": int(self.epoch),
            "generation": int(self.generation),
            "step": int(self.step),
            "token_offset": int(self.token_offset),
            "updated_at": float(self.updated_at),
            "assignments": self.assignments.as_dict(),
            "cadence": self.cadence.snapshot(),
            "quota": self.quota.snapshot(),
            "relaunch": self.relaunch.snapshot(),
            "scheduler": self.scheduler.snapshot(),
        }

    def persist(self, now: float | None = None) -> None:
        if self.lease is None:
            raise CoordinatorError("acquire leadership before persisting state")
        when = self.clock.now() if now is None else float(now)
        self.updated_at = when
        payload = json.dumps(self.snapshot(), indent=2, sort_keys=True).encode("utf-8") + b"\n"

        def _writer(_current: bytes | None) -> bytes:
            return payload

        ok = self.leases.fenced_write(self.lease, self.state_key, _writer, now=when)
        if not ok:
            raise StaleEpochError(
                f"coordinator {self.coordinator_id} epoch {self.lease.epoch} is no longer current"
            )

    # -- leadership ----------------------------------------------------

    def acquire_leadership(self, now: float | None = None) -> Lease:
        lease = self.leases.acquire(LEADERSHIP_RESOURCE, self.coordinator_id, now=now)
        self.lease = lease
        self.epoch = lease.epoch
        self.persist(now=now)
        return lease

    def renew_leadership(self, now: float | None = None) -> bool:
        if self.lease is None:
            return False
        renewed = self.leases.renew(self.lease, now=now)
        if renewed is None:
            return False
        self.lease = renewed
        return True

    def release_leadership(self, now: float | None = None) -> bool:
        if self.lease is None:
            return False
        released = self.leases.release(self.lease, now=now)
        self.lease = None
        return released

    def _require_lease(self) -> Lease:
        if self.lease is None:
            raise CoordinatorError("acquire leadership before mutating state")
        return self.lease

    # -- quorum and progress -------------------------------------------

    def heartbeat(
        self,
        node: str,
        step: int,
        token_offset: int,
        now: float | None = None,
    ) -> None:
        self.quorum.heartbeat(node, step, token_offset, now=now)

    def commit_round(
        self,
        round_id: str,
        reports: Sequence[NodeReport],
        now: float | None = None,
    ) -> RoundCommit:
        lease = self._require_lease()
        when = self.clock.now() if now is None else float(now)
        commit = self.quorum.commit_round(round_id, reports, epoch=lease.epoch, now=when)
        if commit.committed:
            self.step = max(self.step, commit.step)
            self.token_offset = max(self.token_offset, commit.token_offset)
            self.persist(now=when)
        return commit

    # -- checkpoints and cadence ---------------------------------------

    def maybe_checkpoint(
        self,
        payload_files: Mapping[str, str | os.PathLike[str]],
        *,
        checkpoint_cost_sec: float,
        now: float | None = None,
    ) -> CheckpointManifest | None:
        self._require_lease()
        when = self.clock.now() if now is None else float(now)
        if not self.cadence.is_due(now=when):
            return None
        return self.force_checkpoint(
            payload_files, checkpoint_cost_sec=checkpoint_cost_sec, now=when
        )

    def force_checkpoint(
        self,
        payload_files: Mapping[str, str | os.PathLike[str]],
        *,
        checkpoint_cost_sec: float,
        now: float | None = None,
    ) -> CheckpointManifest:
        lease = self._require_lease()
        when = self.clock.now() if now is None else float(now)
        generation = self.generation + 1
        manifest = self.checkpoints.commit(
            generation,
            payload_files,
            step=self.step,
            token_offset=self.token_offset,
            epoch=lease.epoch,
            now=when,
        )
        self.generation = generation
        self.cadence.recorded_checkpoint_cost(checkpoint_cost_sec, now=when)
        self.persist(now=when)
        return manifest

    def record_failure(self, now: float | None = None) -> float | None:
        return self.cadence.record_failure(now=now)

    # -- handoff -------------------------------------------------------

    def plan_handoff(
        self,
        deadline: float,
        checkpoint_cost_sec: float,
        now: float | None = None,
    ) -> HandoffDecision:
        return self.handoff.decide(deadline, checkpoint_cost_sec, now=now)

    # -- relaunch, quota, handback -------------------------------------

    def plan_relaunch(
        self,
        available_providers: Sequence[str],
        now: float | None = None,
    ) -> LaunchDecision:
        """Pick the next launch target after applying quota and stagger gates.

        A provider is only eligible to launch when its rolling quota window has
        room and its staggered launch slot is open. Providers whose quota is
        exhausted are skipped; providers that are quota-ok but still inside
        their stagger delay yield a ``stagger_wait`` decision carrying the
        remaining delay instead of being launched immediately.
        """
        when = self.clock.now() if now is None else float(now)
        eligible: list[str] = []
        waiting: list[tuple[float, str]] = []
        for provider in dict.fromkeys(available_providers):
            if provider not in self.quota.quotas:
                eligible.append(provider)
                continue
            if not self.quota.remaining(provider, now=when).can_start:
                continue
            delay = self.scheduler.launch_delay(provider, now=when)
            if delay > 0.0:
                waiting.append((delay, provider))
                continue
            eligible.append(provider)
        decision = self.relaunch.plan_relaunch(eligible, now=when)
        if decision.reason == "cpu_fallback" and waiting:
            delay, provider = min(waiting, key=lambda item: (item[0], item[1]))
            decision = LaunchDecision(
                target=provider,
                provider=provider,
                delay_sec=delay,
                attempt=self.relaunch.attempts.get(provider, 0),
                reason="stagger_wait",
            )
        if self.lease is not None:
            self.persist(now=when)
        return decision

    def plan_handback(
        self,
        available_providers: Sequence[str],
        now: float | None = None,
    ) -> LaunchDecision | None:
        return self.relaunch.plan_handback(available_providers, now=now)

    def record_session_start(self, provider: str, now: float | None = None) -> None:
        self.quota.record_session_start(provider, now=now)
        if self.lease is not None:
            self.persist(now=now)

    def cancel_session_start(self, provider: str, now: float | None = None) -> None:
        self.quota.cancel_session_start(provider, now=now)
        if self.lease is not None:
            self.persist(now=now)

    def record_session_end(self, provider: str, now: float | None = None) -> float:
        seconds = self.quota.record_session_end(provider, now=now)
        if self.lease is not None:
            self.persist(now=now)
        return seconds

    # -- shard reassignment --------------------------------------------

    def reassign_dead_node(
        self,
        dead_node: str,
        live_nodes: Sequence[str],
        committed_offsets: Mapping[int, int] | None = None,
        now: float | None = None,
    ) -> AssignmentPlan:
        lease = self._require_lease()
        when = self.clock.now() if now is None else float(now)
        plan = self.assigner.reassign(
            self.assignments,
            dead_node,
            live_nodes,
            committed_offsets=committed_offsets,
            epoch=lease.epoch,
        )
        self.assignments = plan
        self.persist(now=when)
        return plan
