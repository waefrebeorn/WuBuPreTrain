"""Asynchronous live-node quorum.

A round commits using whichever nodes are alive right now. Liveness comes from
heartbeats inside ``node_ttl_sec``; dead or silent nodes are excluded rather
than awaited, so a wedged Kaggle/Colab session cannot stall training. Safety
against stale writes comes from the lease epoch (see :mod:`lease`), not from
blocking consensus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Mapping, Sequence

from .clock import Clock


QUORUM_SCHEMA = "wubu.gpu_resilience.round"


@dataclass(frozen=True)
class NodeReport:
    """Per-node progress for one round; also renews that node's liveness."""

    node: str
    step: int
    token_offset: int
    shard_offsets: Mapping[int, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "NodeReport":
        raw = payload.get("shard_offsets", {}) or {}
        return cls(
            node=str(payload["node"]),
            step=int(payload["step"]),
            token_offset=int(payload["token_offset"]),
            shard_offsets={int(k): int(v) for k, v in dict(raw).items()},
        )


@dataclass(frozen=True)
class QuorumStatus:
    live: tuple[str, ...]
    dead: tuple[str, ...]
    quorum_ok: bool
    live_fraction: float
    threshold: int


@dataclass(frozen=True)
class RoundCommit:
    round_id: str
    committed: bool
    epoch: int
    step: int
    token_offset: int
    contributors: tuple[str, ...]
    excluded: tuple[str, ...]
    degraded: bool
    reason: str


class AsyncQuorum:
    """Heartbeat-driven live view; commits without waiting for dead nodes."""

    def __init__(
        self,
        nodes: Sequence[str],
        clock: Clock,
        *,
        node_ttl_sec: float,
        quorum_fraction: float = 1.0,
        min_live_nodes: int = 1,
    ) -> None:
        if not nodes:
            raise ValueError("quorum requires at least one node")
        if node_ttl_sec <= 0:
            raise ValueError("node_ttl_sec must be positive")
        if not 0.0 < quorum_fraction <= 1.0:
            raise ValueError("quorum_fraction must be in (0, 1]")
        if min_live_nodes < 1:
            raise ValueError("min_live_nodes must be >= 1")
        self.nodes = tuple(nodes)
        self.clock = clock
        self.node_ttl_sec = float(node_ttl_sec)
        self.quorum_fraction = float(quorum_fraction)
        self.min_live_nodes = int(min_live_nodes)
        self._heartbeats: dict[str, tuple[float, int, int]] = {}

    def heartbeat(
        self,
        node: str,
        step: int,
        token_offset: int,
        now: float | None = None,
    ) -> None:
        if node not in self.nodes:
            raise KeyError(f"unknown node: {node}")
        when = self.clock.now() if now is None else now
        self._heartbeats[node] = (when, int(step), int(token_offset))

    def status(self, now: float | None = None) -> QuorumStatus:
        when = self.clock.now() if now is None else now
        live: list[str] = []
        dead: list[str] = []
        for node in self.nodes:
            seen = self._heartbeats.get(node)
            if seen is not None and when - seen[0] <= self.node_ttl_sec:
                live.append(node)
            else:
                dead.append(node)
        threshold = max(self.min_live_nodes, math.ceil(self.quorum_fraction * len(live)))
        quorum_ok = len(live) >= self.min_live_nodes
        live_fraction = len(live) / len(self.nodes) if self.nodes else 0.0
        return QuorumStatus(
            live=tuple(live),
            dead=tuple(dead),
            quorum_ok=quorum_ok,
            live_fraction=live_fraction,
            threshold=threshold,
        )

    def commit_round(
        self,
        round_id: str,
        reports: Sequence[NodeReport],
        *,
        epoch: int,
        now: float | None = None,
    ) -> RoundCommit:
        when = self.clock.now() if now is None else now
        for report in reports:
            self.heartbeat(report.node, report.step, report.token_offset, now=when)
        status = self.status(now=when)
        live = set(status.live)
        valid_reports = [r for r in reports if r.node in live]
        contributors = tuple(sorted({r.node for r in valid_reports}))
        excluded = tuple(sorted(set(self.nodes) - set(contributors)))
        committed = bool(status.quorum_ok and len(contributors) >= status.threshold)
        if not committed:
            return RoundCommit(
                round_id=round_id,
                committed=False,
                epoch=int(epoch),
                step=0,
                token_offset=0,
                contributors=contributors,
                excluded=excluded,
                degraded=True,
                reason="no_live_quorum" if not status.quorum_ok else "insufficient_reports",
            )
        # Conservative consensus: never claim progress beyond what every
        # contributing node durably reported.
        step = min(r.step for r in valid_reports)
        token_offset = min(r.token_offset for r in valid_reports)
        degraded = len(contributors) < len(self.nodes)
        return RoundCommit(
            round_id=round_id,
            committed=True,
            epoch=int(epoch),
            step=step,
            token_offset=token_offset,
            contributors=contributors,
            excluded=excluded,
            degraded=degraded,
            reason="committed_degraded" if degraded else "committed_full",
        )

    def merge_shard_offsets(self, reports: Iterable[NodeReport]) -> dict[int, int]:
        """Union of shard offsets with the conservative minimum per shard."""
        merged: dict[int, int] = {}
        for report in reports:
            for shard, offset in report.shard_offsets.items():
                shard_id = int(shard)
                value = int(offset)
                merged[shard_id] = min(merged.get(shard_id, value), value)
        return merged
