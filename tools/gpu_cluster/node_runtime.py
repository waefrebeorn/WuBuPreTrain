"""Node-side autonomy: keep training, checkpointing and merging without the host.

The launching host sleeps unpredictably for minutes to days. Every live remote
node therefore runs this small runtime independently of the host:

* it writes a heartbeat into the shared cluster transport;
* the lowest live node id elects itself coordinator through the fenced
  :class:`tools.gpu_resilience.LeaseManager` (monotonic epoch, CAS persisted);
* only the current lease holder commits a round, and every commit travels
  through ``fenced_write`` so a stale/expired coordinator cannot overwrite or
  duplicate a later round;
* before its own session deadline (and on SIGTERM) each node saves its
  checkpoint itself using :class:`tools.gpu_resilience.HandoffController`.

No host process is required for any of these steps.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_cluster.protocol import Layout, atomic_write_json, utc_now
    from tools.gpu_cluster.transport import (
        MissingKey,
        Transport,
        TransportError,
        make_transport,
    )
    from tools.gpu_resilience import (
        HandoffController,
        Lease,
        LeaseDenied,
        LeaseManager,
        SystemClock,
        StateStore,
    )
else:
    from .protocol import Layout, atomic_write_json, utc_now
    from .transport import MissingKey, Transport, TransportError, make_transport
    from tools.gpu_resilience import (
        HandoffController,
        Lease,
        LeaseDenied,
        LeaseManager,
        SystemClock,
        StateStore,
    )


SCHEMA_NODE_HEARTBEAT = "wubu.gpu_cluster.node_heartbeat"
SCHEMA_ROUND_DELTA = "wubu.gpu_cluster.round_delta"
SCHEMA_ROUND_COMMIT = "wubu.gpu_cluster.round_commit"
SCHEMA_NODE_STOP = "wubu.gpu_cluster.node_stop"

COORDINATOR_RESOURCE = "coordinator"


class TransportStateStore(StateStore):
    """Adapt a cluster :class:`Transport` to the resilience ``StateStore`` API."""

    def __init__(self, transport: Transport, *, owner: str = "node") -> None:
        self.transport = transport
        self.owner = owner

    def read(self, key: str) -> bytes | None:
        try:
            return self.transport.get_bytes(key)
        except MissingKey:
            return None
        except TransportError:
            return None

    def write(self, key: str, data: bytes) -> None:
        self.transport.put_bytes(key, bytes(data))

    def list_keys(self, prefix: str = "") -> list[str]:
        return self.transport.list_keys(prefix)

    def compare_and_swap(self, key: str, expected: bytes | None, new: bytes) -> bool:
        lock_key = f"locks/cas-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]}.json"
        guard = None
        try:
            guard = self.transport.acquire_lock(lock_key, owner=self.owner, ttl_sec=10.0)
        except (AttributeError, TransportError):
            guard = None
        try:
            if self.read(key) != expected:
                return False
            self.write(key, new)
            return True
        finally:
            if guard is not None:
                try:
                    self.transport.release_lock(lock_key)
                except (AttributeError, TransportError):
                    pass


@dataclass
class RoundDelta:
    round_id: str
    node_id: str
    provider: str
    shard: str
    step: int
    token_offset: int
    shard_offset: int
    checkpoint_sha256: str = ""
    updated_at: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ROUND_DELTA,
            "round": self.round_id,
            "node_id": self.node_id,
            "provider": self.provider,
            "shard": self.shard,
            "step": int(self.step),
            "token_offset": int(self.token_offset),
            "shard_offset": int(self.shard_offset),
            "checkpoint_sha256": self.checkpoint_sha256,
            "updated_at": float(self.updated_at),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RoundDelta":
        return cls(
            round_id=str(payload["round"]),
            node_id=str(payload["node_id"]),
            provider=str(payload.get("provider", "")),
            shard=str(payload.get("shard", "")),
            step=int(payload.get("step", 0)),
            token_offset=int(payload.get("token_offset", 0)),
            shard_offset=int(payload.get("shard_offset", 0)),
            checkpoint_sha256=str(payload.get("checkpoint_sha256", "")),
            updated_at=float(payload.get("updated_at", 0.0)),
        )


def delta_key(round_id: str, node_id: str) -> str:
    return f"cluster_deltas/{round_id}/{node_id}.json"


def round_commit_key(round_id: str) -> str:
    return f"cluster_rounds/{round_id}.json"


class NodeRuntime:
    """Autonomous remote-node loop; safe to run while the host is asleep."""

    def __init__(
        self,
        node_id: str,
        provider: str,
        shard: str,
        transport: Transport,
        *,
        clock: Any | None = None,
        lease_ttl_sec: float = 120.0,
        node_ttl_sec: float = 90.0,
        safety_margin_sec: float = 300.0,
        min_work_window_sec: float = 120.0,
        namespace: str = "wubu-gpu-cluster",
    ) -> None:
        self.node_id = str(node_id)
        self.provider = str(provider)
        self.shard = str(shard)
        self.transport = transport
        self.clock = clock or SystemClock()
        self.node_ttl_sec = float(node_ttl_sec)
        self.store = TransportStateStore(transport, owner=self.node_id)
        self.leases = LeaseManager(
            self.store,
            self.clock,
            namespace=namespace,
            lease_ttl_sec=float(lease_ttl_sec),
        )
        self.handoff = HandoffController(
            self.clock,
            safety_margin_sec=float(safety_margin_sec),
            min_work_window_sec=float(min_work_window_sec),
        )
        self.lease: Lease | None = None
        self.duplicate_merges_avoided = 0
        self.merges_committed = 0
        self._restore_lease()

    # -- lease state ----------------------------------------------------

    def _restore_lease(self) -> None:
        current = self.leases.current(COORDINATOR_RESOURCE)
        holder = current.get("holder")
        epoch = int(current.get("epoch", 0))
        expires_at = float(current.get("expires_at", 0.0))
        released = bool(current.get("released", True))
        if holder == self.node_id and not released and self.clock.now() < expires_at:
            self.lease = Lease(
                resource=COORDINATOR_RESOURCE,
                holder=self.node_id,
                epoch=epoch,
                acquired_at=float(current.get("acquired_at", 0.0)),
                expires_at=expires_at,
            )

    # -- liveness -------------------------------------------------------

    def heartbeat(
        self,
        now: float | None = None,
        *,
        step: int = 0,
        token_offset: int = 0,
    ) -> dict[str, Any]:
        when = self.clock.now() if now is None else float(now)
        payload = {
            "schema": SCHEMA_NODE_HEARTBEAT,
            "node_id": self.node_id,
            "provider": self.provider,
            "shard": self.shard,
            "step": int(step),
            "token_offset": int(token_offset),
            "updated_at": when,
        }
        self.transport.put_json(f"cluster_nodes/{self.node_id}.json", payload)
        return payload

    def live_nodes(self, now: float | None = None) -> list[str]:
        when = self.clock.now() if now is None else float(now)
        live: list[str] = []
        for key in self.transport.list_keys("cluster_nodes/"):
            try:
                payload = self.transport.get_json(key)
            except (MissingKey, TransportError, ValueError):
                continue
            updated = float(payload.get("updated_at", 0.0))
            if when - updated <= self.node_ttl_sec:
                live.append(str(payload.get("node_id", "")))
        return sorted(name for name in live if name)

    # -- coordinator election ------------------------------------------

    def try_elect_coordinator(self, now: float | None = None) -> bool:
        when = self.clock.now() if now is None else float(now)
        if self.lease is not None:
            renewed = self.leases.renew(self.lease, now=when)
            if renewed is not None:
                self.lease = renewed
                return True
            self.lease = None
        live = self.live_nodes(now=when)
        if live and self.node_id != live[0]:
            return False
        try:
            self.lease = self.leases.acquire(
                COORDINATOR_RESOURCE, self.node_id, now=when
            )
            return True
        except LeaseDenied:
            self.lease = None
            return False

    def is_coordinator(self, now: float | None = None) -> bool:
        return self.lease is not None and self.leases.is_current(self.lease, now=now)

    # -- rounds ---------------------------------------------------------

    def publish_delta(
        self,
        round_id: str,
        *,
        step: int,
        token_offset: int,
        shard_offset: int,
        checkpoint_sha256: str = "",
        now: float | None = None,
    ) -> RoundDelta:
        when = self.clock.now() if now is None else float(now)
        delta = RoundDelta(
            round_id=str(round_id),
            node_id=self.node_id,
            provider=self.provider,
            shard=self.shard,
            step=int(step),
            token_offset=int(token_offset),
            shard_offset=int(shard_offset),
            checkpoint_sha256=str(checkpoint_sha256),
            updated_at=when,
        )
        self.transport.put_json(delta_key(str(round_id), self.node_id), delta.as_dict())
        return delta

    def pending_rounds(self) -> list[str]:
        rounds: set[str] = set()
        for key in self.transport.list_keys("cluster_deltas/"):
            parts = key.split("/")
            if len(parts) >= 3:
                rounds.add(parts[1])
        pending = []
        for round_id in sorted(rounds):
            if not self.transport.exists(round_commit_key(round_id)):
                pending.append(round_id)
        return pending

    def merge_round(self, round_id: str, now: float | None = None) -> dict[str, Any]:
        when = self.clock.now() if now is None else float(now)
        if not self.is_coordinator(now=when):
            return {"merged": False, "reason": "not_coordinator"}
        commit_key = round_commit_key(round_id)
        if self.transport.exists(commit_key):
            self.duplicate_merges_avoided += 1
            return {"merged": False, "reason": "already_committed", "duplicate": True}

        deltas: list[RoundDelta] = []
        for key in self.transport.list_keys(f"cluster_deltas/{round_id}/"):
            try:
                deltas.append(RoundDelta.from_dict(self.transport.get_json(key)))
            except (MissingKey, TransportError, ValueError, KeyError):
                continue
        if not deltas:
            return {"merged": False, "reason": "no_deltas"}
        deltas.sort(key=lambda d: d.node_id)
        payload = {
            "schema": SCHEMA_ROUND_COMMIT,
            "round": str(round_id),
            "epoch": int(self.lease.epoch),
            "step": min(d.step for d in deltas),
            "token_offset": min(d.token_offset for d in deltas),
            "shard_offsets": {d.shard: d.shard_offset for d in deltas},
            "contributors": [d.node_id for d in deltas],
            "committed_at": when,
        }
        new_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        wrote = self.leases.fenced_write(
            self.lease,
            commit_key,
            lambda current: new_bytes if current is None else current,
            now=when,
        )
        if not wrote:
            return {"merged": False, "reason": "stale_epoch"}
        self.merges_committed += 1
        return {"merged": True, "commit": payload}

    # -- deadlines and signals -----------------------------------------

    def check_deadline(
        self,
        deadline: float,
        checkpoint_cost_sec: float,
        save: Callable[[], Any],
        now: float | None = None,
    ) -> dict[str, Any]:
        when = self.clock.now() if now is None else float(now)
        decision = self.handoff.decide(
            float(deadline), float(checkpoint_cost_sec), now=when
        )
        saved = False
        if decision.save:
            save()
            saved = True
        return {**decision.as_dict(), "saved": saved}

    def on_sigterm(
        self,
        save: Callable[[], Any],
        *,
        now: float | None = None,
        reason: str = "sigterm",
    ) -> dict[str, Any]:
        when = self.clock.now() if now is None else float(now)
        save()
        payload = {
            "schema": SCHEMA_NODE_STOP,
            "node_id": self.node_id,
            "reason": reason,
            "stopped_at": when,
        }
        self.transport.put_json(f"cluster_stops/{self.node_id}.json", payload)
        return payload

    def run_once(
        self,
        *,
        now: float | None = None,
        deadline: float | None = None,
        checkpoint_cost_sec: float = 5.0,
        save: Callable[[], Any] | None = None,
        step: int = 0,
        token_offset: int = 0,
    ) -> dict[str, Any]:
        when = self.clock.now() if now is None else float(now)
        self.heartbeat(now=when, step=step, token_offset=token_offset)
        coordinator = self.try_elect_coordinator(now=when)
        merged: list[dict[str, Any]] = []
        if coordinator:
            for round_id in self.pending_rounds():
                merged.append(self.merge_round(round_id, now=when))
        handoff: dict[str, Any] | None = None
        if deadline is not None and save is not None:
            handoff = self.check_deadline(
                deadline, checkpoint_cost_sec, save, now=when
            )
        return {
            "node_id": self.node_id,
            "coordinator": bool(coordinator),
            "epoch": int(self.lease.epoch) if self.lease is not None else 0,
            "merged": merged,
            "handoff": handoff,
        }


def make_trainer_save_callback(
    pid_file: str | os.PathLike[str],
) -> Callable[[], dict[str, Any]]:
    """Return a save callback that asks the training process to drain and save.

    ``remote_bootstrap.sh`` traps SIGTERM and lets ``wubu_fast`` finish its
    current step and atomically write the checkpoint before exiting.
    """
    path = Path(pid_file)

    def _save() -> dict[str, Any]:
        pid = int(path.read_text(encoding="utf-8").strip())
        os.kill(pid, signal.SIGTERM)
        return {
            "saved": True,
            "pid": pid,
            "channel": "sigterm",
            "at": time.time(),
        }

    return _save


def run_forever(
    runtime: NodeRuntime,
    *,
    interval_sec: float = 15.0,
    deadline_epoch: float = 0.0,
    max_iterations: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    save: Callable[[], Any] | None = None,
    checkpoint_cost_sec: float = 5.0,
) -> int:
    """Heartbeat/election/merge loop; exits at the session deadline."""
    iterations = 0
    while True:
        now = runtime.clock.now()
        if deadline_epoch > 0.0 and now >= deadline_epoch:
            return 0
        runtime.run_once(
            now=now,
            deadline=deadline_epoch or None,
            checkpoint_cost_sec=checkpoint_cost_sec,
            save=save,
        )
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            return 0
        sleep(max(0.0, float(interval_sec)))


def _cmd_run(args: Any) -> int:
    transport = make_transport(args.transport)
    runtime = NodeRuntime(
        args.node_id,
        args.provider,
        args.shard,
        transport,
        clock=SystemClock(),
    )
    save = (
        make_trainer_save_callback(args.train_pid_file)
        if args.train_pid_file
        else None
    )
    return run_forever(
        runtime,
        interval_sec=args.interval_sec,
        deadline_epoch=args.deadline_epoch,
        save=save,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="WuBu autonomous GPU node runtime")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="heartbeat, elect coordinator and merge rounds")
    run.add_argument("--transport", required=True)
    run.add_argument("--node-id", required=True)
    run.add_argument("--provider", default="")
    run.add_argument("--shard", default="")
    run.add_argument("--deadline-epoch", type=float, default=0.0)
    run.add_argument("--interval-sec", type=float, default=15.0)
    run.add_argument(
        "--train-pid-file",
        default="",
        help="PID file of the local trainer; used for pre-deadline saves",
    )
    run.set_defaults(func=_cmd_run)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
