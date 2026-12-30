"""Fenced leases with monotonically increasing epochs.

Safety property: the durable store remembers the highest epoch ever issued for
a resource. Every fenced write is stamped with the writer's epoch on the target
record itself, so a write carrying an older epoch is rejected even if its
holder was alive when the write was queued (a zombie or a paused-asleep
coordinator cannot overwrite newer state). Acquiring a lease always advances
the epoch, so two coordinators can never both believe they own the same epoch.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from typing import Any, Callable

from .clock import Clock
from .store import StateStore


LEASE_SCHEMA = "wubu.gpu_resilience.lease"
FENCE_SCHEMA = "wubu.gpu_resilience.fenced"


class LeaseError(RuntimeError):
    """Base error for lease operations."""


class LeaseDenied(LeaseError):
    """Another holder owns a live lease on the resource."""


class LeaseContention(LeaseError):
    """Compare-and-swap failed repeatedly; the caller must retry."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    epoch: int
    acquired_at: float
    expires_at: float

    def valid(self, now: float) -> bool:
        return now < self.expires_at

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": LEASE_SCHEMA,
            "resource": self.resource,
            "holder": self.holder,
            "epoch": self.epoch,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Lease":
        return cls(
            resource=str(payload["resource"]),
            holder=str(payload["holder"]),
            epoch=int(payload["epoch"]),
            acquired_at=float(payload["acquired_at"]),
            expires_at=float(payload["expires_at"]),
        )


class LeaseManager:
    """CAS-backed lease manager; every acquisition bumps a durable epoch."""

    def __init__(
        self,
        store: StateStore,
        clock: Clock,
        *,
        namespace: str,
        lease_ttl_sec: float,
        max_cas_attempts: int = 16,
    ) -> None:
        if lease_ttl_sec <= 0:
            raise ValueError("lease_ttl_sec must be positive")
        self.store = store
        self.clock = clock
        self.namespace = namespace
        self.lease_ttl_sec = float(lease_ttl_sec)
        self.max_cas_attempts = int(max_cas_attempts)
        self._seen_epoch: dict[str, int] = {}

    def _key(self, resource: str) -> str:
        return f"{self.namespace}/leases/{resource}.json"

    def _load(self, resource: str) -> dict[str, Any]:
        record = self.store.read_json(self._key(resource))
        if record is None:
            return {
                "schema": LEASE_SCHEMA,
                "resource": resource,
                "holder": None,
                "epoch": 0,
                "highest_epoch": 0,
                "acquired_at": 0.0,
                "expires_at": 0.0,
                "released": True,
            }
        return record

    def current(self, resource: str) -> dict[str, Any]:
        return self._load(resource)

    def highest_epoch(self, resource: str) -> int:
        record = self._load(resource)
        return max(int(record.get("highest_epoch", 0)), int(record.get("epoch", 0)),
                   self._seen_epoch.get(resource, 0))

    def acquire(self, resource: str, holder: str, now: float | None = None) -> Lease:
        when = self.clock.now() if now is None else now
        key = self._key(resource)
        for _ in range(self.max_cas_attempts):
            raw = self.store.read(key)
            if raw is None:
                record = self._load(resource)
                expected: bytes | None = None
            else:
                record = json.loads(raw.decode("utf-8"))
                expected = raw
            held_epoch = int(record.get("epoch", 0))
            held_by = record.get("holder")
            released = bool(record.get("released", True))
            expires_at = float(record.get("expires_at", 0.0))
            if (
                holder != held_by
                and not released
                and held_by is not None
                and when < expires_at
            ):
                raise LeaseDenied(
                    f"resource {resource} is held by {held_by} until {expires_at} (epoch {held_epoch})"
                )
            next_epoch = max(
                held_epoch,
                int(record.get("highest_epoch", 0)),
                self._seen_epoch.get(resource, 0),
            ) + 1
            updated = {
                "schema": LEASE_SCHEMA,
                "resource": resource,
                "holder": holder,
                "epoch": next_epoch,
                "highest_epoch": next_epoch,
                "acquired_at": when,
                "expires_at": when + self.lease_ttl_sec,
                "released": False,
            }
            if self.store.compare_and_swap(key, expected, _dump(updated)):
                self._seen_epoch[resource] = next_epoch
                return Lease(resource, holder, next_epoch, when, when + self.lease_ttl_sec)
        raise LeaseContention(f"could not acquire {resource} after {self.max_cas_attempts} attempts")

    def renew(self, lease: Lease, now: float | None = None) -> Lease | None:
        when = self.clock.now() if now is None else now
        for _ in range(self.max_cas_attempts):
            record = self._load(lease.resource)
            if int(record.get("epoch", 0)) != lease.epoch:
                return None
            if record.get("holder") != lease.holder or record.get("released"):
                return None
            if when >= float(record.get("expires_at", 0.0)):
                return None
            updated = dict(record)
            updated["acquired_at"] = float(record.get("acquired_at", when))
            updated["expires_at"] = when + self.lease_ttl_sec
            if self.store.compare_and_swap(self._key(lease.resource), _dump(record), _dump(updated)):
                return Lease(
                    lease.resource,
                    lease.holder,
                    lease.epoch,
                    float(updated["acquired_at"]),
                    float(updated["expires_at"]),
                )
        return None

    def release(self, lease: Lease, now: float | None = None) -> bool:
        when = self.clock.now() if now is None else now
        for _ in range(self.max_cas_attempts):
            record = self._load(lease.resource)
            if int(record.get("epoch", 0)) != lease.epoch:
                return False
            if record.get("holder") != lease.holder:
                return False
            if record.get("released"):
                return True
            updated = dict(record)
            updated["released"] = True
            updated["expires_at"] = min(float(record.get("expires_at", when)), when)
            if self.store.compare_and_swap(self._key(lease.resource), _dump(record), _dump(updated)):
                return True
        return False

    def is_current(self, lease: Lease, now: float | None = None) -> bool:
        when = self.clock.now() if now is None else now
        record = self._load(lease.resource)
        return (
            int(record.get("epoch", 0)) == lease.epoch
            and record.get("holder") == lease.holder
            and not record.get("released")
            and when < float(record.get("expires_at", 0.0))
        )

    def reject_if_stale(self, resource: str, epoch: int) -> None:
        if epoch < self.highest_epoch(resource):
            raise LeaseError(
                f"stale epoch {epoch} for {resource}; highest is {self.highest_epoch(resource)}"
            )

    def read_fenced(self, key: str) -> bytes | None:
        """Read the payload written by :meth:`fenced_write` (strips the epoch guard)."""
        raw = self.store.read(key)
        if raw is None:
            return None
        _, payload = _decode_fenced(raw)
        return payload

    def fenced_write(
        self,
        lease: Lease,
        key: str,
        writer: Callable[[bytes | None], bytes],
        *,
        now: float | None = None,
    ) -> bool:
        """Atomically read-modify-write ``key`` only while ``lease`` is current.

        ``writer`` receives the current payload (or ``None``) and returns the
        new payload. Every payload is stamped with the writer's epoch so the
        target record itself remembers the highest epoch that wrote it: a
        zombie whose lease check raced a takeover cannot overwrite state that
        a newer epoch already committed. Returns ``False`` when the lease is
        stale/expired, the target is guarded by a newer epoch, or the CAS loses
        a race; that is how zombies are fenced out.
        """
        when = self.clock.now() if now is None else now
        for _ in range(self.max_cas_attempts):
            record = self._load(lease.resource)
            if int(record.get("epoch", 0)) != lease.epoch:
                return False
            if record.get("holder") != lease.holder or record.get("released"):
                return False
            if when >= float(record.get("expires_at", 0.0)):
                return False
            current = self.store.read(key)
            if current is None:
                current_payload = None
                current_epoch = 0
            else:
                current_epoch, current_payload = _decode_fenced(current)
            if current_epoch > lease.epoch:
                return False
            new = _encode_fenced(lease.epoch, writer(current_payload))
            latest = self._load(lease.resource)
            if (
                int(latest.get("epoch", 0)) != lease.epoch
                or latest.get("holder") != lease.holder
                or latest.get("released")
            ):
                return False
            if self.store.compare_and_swap(key, current, new):
                return True
        return False


def _encode_fenced(epoch: int, payload: bytes) -> bytes:
    record = {
        "schema": FENCE_SCHEMA,
        "epoch": int(epoch),
        "payload": base64.b64encode(payload).decode("ascii"),
    }
    return (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")


def _decode_fenced(raw: bytes) -> tuple[int, bytes]:
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 0, raw
    if isinstance(record, dict) and record.get("schema") == FENCE_SCHEMA:
        return int(record.get("epoch", 0)), base64.b64decode(record.get("payload", ""))
    return 0, raw


def _dump(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
