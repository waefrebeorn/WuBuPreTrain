"""Per-provider quota ledger and staggered scheduling.

The ledger enforces each provider's published free-tier limits inside a
rolling window. It refuses work when the quota is exhausted instead of
rotating accounts; one ``account_id`` per provider is registered and any
attempt to use a second account is rejected. ``StaggeredScheduler`` separates
the two GPU providers' initial launch times (and therefore their quota window
anchors) by the configured ``stagger_sec`` so Kaggle and Colab are unlikely
to run out of quota at the same moment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

from .clock import Clock, SystemClock
from .config import ProviderQuota


QUOTA_SCHEMA = "wubu.gpu_resilience.quota"
STAGGER_SCHEMA = "wubu.gpu_resilience.stagger"


class QuotaError(RuntimeError):
    """Base error for quota violations."""


class QuotaExceeded(QuotaError):
    """The provider's configured quota window is exhausted."""


class MultiAccountError(QuotaError):
    """Only one account per provider is permitted; account rotation is banned."""


@dataclass
class QuotaEntry:
    provider: str
    account_id: str
    window_start: float = 0.0
    sessions_used: int = 0
    gpu_seconds_used: float = 0.0
    last_release_at: float | None = None
    active_started_at: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": QUOTA_SCHEMA,
            "provider": self.provider,
            "account_id": self.account_id,
            "window_start": self.window_start,
            "sessions_used": self.sessions_used,
            "gpu_seconds_used": self.gpu_seconds_used,
            "last_release_at": self.last_release_at,
            "active_started_at": self.active_started_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "QuotaEntry":
        return cls(
            provider=str(payload["provider"]),
            account_id=str(payload.get("account_id", "default")),
            window_start=float(payload.get("window_start", 0.0)),
            sessions_used=int(payload.get("sessions_used", 0)),
            gpu_seconds_used=float(payload.get("gpu_seconds_used", 0.0)),
            last_release_at=(
                None
                if payload.get("last_release_at") is None
                else float(payload["last_release_at"])  # type: ignore[arg-type]
            ),
            active_started_at=(
                None
                if payload.get("active_started_at") is None
                else float(payload["active_started_at"])  # type: ignore[arg-type]
            ),
        )


@dataclass(frozen=True)
class QuotaRemaining:
    provider: str
    sessions_left: int
    gpu_seconds_left: float
    next_allowed_at: float
    can_start: bool


class QuotaLedger:
    """Rolling-window quota accounting with hard refusal at the limit."""

    def __init__(self, providers: Sequence[ProviderQuota], clock: Clock | None = None) -> None:
        self.clock = clock or SystemClock()
        self.quotas: dict[str, ProviderQuota] = {}
        self.entries: dict[str, QuotaEntry] = {}
        for quota in providers:
            if quota.provider in self.quotas:
                raise QuotaError(f"duplicate provider quota: {quota.provider}")
            if quota.max_sessions < 0 or quota.max_gpu_hours < 0:
                raise QuotaError(f"negative quota for {quota.provider}")
            self.quotas[quota.provider] = quota
            self.entries[quota.provider] = QuotaEntry(
                provider=quota.provider, account_id=quota.account_id
            )
        self._window_anchor: Callable[[str, float], float] | None = None

    def set_window_anchor(self, anchor: Callable[[str, float], float]) -> None:
        """Anchor rolling quota windows to a scheduler-supplied cycle start."""
        self._window_anchor = anchor

    def _anchor_time(self, provider: str, now: float) -> float:
        if self._window_anchor is None:
            return float(now)
        return float(self._window_anchor(provider, now))

    def _quota(self, provider: str) -> ProviderQuota:
        if provider not in self.quotas:
            raise QuotaError(f"unknown provider: {provider}")
        return self.quotas[provider]

    def _entry(self, provider: str, now: float) -> QuotaEntry:
        quota = self._quota(provider)
        entry = self.entries[provider]
        if entry.account_id != quota.account_id:
            raise MultiAccountError(
                f"provider {provider} already uses account {entry.account_id}, "
                f"refusing account {quota.account_id}"
            )
        anchor = self._anchor_time(provider, now)
        if quota.window_sec > 0 and (anchor - entry.window_start) >= quota.window_sec:
            entry.window_start = anchor
            entry.sessions_used = 0
            entry.gpu_seconds_used = 0.0
        return entry

    def register_account(self, provider: str, account_id: str) -> None:
        """Bind a provider to exactly one account; later changes are rejected."""
        quota = self._quota(provider)
        entry = self.entries[provider]
        if account_id != entry.account_id or account_id != quota.account_id:
            raise MultiAccountError(
                f"provider {provider} permits only account {quota.account_id}; "
                f"got {account_id} (multi-account rotation is not allowed)"
            )

    def remaining(self, provider: str, now: float | None = None) -> QuotaRemaining:
        when = self.clock.now() if now is None else float(now)
        quota = self._quota(provider)
        entry = self._entry(provider, when)
        sessions_left = max(0, quota.max_sessions - entry.sessions_used)
        gpu_seconds_left = max(0.0, quota.max_gpu_hours * 3600.0 - entry.gpu_seconds_used)
        next_allowed_at = when
        if quota.cooldown_sec > 0 and entry.last_release_at is not None:
            next_allowed_at = max(next_allowed_at, entry.last_release_at + quota.cooldown_sec)
        if quota.window_sec > 0 and sessions_left <= 0:
            next_allowed_at = max(next_allowed_at, entry.window_start + quota.window_sec)
        can_start = (
            sessions_left > 0 and gpu_seconds_left > 0.0 and when >= next_allowed_at
        )
        return QuotaRemaining(
            provider=provider,
            sessions_left=sessions_left,
            gpu_seconds_left=gpu_seconds_left,
            next_allowed_at=next_allowed_at,
            can_start=can_start,
        )

    def can_start(self, provider: str, now: float | None = None) -> bool:
        return self.remaining(provider, now=now).can_start

    def record_session_start(self, provider: str, now: float | None = None) -> None:
        when = self.clock.now() if now is None else float(now)
        quota = self._quota(provider)
        entry = self._entry(provider, when)
        remaining = self.remaining(provider, now=when)
        if not remaining.can_start:
            raise QuotaExceeded(
                f"quota exhausted for {provider}: sessions_left={remaining.sessions_left}, "
                f"next_allowed_at={remaining.next_allowed_at}"
            )
        if quota.window_sec > 0 and entry.window_start == 0.0:
            entry.window_start = self._anchor_time(provider, when)
        entry.sessions_used += 1
        entry.active_started_at = when

    def cancel_session_start(self, provider: str, now: float | None = None) -> None:
        """Undo a start reservation that never became a running session.

        A launch that fails on temporary provider capacity must not consume a
        session slot or start a cooldown, so the reserved slot is returned and
        no GPU seconds are charged.
        """
        when = self.clock.now() if now is None else float(now)
        entry = self._entry(provider, when)
        if entry.sessions_used > 0:
            entry.sessions_used -= 1
        entry.active_started_at = None

    def record_session_end(
        self,
        provider: str,
        now: float | None = None,
        *,
        gpu_seconds: float | None = None,
    ) -> float:
        when = self.clock.now() if now is None else float(now)
        entry = self._entry(provider, when)
        if gpu_seconds is None:
            if entry.active_started_at is not None:
                gpu_seconds = max(0.0, when - entry.active_started_at)
            else:
                gpu_seconds = 0.0
        entry.gpu_seconds_used += max(0.0, float(gpu_seconds))
        entry.last_release_at = when
        entry.active_started_at = None
        return float(gpu_seconds)

    def snapshot(self) -> dict[str, object]:
        return {
            "schema": QUOTA_SCHEMA,
            "entries": {name: entry.as_dict() for name, entry in sorted(self.entries.items())},
        }

    @classmethod
    def from_snapshot(
        cls,
        providers: Sequence[ProviderQuota],
        snapshot: Mapping[str, object],
        clock: Clock | None = None,
    ) -> "QuotaLedger":
        ledger = cls(providers, clock=clock)
        raw = snapshot.get("entries", {})
        if isinstance(raw, dict):
            for name, payload in raw.items():
                if name in ledger.entries and isinstance(payload, dict):
                    ledger.entries[name] = QuotaEntry.from_dict(payload)
        return ledger


class StaggeredScheduler:
    """Spaces provider launch windows so both GPUs do not exhaust together."""

    def __init__(self, providers: Sequence[ProviderQuota], clock: Clock | None = None) -> None:
        self.clock = clock or SystemClock()
        self.quotas = {quota.provider: quota for quota in providers}
        self._origin: float | None = None

    def _ensure_origin(self, now: float) -> float:
        if self._origin is None:
            self._origin = float(now)
        return self._origin

    def set_origin(self, origin: float) -> None:
        self._origin = float(origin)

    def snapshot(self) -> dict[str, object]:
        return {"schema": STAGGER_SCHEMA, "origin": self._origin}

    def restore(self, payload: Mapping[str, object]) -> None:
        origin = payload.get("origin")
        if origin is not None:
            self._origin = float(origin)

    def launch_delay(self, provider: str, now: float | None = None) -> float:
        """Seconds to wait before this provider's staggered launch slot opens."""
        when = self.clock.now() if now is None else float(now)
        quota = self.quotas.get(provider)
        if quota is None or quota.stagger_sec <= 0:
            return 0.0
        origin = self._ensure_origin(when)
        return max(0.0, origin + float(quota.stagger_sec) - when)

    def quota_window_anchor(self, provider: str, now: float) -> float:
        """Anchored quota-window start, offset by the provider's stagger."""
        origin = self._ensure_origin(now)
        quota = self.quotas.get(provider)
        offset = quota.stagger_sec if quota is not None else 0.0
        cycle = quota.window_sec if quota is not None and quota.window_sec > 0 else 0.0
        candidate = origin + offset
        if cycle <= 0:
            return candidate
        if now < candidate:
            return candidate
        steps = int((now - candidate) // cycle)
        return candidate + steps * cycle

    def launch_phase(self, provider: str, now: float, cycle_sec: float) -> float:
        """Normalized [0, 1) phase of this provider inside a shared cycle."""
        if cycle_sec <= 0:
            raise ValueError("cycle_sec must be positive")
        origin = self._ensure_origin(now)
        quota = self.quotas.get(provider)
        offset = quota.stagger_sec if quota is not None else 0.0
        return ((now - origin + offset) % cycle_sec) / cycle_sec

    def order(self, providers: Iterable[str], now: float | None = None) -> list[str]:
        """Providers sorted by stagger offset, then name (deterministic)."""
        when = self.clock.now() if now is None else float(now)
        self._ensure_origin(when)

        def _key(provider: str) -> tuple[float, str]:
            quota = self.quotas.get(provider)
            return (quota.stagger_sec if quota is not None else 0.0, provider)

        return sorted(dict.fromkeys(providers), key=_key)
