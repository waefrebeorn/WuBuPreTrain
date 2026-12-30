"""Relaunch with backoff+jitter, circuit breakers, CPU fallback and handback.

* Exponential backoff capped by ``backoff_max_sec`` with symmetric jitter.
* One circuit breaker per GPU provider: after ``breaker_failure_threshold``
  consecutive failures the breaker opens for ``breaker_open_sec`` and then
  allows a single half-open probe.
* When no GPU provider is available, training falls back to the CPU node.
* When a GPU provider recovers, ``plan_handback`` requests a coordinated
  handback (checkpoint on CPU, then relaunch on the GPU).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Iterable, Sequence

from .clock import Clock, SystemClock
from .config import ResilienceConfig


RELAUNCH_SCHEMA = "wubu.gpu_resilience.relaunch"


class BackoffPolicy:
    """Exponential backoff with symmetric jitter, bounded by config."""

    def __init__(self, base_sec: float, max_sec: float, jitter: float) -> None:
        if base_sec < 0 or max_sec < base_sec:
            raise ValueError("invalid backoff bounds")
        if not 0.0 <= jitter <= 1.0:
            raise ValueError("jitter must be in [0, 1]")
        self.base_sec = float(base_sec)
        self.max_sec = float(max_sec)
        self.jitter = float(jitter)

    def delay(self, attempt: int, rng: random.Random | None = None) -> float:
        exponent = max(0, int(attempt))
        raw = self.base_sec * (2 ** min(exponent, 30))
        capped = min(self.max_sec, raw)
        if self.jitter <= 0.0:
            return capped
        generator = rng or random.Random()
        jitter_amount = capped * self.jitter
        value = capped + generator.uniform(-jitter_amount, jitter_amount)
        return max(0.0, min(self.max_sec, value))


@dataclass
class CircuitBreaker:
    provider: str
    failure_threshold: int
    open_sec: float
    clock: Clock
    failures: int = 0
    opened_at: float | None = None
    probe_started_at: float | None = None

    def record_failure(self, now: float | None = None) -> None:
        when = self.clock.now() if now is None else float(now)
        self.failures += 1
        self.probe_started_at = None
        if self.failures >= self.failure_threshold:
            self.opened_at = when

    def record_success(self, now: float | None = None) -> None:
        self.failures = 0
        self.opened_at = None
        self.probe_started_at = None

    def state(self, now: float | None = None) -> str:
        when = self.clock.now() if now is None else float(now)
        if self.opened_at is None:
            return "closed"
        if when - self.opened_at < self.open_sec:
            return "open"
        return "half_open"

    def is_open(self, now: float | None = None) -> bool:
        return self.state(now=now) == "open"

    def allows(self, now: float | None = None) -> bool:
        return self.state(now=now) != "open"

    def try_acquire_probe(self, now: float | None = None) -> bool:
        """Admit one attempt: always when closed, once when half-open."""
        when = self.clock.now() if now is None else float(now)
        current = self.state(now=when)
        if current == "closed":
            return True
        if current == "open":
            return False
        if self.probe_started_at is not None:
            return False
        self.probe_started_at = when
        return True

    def release_probe(self) -> None:
        """Return an unspent half-open probe after a capacity-blocked launch."""
        self.probe_started_at = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "failure_threshold": self.failure_threshold,
            "open_sec": self.open_sec,
            "failures": self.failures,
            "opened_at": self.opened_at,
            "probe_started_at": self.probe_started_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], clock: Clock) -> "CircuitBreaker":
        return cls(
            provider=str(payload["provider"]),
            failure_threshold=int(payload["failure_threshold"]),
            open_sec=float(payload["open_sec"]),
            clock=clock,
            failures=int(payload.get("failures", 0)),
            opened_at=(
                None if payload.get("opened_at") is None else float(payload["opened_at"])
            ),
            probe_started_at=(
                None
                if payload.get("probe_started_at") is None
                else float(payload["probe_started_at"])
            ),
        )


@dataclass(frozen=True)
class LaunchDecision:
    target: str
    provider: str
    delay_sec: float
    attempt: int
    reason: str
    handback: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": RELAUNCH_SCHEMA,
            "target": self.target,
            "provider": self.provider,
            "delay_sec": self.delay_sec,
            "attempt": self.attempt,
            "reason": self.reason,
            "handback": self.handback,
        }


class RelaunchManager:
    """Provider-aware relaunch, breaker, fallback, and handback planner."""

    def __init__(
        self,
        config: ResilienceConfig,
        clock: Clock | None = None,
        *,
        gpu_providers: Sequence[str] | None = None,
    ) -> None:
        self.config = config
        self.clock = clock or SystemClock()
        self.gpu_providers = tuple(
            gpu_providers
            or [q.provider for q in config.providers if q.provider != config.cpu_fallback_provider]
        )
        self.cpu_provider = config.cpu_fallback_provider
        self.backoff = BackoffPolicy(
            config.backoff_base_sec, config.backoff_max_sec, config.backoff_jitter
        )
        self.rng = random.Random(config.rng_seed)
        self.breakers: dict[str, CircuitBreaker] = {
            provider: CircuitBreaker(
                provider=provider,
                failure_threshold=config.breaker_failure_threshold,
                open_sec=config.breaker_open_sec,
                clock=self.clock,
            )
            for provider in self.gpu_providers
        }
        self.attempts: dict[str, int] = {provider: 0 for provider in self.gpu_providers}
        self.retry_at: dict[str, float] = {}
        self.capacity_retry_at: dict[str, float] = {}
        self.on_cpu_fallback = False

    def breaker(self, provider: str) -> CircuitBreaker:
        if provider not in self.breakers:
            raise KeyError(f"no circuit breaker for provider: {provider}")
        return self.breakers[provider]

    def on_provider_failure(
        self, provider: str, now: float | None = None
    ) -> LaunchDecision:
        when = self.clock.now() if now is None else float(now)
        breaker = self.breaker(provider)
        breaker.record_failure(now=when)
        self.attempts[provider] = self.attempts.get(provider, 0) + 1
        delay = self.backoff.delay(self.attempts[provider], self.rng)
        self.retry_at[provider] = when + delay
        reason = "retry_provider" if breaker.allows(when) else "breaker_open"
        return LaunchDecision(
            target=provider,
            provider=provider,
            delay_sec=delay,
            attempt=self.attempts[provider],
            reason=reason,
        )

    def on_provider_success(self, provider: str, now: float | None = None) -> None:
        self.breaker(provider).record_success(now=now)
        self.attempts[provider] = 0
        self.retry_at.pop(provider, None)
        self.capacity_retry_at.pop(provider, None)
        self.on_cpu_fallback = False

    def on_capacity_wait(
        self,
        provider: str,
        now: float | None = None,
        *,
        delay_sec: float | None = None,
    ) -> float:
        """Park a provider in a temporary capacity wait without charging failures."""
        when = self.clock.now() if now is None else float(now)
        delay = (
            float(self.config.capacity_retry_sec)
            if delay_sec is None
            else float(delay_sec)
        )
        delay = max(0.0, delay)
        self.breaker(provider).release_probe()
        self.capacity_retry_at[provider] = when + delay
        return delay

    def clear_cpu_fallback(self) -> None:
        """A GPU session is live again, so the CPU fallback flag no longer applies."""
        self.on_cpu_fallback = False

    def _remaining_capacity_wait(self, provider: str, when: float) -> float:
        retry_at = self.capacity_retry_at.get(provider)
        if retry_at is None:
            return 0.0
        remaining = max(0.0, float(retry_at) - when)
        if remaining <= 0.0:
            self.capacity_retry_at.pop(provider, None)
        return remaining

    def _remaining_backoff(self, provider: str, when: float) -> float:
        retry_at = self.retry_at.get(provider)
        if retry_at is None:
            return 0.0
        return max(0.0, float(retry_at) - when)

    def plan_relaunch(
        self,
        available_providers: Iterable[str],
        now: float | None = None,
    ) -> LaunchDecision:
        when = self.clock.now() if now is None else float(now)
        available = set(available_providers)
        backed_off: list[tuple[float, str]] = []
        capacity_waiting: list[tuple[float, str]] = []
        for provider in self.gpu_providers:
            if provider not in available:
                continue
            capacity_delay = self._remaining_capacity_wait(provider, when)
            if capacity_delay > 0.0:
                capacity_waiting.append((capacity_delay, provider))
                continue
            delay = self._remaining_backoff(provider, when)
            if delay > 0.0:
                backed_off.append((delay, provider))
                continue
            breaker = self.breaker(provider)
            if breaker.try_acquire_probe(when):
                attempt = self.attempts.get(provider, 0)
                return LaunchDecision(
                    target=provider,
                    provider=provider,
                    delay_sec=0.0,
                    attempt=attempt,
                    reason="relaunch_provider",
                )
        if backed_off:
            delay, provider = min(backed_off, key=lambda item: (item[0], item[1]))
            return LaunchDecision(
                target=provider,
                provider=provider,
                delay_sec=delay,
                attempt=self.attempts.get(provider, 0),
                reason="backoff",
            )
        if capacity_waiting:
            delay, provider = min(capacity_waiting, key=lambda item: (item[0], item[1]))
            return LaunchDecision(
                target=provider,
                provider=provider,
                delay_sec=delay,
                attempt=self.attempts.get(provider, 0),
                reason="capacity_wait",
            )
        self.on_cpu_fallback = True
        return LaunchDecision(
            target=self.cpu_provider,
            provider=self.cpu_provider,
            delay_sec=0.0,
            attempt=0,
            reason="cpu_fallback",
        )

    def plan_handback(
        self,
        available_providers: Iterable[str],
        now: float | None = None,
    ) -> LaunchDecision | None:
        """Ask for a handback from CPU when a GPU provider is healthy again."""
        if not self.on_cpu_fallback:
            return None
        when = self.clock.now() if now is None else float(now)
        available = set(available_providers)
        for provider in self.gpu_providers:
            if provider in available and self.breaker(provider).try_acquire_probe(when):
                return LaunchDecision(
                    target=provider,
                    provider=provider,
                    delay_sec=0.0,
                    attempt=0,
                    reason="handback",
                    handback=True,
                )
        return None

    def confirm_handback(self, provider: str, now: float | None = None) -> None:
        if provider not in self.breakers:
            raise KeyError(f"unknown GPU provider: {provider}")
        self.on_cpu_fallback = False
        self.on_provider_success(provider, now=now)

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": RELAUNCH_SCHEMA,
            "attempts": dict(self.attempts),
            "breakers": {name: b.as_dict() for name, b in self.breakers.items()},
            "on_cpu_fallback": self.on_cpu_fallback,
            "capacity_retry_at": dict(self.capacity_retry_at),
        }

    def restore(self, payload: dict[str, Any]) -> None:
        self.on_cpu_fallback = bool(payload.get("on_cpu_fallback", False))
        self.capacity_retry_at = {
            str(name): float(at)
            for name, at in dict(payload.get("capacity_retry_at", {})).items()
            if name in self.breakers
        }
        for name, attempt in dict(payload.get("attempts", {})).items():
            if name in self.attempts:
                self.attempts[name] = int(attempt)
        for name, breaker in dict(payload.get("breakers", {})).items():
            if name in self.breakers and isinstance(breaker, dict):
                self.breakers[name] = CircuitBreaker.from_dict(breaker, self.clock)
