"""Checkpoint cadence derived at runtime from measured cost and failure rate.

Uses the Young/Daly optimal checkpoint interval:

    Young (1974): T = sqrt(2 * C * M)
    Daly  (2006): T = sqrt(2 * C * M) * (1 + sqrt(C / (2M)) / 3 + (C / (2M)) / 9) - C

where ``C`` is the measured checkpoint cost, ``M`` the observed mean time
between failures, and an optional restart cost ``R`` shrinks the effective
failure interval. The result is clamped by ``checkpoint_min_interval_sec`` and
``checkpoint_max_interval_sec`` from the config, so a bad estimate can never
produce an unbounded or zero interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .clock import Clock, SystemClock


@dataclass(frozen=True)
class CadencePolicy:
    min_interval_sec: float
    max_interval_sec: float
    default_checkpoint_cost_sec: float
    default_failure_interval_sec: float
    restart_cost_sec: float = 0.0
    checkpoint_cost_ema: float = 0.3
    failure_interval_ema: float = 0.3

    def __post_init__(self) -> None:
        if self.min_interval_sec <= 0:
            raise ValueError("min_interval_sec must be positive")
        if self.max_interval_sec < self.min_interval_sec:
            raise ValueError("max_interval_sec must be >= min_interval_sec")


def young_interval(checkpoint_cost_sec: float, failure_interval_sec: float) -> float:
    """Classic Young formula; returns 0 for non-positive inputs."""
    if checkpoint_cost_sec <= 0 or failure_interval_sec <= 0:
        return 0.0
    return math.sqrt(2.0 * checkpoint_cost_sec * failure_interval_sec)


def young_daly_interval(
    checkpoint_cost_sec: float,
    failure_interval_sec: float,
    *,
    restart_cost_sec: float = 0.0,
) -> float:
    """Daly's second-order refinement of the Young checkpoint interval."""
    if checkpoint_cost_sec <= 0 or failure_interval_sec <= 0:
        return 0.0
    effective = max(failure_interval_sec - max(0.0, restart_cost_sec), 1e-9)
    base = math.sqrt(2.0 * checkpoint_cost_sec * effective)
    ratio = checkpoint_cost_sec / (2.0 * effective)
    return base * (1.0 + math.sqrt(ratio) / 3.0 + ratio / 9.0) - checkpoint_cost_sec


class CheckpointCadence:
    """Tracks measured checkpoint cost and failure interval; yields bounded T."""

    def __init__(self, policy: CadencePolicy, clock: Clock | None = None) -> None:
        self.policy = policy
        self.clock = clock or SystemClock()
        self.checkpoint_cost_sec = float(policy.default_checkpoint_cost_sec)
        self.failure_interval_sec = float(policy.default_failure_interval_sec)
        self._last_failure_at: float | None = None
        self._last_checkpoint_at: float | None = None

    def observe_checkpoint_cost(self, measured_sec: float) -> float:
        if measured_sec < 0:
            raise ValueError("checkpoint cost cannot be negative")
        alpha = self.policy.checkpoint_cost_ema
        self.checkpoint_cost_sec = (1.0 - alpha) * self.checkpoint_cost_sec + alpha * float(measured_sec)
        return self.checkpoint_cost_sec

    def observe_failure_interval(self, interval_sec: float) -> float:
        if interval_sec <= 0:
            raise ValueError("failure interval must be positive")
        alpha = self.policy.failure_interval_ema
        self.failure_interval_sec = (
            (1.0 - alpha) * self.failure_interval_sec + alpha * float(interval_sec)
        )
        return self.failure_interval_sec

    def record_failure(self, now: float | None = None) -> float | None:
        """Record a failure at ``now``; update M from the gap since the last one."""
        when = self.clock.now() if now is None else float(now)
        observed: float | None = None
        if self._last_failure_at is not None and when > self._last_failure_at:
            observed = when - self._last_failure_at
            self.observe_failure_interval(observed)
        self._last_failure_at = when
        return observed

    def record_checkpoint(self, now: float | None = None) -> float:
        when = self.clock.now() if now is None else float(now)
        previous = self._last_checkpoint_at
        self._last_checkpoint_at = when
        return 0.0 if previous is None else when - previous

    def recorded_checkpoint_cost(self, measured_sec: float, now: float | None = None) -> float:
        """Record both the measured duration and the checkpoint timestamp."""
        cost = self.observe_checkpoint_cost(measured_sec)
        self.record_checkpoint(now)
        return cost

    def raw_interval(self) -> float:
        return young_daly_interval(
            self.checkpoint_cost_sec,
            self.failure_interval_sec,
            restart_cost_sec=self.policy.restart_cost_sec,
        )

    def interval(self) -> float:
        """Young/Daly interval clamped to the configured bounds."""
        raw = self.raw_interval()
        if raw <= 0:
            return self.policy.max_interval_sec
        return max(self.policy.min_interval_sec, min(self.policy.max_interval_sec, raw))

    def lost_steps_bound(self, step_time_sec: float) -> float:
        """Maximum work (in steps) lost on a failure between checkpoints."""
        if step_time_sec <= 0:
            return math.inf
        return self.interval() / float(step_time_sec)

    def is_due(self, now: float | None = None) -> bool:
        when = self.clock.now() if now is None else float(now)
        if self._last_checkpoint_at is None:
            return True
        return (when - self._last_checkpoint_at) >= self.interval()

    def snapshot(self) -> dict[str, float]:
        return {
            "checkpoint_cost_sec": self.checkpoint_cost_sec,
            "failure_interval_sec": self.failure_interval_sec,
            "interval_sec": self.interval(),
            "min_interval_sec": self.policy.min_interval_sec,
            "max_interval_sec": self.policy.max_interval_sec,
        }

    def restore(self, snapshot: dict[str, float]) -> None:
        self.checkpoint_cost_sec = float(snapshot.get("checkpoint_cost_sec", self.checkpoint_cost_sec))
        self.failure_interval_sec = float(
            snapshot.get("failure_interval_sec", self.failure_interval_sec)
        )
