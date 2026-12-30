"""Injectable clocks so fault-injection tests never sleep or race real time."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """Seconds-since-epoch source used by leases, quorums, cadence and backoff."""

    def now(self) -> float:  # pragma: no cover - protocol
        ...


class SystemClock:
    """Wall clock; durable state shared across hosts must agree on epoch seconds."""

    def now(self) -> float:
        return time.time()


class FakeClock:
    """Deterministic clock advanced explicitly by tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, delta: float) -> float:
        if delta < 0:
            raise ValueError("FakeClock cannot move backwards")
        self._now += float(delta)
        return self._now

    def set(self, when: float) -> float:
        if when < self._now:
            raise ValueError("FakeClock cannot move backwards")
        self._now = float(when)
        return self._now
