"""Planned handoff before a free-GPU session deadline.

Free Kaggle/Colab sessions end on a wall-clock deadline. Rather than racing the
deadline, the controller computes a save point ``checkpoint_cost + safety
margin`` before it, checkpoints and releases early, and records the resume
cursor for the next node. If too little time remains to finish a checkpoint,
the session releases without saving (the previous atomic generation stays
valid).
"""

from __future__ import annotations

from dataclasses import dataclass

from .clock import Clock, SystemClock


HANDOFF_SCHEMA = "wubu.gpu_resilience.handoff"


@dataclass(frozen=True)
class HandoffDecision:
    action: str
    save: bool
    release: bool
    remaining_sec: float
    save_start_at: float
    release_at: float
    reason: str

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": HANDOFF_SCHEMA,
            "action": self.action,
            "save": self.save,
            "release": self.release,
            "remaining_sec": self.remaining_sec,
            "save_start_at": self.save_start_at,
            "release_at": self.release_at,
            "reason": self.reason,
        }


class HandoffController:
    """Decides when to save and release given a session deadline."""

    def __init__(
        self,
        clock: Clock | None = None,
        *,
        safety_margin_sec: float,
        min_work_window_sec: float = 0.0,
    ) -> None:
        if safety_margin_sec < 0:
            raise ValueError("safety_margin_sec cannot be negative")
        if min_work_window_sec < 0:
            raise ValueError("min_work_window_sec cannot be negative")
        self.clock = clock or SystemClock()
        self.safety_margin_sec = float(safety_margin_sec)
        self.min_work_window_sec = float(min_work_window_sec)

    def decide(
        self,
        deadline: float,
        checkpoint_cost_sec: float,
        now: float | None = None,
    ) -> HandoffDecision:
        when = self.clock.now() if now is None else float(now)
        cost = max(0.0, float(checkpoint_cost_sec))
        remaining = float(deadline) - when
        save_start_at = float(deadline) - self.safety_margin_sec - cost
        release_at = float(deadline) - self.safety_margin_sec
        base = dict(
            remaining_sec=remaining,
            save_start_at=save_start_at,
            release_at=release_at,
        )
        if remaining <= 0:
            return HandoffDecision(
                action="release_only", save=False, release=True,
                reason="deadline_passed", **base,
            )
        if remaining <= cost:
            return HandoffDecision(
                action="release_only", save=False, release=True,
                reason="too_late_to_checkpoint", **base,
            )
        if when >= release_at:
            return HandoffDecision(
                action="save_and_release", save=True, release=True,
                reason="deadline_window", **base,
            )
        if when >= save_start_at:
            return HandoffDecision(
                action="save_and_continue", save=True, release=False,
                reason="approaching_deadline", **base,
            )
        if remaining - cost - self.safety_margin_sec < self.min_work_window_sec:
            return HandoffDecision(
                action="save_and_continue", save=True, release=False,
                reason="short_work_window", **base,
            )
        return HandoffDecision(
            action="continue", save=False, release=False,
            reason="within_window", **base,
        )

    def should_handoff(
        self,
        deadline: float,
        checkpoint_cost_sec: float,
        now: float | None = None,
    ) -> bool:
        return self.decide(deadline, checkpoint_cost_sec, now=now).release
