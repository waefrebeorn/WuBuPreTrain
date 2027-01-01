"""Regression tests for per-provider GPU cluster holds and bounded auto-release.

The 2026-12-31 cluster HOLD blocked both providers after one provider's
failures and never released after a fix landed.  These tests pin the fixes:
one held provider must not stop the other provider, a hold releases once the
checkout tip changes (a fix landed), and automatic releases stay bounded.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_cluster import supervisor as supervisor_mod
from tools.gpu_cluster.supervisor import (
    ClusterSupervisor,
    DesiredNode,
    SessionHandle,
)
from tools.gpu_resilience import FakeClock, ResilienceConfig
from tools.gpu_resilience.config import NodeSpec, ProviderQuota


def _config(state_dir: Path) -> ResilienceConfig:
    base = ResilienceConfig()
    providers = (
        ProviderQuota(
            provider="kaggle_dual_t4",
            max_sessions=100,
            max_gpu_hours=1000.0,
            window_sec=base.provider("kaggle_dual_t4").window_sec,
            cooldown_sec=0.0,
            stagger_sec=0.0,
            account_id="primary",
        ),
        ProviderQuota(
            provider="colab_t4",
            max_sessions=100,
            max_gpu_hours=1000.0,
            window_sec=base.provider("colab_t4").window_sec,
            cooldown_sec=0.0,
            stagger_sec=0.0,
            account_id="primary",
        ),
        ProviderQuota(
            provider="cpu",
            max_sessions=1000000,
            max_gpu_hours=1e6,
            window_sec=0.0,
            cooldown_sec=0.0,
            stagger_sec=0.0,
            account_id="primary",
        ),
    )
    nodes = (
        NodeSpec(name="kaggle", provider="kaggle_dual_t4", shard_count=1, account_id="primary"),
        NodeSpec(name="colab", provider="colab_t4", shard_count=1, account_id="primary"),
        NodeSpec(
            name="cpu",
            provider="cpu",
            shard_count=1,
            max_session_sec=0.0,
            account_id="primary",
        ),
    )
    return base.with_overrides(
        state_dir=str(state_dir / "cluster" / "resilience"),
        state_namespace="wubu-gpu-cluster",
        providers=providers,
        nodes=nodes,
        backoff_base_sec=0.0,
        backoff_max_sec=0.0,
        backoff_jitter=0.0,
        capacity_retry_sec=30.0,
        breaker_failure_threshold=50,
        breaker_open_sec=0.0,
    )


class FakeBackend:
    def __init__(self) -> None:
        self.launches: list[str] = []
        self.launch_error: Exception | None = None
        self.session_state = {"kaggle_dual_t4": "failed", "colab_t4": "failed"}

    def available(self, provider: str) -> tuple[bool, str]:
        return (True, "ready")

    def launch(self, node, *, run_id, attempt, attempt_token, deadline_epoch,
               resume_bytes, now):
        if self.launch_error is not None:
            raise self.launch_error
        self.launches.append(node.provider)
        return SessionHandle(
            provider=node.provider,
            node_id=node.node_id,
            shard=node.shard,
            session_id=f"{node.provider}-{len(self.launches)}",
            attempt=attempt,
            attempt_token=attempt_token,
            started_at=now,
            deadline_epoch=deadline_epoch,
            status="running",
            last_heartbeat=now,
            descriptor={"provider": node.provider},
        )

    def status(self, handle: SessionHandle) -> str:
        return self.session_state.get(handle.provider, "failed")

    def collect(self, handle: SessionHandle, dest_dir: Path) -> dict:
        return {
            "checkpoint_bytes": None,
            "sitrep": {},
            "bootstrap_result": {"returncode": 1, "failure_reason": "bootstrap_exit_1"},
            "logs": [{"name": "bootstrap.log", "text": "remote err: boom\n"}],
        }

    def request_stop(self, handle: SessionHandle) -> dict:
        return {"stop_requested": True}

    def release(self, handle: SessionHandle) -> dict:
        return {"ok": True}


TWO_NODES = (
    DesiredNode(node_id="kaggle", provider="kaggle_dual_t4", shard="shard-0"),
    DesiredNode(node_id="colab", provider="colab_t4", shard="shard-1"),
)


def _git(root: Path, *args: str) -> None:
    env = {
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "PATH": "/usr/bin:/bin",
    }
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)


def _commit(root: Path, message: str) -> None:
    (root / "tip.txt").write_text(message + "\n", encoding="utf-8")
    _git(root, "add", "tip.txt")
    _git(root, "commit", "-m", message)


class HoldRecoveryTests(unittest.TestCase):
    def test_default_quota_does_not_cap_weekly_sessions_at_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            supervisor = ClusterSupervisor(
                root, state_dir, backends=FakeBackend(), clock=FakeClock(0.0)
            )
            quota = supervisor.coordinator.quota.quotas
            for provider in ("kaggle_dual_t4", "colab_t4"):
                self.assertGreater(quota[provider].max_sessions, 2)
                self.assertEqual(quota[provider].max_gpu_hours, 30.0)

    def test_held_provider_does_not_block_other_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            clock = FakeClock(0.0)
            backend = FakeBackend()
            supervisor = ClusterSupervisor(
                root,
                state_dir,
                backends=backend,
                clock=clock,
                config=_config(state_dir),
                desired=TWO_NODES,
                live=True,
            )
            # Only colab keeps failing; kaggle sessions complete.
            backend.session_state = {"kaggle_dual_t4": "complete", "colab_t4": "failed"}
            supervisor._set_hold("colab_t4", "colab_t4: 3 consecutive failures", 3)
            report = supervisor.tick()
            by_provider = {node["provider"]: node for node in report["nodes"]}
            self.assertFalse(by_provider["colab_t4"]["launch"]["launched"])
            self.assertEqual(
                by_provider["colab_t4"]["launch"]["reason"], "hold_after_failures"
            )
            self.assertTrue(
                by_provider["kaggle_dual_t4"]["launch"]["launched"],
                by_provider["kaggle_dual_t4"]["launch"],
            )

    def test_hold_releases_when_new_tip_lands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _git(root, "init", "-q")
            _commit(root, "bad tip")
            state_dir = root / "state"
            state_dir.mkdir()
            clock = FakeClock(0.0)
            backend = FakeBackend()
            supervisor = ClusterSupervisor(
                root,
                state_dir,
                backends=backend,
                clock=clock,
                config=_config(state_dir),
                desired=TWO_NODES,
                live=True,
            )
            supervisor._set_hold("colab_t4", "colab_t4: 3 consecutive failures", 3)

            def colab_node(report: dict) -> dict:
                return next(n for n in report["nodes"] if n["provider"] == "colab_t4")

            same = supervisor.tick()
            self.assertFalse(colab_node(same)["launch"]["launched"])
            self.assertEqual(
                colab_node(same)["launch"]["reason"], "hold_after_failures"
            )
            self.assertTrue((state_dir / "cluster" / "HOLD").is_file())

            _commit(root, "fix landed")
            clock.advance(5.0)
            fixed = supervisor.tick()
            self.assertNotEqual(
                colab_node(fixed)["launch"].get("reason"), "hold_after_failures"
            )
            self.assertTrue(colab_node(fixed)["launch"]["launched"])
            outcomes = [
                json.loads(line)
                for line in (state_dir / "cluster" / "outcomes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertTrue(
                any(rec.get("outcome") == "hold_released" for rec in outcomes)
            )

    def test_auto_release_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _git(root, "init", "-q")
            _commit(root, "tip zero")
            state_dir = root / "state"
            state_dir.mkdir()
            clock = FakeClock(0.0)
            backend = FakeBackend()
            supervisor = ClusterSupervisor(
                root,
                state_dir,
                backends=backend,
                clock=clock,
                config=_config(state_dir),
                desired=TWO_NODES,
                live=True,
            )
            released = 0
            for index in range(supervisor_mod.HOLD_AUTO_RELEASE_MAX + 2):
                supervisor._set_hold(
                    "colab_t4", f"colab_t4: 3 consecutive failures ({index})", 3
                )
                _commit(root, f"tip {index + 1}")
                clock.advance(5.0)
                report = supervisor.tick()
                if report["nodes"][1]["launch"].get("launched"):
                    released += 1
            self.assertEqual(released, supervisor_mod.HOLD_AUTO_RELEASE_MAX)


if __name__ == "__main__":
    unittest.main()
