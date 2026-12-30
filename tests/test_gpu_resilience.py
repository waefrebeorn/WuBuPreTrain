"""Deterministic fault-injection tests for tools.gpu_resilience.

Every time-dependent behavior uses ``FakeClock`` so no test sleeps. Covers:
asynchronous quorum, fenced leases / no split brain, atomic two-phase
checkpoints, Young/Daly cadence bounds, planned handoff, quota ledger and
staggering, relaunch backoff/breaker/CPU fallback/handback, shard reassignment,
durable store resume (local + fake HF hub), and a bounded-lost-steps loop.
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_resilience import store as store_module
from tools.gpu_resilience.assignment import ShardAssigner
from tools.gpu_resilience.cadence import (
    CadencePolicy,
    CheckpointCadence,
    young_daly_interval,
    young_interval,
)
from tools.gpu_resilience.checkpoint import CheckpointManager
from tools.gpu_resilience.clock import FakeClock
from tools.gpu_resilience.config import (
    NodeSpec,
    ProviderQuota,
    ResilienceConfig,
    load_config,
)
from tools.gpu_resilience.coordinator import ResilienceCoordinator, StaleEpochError
from tools.gpu_resilience.handoff import HandoffController
from tools.gpu_resilience.lease import LeaseDenied, LeaseManager
from tools.gpu_resilience.quorum import AsyncQuorum, NodeReport
from tools.gpu_resilience.quota import (
    MultiAccountError,
    QuotaExceeded,
    QuotaLedger,
    StaggeredScheduler,
)
from tools.gpu_resilience.relaunch import BackoffPolicy, RelaunchManager
from tools.gpu_resilience.store import (
    HuggingFaceRepoStore,
    LocalDirStore,
    MemoryStore,
    StoreError,
    store_from_config,
)


class FakeHub:
    """In-memory stand-in for the Hugging Face Hub client seam."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.revision = 0
        self.parent_commits: list[str | None] = []
        self.head_value: str | None = "rev-0"

    def read_bytes(self, key: str) -> bytes | None:
        return self.files.get(key)

    def write_bytes(self, key: str, data: bytes, *, parent_commit: str | None = None) -> bool:
        self.files[key] = bytes(data)
        self.revision += 1
        self.parent_commits.append(parent_commit)
        return True

    def list_keys(self) -> list[str]:
        return sorted(self.files)

    def head(self) -> str | None:
        return self.head_value


class _TakeoverStore(MemoryStore):
    """MemoryStore that injects a leadership takeover at one chosen read."""

    def __init__(self, trigger_key: str) -> None:
        super().__init__()
        self._trigger_key = trigger_key
        self._takeover = None

    def set_takeover(self, takeover) -> None:
        self._takeover = takeover

    def read(self, key: str) -> bytes | None:
        if key == self._trigger_key and self._takeover is not None:
            takeover, self._takeover = self._takeover, None
            takeover()
        return super().read(key)


def _write_payload(directory: Path, name: str, body: bytes) -> Path:
    path = directory / name
    path.write_bytes(body)
    return path


class QuorumTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(0.0)
        self.quorum = AsyncQuorum(
            ["kaggle", "colab"],
            self.clock,
            node_ttl_sec=10.0,
            quorum_fraction=1.0,
            min_live_nodes=1,
        )

    def test_round_commits_with_one_dead_node_without_blocking(self) -> None:
        self.quorum.heartbeat("kaggle", 10, 1000)
        self.quorum.heartbeat("colab", 10, 1000)
        self.clock.advance(100.0)  # colab silent past ttl; never waited on
        commit = self.quorum.commit_round(
            "round-1",
            [NodeReport("kaggle", 20, 2000)],
            epoch=1,
        )
        self.assertTrue(commit.committed)
        self.assertEqual(commit.contributors, ("kaggle",))
        self.assertEqual(commit.excluded, ("colab",))
        self.assertTrue(commit.degraded)
        self.assertEqual(commit.token_offset, 2000)

    def test_no_live_nodes_refuses_commit(self) -> None:
        self.clock.advance(1000.0)
        commit = self.quorum.commit_round("round-1", [], epoch=1)
        self.assertFalse(commit.committed)
        self.assertEqual(commit.reason, "no_live_quorum")

    def test_consensus_uses_min_reported_offset(self) -> None:
        commit = self.quorum.commit_round(
            "round-2",
            [
                NodeReport("kaggle", 30, 3000),
                NodeReport("colab", 28, 2800),
            ],
            epoch=2,
        )
        self.assertTrue(commit.committed)
        self.assertEqual(commit.step, 28)
        self.assertEqual(commit.token_offset, 2800)
        self.assertEqual(len(commit.contributors), 2)


class LeaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(1000.0)
        self.store = MemoryStore()
        self.leases = LeaseManager(
            self.store, self.clock, namespace="test", lease_ttl_sec=30.0
        )

    def test_epochs_monotonic_and_stale_zombie_write_rejected(self) -> None:
        first = self.leases.acquire("coordinator", "A")
        self.assertEqual(first.epoch, 1)
        with self.assertRaises(LeaseDenied):
            self.leases.acquire("coordinator", "B")
        self.assertTrue(self.leases.release(first))
        second = self.leases.acquire("coordinator", "B")
        self.assertEqual(second.epoch, 2)
        # Zombie A still holds epoch 1 and tries to overwrite state.
        wrote = self.leases.fenced_write(
            first,
            "state.json",
            lambda _current: b'{"zombie": true}\n',
        )
        self.assertFalse(wrote)
        self.assertIsNone(self.leases.read_fenced("state.json"))
        # New owner writes and wins.
        self.assertTrue(
            self.leases.fenced_write(
                second,
                "state.json",
                lambda _current: b'{"owner": "B"}\n',
            )
        )
        self.assertEqual(self.leases.read_fenced("state.json"), b'{"owner": "B"}\n')
        # Even after releasing, epoch 1 can never write again.
        self.leases.release(second)
        self.assertFalse(
            self.leases.fenced_write(
                first, "state.json", lambda _current: b'{"zombie": 2}\n'
            )
        )

    def test_expired_lease_cannot_write(self) -> None:
        lease = self.leases.acquire("coordinator", "A")
        self.clock.advance(31.0)
        self.assertFalse(
            self.leases.fenced_write(lease, "state.json", lambda _current: b"x")
        )
        self.assertIsNone(self.leases.renew(lease))

    def test_fenced_write_rejects_zombie_cas_after_takeover_in_body(self) -> None:
        clock = FakeClock(1000.0)
        store = _TakeoverStore("state.json")
        leases = LeaseManager(store, clock, namespace="test", lease_ttl_sec=30.0)
        zombie = leases.acquire("coordinator", "A")
        self.assertTrue(
            leases.fenced_write(zombie, "state.json", lambda _current: b'{"owner": "A"}')
        )

        def takeover() -> None:
            clock.advance(31.0)
            successor = leases.acquire("coordinator", "B")
            self.assertTrue(
                leases.fenced_write(
                    successor, "state.json", lambda _current: b'{"owner": "B"}'
                )
            )

        # Leadership changes and newer state lands between the zombie's lease
        # check (made at 1029.0, still valid) and its target read/CAS.
        store.set_takeover(takeover)
        wrote = leases.fenced_write(
            zombie,
            "state.json",
            lambda _current: b'{"owner": "zombie"}',
            now=1029.0,
        )
        self.assertFalse(wrote)
        self.assertEqual(leases.read_fenced("state.json"), b'{"owner": "B"}')


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.clock = FakeClock(0.0)
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.manager = CheckpointManager(
            self.root / "ckpt", keep_generations=2, clock=self.clock
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_atomic_commit_keeps_previous_on_crash_before_publish(self) -> None:
        f1 = _write_payload(self.payload, "weights.bin", b"gen-one")
        self.manager.commit(1, {"weights.bin": f1}, step=10, token_offset=100, epoch=1)
        # Phase 1 only: crash before the generation becomes visible.
        f2 = _write_payload(self.payload, "weights.bin", b"gen-two")
        self.manager.stage(2, {"weights.bin": f2}, step=20, token_offset=200, epoch=1)
        latest = self.manager.latest_manifest()
        self.assertIsNotNone(latest)
        self.assertEqual(latest.generation, 1)
        self.assertEqual(latest.step, 10)
        # Orphan staging is harmless and cleanable.
        self.assertEqual(self.manager.cleanup_staging(), 1)

    def test_corrupt_newest_generation_falls_back(self) -> None:
        f1 = _write_payload(self.payload, "weights.bin", b"gen-one")
        f2 = _write_payload(self.payload, "weights.bin", b"gen-two")
        self.manager.commit(1, {"weights.bin": f1}, step=10, token_offset=100, epoch=1)
        self.manager.commit(2, {"weights.bin": f2}, step=20, token_offset=200, epoch=1)
        self.assertTrue(self.manager.verify_generation(2))
        # Corrupt the newest payload.
        (self.manager.generations_dir / "gen-00000002" / "weights.bin").write_bytes(
            b"tampered"
        )
        self.assertFalse(self.manager.verify_generation(2))
        latest = self.manager.latest_manifest()
        self.assertIsNotNone(latest)
        self.assertEqual(latest.generation, 1)
        # CURRENT pointer was repaired to the good generation.
        self.assertEqual(self.manager.read_current_pointer()["generation"], 1)

    def test_keeps_last_n_good_generations(self) -> None:
        for generation in range(1, 5):
            payload = _write_payload(
                self.payload, "weights.bin", f"gen-{generation}".encode()
            )
            self.manager.commit(
                generation,
                {"weights.bin": payload},
                step=generation * 10,
                token_offset=generation * 100,
                epoch=1,
            )
        self.assertEqual(self.manager.list_generations(), [3, 4])


class CadenceTests(unittest.TestCase):
    def test_young_daly_formula_and_bounds(self) -> None:
        cost, mean = 10.0, 3600.0
        self.assertAlmostEqual(
            young_interval(cost, mean), (2.0 * cost * mean) ** 0.5, places=6
        )
        expected = young_daly_interval(cost, mean)
        self.assertGreater(expected, 0.0)
        self.assertLess(expected, young_interval(cost, mean))
        policy = CadencePolicy(
            min_interval_sec=60.0,
            max_interval_sec=600.0,
            default_checkpoint_cost_sec=cost,
            default_failure_interval_sec=mean,
        )
        cadence = CheckpointCadence(policy, FakeClock(0.0))
        self.assertGreaterEqual(cadence.interval(), 60.0)
        self.assertLessEqual(cadence.interval(), 600.0)
        cadence.observe_checkpoint_cost(100000.0)
        self.assertEqual(cadence.interval(), 600.0)

    def test_runtime_measurements_shift_interval(self) -> None:
        clock = FakeClock(0.0)
        policy = CadencePolicy(
            min_interval_sec=1.0,
            max_interval_sec=10000.0,
            default_checkpoint_cost_sec=5.0,
            default_failure_interval_sec=1000.0,
        )
        cadence = CheckpointCadence(policy, clock)
        base = cadence.interval()
        cadence.recorded_checkpoint_cost(50.0, now=0.0)
        self.assertGreater(cadence.checkpoint_cost_sec, 5.0)
        clock.advance(300.0)
        cadence.record_failure(now=300.0)
        clock.advance(600.0)
        cadence.record_failure(now=900.0)
        self.assertAlmostEqual(cadence.failure_interval_sec, 0.7 * 1000.0 + 0.3 * 600.0)
        self.assertNotEqual(cadence.interval(), base)


class HandoffTests(unittest.TestCase):
    def test_planned_handoff_saves_and_releases_early(self) -> None:
        controller = HandoffController(
            FakeClock(0.0), safety_margin_sec=100.0, min_work_window_sec=10.0
        )
        deadline = 1000.0
        cost = 50.0
        self.assertEqual(
            controller.decide(deadline, cost, now=500.0).action, "continue"
        )
        early = controller.decide(deadline, cost, now=860.0)
        self.assertTrue(early.save)
        self.assertFalse(early.release)
        self.assertEqual(early.action, "save_and_continue")
        release = controller.decide(deadline, cost, now=910.0)
        self.assertTrue(release.save and release.release)
        self.assertEqual(release.action, "save_and_release")
        late = controller.decide(deadline, cost, now=980.0)
        self.assertFalse(late.save)
        self.assertTrue(late.release)
        self.assertEqual(late.reason, "too_late_to_checkpoint")
        self.assertTrue(controller.should_handoff(deadline, cost, now=990.0))


class QuotaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(0.0)
        self.providers = [
            ProviderQuota(provider="kaggle_dual_t4", max_sessions=2, max_gpu_hours=1.0),
            ProviderQuota(
                provider="colab_t4",
                max_sessions=2,
                max_gpu_hours=1.0,
                stagger_sec=3600.0,
            ),
        ]
        self.ledger = QuotaLedger(self.providers, self.clock)

    def test_ledger_refuses_when_exhausted_and_bans_multi_account(self) -> None:
        self.ledger.record_session_start("kaggle_dual_t4", now=0.0)
        self.clock.advance(10.0)
        self.ledger.record_session_end("kaggle_dual_t4", now=10.0)
        self.clock.advance(600.0)
        self.ledger.record_session_start("kaggle_dual_t4", now=610.0)
        self.clock.advance(10.0)
        self.ledger.record_session_end("kaggle_dual_t4", now=620.0)
        self.clock.advance(600.0)
        self.assertFalse(self.ledger.can_start("kaggle_dual_t4", now=1220.0))
        with self.assertRaises(QuotaExceeded):
            self.ledger.record_session_start("kaggle_dual_t4", now=1220.0)
        with self.assertRaises(MultiAccountError):
            self.ledger.register_account("kaggle_dual_t4", "another-account")

    def test_cancel_session_start_refunds_without_cooldown(self) -> None:
        self.ledger.record_session_start("kaggle_dual_t4", now=0.0)
        entry = self.ledger.entries["kaggle_dual_t4"]
        self.assertEqual(entry.sessions_used, 1)
        self.assertIsNotNone(entry.active_started_at)
        self.ledger.cancel_session_start("kaggle_dual_t4", now=0.0)
        self.assertEqual(entry.sessions_used, 0)
        self.assertIsNone(entry.active_started_at)
        self.assertIsNone(entry.last_release_at)
        self.assertEqual(entry.gpu_seconds_used, 0.0)
        self.assertTrue(self.ledger.can_start("kaggle_dual_t4", now=0.0))
        # Never goes negative.
        self.ledger.cancel_session_start("kaggle_dual_t4", now=0.0)
        self.assertEqual(entry.sessions_used, 0)

    def test_staggered_providers_have_distinct_phases(self) -> None:
        scheduler = StaggeredScheduler(self.providers, self.clock)
        scheduler.set_origin(0.0)
        kaggle_phase = scheduler.launch_phase("kaggle_dual_t4", 0.0, 7 * 24 * 3600.0)
        colab_phase = scheduler.launch_phase("colab_t4", 0.0, 7 * 24 * 3600.0)
        self.assertNotEqual(kaggle_phase, colab_phase)
        self.assertEqual(scheduler.launch_delay("kaggle_dual_t4", now=0.0), 0.0)
        self.assertEqual(scheduler.launch_delay("colab_t4", now=0.0), 3600.0)
        self.assertEqual(
            scheduler.order(["colab_t4", "kaggle_dual_t4"]),
            ["kaggle_dual_t4", "colab_t4"],
        )

    def test_staggered_launch_delay_opens_with_time(self) -> None:
        scheduler = StaggeredScheduler(self.providers, self.clock)
        scheduler.set_origin(0.0)
        self.assertAlmostEqual(scheduler.launch_delay("colab_t4", now=0.0), 3600.0)
        self.assertAlmostEqual(scheduler.launch_delay("colab_t4", now=3000.0), 600.0)
        self.assertEqual(scheduler.launch_delay("colab_t4", now=3600.0), 0.0)
        self.assertEqual(scheduler.launch_delay("colab_t4", now=9000.0), 0.0)

    def test_quota_window_anchor_uses_supplied_time(self) -> None:
        scheduler = StaggeredScheduler(self.providers, self.clock)
        scheduler.set_origin(0.0)
        self.assertAlmostEqual(scheduler.quota_window_anchor("colab_t4", now=0.0), 3600.0)
        self.assertAlmostEqual(
            scheduler.quota_window_anchor("colab_t4", now=3600.0 + 7 * 24 * 3600.0),
            3600.0 + 7 * 24 * 3600.0,
        )


class RelaunchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(0.0)
        self.config = ResilienceConfig(
            backoff_base_sec=5.0,
            backoff_max_sec=60.0,
            backoff_jitter=0.25,
            breaker_failure_threshold=3,
            breaker_open_sec=100.0,
        )
        self.manager = RelaunchManager(self.config, self.clock)

    def test_backoff_jitter_bounded_and_deterministic(self) -> None:
        policy = BackoffPolicy(5.0, 60.0, 0.25)
        first = [policy.delay(attempt, random.Random(7)) for attempt in range(6)]
        second = [policy.delay(attempt, random.Random(7)) for attempt in range(6)]
        self.assertEqual(first, second)
        for value in first:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, policy.max_sec)
        for seed in range(50):
            self.assertLessEqual(policy.delay(10, random.Random(seed)), policy.max_sec)
        self.assertEqual(policy.delay(0, random.Random(1)), policy.delay(0, random.Random(1)))

    def test_breaker_opens_then_half_opens(self) -> None:
        breaker = self.manager.breaker("kaggle_dual_t4")
        for _ in range(3):
            self.manager.on_provider_failure("kaggle_dual_t4")
        self.assertEqual(breaker.state(), "open")
        self.assertFalse(breaker.allows())
        self.clock.advance(101.0)
        self.assertEqual(breaker.state(), "half_open")
        self.assertTrue(breaker.allows())
        self.manager.on_provider_success("kaggle_dual_t4")
        self.assertEqual(breaker.state(), "closed")

    def test_half_open_breaker_reserves_single_probe(self) -> None:
        for _ in range(3):
            self.manager.on_provider_failure("kaggle_dual_t4")
        self.clock.advance(101.0)
        self.assertEqual(self.manager.breaker("kaggle_dual_t4").state(), "half_open")
        probe = self.manager.plan_relaunch(["kaggle_dual_t4"], now=101.0)
        self.assertEqual(probe.target, "kaggle_dual_t4")
        self.assertEqual(probe.reason, "relaunch_provider")
        blocked = self.manager.plan_relaunch(["kaggle_dual_t4"], now=101.0)
        self.assertEqual(blocked.target, "cpu")
        self.assertEqual(blocked.reason, "cpu_fallback")
        self.manager.on_provider_success("kaggle_dual_t4", now=101.0)
        recovered = self.manager.plan_relaunch(["kaggle_dual_t4"], now=102.0)
        self.assertEqual(recovered.target, "kaggle_dual_t4")

    def test_backoff_of_one_provider_does_not_block_ready_peer(self) -> None:
        self.manager.on_provider_failure("kaggle_dual_t4", now=0.0)
        only_blocked = self.manager.plan_relaunch(["kaggle_dual_t4"], now=1.0)
        self.assertEqual(only_blocked.reason, "backoff")
        self.assertGreater(only_blocked.delay_sec, 0.0)
        peer = self.manager.plan_relaunch(
            ["kaggle_dual_t4", "colab_t4"], now=1.0
        )
        self.assertEqual(peer.provider, "colab_t4")
        self.assertEqual(peer.reason, "relaunch_provider")
        self.assertEqual(peer.delay_sec, 0.0)

    def test_backoff_elapses_before_relaunch(self) -> None:
        self.manager.on_provider_failure("kaggle_dual_t4", now=0.0)
        waiting = self.manager.plan_relaunch(["kaggle_dual_t4"], now=1.0)
        self.assertEqual(waiting.reason, "backoff")
        self.assertGreater(waiting.delay_sec, 0.0)
        ready = self.manager.plan_relaunch(
            ["kaggle_dual_t4"], now=1.0 + waiting.delay_sec
        )
        self.assertEqual(ready.reason, "relaunch_provider")
        self.assertEqual(ready.delay_sec, 0.0)

    def test_cpu_fallback_then_handback(self) -> None:
        # No CPU fallback active yet: no handback request.
        self.assertIsNone(self.manager.plan_handback(["kaggle_dual_t4", "colab_t4"]))
        self.manager.on_cpu_fallback = False
        decision = self.manager.plan_relaunch([])
        self.assertEqual(decision.target, "cpu")
        self.assertEqual(decision.reason, "cpu_fallback")
        # Both GPUs coming back is a handback request, not an immediate switch.
        handback = self.manager.plan_handback(["colab_t4"], now=0.0)
        self.assertIsNotNone(handback)
        assert handback is not None
        self.assertTrue(handback.handback)
        self.assertEqual(handback.target, "colab_t4")
        self.manager.confirm_handback("colab_t4")
        self.assertFalse(self.manager.on_cpu_fallback)
        self.assertIsNone(self.manager.plan_handback(["kaggle_dual_t4"]))

    def test_capacity_wait_defers_without_failure_budget(self) -> None:
        delay = self.manager.on_capacity_wait("kaggle_dual_t4", now=0.0, delay_sec=30.0)
        self.assertEqual(delay, 30.0)
        self.assertEqual(self.manager.attempts["kaggle_dual_t4"], 0)
        self.assertEqual(self.manager.breaker("kaggle_dual_t4").failures, 0)
        self.assertEqual(self.manager.breaker("kaggle_dual_t4").state(), "closed")
        waiting = self.manager.plan_relaunch(["kaggle_dual_t4"], now=1.0)
        self.assertEqual(waiting.provider, "kaggle_dual_t4")
        self.assertEqual(waiting.reason, "capacity_wait")
        self.assertFalse(self.manager.on_cpu_fallback)
        self.assertAlmostEqual(waiting.delay_sec, 29.0)
        # A ready peer still launches immediately while the blocked one waits.
        peer = self.manager.plan_relaunch(["kaggle_dual_t4", "colab_t4"], now=1.0)
        self.assertEqual(peer.provider, "colab_t4")
        self.assertEqual(peer.reason, "relaunch_provider")
        # With both providers blocked, the planner yields capacity_wait, not CPU.
        self.manager.on_capacity_wait("colab_t4", now=1.0, delay_sec=5.0)
        both = self.manager.plan_relaunch(["kaggle_dual_t4", "colab_t4"], now=1.0)
        self.assertEqual(both.reason, "capacity_wait")
        self.assertFalse(self.manager.on_cpu_fallback)
        self.assertEqual(self.manager.plan_relaunch([], now=1.0).reason, "cpu_fallback")
        ready = self.manager.plan_relaunch(["kaggle_dual_t4"], now=30.0)
        self.assertEqual(ready.provider, "kaggle_dual_t4")
        self.assertEqual(ready.reason, "relaunch_provider")
        self.assertNotIn("kaggle_dual_t4", self.manager.capacity_retry_at)

    def test_capacity_wait_releases_half_open_probe_and_clears_fallback(self) -> None:
        for _ in range(3):
            self.manager.on_provider_failure("kaggle_dual_t4", now=0.0)
        self.clock.advance(101.0)
        breaker = self.manager.breaker("kaggle_dual_t4")
        self.assertEqual(breaker.state(), "half_open")
        probe = self.manager.plan_relaunch(["kaggle_dual_t4"], now=101.0)
        self.assertEqual(probe.reason, "relaunch_provider")
        self.manager.on_capacity_wait("kaggle_dual_t4", now=101.0, delay_sec=5.0)
        self.assertIsNone(breaker.probe_started_at)
        self.assertEqual(breaker.state(), "half_open")
        again = self.manager.plan_relaunch(["kaggle_dual_t4"], now=101.0)
        self.assertEqual(again.reason, "capacity_wait")
        # A successful launch on GPU clears a stale CPU fallback flag.
        self.manager.on_cpu_fallback = True
        self.manager.clear_cpu_fallback()
        self.assertFalse(self.manager.on_cpu_fallback)


class AssignmentTests(unittest.TestCase):
    def test_reassign_preserves_all_shards_and_resumes_committed_offsets(self) -> None:
        assigner = ShardAssigner(4)
        plan = assigner.initial(["kaggle", "colab"])
        self.assertEqual(
            sorted(shard for a in plan.assignments for shard in a.shards),
            [0, 1, 2, 3],
        )
        dead_node = plan.assignments[0].node
        live_node = plan.assignments[1].node
        reassigned = assigner.reassign(
            plan,
            dead_node,
            [live_node],
            committed_offsets={0: 100, 1: 200, 2: 300, 3: 400},
        )
        assigner.validate(reassigned)
        self.assertEqual(len(reassigned.assignments), 1)
        self.assertEqual(reassigned.assignments[0].shards, (0, 1, 2, 3))
        self.assertEqual(reassigned.offset_map(), {0: 100, 1: 200, 2: 300, 3: 400})
        self.assertEqual(reassigned.reassigned_from, dead_node)
        self.assertEqual(reassigned.epoch, plan.epoch + 1)


class StoreTests(unittest.TestCase):
    def test_local_dir_store_cas_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalDirStore(tmp)
            self.assertIsNone(store.read("a/b.json"))
            store.write("a/b.json", b"one")
            self.assertEqual(store.read("a/b.json"), b"one")
            self.assertEqual(store.list_keys("a/"), ["a/b.json"])
            self.assertTrue(store.compare_and_swap("a/b.json", b"one", b"two"))
            self.assertFalse(store.compare_and_swap("a/b.json", b"one", b"three"))
            self.assertEqual(store.read("a/b.json"), b"two")

    def test_hf_store_token_from_env_and_injected_hub(self) -> None:
        fake = FakeHub()
        with mock.patch.dict(
            os.environ, {"HF_TOKEN": "env-token-value"}, clear=False
        ):
            store = HuggingFaceRepoStore("org/wubu-state", hub=fake)
            self.assertEqual(store.token, "env-token-value")
            self.assertIsNone(store.read("coordinator.json"))
            store.write("coordinator.json", b"state-1")
            self.assertEqual(store.read("coordinator.json"), b"state-1")
            self.assertTrue(
                store.compare_and_swap("coordinator.json", b"state-1", b"state-2")
            )
            self.assertEqual(fake.parent_commits[-1], "rev-0")
            self.assertFalse(
                store.compare_and_swap("coordinator.json", b"state-1", b"state-3")
            )
            self.assertEqual(store.list_keys(), ["coordinator.json"])
            self.assertNotIn(b"env-token-value", fake.files["coordinator.json"])

    def test_hf_store_missing_token_refuses_read(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(
                store_module._HfHubAdapter,
                "read_bytes",
                side_effect=AssertionError("hub contacted without a token"),
            ):
                store = HuggingFaceRepoStore("org/wubu-state")
                with self.assertRaises(StoreError) as ctx:
                    store.read("coordinator.json")
                self.assertIn("token", str(ctx.exception).lower())

    def test_hf_compare_and_swap_requires_head_revision(self) -> None:
        fake = FakeHub()
        store = HuggingFaceRepoStore("org/wubu-state", hub=fake, token="t")
        store.write("coordinator.json", b"state-1")
        fake.head_value = None
        with self.assertRaises(StoreError):
            store.compare_and_swap("coordinator.json", b"state-1", b"state-2")
        self.assertEqual(fake.files["coordinator.json"], b"state-1")

    def test_hf_adapter_head_failure_raises_store_error(self) -> None:
        adapter = store_module._HfHubAdapter("org/wubu-state", "main", "t", None)
        fake_api = mock.Mock()
        fake_api.repo_info.side_effect = RuntimeError("network down")
        with mock.patch.object(adapter, "_api", return_value=fake_api):
            with self.assertRaises(StoreError):
                adapter.head()


class CoordinatorResumeTests(unittest.TestCase):
    def _config(self) -> ResilienceConfig:
        return ResilienceConfig(
            nodes=(
                NodeSpec(name="kaggle", provider="kaggle_dual_t4", shard_count=2),
                NodeSpec(name="colab", provider="colab_t4", shard_count=2),
                NodeSpec(name="cpu", provider="cpu", shard_count=2),
            ),
            providers=(
                ProviderQuota(provider="kaggle_dual_t4", max_sessions=4),
                ProviderQuota(provider="colab_t4", max_sessions=4, stagger_sec=3600.0),
                ProviderQuota(
                    provider="cpu", max_sessions=1000, window_sec=0.0, cooldown_sec=0.0
                ),
            ),
            node_ttl_sec=10.0,
            lease_ttl_sec=30.0,
            checkpoint_min_interval_sec=5.0,
            checkpoint_max_interval_sec=100.0,
            backoff_base_sec=1.0,
            backoff_max_sec=10.0,
        )

    def test_restart_resumes_generation_epoch_and_reassigns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalDirStore(Path(tmp) / "store")
            payload_dir = Path(tmp) / "payload"
            payload_dir.mkdir()
            payload = _write_payload(payload_dir, "weights.bin", b"gen-1")
            clock = FakeClock(0.0)
            config = self._config()
            coordinator = ResilienceCoordinator(
                config,
                store,
                clock,
                checkpoint_root=Path(tmp) / "ckpt",
                coordinator_id="coordinator-a",
            )
            lease_a = coordinator.acquire_leadership(now=0.0)
            self.assertEqual(lease_a.epoch, 1)
            coordinator.heartbeat("kaggle", 10, 1000, now=0.0)
            coordinator.heartbeat("colab", 10, 1000, now=0.0)
            commit = coordinator.commit_round(
                "r1",
                [NodeReport("kaggle", 10, 1000), NodeReport("colab", 10, 1000)],
                now=0.0,
            )
            self.assertTrue(commit.committed)
            manifest = coordinator.force_checkpoint(
                {"weights.bin": payload}, checkpoint_cost_sec=2.0, now=0.0
            )
            self.assertEqual(manifest.generation, 1)

            # This host sleeps for days; a different coordinator starts fresh.
            clock.advance(31.0)
            resumed = ResilienceCoordinator(
                config,
                store,
                clock,
                checkpoint_root=Path(tmp) / "ckpt",
                coordinator_id="coordinator-b",
            )
            self.assertTrue(resumed.restored)
            self.assertEqual(resumed.generation, 1)
            self.assertEqual(resumed.step, 10)
            lease_b = resumed.acquire_leadership(now=31.0)
            self.assertGreater(lease_b.epoch, lease_a.epoch)

            # Zombie coordinator A still thinks it owns epoch 1.
            with self.assertRaises(StaleEpochError):
                coordinator.persist(now=32.0)
            # New coordinator continues from the resumed state.
            payload2 = _write_payload(payload_dir, "weights.bin", b"gen-2")
            manifest2 = resumed.force_checkpoint(
                {"weights.bin": payload2}, checkpoint_cost_sec=2.0, now=32.0
            )
            self.assertEqual(manifest2.generation, 2)
            plan = resumed.reassign_dead_node(
                "colab",
                ["kaggle", "cpu"],
                committed_offsets={0: 10, 1: 20, 2: 30, 3: 40},
                now=32.0,
            )
            self.assertTrue(resumed.assigner.validate(plan) is None)
            self.assertNotIn("colab", {a.node for a in plan.assignments})


class CoordinatorRelaunchWiringTests(unittest.TestCase):
    def _config(self) -> ResilienceConfig:
        return ResilienceConfig(
            nodes=(
                NodeSpec(name="kaggle", provider="kaggle_dual_t4", shard_count=1),
                NodeSpec(name="colab", provider="colab_t4", shard_count=1),
                NodeSpec(name="cpu", provider="cpu", shard_count=1),
            ),
            providers=(
                ProviderQuota(
                    provider="kaggle_dual_t4",
                    max_sessions=1,
                    max_gpu_hours=100.0,
                    cooldown_sec=0.0,
                ),
                ProviderQuota(
                    provider="colab_t4",
                    max_sessions=4,
                    max_gpu_hours=100.0,
                    cooldown_sec=0.0,
                    stagger_sec=3600.0,
                ),
                ProviderQuota(
                    provider="cpu",
                    max_sessions=100000,
                    max_gpu_hours=100000.0,
                    window_sec=0.0,
                    cooldown_sec=0.0,
                ),
            ),
        )

    def _coordinator(self, clock: FakeClock) -> ResilienceCoordinator:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return ResilienceCoordinator(
            self._config(),
            MemoryStore(),
            clock,
            checkpoint_root=Path(tmp.name) / "ckpt",
        )

    def test_plan_relaunch_skips_quota_exhausted_provider(self) -> None:
        clock = FakeClock(0.0)
        coordinator = self._coordinator(clock)
        coordinator.record_session_start("kaggle_dual_t4", now=0.0)
        coordinator.record_session_end("kaggle_dual_t4", now=1.0)
        self.assertFalse(coordinator.quota.can_start("kaggle_dual_t4", now=10.0))
        decision = coordinator.plan_relaunch(["kaggle_dual_t4", "colab_t4"], now=10.0)
        self.assertNotEqual(decision.provider, "kaggle_dual_t4")
        self.assertEqual(decision.provider, "colab_t4")

    def test_plan_relaunch_honors_stagger_window(self) -> None:
        clock = FakeClock(0.0)
        coordinator = self._coordinator(clock)
        waiting = coordinator.plan_relaunch(["colab_t4"], now=0.0)
        self.assertEqual(waiting.provider, "colab_t4")
        self.assertEqual(waiting.reason, "stagger_wait")
        self.assertAlmostEqual(waiting.delay_sec, 3600.0)
        still_waiting = coordinator.plan_relaunch(["colab_t4"], now=1000.0)
        self.assertEqual(still_waiting.reason, "stagger_wait")
        self.assertAlmostEqual(still_waiting.delay_sec, 2600.0)
        open_slot = coordinator.plan_relaunch(["colab_t4"], now=3600.0)
        self.assertEqual(open_slot.provider, "colab_t4")
        self.assertEqual(open_slot.reason, "relaunch_provider")
        self.assertEqual(open_slot.delay_sec, 0.0)


class ConfigTests(unittest.TestCase):
    def test_env_state_dir_is_applied(self) -> None:
        env = {"WUBU_RESILIENCE_STATE_DIR": "/tmp/wubu-resilience-state"}
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = load_config()
        self.assertEqual(cfg.state_dir, "/tmp/wubu-resilience-state")
        self.assertEqual(cfg.to_dict()["state_dir"], "/tmp/wubu-resilience-state")


class FaultInjectionSoakTests(unittest.TestCase):
    def test_bounded_lost_steps_and_no_split_brain(self) -> None:
        config = ResilienceConfig(
            nodes=(
                NodeSpec(name="kaggle", provider="kaggle_dual_t4", shard_count=1),
                NodeSpec(name="colab", provider="colab_t4", shard_count=1),
                NodeSpec(name="cpu", provider="cpu", shard_count=1),
            ),
            node_ttl_sec=10.0,
            lease_ttl_sec=25.0,
            checkpoint_min_interval_sec=5.0,
            checkpoint_max_interval_sec=40.0,
            default_checkpoint_cost_sec=2.0,
            default_failure_interval_sec=50.0,
            restart_cost_sec=1.0,
            keep_generations=3,
        )
        clock = FakeClock(0.0)
        store = MemoryStore()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        workdir = Path(tmp.name)
        payload = _write_payload(workdir, "weights.bin", b"weights")
        coordinator = ResilienceCoordinator(
            config, store, clock, checkpoint_root=workdir / "ckpt"
        )
        coordinator.acquire_leadership(now=0.0)

        step_time_sec = 1.0
        last_checkpoint_step = 0
        max_lost_steps = 0
        degraded_commits = 0
        committed_epochs: list[int] = []
        failures = {97, 211, 349}

        for step in range(1, 501):
            clock.advance(step_time_sec)
            now = clock.now()
            self.assertTrue(coordinator.renew_leadership(now=now))
            colab_alive = not (150 <= step <= 230 or 400 <= step <= 430)
            reports = [NodeReport("kaggle", step, step * 100)]
            if colab_alive:
                reports.append(NodeReport("colab", step, step * 100))
            commit = coordinator.commit_round(f"r-{step}", reports, now=now)
            self.assertTrue(commit.committed, f"round {step} must not block")
            if commit.degraded:
                degraded_commits += 1
            committed_epochs.append(commit.epoch)

            if step in failures:
                lost = step - last_checkpoint_step
                bound = coordinator.cadence.lost_steps_bound(step_time_sec) + 1.0
                self.assertLessEqual(lost, bound, f"lost {lost} steps > bound {bound}")
                max_lost_steps = max(max_lost_steps, lost)
                coordinator.record_failure(now=now)

            if coordinator.cadence.is_due(now=now):
                coordinator.force_checkpoint(
                    {"weights.bin": payload},
                    checkpoint_cost_sec=2.0,
                    now=now,
                )
                last_checkpoint_step = step

        self.assertGreater(degraded_commits, 0)
        self.assertEqual(set(committed_epochs), {1})
        self.assertGreater(max_lost_steps, 0)

        # Split-brain check: a paused coordinator with an old epoch is fenced.
        clock.advance(30.0)
        successor = ResilienceCoordinator(
            config,
            store,
            clock,
            checkpoint_root=workdir / "ckpt",
            coordinator_id="successor",
        )
        self.assertEqual(successor.generation, coordinator.generation)
        successor.acquire_leadership(now=clock.now())
        with self.assertRaises(StaleEpochError):
            coordinator.commit_round(
                "zombie", [NodeReport("kaggle", 999, 99900)], now=clock.now()
            )

        # The maximum gap between checkpoints is bounded by the cadence cap.
        self.assertLessEqual(
            max_lost_steps,
            config.checkpoint_max_interval_sec / step_time_sec + 1.0,
        )


if __name__ == "__main__":
    unittest.main()

class ResilienceStateDirWiringTests(unittest.TestCase):
    def _config(self, state_dir: str = "") -> ResilienceConfig:
        return ResilienceConfig(
            nodes=(NodeSpec(name="kaggle", provider="kaggle_dual_t4", shard_count=1),),
            providers=(
                ProviderQuota(
                    provider="kaggle_dual_t4",
                    max_sessions=2,
                    max_gpu_hours=24.0,
                    cooldown_sec=0.0,
                ),
            ),
            state_dir=state_dir,
        )

    def test_store_from_config_uses_state_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "resilience-state"
            store = store_from_config(self._config(str(root)))
            self.assertIsInstance(store, LocalDirStore)
            store.write("probe.json", b"{}\n")
            self.assertTrue((root / "probe.json").is_file())

    def test_store_from_config_fails_closed_without_target(self) -> None:
        with self.assertRaises(StoreError):
            store_from_config(self._config(""))

    def test_coordinator_from_config_uses_state_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "resilience-state"
            clock = FakeClock(0.0)
            coordinator = ResilienceCoordinator.from_config(
                self._config(str(root)),
                checkpoint_root=Path(tmp) / "ckpt",
                clock=clock,
            )
            coordinator.acquire_leadership(now=0.0)
            state_file = root / "wubu-training" / "coordinator.json"
            self.assertTrue(state_file.is_file())
            import base64
            import json

            raw = state_file.read_bytes()
            fenced = json.loads(raw.decode("utf-8"))
            payload = json.loads(base64.b64decode(fenced["payload"]).decode("utf-8"))
            self.assertEqual(payload["generation"], 0)
            self.assertEqual(payload["epoch"], 1)
            self.assertEqual(payload["scheduler"]["origin"], None)


class ResilienceDefectFixTests(unittest.TestCase):
    def test_handback_half_open_admits_single_probe(self) -> None:
        clock = FakeClock(0.0)
        config = ResilienceConfig(
            backoff_base_sec=5.0,
            backoff_max_sec=60.0,
            backoff_jitter=0.25,
            breaker_failure_threshold=3,
            breaker_open_sec=100.0,
        )
        manager = RelaunchManager(config, clock)
        manager.on_cpu_fallback = True
        for _ in range(3):
            manager.on_provider_failure("kaggle_dual_t4")
        self.assertEqual(manager.breaker("kaggle_dual_t4").state(101.0), "half_open")
        first = manager.plan_handback(["kaggle_dual_t4"], now=101.0)
        self.assertIsNotNone(first)
        second = manager.plan_handback(["kaggle_dual_t4"], now=101.0)
        self.assertIsNone(second)

    def test_scheduler_origin_survives_coordinator_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalDirStore(Path(tmp) / "store")
            config = ResilienceConfig(
                nodes=(NodeSpec(name="colab", provider="colab_t4", shard_count=1),),
                providers=(
                    ProviderQuota(
                        provider="colab_t4",
                        max_sessions=4,
                        max_gpu_hours=100.0,
                        cooldown_sec=0.0,
                        stagger_sec=3600.0,
                    ),
                ),
            )
            clock = FakeClock(1000.0)
            coordinator = ResilienceCoordinator(
                config,
                store,
                clock,
                checkpoint_root=Path(tmp) / "ckpt",
                coordinator_id="coordinator-a",
            )
            coordinator.acquire_leadership(now=1000.0)
            decision = coordinator.plan_relaunch(["colab_t4"], now=1000.0)
            self.assertEqual(decision.reason, "stagger_wait")
            self.assertAlmostEqual(decision.delay_sec, 3600.0)

            resumed = ResilienceCoordinator(
                config,
                store,
                clock,
                checkpoint_root=Path(tmp) / "ckpt",
                coordinator_id="coordinator-b",
            )
            self.assertTrue(resumed.restored)
            # Origin stays at 1000.0, so at 2000.0 the remaining delay is 2600s
            # rather than a freshly re-pinned 3600s stagger.
            self.assertAlmostEqual(
                resumed.scheduler.launch_delay("colab_t4", now=2000.0), 2600.0
            )

    def test_quota_window_anchor_shifts_window_boundary(self) -> None:
        clock = FakeClock(0.0)
        providers = (
            ProviderQuota(
                provider="kaggle_dual_t4",
                max_sessions=1,
                max_gpu_hours=100.0,
                window_sec=1000.0,
                cooldown_sec=0.0,
            ),
        )
        ledger = QuotaLedger(providers, clock)
        ledger.set_window_anchor(
            lambda provider, now: float(int(now // 1000.0) * 1000.0)
        )
        ledger.record_session_start("kaggle_dual_t4", now=900.0)
        self.assertFalse(ledger.can_start("kaggle_dual_t4", now=999.0))
        # Anchored window resets at the 1000s bucket, not at start+window.
        self.assertTrue(ledger.can_start("kaggle_dual_t4", now=1000.0))
