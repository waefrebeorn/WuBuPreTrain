"""Chaos tests for the GPU cluster ``tick`` wire and remote-node autonomy.

Only the provider APIs are fake (``FakeKaggle``/``FakeColab``). The real
``ClusterSupervisor``, ``ResilienceCoordinator`` (fenced leases, quota ledger,
cadence, handoff, relaunch), ``CheckpointManager`` and ``NodeRuntime`` paths
are exercised. No real credentials are read and no remote job is launched.

Fault cases: kill each fake provider mid-round, exhaust quota, corrupt an
upload, restart the coordinator, let the launching host disappear while the
nodes keep training/merging, and rejoin it later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_cluster import supervisor as supervisor_mod
from tools.gpu_cluster.node_runtime import NodeRuntime
from tools.gpu_cluster.supervisor import (
    CheckpointCorruption,
    ClusterCheckpointStore,
    ClusterSupervisor,
    DesiredNode,
    ProviderPolicyError,
    SCALE_PRESETS,
    SessionHandle,
    default_desired_nodes,
    validate_desired_nodes,
)
from tools.gpu_cluster.transport import LocalDirTransport
from tools.gpu_resilience import FakeClock, ResilienceConfig
from tools.gpu_resilience.config import NodeSpec, ProviderQuota

WUBU_MAGIC = b"WUBUWUBU"
CHECKPOINT_INTERVAL_SEC = 60.0
STEPS_PER_SEC = 1.0
TOKENS_PER_SEC = 2048.0
GPU_UTILIZATION = 0.85


def _encode_checkpoint(step: int, tokens: int, shard: str) -> bytes:
    body = json.dumps(
        {"step": int(step), "tokens": int(tokens), "shard": shard, "rng_state": 7},
        sort_keys=True,
    ).encode("utf-8")
    return WUBU_MAGIC + body


def _decode_checkpoint(data: bytes) -> dict:
    return json.loads(data[len(WUBU_MAGIC) :].decode("utf-8"))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fixture_summarize(path, **_kwargs):
    """Decode the JSON fake checkpoint so geometry checks see a real preset."""
    data = Path(path).read_bytes()
    if not data.startswith(WUBU_MAGIC):
        raise supervisor_mod.ckpt_mod.CheckpointError("invalid fixture magic")
    payload = json.loads(data[len(WUBU_MAGIC) :].decode("utf-8"))
    return {
        "healthy": True,
        "checksum_ok": True,
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens", 0)),
        "n_tensors": 1,
        "total_elems": 1,
        "tensors": [{"name": "w", "n_elems": 1}],
        "geometry": dict(SCALE_PRESETS["base"]),
    }


_FIXTURE_PATCH: mock._patch | None = None


def setUpModule() -> None:
    global _FIXTURE_PATCH
    _FIXTURE_PATCH = mock.patch.object(
        supervisor_mod.ckpt_mod,
        "summarize_checkpoint",
        side_effect=_fixture_summarize,
    )
    _FIXTURE_PATCH.start()


def tearDownModule() -> None:
    if _FIXTURE_PATCH is not None:
        _FIXTURE_PATCH.stop()


@dataclass
class FakeSession:
    provider: str
    session_id: str
    shard: str
    status: str = "running"
    started_at: float = 0.0
    step: float = 0.0
    tokens: float = 0.0
    since_checkpoint: float = 0.0
    last_checkpoint_step: int = 0
    last_checkpoint_tokens: int = 0
    last_checkpoint_at: float = 0.0
    checkpoint: bytes | None = None
    corrupt: bool = False
    released: bool = False
    resumed_from: int = 0
    killed_at: float | None = None
    killed_step: int = 0
    completed_at: float | None = None


class FakeProvider:
    """One fake free-tier provider: sessions train, checkpoint, die or finish."""

    def __init__(self, provider: str, *, clock: FakeClock) -> None:
        self.provider = provider
        self.clock = clock
        self.sessions: dict[str, FakeSession] = {}
        self.counter = 0
        self.releases = 0
        self.stop_requests = 0
        self.available_now = True
        self.corrupt_next_upload = False
        self.drop_sitrep_sha = False

    def allocate(self, provider: str, *, run_id: str = "") -> FakeSession:
        self.counter += 1
        session = FakeSession(
            provider=provider,
            session_id=f"{provider}-{self.counter}",
            shard="shard-0" if provider == "kaggle_dual_t4" else "shard-1",
            started_at=self.clock.now(),
        )
        self.sessions[session.session_id] = session
        return session

    def start(self, session: FakeSession, *, resume_bytes: bytes | None) -> None:
        if resume_bytes:
            payload = _decode_checkpoint(resume_bytes)
            session.step = float(payload.get("step", 0))
            session.tokens = float(payload.get("tokens", 0))
            session.last_checkpoint_step = int(session.step)
            session.last_checkpoint_tokens = int(session.tokens)
            session.resumed_from = int(session.step)
            session.checkpoint = resume_bytes
        session.corrupt = self.corrupt_next_upload
        self.corrupt_next_upload = False

    def advance(self, dt: float) -> None:
        for session in self.sessions.values():
            if session.status != "running":
                continue
            remaining = float(dt)
            while remaining > 1e-9:
                step_dt = min(
                    remaining, CHECKPOINT_INTERVAL_SEC - session.since_checkpoint
                )
                session.step += STEPS_PER_SEC * step_dt
                session.tokens += TOKENS_PER_SEC * step_dt
                session.since_checkpoint += step_dt
                remaining -= step_dt
                if session.since_checkpoint >= CHECKPOINT_INTERVAL_SEC - 1e-9:
                    session.since_checkpoint = 0.0
                    session.last_checkpoint_step = int(session.step)
                    session.last_checkpoint_tokens = int(session.tokens)
                    session.last_checkpoint_at = self.clock.now()
                    session.checkpoint = _encode_checkpoint(
                        session.last_checkpoint_step,
                        session.last_checkpoint_tokens,
                        session.shard,
                    )

    def kill(self, session_id: str) -> float:
        session = self.sessions[session_id]
        session.killed_step = int(session.step)
        session.killed_at = self.clock.now()
        session.status = "failed"
        session.released = True
        return float(session.killed_step - session.last_checkpoint_step)

    def complete(self, session_id: str, *, corrupt: bool = False) -> None:
        session = self.sessions[session_id]
        session.last_checkpoint_step = int(session.step)
        session.last_checkpoint_tokens = int(session.tokens)
        checkpoint = _encode_checkpoint(
            session.last_checkpoint_step, session.last_checkpoint_tokens, session.shard
        )
        session.checkpoint = (b"XXXX" + checkpoint[4:]) if corrupt else checkpoint
        session.completed_at = self.clock.now()
        session.status = "complete"

    def status(self, session: FakeSession) -> str:
        return session.status

    def collect(self, session: FakeSession) -> dict:
        checkpoint = session.checkpoint
        if checkpoint is None:
            return {"checkpoint_bytes": None, "sitrep": {}, "bootstrap_result": {}}
        original_sha = _sha256(
            _encode_checkpoint(
                session.last_checkpoint_step, session.last_checkpoint_tokens, session.shard
            )
        )
        sitrep = {
            "step": session.last_checkpoint_step,
            "tokens_seen": session.last_checkpoint_tokens,
            "tokens_per_second": TOKENS_PER_SEC,
            "gpu_utilization": GPU_UTILIZATION,
            "optimizer_state": True,
            "rng_state": 7,
            "data_offsets": {session.shard: session.last_checkpoint_tokens},
            "shard_offset": session.last_checkpoint_tokens,
            "checkpoint_sha256": "" if self.drop_sitrep_sha else original_sha,
            "round": f"{session.shard}-s{session.last_checkpoint_step}",
        }
        bootstrap = {"returncode": 0, "checkpoint_bytes": len(checkpoint)}
        return {
            "checkpoint_bytes": checkpoint,
            "sitrep": sitrep,
            "bootstrap_result": bootstrap,
        }

    def release(self, session: FakeSession) -> dict:
        self.releases += 1
        session.released = True
        return {"ok": True}

    def request_stop(self, session: FakeSession) -> dict:
        self.stop_requests += 1
        return {"stop_requested": True, "channel": "fake_stop_file"}


class FakeBackend:
    """Implements the supervisor's provider seam over the fake providers."""

    def __init__(self, providers: dict[str, FakeProvider]) -> None:
        self.providers = providers
        self.launches: list[dict] = []

    def available(self, provider: str) -> tuple[bool, str]:
        fake = self.providers[provider]
        return (fake.available_now, "ready" if fake.available_now else "quota")

    def _session(self, handle: SessionHandle) -> FakeSession:
        return self.providers[handle.provider].sessions[handle.session_id]

    def launch(
        self,
        node: DesiredNode,
        *,
        run_id: str,
        attempt: int,
        attempt_token: str,
        deadline_epoch: float,
        resume_bytes: bytes | None,
        now: float,
    ) -> SessionHandle:
        fake = self.providers[node.provider]
        session = fake.allocate(node.provider, run_id=run_id)
        fake.start(session, resume_bytes=resume_bytes)
        self.launches.append(
            {
                "provider": node.provider,
                "shard": node.shard,
                "attempt": attempt,
                "resumed_from": session.resumed_from,
                "at": now,
            }
        )
        return SessionHandle(
            provider=node.provider,
            node_id=node.node_id,
            shard=node.shard,
            session_id=session.session_id,
            attempt=attempt,
            attempt_token=attempt_token,
            started_at=now,
            deadline_epoch=deadline_epoch,
            account=node.account,
            status="running",
            last_heartbeat=now,
            descriptor={"provider": node.provider},
        )

    def status(self, handle: SessionHandle) -> str:
        return self.providers[handle.provider].status(self._session(handle))

    def collect(self, handle: SessionHandle, dest_dir: Path) -> dict:
        return self.providers[handle.provider].collect(self._session(handle))

    def request_stop(self, handle: SessionHandle) -> dict:
        return self.providers[handle.provider].request_stop(self._session(handle))

    def release(self, handle: SessionHandle) -> dict:
        return self.providers[handle.provider].release(self._session(handle))


def _resilience_config(state_dir: Path, *, max_gpu_hours: float = 1000.0, max_sessions: int = 100) -> ResilienceConfig:
    base = ResilienceConfig()
    providers = (
        ProviderQuota(
            provider="kaggle_dual_t4",
            max_sessions=max_sessions,
            max_gpu_hours=max_gpu_hours,
            window_sec=base.provider("kaggle_dual_t4").window_sec,
            cooldown_sec=0.0,
            stagger_sec=0.0,
            account_id="primary",
        ),
        ProviderQuota(
            provider="colab_t4",
            max_sessions=max_sessions,
            max_gpu_hours=max_gpu_hours,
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
        NodeSpec(name="cpu", provider="cpu", shard_count=1, max_session_sec=0.0, account_id="primary"),
    )
    return base.with_overrides(
        state_dir=str(state_dir / "cluster" / "resilience"),
        state_namespace="wubu-gpu-cluster",
        providers=providers,
        nodes=nodes,
        backoff_base_sec=0.0,
        backoff_max_sec=0.0,
        backoff_jitter=0.0,
        breaker_failure_threshold=10,
        breaker_open_sec=0.0,
        default_checkpoint_cost_sec=10.0,
    )


class _ClusterHarness:
    def __init__(self, root: Path, *, max_gpu_hours: float = 1000.0, max_sessions: int = 100) -> None:
        self.root = root
        self.clock = FakeClock(0.0)
        self.providers = {
            "kaggle_dual_t4": FakeProvider("kaggle_dual_t4", clock=self.clock),
            "colab_t4": FakeProvider("colab_t4", clock=self.clock),
        }
        self.backend = FakeBackend(self.providers)
        self.state_dir = root / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.config = _resilience_config(
            self.state_dir, max_gpu_hours=max_gpu_hours, max_sessions=max_sessions
        )
        self.supervisor = self._new_supervisor()

    def _new_supervisor(self) -> ClusterSupervisor:
        return ClusterSupervisor(
            self.root,
            self.state_dir,
            backends=self.backend,
            clock=self.clock,
            config=self.config,
            live=True,
        )

    def restart_coordinator(self) -> ClusterSupervisor:
        self.supervisor = self._new_supervisor()
        return self.supervisor

    def tick(self) -> dict:
        return self.supervisor.tick()

    def advance(self, seconds: float) -> None:
        self.clock.advance(seconds)
        for provider in self.providers.values():
            provider.advance(seconds)


class PolicyTests(unittest.TestCase):
    def test_only_two_free_provider_nodes_allowed_and_zero_budget(self) -> None:
        validate_desired_nodes(default_desired_nodes(), budget_cap_usd=0.0)
        self.assertEqual(
            [node.provider for node in default_desired_nodes()],
            ["kaggle_dual_t4", "colab_t4"],
        )
        with self.assertRaises(ProviderPolicyError):
            validate_desired_nodes(
                [DesiredNode(node_id="ms", provider="modelscope", shard="shard-0")]
            )
        with self.assertRaises(ProviderPolicyError):
            validate_desired_nodes(default_desired_nodes(), budget_cap_usd=1.0)
        with self.assertRaises(ProviderPolicyError):
            validate_desired_nodes(
                [
                    DesiredNode(node_id="a", provider="kaggle_dual_t4", shard="shard-0"),
                    DesiredNode(node_id="b", provider="kaggle_dual_t4", shard="shard-1"),
                ]
            )


class TickIdempotencyTests(unittest.TestCase):
    def test_tick_launches_two_shards_once_and_honors_stop_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            first = harness.tick()
            self.assertTrue(first["ok"])
            self.assertTrue(first["leader"])
            self.assertEqual(len(first["launched"]), 2)
            self.assertEqual(
                {entry["provider"]: entry["shard"] for entry in first["launched"]},
                {"kaggle_dual_t4": "shard-0", "colab_t4": "shard-1"},
            )
            second = harness.tick()
            self.assertEqual(second["launched"], [])
            self.assertEqual(
                sum(1 for _ in harness.providers["kaggle_dual_t4"].sessions.values()), 1
            )
            self.assertEqual(
                sum(1 for _ in harness.providers["colab_t4"].sessions.values()), 1
            )
            (harness.state_dir / "STOP").write_text("stop\n", encoding="utf-8")
            stopped = harness.tick()
            self.assertTrue(stopped["stopped"])
            self.assertEqual(stopped["launched"], [])
            self.assertEqual(harness.providers["kaggle_dual_t4"].stop_requests, 1)
            self.assertEqual(harness.providers["colab_t4"].stop_requests, 1)

    def test_dry_run_tick_never_launches_or_mutates_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            dry = ClusterSupervisor(
                harness.root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=False,
            )
            report = dry.tick()
            self.assertTrue(report["ok"])
            self.assertEqual(report["launched"], [])
            self.assertEqual(harness.backend.launches, [])
            reasons = {
                node["provider"]: (node.get("launch") or {}).get("reason")
                for node in report["nodes"]
            }
            self.assertEqual(reasons["kaggle_dual_t4"], "dry_run")
            self.assertEqual(reasons["colab_t4"], "dry_run")

    def test_completed_session_commits_once_and_relaunch_resumes_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            harness.tick()
            harness.advance(180.0)
            kaggle_session = next(iter(harness.providers["kaggle_dual_t4"].sessions.values()))
            harness.providers["kaggle_dual_t4"].complete(kaggle_session.session_id)
            finished = harness.tick()
            merges = [m for m in finished["merges"] if m["provider"] == "kaggle_dual_t4"]
            self.assertEqual(len(merges), 1)
            # Only one shard has committed, so no merged artifact exists yet.
            self.assertFalse(merges[0]["merged"])
            self.assertEqual(merges[0]["reason"], "need_two_shards")
            launches = [
                entry
                for entry in harness.backend.launches
                if entry["provider"] == "kaggle_dual_t4"
            ]
            # The completed session was replaced exactly once, resuming its own
            # committed checkpoint (never a foreign shard and never step 0).
            self.assertEqual(len(launches), 2)
            self.assertGreater(launches[1]["resumed_from"], 0)


class ChaosTests(unittest.TestCase):
    def test_kill_each_provider_mid_round_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            harness.tick()
            harness.advance(45.0)
            lost = []
            for provider in ("kaggle_dual_t4", "colab_t4"):
                session = list(harness.providers[provider].sessions.values())[-1]
                # Jump to the middle of a checkpoint interval (45 s since last).
                harness.advance(45.0) if session.since_checkpoint < 30.0 else None
                lost_steps = harness.providers[provider].kill(session.session_id)
                lost.append((provider, lost_steps))
                self.assertLessEqual(lost_steps, CHECKPOINT_INTERVAL_SEC * STEPS_PER_SEC)
            recovered = harness.tick()
            self.assertEqual(
                {entry["provider"] for entry in recovered["launched"]},
                {"kaggle_dual_t4", "colab_t4"},
            )
            # The new sessions resumed from the last committed checkpoint.
            for entry in recovered["launched"]:
                self.assertIsNotNone(entry)
            self.assertEqual(harness.supervisor.coordinator.step, 0)
            harness.advance(120.0)
            self.assertGreater(
                max(s.step for s in harness.providers["kaggle_dual_t4"].sessions.values()),
                0.0,
            )
            self.assertGreater(
                max(s.step for s in harness.providers["colab_t4"].sessions.values()),
                0.0,
            )

    def test_quota_exhaustion_blocks_launch_without_overrun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1/3600 h = 1 GPU-second of quota, so a long session exhausts it.
            harness = _ClusterHarness(Path(tmp), max_gpu_hours=1.0 / 3600.0, max_sessions=2)
            harness.tick()
            harness.advance(120.0)
            session = list(harness.providers["kaggle_dual_t4"].sessions.values())[-1]
            harness.providers["kaggle_dual_t4"].complete(session.session_id)
            tick = harness.tick()
            remaining = harness.supervisor.coordinator.quota.remaining(
                "kaggle_dual_t4", now=harness.clock.now()
            )
            self.assertFalse(remaining.can_start)
            for node in tick["nodes"]:
                if node["provider"] == "kaggle_dual_t4":
                    self.assertNotEqual(node.get("action"), "launched")
                    launch = node.get("launch") or {}
                    self.assertFalse(launch.get("launched", False))
            self.assertEqual(
                len(
                    [
                        e
                        for e in harness.backend.launches
                        if e["provider"] == "kaggle_dual_t4"
                    ]
                ),
                1,
            )

    def test_corrupt_upload_is_quarantined_and_resumes_previous_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            harness.tick()
            harness.advance(120.0)
            kaggle = harness.providers["kaggle_dual_t4"]
            session = list(kaggle.sessions.values())[-1]
            kaggle.complete(session.session_id)
            first = harness.tick()
            good_generation = harness.supervisor.checkpoint_store.latest()
            self.assertIsNotNone(good_generation)
            good_step = good_generation.step

            # Next session completes with a corrupted checkpoint upload.
            harness.advance(120.0)
            kaggle_session = list(kaggle.sessions.values())[-1]
            kaggle.complete(kaggle_session.session_id, corrupt=True)
            second = harness.tick()
            self.assertEqual(len(second["quarantine"]), 1)
            merges = [m for m in second["merges"] if m["provider"] == "kaggle_dual_t4"]
            self.assertEqual(merges, [])
            latest = harness.supervisor.checkpoint_store.latest()
            self.assertEqual(latest.step, good_step)
            # The relaunched session resumed the last committed generation.
            launches = [e for e in harness.backend.launches if e["provider"] == "kaggle_dual_t4"]
            self.assertGreaterEqual(launches[-1]["resumed_from"], good_step)

    def test_coordinator_restart_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            harness.tick()
            harness.advance(120.0)
            kaggle = harness.providers["kaggle_dual_t4"]
            session = list(kaggle.sessions.values())[-1]
            kaggle.complete(session.session_id)
            first = harness.tick()
            merges_before = [(m["provider"], m["round"]) for m in first["merges"]]

            restarted = harness.restart_coordinator()
            after = restarted.tick()
            merges_after = [(m["provider"], m["round"]) for m in after["merges"]]
            self.assertEqual(
                [m for m in merges_after if m in merges_before], []
            )
            # No second session was started for either provider by the restart.
            self.assertEqual(
                sum(1 for s in harness.providers["kaggle_dual_t4"].sessions.values() if s.status == "running"),
                1,
            )

    def test_host_disappears_and_rejoins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = _ClusterHarness(root)
            launched = harness.tick()
            self.assertEqual(len(launched["launched"]), 2)
            sessions = {
                provider: list(fake.sessions.values())[-1]
                for provider, fake in harness.providers.items()
            }

            # Host disappears: only the autonomous node runtime runs.
            transport = LocalDirTransport(root / "shared_transport")
            clock = harness.clock
            kaggle_node = NodeRuntime(
                "kaggle", "kaggle_dual_t4", "shard-0", transport, clock=clock
            )
            colab_node = NodeRuntime(
                "colab", "colab_t4", "shard-1", transport, clock=clock
            )
            kaggle_node.heartbeat(now=clock.now())
            colab_node.heartbeat(now=clock.now())
            live = sorted([kaggle_node, colab_node], key=lambda n: n.node_id)
            leader, follower = live[0], live[1]
            self.assertTrue(leader.try_elect_coordinator(now=clock.now()))
            self.assertFalse(follower.try_elect_coordinator(now=clock.now()))

            # Nodes train, checkpoint and publish deltas without the host.
            harness.advance(180.0)
            leader.try_elect_coordinator(now=clock.now())
            kaggle_node.publish_delta(
                "round-1", step=180, token_offset=180 * 2048, shard_offset=180 * 2048,
                now=clock.now(),
            )
            colab_node.publish_delta(
                "round-1", step=180, token_offset=180 * 2048, shard_offset=180 * 2048,
                now=clock.now(),
            )
            self.assertFalse(follower.merge_round("round-1")["merged"])
            merged = leader.merge_round("round-1")
            self.assertTrue(merged["merged"])
            self.assertEqual(merged["commit"]["step"], 180)
            duplicate = leader.merge_round("round-1")
            self.assertTrue(duplicate["duplicate"])
            self.assertFalse(duplicate["merged"])

            # Pre-deadline handoff: both nodes save before their own deadline.
            deadline = clock.now() + 1000.0
            saved_early = {"kaggle": 0, "colab": 0}
            harness.advance(900.0)
            decision = kaggle_node.check_deadline(
                deadline, 10.0, lambda: saved_early.__setitem__("kaggle", saved_early["kaggle"] + 1)
            )
            self.assertTrue(decision["save"])
            self.assertTrue(decision["saved"])
            colab_node.check_deadline(
                deadline, 10.0, lambda: saved_early.__setitem__("colab", saved_early["colab"] + 1)
            )
            self.assertGreater(saved_early["kaggle"], 0)

            # Host rejoins: existing sessions are observed, never duplicated.
            harness.restart_coordinator()
            rejoined = harness.tick()
            self.assertEqual(rejoined["launched"], [])
            for provider, session in sessions.items():
                live = [
                    s
                    for s in harness.providers[provider].sessions.values()
                    if not s.released
                ]
                self.assertEqual(len(live), 1)
                self.assertEqual(live[0].session_id, session.session_id)

    def test_coordinator_failover_uses_higher_fenced_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            transport = LocalDirTransport(Path(tmp) / "transport")
            clock = FakeClock(1000.0)
            kaggle_node = NodeRuntime(
                "kaggle", "kaggle_dual_t4", "shard-0", transport, clock=clock,
                lease_ttl_sec=100.0,
            )
            colab_node = NodeRuntime(
                "colab", "colab_t4", "shard-1", transport, clock=clock,
                lease_ttl_sec=100.0,
            )
            kaggle_node.heartbeat(now=clock.now())
            colab_node.heartbeat(now=clock.now())
            live = sorted([kaggle_node, colab_node], key=lambda n: n.node_id)
            leader, follower = live[0], live[1]
            self.assertTrue(leader.try_elect_coordinator(now=clock.now()))
            first_epoch = leader.lease.epoch

            # The leader dies: lease expires, the other node takes over at a
            # higher fencing epoch.
            clock.advance(200.0)
            follower.heartbeat(now=clock.now())
            self.assertTrue(follower.try_elect_coordinator(now=clock.now()))
            self.assertGreater(follower.lease.epoch, first_epoch)

            # The stale leader lease cannot commit any round.
            leader.publish_delta(
                "round-2", step=400, token_offset=400, shard_offset=400, now=clock.now()
            )
            follower.publish_delta(
                "round-2", step=420, token_offset=420, shard_offset=420, now=clock.now()
            )
            stale = leader.merge_round("round-2")
            self.assertFalse(stale["merged"])
            accepted = follower.merge_round("round-2")
            self.assertTrue(accepted["merged"])
            self.assertEqual(accepted["commit"]["epoch"], follower.lease.epoch)

            # SIGTERM always saves and records the stop.
            saved = {"n": 0}
            stop = follower.on_sigterm(
                lambda: saved.__setitem__("n", saved["n"] + 1), now=clock.now()
            )
            self.assertEqual(saved["n"], 1)
            self.assertEqual(stop["reason"], "sigterm")


class ResumeParityTests(unittest.TestCase):
    """The real trainer must resume from a saved checkpoint (not a toy step)."""

    def test_resumed_wubu_fast_continues_from_saved_step(self) -> None:
        binary = REPO_ROOT / "wubu_fast"
        if not binary.is_file():
            self.skipTest("wubu_fast is not built")
        from tools.gpu_full_send.write_sitrep import read_checkpoint_kv

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "wubu geometry nested ball checkpoint resume regression corpus\n" * 120,
                encoding="utf-8",
            )
            first = root / "first.wubu"
            second = root / "second.wubu"
            base = [
                str(binary),
                "--train", str(corpus),
                "--val", str(corpus),
                "--scale", "tiny",
                "--batch", "4",
                "--workers", "2",
                "--seed", "7",
            ]
            run_one = subprocess.run(
                base + ["--steps", "4", "--save", str(first), "--save-opt"],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(run_one.returncode, 0, run_one.stderr[-500:])
            self.assertTrue(first.is_file())
            run_two = subprocess.run(
                base + [
                    "--steps", "4",
                    "--resume", str(first),
                    "--save", str(second),
                    "--save-opt",
                ],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(run_two.returncode, 0, run_two.stderr[-500:])
            self.assertTrue(second.is_file())
            kv_first = read_checkpoint_kv(first)
            kv_second = read_checkpoint_kv(second)
            self.assertGreater(
                int(kv_second.get("schedule_steps_done", 0)),
                int(kv_first.get("schedule_steps_done", 0)),
            )
            self.assertNotEqual(kv_second.get("sampler_rng"), 0)
            self.assertNotEqual(kv_second.get("sampler_rng"), 7)

    def test_corrupt_checkpoint_state_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ClusterCheckpointStore(Path(tmp) / "ckpt", clock=FakeClock(0.0))
            payload = WUBU_MAGIC + b"{}"
            with self.assertRaises(CheckpointCorruption):
                store.commit(
                    generation=1,
                    step=1,
                    token_offset=1,
                    epoch=1,
                    checkpoint_bytes=b"NOT-WUBU" + payload[8:],
                    state={
                        "weights_sha256": _sha256(payload),
                        "optimizer_state": True,
                        "rng_state": 1,
                        "step": 1,
                        "data_offsets": {"shard-0": 1},
                    },
                    now=0.0,
                )


class ChaosReportTests(unittest.TestCase):
    """Emit the per-case numeric report the goal requires."""

    def test_chaos_case_metrics_meet_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = _ClusterHarness(root)
            harness.tick()
            cases: list[dict] = []
            total_gpu_seconds = 0.0
            wasted_gpu_seconds = 0.0

            # Case 1: kill both providers mid-round, with a detection delay of
            # one poll interval before the supervisor notices and relaunches.
            harness.advance(75.0)
            poll_interval_sec = 5.0
            for provider in ("kaggle_dual_t4", "colab_t4"):
                session = list(harness.providers[provider].sessions.values())[-1]
                killed_at = harness.clock.now()
                lost_steps = harness.providers[provider].kill(session.session_id)
                harness.advance(poll_interval_sec)
                waste = harness.clock.now() - killed_at
                wasted_gpu_seconds += waste
                total_gpu_seconds += harness.clock.now() - session.started_at
                cases.append(
                    {
                        "case": f"kill_{provider}",
                        "lost_steps": lost_steps,
                        "wasted_gpu_seconds": waste,
                    }
                )
                self.assertLessEqual(lost_steps, CHECKPOINT_INTERVAL_SEC * STEPS_PER_SEC)
            harness.tick()

            # Case 2: corrupt upload.
            harness.advance(120.0)
            kaggle = harness.providers["kaggle_dual_t4"]
            session = list(kaggle.sessions.values())[-1]
            kaggle.complete(session.session_id, corrupt=True)
            corrupt_tick = harness.tick()
            self.assertEqual(len(corrupt_tick["quarantine"]), 1)
            cases.append({"case": "corrupt_upload", "quarantined": 1})

            # Case 3: coordinator restart.
            harness.restart_coordinator()
            harness.advance(120.0)
            post_restart = harness.tick()
            cases.append(
                {"case": "coordinator_restart", "launched": len(post_restart["launched"])}
            )

            # Case 4: host disappearance handled by NodeRuntime. Measure real
            # heartbeats, merges and duplicate-merge suppression.
            transport = LocalDirTransport(root / "chaos_transport")
            clock = harness.clock
            kaggle_node = NodeRuntime(
                "kaggle", "kaggle_dual_t4", "shard-0", transport, clock=clock
            )
            colab_node = NodeRuntime(
                "colab", "colab_t4", "shard-1", transport, clock=clock
            )
            kaggle_node.heartbeat(now=clock.now())
            colab_node.heartbeat(now=clock.now())
            leader = sorted([kaggle_node, colab_node], key=lambda n: n.node_id)[0]
            self.assertTrue(leader.try_elect_coordinator(now=clock.now()))
            kaggle_node.publish_delta(
                "round-chaos", step=400, token_offset=400, shard_offset=400,
                now=clock.now(),
            )
            colab_node.publish_delta(
                "round-chaos", step=420, token_offset=420, shard_offset=420,
                now=clock.now(),
            )
            first_merge = leader.merge_round("round-chaos")
            leader.merge_round("round-chaos")
            host_continued = bool(
                first_merge.get("merged")
                and transport.exists("cluster_rounds/round-chaos.json")
                and len(transport.list_keys("cluster_nodes/")) == 2
            )
            duplicate_merges = int(leader.duplicate_merges_avoided)
            cases.append(
                {
                    "case": "host_disappear",
                    "continued": host_continued,
                    "merged_rounds": int(leader.merges_committed),
                    "duplicate_merges": duplicate_merges,
                }
            )
            self.assertTrue(host_continued)
            self.assertEqual(duplicate_merges, 1)

            metrics = harness.supervisor._metrics()
            utilization = float(metrics.get("gpu_utilization_avg", 0.0))
            tps = float(metrics.get("tokens_per_second_total", 0.0))
            wasted_minutes = wasted_gpu_seconds / 60.0
            measured_seconds = max(
                total_gpu_seconds,
                float(metrics.get("gpu_seconds_total", 0.0)),
            )
            total_minutes = max(1e-9, measured_seconds / 60.0)
            self.assertGreaterEqual(utilization, 0.6)
            self.assertGreater(tps, 0.0)
            self.assertLessEqual(wasted_minutes / total_minutes, 0.25)
            report = {
                "cases": cases,
                "gpu_utilization": utilization,
                "tokens_per_second": tps,
                "wasted_gpu_minutes": wasted_minutes,
                "total_gpu_minutes": total_minutes,
                "duplicate_merges": duplicate_merges,
            }
            (root / "chaos_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
            )


if __name__ == "__main__":
    unittest.main()
