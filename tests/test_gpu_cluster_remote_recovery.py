"""Regression tests for the first live GPU cluster run's failure modes.

Covers: remote logs + failure reason saved before cleanup and written to
outcomes.jsonl, host-sleep probe errors re-adopting the existing session,
seeding an empty checkpoint store, and holding relaunches after three
consecutive failures.
"""

from __future__ import annotations

import hashlib
import json
import os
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
from tools.gpu_cluster.supervisor import (
    ClusterSupervisor,
    DesiredNode,
    FullSendSessionBackend,
    SessionHandle,
)
from tools.gpu_full_send import us_gpu_executor as us_mod
from tools.gpu_resilience import FakeClock, ResilienceConfig
from tools.gpu_resilience.config import NodeSpec, ProviderQuota

WUBU_MAGIC = b"WUBUWUBU"


def _ckpt(step: int, tokens: int, shard: str) -> bytes:
    body = json.dumps(
        {"step": int(step), "tokens": int(tokens), "shard": shard},
        sort_keys=True,
    ).encode("utf-8")
    return WUBU_MAGIC + body


def _summary(path, **_kwargs):
    payload = json.loads(Path(path).read_bytes()[len(WUBU_MAGIC) :].decode("utf-8"))
    return {
        "healthy": True,
        "checksum_ok": True,
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens", 0)),
        "n_tensors": 1,
        "total_elems": 1,
        "tensors": [{"name": "w", "n_elems": 1}],
        "geometry": dict(supervisor_mod.SCALE_PRESETS["base"]),
    }


def _config(state_dir: Path, *, max_sessions: int = 100) -> ResilienceConfig:
    base = ResilienceConfig()
    providers = (
        ProviderQuota(
            provider="kaggle_dual_t4",
            max_sessions=max_sessions,
            max_gpu_hours=1000.0,
            window_sec=base.provider("kaggle_dual_t4").window_sec,
            cooldown_sec=0.0,
            stagger_sec=0.0,
            account_id="primary",
        ),
        ProviderQuota(
            provider="colab_t4",
            max_sessions=max_sessions,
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
        self.calls: list[tuple[str, str]] = []
        self.session_state = ["failed", "running"]
        self.probe_error: Exception | None = None
        self.logs = [{"name": "bootstrap.log", "text": "remote err: boom\n"}]
        self.bootstrap = {"returncode": 1, "failure_reason": "bootstrap_exit_1"}
        self.launches = 0
        self.released = 0
        self.available_now = True
        self.launch_error: Exception | None = None
        self.collect_result = {
            "checkpoint_bytes": None,
            "sitrep": {},
            "bootstrap_result": self.bootstrap,
            "logs": self.logs,
        }

    def available(self, provider: str) -> tuple[bool, str]:
        return (self.available_now, "ready" if self.available_now else "unavailable")

    def launch(self, node, *, run_id, attempt, attempt_token, deadline_epoch,
               resume_bytes, now):
        self.launches += 1
        self.calls.append(("launch", node.provider))
        if self.launch_error is not None:
            raise self.launch_error
        return SessionHandle(
            provider=node.provider,
            node_id=node.node_id,
            shard=node.shard,
            session_id=f"{node.provider}-{self.launches}",
            attempt=attempt,
            attempt_token=attempt_token,
            started_at=now,
            deadline_epoch=deadline_epoch,
            status="running",
            last_heartbeat=now,
            descriptor={"provider": node.provider},
        )

    def status(self, handle: SessionHandle) -> str:
        if self.probe_error is not None:
            exc = self.probe_error
            self.probe_error = None
            raise exc
        if len(self.session_state) > 1:
            return self.session_state.pop(0)
        return self.session_state[0]

    def collect(self, handle: SessionHandle, dest_dir: Path) -> dict:
        self.calls.append(("collect", handle.provider))
        return dict(self.collect_result)

    def request_stop(self, handle: SessionHandle) -> dict:
        return {"stop_requested": True}

    def release(self, handle: SessionHandle) -> dict:
        self.calls.append(("release", handle.provider))
        self.released += 1
        return {"ok": True}


def _single_node() -> tuple[DesiredNode]:
    return (
        DesiredNode(node_id="kaggle", provider="kaggle_dual_t4", shard="shard-0"),
    )


class RemoteRecoveryTests(unittest.TestCase):
    def test_kaggle_worker_status_enum_is_normalized(self) -> None:
        class FakeCLI:
            def __init__(self, line: str) -> None:
                self.line = line

            def run(self, args, timeout=60.0):
                return us_mod.CLIRunResult(list(args), 0, self.line + "\n", "")

        session = us_mod.KaggleSession(
            provider_key="kaggle_dual_t4",
            username="tester",
            slug="slug",
            kernel_ref="tester/slug",
            dataset_ref="tester/slug-data",
        )
        for raw, expected in (
            ("KernelWorkerStatus.QUEUED", "queued"),
            ("KernelWorkerStatus.RUNNING", "running"),
            ("KernelWorkerStatus.COMPLETE", "complete"),
            ("KernelWorkerStatus.ERROR", "error"),
        ):
            backend = us_mod.KaggleBackend(
                cli=FakeCLI(f'tester/slug has status "{raw}"')
            )
            self.assertEqual(backend.status(session), expected)

    def test_kaggle_worker_status_maps_to_supervisor_running(self) -> None:
        class FakeKaggle:
            def status(self, session) -> str:
                return "kernelworkerstatus.running"

        with tempfile.TemporaryDirectory() as tmp:
            backend = FullSendSessionBackend(
                Path(tmp), kaggle=FakeKaggle(), colab=object()
            )
            handle = SessionHandle(
                provider="kaggle_dual_t4",
                node_id="kaggle",
                shard="shard-0",
                session_id="tester/slug",
                attempt=1,
                attempt_token="tok",
                started_at=0.0,
                deadline_epoch=1000.0,
                step=0,
                descriptor={
                    "provider_key": "kaggle_dual_t4",
                    "username": "tester",
                    "slug": "slug",
                    "kernel_ref": "tester/slug",
                    "dataset_ref": "tester/slug-data",
                },
            )
            self.assertEqual(backend.status(handle), "running")

    def test_logs_and_failure_reason_saved_before_release(self) -> None:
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
                desired=_single_node(),
                live=True,
                seed_ckpt=None,
            )
            # First tick launches, second observes the failed session.
            supervisor.tick()
            report = supervisor.tick()
            self.assertEqual(report["nodes"][0]["action"], "recovered")
            self.assertLess(
                backend.calls.index(("collect", "kaggle_dual_t4")),
                backend.calls.index(("release", "kaggle_dual_t4")),
            )
            exported = json.loads(
                (state_dir / "cluster" / "outcomes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[-1]
            )
            self.assertEqual(exported["failure_reason"], "bootstrap_exit_1")
            self.assertIn("log_path", exported)
            log_body = Path(exported["log_path"]).read_text(encoding="utf-8")
            self.assertIn("remote err: boom", log_body)

    def test_probe_error_re_adopts_session_instead_of_missing_abort(self) -> None:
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
                desired=_single_node(),
                live=True,
            )
            supervisor.tick()
            # Simulate host sleep: the provider probe raises, then recovers.
            backend.probe_error = ConnectionError("proxy unreachable during sleep")
            held = supervisor.tick()
            node = held["nodes"][0]
            self.assertEqual(node["action"], "noop")
            self.assertEqual(node["status"], "probe_error")
            self.assertEqual(backend.released, 0)
            self.assertTrue(
                (state_dir / "cluster" / "nodes" / "kaggle_dual_t4.json").is_file()
            )

            # After wake-up the same handle is re-adopted and still running.
            backend.session_state = ["running"]
            rejoined = supervisor.tick()
            node = rejoined["nodes"][0]
            self.assertEqual(node["action"], "noop")
            self.assertEqual(node["status"], "running")
            self.assertEqual(backend.released, 0)
            self.assertEqual(backend.launches, 1)

    def test_seed_checkpoint_committed_when_store_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            seed_bytes = _ckpt(17, 1700, "seed")
            seed = root / "seed.wubu"
            seed.write_bytes(seed_bytes)
            backend = FakeBackend()
            backend.available_now = False
            with mock.patch.object(
                supervisor_mod.ckpt_mod,
                "summarize_checkpoint",
                side_effect=_summary,
            ):
                supervisor = ClusterSupervisor(
                    root,
                    state_dir,
                    backends=backend,
                    clock=FakeClock(0.0),
                    config=_config(state_dir),
                    desired=_single_node(),
                    live=True,
                    seed_ckpt=seed,
                )
                report = supervisor.tick()
            self.assertTrue(report["ok"])
            latest = supervisor.checkpoint_store.latest()
            self.assertIsNotNone(latest)
            self.assertEqual(latest.step, 17)
            self.assertEqual(
                supervisor.checkpoint_store.latest_weights_bytes(shard="shard-0"),
                seed_bytes,
            )

    def test_kaggle_collect_survives_malformed_artifacts(self) -> None:
        class FakeKaggle:
            def download(self, session, dest_dir) -> None:
                root = Path(dest_dir)
                (root / us_mod.KAGGLE_RESULT_NAME).write_text(
                    '{"returncode": 1, "failure', encoding="utf-8"
                )
                (root / us_mod.KAGGLE_SITREP_NAME).write_text(
                    '{"step": 4,', encoding="utf-8"
                )
                (root / "bootstrap.log").write_text(
                    "remote trace: compile failed\n", encoding="utf-8"
                )

        with tempfile.TemporaryDirectory() as tmp:
            backend = FullSendSessionBackend(
                Path(tmp), kaggle=FakeKaggle(), colab=object()
            )
            handle = SessionHandle(
                provider=us_mod.KAGGLE_PROVIDER_KEY,
                node_id="kaggle",
                shard="shard-0",
                session_id="tester/slug",
                attempt=1,
                attempt_token="tok",
                started_at=0.0,
                deadline_epoch=1000.0,
                step=0,
                descriptor={
                    "provider_key": us_mod.KAGGLE_PROVIDER_KEY,
                    "username": "tester",
                    "slug": "slug",
                    "kernel_ref": "tester/slug",
                    "dataset_ref": "tester/slug-data",
                },
            )
            dest = Path(tmp) / "download"
            payload = backend.collect(handle, dest)
            self.assertEqual(payload["bootstrap_result"], {})
            self.assertEqual(payload["sitrep"], {})
            names = [entry["name"] for entry in payload["logs"]]
            self.assertIn("bootstrap.log", names)
            text = {entry["name"]: entry["text"] for entry in payload["logs"]}
            self.assertIn("compile failed", text["bootstrap.log"])

    def test_remote_bootstrap_failure_trap_overwrites_stale_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            result_path = log_dir / "bootstrap_result.json"
            result_path.write_text("", encoding="utf-8")
            bin_dir = root / "bin"
            bin_dir.mkdir()
            stub_make = bin_dir / "make"
            stub_make.write_text(
                "#!/usr/bin/env bash\necho 'stub make: compile failure' >&2\nexit 1\n",
                encoding="utf-8",
            )
            stub_make.chmod(0o755)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{bin_dir}:{env.get('PATH', '')}",
                    "WUBU_BUNDLE_ROOT": str(root),
                    "WUBU_LOG_DIR": str(log_dir),
                    "WUBU_GPU_BACKEND": "cpu",
                }
            )
            script = REPO_ROOT / "tools" / "gpu_full_send" / "remote_bootstrap.sh"
            proc = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--no-sanity",
                    "--save",
                    str(root / "ckpt.wubu"),
                ],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(proc.returncode, 0)
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["returncode"], proc.returncode)
            self.assertEqual(
                payload["failure_reason"], f"bootstrap_exit_{proc.returncode}"
            )

    def test_no_checkpoint_failures_increment_and_hold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            clock = FakeClock(0.0)
            backend = FakeBackend()
            backend.session_state = ["complete"]
            backend.collect_result = {
                "checkpoint_bytes": None,
                "sitrep": {},
                "bootstrap_result": {"returncode": 0},
                "logs": backend.logs,
            }
            supervisor = ClusterSupervisor(
                root,
                state_dir,
                backends=backend,
                clock=clock,
                config=_config(state_dir),
                desired=_single_node(),
                live=True,
            )
            for _ in range(3):
                supervisor.tick()
                supervisor.tick()
                clock.advance(5.0)
            self.assertTrue((state_dir / "cluster" / "HOLD").is_file())
            launches_before = backend.launches
            held = supervisor.tick()
            launch = held["nodes"][0]["launch"]
            self.assertFalse(launch["launched"])
            self.assertEqual(launch["reason"], "hold_after_failures")
            self.assertEqual(backend.launches, launches_before)

    def test_capacity_errors_wait_without_failure_and_return_to_gpu(self) -> None:
        cases = (
            (
                "kaggle_dual_t4",
                "kaggle",
                RuntimeError(
                    "RemoteRunError: kaggle kernels push failed: Kernel push "
                    "error: Maximum batch GPU session count of 2 reached."
                ),
            ),
            (
                "colab_t4",
                "colab",
                RuntimeError(
                    'ExecutorError: colab helper failed (2): {"ok": false, '
                    '"error": "TooManyAssignmentsError: Failed to issue request '
                    'POST https://colab.research.google.com/tun/m/assign: '
                    'Precondition Failed"}'
                ),
            ),
        )
        for provider, node_id, error in cases:
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                state_dir = root / "state"
                state_dir.mkdir()
                clock = FakeClock(0.0)
                backend = FakeBackend()
                backend.launch_error = error
                node = DesiredNode(
                    node_id=node_id, provider=provider, shard="shard-0"
                )
                supervisor = ClusterSupervisor(
                    root,
                    state_dir,
                    backends=backend,
                    clock=clock,
                    config=_config(state_dir, max_sessions=1),
                    desired=(node,),
                    live=True,
                )
                first = supervisor.tick()
                launch = first["nodes"][0]["launch"]
                self.assertEqual(launch["reason"], "capacity_wait")
                self.assertEqual(launch["delay_sec"], 30.0)
                self.assertFalse((state_dir / "cluster" / "HOLD").is_file())
                self.assertEqual(backend.launches, 1)
                entry = supervisor.coordinator.quota.entries[provider]
                self.assertEqual(entry.sessions_used, 0)
                self.assertIsNone(entry.active_started_at)
                self.assertTrue(
                    supervisor.coordinator.quota.can_start(provider, now=0.0)
                )
                self.assertEqual(
                    supervisor.coordinator.relaunch.attempts[provider], 0
                )
                self.assertEqual(
                    supervisor.coordinator.relaunch.breaker(provider).state(),
                    "closed",
                )
                self.assertEqual(
                    supervisor.coordinator.relaunch.breaker(provider).failures, 0
                )
                self.assertEqual(
                    self._last_outcome(state_dir)["outcome"], "capacity_wait"
                )
                record = self._last_outcome(state_dir)
                self.assertTrue(record["temporary"])
                self.assertFalse(record["held"])
                self.assertEqual(record["consecutive_failures"], 0)

                # Capacity still blocked inside the delay: no new launch attempt
                # and a stale CPU fallback flag is not cleared by the wait.
                supervisor.coordinator.relaunch.on_cpu_fallback = True
                clock.advance(10.0)
                still = supervisor.tick()
                self.assertEqual(
                    still["nodes"][0]["launch"]["reason"], "capacity_wait"
                )
                self.assertEqual(backend.launches, 1)
                self.assertTrue(supervisor.coordinator.relaunch.on_cpu_fallback)

                # Capacity frees up: the real GPU launch clears the fallback.
                backend.launch_error = None
                clock.advance(25.0)
                recovered = supervisor.tick()
                launch = recovered["nodes"][0]["launch"]
                self.assertTrue(launch["launched"])
                self.assertEqual(backend.launches, 2)
                self.assertFalse(supervisor.coordinator.relaunch.on_cpu_fallback)
                self.assertFalse((state_dir / "cluster" / "HOLD").is_file())
                self.assertEqual(entry.sessions_used, 1)

    def test_permanent_launch_errors_still_count_and_hold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            clock = FakeClock(0.0)
            backend = FakeBackend()
            backend.launch_error = RuntimeError("AuthError: invalid kaggle token")
            supervisor = ClusterSupervisor(
                root,
                state_dir,
                backends=backend,
                clock=clock,
                config=_config(state_dir),
                desired=_single_node(),
                live=True,
            )
            for _ in range(3):
                report = supervisor.tick()
                self.assertEqual(
                    report["nodes"][0]["launch"]["reason"], "launch_failed"
                )
                clock.advance(5.0)
            self.assertTrue((state_dir / "cluster" / "HOLD").is_file())
            self.assertEqual(
                supervisor._training_state["consecutive_failures"], 3
            )
            self.assertEqual(
                supervisor.coordinator.relaunch.attempts["kaggle_dual_t4"], 3
            )

    @staticmethod
    def _last_outcome(state_dir: Path) -> dict:
        lines = (
            (state_dir / "cluster" / "outcomes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        return json.loads(lines[-1])

    def test_three_consecutive_failures_hold_relaunches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            clock = FakeClock(0.0)
            backend = FakeBackend()
            backend.session_state = ["failed"]
            supervisor = ClusterSupervisor(
                root,
                state_dir,
                backends=backend,
                clock=clock,
                config=_config(state_dir),
                desired=_single_node(),
                live=True,
            )
            # Each cycle: launch then observe failure.
            for cycle in range(3):
                supervisor.tick()
                supervisor.tick()
                clock.advance(5.0)
            self.assertTrue((state_dir / "cluster" / "HOLD").is_file())
            launches_before = backend.launches
            held = supervisor.tick()
            launch = held["nodes"][0]["launch"]
            self.assertFalse(launch["launched"])
            self.assertEqual(launch["reason"], "hold_after_failures")
            self.assertEqual(backend.launches, launches_before)


if __name__ == "__main__":
    unittest.main()
