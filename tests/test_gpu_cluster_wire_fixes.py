"""Regression tests for the GPU cluster supervisor wiring defects.

Each test targets one failure mode reported by the reviewer:

* remote autonomy env (`WUBU_CLUSTER_*`) never reached the providers;
* STOP was a no-op for Kaggle and used the wrong path on Colab;
* Colab sitrep was written to ``run/sitrep.json`` but collected from
  ``checkpoints/sitrep.json``;
* the integrity check failed open on an empty ``weights_sha256``;
* the sitrep recorded the initial seed as the RNG state;
* "merge" was a ledger write and cross-shard resume could load the wrong
  shard's checkpoint;
* the node runtime never invoked the pre-deadline save callback.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_cluster import node_runtime as node_runtime_mod
from tools.gpu_cluster import supervisor as supervisor_mod
from tools.gpu_cluster.supervisor import (
    CheckpointCorruption,
    ClusterCheckpointStore,
    ClusterSupervisor,
    DesiredNode,
    FullSendSessionBackend,
    SessionHandle,
    validate_checkpoint_state,
)
from tools.gpu_cluster.transport import LocalDirTransport
from tools.gpu_full_send import us_gpu_executor as us_mod
from tools.gpu_resilience import FakeClock

WUBU_MAGIC = b"WUBUWUBU"


def _checkpoint(step: int, tokens: int, shard: str) -> bytes:
    body = json.dumps(
        {"step": int(step), "tokens": int(tokens), "shard": shard, "rng_state": 99},
        sort_keys=True,
    ).encode("utf-8")
    return WUBU_MAGIC + body


def _fixture_summarize(path, **_kwargs):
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
        "geometry": dict(supervisor_mod.SCALE_PRESETS["base"]),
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


class FakeKaggle:
    """Records the env handed to the Kaggle kernel and supports stop/release."""

    def __init__(self) -> None:
        self.last_start: dict = {}
        self.released = 0
        self._counter = 0

    def allocate(self, provider: str, *, run_id: str = ""):
        self._counter += 1
        return us_mod.KaggleSession(
            provider_key=provider,
            username="tester",
            slug=f"slug-{self._counter}",
            kernel_ref=f"tester/slug-{self._counter}",
            dataset_ref=f"tester/dataset-{self._counter}",
        )

    def upload(self, session, *, bundle_bytes: bytes, resume_bytes: bytes | None) -> None:
        return None

    def start(self, session, *, bootstrap_argv, resume_remote, save_remote,
              run_timeout_sec, env=None) -> dict:
        self.last_start = {
            "session": session,
            "argv": list(bootstrap_argv),
            "env": dict(env or {}),
        }
        return {"started": True}

    def status(self, session) -> str:
        return "running"

    def download(self, session, dest_dir: Path) -> None:
        return None

    def release(self, session) -> dict:
        self.released += 1
        return {"ok": True, "kernel_deleted": True, "dataset_deleted": True}

    def available(self) -> tuple[bool, str]:
        return True, "ready"


class FakeColab:
    """In-memory Colab filesystem keyed by the proxy path."""

    def __init__(self) -> None:
        self.code: list[str] = []
        self.files: dict[str, bytes] = {}
        self.released = 0
        self._counter = 0

    def allocate(self, provider: str, *, run_id: str = ""):
        self._counter += 1
        return us_mod.ColabSession(
            provider_key=provider,
            account="primary",
            endpoint=f"https://colab.example/{self._counter}",
            proxy_url="https://colab.example",
            proxy_token="anon",
            remote=us_mod.COLAB_REMOTE,
        )

    def available(self) -> tuple[bool, str]:
        return True, "ready"

    def run_script(self, session, code: str, *, timeout: float = 120.0) -> dict:
        self.code.append(code)
        return {"started": True, "pid": 1}

    def put(self, session, remote_name: str, data: bytes) -> None:
        self.files[remote_name] = bytes(data)

    def read(self, session, remote_name: str) -> bytes:
        if remote_name not in self.files:
            raise FileNotFoundError(remote_name)
        return self.files[remote_name]

    def release(self, session) -> dict:
        self.released += 1
        return {"ok": True}


def _nodes() -> tuple[DesiredNode, DesiredNode]:
    return (
        DesiredNode(node_id="kaggle", provider="kaggle_dual_t4", shard="shard-0"),
        DesiredNode(node_id="colab", provider="colab_t4", shard="shard-1"),
    )


def _backend(tmp: Path, **kwargs) -> tuple[FullSendSessionBackend, FakeKaggle, FakeColab]:
    bundle = tmp / "bundle.tar.gz"
    bundle.write_bytes(b"bundle")
    kaggle = FakeKaggle()
    colab = FakeColab()
    backend = FullSendSessionBackend(
        tmp,
        kaggle=kaggle,
        colab=colab,
        bundle_path=bundle,
        **kwargs,
    )
    return backend, kaggle, colab


class AutonomyWiringTests(unittest.TestCase):
    def test_launch_passes_required_cluster_env_to_both_providers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend, kaggle, colab = _backend(Path(tmp))
            kaggle_node, colab_node = _nodes()
            with mock.patch.dict(
                os.environ, {"WUBU_CLUSTER_TRANSPORT": "hf:tester/wubu-cluster"}
            ):
                backend.launch(
                    kaggle_node,
                    run_id="run",
                    attempt=1,
                    attempt_token="tok",
                    deadline_epoch=10_000.0,
                    resume_bytes=None,
                    now=100.0,
                )
                backend.launch(
                    colab_node,
                    run_id="run",
                    attempt=1,
                    attempt_token="tok",
                    deadline_epoch=10_000.0,
                    resume_bytes=None,
                    now=100.0,
                )

            env = kaggle.last_start["env"]
            self.assertEqual(env.get("WUBU_CLUSTER_TRANSPORT"), "hf:tester/wubu-cluster")
            self.assertEqual(env.get("WUBU_CLUSTER_NODE_ID"), "kaggle")
            self.assertEqual(env.get("WUBU_CLUSTER_SHARD"), "shard-0")
            self.assertEqual(
                env.get("WUBU_SHARED_CHECKPOINT_DIR"), "/kaggle/working/checkpoints"
            )
            self.assertEqual(env.get("WUBU_STOP_FILE"), "/kaggle/working/run/STOP")
            self.assertEqual(env.get("WUBU_PROVIDER_KEY"), "kaggle_dual_t4")

            colab_code = "\n".join(colab.code)
            self.assertIn("env['WUBU_CLUSTER_TRANSPORT']='hf:tester/wubu-cluster'", colab_code)
            self.assertIn("env['WUBU_CLUSTER_NODE_ID']='colab'", colab_code)
            self.assertIn("env['WUBU_CLUSTER_SHARD']='shard-1'", colab_code)
            self.assertIn(
                "env['WUBU_SHARED_CHECKPOINT_DIR']='/content/wubu-full-send/checkpoints'",
                colab_code,
            )
            self.assertIn(
                "env['WUBU_STOP_FILE']='/content/wubu-full-send/STOP'", colab_code
            )

    def test_provider_start_code_renders_extra_env(self) -> None:
        kaggle_source = us_mod._kaggle_kernel_source(
            argv=["bash", "remote_bootstrap.sh"],
            resume_path="",
            save_path="/kaggle/working/checkpoints/wubu_remote.wubu",
            env={"WUBU_STOP_FILE": "/kaggle/working/run/STOP"},
        )
        compile(kaggle_source, "kaggle_start.py", "exec")
        self.assertIn(
            "env['WUBU_STOP_FILE'] = '/kaggle/working/run/STOP'", kaggle_source
        )
        colab_code = us_mod._colab_start_code(
            remote="/content/wubu-full-send",
            argv=["bash", "remote_bootstrap.sh"],
            save_path="/content/wubu-full-send/checkpoints/wubu_remote.wubu",
            resume_path="",
            env={"WUBU_STOP_FILE": "/content/wubu-full-send/STOP"},
        )
        compile(colab_code, "colab_start.py", "exec")
        self.assertIn(
            "env['WUBU_STOP_FILE']='/content/wubu-full-send/STOP'", colab_code
        )

    def test_run_forever_passes_save_callback_and_hands_off_before_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock(1000.0)
            runtime = node_runtime_mod.NodeRuntime(
                "kaggle",
                "kaggle_dual_t4",
                "shard-0",
                LocalDirTransport(Path(tmp) / "transport"),
                clock=clock,
                safety_margin_sec=100.0,
                min_work_window_sec=0.0,
            )
            saved: list[dict] = []
            rc = node_runtime_mod.run_forever(
                runtime,
                interval_sec=1.0,
                deadline_epoch=1100.0,
                max_iterations=1,
                sleep=lambda _sec: None,
                save=lambda: saved.append({"at": clock.now()}),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(saved), 1)
            self.assertLess(saved[0]["at"], 1100.0)

    def test_trainer_save_callback_signals_the_live_training_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "train.pid"
            proc = subprocess.Popen(["sleep", "30"])
            try:
                pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
                callback = node_runtime_mod.make_trainer_save_callback(pid_file)
                result = callback()
                self.assertTrue(result["saved"])
                self.assertEqual(result["pid"], proc.pid)
                deadline = time.time() + 5.0
                while time.time() < deadline and proc.poll() is None:
                    time.sleep(0.05)
                self.assertIsNotNone(proc.poll())
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)


class StopTests(unittest.TestCase):
    def test_stop_is_effective_for_both_providers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend, kaggle, colab = _backend(Path(tmp))
            kaggle_node, colab_node = _nodes()
            handle_k = backend.launch(
                kaggle_node,
                run_id="run",
                attempt=1,
                attempt_token="tok",
                deadline_epoch=10_000.0,
                resume_bytes=None,
                now=100.0,
            )
            handle_c = backend.launch(
                colab_node,
                run_id="run",
                attempt=1,
                attempt_token="tok",
                deadline_epoch=10_000.0,
                resume_bytes=None,
                now=100.0,
            )

            kaggle_stop = backend.request_stop(handle_k)
            colab_stop = backend.request_stop(handle_c)
            self.assertTrue(kaggle_stop["stop_requested"])
            self.assertEqual(kaggle.released, 1)
            self.assertTrue(colab_stop["stop_requested"])
            self.assertIn("wubu-full-send/STOP", colab.files)

            # The Colab STOP marker path is the same path handed to the bootstrap.
            colab_code = "\n".join(colab.code)
            self.assertIn(
                "env['WUBU_STOP_FILE']='/content/wubu-full-send/STOP'", colab_code
            )


class SitrepCollectionTests(unittest.TestCase):
    def test_colab_collect_reads_the_path_the_bootstrap_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend, _kaggle, colab = _backend(Path(tmp))
            _kaggle_node, colab_node = _nodes()
            handle = backend.launch(
                colab_node,
                run_id="run",
                attempt=1,
                attempt_token="tok",
                deadline_epoch=10_000.0,
                resume_bytes=None,
                now=100.0,
            )
            remote = us_mod.COLAB_REMOTE
            proxy_path = us_mod.colab_proxy_path(
                us_mod.colab_abs_path("run/sitrep.json", root=remote)
            )
            payload = {
                "step": 17,
                "tokens_seen": 17 * 2048,
                "checkpoint_sha256": "abc123",
            }
            colab.files[proxy_path] = json.dumps(payload).encode("utf-8")
            collected = backend.collect(handle, Path(tmp) / "dest")
            self.assertEqual(collected["sitrep"].get("step"), 17)
            self.assertEqual(collected["sitrep"].get("tokens_seen"), 17 * 2048)
            self.assertEqual(collected["sitrep"].get("checkpoint_sha256"), "abc123")


class IntegrityTests(unittest.TestCase):
    def test_empty_manifest_sha_is_rejected_fail_closed(self) -> None:
        payload = _checkpoint(3, 30, "shard-0")
        state = {
            "weights_sha256": "",
            "optimizer_state": True,
            "rng_state": 1,
            "step": 3,
            "data_offsets": {"shard-0": 30},
        }
        with self.assertRaises(CheckpointCorruption):
            validate_checkpoint_state(state, payload)

    def test_corrupt_upload_without_sitrep_sha_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            harness.tick()
            harness.advance(120.0)
            provider = harness.providers["kaggle_dual_t4"]
            session = list(provider.sessions.values())[-1]
            provider.complete(session.session_id, corrupt=True)
            provider.drop_sitrep_sha = True
            report = harness.tick()
            self.assertEqual(len(report["quarantine"]), 1)
            self.assertEqual(
                [m for m in report["merges"] if m["provider"] == "kaggle_dual_t4"], []
            )


class RngSitrepTests(unittest.TestCase):
    def test_sitrep_rng_comes_from_the_saved_checkpoint_not_the_seed(self) -> None:
        from tools.gpu_full_send import write_sitrep

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "out.wubu").write_bytes(b"fixture")
            log = tmp_path / "wubu_remote_train.log"
            log.write_text(
                "[WuBu] Done! steps=12 tokens=24576 time=3.00s (8192.0 tok/s)\n",
                encoding="utf-8",
            )
            real_rng = 1234567890123456789
            with mock.patch.object(
                write_sitrep, "read_checkpoint_kv", return_value={"sampler_rng": real_rng}
            ):
                sitrep = write_sitrep.build_sitrep(
                    save=tmp_path / "out.wubu",
                    train_log=log,
                    seed=42,
                    shard="shard-0",
                    train_rc=0,
                    attempts=1,
                    gpu_util=0.8,
                )
            self.assertEqual(sitrep["rng_state"], real_rng)
            self.assertNotEqual(sitrep["rng_state"], 42)
            self.assertEqual(sitrep["step"], 12)


class CrossShardResumeTests(unittest.TestCase):
    def test_shard_only_resumes_its_own_or_a_merged_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            store = harness.supervisor.checkpoint_store
            shard1_bytes = _checkpoint(11, 1100, "shard-1")
            store.commit(
                generation=1,
                step=11,
                token_offset=1100,
                epoch=0,
                checkpoint_bytes=shard1_bytes,
                state={
                    "weights_sha256": _sha256(shard1_bytes),
                    "optimizer_state": True,
                    "rng_state": 5,
                    "step": 11,
                    "data_offsets": {"shard-1": 1100},
                    "shard": "shard-1",
                },
                now=0.0,
            )
            harness.tick()
            launches = {e["provider"]: e for e in harness.backend.launches}
            # shard-1 owns the checkpoint and resumes it.
            self.assertEqual(launches["colab_t4"]["resumed_from"], 11)
            # shard-0 must not resume a foreign shard's unmerged weights.
            self.assertEqual(launches["kaggle_dual_t4"]["resumed_from"], 0)

    def test_real_outer_merge_produces_a_healthy_checkpoint(self) -> None:
        binary = REPO_ROOT / "wubu_fast"
        outer_bin = REPO_ROOT / "wubu_aether_outer"
        if not binary.is_file() or not outer_bin.is_file():
            self.skipTest("wubu_fast / wubu_aether_outer not built")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text("merge geometry corpus line\n" * 100, encoding="utf-8")
            checkpoints = []
            for index, seed in enumerate((7, 9)):
                out = root / f"shard-{index}.wubu"
                proc = subprocess.run(
                    [
                        str(binary),
                        "--train", str(corpus),
                        "--val", str(corpus),
                        "--scale", "tiny",
                        "--steps", "2",
                        "--batch", "4",
                        "--workers", "2",
                        "--seed", str(seed),
                        "--save", str(out),
                    ],
                    capture_output=True, text=True, timeout=180,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
                checkpoints.append(out)
            merged = root / "merged.wubu"
            report = supervisor_mod.merge_checkpoint_files(
                checkpoints[0],
                [checkpoints[1]],
                merged,
                outer_bin=outer_bin,
                round_id=1,
            )
            self.assertTrue(report["merged"])
            self.assertTrue(merged.is_file())
            from tools.gpu_full_send.write_sitrep import read_checkpoint_kv

            kv = read_checkpoint_kv(merged)
            self.assertIn("sampler_rng", kv)
            self.assertGreater(merged.stat().st_size, 0)

    def test_merge_commits_a_real_merged_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            (harness.root / "wubu_aether_outer").write_bytes(b"#!/bin/sh\n")
            harness.tick()
            harness.advance(120.0)
            for provider in ("kaggle_dual_t4", "colab_t4"):
                session = list(harness.providers[provider].sessions.values())[-1]
                harness.providers[provider].complete(session.session_id)

            def fake_merge(base_path, delta_paths, out_path, **_kwargs):
                step = 0
                tokens = 0
                for path in [base_path, *delta_paths]:
                    payload = json.loads(
                        Path(path).read_bytes()[len(WUBU_MAGIC) :].decode("utf-8")
                    )
                    step = max(step, int(payload["step"]))
                    tokens = max(tokens, int(payload["tokens"]))
                body = json.dumps(
                    {"step": step, "tokens": tokens, "shard": "merged", "rng_state": 9},
                    sort_keys=True,
                ).encode("utf-8")
                Path(out_path).write_bytes(WUBU_MAGIC + body)
                return {"merged": True, "sha256": _sha256(WUBU_MAGIC + body)}

            with mock.patch.object(
                supervisor_mod, "merge_checkpoint_files", side_effect=fake_merge
            ):
                report = harness.tick()

            merged_merges = [
                m for m in report["merges"] if m.get("merged") or m.get("merged_generation")
            ]
            self.assertTrue(merged_merges, report)
            generation = max(
                int(m.get("merged_generation", 0)) for m in merged_merges
            )
            self.assertGreater(generation, 0)
            manifest = harness.supervisor.checkpoint_store.latest()
            state = harness.supervisor.checkpoint_store.read_state(manifest)
            self.assertTrue(state.get("merged"))
            self.assertEqual(state.get("shard"), "merged")
            # Both shards may now resume the merged artifact.
            merged_bytes = harness.supervisor.checkpoint_store.latest_weights_bytes(
                shard="shard-0"
            )
            self.assertIsNotNone(merged_bytes)
            self.assertIn(b'"shard": "merged"', merged_bytes)


# Reuse the chaos harness (provider fakes + resilient config).
from tests.test_gpu_cluster_tick_chaos import _ClusterHarness, _sha256  # noqa: E402


if __name__ == "__main__":
    unittest.main()