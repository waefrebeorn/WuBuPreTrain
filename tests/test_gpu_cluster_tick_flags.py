"""Regression tests for the cluster tick flags and resume-stability wiring.

Covers `--seed-ckpt`, `--export-ckpt`, `--session-minutes`, the persisted LR
horizon, checkpoint-derived scale, and the remote GPU backend assertion in the
bootstrap script. No credentials are read and no remote session is launched.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_cluster import coordinator as coordinator_mod
from tools.gpu_cluster import supervisor as supervisor_mod
from tools.gpu_cluster.supervisor import (
    ClusterCheckpointStore,
    ClusterSupervisor,
    FullSendSessionBackend,
    SCALE_PRESETS,
    scale_from_geometry,
)
from tests.test_gpu_cluster_tick_chaos import (
    FakeClock,
    _ClusterHarness,
    _encode_checkpoint,
)

WUBU_MAGIC = supervisor_mod.WUBU_MAGIC


def _fixture_summarize(path, **_kwargs):
    """Parse the JSON fake checkpoint used by the chaos harness."""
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


class TickCliFlagTests(unittest.TestCase):
    def test_cli_exposes_exactly_the_required_tick_flags(self) -> None:
        parser = coordinator_mod.build_parser()
        parsed = parser.parse_args(
            [
                "tick",
                "--state-dir",
                "state",
                "--seed-ckpt",
                "/tmp/seed.wubu",
                "--export-ckpt",
                "/tmp/export.wubu",
                "--session-minutes",
                "45",
            ]
        )
        self.assertEqual(parsed.seed_ckpt, "/tmp/seed.wubu")
        self.assertEqual(parsed.export_ckpt, "/tmp/export.wubu")
        self.assertEqual(parsed.session_minutes, 45.0)
        defaults = parser.parse_args(["tick", "--state-dir", "state"])
        self.assertEqual(defaults.seed_ckpt, "")
        self.assertEqual(defaults.export_ckpt, "")
        self.assertEqual(defaults.session_minutes, 0.0)

    def test_cmd_tick_forwards_the_three_flags(self) -> None:
        captured = {}

        def fake_run_tick(root, state_dir, **kwargs):
            captured.update(kwargs)
            return {"ok": True}

        with mock.patch(
            "tools.gpu_cluster.supervisor.run_tick", side_effect=fake_run_tick
        ):
            parser = coordinator_mod.build_parser()
            args = parser.parse_args(
                [
                    "tick",
                    "--state-dir",
                    "state",
                    "--seed-ckpt",
                    "seed.wubu",
                    "--export-ckpt",
                    "export.wubu",
                    "--session-minutes",
                    "7",
                ]
            )
            self.assertEqual(coordinator_mod.cmd_tick(args), 0)
        self.assertEqual(captured["seed_ckpt"], "seed.wubu")
        self.assertEqual(captured["export_ckpt"], "export.wubu")
        self.assertEqual(captured["session_minutes"], 7.0)
        self.assertFalse(captured["live"])


class SessionSizingTests(unittest.TestCase):
    def test_session_minutes_bounds_deadline_and_wall_clock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            supervisor = ClusterSupervisor(
                harness.root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                session_minutes=2.0,
            )
            report = supervisor.tick()
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["launched"]), 2)
            for entry in report["launched"]:
                self.assertAlmostEqual(entry["deadline_epoch"], 120.0, places=3)
            # Sized from wall time, not a fixed 500-step cap.
            self.assertEqual(harness.backend.lr_horizon, 500)
            self.assertGreater(harness.backend.max_seconds, 0.0)
            self.assertLessEqual(harness.backend.max_seconds, 120.0)

    def test_session_steps_are_sized_from_session_minutes(self) -> None:
        def relaunch_steps(minutes: float) -> tuple[int, float]:
            with tempfile.TemporaryDirectory() as tmp:
                harness = _ClusterHarness(Path(tmp))
                supervisor = ClusterSupervisor(
                    harness.root,
                    harness.state_dir,
                    backends=harness.backend,
                    clock=harness.clock,
                    config=harness.config,
                    live=True,
                    session_minutes=minutes,
                )
                supervisor.tick()
                harness.advance(60.0)
                session = next(
                    iter(harness.providers["kaggle_dual_t4"].sessions.values())
                )
                harness.providers["kaggle_dual_t4"].complete(session.session_id)
                supervisor.tick()
                return harness.backend.steps, harness.backend.max_seconds

        one_minute, max_one = relaunch_steps(1.0)
        two_minutes, max_two = relaunch_steps(2.0)
        # The fake provider trains at exactly 1 step/sec, so the measured
        # rate turns the wall-time window minus margin into the step budget.
        self.assertEqual(one_minute, 54)
        self.assertEqual(two_minutes, 108)
        self.assertAlmostEqual(max_one, 54.0, places=6)
        self.assertAlmostEqual(max_two, 108.0, places=6)

    def test_max_seconds_never_exceeds_short_session_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            supervisor = ClusterSupervisor(
                harness.root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                session_minutes=0.005,
            )
            report = supervisor.tick()
            self.assertEqual(len(report["launched"]), 2)
            for entry in report["launched"]:
                window = entry["deadline_epoch"] - entry["started_at"]
                self.assertAlmostEqual(window, 0.3, places=6)
                self.assertLessEqual(harness.backend.max_seconds, window)

    def test_backend_bootstrap_argv_forwards_horizon_and_wall_cap(self) -> None:
        backend = FullSendSessionBackend(
            REPO_ROOT,
            steps=900,
            lr_horizon=1000,
            max_seconds=123.0,
            scale="tiny",
        )
        argv = backend._bootstrap_argv(
            deadline_epoch=12345.0,
            resume_remote="",
            save_remote="/tmp/out.wubu",
        )
        self.assertEqual(argv[argv.index("--lr-horizon") + 1], "1000")
        self.assertEqual(argv[argv.index("--max-seconds") + 1], "123")
        self.assertEqual(argv[argv.index("--scale") + 1], "tiny")
        self.assertEqual(
            argv[argv.index("--session-deadline-epoch") + 1], "12345"
        )

    def test_lr_horizon_is_fixed_across_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            first = ClusterSupervisor(
                harness.root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                steps=200,
            )
            first.tick()
            self.assertEqual(harness.backend.lr_horizon, 200)
            # A later session configured with a different per-session step
            # count must keep the persisted horizon so LR does not re-warm.
            second = ClusterSupervisor(
                harness.root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                steps=37,
            )
            self.assertEqual(second._lr_horizon(), 200)
            state = json.loads(
                (harness.state_dir / "cluster" / "training.json").read_text()
            )
            self.assertEqual(state["lr_horizon"], 200)


class SeedAndExportTests(unittest.TestCase):
    def test_seed_checkpoint_is_starting_point_when_store_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed.wubu"
            seed.write_bytes(_encode_checkpoint(17, 1700, "seed"))
            harness = _ClusterHarness(root)
            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                seed_ckpt=seed,
            )
            report = supervisor.tick()
            self.assertTrue(report["ok"])
            self.assertTrue(
                all(entry["resumed_from"] == 17 for entry in harness.backend.launches)
            )
            self.assertEqual(len(harness.backend.launches), 2)

    def test_export_ckpt_is_written_atomically_on_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _ClusterHarness(Path(tmp))
            export = Path(tmp) / "out" / "latest.wubu"
            supervisor = ClusterSupervisor(
                harness.root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                export_ckpt=export,
            )
            supervisor.tick()
            harness.advance(70.0)
            session = next(
                iter(harness.providers["kaggle_dual_t4"].sessions.values())
            )
            harness.providers["kaggle_dual_t4"].complete(session.session_id)
            report = supervisor.tick()
            self.assertTrue(report["ok"])
            self.assertTrue(export.is_file())
            self.assertEqual(
                export.read_bytes(), supervisor.checkpoint_store.latest_weights_bytes()
            )
            leftovers = [p for p in export.parent.iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

    def test_seed_is_adopted_only_when_strictly_better_on_same_val(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = root / "data" / "wubu_val.txt"
            val.parent.mkdir(parents=True)
            val.write_text("validation bytes\n", encoding="utf-8")
            binary = root / "wubu_fast"
            binary.write_text("#!/bin/sh\n", encoding="utf-8")
            harness = _ClusterHarness(root)
            latest_bytes = _encode_checkpoint(5, 500, "latest")
            seed_bytes = _encode_checkpoint(9, 900, "seed")
            seed = root / "seed.wubu"
            seed.write_bytes(seed_bytes)
            store = ClusterCheckpointStore(
                harness.state_dir / "cluster" / "checkpoints", clock=harness.clock
            )
            store.commit(
                generation=1,
                step=5,
                token_offset=500,
                epoch=0,
                checkpoint_bytes=latest_bytes,
                state={
                    "weights_sha256": hashlib.sha256(latest_bytes).hexdigest(),
                    "optimizer_state": True,
                    "rng_state": 0,
                    "step": 5,
                    "data_offsets": {"shard-0": 500},
                },
                now=0.0,
            )

            def fake_eval(_binary, checkpoint, _val, **_kwargs):
                data = Path(checkpoint).read_bytes()
                bpc = 1.25 if b"seed" in data else 1.75
                return {"bpc": bpc, "tokens": 1024}

            def fake_summarize(path, **_kwargs):
                data = Path(path).read_bytes()
                return {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "step": 9,
                    "tokens_seen": 900,
                    "n_tensors": 1,
                    "total_elems": 1,
                    "tensors": [{"name": "w", "n_elems": 1}],
                    "geometry": dict(SCALE_PRESETS["base"]),
                }

            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=False,
                seed_ckpt=seed,
            )
            with mock.patch(
                "tools.gpu_cluster.coordinator.run_eval", side_effect=fake_eval
            ), mock.patch.object(
                supervisor_mod.ckpt_mod, "summarize_checkpoint", side_effect=fake_summarize
            ):
                report = supervisor.tick()
            adoption = report["metrics"]["seed_adoption"]
            self.assertTrue(adoption["adopted"])
            self.assertLess(adoption["seed_bpc"], adoption["latest_bpc"])
            self.assertEqual(
                supervisor.checkpoint_store.latest_weights_bytes(), seed_bytes
            )

    def test_worse_seed_does_not_replace_latest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = root / "data" / "wubu_val.txt"
            val.parent.mkdir(parents=True)
            val.write_text("validation bytes\n", encoding="utf-8")
            (root / "wubu_fast").write_text("#!/bin/sh\n", encoding="utf-8")
            harness = _ClusterHarness(root)
            latest_bytes = _encode_checkpoint(5, 500, "latest")
            seed_bytes = _encode_checkpoint(9, 900, "seed")
            seed = root / "seed.wubu"
            seed.write_bytes(seed_bytes)
            store = ClusterCheckpointStore(
                harness.state_dir / "cluster" / "checkpoints", clock=harness.clock
            )
            store.commit(
                generation=1,
                step=5,
                token_offset=500,
                epoch=0,
                checkpoint_bytes=latest_bytes,
                state={
                    "weights_sha256": hashlib.sha256(latest_bytes).hexdigest(),
                    "optimizer_state": True,
                    "rng_state": 0,
                    "step": 5,
                    "data_offsets": {"shard-0": 500},
                },
                now=0.0,
            )

            def fake_eval(_binary, checkpoint, _val, **_kwargs):
                data = Path(checkpoint).read_bytes()
                bpc = 2.50 if b"seed" in data else 1.75
                return {"bpc": bpc, "tokens": 1024}

            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=False,
                seed_ckpt=seed,
            )
            with mock.patch(
                "tools.gpu_cluster.coordinator.run_eval", side_effect=fake_eval
            ):
                report = supervisor.tick()
            adoption = report["metrics"]["seed_adoption"]
            self.assertFalse(adoption["adopted"])
            self.assertEqual(
                supervisor.checkpoint_store.latest_weights_bytes(), latest_bytes
            )

    def test_seed_with_incompatible_geometry_is_not_adopted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = root / "data" / "wubu_val.txt"
            val.parent.mkdir(parents=True)
            val.write_text("validation bytes\n", encoding="utf-8")
            (root / "wubu_fast").write_text("#!/bin/sh\n", encoding="utf-8")
            harness = _ClusterHarness(root)
            latest_bytes = _encode_checkpoint(5, 500, "latest")
            seed_bytes = _encode_checkpoint(9, 900, "seed")
            seed = root / "seed.wubu"
            seed.write_bytes(seed_bytes)
            store = ClusterCheckpointStore(
                harness.state_dir / "cluster" / "checkpoints", clock=harness.clock
            )
            store.commit(
                generation=1,
                step=5,
                token_offset=500,
                epoch=0,
                checkpoint_bytes=latest_bytes,
                state={
                    "weights_sha256": hashlib.sha256(latest_bytes).hexdigest(),
                    "optimizer_state": True,
                    "rng_state": 0,
                    "step": 5,
                    "data_offsets": {"shard-0": 500},
                },
                now=0.0,
            )

            def fake_eval(_binary, checkpoint, _val, **_kwargs):
                data = Path(checkpoint).read_bytes()
                return {"bpc": 1.0 if b"seed" in data else 2.0, "tokens": 1024}

            def fake_summarize(path, **_kwargs):
                data = Path(path).read_bytes()
                return {
                    "step": 9 if b"seed" in data else 5,
                    "tokens_seen": 900 if b"seed" in data else 500,
                    "n_tensors": 1,
                    "total_elems": 1,
                    "tensors": [{"name": "w", "n_elems": 1}],
                    "geometry": dict(
                        SCALE_PRESETS["tiny"] if b"seed" in data else SCALE_PRESETS["base"]
                    ),
                }

            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=False,
                seed_ckpt=seed,
            )
            with mock.patch(
                "tools.gpu_cluster.coordinator.run_eval", side_effect=fake_eval
            ), mock.patch.object(
                supervisor_mod.ckpt_mod,
                "summarize_checkpoint",
                side_effect=fake_summarize,
            ):
                report = supervisor.tick()
            adoption = report["metrics"]["seed_adoption"]
            self.assertFalse(adoption["adopted"])
            self.assertEqual(adoption["reason"], "incompatible_geometry")
            self.assertEqual(
                supervisor.checkpoint_store.latest_weights_bytes(), latest_bytes
            )

    def test_seed_with_unknown_geometry_is_not_adopted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = root / "data" / "wubu_val.txt"
            val.parent.mkdir(parents=True)
            val.write_text("validation bytes\n", encoding="utf-8")
            (root / "wubu_fast").write_text("#!/bin/sh\n", encoding="utf-8")
            harness = _ClusterHarness(root)
            latest_bytes = _encode_checkpoint(5, 500, "latest")
            seed_bytes = _encode_checkpoint(9, 900, "seed")
            seed = root / "seed.wubu"
            seed.write_bytes(seed_bytes)
            store = ClusterCheckpointStore(
                harness.state_dir / "cluster" / "checkpoints", clock=harness.clock
            )
            store.commit(
                generation=1,
                step=5,
                token_offset=500,
                epoch=0,
                checkpoint_bytes=latest_bytes,
                state={
                    "weights_sha256": hashlib.sha256(latest_bytes).hexdigest(),
                    "optimizer_state": True,
                    "rng_state": 0,
                    "step": 5,
                    "data_offsets": {"shard-0": 500},
                },
                now=0.0,
            )

            def fake_eval(_binary, checkpoint, _val, **_kwargs):
                data = Path(checkpoint).read_bytes()
                return {"bpc": 1.0 if b"seed" in data else 2.0, "tokens": 1024}

            def fake_summarize(path, **_kwargs):
                data = Path(path).read_bytes()
                geometry = (
                    {"n_layers": 4} if b"seed" in data else dict(SCALE_PRESETS["base"])
                )
                return {
                    "step": 9 if b"seed" in data else 5,
                    "tokens_seen": 900 if b"seed" in data else 500,
                    "geometry": geometry,
                }

            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=False,
                seed_ckpt=seed,
            )
            with mock.patch(
                "tools.gpu_cluster.coordinator.run_eval", side_effect=fake_eval
            ), mock.patch.object(
                supervisor_mod.ckpt_mod,
                "summarize_checkpoint",
                side_effect=fake_summarize,
            ):
                report = supervisor.tick()
            adoption = report["metrics"]["seed_adoption"]
            self.assertFalse(adoption["adopted"])
            self.assertEqual(adoption["reason"], "unknown_geometry")
            self.assertEqual(
                supervisor.checkpoint_store.latest_weights_bytes(), latest_bytes
            )


class FailClosedCheckpointTests(unittest.TestCase):
    def test_corrupt_seed_checkpoint_blocks_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed.wubu"
            seed.write_bytes(b"not a wubu checkpoint")
            harness = _ClusterHarness(root)
            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                seed_ckpt=seed,
            )
            report = supervisor.tick()
            self.assertEqual(report["launched"], [])
            reasons = {
                node["provider"]: (node.get("launch") or {}).get("reason")
                for node in report["nodes"]
            }
            self.assertEqual(set(reasons.values()), {"checkpoint_unreadable"})

    def test_unknown_checkpoint_geometry_blocks_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed.wubu"
            seed.write_bytes(_encode_checkpoint(3, 300, "seed"))
            harness = _ClusterHarness(root)
            supervisor = ClusterSupervisor(
                root,
                harness.state_dir,
                backends=harness.backend,
                clock=harness.clock,
                config=harness.config,
                live=True,
                seed_ckpt=seed,
            )
            with mock.patch.object(
                supervisor_mod.ckpt_mod,
                "summarize_checkpoint",
                return_value={"geometry": {"n_layers": 4}, "step": 3},
            ):
                report = supervisor.tick()
            self.assertEqual(report["launched"], [])
            reasons = {
                node["provider"]: (node.get("launch") or {}).get("reason")
                for node in report["nodes"]
            }
            self.assertEqual(set(reasons.values()), {"unknown_checkpoint_geometry"})


class ScaleAndBootstrapTests(unittest.TestCase):
    def test_scale_is_derived_from_checkpoint_geometry(self) -> None:
        for name, preset in SCALE_PRESETS.items():
            self.assertEqual(scale_from_geometry(dict(preset)), name)
        self.assertIsNone(scale_from_geometry({"n_layers": 3, "d_model": 64}))
        self.assertIsNone(scale_from_geometry({}))

    def test_scale_from_geometry_rejects_partial_or_malformed_geometry(self) -> None:
        full = dict(SCALE_PRESETS["base"])
        self.assertIsNone(scale_from_geometry({"n_layers": 4}))
        self.assertIsNone(scale_from_geometry({"d_model": 128}))
        partial = {key: value for key, value in full.items() if key != "ctx_len"}
        self.assertIsNone(scale_from_geometry(partial))
        self.assertIsNone(scale_from_geometry(dict(full, n_heads=None)))
        self.assertIsNone(scale_from_geometry(dict(full, d_model="not-an-int")))

    def test_remote_bootstrap_fails_closed_when_device_training_stalls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bindir = root / "bin"
            bindir.mkdir()
            argv_log = root / "argv.log"
            for name, body in (
                (
                    "make",
                    "#!/bin/sh\n"
                    'for arg in "$@"; do case "$arg" in '
                    "wubu_gpu|wubu_cuda|wubu_rocm) exit 1;; esac; done\n"
                    "exit 0\n",
                ),
                ("nvidia-smi", "#!/bin/sh\nexit 0\n"),
                ("nvcc", "#!/bin/sh\nexit 0\n"),
            ):
                target = bindir / name
                target.write_text(body, encoding="utf-8")
                target.chmod(
                    target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                )
            wubu = root / "wubu_fast"
            wubu.write_text(
                "#!/bin/sh\n"
                f'printf "%s\\n" "$*" >> "{argv_log}"\n'
                "echo 'tok/s BPC 12.3'\n"
                "echo '[WuBu GPU] backend=cuda'\n"
                'case "$*" in\n'
                "  *--stream-stdin*) ;;\n"
                "  *--train*) echo '[WuBu GPU TRAIN] backend=cuda on_device=yes' ;;\n"
                "esac\n"
                "exit 0\n",
                encoding="utf-8",
            )
            wubu.chmod(wubu.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            stream_dir = root / "scripts"
            stream_dir.mkdir()
            (stream_dir / "stream_parquet.py").write_text(
                "import sys\n", encoding="utf-8"
            )
            script = REPO_ROOT / "tools" / "gpu_full_send" / "remote_bootstrap.sh"
            env = dict(os.environ)
            env["PATH"] = f"{bindir}:{env.get('PATH', '/usr/bin:/bin')}"
            env["WUBU_BUNDLE_ROOT"] = str(root)
            env["WUBU_GPU_BACKEND"] = "cuda"
            env["WUBU_SANITY_STEPS"] = "2"
            env["WUBU_STREAM_RETRIES"] = "1"
            env["WUBU_LOG_DIR"] = str(root / "logs")
            env["WUBU_SAVE"] = str(root / "out.wubu")
            output_path = root / "bootstrap.out"
            with open(output_path, "wb") as handle:
                proc = subprocess.Popen(
                    ["bash", str(script), "--lr-horizon", "777", "--steps", "5"],
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    returncode = proc.wait(timeout=30)
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            output = output_path.read_text(encoding="utf-8")
            self.assertNotEqual(returncode, 0)
            self.assertIn("training did not run on device", output)
            argv_lines = argv_log.read_text(encoding="utf-8").splitlines()
            stream_line = next(
                line for line in argv_lines if "--stream-stdin" in line
            )
            self.assertIn("--gpu-backend cuda", stream_line)
            self.assertIn("--lr-horizon 777", stream_line)


if __name__ == "__main__":
    unittest.main()
