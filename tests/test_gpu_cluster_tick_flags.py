"""Regression tests for the cluster tick flags and resume-stability wiring.

Covers `--seed-ckpt`, `--export-ckpt`, `--session-minutes`, the persisted LR
horizon, checkpoint-derived scale, and the remote GPU backend assertion in the
bootstrap script. No credentials are read and no remote session is launched.
"""

from __future__ import annotations

import json
from pathlib import Path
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
                    "weights_sha256": "",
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
                    "sha256": __import__("hashlib").sha256(data).hexdigest(),
                    "step": 9,
                    "tokens_seen": 900,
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
                    "weights_sha256": "",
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


class ScaleAndBootstrapTests(unittest.TestCase):
    def test_scale_is_derived_from_checkpoint_geometry(self) -> None:
        for name, preset in SCALE_PRESETS.items():
            self.assertEqual(scale_from_geometry(dict(preset)), name)
        self.assertIsNone(scale_from_geometry({"n_layers": 3, "d_model": 64}))
        self.assertIsNone(scale_from_geometry({}))

    def test_remote_bootstrap_trains_on_gpu_backend_and_lr_horizon(self) -> None:
        script = (
            REPO_ROOT / "tools" / "gpu_full_send" / "remote_bootstrap.sh"
        ).read_text(encoding="utf-8")
        # Main training invocation must pass the detected GPU backend, not
        # rely on --gpu-backend auto defaults.
        main_start = script.index("--stream-stdin")
        main_block = script[main_start : main_start + 600]
        self.assertIn('--gpu-backend "$BACKEND"', main_block)
        self.assertIn('--lr-horizon "$LR_HORIZON"', main_block)
        self.assertIn("requested_backend = sys.argv[8:14]", script)
        self.assertIn('"requested_backend": requested_backend', script)


if __name__ == "__main__":
    unittest.main()
