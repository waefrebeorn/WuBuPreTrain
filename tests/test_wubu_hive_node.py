"""Tests for the two-machine WuBuHive node (scripts/wubu_hive_node.py + .sh).

All tests use a local directory in place of Hugging Face; nothing is uploaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wubu_hive_node as hive  # noqa: E402

WUBU_BIN = REPO_ROOT / "wubu_fast"
SCRIPT_SH = REPO_ROOT / "scripts" / "wubu_hive_node.sh"


def _train_tiny(path: Path, steps: int = 2, seed: int = 1) -> None:
    text = Path(tempfile.mkdtemp(prefix="hive_txt_")) / "tiny.txt"
    text.write_text(("the quick brown fox jumps over the lazy dog. wubu hive test. " * 16)
                    + "\n")
    cmd = [
        str(WUBU_BIN), "--train", str(text), "--steps", str(steps),
        "--batch", "2", "--workers", "1", "--d-model", "16", "--n-layers", "1",
        "--n-heads", "2", "--ff", "32", "--ctx-len", "64", "--vocab-size", "256",
        "--seed", str(seed), "--save", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not path.is_file():
        raise RuntimeError(f"tiny train failed: {proc.stderr[-400:]}")
    shutil.rmtree(text.parent, ignore_errors=True)


def _make_hub() -> Path:
    hub = Path(tempfile.mkdtemp(prefix="hive_hub_"))
    (hub / "peers" / "hermes").mkdir(parents=True)
    (hub / "peers" / "grokbot").mkdir(parents=True)
    return hub


def _populate_hub(hub: Path) -> None:
    _train_tiny(hub / "peers" / "hermes" / "wubu.wubu", steps=6, seed=1)
    _train_tiny(hub / "peers" / "grokbot" / "wubu.wubu", steps=2, seed=2)
    (hub / "peers" / "hermes" / "wubu_val.txt").write_text(
        "hermes validation text for the wubu hive union.\n")
    (hub / "peers" / "grokbot" / "manifest.json").write_text(
        json.dumps({"sha256": "0", "bpc": 9.0}) + "\n")


class HiveNodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.hub = _make_hub()
        self.workdir = Path(tempfile.mkdtemp(prefix="hive_work_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.hub, ignore_errors=True)
        shutil.rmtree(self.workdir, ignore_errors=True)

    def test_peer_layouts_are_both_accepted(self) -> None:
        _populate_hub(self.hub)
        keys = [str(p.relative_to(self.hub))
                for p in self.hub.rglob("*") if p.is_file()]
        peers = hive.discover_peer_keys(keys)
        self.assertIn("peers/hermes/wubu.wubu", peers["hermes"]["checkpoints"])
        self.assertIn("peers/hermes/wubu_val.txt", peers["hermes"]["validations"])
        self.assertEqual(peers["hermes"]["manifests"], [])
        self.assertIn("peers/grokbot/wubu.wubu", peers["grokbot"]["checkpoints"])
        self.assertIn("peers/grokbot/manifest.json", peers["grokbot"]["manifests"])

    def test_union_validation_dedupes_identical_files(self) -> None:
        _populate_hub(self.hub)
        (self.hub / "peers" / "grokbot" / "wubu_val.txt").write_text(
            "hermes validation text for the wubu hive union.\n")
        hub = hive.HiveHub("unused/local", local_dir=str(self.hub))
        fetched = hive.fetch_peers(hub, self.workdir)
        union, domains = hive.build_union_validation(fetched, self.workdir)
        self.assertTrue(union.is_file())
        self.assertEqual(len(domains), 1)
        self.assertEqual(union.read_text(),
                         "hermes validation text for the wubu hive union.\n")

    def test_parse_eval_output(self) -> None:
        text = (
            "  OVERALL val (64 tok): loss=5.5046  BPC=7.9415  PPL=245.83\n"
            "  domain hermes_wubu_val  (64 tok): loss=5.5046  BPC=7.9415  PPL=245.83\n"
        )
        out = hive.parse_eval_output(text)
        self.assertAlmostEqual(out["bpc"], 7.9415, places=4)
        self.assertEqual(out["tokens"], 64)
        self.assertIn("hermes_wubu_val", out["domains"])
        self.assertAlmostEqual(out["domains"]["hermes_wubu_val"]["bpc"], 7.9415, places=4)

    def test_default_arg_parser_lr_and_replay_ratio(self) -> None:
        args = hive.build_arg_parser().parse_args(["--node", "tester"])
        self.assertEqual(args.lr, 1e-4)
        self.assertEqual(args.replay_ratio, 0.5)

    def _local_repo(self, with_replay: bool = True) -> Path:
        repo = self.workdir / "local_repo"
        (repo / "scripts").mkdir(parents=True, exist_ok=True)
        (repo / "data").mkdir(parents=True, exist_ok=True)
        os.symlink(WUBU_BIN, repo / "wubu_fast")
        if with_replay:
            (repo / "data" / "wubu_train.txt").write_text(
                "REPLAY_TRAINING_MARKER_7c1b in-domain training corpus line\n")
        return repo

    def _stub_cycle_score(self):
        def fake_score(binary, ckpt, union, domains):
            return {"bpc": 5.0, "tokens": 32, "domains": {}, "shape": "s",
                    "tokens_seen": 32, "sha256": Path(ckpt).name,
                    "checkpoint": str(ckpt)}
        return fake_score

    def test_run_cycle_replay_store_uses_training_data_not_validation(self) -> None:
        """Exercise run_cycle itself: the replay corpus must be training-only."""
        from unittest import mock

        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        _populate_hub(self.hub)
        (self.hub / "peers" / "hermes" / "wubu_val.txt").write_text(
            "HELD_OUT_UNION_VALIDATION_MARKER_9f3a\n")
        repo = self._local_repo(with_replay=True)
        work = self.workdir / "work"
        ram = self.workdir / "ram"
        ram.mkdir()
        real_build = hive.build_ram_replay_store
        captured: dict[str, object] = {}

        def spy_build(node, sources, budget, ram_dir="/dev/shm"):
            captured["sources"] = list(sources)
            store = real_build(node, sources, budget, ram_dir=str(ram))
            captured["store"] = store
            return store

        def fake_train(stream_cmd, wubu_cmd, log_path):
            captured["stream_cmd"] = list(stream_cmd)
            return 1, False, ""

        args = hive.build_arg_parser().parse_args([
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(work), "--repo-root", str(repo),
            "--no-merge", "--no-local-val", "--replay-bytes", "4096",
            "--replay-ratio", "0.5",
        ])
        with mock.patch.object(hive, "score_checkpoint",
                               side_effect=self._stub_cycle_score()), \
                mock.patch.object(hive, "build_ram_replay_store", side_effect=spy_build), \
                mock.patch.object(hive, "run_training_with_gpu_fallback",
                                  side_effect=fake_train):
            rc = hive.run_cycle(args)
        self.assertEqual(rc, 5)
        sources = captured["sources"]
        self.assertIn(str(repo / "data" / "wubu_train.txt"), sources)
        self.assertNotIn(str(work / "union_val.txt"), sources)
        data = Path(captured["store"]).read_text()
        self.assertIn("REPLAY_TRAINING_MARKER_7c1b", data)
        self.assertNotIn("HELD_OUT_UNION_VALIDATION_MARKER_9f3a", data)
        self.assertNotIn("placeholder", data.lower())
        stream_cmd = captured["stream_cmd"]
        self.assertEqual(stream_cmd[stream_cmd.index("--replay-file") + 1],
                         str(captured["store"]))

    def test_run_cycle_fails_closed_without_replay_corpus(self) -> None:
        from unittest import mock

        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        _populate_hub(self.hub)
        repo = self._local_repo(with_replay=False)
        work = self.workdir / "work"
        ram = self.workdir / "ram"
        ram.mkdir()
        args = hive.build_arg_parser().parse_args([
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(work), "--repo-root", str(repo),
            "--no-merge", "--no-local-val", "--ram-dir", str(ram),
        ])
        with mock.patch.object(hive, "score_checkpoint",
                               side_effect=self._stub_cycle_score()), \
                mock.patch.object(hive, "run_training_with_gpu_fallback") as train:
            rc = hive.run_cycle(args)
        self.assertNotEqual(rc, 0)
        train.assert_not_called()
        self.assertEqual(list(ram.glob("wubu_hive_replay_*")), [])
        with self.assertRaises(ValueError):
            hive.build_ram_replay_store("unit", [], 1024, ram_dir=str(ram))
        self.assertEqual(list(ram.glob("wubu_hive_replay_*")), [])

    def test_run_cycle_train_file_skips_replay_store(self) -> None:
        from unittest import mock

        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        _populate_hub(self.hub)
        repo = self._local_repo(with_replay=False)
        train_file = self.workdir / "train.txt"
        train_file.write_text("local training file line\n")
        work = self.workdir / "work"
        captured: dict[str, object] = {}

        def fake_train(stream_cmd, wubu_cmd, log_path):
            captured["stream_cmd"] = list(stream_cmd)
            return 1, False, ""

        args = hive.build_arg_parser().parse_args([
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(work), "--repo-root", str(repo),
            "--no-merge", "--no-local-val", "--train-file", str(train_file),
        ])
        with mock.patch.object(hive, "score_checkpoint",
                               side_effect=self._stub_cycle_score()), \
                mock.patch.object(hive, "build_ram_replay_store") as store, \
                mock.patch.object(hive, "run_training_with_gpu_fallback",
                                  side_effect=fake_train):
            rc = hive.run_cycle(args)
        self.assertEqual(rc, 5)
        store.assert_not_called()
        self.assertEqual(captured["stream_cmd"], ["cat", str(train_file)])

    def test_build_train_commands_preserves_checkpoint_ffn_act(self) -> None:
        args = SimpleNamespace(
            train_file=None, seed=1, max_bytes=1024, scheduler="drr",
            replay_ratio=0.1, quality_filter=False, dedup=False,
            doremi_weights="", steps=1, batch=1, workers=1, lr=1e-3,
            gpu_backend="auto", physics_scale="off", scale_check_every=0,
            scale_max_params=1024,
        )
        _, wubu_cmd = hive.build_train_commands(
            REPO_ROOT, "tester", "start.wubu", "out.wubu",
            self.workdir / "mix.json", self.workdir / "replay.txt",
            self.workdir / "offsets.json", args)
        self.assertNotIn("--ffn-act", wubu_cmd)

    def test_score_best_and_publish_cycle(self) -> None:
        _populate_hub(self.hub)
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "wubu_hive_node.py"),
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(self.workdir), "--no-train",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        report = json.loads((self.workdir / "cycle_report.json").read_text())
        self.assertIn("hermes", report["peers"])
        self.assertIn("grokbot", report["peers"])
        self.assertEqual(report["best"]["peer"], "hermes")
        self.assertLess(report["best"]["bpc"], 8.0)
        self.assertFalse(report["published"])

        # A candidate that cannot clear the required improvement delta must
        # never be published.
        text = self.workdir / "tiny.txt"
        text.write_text(("the quick brown fox jumps over the lazy dog. wubu hive test. " * 16)
                        + "\n")
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "wubu_hive_node.py"),
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(self.workdir), "--train-file", str(text),
            "--steps", "3", "--batch", "2", "--workers", "1", "--seed", "3",
            "--min-bpc-delta", "1000", "--no-merge",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        report = json.loads((self.workdir / "cycle_report.json").read_text())
        self.assertFalse(report["published"])
        self.assertFalse((self.hub / "peers" / "tester" / "wubu.wubu").exists())

        # Now train one chunk from the best checkpoint and publish it when it
        # beats the best union BPC on the same validation union.
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "wubu_hive_node.py"),
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(self.workdir), "--train-file", str(text),
            "--steps", "12", "--batch", "2", "--workers", "1", "--seed", "4",
            "--no-merge",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        report = json.loads((self.workdir / "cycle_report.json").read_text())
        self.assertTrue(report["published"])
        manifest = json.loads((self.hub / "peers" / "tester" / "manifest.json").read_text())
        self.assertEqual(manifest["node"], "tester")
        self.assertIn("per_domain_bpc", manifest)
        self.assertTrue((self.hub / "peers" / "tester" / "wubu.wubu").is_file())
        self.assertLessEqual(manifest["bpc"], report["best"]["bpc"])

    def test_mix_offsets_are_bounded_and_differentiated(self) -> None:
        off_a = hive.node_data_offset("hermes")
        off_b = hive.node_data_offset("grokbot")
        self.assertNotEqual(off_a, off_b)
        self.assertEqual(hive.node_data_offset("hermes"), off_a)
        # Offsets are a bounded hash slot, best-effort stream decorrelation --
        # not a guaranteed disjoint shard.
        self.assertGreaterEqual(off_a, 0)
        self.assertGreaterEqual(off_b, 0)
        self.assertLess(off_a, 256 * 500)
        self.assertLess(off_b, 256 * 500)
        self.assertEqual(hive.node_data_offset("hermes", slots=1, stride_rows=10), 0)
        mix_a = hive.default_mix_spec(off_a)
        mix_b = hive.default_mix_spec(off_b)
        self.assertTrue(mix_a and mix_a[0]["offset"] == off_a)
        self.assertNotEqual(mix_a[0]["offset"], mix_b[0]["offset"])

    def test_replay_store_sized_from_available_memory(self) -> None:
        self.assertGreater(hive.replay_store_size(8 * 1024**3, cap_bytes=10**6), 0)
        small = hive.replay_store_size(0)
        self.assertGreater(small, 0)
        src = self.workdir / "src.txt"
        src.write_bytes(b"abcdef\n" * 100)
        store = hive.build_ram_replay_store(
            "unit", [str(src)], 10 * 1024 * 1024, ram_dir=str(self.workdir))
        self.assertTrue(store.is_file())
        self.assertLessEqual(store.stat().st_size, src.stat().st_size)

    def test_same_shape_merge_produces_checkpoint(self) -> None:
        outer_bin = REPO_ROOT / "wubu_aether_outer"
        if not WUBU_BIN.is_file() or not outer_bin.is_file():
            self.skipTest("wubu_fast / wubu_aether_outer not built")
        _populate_hub(self.hub)
        hub = hive.HiveHub("unused/local", local_dir=str(self.hub))
        fetched = hive.fetch_peers(hub, self.workdir)
        union, domains = hive.build_union_validation(fetched, self.workdir)
        scored = []
        for peer, entry in fetched.items():
            for item in entry["checkpoints"]:
                scored.append(hive.score_checkpoint(
                    str(WUBU_BIN), item["path"], str(union), domains))
        scored.sort(key=lambda s: s["bpc"])
        best = scored[0]
        peers = scored[1:]
        self.assertEqual(len(peers), 1)
        self.assertEqual(best["shape"], peers[0]["shape"])
        out = self.workdir / "merged.wubu"
        report = hive.try_merge_same_shape(REPO_ROOT, best, peers, out)
        self.assertIsNotNone(report)
        self.assertTrue(out.is_file())
        self.assertEqual(hive.checkpoint_shape(out), best["shape"])

    def test_shell_wrapper_once_local_dir(self) -> None:
        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        _populate_hub(self.hub)
        cmd = [
            "bash", str(SCRIPT_SH), "--node", "tester",
            "--local-dir", str(self.hub), "--once", "--no-pull", "--no-build",
            "--no-train", "--work-dir", str(self.workdir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        self.assertTrue((self.workdir / "cycle_report.json").is_file())

    def test_same_shape_merge_wired_when_run_as_script(self) -> None:
        """The production entrypoint must resolve tools.gpu_cluster from repo root."""
        if not WUBU_BIN.is_file() or not (REPO_ROOT / "wubu_aether_outer").is_file():
            self.skipTest("wubu_fast / wubu_aether_outer not built")
        _populate_hub(self.hub)
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "wubu_hive_node.py"),
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(self.workdir), "--no-train",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                              cwd=str(self.workdir))
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        report = json.loads((self.workdir / "cycle_report.json").read_text())
        self.assertIn("bpc", report.get("merge", {}),
                      "same-shape merge was silently skipped when run as a script")

    def test_gpu_training_failure_falls_back_to_cpu(self) -> None:
        from unittest import mock

        log = self.workdir / "train.log"
        calls = []

        def fake_run(cmd, wubu_cmd, log_path):
            calls.append(list(wubu_cmd))
            if len(calls) == 1:
                with open(log_path, "ab") as handle:
                    handle.write(b"[WuBu CUDA] kernel launch error: an illegal "
                                 b"memory access was encountered\n")
                return 1
            return 0

        wubu_cmd = ["wubu_fast", "--gpu-backend", "auto", "--steps", "1"]
        with mock.patch.object(hive, "run_training", side_effect=fake_run):
            rc, fell_back, hint = hive.run_training_with_gpu_fallback(
                ["cat", "tiny.txt"], wubu_cmd, log)
        self.assertEqual(rc, 0)
        self.assertTrue(fell_back)
        self.assertIn("illegal memory", hint)
        self.assertEqual(calls[0][calls[0].index("--gpu-backend") + 1], "auto")
        self.assertEqual(calls[1][calls[1].index("--gpu-backend") + 1], "cpu")
        self.assertIn(b"retrying on CPU", log.read_bytes())

    def test_cpu_training_failure_does_not_retry(self) -> None:
        from unittest import mock

        log = self.workdir / "train_cpu.log"
        with mock.patch.object(hive, "run_training", return_value=1) as run:
            rc, fell_back, hint = hive.run_training_with_gpu_fallback(
                ["cat", "tiny.txt"], ["wubu_fast", "--gpu-backend", "cpu"], log)
        self.assertEqual(rc, 1)
        self.assertFalse(fell_back)
        self.assertEqual(hint, "")
        self.assertEqual(run.call_count, 1)

    def test_build_train_commands_doremi_weights_valid(self) -> None:
        """--doremi-weights must produce a parsable streaming command."""
        weights = self.workdir / "doremi.json"
        weights.write_text(json.dumps({"HuggingFaceFW/fineweb-edu": 0.5}) + "\n")
        mix = self.workdir / "mix.json"
        mix.write_text(json.dumps(hive.default_mix_spec(0)) + "\n")
        args = hive.build_arg_parser().parse_args([
            "--node", "tester", "--doremi-weights", str(weights),
        ])
        stream_cmd, _ = hive.build_train_commands(
            REPO_ROOT, "tester", "base.wubu", "out.wubu", mix,
            self.workdir / "replay.txt", self.workdir / "offsets.json", args)
        self.assertIn("--doremi-weights-file", stream_cmd)
        self.assertNotIn("--update-doremi-weights", stream_cmd)
        proc = subprocess.run(stream_cmd + ["--dry-run-mix", "4"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])

    def test_merge_adoption_updates_best_report(self) -> None:
        from unittest import mock

        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        _populate_hub(self.hub)
        merged_path = self.workdir / "merged.wubu"

        def fake_score(binary, ckpt, union, domains):
            ckpt_str = str(ckpt)
            if ckpt_str == str(merged_path):
                bpc = 4.0
            elif ckpt_str.endswith("hermes/wubu.wubu"):
                bpc = 5.0
            else:
                bpc = 6.0
            return {"bpc": bpc, "tokens": 64, "domains": {}, "shape": "shape-a",
                    "tokens_seen": 64, "sha256": Path(ckpt_str).name,
                    "checkpoint": ckpt_str}

        def fake_merge(repo_root, best, peers, out_path,
                       blend_mode="einstein", blend_alpha=0.5):
            self.assertEqual(blend_mode, "einstein")
            self.assertEqual(blend_alpha, 0.5)
            shutil.copyfile(best["checkpoint"], out_path)
            return {"kind": "outer"}

        args = hive.build_arg_parser().parse_args([
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(self.workdir), "--no-train", "--no-local-val",
        ])
        with mock.patch.object(hive, "score_checkpoint", side_effect=fake_score), \
                mock.patch.object(hive, "try_merge_same_shape", side_effect=fake_merge):
            rc = hive.run_cycle(args)
        self.assertEqual(rc, 0)
        report = json.loads((self.workdir / "cycle_report.json").read_text())
        self.assertTrue(report["best"].get("merge_adopted"))
        self.assertEqual(report["best"]["bpc"], 4.0)
        self.assertEqual(report["best"]["checkpoint"], str(merged_path))
        self.assertEqual(report["best"]["peer"], "merge:tester")

    def test_non_improvement_does_not_publish(self) -> None:
        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        _populate_hub(self.hub)
        text = self.workdir / "tiny.txt"
        text.write_text(("the quick brown fox jumps over the lazy dog. wubu hive test. " * 16)
                        + "\n")
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "wubu_hive_node.py"),
            "--node", "tester", "--local-dir", str(self.hub),
            "--work-dir", str(self.workdir), "--train-file", str(text),
            "--steps", "2", "--batch", "2", "--workers", "1", "--seed", "5",
            "--min-bpc-delta", "1000", "--no-merge",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        report = json.loads((self.workdir / "cycle_report.json").read_text())
        self.assertIsNotNone(report.get("candidate"))
        self.assertFalse(report["improved"])
        self.assertFalse(report["published"])
        self.assertFalse((self.hub / "peers" / "tester" / "wubu.wubu").exists())
        self.assertFalse((self.hub / "peers" / "tester" / "manifest.json").exists())


def _det_blob(size: int, seed: int = 0) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < size:
        out.extend(hashlib.sha256(f"{seed}:{ctr}".encode("ascii")).digest())
        ctr += 1
    return bytes(out[:size])


class HiveShardTest(unittest.TestCase):
    """G2 shard transport: Merkle manifest, rejection rate, resume bytes."""

    def setUp(self) -> None:
        if not WUBU_BIN.is_file():
            self.skipTest("wubu_fast not built")
        self.hub_dir = Path(tempfile.mkdtemp(prefix="shard_hub_"))
        self.work1 = Path(tempfile.mkdtemp(prefix="shard_work1_"))
        self.work2 = Path(tempfile.mkdtemp(prefix="shard_work2_"))
        self.ckpt = self.work1 / "wubu.wubu"
        self.ckpt.write_bytes(_det_blob(100000, seed=7))
        self.sha = hashlib.sha256(self.ckpt.read_bytes()).hexdigest()
        self.hub = hive.HiveHub("unused/local", local_dir=str(self.hub_dir))
        score = {
            "bpc": 4.5, "domains": {}, "tokens_seen": 100, "step": 1,
            "shape": "tiny", "sha256": self.sha, "bytes": self.ckpt.stat().st_size,
        }
        self.manifest = hive.publish_checkpoint(
            self.hub, "tester", str(self.ckpt), score, self.work1 / "val.txt",
            share_val=False, shard_bytes=30000, binary=str(WUBU_BIN))

    def tearDown(self) -> None:
        for path in (self.hub_dir, self.work1, self.work2):
            shutil.rmtree(path, ignore_errors=True)

    def test_manifest_has_ordered_shards_root_and_proofs(self) -> None:
        manifest = json.loads(
            (self.hub_dir / "peers" / "tester" / "manifest.json").read_text())
        self.assertEqual(manifest["shard_bytes"], 30000)
        self.assertEqual(manifest["shard_count"], 4)
        self.assertEqual(manifest["file_sha256"], self.sha)
        self.assertEqual(manifest["sha256"], self.sha)
        self.assertEqual([s["index"] for s in manifest["shards"]], [0, 1, 2, 3])
        for shard in manifest["shards"]:
            self.assertTrue(shard["key"].startswith("peers/tester/shards/"))
            self.assertTrue(shard["proof"])
        self.assertTrue(hive.verify_manifest_shards(manifest))
        self.assertEqual(manifest["shards"][0]["sha256"],
                         hashlib.sha256(
                             (self.hub_dir / manifest["shards"][0]["key"]).read_bytes()
                         ).hexdigest())
        # The Merkle root is the PennyChain binary tree over the leaf hexes.
        self.assertEqual(
            manifest["shard_merkle_root"],
            hive.shard_merkle_root([s["sha256"] for s in manifest["shards"]]))

    def test_fetch_reassembles_with_whole_file_sha_parity(self) -> None:
        fetched = hive.fetch_peers(self.hub, self.work2, binary=str(WUBU_BIN))
        entry = fetched["tester"]
        self.assertEqual(len(entry["checkpoints"]), 1)
        out = Path(entry["checkpoints"][0]["path"])
        self.assertTrue(out.is_file())
        self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), self.sha)
        self.assertEqual(entry["shards"]["shards_downloaded"], 4)
        self.assertEqual(entry["shards"]["shards_skipped"], 0)

    def test_interrupted_transfer_resumes_without_refetching_verified_shards(self) -> None:
        first = hive.fetch_peers(self.hub, self.work2, binary=str(WUBU_BIN))
        total_bytes = sum(int(s["bytes"]) for s in self.manifest["shards"])
        self.assertEqual(first["tester"]["shards"]["bytes_downloaded"], total_bytes)
        shard_keys = [s["key"] for s in self.manifest["shards"]]
        # Simulate an interrupted transfer: drop the final shard only.
        (self.work2 / shard_keys[-1]).unlink()
        again = hive.fetch_peers(self.hub, self.work2, binary=str(WUBU_BIN))
        stats = again["tester"]["shards"]
        self.assertEqual(stats["shards_skipped"], 3)
        self.assertEqual(stats["shards_downloaded"], 1)
        refetch_fraction = stats["bytes_downloaded"] / float(total_bytes)
        self.assertLessEqual(refetch_fraction, 0.5,
                             "resume must cut bytes re-fetched by >=50%")
        out = Path(again["tester"]["checkpoints"][0]["path"])
        self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), self.sha)

    def test_corrupted_shard_rejection_rate_is_one(self) -> None:
        shard_keys = [s["key"] for s in self.manifest["shards"]]
        rejected = 0
        for index, key in enumerate(shard_keys):
            hub_dir = self.hub_dir.parent / f"{self.hub_dir.name}_corrupt_{index}"
            if hub_dir.exists():
                shutil.rmtree(hub_dir, ignore_errors=True)
            shutil.copytree(self.hub_dir, hub_dir)
            try:
                victim = hub_dir / key
                raw = bytearray(victim.read_bytes())
                raw[0] ^= 0x5A
                victim.write_bytes(bytes(raw))
                hub = hive.HiveHub("unused/local", local_dir=str(hub_dir))
                work = Path(tempfile.mkdtemp(prefix="shard_corrupt_work_"))
                try:
                    fetched = hive.fetch_peers(hub, work, binary=str(WUBU_BIN))
                    if not fetched["tester"]["checkpoints"]:
                        rejected += 1
                finally:
                    shutil.rmtree(work, ignore_errors=True)
            finally:
                shutil.rmtree(hub_dir, ignore_errors=True)
        self.assertEqual(rejected, len(shard_keys))
        self.assertEqual(rejected / float(len(shard_keys)), 1.0)


class HubRepoConfigTest(unittest.TestCase):
    def test_default_hub_repo_from_config_and_env_override(self) -> None:
        configured = (REPO_ROOT / "config" / "hive_hub_repo").read_text(
            encoding="utf-8").strip()
        saved = os.environ.pop("WUBU_HF_REPO", None)
        try:
            self.assertEqual(hive.default_hub_repo(), configured)
            self.assertEqual(
                hive.build_arg_parser().parse_args(["--node", "t"]).repo, configured)
            os.environ["WUBU_HF_REPO"] = "owner/override"
            self.assertEqual(hive.default_hub_repo(), "owner/override")
        finally:
            os.environ.pop("WUBU_HF_REPO", None)
            if saved is not None:
                os.environ["WUBU_HF_REPO"] = saved


def _daemon_read_cfg_fields(cfg_path: Path) -> list[str]:
    """Run the daemon's embedded read_cfg() Python with a config file path."""
    script = (REPO_ROOT / "scripts" / "wubu_daemon.sh").read_text(encoding="utf-8")
    start = script.index("read_cfg() {")
    marker = script.index("<< 'PYEOF'", start)
    body_start = script.index("\n", marker) + 1
    body_end = script.index("\nPYEOF", body_start)
    code = script[body_start:body_end]
    proc = subprocess.run([sys.executable, "-", str(cfg_path), "1"],
                          input=code, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-500:])
    return proc.stdout.strip().split("|")


class DaemonDefaultTest(unittest.TestCase):
    def test_daemon_default_lr_is_one_e_minus_four(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="daemon_cfg_"))
        try:
            cfg = tmp / "cfg.json"
            fields = _daemon_read_cfg_fields(cfg)
            self.assertAlmostEqual(float(fields[3]), 1e-4, places=9)
            # An explicit config override is still honoured.
            cfg.write_text(json.dumps({"lr": 0.0008}) + "\n")
            fields = _daemon_read_cfg_fields(cfg)
            self.assertAlmostEqual(float(fields[3]), 8e-4, places=9)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_preflight_smoke_uses_lowered_lr_default(self) -> None:
        text = (REPO_ROOT / "scripts" / "wubu_launch_preflight.sh").read_text(
            encoding="utf-8")
        self.assertNotIn("--lr 0.0008", text)
        self.assertIn("--lr 0.0001", text)


if __name__ == "__main__":
    unittest.main()
