"""Contract tests for the geodesic/Einstein midpoint blend in wubu_aether_outer.

The blend must not silently drop the outer contract it replaced: the pool
weights (--delta WEIGHT), --staleness-decay, --outer-lr, --momentum with
--velocity-in/--velocity-out, and --consensus-blend all have to change the
merged parameters, and the JSON metrics have to be like-for-like with the
arithmetic aether_sync path.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WUBU_BIN = REPO_ROOT / "wubu_fast"
OUTER_BIN = REPO_ROOT / "wubu_aether_outer"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wubu_hive_node as hive  # noqa: E402


def _payload_digest(path: Path) -> str:
    """Digest of the tensor payload of a .wubu checkpoint (header excluded)."""
    with open(path, "rb") as handle:
        raw = handle.read(hive.CKPT_HEADER_SIZE)
        (_, n_kv, *_rest) = struct.unpack(hive.CKPT_HEADER_FMT, raw)
        for _ in range(n_kv):
            (klen,) = struct.unpack("<I", handle.read(4))
            handle.read(klen)
            _vtype, vlen = struct.unpack("<II", handle.read(8))
            handle.read(vlen)
        return hashlib.sha256(handle.read()).hexdigest()


def _train_tiny(path: Path, steps: int, seed: int) -> None:
    text = path.with_suffix(".txt")
    text.write_text(("the quick brown fox jumps over the lazy dog. wubu merge. " * 16)
                    + "\n")
    cmd = [
        str(WUBU_BIN), "--train", str(text), "--steps", str(steps),
        "--batch", "2", "--workers", "1", "--d-model", "16", "--n-layers", "1",
        "--n-heads", "2", "--ff", "32", "--ctx-len", "64", "--vocab-size", "256",
        "--seed", str(seed), "--save", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not path.is_file():
        raise RuntimeError(f"tiny train failed: {proc.stderr[-400:]}")


class AetherOuterBlendContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not WUBU_BIN.is_file() or not OUTER_BIN.is_file():
            raise unittest.SkipTest("wubu_fast / wubu_aether_outer not built")
        cls.workdir = Path(tempfile.mkdtemp(prefix="outer_blend_"))
        cls.base = cls.workdir / "base.wubu"
        cls.peer = cls.workdir / "peer.wubu"
        cls.peer2 = cls.workdir / "peer2.wubu"
        _train_tiny(cls.base, steps=6, seed=1)
        _train_tiny(cls.peer, steps=2, seed=2)
        _train_tiny(cls.peer2, steps=4, seed=3)
        if _payload_digest(cls.base) == _payload_digest(cls.peer):
            raise RuntimeError("tiny checkpoints are identical")
        cls.base_digest = _payload_digest(cls.base)
        cls.peer_digest = _payload_digest(cls.peer)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.workdir, ignore_errors=True)

    def _run(self, name: str, *extra: str) -> tuple[str, dict]:
        # curvature 1e-8 keeps the ball clamp from saturating the update at
        # these checkpoint weights, so the contract flags stay measurable.
        out = self.workdir / f"{name}.wubu"
        report = self.workdir / f"{name}.json"
        cmd = [
            str(OUTER_BIN),
            "--base", str(self.base),
            "--out", str(out),
            "--delta", f"{self.peer},1.0,0",
            "--blend-mode", "einstein",
            "--json-out", str(report),
            "--max-update-ratio", "1000",
            "--max-delta-ratio", "1000",
            *extra,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
        return _payload_digest(out), json.loads(report.read_text())

    def test_default_blend_is_the_midpoint_target(self) -> None:
        digest, doc = self._run("default")
        self.assertEqual(doc["blend_mode_name"], "einstein")
        self.assertEqual(doc["accepted"], 1)
        self.assertGreater(doc["blend_geodesic_groups"], 0)
        self.assertNotEqual(digest, self.base_digest)
        self.assertNotEqual(digest, self.peer_digest)
        arith, _ = self._run("arith", "--blend-mode", "arithmetic")
        self.assertNotEqual(digest, arith)

    def test_outer_lr_scales_the_blend(self) -> None:
        quarter, _ = self._run("lr025", "--outer-lr", "0.25")
        full, _ = self._run("lr1", "--outer-lr", "1.0")
        self.assertNotEqual(quarter, full)
        self.assertNotEqual(quarter, self.base_digest)
        self.assertNotEqual(full, self.base_digest)

    def test_momentum_and_velocity_roundtrip(self) -> None:
        vel_path = self.workdir / "vel.bin"
        one, _ = self._run("mom1", "--momentum", "0.5",
                           "--velocity-out", str(vel_path))
        self.assertTrue(vel_path.is_file(), "blend mode must write --velocity-out")
        raw = vel_path.read_bytes()
        (dim,) = struct.unpack("<Q", raw[8:16])
        self.assertEqual(len(raw), 16 + 8 * dim)
        plain, _ = self._run("mom_plain")
        self.assertNotEqual(one, plain)
        two, _ = self._run("mom2", "--momentum", "0.5",
                           "--velocity-in", str(vel_path),
                           "--velocity-out", str(self.workdir / "vel2.bin"))
        repeat, _ = self._run("mom2_repeat", "--momentum", "0.5")
        self.assertNotEqual(two, repeat)
        self.assertNotEqual(two, one)
        self.assertNotEqual(two, plain)

    def test_consensus_blend_changes_the_update(self) -> None:
        plain, _ = self._run("cons0")
        cons, _ = self._run("cons1", "--consensus-blend", "0.5")
        self.assertNotEqual(plain, cons)

    def _run_weighted(self, name: str, deltas: list[str],
                      *extra: str) -> tuple[str, dict]:
        out = self.workdir / f"{name}.wubu"
        report = self.workdir / f"{name}.json"
        cmd = [str(OUTER_BIN), "--base", str(self.base), "--out", str(out),
               "--blend-mode", "einstein", "--json-out", str(report),
               "--max-update-ratio", "1000", "--max-delta-ratio", "1000",
               *extra]
        for spec in deltas:
            cmd.extend(["--delta", spec])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
        return _payload_digest(out), json.loads(report.read_text())

    def test_delta_weight_changes_the_blend(self) -> None:
        equal, equal_doc = self._run_weighted(
            "w-equal", [f"{self.peer},1.0,0", f"{self.peer2},1.0,0"])
        heavy, heavy_doc = self._run_weighted(
            "w-heavy", [f"{self.peer},1.0,0", f"{self.peer2},4.0,0"])
        self.assertAlmostEqual(equal_doc["effective_weight_sum"], 2.0, places=9)
        self.assertAlmostEqual(heavy_doc["effective_weight_sum"], 5.0, places=9)
        self.assertNotEqual(equal, heavy)

    def test_staleness_decay_downweights_a_stale_delta(self) -> None:
        fresh, fresh_doc = self._run_weighted(
            "s-fresh", [f"{self.peer},1.0,0", f"{self.peer2},1.0,0"])
        stale, stale_doc = self._run_weighted(
            "s-stale", [f"{self.peer},1.0,1", f"{self.peer2},1.0,0"],
            "--staleness-decay", "1.0")
        self.assertAlmostEqual(fresh_doc["effective_weight_sum"], 2.0, places=9)
        self.assertAlmostEqual(stale_doc["effective_weight_sum"], 1.5, places=9)
        self.assertNotEqual(fresh, stale)

    def test_metrics_are_like_for_like_with_arithmetic(self) -> None:
        ein, ein_doc = self._run("m-ein")
        ari, ari_doc = self._run("m-ari", "--blend-mode", "arithmetic")
        self.assertNotEqual(ein, ari)
        self.assertEqual(ein_doc["active_pools"], ari_doc["active_pools"])
        self.assertEqual(ein_doc["accepted"], ari_doc["accepted"])
        self.assertEqual(ein_doc["accepted"], ein_doc["active_pools"])
        self.assertAlmostEqual(ein_doc["effective_weight_sum"],
                               ari_doc["effective_weight_sum"], places=9)
        self.assertGreater(ein_doc["effective_weight_sum"], 0.0)
        self.assertAlmostEqual(ein_doc["mean_geodesic_delta"],
                               ari_doc["mean_geodesic_delta"], places=6)
        self.assertGreater(ein_doc["mean_geodesic_delta"], 0.0)
        self.assertGreater(ein_doc["momentum_norm"], 0.0)
        self.assertGreater(ari_doc["momentum_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
