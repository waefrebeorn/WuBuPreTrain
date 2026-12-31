#!/usr/bin/env python3
"""Gate FK regressions: grown/shrunken checkpoint round-trip and all-designs migration.

A save with optimizer state triples the tensor count (weights + m + v); loading it
must restore every tensor (including the previously unexported curvature-router
and nested-SSM blocks), resume training, save and reload with finite loss.  A
legacy checkpoint whose saved config lacks designs must migrate to the all-on
defaults on resume, including the learned nest transition.
"""

from __future__ import annotations

import importlib.util
import os
import re
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "wubu_ckpt_tool", REPO_ROOT / "scripts" / "wubu_ckpt_tool.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()


def _patch_u32_kv(raw: bytes, key: str, value: int) -> bytes:
    """Rewrite one U32 KV value and re-sign the header + KV section CRC."""
    header = raw[: TOOL.HEADER_SIZE]
    (n_kv,) = struct.unpack_from("<I", header, 8)
    payload = bytearray(raw[TOOL.HEADER_SIZE :])
    pos = 0
    target_off = None
    section_off = None
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        name = bytes(payload[pos : pos + klen]).decode("utf-8")
        pos += klen
        vtype, vlen = struct.unpack_from("<II", payload, pos)
        pos += 8
        if name == key:
            if vtype != TOOL.KV_U32 or vlen != 4:
                raise AssertionError(f"{key} is not U32")
            target_off = pos
        if name == "section_table":
            section_off = pos
        pos += vlen
    if target_off is None or section_off is None:
        raise AssertionError(f"missing KV {key} or section_table")
    struct.pack_into("<I", payload, target_off, value)
    struct.pack_into(
        "<I", payload, section_off + 40, TOOL.crc32c(bytes(payload[:section_off]))
    )
    hdr = bytearray(header)
    zero = bytes(hdr[:48]) + b"\x00" * 8
    cksum = TOOL.fnv1a_64_update(TOOL.FNV_OFFSET, zero)
    cksum = TOOL.fnv1a_64_update(cksum, bytes(payload))
    struct.pack_into("<Q", hdr, 48, cksum)
    return bytes(hdr) + bytes(payload)


def _run(binary: str, args: list[str], timeout: int = 240):
    return subprocess.run(
        [binary, *args], capture_output=True, text=True, timeout=timeout
    )


def _full_load(log: str, expected: int) -> bool:
    pattern = rf"loaded {expected}/{expected} tensors, 0 newly initialized"
    return re.search(pattern, log) is not None and "skipped" not in log


class CheckpointGrowMigrateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = os.environ.get("WUBU_FAST_BIN", str(REPO_ROOT / "wubu_fast"))
        if not os.path.isfile(cls.binary):
            raise unittest.SkipTest(f"wubu_fast not built at {cls.binary}")
        cls.tmp = tempfile.TemporaryDirectory(prefix="wubu_ckpt_grow_")
        cls.dir = Path(cls.tmp.name)
        cls.train = cls.dir / "tiny.txt"
        lines = [
            f"checkpoint grow fixture line {i} alpha beta gamma delta" for i in range(12)
        ]
        cls.train.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cls.common = [
            "--train",
            str(cls.train),
            "--batch",
            "2",
            "--workers",
            "1",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--n-heads",
            "2",
            "--ff",
            "32",
            "--ctx-len",
            "64",
            "--vocab-size",
            "256",
            "--seed",
            "1",
            "--lr",
            "0.0008",
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _steps(self, name: str, extra: list[str]):
        return _run(self.binary, self.common + extra)

    def test_grow_shrink_round_trip_with_optimizer(self):
        shrunk = str(self.dir / "shrunk.wubu")
        grown = str(self.dir / "grown.wubu")
        resaved = str(self.dir / "resaved.wubu")
        val = str(self.train)

        cp = self._steps("shrunk", ["--steps", "1", "--save", shrunk])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info_shrunk = TOOL.parse_wubu_checkpoint(shrunk)
        self.assertTrue(info_shrunk["healthy"])
        weight_tensors = info_shrunk["n_tensors"]

        ev = _run(self.binary, ["--eval", shrunk, "--val", val])
        self.assertEqual(ev.returncode, 0, ev.stderr[-2000:])
        self.assertTrue(_full_load(ev.stderr + ev.stdout, weight_tensors), ev.stderr[-2000:])

        cp = self._steps(
            "grown",
            ["--resume", shrunk, "--steps", "1", "--save-opt", "--save", grown],
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        self.assertNotIn("nan", (cp.stdout + cp.stderr).lower())
        info_grown = TOOL.parse_wubu_checkpoint(grown)
        self.assertTrue(info_grown["healthy"])
        self.assertEqual(info_grown["n_tensors"], 3 * weight_tensors)

        ev = _run(self.binary, ["--eval", grown, "--val", val])
        self.assertEqual(ev.returncode, 0, ev.stderr[-2000:])
        self.assertTrue(_full_load(ev.stderr + ev.stdout, weight_tensors), ev.stderr[-2000:])

        cp = self._steps(
            "resaved",
            ["--resume", grown, "--steps", "1", "--save-opt", "--save", resaved],
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        self.assertNotIn("nan", (cp.stdout + cp.stderr).lower())
        ev = _run(self.binary, ["--eval", resaved, "--val", val])
        self.assertEqual(ev.returncode, 0, ev.stderr[-2000:])
        self.assertIn("OVERALL val", ev.stdout + ev.stderr)

    def test_resume_migrates_legacy_config_to_all_designs(self):
        legacy = str(self.dir / "legacy.wubu")
        migrated = str(self.dir / "migrated.wubu")
        val = str(self.train)

        cp = self._steps(
            "legacy", ["--steps", "1", "--nested-balls", "1", "--save", legacy]
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(legacy)
        self.assertEqual(info["kv"].get("nested_balls"), 1)

        raw = Path(legacy).read_bytes()
        patched = _patch_u32_kv(raw, "nest_transition", 0)
        Path(legacy).write_bytes(patched)
        info = TOOL.parse_wubu_checkpoint(legacy)
        self.assertTrue(info["healthy"])
        self.assertEqual(info["kv"].get("nest_transition"), 0)

        cp = self._steps(
            "migrated",
            [
                "--resume",
                legacy,
                "--steps",
                "1",
                "--save-opt",
                "--save",
                migrated,
            ],
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        self.assertIn("migrated resumed checkpoint", cp.stderr + cp.stdout)
        info = TOOL.parse_wubu_checkpoint(migrated)
        self.assertTrue(info["healthy"])
        self.assertEqual(info["kv"].get("curv_router"), 2)
        self.assertEqual(info["kv"].get("nest_transition"), 1)
        self.assertEqual(info["kv"].get("nested_balls"), 2)
        self.assertNotEqual(info["kv"].get("ssm_mask"), 0)
        self.assertEqual(info["kv"].get("product_head_split"), 1)
        self.assertEqual(info["kv"].get("lorentz_readout"), 1)
        self.assertEqual(info["kv"].get("layer_transport"), 1)
        ev = _run(self.binary, ["--eval", migrated, "--val", val])
        self.assertEqual(ev.returncode, 0, ev.stderr[-2000:])
        self.assertIn("OVERALL val", ev.stdout + ev.stderr)


if __name__ == "__main__":
    unittest.main()
