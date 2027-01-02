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
    return _patch_kv(raw, key, struct.pack("<I", value))


def _patch_u64_kv(raw: bytes, key: str, value: int) -> bytes:
    """Rewrite one U64 KV value and re-sign the header + KV section CRC."""
    return _patch_kv(raw, key, struct.pack("<Q", value))


def _patch_kv(raw: bytes, key: str, value: bytes) -> bytes:
    """Rewrite one KV value (same byte length) and re-sign header + KV CRC."""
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
            if vlen != len(value):
                raise AssertionError(f"{key} has vlen {vlen}, len(value) {len(value)}")
            target_off = pos
        if name == "section_table":
            section_off = pos
        pos += vlen
    if target_off is None:
        raise AssertionError(f"missing KV {key}")
    payload[target_off : target_off + len(value)] = value
    if section_off is not None:
        # The section table is a later KV in insertion order; rewriting an
        # earlier value keeps every byte offset intact, so only its KV CRC moves.
        struct.pack_into(
            "<I", payload, section_off + 40, TOOL.crc32c(bytes(payload[:section_off]))
        )
    hdr = bytearray(header)
    zero = bytes(hdr[:48]) + b"\x00" * 8
    cksum = TOOL.fnv1a_64_update(TOOL.FNV_OFFSET, zero)
    cksum = TOOL.fnv1a_64_update(cksum, bytes(payload))
    struct.pack_into("<Q", hdr, 48, cksum)
    return bytes(hdr) + bytes(payload)


def _fnv1a(h: int, data: bytes) -> int:
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _pre_aux_fingerprint(kv_raw: list[dict]) -> int:
    """Python mirror of wubu_config_fingerprint_pre_aux (ball hops that joined
    the fingerprint before the entail/ball-infonce/ball-flow auxiliary blocks)."""
    vals = {entry["key"]: entry["value"] for entry in kv_raw}

    def u32(name: str) -> int:
        return struct.unpack("<I", vals[name])[0]

    def f32(name: str) -> float:
        return struct.unpack("<f", vals[name])[0]

    h = 14695981039346656037
    for name in (
        "n_layers", "d_model", "n_heads", "d_ff", "vocab_size", "ctx_len",
        "n_loops", "euclidean_mode", "attn_window",
    ):
        h = _fnv1a(h, struct.pack("<I", u32(name)))
    for name in ("ball_hops", "ball_hop_window"):
        h = _fnv1a(h, struct.pack("<I", u32(name)))
    for name in ("ball_hop_tau", "ball_hop_geo"):
        h = _fnv1a(h, struct.pack("<f", f32(name)))
    for name in (
        "delta_mem", "delta_rank", "mtp_steps", "mtp_tie_head", "mtp_seq",
        "ngram_buckets", "patch_size", "mla_rank", "mla_rope_dim", "ssm_mask",
    ):
        h = _fnv1a(h, struct.pack("<I", u32(name)))
    if u32("nested_balls") > 1:
        h = _fnv1a(h, struct.pack("<I", u32("nested_balls")))
    if u32("patch_mode") != 0:
        h = _fnv1a(h, struct.pack("<I", u32("patch_mode")))
        h = _fnv1a(h, struct.pack("<I", u32("patch_max_bytes")))
    if f32("patch_ctx_scale") > 0.0:
        h = _fnv1a(h, struct.pack("<f", f32("patch_ctx_scale")))
    if u32("curv_moe_experts") > 0:
        for name in ("curv_moe_experts", "curv_moe_topk", "curv_moe_euclid"):
            h = _fnv1a(h, struct.pack("<I", u32(name)))
    if u32("lorentz_readout") != 0:
        h = _fnv1a(h, struct.pack("<I", u32("lorentz_readout")))
        h = _fnv1a(h, struct.pack("<f", f32("lorentz_curv")))
    if (f32("shell_scale") != 1.0 or f32("shell_spread_lambda") > 0.0
            or u32("shell_schedule_warmup") != 0 or f32("shell_schedule_decay") > 0.0):
        h = _fnv1a(h, struct.pack("<f", f32("shell_scale")))
        h = _fnv1a(h, struct.pack("<f", f32("shell_spread_lambda")))
        h = _fnv1a(h, struct.pack("<I", u32("shell_schedule_warmup")))
        h = _fnv1a(h, struct.pack("<f", f32("shell_schedule_decay")))
    return h


def _pre_hops_fingerprint(kv_raw: list[dict]) -> int:
    """Python mirror of wubu_config_fingerprint_pre_hops (pre ball_hops fields)."""
    vals = {entry["key"]: entry["value"] for entry in kv_raw}

    def u32(name: str) -> int:
        return struct.unpack("<I", vals[name])[0]

    def f32(name: str) -> float:
        return struct.unpack("<f", vals[name])[0]

    h = 14695981039346656037
    for name in (
        "n_layers", "d_model", "n_heads", "d_ff", "vocab_size", "ctx_len",
        "n_loops", "euclidean_mode", "attn_window", "delta_mem", "delta_rank",
        "mtp_steps", "mtp_tie_head", "mtp_seq", "ngram_buckets", "patch_size",
        "mla_rank", "mla_rope_dim", "ssm_mask",
    ):
        h = _fnv1a(h, struct.pack("<I", u32(name)))
    if u32("nested_balls") > 1:
        h = _fnv1a(h, struct.pack("<I", u32("nested_balls")))
    if u32("patch_mode") != 0:
        h = _fnv1a(h, struct.pack("<I", u32("patch_mode")))
        h = _fnv1a(h, struct.pack("<I", u32("patch_max_bytes")))
    if f32("patch_ctx_scale") > 0.0:
        h = _fnv1a(h, struct.pack("<f", f32("patch_ctx_scale")))
    if u32("curv_moe_experts") > 0:
        for name in ("curv_moe_experts", "curv_moe_topk", "curv_moe_euclid"):
            h = _fnv1a(h, struct.pack("<I", u32(name)))
    if u32("lorentz_readout") != 0:
        h = _fnv1a(h, struct.pack("<I", u32("lorentz_readout")))
        h = _fnv1a(h, struct.pack("<f", f32("lorentz_curv")))
    if (f32("shell_scale") != 1.0 or f32("shell_spread_lambda") > 0.0
            or u32("shell_schedule_warmup") != 0 or f32("shell_schedule_decay") > 0.0):
        h = _fnv1a(h, struct.pack("<f", f32("shell_scale")))
        h = _fnv1a(h, struct.pack("<f", f32("shell_spread_lambda")))
        h = _fnv1a(h, struct.pack("<I", u32("shell_schedule_warmup")))
        h = _fnv1a(h, struct.pack("<f", f32("shell_schedule_decay")))
    return h


def _pre_aux_losses_fingerprint(kv_raw: list[dict]) -> int:
    """Python mirror of wubu_config_fingerprint_pre_aux_losses.

    This is the fingerprint layout from after the ball-hop fields joined but
    before entailment-cone / ball-infonce / ball-flow joined.
    """
    vals = {entry["key"]: entry["value"] for entry in kv_raw}

    def u32(name: str) -> int:
        return struct.unpack("<I", vals[name])[0]

    def f32(name: str) -> float:
        return struct.unpack("<f", vals[name])[0]

    h = 14695981039346656037
    for name in (
        "n_layers", "d_model", "n_heads", "d_ff", "vocab_size", "ctx_len",
        "n_loops", "euclidean_mode", "attn_window",
    ):
        h = _fnv1a(h, struct.pack("<I", u32(name)))
    h = _fnv1a(h, struct.pack("<I", u32("ball_hops")))
    h = _fnv1a(h, struct.pack("<I", u32("ball_hop_window")))
    h = _fnv1a(h, struct.pack("<f", f32("ball_hop_tau")))
    h = _fnv1a(h, struct.pack("<f", f32("ball_hop_geo")))
    for name in (
        "delta_mem", "delta_rank", "mtp_steps", "mtp_tie_head", "mtp_seq",
        "ngram_buckets", "patch_size", "mla_rank", "mla_rope_dim", "ssm_mask",
    ):
        h = _fnv1a(h, struct.pack("<I", u32(name)))
    if u32("nested_balls") > 1:
        h = _fnv1a(h, struct.pack("<I", u32("nested_balls")))
    if u32("patch_mode") != 0:
        h = _fnv1a(h, struct.pack("<I", u32("patch_mode")))
        h = _fnv1a(h, struct.pack("<I", u32("patch_max_bytes")))
    if f32("patch_ctx_scale") > 0.0:
        h = _fnv1a(h, struct.pack("<f", f32("patch_ctx_scale")))
    if u32("curv_moe_experts") > 0:
        for name in ("curv_moe_experts", "curv_moe_topk", "curv_moe_euclid"):
            h = _fnv1a(h, struct.pack("<I", u32(name)))
    if u32("lorentz_readout") != 0:
        h = _fnv1a(h, struct.pack("<I", u32("lorentz_readout")))
        h = _fnv1a(h, struct.pack("<f", f32("lorentz_curv")))
    if (f32("shell_scale") != 1.0 or f32("shell_spread_lambda") > 0.0
            or u32("shell_schedule_warmup") != 0 or f32("shell_schedule_decay") > 0.0):
        h = _fnv1a(h, struct.pack("<f", f32("shell_scale")))
        h = _fnv1a(h, struct.pack("<f", f32("shell_spread_lambda")))
        h = _fnv1a(h, struct.pack("<I", u32("shell_schedule_warmup")))
        h = _fnv1a(h, struct.pack("<f", f32("shell_schedule_decay")))
    return h


_DROP_TENSOR_KEYS = {
    "tensor_descriptors",
    "tensor_descriptor_count",
    "tensor_descriptor_bytes",
    "tensor_descriptor_crc32c",
    "quantization",
    "section_table",
    "tensor_manifest_fnv1a",
    "crc32c_tensors",
    "file_size_bytes",
}


def _rewrite_without_tensors(raw: bytes, should_drop, drop_kv=()) -> bytes:
    """Independently parse a .wubu file and rebuild it without matching tensors.

    This reads the raw header/KV/tensor records instead of going through the C
    exporter, so a missing export cannot hide behind collect_model_tensors().
    """
    (
        magic,
        n_kv,
        n_tensors,
        step,
        tokens_seen,
        best_val_bpc,
        last_train_loss,
        _cksum,
    ) = struct.unpack_from(TOOL.HEADER_FMT, raw, 0)
    payload = raw[TOOL.HEADER_SIZE :]
    pos = 0
    kvs = []
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        key = payload[pos : pos + klen].decode("utf-8")
        pos += klen
        vtype, vlen = struct.unpack_from("<II", payload, pos)
        pos += 8
        value = bytes(payload[pos : pos + vlen])
        pos += vlen
        kvs.append((key, vtype, value))
    tensors = []
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        name = payload[pos : pos + nlen].decode("utf-8")
        pos += nlen
        (nel,) = struct.unpack_from("<Q", payload, pos)
        pos += 8
        nbytes = nel * 4
        data = bytes(payload[pos : pos + nbytes])
        pos += nbytes
        tensors.append((name, nel, data))
    if pos != len(payload):
        raise AssertionError("trailing bytes while parsing checkpoint")

    kept = [t for t in tensors if not should_drop(t[0])]
    new_kvs = [kv for kv in kvs if kv[0] not in _DROP_TENSOR_KEYS and kv[0] not in drop_kv]
    body = bytearray()
    for key, vtype, value in new_kvs:
        kb = key.encode("utf-8")
        body += struct.pack("<I", len(kb)) + kb
        body += struct.pack("<II", vtype, len(value)) + value
    for name, nel, data in kept:
        nb = name.encode("utf-8")
        body += struct.pack("<I", len(nb)) + nb + struct.pack("<Q", nel) + data
    hdr_zero = struct.pack(
        TOOL.HEADER_FMT,
        magic,
        len(new_kvs),
        len(kept),
        step,
        tokens_seen,
        best_val_bpc,
        last_train_loss,
        0,
    )
    cksum = TOOL.fnv1a_64_update(TOOL.FNV_OFFSET, hdr_zero)
    cksum = TOOL.fnv1a_64_update(cksum, bytes(body))
    hdr = struct.pack(
        TOOL.HEADER_FMT,
        magic,
        len(new_kvs),
        len(kept),
        step,
        tokens_seen,
        best_val_bpc,
        last_train_loss,
        cksum,
    )
    return hdr + bytes(body)


def _is_opt_name(name: str) -> bool:
    return name.startswith("opt.m.") or name.startswith("opt.v.")


def _is_per_layer_block(name: str) -> bool:
    base = name
    for prefix in ("opt.m.", "opt.v."):
        if base.startswith(prefix):
            base = base[len(prefix) :]
    return base.endswith((".curv_router", ".ssm.nested_curv", ".ssm.nested_gate"))


def _weight_tensor_names(info: dict) -> list[str]:
    return [t["name"] for t in info["tensors"] if not _is_opt_name(t["name"])]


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
        weight_tensors = len(_weight_tensor_names(info_shrunk))
        # Independent of the C exporter: the per-layer blocks must be present.
        shrunk_names = {t["name"] for t in info_shrunk["tensors"]}
        for block in ("L0.curv_router", "L0.ssm.nested_curv", "L0.ssm.nested_gate"):
            self.assertIn(block, shrunk_names)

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
        grown_weights = _weight_tensor_names(info_grown)
        self.assertEqual(len(grown_weights), weight_tensors)
        self.assertEqual(info_grown["n_tensors"], 3 * len(grown_weights))
        grown_names = {t["name"] for t in info_grown["tensors"]}
        for block in ("L0.curv_router", "L0.ssm.nested_curv", "L0.ssm.nested_gate"):
            for name in (block, f"opt.m.{block}", f"opt.v.{block}"):
                self.assertIn(name, grown_names)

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

    def test_product_head_split_zero_override_resets_checkpoint(self):
        """--product-head-split 0 must reset a checkpoint-stored non-zero split.

        The old guard only applied the override when the parsed value was
        non-zero, so the baseline arm silently inherited the split arm value.
        """
        split_ckpt = str(self.dir / "split.wubu")
        reset_ckpt = str(self.dir / "split_reset.wubu")
        cp = self._steps(
            "split_save", ["--steps", "1", "--product-head-split", "2", "--save", split_ckpt]
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(split_ckpt)
        self.assertEqual(info["kv"].get("product_head_split"), 2)

        cp = self._steps(
            "split_reset",
            [
                "--resume", split_ckpt, "--steps", "1",
                "--product-head-split", "0", "--save-opt", "--save", reset_ckpt,
            ],
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(reset_ckpt)
        self.assertTrue(info["healthy"])
        self.assertEqual(info["kv"].get("product_head_split"), 0)

    def test_product_euc_curv_cli_round_trip(self):
        """The Euclidean head curvature is configurable and stored in the KV."""
        ckpt = str(self.dir / "euc_curv.wubu")
        cp = self._steps(
            "euc_curv",
            [
                "--steps", "1", "--product-head-split", "2",
                "--product-euc-curv", "0.25", "--save", ckpt,
            ],
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(ckpt)
        self.assertTrue(info["healthy"])
        self.assertEqual(info["kv"].get("product_head_split"), 2)
        self.assertAlmostEqual(info["kv"].get("product_euc_curv"), 0.25, places=6)

    def test_eval_accepts_pre_hops_fingerprint_checkpoint(self):
        """An eval-only load of a checkpoint saved before ball_hops joined the
        config fingerprint must load instead of failing closed with -6."""
        legacy = str(self.dir / "pre_hops.wubu")
        val = str(self.train)
        cp = self._steps("pre_hops_save", ["--steps", "1", "--save", legacy])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(legacy)
        pre_hops = _pre_hops_fingerprint(info["_kv_raw"])
        patched = _patch_u64_kv(Path(legacy).read_bytes(), "cfg_hash", pre_hops)
        Path(legacy).write_bytes(patched)
        info = TOOL.parse_wubu_checkpoint(legacy)
        self.assertTrue(info["healthy"])
        self.assertEqual(info["kv"].get("cfg_hash"), f"0x{pre_hops:016x}")
        ev = _run(self.binary, ["--eval", legacy, "--val", val])
        self.assertEqual(ev.returncode, 0, (ev.stdout + ev.stderr)[-2000:])
        self.assertIn("OVERALL val", ev.stdout + ev.stderr)

    def test_eval_accepts_pre_aux_fingerprint_checkpoint(self):
        """A checkpoint saved with ball hops but before the auxiliary-loss
        blocks joined the fingerprint still loads (archived live checkpoints)."""
        legacy = str(self.dir / "pre_aux_src.wubu")
        pre_aux = str(self.dir / "pre_aux.wubu")
        cp = self._steps("pre_aux_save", ["--steps", "1", "--save", legacy])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(legacy)
        self.assertTrue(info["healthy"], info["errors"])
        pre_aux_hash = _pre_aux_fingerprint(info["_kv_raw"])
        Path(pre_aux).write_bytes(
            _patch_u64_kv(Path(legacy).read_bytes(), "cfg_hash", pre_aux_hash)
        )
        ev = _run(self.binary, ["--eval", pre_aux, "--val", str(self.train)])
        self.assertEqual(ev.returncode, 0, (ev.stdout + ev.stderr)[-2000:])
        self.assertIn("OVERALL val", ev.stdout + ev.stderr)

    def test_eval_accepts_pre_shell_fingerprint_checkpoint(self):
        """Archived pre-hops checkpoints also predate the shell-ladder KVs; the
        all-on shell defaults must not perturb the legacy fingerprint."""
        legacy = str(self.dir / "pre_shell_src.wubu")
        pre_shell = str(self.dir / "pre_shell.wubu")
        cp = self._steps("pre_shell_save", ["--steps", "1", "--save", legacy])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info = TOOL.parse_wubu_checkpoint(legacy)
        self.assertTrue(info["healthy"], info["errors"])
        shell_defaults = {
            "shell_scale": struct.pack("<f", 1.0),
            "shell_spread_lambda": struct.pack("<f", 0.0),
            "shell_schedule_warmup": struct.pack("<I", 0),
            "shell_schedule_decay": struct.pack("<f", 0.0),
        }
        kv_no_shell = []
        for entry in info["_kv_raw"]:
            patched = dict(entry)
            if patched["key"] in shell_defaults:
                patched["value"] = shell_defaults[patched["key"]]
            kv_no_shell.append(patched)
        pre_hops = _pre_hops_fingerprint(kv_no_shell)
        stripped = _rewrite_without_tensors(
            Path(legacy).read_bytes(), lambda _name: False, set(shell_defaults)
        )
        Path(pre_shell).write_bytes(_patch_u64_kv(stripped, "cfg_hash", pre_hops))
        info_shell = TOOL.parse_wubu_checkpoint(pre_shell)
        self.assertTrue(info_shell["healthy"], info_shell["errors"])
        self.assertNotIn("shell_scale", info_shell["kv"])
        ev = _run(self.binary, ["--eval", pre_shell, "--val", str(self.train)])
        self.assertEqual(ev.returncode, 0, (ev.stdout + ev.stderr)[-2000:])
        self.assertIn("OVERALL val", ev.stdout + ev.stderr)

    def test_legacy_missing_per_layer_blocks_warm_start(self):
        grown = str(self.dir / "legacy_src_grown.wubu")
        legacy = str(self.dir / "legacy_missing_blocks.wubu")
        restored = str(self.dir / "legacy_restored.wubu")
        cp = self._steps("legacy_src", ["--steps", "1", "--save-opt", "--save", grown])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        info_full = TOOL.parse_wubu_checkpoint(grown)
        self.assertTrue(info_full["healthy"])

        legacy_raw = _rewrite_without_tensors(
            Path(grown).read_bytes(), _is_per_layer_block
        )
        Path(legacy).write_bytes(legacy_raw)
        info_legacy = TOOL.parse_wubu_checkpoint(legacy)
        self.assertTrue(info_legacy["healthy"], info_legacy["errors"])
        legacy_names = {t["name"] for t in info_legacy["tensors"]}
        self.assertFalse(any(_is_per_layer_block(n) for n in legacy_names))
        # 1 layer x 3 blocks x (weight, opt.m, opt.v)
        self.assertEqual(info_full["n_tensors"] - info_legacy["n_tensors"], 9)

        cp = self._steps(
            "legacy_restore",
            ["--resume", legacy, "--steps", "1", "--save-opt", "--save", restored],
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        log = cp.stderr + cp.stdout
        self.assertIn("3 newly initialized", log)
        self.assertIn("optimizer digest differs after warm-start", log)

        info_restored = TOOL.parse_wubu_checkpoint(restored)
        self.assertTrue(info_restored["healthy"], info_restored["errors"])
        restored_names = {t["name"] for t in info_restored["tensors"]}
        weight_count = len(_weight_tensor_names(info_restored))
        for block in ("L0.curv_router", "L0.ssm.nested_curv", "L0.ssm.nested_gate"):
            for name in (block, f"opt.m.{block}", f"opt.v.{block}"):
                self.assertIn(name, restored_names)
        weights = {t["name"]: t["n_elems"] for t in info_restored["tensors"]}
        for name in ("L0.curv_router", "L0.ssm.nested_curv", "L0.ssm.nested_gate"):
            self.assertGreater(weights[name], 0)
            self.assertEqual(weights[name], weights[f"opt.m.{name}"])
            self.assertEqual(weights[name], weights[f"opt.v.{name}"])
        ev = _run(self.binary, ["--eval", restored, "--val", str(self.train)])
        self.assertEqual(ev.returncode, 0, ev.stderr[-2000:])
        self.assertTrue(_full_load(ev.stdout + ev.stderr, weight_count), ev.stderr[-2000:])

    def test_migration_rejects_corrupt_right_sized_optimizer(self):
        grown = str(self.dir / "opt_migration_src.wubu")
        ok_ckpt = str(self.dir / "opt_migration_ok.wubu")
        bad_ckpt = str(self.dir / "opt_migration_bad.wubu")
        cp = self._steps("opt_src", ["--steps", "1", "--save-opt", "--save", grown])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        raw = Path(grown).read_bytes()
        # loxorel changes no tensor shapes, so this forces the all-designs
        # migration while leaving a right-sized optimizer state.
        migrated_raw = _patch_u32_kv(raw, "loxorel", 0)
        Path(ok_ckpt).write_bytes(migrated_raw)
        info_ok = TOOL.parse_wubu_checkpoint(ok_ckpt)
        self.assertTrue(info_ok["healthy"], info_ok["errors"])
        self.assertEqual(info_ok["kv"].get("loxorel"), 0)
        cp = self._steps("opt_migrate_ok", ["--resume", ok_ckpt, "--steps", "1"])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        self.assertIn("migrated resumed checkpoint", cp.stderr + cp.stdout)

        stored_m = int(info_ok["kv"]["opt_m_fnv1a"])
        bad_raw = _patch_u64_kv(migrated_raw, "opt_m_fnv1a", stored_m ^ 1)
        Path(bad_ckpt).write_bytes(bad_raw)
        info_bad = TOOL.parse_wubu_checkpoint(bad_ckpt)
        self.assertTrue(info_bad["healthy"], info_bad["errors"])
        cp = self._steps("opt_migrate_bad", ["--resume", bad_ckpt, "--steps", "1"])
        self.assertNotEqual(cp.returncode, 0, cp.stdout[-2000:] + cp.stderr[-2000:])

    def test_save_creates_missing_parent_directories(self):
        nested = self.dir / "missing_parent" / "deeper" / "saved.wubu"
        self.assertFalse(nested.parent.exists())
        cp = self._steps("missing_parent", ["--steps", "1", "--save", str(nested)])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        self.assertTrue(nested.is_file())
        info = TOOL.parse_wubu_checkpoint(str(nested))
        self.assertTrue(info["healthy"], info["errors"])

    def test_legacy_checkpoint_without_flow_tensors_loads_full(self):
        grown = str(self.dir / "flow_src.wubu")
        legacy = str(self.dir / "flow_legacy.wubu")
        cp = self._steps("flow_src", ["--steps", "1", "--save-opt", "--save", grown])
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])

        def _is_legacy_optional(name):
            base = name
            for prefix in ("opt.m.", "opt.v."):
                if base.startswith(prefix):
                    base = base[len(prefix) :]
            return base in ("flow_w", "flow_b", "flow_wt", "mobius_proj") or base.endswith(
                ".tangent_flow"
            )

        Path(legacy).write_bytes(
            _rewrite_without_tensors(Path(grown).read_bytes(), _is_legacy_optional)
        )
        info = TOOL.parse_wubu_checkpoint(legacy)
        self.assertTrue(info["healthy"], info["errors"])
        self.assertFalse(any("flow" in t["name"] for t in info["tensors"]))
        self.assertFalse(
            any(t["name"].endswith(".tangent_flow") for t in info["tensors"])
        )

        ev = _run(self.binary, ["--eval", legacy, "--val", str(self.train)])
        log = ev.stdout + ev.stderr
        self.assertEqual(ev.returncode, 0, log[-2000:])
        self.assertIn("legacy checkpoint lacks ball-flow tensors", log)
        self.assertIn("legacy checkpoint lacks tangent-flow tensors", log)
        self.assertIn("legacy checkpoint lacks mobius-proj tensor", log)
        # 3 ball-flow weights + 1 layer x 1 tangent-flow block + 1 mobius_proj.
        weight_count = len(_weight_tensor_names(info)) + 3 + 1 + 1
        self.assertTrue(_full_load(log, weight_count), log[-2000:])

    def test_rollback_archive_is_collision_safe(self):
        import shutil

        daemon_text = (REPO_ROOT / "scripts" / "wubu_daemon.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("archive_checkpoint_path(", daemon_text)
        self.assertNotIn('f"replaced_{int(time.time())}.wubu"', daemon_text)
        spec = importlib.util.spec_from_file_location(
            "wubu_daemon_archive",
            REPO_ROOT / "scripts" / "wubu_daemon_archive.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        archive_dir = self.dir / "archive_collision"
        source = self.dir / "collision_src.wubu"
        source.write_text("first checkpoint\n", encoding="utf-8")
        first = module.archive_checkpoint_path(archive_dir, timestamp=1798743269)
        shutil.copy2(source, first)
        first_bytes = Path(first).read_bytes()
        source.write_text("second checkpoint\n", encoding="utf-8")
        second = module.archive_checkpoint_path(archive_dir, timestamp=1798743269)
        shutil.copy2(source, second)
        self.assertNotEqual(first, second)
        self.assertEqual(Path(first).read_bytes(), first_bytes)
        self.assertEqual(Path(second).read_text(encoding="utf-8"), "second checkpoint\n")


if __name__ == "__main__":
    unittest.main()
