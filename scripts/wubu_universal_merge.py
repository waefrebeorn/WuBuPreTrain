#!/usr/bin/env python3
"""Universal WuBu checkpoint merge by shell nesting.

Wraps ``wubu_fast --nest-into RECEIVER --nest-from DONOR ... --nest-anchors FILE
--save OUT`` and reports per-domain held-out BPC for the receiver, every donor
and the nested result.

The merge never averages weights: donor shells are matched to receiver shells
by geodesic CKA on shared anchor (training-text) bytes, novel shells are
nested through R o T (pad, sqrt(c_i/c_j) scale, rotate) and redundant shells
are fused by the gyrovector Einstein midpoint.  The receiver is exactly
unchanged at insert (zero-gated shells).

Usage:
  python3 scripts/wubu_universal_merge.py --receiver R --donor D \
      [--donor D2] --anchors F [--val V] [--val V2] --out O [--gpu]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import array
import math
import struct
import tempfile
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.gpu_cluster import ckpt as ckpt_mod
from tools.gpu_cluster import outer as outer_mod
from tools.gpu_cluster.protocol import OuterSpec, sha256_file

WUBU_MAGIC = b"WUBUWUBU"
HEADER_FMT = "<8sIIQQddQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
SECTION_MAGIC = 0x5742554255534543
SECTION_KV = 1
SECTION_TENSORS = 2
SECTION_TABLE_BYTES = 80

# Geometry fields that change the tensor layout; only width is resampled.
SHAPE_MAPPABLE_GEOMETRY = frozenset({"d_model", "d_ff"})


class UniversalMergeError(RuntimeError):
    """Raised when a checkpoint container cannot be read or re-sealed."""


def _tool():
    return ckpt_mod._load_tool()


def _kv_entry(key: str, vtype: int, value: bytes) -> bytes:
    key_bytes = key.encode("utf-8")
    return (
        struct.pack("<I", len(key_bytes))
        + key_bytes
        + struct.pack("<II", int(vtype), len(value))
        + value
    )


def _parse_container(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_SIZE:
        raise UniversalMergeError(f"{path}: truncated checkpoint header")
    (
        magic, n_kv, n_tensors, step, tokens_seen, best_val_bpc,
        last_train_loss, checksum,
    ) = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic != WUBU_MAGIC:
        raise UniversalMergeError(f"{path}: bad magic")
    pos = HEADER_SIZE
    kv: list[list[Any]] = []
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        key = raw[pos:pos + klen].decode("utf-8")
        pos += klen
        vtype, vlen = struct.unpack_from("<II", raw, pos)
        pos += 8
        value = raw[pos:pos + vlen]
        pos += vlen
        kv.append([key, int(vtype), bytearray(value)])
    tensors: list[tuple[str, int, bytes]] = []
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        name = raw[pos:pos + nlen].decode("utf-8")
        pos += nlen
        (nel,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        nbytes = nel * 4
        data = raw[pos:pos + nbytes]
        pos += nbytes
        tensors.append((name, int(nel), data))
    if pos != len(raw):
        raise UniversalMergeError(f"{path}: trailing bytes after tensor stream")
    return {
        "n_kv": int(n_kv),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_bpc": float(best_val_bpc),
        "last_train_loss": float(last_train_loss),
        "kv": kv,
        "tensors": tensors,
    }


def _set_kv(kv: list[list[Any]], key: str, vtype: int, value: bytes) -> None:
    for entry in kv:
        if entry[0] == key:
            entry[1] = int(vtype)
            entry[2] = bytearray(value)
            return
    kv.append([key, int(vtype), bytearray(value)])


def _resample_array(src: array.array, target_len: int) -> array.array:
    src_len = len(src)
    out = array.array("f", [0.0]) * target_len
    if src_len == 0 or target_len == 0:
        return out
    if src_len == target_len:
        return array.array("f", src)
    if src_len == 1:
        for i in range(target_len):
            out[i] = float(src[0])
        return out
    if target_len == 1:
        out[0] = float(src[0])
        return out
    scale = (src_len - 1) / (target_len - 1)
    for i in range(target_len):
        pos = i * scale
        lo = int(pos)
        hi = lo + 1 if lo + 1 < src_len else src_len - 1
        frac = pos - lo
        out[i] = float(src[lo]) + (float(src[hi]) - float(src[lo])) * frac
    return out


def _axis_indices(src_len: int, dst_len: int) -> list[tuple[int, int, float]]:
    if dst_len <= 0 or src_len <= 0:
        return []
    if src_len == 1 or dst_len == 1:
        return [(0, 0, 0.0)] * dst_len
    scale = (src_len - 1) / (dst_len - 1)
    indices: list[tuple[int, int, float]] = []
    for i in range(dst_len):
        pos = i * scale
        lo = int(pos)
        hi = min(lo + 1, src_len - 1)
        indices.append((lo, hi, pos - lo))
    return indices


def _resample_2d(src: array.array, src_shape: tuple[int, int],
                 dst_shape: tuple[int, int]) -> array.array:
    """Separable bilinear resampling of a 2-D tensor along each axis."""
    src_rows, src_cols = src_shape
    dst_rows, dst_cols = dst_shape
    if len(src) != src_rows * src_cols:
        raise UniversalMergeError(
            f"tensor has {len(src)} elements, expected {src_rows}x{src_cols}")
    if src_rows == dst_rows and src_cols == dst_cols:
        return array.array("f", src)
    if src_cols == dst_cols:
        col_resampled = array.array("f", src)
    else:
        col_resampled = array.array("f", [0.0]) * (src_rows * dst_cols)
        col_idx = _axis_indices(src_cols, dst_cols)
        for row in range(src_rows):
            src_base = row * src_cols
            dst_base = row * dst_cols
            for col, (lo, hi, frac) in enumerate(col_idx):
                lo_val = float(src[src_base + lo])
                hi_val = float(src[src_base + hi])
                col_resampled[dst_base + col] = lo_val + (hi_val - lo_val) * frac
    if src_rows == dst_rows:
        return col_resampled
    out = array.array("f", [0.0]) * (dst_rows * dst_cols)
    row_idx = _axis_indices(src_rows, dst_rows)
    for col in range(dst_cols):
        for row, (lo, hi, frac) in enumerate(row_idx):
            lo_val = float(col_resampled[lo * dst_cols + col])
            hi_val = float(col_resampled[hi * dst_cols + col])
            out[row * dst_cols + col] = lo_val + (hi_val - lo_val) * frac
    return out


def _geo_int(geometry: dict[str, Any], key: str) -> int:
    try:
        value = int(geometry.get(key) or 0)
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def _finish_shape(rows: int, cols: int, n_elems: int) -> tuple[int, int] | None:
    if rows <= 0 or cols <= 0 or rows * cols != n_elems:
        return None
    return (rows, cols)


_RE_LAYER_SQUARE = re.compile(
    r"^(?:L\d+\.(?:w_in|w_decay|w_out|attn_w_q|attn_w_k|attn_w_v|attn_w_o)|"
    r"opt\.muon\.L\d+\.(?:w_in|w_decay|w_out)|"
    r"patch_enc\.w_in|patch_dec\.w_out|patch_dec\.w_gate)$")
_RE_LAYER_COLS_D = re.compile(
    r"^(?:L\d+\.(?:w_gate|w_up|delta\.w_k|delta\.w_q|delta\.w_v|"
    r"delta\.w_a|delta\.w_b|mla_w_dkv|mla_w_kr|w_hgate)|"
    r"opt\.muon\.L\d+\.(?:w_gate|w_up)|"
    r"patch_enc\.pos_emb|patch_dec\.pos_emb|lm_head_up|ngram_emb)$")
_RE_LAYER_ROWS_D = re.compile(
    r"^(?:L\d+\.(?:w_down|delta\.w_o|mla_w_uk|mla_w_uv)|"
    r"opt\.muon\.L\d+\.w_down)$")
_RE_CONV_W = re.compile(r"^(?:L\d+\.conv_w|patch_dec\.conv_w)$")
_RE_NEST_ROT = re.compile(r"^L\d+\.nest_rot$")
_RE_RADIAL_PROJ = re.compile(r"^radial_proj$")
_RE_RADIAL_POS = re.compile(r"^radial_pos$")
_RE_TANGENT_FLOW = re.compile(r"^L\d+\.tangent_flow$")
_RE_NEST_DESC = re.compile(r"^L\d+\.nest_desc$")
_RE_MOE_PROTO = re.compile(r"^L\d+\.moe_proto$")
_RE_MOE_CURV = re.compile(r"^L\d+\.moe_curv$")
_RE_SSM_NESTED = re.compile(r"^L\d+\.ssm\.nested_(?:curv|gate)$")
_RE_CURV_ROUTER = re.compile(r"^L\d+\.curv_router$")
_RE_FLOW_VEC = re.compile(r"^flow_(?:b|wt)$")
_RE_MTP_HEAD = re.compile(r"^mtp\.\d+\.w_head$")
_RE_MTP_PROJ = re.compile(r"^mtp\.\d+\.w_proj$")
_RE_VECTOR = re.compile(
    r"^(?:ln_f|lm_bias|loop_res_w|patch_enc\.c_raw|patch\.ent_bias|"
    r"patch\.pool_w|patch_dec\.conv_b|patch_dec\.rec_a|"
    r"geo_tau|lorentz_mix|lorentz_scale|mobius_proj|"
    r"L\d+\.(?:ln1|conv_b|b_decay|c_raw|ln2|attn_ln|attn_c_raw|attn_beta|"
    r"attn_qk_scale|c_heads_raw|tbeta_raw|b_hgate|vres_alpha|res_ssm|res_ffn|"
    r"delta\.b_a|delta\.b_b|"
    r"ssm\.(?:contraction_w|contraction_b|decay_w|decay_b|gate_w|gate_b|"
    r"in_w|in_b))|"
    r"layer\.\d+\.(?:attn\.diff_lambda|attn\.mix_logit|shell_gate_w|delta\.be)|"
    r"mtp\.\d+\.(?:ln|bias))$")


def infer_tensor_shape(
    name: str,
    geometry: dict[str, Any],
    n_elems: int,
) -> tuple[int, int] | None:
    """Return a checkpoint tensor's logical (rows, cols), or None if unknown."""
    n = int(n_elems)
    if n <= 0:
        return None
    base = str(name)
    for prefix in ("opt.m.", "opt.v."):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    d_model = _geo_int(geometry, "d_model")
    vocab = _geo_int(geometry, "vocab_size")

    if base in ("tok_emb", "lm_head", "lm_head_dn"):
        if vocab and n % vocab == 0:
            return _finish_shape(vocab, n // vocab, n)
        return None
    if _RE_MTP_HEAD.match(base):
        if vocab and n % vocab == 0:
            return _finish_shape(vocab, n // vocab, n)
        return None
    if base == "bigram_emb":
        if n % 1024 == 0:
            return _finish_shape(1024, n // 1024, n)
        return None
    if _RE_LAYER_SQUARE.match(base):
        return _finish_shape(d_model, d_model, n)
    if _RE_CONV_W.match(base):
        return _finish_shape(d_model, 4, n)
    if _RE_LAYER_COLS_D.match(base):
        if d_model and n % d_model == 0:
            return _finish_shape(n // d_model, d_model, n)
        return None
    if _RE_LAYER_ROWS_D.match(base):
        if d_model and n % d_model == 0:
            return _finish_shape(d_model, n // d_model, n)
        return None
    if _RE_MTP_PROJ.match(base):
        if d_model and n % d_model == 0:
            return _finish_shape(d_model, n // d_model, n)
        return None
    if _RE_FLOW_VEC.match(base):
        if d_model and n == d_model:
            return _finish_shape(1, d_model, n)
        return None
    if base == "flow_w":
        if d_model and n == d_model * d_model:
            return _finish_shape(d_model, d_model, n)
        return None
    if _RE_NEST_ROT.match(base):
        if d_model and n == (d_model // 2) * d_model:
            return _finish_shape(d_model // 2, d_model, n)
        return None
    if _RE_RADIAL_PROJ.match(base):
        # radial_proj is (d_model, levels): row j is the level mix for dim j.
        if d_model and n % d_model == 0:
            return _finish_shape(d_model, n // d_model, n)
        return None
    if _RE_RADIAL_POS.match(base):
        ctx_len = _geo_int(geometry, "ctx_len")
        if ctx_len and n % ctx_len == 0:
            return _finish_shape(ctx_len, n // ctx_len, n)
        return None
    if _RE_TANGENT_FLOW.match(base):
        # Packed bottleneck (W_up, b_up, W_down, b_down) of 2*d*rank+rank+d:
        # it has no single 2D axis pair, so treat it as one flat pack.
        if d_model and n > d_model and (n - d_model) % (2 * d_model + 1) == 0:
            return (1, n)
        return None
    if _RE_NEST_DESC.match(base):
        # Packed level descriptor (ld, sigma, W, b, P, pb) of 2*d*d+4*d+1.
        if d_model and n == 2 * d_model * d_model + 4 * d_model + 1:
            return (1, n)
        return None
    if _RE_MOE_PROTO.match(base):
        if d_model and n % d_model == 0:
            return _finish_shape(n // d_model, d_model, n)
        return None
    if _RE_CURV_ROUTER.match(base):
        if d_model:
            rpad = (3 * d_model + 8 + d_model - 1) // d_model
            return _finish_shape(rpad, d_model, n)
        return None
    if _RE_MOE_CURV.match(base) or _RE_SSM_NESTED.match(base):
        return (1, n)
    if _RE_VECTOR.match(base):
        return (1, n)
    return None


def _container_geometry(container: dict[str, Any]) -> dict[str, int]:
    tool = _tool()
    out: dict[str, int] = {}
    for key, vtype, value in container["kv"]:
        if key not in ("d_model", "d_ff", "vocab_size", "n_heads", "ctx_len"):
            continue
        if int(vtype) == tool.KV_U32 and len(value) == 4:
            out[key] = struct.unpack_from("<I", value, 0)[0]
    return out


def _strict_nonnegative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _stage_merge_output(tmp_out: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.name}.{os.getpid()}.staged")
    try:
        shutil.copyfile(tmp_out, staged)
        os.replace(staged, out)
    except OSError:
        try:
            staged.unlink()
        except OSError:
            pass
        raise


def _encode_checkpoint(
    base_container: dict[str, Any],
    tensor_payloads: list[tuple[str, int, bytes]],
    *,
    step: int,
    tokens_seen: int,
    best_val_bpc: float,
    last_train_loss: float,
) -> bytes:
    tool = _tool()
    kv = [[k, t, bytearray(v)] for k, t, v in base_container["kv"]]
    descriptors = bytearray()
    tensor_stream = bytearray()
    manifest_fnv = tool.FNV_OFFSET
    data_offset = 0
    for name, nel, data in tensor_payloads:
        if len(data) != nel * 4:
            raise UniversalMergeError(f"tensor {name}: payload length mismatch")
        descriptors += struct.pack(
            "<QQII", data_offset, nel, tool.crc32c(data), 0)
        tensor_hash = tool.fnv1a_64_update(tool.FNV_OFFSET, data)
        manifest_fnv = tool.fnv1a_64_update(
            manifest_fnv, struct.pack("<Q", tensor_hash))
        name_bytes = name.encode("utf-8")
        record = (
            struct.pack("<I", len(name_bytes))
            + name_bytes
            + struct.pack("<Q", nel)
            + data
        )
        tensor_stream += record
        data_offset += len(record)

    _set_kv(kv, "tensor_descriptors", tool.KV_STR, bytes(descriptors))
    _set_kv(kv, "tensor_descriptor_count", tool.KV_U32,
            struct.pack("<I", len(tensor_payloads)))
    _set_kv(kv, "tensor_descriptor_bytes", tool.KV_U32,
            struct.pack("<I", len(descriptors)))
    _set_kv(kv, "tensor_descriptor_crc32c", tool.KV_U32,
            struct.pack("<I", tool.crc32c(bytes(descriptors))))
    _set_kv(kv, "tensor_manifest_fnv1a", tool.KV_U64,
            struct.pack("<Q", manifest_fnv))
    _set_kv(kv, "crc32c_tensors", tool.KV_U32,
            struct.pack("<I", tool.crc32c(bytes(tensor_stream))))
    _set_kv(kv, "file_size_bytes", tool.KV_U64, struct.pack("<Q", 0))
    _set_kv(kv, "section_table", tool.KV_STR, bytes(SECTION_TABLE_BYTES))

    section_idx = None
    file_size_idx = None
    section_val_off = 0
    file_size_val_off = 0
    pos = 0
    for index, (key, vtype, value) in enumerate(kv):
        value_off = pos + 4 + len(key.encode("utf-8")) + 8
        if key == "section_table":
            section_idx = index
            section_val_off = value_off
        elif key == "file_size_bytes":
            file_size_idx = index
            file_size_val_off = value_off
        pos = value_off + len(value)
    tensors_start_off = pos
    if section_idx is None or file_size_idx is None:
        raise UniversalMergeError("base checkpoint lacks section/file-size KV")

    file_size = HEADER_SIZE + tensors_start_off + len(tensor_stream)
    kv[file_size_idx][2] = bytearray(struct.pack("<Q", file_size))
    kv_bytes = b"".join(_kv_entry(*entry) for entry in kv)

    tensors_crc = tool.crc32c(bytes(tensor_stream))
    kv_crc = tool.crc32c(kv_bytes[:section_val_off])
    section_table = (
        struct.pack("<QII", SECTION_MAGIC, 2, 0)
        + struct.pack("<IIQQII", SECTION_KV, 0, 0, section_val_off, kv_crc, 0)
        + struct.pack(
            "<IIQQII", SECTION_TENSORS, 0, tensors_start_off,
            len(tensor_stream), tensors_crc, 0)
    )
    if len(section_table) != SECTION_TABLE_BYTES:
        raise UniversalMergeError("unexpected section table size")
    kv[section_idx][2] = bytearray(section_table)
    kv_bytes = b"".join(_kv_entry(*entry) for entry in kv)

    header_zero = struct.pack(
        HEADER_FMT, WUBU_MAGIC, len(kv), len(tensor_payloads),
        int(step), int(tokens_seen), float(best_val_bpc),
        float(last_train_loss), 0,
    )
    payload = kv_bytes + bytes(tensor_stream)
    checksum = tool.fnv1a_64_update(tool.FNV_OFFSET, header_zero)
    checksum = tool.fnv1a_64_update(checksum, payload)
    header = struct.pack(
        HEADER_FMT, WUBU_MAGIC, len(kv), len(tensor_payloads),
        int(step), int(tokens_seen), float(best_val_bpc),
        float(last_train_loss), checksum,
    )
    return header + payload


def resample_checkpoint(
    base_path: str | Path,
    delta_path: str | Path,
    out_path: str | Path,
    *,
    base_summary: dict[str, Any] | None = None,
    delta_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rewrite ``delta_path`` onto ``base_path``'s tensor layout."""
    base_container = _parse_container(base_path)
    delta_container = _parse_container(delta_path)
    if base_summary is None:
        base_summary = ckpt_mod.summarize_checkpoint(base_path)
    if delta_summary is None:
        delta_summary = ckpt_mod.summarize_checkpoint(delta_path)
    base_geometry = base_summary.get("geometry") or {}
    delta_geometry = delta_summary.get("geometry") or {}
    base_names = [name for name, _, _ in base_container["tensors"]]
    delta_names = [name for name, _, _ in delta_container["tensors"]]
    if base_names != delta_names:
        raise UniversalMergeError("tensor name sequences differ")
    delta_arrays = ckpt_mod.load_tensor_arrays(delta_path)
    base_geo = _container_geometry(base_container)
    delta_geo = _container_geometry(delta_container)

    payloads: list[tuple[str, int, bytes]] = []
    resampled_tensors = 0
    for name, base_nel, _ in base_container["tensors"]:
        src = delta_arrays[name]
        src_shape = infer_tensor_shape(name, delta_geo, len(src))
        dst_shape = infer_tensor_shape(name, base_geo, base_nel)
        if src_shape is None or dst_shape is None:
            raise UniversalMergeError(
                f"tensor {name}: cannot infer per-axis shape for width mapping")
        if src_shape != dst_shape:
            mapped = _resample_2d(src, src_shape, dst_shape)
            resampled_tensors += 1
        else:
            if len(src) != base_nel:
                raise UniversalMergeError(
                    f"tensor {name}: element count differs despite equal shape")
            mapped = array.array("f", src)
        if len(mapped) != base_nel:
            raise UniversalMergeError(
                f"tensor {name}: resampled element count mismatch")
        if sys.byteorder != "little":
            mapped.byteswap()
        payloads.append((name, base_nel, mapped.tobytes()))

    encoded = _encode_checkpoint(
        base_container,
        payloads,
        step=delta_container["step"],
        tokens_seen=delta_container["tokens_seen"],
        best_val_bpc=delta_container["best_val_bpc"],
        last_train_loss=delta_container["last_train_loss"],
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(encoded)
    tmp.replace(out)
    return {
        "tensors": len(payloads),
        "resampled_tensors": resampled_tensors,
        "bytes": len(encoded),
        "sha256": sha256_file(out),
    }


def shape_mapping_reasons(
    base_summary: dict[str, Any],
    delta_summary: dict[str, Any],
) -> list[str]:
    """Return reasons a shape-mismatched delta cannot be mapped onto base.

    An empty list means the delta shares every structural field with the base
    and differs only in width (``d_model``/``d_ff``), so its tensors can be
    resampled onto the base tensor layout.
    """
    reasons: list[str] = []
    base_invalid = ckpt_mod.validate_summary(base_summary)
    if base_invalid:
        reasons.append("base_invalid:" + ",".join(base_invalid))
    delta_invalid = ckpt_mod.validate_summary(delta_summary)
    if delta_invalid:
        reasons.append("delta_invalid:" + ",".join(delta_invalid))
    if reasons:
        return reasons
    base_names = [t.get("name") for t in base_summary.get("tensors") or []]
    delta_names = [t.get("name") for t in delta_summary.get("tensors") or []]
    if base_names != delta_names:
        return ["tensor_names_mismatch"]
    base_geo = base_summary.get("geometry") or {}
    delta_geo = delta_summary.get("geometry") or {}
    for key in ckpt_mod.GEOMETRY_KV_KEYS:
        if (key not in base_geo or key not in delta_geo
                or base_geo.get(key) is None or delta_geo.get(key) is None):
            reasons.append(f"missing_geometry:{key}")
            continue
        if key in SHAPE_MAPPABLE_GEOMETRY:
            for side_geo in (base_geo, delta_geo):
                value = side_geo.get(key)
                if (isinstance(value, bool) or not isinstance(value, int)
                        or value <= 0):
                    reasons.append(f"invalid_width_geometry:{key}")
                    break
            continue
        if key in base_geo or key in delta_geo:
            if base_geo.get(key) != delta_geo.get(key):
                reasons.append(f"locked_geometry_mismatch:{key}")
    delta_elems = {t.get("name"): int(t.get("n_elems") or 0)
                   for t in delta_summary.get("tensors") or []}
    for tensor in base_summary.get("tensors") or []:
        name = str(tensor.get("name"))
        base_nel = int(tensor.get("n_elems") or 0)
        delta_nel = delta_elems.get(tensor.get("name"), 0)
        if base_nel <= 0:
            reasons.append(f"empty_base_tensor:{name}")
            break
        if delta_nel <= 0:
            reasons.append(f"empty_delta_tensor:{name}")
            break
        base_shape = infer_tensor_shape(name, base_geo, base_nel)
        delta_shape = infer_tensor_shape(name, delta_geo, delta_nel)
        if base_shape is None or delta_shape is None:
            reasons.append(f"tensor_axis_ambiguous:{name}")
            break
    return reasons


def merge(
    base_path: str | Path,
    deltas: list[dict[str, Any]],
    out_path: str | Path,
    *,
    outer_bin: str | Path | None,
    outer_spec: OuterSpec | None = None,
    step_add: int = 0,
    tokens_add: int = 0,
    round_id: int = 0,
    velocity_in: str | Path | None = None,
    velocity_out: str | Path | None = None,
    json_out: str | Path | None = None,
    best_val_bpc: float | None = None,
    last_train_loss: float | None = None,
    tokens_per_worker: int | None = None,
    inner_steps: int | None = None,
    timeout: float = 300.0,
    max_param_growth: float = 8.0,
    norm_floor: float = 8.0,
    max_delta_ratio: float = 4.0,
) -> dict[str, Any]:
    """Merge ``deltas`` into ``base_path``, resampling shape-mismatched widths.

    Returns ``{"accepted": bool, "reasons": [...], "mode": str, ...}``.  The
    output file is only moved into place when every check passes.
    """
    result: dict[str, Any] = {
        "accepted": False,
        "reasons": [],
        "mode": "rejected",
        "merged_sha256": "",
        "resampled_deltas": 0,
        "resampled_tensors": 0,
    }
    try:
        base_summary = ckpt_mod.summarize_checkpoint(base_path)
    except (ckpt_mod.CheckpointError, OSError) as exc:
        result["reasons"] = [f"base_parse_failed:{exc}"]
        return result
    base_reasons = ckpt_mod.validate_summary(base_summary)
    if base_reasons:
        result["reasons"] = ["base_invalid:" + ",".join(base_reasons)]
        return result
    if outer_bin is None or not Path(outer_bin).is_file():
        result["reasons"] = ["outer_bin_unavailable"]
        return result
    if not deltas:
        result["reasons"] = ["no_deltas"]
        return result

    spec = outer_spec or OuterSpec()
    with tempfile.TemporaryDirectory(prefix="wubu_universal_merge_") as tmp:
        workdir = Path(tmp)
        prepared: list[dict[str, Any]] = []
        needs_resample = False
        for index, delta in enumerate(deltas):
            delta_path = Path(str(delta["path"]))
            try:
                delta_summary = ckpt_mod.summarize_checkpoint(delta_path)
            except (ckpt_mod.CheckpointError, OSError) as exc:
                result["reasons"] = [
                    f"delta_parse_failed[{index}]:{exc}"]
                return result
            delta_invalid = ckpt_mod.validate_summary(delta_summary)
            if delta_invalid:
                result["reasons"] = [
                    f"delta_invalid[{index}]:" + ",".join(delta_invalid)]
                return result
            mismatches = ckpt_mod.geometry_mismatches(base_summary, delta_summary)
            target_path = delta_path
            if mismatches:
                map_reasons = shape_mapping_reasons(base_summary, delta_summary)
                if map_reasons:
                    result["reasons"] = (
                        [f"delta[{index}]:not_shape_mappable"]
                        + [f"delta[{index}]:{reason}" for reason in map_reasons]
                        + [f"delta[{index}]:{reason}" for reason in mismatches]
                    )
                    return result
                target_path = workdir / f"resampled_{index}.wubu"
                try:
                    resampled = resample_checkpoint(
                        base_path, delta_path, target_path,
                        base_summary=base_summary,
                        delta_summary=delta_summary)
                except (UniversalMergeError, ckpt_mod.CheckpointError,
                        OSError, KeyError) as exc:
                    result["reasons"] = [f"resample_failed[{index}]:{exc}"]
                    return result
                resampled_summary = ckpt_mod.summarize_checkpoint(target_path)
                if ckpt_mod.validate_summary(resampled_summary):
                    result["reasons"] = [f"resampled_invalid[{index}]"]
                    return result
                needs_resample = True
                result["resampled_deltas"] += 1
                result["resampled_tensors"] += int(
                    resampled.get("resampled_tensors") or 0)
            prepared.append({
                "path": str(target_path),
                "weight": float(delta.get("weight", 1.0)),
                "staleness": float(delta.get("staleness", 0.0)),
            })

        tmp_out = workdir / "merged.wubu"
        tmp_json = workdir / "outer.json"
        try:
            report = outer_mod.run_outer(
                outer_bin,
                base_path=base_path,
                deltas=prepared,
                out_path=tmp_out,
                outer=spec,
                step_add=step_add,
                tokens_add=tokens_add,
                round_id=round_id,
                velocity_in=velocity_in,
                velocity_out=velocity_out,
                json_out=tmp_json,
                best_val_bpc=best_val_bpc,
                last_train_loss=last_train_loss,
                tokens_per_worker=tokens_per_worker,
                inner_steps=inner_steps,
                timeout=timeout,
                shape_agnostic=False,
            )
        except (outer_mod.OuterError, OSError) as exc:
            result["reasons"] = [f"outer_failed:{exc}"]
            return result

        accepted = report.get("accepted")
        rejected = report.get("rejected_count")
        if (not _strict_nonnegative_int(accepted)
                or not _strict_nonnegative_int(rejected)):
            result["reasons"] = ["outer_report_malformed"]
            result["report"] = report
            return result
        if accepted != len(prepared) or rejected != 0:
            result["reasons"] = [
                f"outer_accepted:{accepted}/{len(prepared)}",
                f"outer_rejected:{rejected}",
            ]
            result["report"] = report
            return result
        if not tmp_out.is_file():
            result["reasons"] = ["outer_produced_no_output"]
            result["report"] = report
            return result
        try:
            merged_summary = ckpt_mod.summarize_checkpoint(tmp_out)
        except (ckpt_mod.CheckpointError, OSError) as exc:
            result["reasons"] = [f"merged_parse_failed:{exc}"]
            return result
        merged_reasons = ckpt_mod.validate_summary(merged_summary)
        merged_reasons.extend(
            ckpt_mod.geometry_mismatches(base_summary, merged_summary))
        if merged_reasons:
            result["reasons"] = ["merged_invalid:" + ",".join(merged_reasons)]
            return result
        try:
            ratio = ckpt_mod.delta_norm_ratio(base_path, tmp_out)
        except (ckpt_mod.CheckpointError, OSError) as exc:
            result["reasons"] = [f"merge_norm_failed:{exc}"]
            return result
        if not math.isfinite(ratio) or ratio > max_delta_ratio:
            result["reasons"] = [
                f"merge_poison_norm:{ratio:.6f}>{max_delta_ratio:g}"]
            return result
        poison = ckpt_mod.poison_reasons(
            base_summary, merged_summary,
            max_param_growth=max_param_growth, norm_floor=norm_floor)
        if poison:
            result["reasons"] = ["merge_poison:" + ",".join(poison)]
            return result

        out = Path(out_path)
        try:
            _stage_merge_output(tmp_out, out)
        except OSError as exc:
            result["reasons"] = [f"output_write_failed:{exc}"]
            return result
        report_error = ""
        if json_out:
            report_path = Path(json_out)
            try:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
            except OSError as exc:
                report_error = str(exc)
        result.update({
            "accepted": True,
            "mode": "resampled" if needs_resample else "native",
            "merged_sha256": sha256_file(out),
            "report": report,
            "delta_norm_ratio": ratio,
        })
        if report_error:
            result["reasons"] = [f"report_write_failed:{report_error}"]
        return result




def find_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in ("wubu_fast", os.path.join(ROOT, "wubu_fast")):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return "wubu_fast"


def run(cmd: list[str], timeout: float | None = None) -> tuple[int, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)
    return proc.returncode, proc.stdout


MERGE_RE = {
    "new_shells": re.compile(
        r"novel=(\d+)\s+fused=(\d+)\s+skipped=(\d+)(?:\s+attn_skipped=(\d+))?"),
    "isometry": re.compile(
        r"isometry: bn2=([0-9.eE+-]+) conf=([0-9.eE+-]+) "
        r"dist=([0-9.eE+-]+) scale=([0-9.eE+-]+) ok=(\d)"),
    "insert": re.compile(
        r"insert: logits_delta=([0-9.eE+-]+) preserved=(\d) "
        r"gradient_err=([0-9.eE+-]+)(?: wake_scale=([0-9.eE+-]+))?"),
    "efficiency": re.compile(
        r"efficiency: params (\d+) -> (\d+) \| max_bn2 ([0-9.eE+-]+) -> ([0-9.eE+-]+)"),
    "shells": re.compile(r"shells: layers (\d+) -> (\d+)"),
}

BPC_RE = re.compile(r"OVERALL val \(([0-9]+) tok\): loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)")


def parse_merge(stdout: str) -> dict:
    out: dict = {}
    m = MERGE_RE["shells"].search(stdout)
    if m:
        out["layers_before"] = int(m.group(1))
        out["layers_after"] = int(m.group(2))
    m = MERGE_RE["new_shells"].search(stdout)
    if m:
        out["novel_shells"] = int(m.group(1))
        out["fused_shells"] = int(m.group(2))
        out["skipped_shells"] = int(m.group(3))
        out["skipped_attn_shells"] = int(m.group(4)) if m.group(4) else 0
        out["new_shells"] = out["novel_shells"] + out["fused_shells"]
    m = MERGE_RE["isometry"].search(stdout)
    if m:
        out["isometry"] = {
            "bn2_err": float(m.group(1)),
            "conf_err": float(m.group(2)),
            "dist_err": float(m.group(3)),
            "scale_err": float(m.group(4)),
            "ok": bool(int(m.group(5))),
        }
    m = MERGE_RE["insert"].search(stdout)
    if m:
        out["insert"] = {
            "logits_max_abs_delta": float(m.group(1)),
            "function_preserved": bool(int(m.group(2))),
            "gradient_max_abs_err": float(m.group(3)),
            "wake_scale": float(m.group(4)) if m.group(4) else 0.0,
        }
    m = MERGE_RE["efficiency"].search(stdout)
    if m:
        out["efficiency"] = {
            "params_before": int(m.group(1)),
            "params_after": int(m.group(2)),
            "max_bn2_before": float(m.group(3)),
            "max_bn2_after": float(m.group(4)),
        }
    return out


def eval_bpc(binary: str, ckpt: str, val: str, stride: int) -> dict | None:
    rc, out = run([binary, "--eval", ckpt, "--val", val, "--eval-stride", str(stride)])
    m = BPC_RE.search(out)
    if rc != 0 or not m:
        return None
    return {
        "tokens": int(m.group(1)),
        "loss": float(m.group(2)),
        "bpc": float(m.group(3)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receiver", required=True)
    ap.add_argument("--donor", action="append", required=True)
    ap.add_argument("--anchors", required=True,
                    help="training-text anchor file (never validation text)")
    ap.add_argument("--val", action="append", default=[],
                    help="held-out validation text (repeatable, per-domain BPC)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true",
                    help="record the CUDA backend selection for the experiment")
    ap.add_argument("--wubu-bin", default=None)
    ap.add_argument("--eval-stride", type=int, default=1)
    ap.add_argument("--match-cka", type=float, default=None)
    ap.add_argument("--max-anchors", type=int, default=None)
    ap.add_argument("--wake-scale", type=float, default=0.0,
                    help="activate inserted donor shells with this output gain "
                         "(0 = dormant function-preserving insert)")
    ap.add_argument("--allow-partial-attn", action="store_true",
                    help="allow donor shells with attention into an attention-less "
                         "receiver; skipped attention blocks are counted, not hidden")
    ap.add_argument("--quat-shell-interp", dest="quat_shell_interp",
                    action="store_true", default=None,
                    help="force SLERP interpolation of quaternion shell rotation "
                         "slices (default: binary default, on)")
    ap.add_argument("--no-quat-shell-interp", dest="quat_shell_interp",
                    action="store_false",
                    help="force the Euclidean/Einstein midpoint for rotation slices "
                         "(matched A/B control arm)")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    binary = find_binary(args.wubu_bin)
    if not os.path.exists(args.receiver) or not os.path.exists(args.anchors):
        sys.stderr.write("ERROR: receiver or anchors file missing\n")
        return 2
    for d in args.donor:
        if not os.path.exists(d):
            sys.stderr.write(f"ERROR: donor {d} missing\n")
            return 2

    cmd = [binary, "--nest-into", args.receiver]
    for d in args.donor:
        cmd += ["--nest-from", d]
    cmd += ["--nest-anchors", args.anchors, "--save", args.out]
    if args.match_cka is not None:
        cmd += ["--nest-match-cka", str(args.match_cka)]
    if args.max_anchors is not None:
        cmd += ["--nest-max-anchors", str(args.max_anchors)]
    if args.wake_scale and args.wake_scale > 0.0:
        cmd += ["--nest-wake", f"{args.wake_scale:g}"]
    if args.allow_partial_attn:
        cmd += ["--nest-allow-partial-attn"]
    if args.quat_shell_interp is not None:
        cmd += ["--quat-shell-interp" if args.quat_shell_interp
                else "--no-quat-shell-interp"]

    rc, merge_out = run(cmd)
    sys.stdout.write(merge_out)
    if rc != 0:
        sys.stderr.write(f"ERROR: merge failed (rc={rc})\n")
        return rc

    report: dict = {
        "receiver": args.receiver,
        "donors": args.donor,
        "anchors": args.anchors,
        "out": args.out,
        "gpu_requested": bool(args.gpu),
        "wake_scale": float(args.wake_scale),
        "merge": parse_merge(merge_out),
        "bpc": {},
    }

    if not args.skip_eval:
        models = [("receiver", args.receiver)] + \
                 [(f"donor{i}", d) for i, d in enumerate(args.donor)] + \
                 [("merged", args.out)]
        for v in args.val:
            per = {}
            for label, path in models:
                stats = eval_bpc(binary, path, v, args.eval_stride)
                if stats is not None:
                    per[label] = stats
            report["bpc"][v] = per
            for label, stats in per.items():
                print(f"[merge-eval] val={v} model={label} BPC={stats['bpc']:.4f} "
                      f"tokens={stats['tokens']}")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
