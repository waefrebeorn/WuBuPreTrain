#!/usr/bin/env python3
"""Shape-agnostic checkpoint merge wrapper for the WuBu hive.

The DiLoCo outer optimizer (``wubu_aether_outer``) only accepts deltas whose
parameter geometry matches the base checkpoint exactly.  This wrapper adds a
narrow, fail-closed bridge for heterogeneous width checkpoints:

* Identical geometry      -> pass the delta straight to the outer binary.
* Width-only mismatch     -> linearly resample each delta tensor onto the
                             base tensor length, re-seal the tensor payload
                             with the base config fingerprint, and hand the
                             resampled delta to the outer binary.
* Anything structural    -> reject (different tensor names, layer count,
                             vocabulary, context length, heads, ...) because a
                             resampled tensor there would be semantically
                             meaningless.

An output checkpoint is written only when the outer binary accepts every delta
and the merged checkpoint passes checksum, finiteness, geometry and poison
validation.  The caller must still apply its own held-out BPC gate before
adopting the result.

Only the standard library is used.
"""
from __future__ import annotations

import argparse
import array
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
) -> dict[str, Any]:
    """Rewrite ``delta_path`` onto ``base_path``'s tensor layout."""
    base_container = _parse_container(base_path)
    delta_container = _parse_container(delta_path)
    base_names = [name for name, _, _ in base_container["tensors"]]
    delta_names = [name for name, _, _ in delta_container["tensors"]]
    if base_names != delta_names:
        raise UniversalMergeError("tensor name sequences differ")
    delta_arrays = ckpt_mod.load_tensor_arrays(delta_path)

    payloads: list[tuple[str, int, bytes]] = []
    resampled_tensors = 0
    for name, base_nel, _ in base_container["tensors"]:
        src = delta_arrays[name]
        if len(src) != base_nel:
            resampled_tensors += 1
        mapped = _resample_array(src, base_nel)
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
    base_names = [t.get("name") for t in base_summary.get("tensors") or []]
    delta_names = [t.get("name") for t in delta_summary.get("tensors") or []]
    if base_names != delta_names:
        return ["tensor_names_mismatch"]
    base_geo = base_summary.get("geometry") or {}
    delta_geo = delta_summary.get("geometry") or {}
    for key in ckpt_mod.GEOMETRY_KV_KEYS:
        if key in SHAPE_MAPPABLE_GEOMETRY:
            continue
        if key in base_geo or key in delta_geo:
            if base_geo.get(key) != delta_geo.get(key):
                reasons.append(f"locked_geometry_mismatch:{key}")
    for tensor in base_summary.get("tensors") or []:
        if int(tensor.get("n_elems") or 0) <= 0:
            reasons.append(f"empty_base_tensor:{tensor.get('name')}")
            break
    for tensor in delta_summary.get("tensors") or []:
        if int(tensor.get("n_elems") or 0) <= 0:
            reasons.append(f"empty_delta_tensor:{tensor.get('name')}")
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
                        base_path, delta_path, target_path)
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

        accepted = int(report.get("accepted") or 0)
        rejected = int(report.get("rejected_count") or 0)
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
        out.parent.mkdir(parents=True, exist_ok=True)
        staged = workdir / "staged.wubu"
        staged.write_bytes(tmp_out.read_bytes())
        if json_out:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
        staged.replace(out)
        result.update({
            "accepted": True,
            "mode": "resampled" if needs_resample else "native",
            "merged_sha256": sha256_file(out),
            "report": report,
            "delta_norm_ratio": ratio,
        })
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shape-agnostic WuBu checkpoint merge wrapper")
    parser.add_argument("--base", required=True)
    parser.add_argument("--delta", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--outer", required=True,
                        help="path to wubu_aether_outer")
    parser.add_argument("--outer-lr", type=float, default=0.5)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = OuterSpec(outer_lr=args.outer_lr)
    result = merge(
        args.base,
        [{"path": path} for path in args.delta],
        args.out,
        outer_bin=args.outer,
        outer_spec=spec,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"[wubu-universal-merge] accepted={result['accepted']} "
            f"mode={result['mode']} reasons={','.join(result['reasons']) or 'ok'}"
        )
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
