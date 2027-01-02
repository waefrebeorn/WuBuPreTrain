#!/usr/bin/env python3
"""Tests for scripts/wubu_universal_merge.py and its peer-sync wiring.

Everything runs offline against real tiny ``.wubu`` checkpoints built by
``wubu_fast`` and the real ``wubu_aether_outer`` helper.  The evaluation binary
used by the peer-sync test is a deterministic sha256 -> BPC map so adoption
decisions are reproducible without training a full model.
"""
from __future__ import annotations

import array
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_cluster import ckpt as ckpt_mod
from tools.gpu_cluster import outer as outer_mod
from tools.gpu_cluster.protocol import OuterSpec
from scripts import wubu_universal_merge as universal_merge

PEER_SCRIPT = REPO_ROOT / "scripts" / "wubu_peer_sync.py"
PASSED = 0
FAILED = 0


def check(cond: bool, message: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"[PASS] {message}")
    else:
        FAILED += 1
        print(f"[FAIL] {message}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FAKE_EVAL = r'''#!/usr/bin/env python3
import hashlib, json, os, sys

args = sys.argv[1:]
ckpt = args[args.index("--eval") + 1]
spec = args[args.index("--val-domains") + 1]
domains = []
for item in spec.split(","):
    name, _, path = item.partition(":")
    domains.append((name, path))
with open(os.environ["FAKE_EVAL_MAP"], "r", encoding="utf-8") as handle:
    mapping = json.load(handle)
key = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
entry = mapping.get(key)
if entry is None:
    print("no fake bpc for " + key, file=sys.stderr)
    sys.exit(3)
total = 0.0
lines = []
for name, _path in domains:
    bpc = float(entry.get("domains", {}).get(name, entry["bpc"]))
    total += bpc
    lines.append(
        "  domain %-16s (100 tok): loss=0.0000  BPC=%.4f  PPL=1.00" % (name, bpc)
    )
print("  OVERALL val (100 tok): loss=0.0000  BPC=%.4f  PPL=1.00  max_bn2=0.50000" % (
    total / len(domains)))
print("\n".join(lines))
'''


def make_checkpoint(binary: Path, workdir: Path, name: str, *,
                    d_model: int, n_layers: int = 2, steps: int = 1,
                    d_ff: int | None = None) -> Path:
    train = workdir / "train.txt"
    if not train.is_file():
        train.write_text(
            "the quick brown fox jumps over the lazy dog\n" * 64,
            encoding="utf-8")
    out = workdir / f"{name}.wubu"
    proc = subprocess.run(
        [
            str(binary), "--train", str(train), "--scale", "tiny",
            "--d-model", str(d_model), "--n-layers", str(n_layers),
            "--n-heads", "2", "--ctx-len", "32",
            "--ff", str(d_ff if d_ff is not None else d_model * 2),
            "--steps", str(steps),
            "--batch", "4", "--lr", "0.003", "--seed", "7", "--workers", "1",
            "--save", str(out),
        ],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"wubu_fast could not build {name}: {proc.stderr[-800:]}")
    return out


def _per_axis_bilinear(src: array.array, src_shape: tuple[int, int],
                       dst_shape: tuple[int, int]) -> array.array:
    src_rows, src_cols = src_shape
    dst_rows, dst_cols = dst_shape
    row_resampled = [
        universal_merge._resample_array(
            src[r * src_cols:(r + 1) * src_cols], dst_cols)
        for r in range(src_rows)
    ]
    out = array.array("f", [0.0]) * (dst_rows * dst_cols)
    for c in range(dst_cols):
        col = array.array("f", (row_resampled[r][c] for r in range(src_rows)))
        mapped = universal_merge._resample_array(col, dst_rows)
        for r in range(dst_rows):
            out[r * dst_cols + c] = mapped[r]
    return out


def _close_enough(got: array.array, want: array.array, tol: float = 1e-5) -> bool:
    return len(got) == len(want) and all(
        abs(float(a) - float(b)) <= tol for a, b in zip(got, want))


def test_width_mapping(base: Path, wide: Path, work: Path) -> None:
    out = work / "width_resampled.wubu"
    stats = universal_merge.resample_checkpoint(base, wide, out)
    check(stats["resampled_tensors"] > 0,
          "width-map: resample_checkpoint reports changed tensors")
    base_summary = ckpt_mod.summarize_checkpoint(base)
    wide_summary = ckpt_mod.summarize_checkpoint(wide)
    out_summary = ckpt_mod.summarize_checkpoint(out)
    check(not ckpt_mod.validate_summary(out_summary),
          "width-map: resampled checkpoint validates")
    check(not ckpt_mod.geometry_mismatches(base_summary, out_summary),
          "width-map: resampled geometry matches base")

    base_arrays = ckpt_mod.load_tensor_arrays(base)
    wide_arrays = ckpt_mod.load_tensor_arrays(wide)
    out_arrays = ckpt_mod.load_tensor_arrays(out)
    base_d = int(base_summary["geometry"]["d_model"])
    wide_d = int(wide_summary["geometry"]["d_model"])
    base_ff = int(base_summary["geometry"]["d_ff"])
    wide_ff = int(wide_summary["geometry"]["d_ff"])
    vocab = int(base_summary["geometry"]["vocab_size"])

    row_ok = True
    for row in range(vocab):
        src_row = wide_arrays["tok_emb"][row * wide_d:(row + 1) * wide_d]
        expected = universal_merge._resample_array(src_row, base_d)
        got = out_arrays["tok_emb"][row * base_d:(row + 1) * base_d]
        if list(got) != list(expected):
            row_ok = False
            break
    check(row_ok,
          "width-map: tok_emb rows are resampled independently (no row mixing)")

    expected_gate = _per_axis_bilinear(
        wide_arrays["L0.w_gate"], (wide_ff, wide_d), (base_ff, base_d))
    check(_close_enough(out_arrays["L0.w_gate"], expected_gate),
          "width-map: FFN matrix uses per-axis bilinear interpolation")
    check(len(out_arrays["L0.w_gate"]) == base_ff * base_d == len(base_arrays["L0.w_gate"]),
          "width-map: FFN matrix has base geometry")


def _synthetic_summary(geometry: dict, tensors: list[dict]) -> dict:
    return {
        "healthy": True,
        "checksum_ok": True,
        "crc32c_ok": True,
        "n_tensors": len(tensors),
        "total_nans": 0,
        "total_infs": 0,
        "trailing_bytes": 0,
        "errors": [],
        "geometry": geometry,
        "tensors": tensors,
    }


def test_geometry_fail_closed_unit() -> None:
    geometry = {key: 1 for key in ckpt_mod.GEOMETRY_KV_KEYS}
    geometry.update({"d_model": 32, "d_ff": 64, "vocab_size": 256, "n_heads": 2})
    wide_geometry = dict(geometry)
    wide_geometry.update({"d_model": 48, "d_ff": 96})
    base_tensors = [{"name": "tok_emb", "n_elems": 256 * 32}]
    wide_tensors = [{"name": "tok_emb", "n_elems": 256 * 48}]

    missing = universal_merge.shape_mapping_reasons(
        _synthetic_summary({}, base_tensors),
        _synthetic_summary({}, wide_tensors),
    )
    check(any(r.startswith("missing_geometry:") for r in missing),
          "geometry: missing metadata is rejected instead of width-mapped")

    missing_locked = dict(wide_geometry)
    missing_locked.pop("n_heads")
    reasons = universal_merge.shape_mapping_reasons(
        _synthetic_summary(geometry, base_tensors),
        _synthetic_summary(missing_locked, wide_tensors),
    )
    check("missing_geometry:n_heads" in reasons,
          "geometry: any absent locked key rejects width mapping")

    valid = universal_merge.shape_mapping_reasons(
        _synthetic_summary(geometry, base_tensors),
        _synthetic_summary(wide_geometry, wide_tensors),
    )
    check(valid == [], f"geometry: complete width-only metadata still maps ({valid})")

    ambiguous = universal_merge.shape_mapping_reasons(
        _synthetic_summary(geometry, [{"name": "mystery.tensor", "n_elems": 12}]),
        _synthetic_summary(wide_geometry,
                           [{"name": "mystery.tensor", "n_elems": 18}]),
    )
    check("tensor_axis_ambiguous:mystery.tensor" in ambiguous,
          f"geometry: unknown tensor orientation fails closed ({ambiguous})")

    swapped_geometry = dict(geometry)
    swapped_geometry.update({"d_model": 64, "d_ff": 32})
    swapped = universal_merge.shape_mapping_reasons(
        _synthetic_summary(geometry, [{"name": "L0.w_down", "n_elems": 2048}]),
        _synthetic_summary(swapped_geometry,
                           [{"name": "L0.w_down", "n_elems": 2048}]),
    )
    check(swapped == [],
          f"geometry: equal-element axial transposition maps unconditionally ({swapped})")

    ambiguous_equal = universal_merge.shape_mapping_reasons(
        _synthetic_summary(geometry, [{"name": "mystery.tensor", "n_elems": 12}]),
        _synthetic_summary(swapped_geometry,
                           [{"name": "mystery.tensor", "n_elems": 12}]),
    )
    check("tensor_axis_ambiguous:mystery.tensor" in ambiguous_equal,
          f"geometry: unknown equal-element orientation fails closed ({ambiguous_equal})")


def test_axis_resampling_unit() -> None:
    src = array.array("f", [1.0, 2.0, 3.0, 4.0])
    got = universal_merge._resample_2d(src, (2, 2), (2, 3))
    check(list(got) == [1.0, 1.5, 2.0, 3.0, 3.5, 4.0],
          "axis: row-wise resampling does not cross row boundaries")
    grown = universal_merge._resample_2d(src, (2, 2), (3, 2))
    check(list(grown) == [1.0, 2.0, 2.0, 3.0, 3.0, 4.0],
          "axis: column-wise resampling preserves column semantics")
    swapped = universal_merge._resample_2d(
        array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        (2, 4), (4, 2))
    expected_swapped = _per_axis_bilinear(
        array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        (2, 4), (4, 2))
    check(_close_enough(swapped, expected_swapped)
          and not _close_enough(
              swapped,
              array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])),
          "axis: equal-element axis swap resamples rather than raw copy")


def test_tensor_axis_shapes_unit() -> None:
    geometry = {
        "d_model": 32, "d_ff": 64, "vocab_size": 256, "n_heads": 2,
    }
    check(universal_merge.infer_tensor_shape(
        "L0.w_gate", geometry, 64 * 32) == (64, 32),
        "axis: L0.w_gate is (d_ff, d_model)")
    check(universal_merge.infer_tensor_shape(
        "L0.w_down", geometry, 32 * 64) == (32, 64),
        "axis: L0.w_down is (d_model, d_ff)")
    check(universal_merge.infer_tensor_shape(
        "tok_emb", geometry, 256 * 32) == (256, 32),
        "axis: tok_emb is (vocab, d_model)")
    check(universal_merge.infer_tensor_shape(
        "unknown.tensor", geometry, 12) is None,
        "axis: unknown tensor orientation is ambiguous")
    check(universal_merge.infer_tensor_shape(
        "geo_tau", geometry, 1) == (1, 1),
        "axis: geo_tau is a scalar")
    check(universal_merge.infer_tensor_shape(
        "flow_w", geometry, 32 * 32) == (32, 32),
        "axis: flow_w is (d_model, d_model)")
    check(universal_merge.infer_tensor_shape(
        "flow_b", geometry, 32) == (1, 32),
        "axis: flow_b is a d_model vector")
    check(universal_merge.infer_tensor_shape(
        "L0.nest_rot", geometry, 16 * 32) == (16, 32),
        "axis: L0.nest_rot is (d_model/2, d_model)")
    check(universal_merge.infer_tensor_shape(
        "L0.moe_proto", geometry, 2 * 32) == (2, 32),
        "axis: L0.moe_proto is (n_experts, d_model)")
    check(universal_merge.infer_tensor_shape(
        "L0.curv_router", geometry, 4 * 32) == (4, 32),
        "axis: L0.curv_router is (pad_rows, d_model)")
    check(universal_merge.infer_tensor_shape(
        "L0.moe_curv", geometry, 2) == (1, 2),
        "axis: L0.moe_curv is a per-expert vector")
    check(universal_merge.infer_tensor_shape(
        "L0.ssm.nested_gate", geometry, 2) == (1, 2),
        "axis: L0.ssm.nested_gate is a per-ball vector")
    check(universal_merge.infer_tensor_shape(
        "mobius_proj", geometry, 32) == (1, 32),
        "axis: mobius_proj is a d_model vector")
    check(universal_merge.infer_tensor_shape(
        "radial_proj", geometry, 32 * 4) == (32, 4),
        "axis: radial_proj is (d_model, levels)")
    check(universal_merge.infer_tensor_shape(
        "L0.tangent_flow", geometry, 2 * 32 * 8 + 8 + 32) == (1, 552),
        "axis: L0.tangent_flow is a packed bottleneck vector")
    check(universal_merge.infer_tensor_shape(
        "L0.nest_desc", geometry, 2 * 32 * 32 + 4 * 32 + 1) == (1, 2177),
        "axis: L0.nest_desc is a packed level descriptor vector")
    check(universal_merge.infer_tensor_shape(
        "L0.nest_desc", geometry, 2 * 32 * 32 + 4 * 32) is None,
        "axis: L0.nest_desc rejects a non-pack count")
    check(universal_merge.infer_tensor_shape(
        "L0.tangent_flow", geometry, 551) is None,
        "axis: L0.tangent_flow rejects a non-pack count")
    radial_geometry = dict(geometry, ctx_len=16)
    check(universal_merge.infer_tensor_shape(
        "radial_pos", radial_geometry, 16 * 4) == (16, 4),
        "axis: radial_pos is (ctx_len, levels)")
    check(universal_merge.infer_tensor_shape(
        "L0.curv_router", geometry, 4 * 32 + 1) is None,
        "axis: L0.curv_router rejects a non-(pad_rows, d_model) count")


def test_strict_counts_unit() -> None:
    if not hasattr(universal_merge, "_strict_nonnegative_int"):
        check(False, "schema: strict accepted counter validator exists")
        return
    for bad in (True, False, "1", 1.0, None, -1):
        check(not universal_merge._strict_nonnegative_int(bad),
              f"schema: malformed accepted count {bad!r} is rejected")
    check(universal_merge._strict_nonnegative_int(2),
          "schema: non-negative integer accepted count is required")


def test_outer_default_report_unit(work: Path) -> None:
    out_path = work / "default_reject.wubu"
    expected = Path(str(out_path) + ".outer.json")
    rejected = {
        "accepted": False,
        "reasons": ["forced_rejection"],
        "mode": "rejected",
    }
    raised = False
    with mock.patch.object(universal_merge, "merge", return_value=rejected):
        try:
            outer_mod.run_outer(
                "dummy-outer",
                base_path=work / "base.wubu",
                deltas=[{"path": work / "delta.wubu"}],
                out_path=out_path,
                outer=OuterSpec(),
                shape_agnostic=True,
            )
        except outer_mod.OuterError:
            raised = True
    check(raised, "outer: shape-agnostic rejection raises OuterError")
    check(expected.is_file(),
          "outer: shape-agnostic rejection persists the default report")
    if expected.is_file():
        payload = json.loads(expected.read_text(encoding="utf-8"))
        check(payload.get("accepted") == 0
              and payload.get("reasons") == ["forced_rejection"],
              "outer: persisted rejection report records zero accepted deltas")


def test_stage_output_unit(work: Path) -> None:
    if not hasattr(universal_merge, "_stage_merge_output"):
        check(False, "staging: same-filesystem output staging helper exists")
        return
    src = work / "stage_source.wubu"
    src.write_bytes(b"payload")
    out = work / "stage_target" / "out.wubu"
    seen: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(source: object, target: object) -> None:
        seen.append((Path(source), Path(target)))
        real_replace(source, target)

    with mock.patch.object(universal_merge.os, "replace", spy_replace):
        universal_merge._stage_merge_output(src, out)
    check(out.read_bytes() == b"payload", "staging: output bytes are moved")
    check(bool(seen) and seen[-1][0].parent == out.parent,
          "staging: temporary file lives beside the output mount")

    fail_out = work / "stage_fail" / "out.wubu"

    def fail_cross_device(source: object, target: object) -> None:
        if Path(target) == fail_out:
            raise OSError(errno.EXDEV, "simulated cross-device replace")
        real_replace(source, target)

    raised = False
    with mock.patch.object(universal_merge.os, "replace", fail_cross_device):
        try:
            universal_merge._stage_merge_output(src, fail_out)
        except OSError:
            raised = True
    check(raised and not fail_out.exists(),
          "staging: cross-device failure leaves no output")
    check(not list(fail_out.parent.glob("*.staged")),
          "staging: failed staging file is cleaned up")


def test_swapped_width_mapping(base: Path, swapped: Path, work: Path) -> None:
    base_summary = ckpt_mod.summarize_checkpoint(base)
    swapped_summary = ckpt_mod.summarize_checkpoint(swapped)
    base_d = int(base_summary["geometry"]["d_model"])
    base_ff = int(base_summary["geometry"]["d_ff"])
    swapped_d = int(swapped_summary["geometry"]["d_model"])
    swapped_ff = int(swapped_summary["geometry"]["d_ff"])
    check(base_d * base_ff == swapped_d * swapped_ff and base_d != swapped_d,
          "swapped-map: fixture has equal element counts with transposed widths")

    map_reasons = universal_merge.shape_mapping_reasons(
        base_summary, swapped_summary)
    check(map_reasons == [],
          f"swapped-map: equal-element axial transposition maps ({map_reasons})")

    out = work / "swapped_resampled.wubu"
    stats = universal_merge.resample_checkpoint(base, swapped, out)
    out_arrays = ckpt_mod.load_tensor_arrays(out)
    swapped_arrays = ckpt_mod.load_tensor_arrays(swapped)
    expected_down = _per_axis_bilinear(
        swapped_arrays["L0.w_down"], (swapped_d, swapped_ff), (base_d, base_ff))
    check(stats["resampled_tensors"] > 0,
          "swapped-map: resample_checkpoint reports changed tensors")
    check(_close_enough(out_arrays["L0.w_down"], expected_down),
          "swapped-map: L0.w_down is resampled per axis, not raw-copied")
    check(not _close_enough(out_arrays["L0.w_down"],
                            swapped_arrays["L0.w_down"]),
          "swapped-map: resampled L0.w_down differs from raw transposed bytes")


def test_outer_boundary(outer_bin: Path, base: Path, wide: Path, work: Path) -> None:
    out_native = work / "outer_native.wubu"
    raised = False
    try:
        outer_mod.run_outer(
            outer_bin, base_path=base,
            deltas=[{"path": wide, "weight": 1.0, "staleness": 0.0}],
            out_path=out_native, outer=OuterSpec(outer_lr=0.5),
            step_add=0, tokens_add=0, round_id=0,
        )
    except outer_mod.OuterError:
        raised = True
    check(raised, "outer: default rejects width-mismatched delta")
    check(not out_native.exists(),
          "outer: rejected merge produces no output")

    out_agnostic = work / "outer_agnostic.wubu"
    report = outer_mod.run_outer(
        outer_bin, base_path=base,
        deltas=[{"path": wide, "weight": 1.0, "staleness": 0.0}],
        out_path=out_agnostic, outer=OuterSpec(outer_lr=0.5),
        step_add=0, tokens_add=0, round_id=0, shape_agnostic=True,
    )
    check(out_agnostic.is_file(),
          "outer: shape_agnostic=True writes merged checkpoint")
    check(report.get("merge_mode") == "resampled",
          "outer: report records resampled merge mode")
    default_report = Path(str(out_agnostic) + ".outer.json")
    check(default_report.is_file(),
          "outer: shape-agnostic success writes the default report")
    base_summary = ckpt_mod.summarize_checkpoint(base)
    merged_summary = ckpt_mod.summarize_checkpoint(out_agnostic)
    check(not ckpt_mod.validate_summary(merged_summary),
          "outer: resampled output is a valid checkpoint")
    check(not ckpt_mod.geometry_mismatches(base_summary, merged_summary),
          "outer: resampled output matches base geometry")

    reject_out = work / "outer_reject_default.wubu"
    reject_report = Path(str(reject_out) + ".outer.json")
    rejected = False
    try:
        outer_mod.run_outer(
            outer_bin, base_path=base, deltas=[], out_path=reject_out,
            outer=OuterSpec(outer_lr=0.5), step_add=0, tokens_add=0,
            round_id=0, shape_agnostic=True,
        )
    except outer_mod.OuterError:
        rejected = True
    check(rejected, "outer: shape-agnostic rejection raises OuterError")
    check(reject_report.is_file(),
          "outer: shape-agnostic rejection persists the default report")
    if reject_report.is_file():
        payload = json.loads(reject_report.read_text(encoding="utf-8"))
        check(payload.get("accepted") == 0 and bool(payload.get("reasons")),
              "outer: default rejection report has zero accepted and reasons")


def test_wrapper(outer_bin: Path, base: Path, wide: Path, deep: Path,
                 work: Path) -> None:
    out = work / "wrapper_merged.wubu"
    result = universal_merge.merge(
        base, [{"path": wide, "weight": 1.0, "staleness": 0.0}], out,
        outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
    )
    check(result["accepted"], f"wrapper: accepts width-mismatched delta ({result['reasons']})")
    check(result["mode"] == "resampled",
          "wrapper: reports resampled mode")
    check(result["resampled_tensors"] > 0,
          "wrapper: records resampled tensor count")
    check(out.is_file(), "wrapper: writes accepted checkpoint")
    check(result["merged_sha256"] == sha256_file(out),
          "wrapper: merged sha matches output file")
    base_summary = ckpt_mod.summarize_checkpoint(base)
    merged_summary = ckpt_mod.summarize_checkpoint(out)
    check(not ckpt_mod.validate_summary(merged_summary),
          "wrapper: merged checkpoint validates")
    check([t["name"] for t in merged_summary["tensors"]]
          == [t["name"] for t in base_summary["tensors"]],
          "wrapper: merged tensor names match base")
    check(not ckpt_mod.geometry_mismatches(base_summary, merged_summary),
          "wrapper: merged geometry matches base")

    map_reasons = universal_merge.shape_mapping_reasons(
        base_summary, ckpt_mod.summarize_checkpoint(wide))
    check(map_reasons == [],
          "wrapper: width-only mismatch is shape-mappable")

    deep_out = work / "deep_merged.wubu"
    deep_result = universal_merge.merge(
        base, [{"path": deep, "weight": 1.0, "staleness": 0.0}], deep_out,
        outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
    )
    check(not deep_result["accepted"],
          "wrapper: layer-count mismatch is rejected")
    check(any("tensor_names_mismatch" in reason
              for reason in deep_result["reasons"]),
          "wrapper: layer-count rejection names tensor_names_mismatch")
    check(not deep_out.exists(),
          "wrapper: rejected structural merge leaves no output")

    missing_out = work / "missing_merged.wubu"
    missing_result = universal_merge.merge(
        base, [{"path": work / "does_not_exist.wubu"}], missing_out,
        outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
    )
    check(not missing_result["accepted"],
          "wrapper: missing delta is rejected")
    check(not missing_out.exists(),
          "wrapper: missing delta leaves no output")

    bad_outer_out = work / "no_outer.wubu"
    bad_outer = universal_merge.merge(
        base, [{"path": wide}], bad_outer_out,
        outer_bin=work / "no_such_outer",
    )
    check(not bad_outer["accepted"] and "outer_bin_unavailable" in bad_outer["reasons"],
          "wrapper: missing outer binary fails closed")
    check(not bad_outer_out.exists(),
          "wrapper: missing outer binary leaves no output")


def test_wrapper_regressions(outer_bin: Path, base: Path, wide: Path,
                             work: Path) -> None:
    base_summary = ckpt_mod.summarize_checkpoint(base)
    wide_summary = ckpt_mod.summarize_checkpoint(wide)

    missing_geo_base = dict(base_summary)
    missing_geo_wide = dict(wide_summary)
    missing_geo_base["geometry"] = {}
    missing_geo_wide["geometry"] = {}
    reasons = universal_merge.shape_mapping_reasons(
        missing_geo_base, missing_geo_wide)
    check(any(r.startswith("missing_geometry:") for r in reasons),
          "wrapper: absent geometry metadata fails closed")

    axis_out = work / "axis_resampled.wubu"
    axis_info = universal_merge.resample_checkpoint(
        base, wide, axis_out,
        base_summary=base_summary, delta_summary=wide_summary)
    wide_arrays = ckpt_mod.load_tensor_arrays(wide)
    axis_arrays = ckpt_mod.load_tensor_arrays(axis_out)
    src_row0 = array.array("f", wide_arrays["L0.w_in"][:48])
    expected_row0 = universal_merge._resample_array(src_row0, 32)
    got_row0 = axis_arrays["L0.w_in"][:32]
    check(axis_info["resampled_tensors"] > 0,
          "wrapper: resample_checkpoint reports changed tensors")
    check(all(abs(float(got_row0[i]) - float(expected_row0[i])) < 1e-5
              for i in range(32)),
          "wrapper: resampled matrix row 0 depends only on source row 0")

    malformed_out = work / "malformed_outer.wubu"
    with mock.patch.object(
            universal_merge.outer_mod, "run_outer",
            return_value={"accepted": True, "rejected_count": 0}):
        malformed = universal_merge.merge(
            base, [{"path": base}], malformed_out,
            outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
        )
    check(not malformed["accepted"]
          and "outer_report_malformed" in malformed["reasons"],
          "wrapper: boolean accepted count is rejected as malformed")
    check(not malformed_out.exists(),
          "wrapper: malformed outer report leaves no output")

    poison_out = work / "poison_outer.wubu"
    with mock.patch.object(
            universal_merge.ckpt_mod, "poison_reasons",
            return_value=["poison_norm:tok_emb"]):
        poison = universal_merge.merge(
            base, [{"path": base}], poison_out,
            outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
        )
    check(not poison["accepted"]
          and any("merge_poison" in reason for reason in poison["reasons"]),
          "wrapper: poisoned merge is rejected")
    check(not poison_out.exists(),
          "wrapper: poisoned merge leaves no output")

    stage_out = work / "stage_target" / "merged.wubu"
    stage_report = work / "stage_target" / "merged.json"
    real_replace = universal_merge.os.replace
    staged_paths: list[Path] = []

    def spy_replace(source: object, target: object) -> None:
        if Path(target) == stage_out:
            staged_paths.append(Path(source))
        real_replace(source, target)

    with mock.patch.object(universal_merge.os, "replace", spy_replace):
        staged = universal_merge.merge(
            base, [{"path": base}], stage_out,
            outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
            json_out=stage_report,
        )
    check(staged["accepted"], "wrapper: staged output is accepted")
    check(bool(staged_paths) and staged_paths[-1].parent == stage_out.parent,
          "wrapper: staged output lives beside the final checkpoint")
    check(stage_report.is_file(),
          "wrapper: accepted merge writes the requested report")

    fail_out = work / "stage_failure" / "merged.wubu"
    fail_report = work / "stage_failure" / "merged.json"

    def fail_cross_device(source: object, target: object) -> None:
        if Path(target) == fail_out:
            raise OSError(errno.EXDEV, "simulated cross-device replace")
        real_replace(source, target)

    try:
        with mock.patch.object(
                universal_merge.os, "replace", fail_cross_device):
            failed = universal_merge.merge(
                base, [{"path": base}], fail_out,
                outer_bin=outer_bin, outer_spec=OuterSpec(outer_lr=0.5),
                json_out=fail_report,
            )
    except OSError as exc:
        failed = {"accepted": False, "reasons": [f"uncaught:{exc}"]}
    check(not failed["accepted"],
          "wrapper: output staging failure rejects the merge")
    check(not fail_report.exists(),
          "wrapper: failed output staging does not write a report first")
    check(not fail_out.exists(),
          "wrapper: failed output staging leaves no checkpoint")
    check(not list(fail_out.parent.glob("*.staged")),
          "wrapper: failed output staging cleans the temporary file")


def run_peer_sync(transport_root: Path, node: str, ckpt_dir: Path,
                  val: Path, fake_bin: Path, env_map: Path,
                  outer_bin: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["WUBU_PEER_SYNC_TRANSPORT"] = f"local:{transport_root}"
    env["FAKE_EVAL_MAP"] = str(env_map)
    env["WUBU_PEER_SYNC_OUTER_BIN"] = str(outer_bin)
    return subprocess.run(
        [
            sys.executable, str(PEER_SCRIPT), "sync",
            "--repo", "owner/repo", "--node", node,
            "--ckpt-dir", str(ckpt_dir), "--bin", str(fake_bin),
            "--val", str(val),
        ],
        capture_output=True, text=True, env=env, timeout=300,
    )


def write_manifest(transport_root: Path, node: str, ckpt: Path,
                   val_record: dict, *, base_sha: str) -> None:
    peer_dir = transport_root / "peers" / node
    peer_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, peer_dir / "wubu.best.wubu")
    manifest = {
        "schema": "wubu.peer_sync.manifest",
        "node": node,
        "git_commit": "deadbeef",
        "step": 1,
        "tokens_seen": 100,
        "sha256": sha256_file(ckpt),
        "size_bytes": ckpt.stat().st_size,
        "bpc": 2.0,
        "domains": {"val": 2.0},
        "val_files": [val_record],
        "checkpoint_key": f"peers/{node}/wubu.best.wubu",
        "base_sha256": base_sha,
        "lineage": [base_sha],
        "updated_at": "2026-01-01T00:00:00Z",
    }
    (peer_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")


def test_peer_sync_integration(binary: Path, outer_bin: Path,
                               local_ckpt: Path, peer_ckpt: Path,
                               work: Path) -> None:
    spec = OuterSpec(outer_lr=0.5, momentum=0.0, staleness_decay=0.0,
                     consensus_blend=0.0)
    premerged = work / "premerged.wubu"
    pre = universal_merge.merge(
        local_ckpt,
        [{"path": peer_ckpt, "weight": 1.0, "staleness": 0.0}],
        premerged,
        outer_bin=outer_bin, outer_spec=spec,
        step_add=0, tokens_add=0, round_id=0,
    )
    if not pre["accepted"]:
        check(False, f"peer-sync: precompute merge failed {pre['reasons']}")
        return

    fake_bin = work / "fake_eval.py"
    fake_bin.write_text(FAKE_EVAL, encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    val = work / "val.txt"
    val.write_text("the quick brown fox jumps over the lazy dog\n" * 32,
                   encoding="utf-8")
    val_record = {
        "name": "val",
        "sha256": sha256_file(val),
        "bytes": val.stat().st_size,
    }
    bpc_map = {
        sha256_file(local_ckpt): {"bpc": 2.5, "domains": {"val": 2.5}},
        sha256_file(peer_ckpt): {"bpc": 2.0, "domains": {"val": 2.0}},
        pre["merged_sha256"]: {"bpc": 1.8, "domains": {"val": 1.8}},
    }
    env_map = work / "fake_eval_map.json"
    env_map.write_text(json.dumps(bpc_map), encoding="utf-8")

    transport = work / "transport"
    shared_base = "a" * 64
    write_manifest(transport, "grokbot", peer_ckpt, val_record,
                   base_sha=shared_base)
    (transport / "val").mkdir(parents=True, exist_ok=True)
    shutil.copy2(val, transport / f"val/{val_record['sha256']}.txt")

    local_dir = work / "local"
    local_dir.mkdir()
    shutil.copy2(local_ckpt, local_dir / "wubu.best.wubu")
    (local_dir / "peer_sync_state.json").write_text(json.dumps({
        "base_sha256": shared_base,
        "lineage": [shared_base, sha256_file(local_ckpt)],
    }), encoding="utf-8")

    proc = run_peer_sync(transport, "hermes", local_dir, val, fake_bin,
                         env_map, outer_bin)
    check(proc.returncode == 0,
          f"peer-sync: exits 0 ({proc.stderr[-200:]})")
    adopt = local_dir / "peer_adopt.wubu"
    check(adopt.is_file(),
          "peer-sync: adopts the shape-agnostic merged checkpoint")
    if adopt.is_file():
        check(sha256_file(adopt) == pre["merged_sha256"],
              "peer-sync: adopted bytes match the wrapper output")
    result = json.loads((local_dir / "peer_sync_result.json").read_text())
    check(result.get("adopted") and result["adopted"].get("mode") == "merge",
          "peer-sync: result records merge adoption")
    attempt = next((a for a in result.get("attempts") or []
                    if a.get("peer") == "grokbot"), {})
    check(attempt.get("merge_mode") == "resampled",
          "peer-sync: attempt records resampled merge mode")
    check(attempt.get("status") == "accepted",
          "peer-sync: shape-agnostic candidate is accepted only via merge")


def test_cli_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(PEER_SCRIPT), "sync", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    help_text = proc.stdout
    check(proc.returncode == 0, "cli: peer-sync --help exits 0")
    for flag in ("--repo", "--node", "--ckpt-dir", "--bin", "--val"):
        check(flag in help_text, f"cli: existing flag {flag} preserved")


def main() -> int:
    if "--unit" in sys.argv:
        work = Path(tempfile.mkdtemp(prefix="wubu_universal_merge_unit_"))
        try:
            test_geometry_fail_closed_unit()
            test_axis_resampling_unit()
            test_tensor_axis_shapes_unit()
            test_strict_counts_unit()
            test_outer_default_report_unit(work)
            test_stage_output_unit(work)
            print(f"\n{PASSED} passed, {FAILED} failed")
            return 0 if FAILED == 0 else 1
        finally:
            shutil.rmtree(work, ignore_errors=True)
    binary = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (REPO_ROOT / "wubu_fast")
    outer_bin = (Path(sys.argv[2]).resolve() if len(sys.argv) > 2
                 else (REPO_ROOT / "wubu_aether_outer"))
    if not binary.is_file():
        print(f"missing binary: {binary}")
        return 2
    if not outer_bin.is_file():
        print(f"missing outer binary: {outer_bin}")
        return 2
    work = Path(tempfile.mkdtemp(prefix="wubu_universal_merge_test_"))
    try:
        test_geometry_fail_closed_unit()
        test_axis_resampling_unit()
        test_tensor_axis_shapes_unit()
        test_strict_counts_unit()
        test_outer_default_report_unit(work)
        test_stage_output_unit(work)
        base = make_checkpoint(binary, work, "base", d_model=32, steps=1)
        wide = make_checkpoint(binary, work, "wide", d_model=48, steps=3)
        swapped = make_checkpoint(binary, work, "swapped", d_model=64,
                                  d_ff=32, steps=3)
        deep = make_checkpoint(binary, work, "deep", d_model=32, n_layers=3, steps=1)
        local_ckpt = make_checkpoint(binary, work, "local", d_model=32, steps=2)
        peer_ckpt = make_checkpoint(binary, work, "peer", d_model=48, steps=4)

        test_outer_boundary(outer_bin, base, wide, work)
        test_width_mapping(base, wide, work)
        test_swapped_width_mapping(base, swapped, work)
        test_wrapper(outer_bin, base, wide, deep, work)
        test_wrapper_regressions(outer_bin, base, wide, work)
        test_peer_sync_integration(binary, outer_bin, local_ckpt, peer_ckpt, work)
        test_cli_flags()

        print(f"\n{PASSED} passed, {FAILED} failed")
        return 0 if FAILED == 0 else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
