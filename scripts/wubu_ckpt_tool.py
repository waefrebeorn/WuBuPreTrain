#!/usr/bin/env python3
"""
wubu_ckpt_tool.py -- Self-Describing .wubu Checkpoint Inspector, Verifier, Diff,
SHA-256 Manifest Protector & Train/Val Overlap Detector.

Pure Python stdlib (zero third-party dependencies).
Implements Wave 2C improvements:
  - W2500-2048: Strict tensor payload length guard
  - W2500-2057: Empty checkpoint rejection (n_tensors == 0)
  - W2500-2378: Best checkpoint protection via atomic SHA-256 manifest
  - W2500-2397: Train/val n-gram hash intersection overlap detector
"""

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

WUBU_MAGIC = b"WUBUWUBU"
HEADER_FMT = "<8sIIQQddQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 56 bytes

KV_U32 = 1
KV_F32 = 2
KV_F64 = 3
KV_STR = 4
KV_U64 = 5
KV_F32_ARR = 6

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1


def fnv1a_64_update(h: int, data: bytes) -> int:
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wubu_manifest_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def parse_wubu_checkpoint(path: str, load_tensor_data: bool = False) -> dict:
    if not os.path.isfile(path):
        raise ValueError(f"checkpoint not found: {path}")
    file_size = os.path.getsize(path)
    if file_size < HEADER_SIZE:
        raise ValueError(f"file too small ({file_size} < {HEADER_SIZE} bytes)")

    with open(path, "rb") as f:
        raw = f.read()

    magic, n_kv, n_tensors, step, tokens_seen, best_val_bpc, last_train_loss, stored_cksum = struct.unpack_from(
        HEADER_FMT, raw, 0
    )
    if magic != WUBU_MAGIC:
        raise ValueError(f"invalid magic {magic!r} (expected {WUBU_MAGIC!r})")
    if n_tensors == 0:
        raise ValueError("empty checkpoint rejected (n_tensors == 0)")

    hdr_zero = struct.pack(
        HEADER_FMT, magic, n_kv, n_tensors, step, tokens_seen, best_val_bpc, last_train_loss, 0
    )
    payload = memoryview(raw)[HEADER_SIZE:]
    payload_len = len(payload)

    # Verify FNV-1a checksum
    calc_cksum = fnv1a_64_update(FNV_OFFSET, hdr_zero)
    calc_cksum = fnv1a_64_update(calc_cksum, raw[HEADER_SIZE:])
    checksum_ok = (calc_cksum == stored_cksum)

    pos = 0
    kv = {}
    for i in range(n_kv):
        if pos + 4 > payload_len:
            raise ValueError(f"truncated KV header at entry {i}")
        (klen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        if pos + klen + 8 > payload_len:
            raise ValueError(f"truncated KV key/meta at entry {i}")
        key = bytes(payload[pos:pos + klen]).decode("utf-8", errors="replace")
        pos += klen
        vtype, vlen = struct.unpack_from("<II", payload, pos)
        pos += 8
        if pos + vlen > payload_len:
            raise ValueError(f"truncated KV value for '{key}'")
        vbytes = bytes(payload[pos:pos + vlen])
        pos += vlen
        if vtype == KV_U32 and vlen == 4:
            kv[key] = struct.unpack("<I", vbytes)[0]
        elif vtype == KV_F32 and vlen == 4:
            kv[key] = round(struct.unpack("<f", vbytes)[0], 7)
        elif vtype == KV_F64 and vlen == 8:
            kv[key] = struct.unpack("<d", vbytes)[0]
        elif vtype == KV_STR:
            kv[key] = vbytes.decode("utf-8", errors="replace")
        elif vtype == KV_U64 and vlen == 8:
            u64 = struct.unpack("<Q", vbytes)[0]
            kv[key] = f"0x{u64:016x}" if key.endswith("_hash") else u64
        elif vtype == KV_F32_ARR and vlen % 4 == 0:
            n_f = vlen // 4
            vals = struct.unpack(f"<{n_f}f", vbytes)
            kv[key] = [round(v, 5) for v in vals]
        else:
            kv[key] = f"<type={vtype},len={vlen}>"

    tensors = []
    tensor_arrays = {} if load_tensor_data else None
    total_elems = 0
    total_nans = 0
    total_infs = 0

    for i in range(n_tensors):
        if pos + 4 > payload_len:
            raise ValueError(f"truncated tensor name length at index {i}")
        (nlen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        if pos + nlen + 8 > payload_len:
            raise ValueError(f"truncated tensor header at index {i}")
        tname = bytes(payload[pos:pos + nlen]).decode("utf-8", errors="replace")
        pos += nlen
        (nel,) = struct.unpack_from("<Q", payload, pos)
        pos += 8
        nbytes = nel * 4
        if nbytes > payload_len - pos:
            raise ValueError(f"tensor payload length guard triggered for '{tname}': need {nbytes}, have {payload_len - pos}")
        arr = array.array("f")
        arr.frombytes(payload[pos:pos + nbytes])
        if sys.byteorder != "little":
            arr.byteswap()
        pos += nbytes

        t_nan = 0
        t_inf = 0
        t_min = float("inf")
        t_max = float("-inf")
        t_sum = 0.0
        t_sq = 0.0
        for v in arr:
            if math.isnan(v):
                t_nan += 1
            elif math.isinf(v):
                t_inf += 1
            else:
                if v < t_min:
                    t_min = v
                if v > t_max:
                    t_max = v
                t_sum += v
                t_sq += v * v
        finite_n = nel - t_nan - t_inf
        t_mean = (t_sum / finite_n) if finite_n > 0 else 0.0
        t_l2 = math.sqrt(t_sq)
        if finite_n == 0:
            t_min = 0.0
            t_max = 0.0

        total_elems += nel
        total_nans += t_nan
        total_infs += t_inf
        tensors.append({
            "name": tname,
            "n_elems": nel,
            "min": round(t_min, 6),
            "max": round(t_max, 6),
            "mean": round(t_mean, 6),
            "l2_norm": round(t_l2, 6),
            "nan_count": t_nan,
            "inf_count": t_inf,
        })
        if load_tensor_data:
            tensor_arrays[tname] = arr

    trailing_bytes = payload_len - pos
    journal_info = None
    jpath = path + ".journal"
    if os.path.isfile(jpath):
        try:
            with open(jpath, "rb") as jf:
                jraw = jf.read(40)
            if len(jraw) == 40:
                j_step, j_tok, j_pcrc, j_ocrc, j_comm, _ = struct.unpack("<QQQQII", jraw)
                journal_info = {
                    "path": jpath,
                    "step": j_step,
                    "tokens_seen": j_tok,
                    "param_crc": f"0x{j_pcrc:016x}",
                    "opt_crc": f"0x{j_ocrc:016x}",
                    "committed": bool(j_comm),
                }
        except OSError:
            journal_info = {"path": jpath, "error": "unreadable"}
    return {
        "path": path,
        "file_size": file_size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "magic": magic.decode("ascii"),
        "n_kv": n_kv,
        "n_tensors": n_tensors,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_bpc": best_val_bpc,
        "last_train_loss": last_train_loss,
        "fnv1a_stored": f"0x{stored_cksum:016x}",
        "fnv1a_computed": f"0x{calc_cksum:016x}",
        "checksum_ok": checksum_ok,
        "trailing_bytes": trailing_bytes,
        "total_elems": total_elems,
        "total_nans": total_nans,
        "total_infs": total_infs,
        "healthy": bool(checksum_ok and trailing_bytes == 0 and total_nans == 0 and total_infs == 0 and n_tensors > 0),
        "journal": journal_info,
        "kv": kv,
        "tensors": tensors,
        "_arrays": tensor_arrays,
    }


def cmd_inspect(args) -> int:
    info = parse_wubu_checkpoint(args.checkpoint, load_tensor_data=False)
    info.pop("_arrays", None)
    if args.json:
        if not args.tensors:
            info["tensors_count"] = len(info.pop("tensors"))
        print(json.dumps(info, indent=2))
        return 0 if info["healthy"] else 1

    print(f"=== WuBu Checkpoint: {info['path']} ===")
    print(f"size={info['file_size']} bytes | sha256={info['sha256'][:16]}... | healthy={info['healthy']}")
    print(
        f"step={info['step']} | tokens={info['tokens_seen']} | "
        f"best_val_bpc={info['best_val_bpc']:.4f} | last_train_loss={info['last_train_loss']:.4f}"
    )
    print(
        f"fnv1a={info['fnv1a_stored']} (ok={info['checksum_ok']}) | "
        f"kv={info['n_kv']} | tensors={info['n_tensors']} ({info['total_elems']} floats) | "
        f"nans={info['total_nans']} infs={info['total_infs']} trailing={info['trailing_bytes']}"
    )
    print("KV metadata:", json.dumps(info["kv"], sort_keys=True))
    if args.tensors:
        print(f"{'Tensor':<36} {'Elems':>10} {'L2':>10} {'Min':>10} {'Max':>10} {'NaN':>4} {'Inf':>4}")
        for t in info["tensors"]:
            print(
                f"{t['name']:<36} {t['n_elems']:>10} {t['l2_norm']:>10.4f} "
                f"{t['min']:>10.4f} {t['max']:>10.4f} {t['nan_count']:>4} {t['inf_count']:>4}"
            )
    return 0 if info["healthy"] else 1


def cmd_verify(args) -> int:
    try:
        info = parse_wubu_checkpoint(args.checkpoint, load_tensor_data=False)
    except Exception as exc:
        if args.json:
            print(json.dumps({"healthy": False, "error": str(exc)}))
        else:
            sys.stderr.write(f"[ckpt_tool] FAIL {args.checkpoint}: {exc}\n")
        return 1
    info.pop("_arrays", None)
    kv_fsize = info.get("kv", {}).get("file_size_bytes")
    try:
        file_size_ok = (kv_fsize is None) or (int(kv_fsize) == int(info["file_size"]))
    except (TypeError, ValueError):
        file_size_ok = False
    healthy_all = bool(info["healthy"] and file_size_ok)
    summary = {
        "path": info["path"],
        "healthy": healthy_all,
        "checksum_ok": info["checksum_ok"],
        "file_size_ok": file_size_ok,
        "file_size": info["file_size"],
        "n_tensors": info["n_tensors"],
        "total_elems": info["total_elems"],
        "total_nans": info["total_nans"],
        "total_infs": info["total_infs"],
        "trailing_bytes": info["trailing_bytes"],
        "step": info["step"],
        "best_val_bpc": info["best_val_bpc"],
        "sha256": info["sha256"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        status = "OK" if healthy_all else "FAIL"
        print(
            f"[ckpt_tool] {status} {info['path']} | step={info['step']} "
            f"tensors={info['n_tensors']} elems={info['total_elems']} "
            f"fnv1a_ok={info['checksum_ok']} size_ok={file_size_ok} nans={info['total_nans']} infs={info['total_infs']}"
        )
    return 0 if healthy_all else 1


def cmd_diff(args) -> int:
    a = parse_wubu_checkpoint(args.ckpt_a, load_tensor_data=True)
    b = parse_wubu_checkpoint(args.ckpt_b, load_tensor_data=True)
    kv_diffs = {}
    all_keys = sorted(set(a["kv"].keys()) | set(b["kv"].keys()))
    for k in all_keys:
        va = a["kv"].get(k)
        vb = b["kv"].get(k)
        if va != vb:
            kv_diffs[k] = {"a": va, "b": vb}

    arr_a = a["_arrays"]
    arr_b = b["_arrays"]
    only_a = sorted(set(arr_a.keys()) - set(arr_b.keys()))
    only_b = sorted(set(arr_b.keys()) - set(arr_a.keys()))
    common = sorted(set(arr_a.keys()) & set(arr_b.keys()))

    tensor_deltas = []
    total_l2_sq = 0.0
    for name in common:
        xa, xb = arr_a[name], arr_b[name]
        if len(xa) != len(xb):
            tensor_deltas.append({"name": name, "shape_mismatch": [len(xa), len(xb)]})
            continue
        sq = 0.0
        mx = 0.0
        for u, v in zip(xa, xb):
            d = abs(v - u)
            if d > mx:
                mx = d
            sq += d * d
        total_l2_sq += sq
        tensor_deltas.append({
            "name": name,
            "n_elems": len(xa),
            "l2_delta": round(math.sqrt(sq), 6),
            "max_abs_delta": round(mx, 6),
        })

    result = {
        "ckpt_a": args.ckpt_a,
        "ckpt_b": args.ckpt_b,
        "step_delta": int(b["step"]) - int(a["step"]),
        "tokens_delta": int(b["tokens_seen"]) - int(a["tokens_seen"]),
        "best_val_bpc_delta": round(b["best_val_bpc"] - a["best_val_bpc"], 6),
        "kv_diffs": kv_diffs,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "total_l2_delta": round(math.sqrt(total_l2_sq), 6),
        "top_changed_tensors": sorted(
            [t for t in tensor_deltas if "l2_delta" in t],
            key=lambda x: x["l2_delta"],
            reverse=True,
        )[:10],
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"=== WuBu Checkpoint Diff ===")
        print(f"A: {args.ckpt_a} (step={a['step']}, bpc={a['best_val_bpc']:.4f})")
        print(f"B: {args.ckpt_b} (step={b['step']}, bpc={b['best_val_bpc']:.4f})")
        print(f"step_delta={result['step_delta']:+d} | bpc_delta={result['best_val_bpc_delta']:+.4f} | total_l2_delta={result['total_l2_delta']:.6f}")
        if kv_diffs:
            print("KV diffs:", json.dumps(kv_diffs, sort_keys=True))
        if only_a or only_b:
            print(f"only_in_a={only_a} | only_in_b={only_b}")
        for t in result["top_changed_tensors"][:5]:
            print(f"  {t['name']:<32} l2_delta={t['l2_delta']:.6f} max_abs={t['max_abs_delta']:.6f}")
    return 0


def cmd_manifest(args) -> int:
    info = parse_wubu_checkpoint(args.checkpoint, load_tensor_data=False)
    if args.write:
        if not info["healthy"]:
            sys.stderr.write(f"[ckpt_tool] refusing to seal unhealthy checkpoint: {args.checkpoint}\n")
            return 1
        manifest = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint": os.path.basename(args.checkpoint),
            "file_size": info["file_size"],
            "sha256": info["sha256"],
            "fnv1a": info["fnv1a_stored"],
            "step": info["step"],
            "tokens_seen": info["tokens_seen"],
            "best_val_bpc": info["best_val_bpc"],
            "n_tensors": info["n_tensors"],
            "total_elems": info["total_elems"],
            "healthy": True,
        }
        atomic_write_json(args.write, manifest)
        print(f"[ckpt_tool] sealed manifest {args.write} (sha256={info['sha256'][:16]}..., step={info['step']})")
        return 0
    if args.verify:
        if not os.path.isfile(args.verify):
            sys.stderr.write(f"[ckpt_tool] manifest missing: {args.verify}\n")
            return 1
        try:
            with open(args.verify, "r", encoding="utf-8") as f:
                m = json.load(f)
            if not isinstance(m, dict):
                raise ValueError("manifest is not a JSON object")
            manifest_size = int(m.get("file_size", -1))
        except (OSError, ValueError, TypeError) as exc:
            sys.stderr.write(f"[ckpt_tool] manifest unreadable: {args.verify}: {exc}\n")
            return 1
        ok = (
            info["healthy"]
            and m.get("sha256") == info["sha256"]
            and m.get("fnv1a") == info["fnv1a_stored"]
            and manifest_size == info["file_size"]
        )
        if ok:
            print(f"[ckpt_tool] manifest VERIFIED: {args.checkpoint} matches {args.verify}")
            return 0
        sys.stderr.write(f"[ckpt_tool] manifest MISMATCH for {args.checkpoint} vs {args.verify}\n")
        return 1
    sys.stderr.write("[ckpt_tool] specify --write or --verify for manifest\n")
    return 2


def _extract_ngram_hashes(path: str, ngram: int, stride: int, max_hashes: int) -> set:
    with open(path, "rb") as f:
        data = f.read()
    n = len(data)
    if n < ngram:
        return set()
    hashes = set()
    for i in range(0, n - ngram + 1, stride):
        h = hashlib.blake2b(data[i:i + ngram], digest_size=8).digest()
        hashes.add(h)
        if len(hashes) >= max_hashes:
            break
    return hashes


def cmd_overlap(args) -> int:
    if args.ngram < 1 or args.stride < 1 or args.max_hashes < 1:
        sys.stderr.write("[ckpt_tool] --ngram, --stride and --max-hashes must be >= 1\n")
        return 2
    tr = _extract_ngram_hashes(args.train, args.ngram, args.stride, args.max_hashes)
    va = _extract_ngram_hashes(args.val, args.ngram, args.stride, args.max_hashes)
    inter = tr & va
    ratio = (len(inter) / len(va)) if va else 0.0
    passed = ratio <= args.max_overlap_ratio
    res = {
        "train": args.train,
        "val": args.val,
        "ngram_bytes": args.ngram,
        "train_ngrams": len(tr),
        "val_ngrams": len(va),
        "overlap_count": len(inter),
        "val_overlap_ratio": round(ratio, 6),
        "max_overlap_ratio": args.max_overlap_ratio,
        "passed": passed,
    }
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "PASS" if passed else "FAIL"
        print(
            f"[ckpt_tool] overlap {status}: {len(inter)}/{len(va)} val {args.ngram}-byte n-grams "
            f"found in train ({ratio * 100.0:.2f}%, limit {args.max_overlap_ratio * 100.0:.2f}%)"
        )
    return 0 if passed else 1


def cmd_prune(args) -> int:
    """W2500-1774: Rolling checkpoint retention window keeping newest K checkpoints by step."""
    ckpt_dir = Path(args.dir)
    if not ckpt_dir.is_dir():
        sys.stderr.write(f"[wubu_ckpt_tool] directory not found: {ckpt_dir}\n")
        return 2
    keep = max(1, int(args.keep))
    entries = []
    for p in sorted(ckpt_dir.glob(args.glob)):
        if not p.is_file():
            continue
        step = -1
        meta = Path(str(p) + ".meta.json")
        if meta.is_file():
            try:
                step = int(json.loads(meta.read_text(encoding="utf-8")).get("step", -1))
            except Exception:
                step = -1
        if step < 0:
            try:
                info = parse_wubu_checkpoint(str(p), load_tensor_data=False)
                step = int(info["step"])
            except Exception:
                step = -1
        entries.append((step, p.stat().st_mtime, p))
    entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
    kept = [str(x[2]) for x in entries[:keep]]
    removed = []
    for _, _, p in entries[keep:]:
        if not args.dry_run:
            p.unlink(missing_ok=True)
            for suf in (".meta.json", ".journal"):
                Path(str(p) + suf).unlink(missing_ok=True)
        removed.append(str(p))
    out = {"dir": str(ckpt_dir), "keep": keep, "kept": kept, "removed": removed, "dry_run": bool(args.dry_run)}
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(f"[prune] kept={len(kept)} removed={len(removed)} (keep={keep}, dry_run={args.dry_run})")
    return 0



# Wave 6C Modularity Helpers (W2500-2003, 2004, 2031, 2032, 2039)
VALID_TENSOR_PREFIXES = ("tok.", "layer.", "head.", "mod.", "opt.", "plato.", "omni.", "emb.", "ln_f.")
DTYPE_TAGS = {0: "f32", 1: "f16", 2: "bf16", 3: "int8", 4: "f64"}


def align_up_64(offset: int) -> int:
    return (int(offset) + 63) & ~63


def is_valid_tensor_prefix(name: str) -> bool:
    return any(name.startswith(p) and len(name) > len(p) for p in VALID_TENSOR_PREFIXES)


def is_canonical_tensor_order(names: list[str]) -> bool:
    return all(names[i - 1] < names[i] for i in range(1, len(names)))


def format_tensor_shape_kv(name: str, shape: list[int]) -> str:
    return f"tensor.{name}.shape=[{','.join(str(int(x)) for x in shape)}]"


def run_ckpt_self_test() -> int:
    assert align_up_64(0) == 0 and align_up_64(1) == 64 and align_up_64(64) == 64 and align_up_64(65) == 128
    assert is_valid_tensor_prefix("layer.0.w_in") and is_valid_tensor_prefix("mod.vision_zephyr.stem")
    assert not is_valid_tensor_prefix("bad_weight")
    assert is_canonical_tensor_order(["head.lm_w", "layer.0.w_in", "tok.emb"])
    assert not is_canonical_tensor_order(["tok.emb", "head.lm_w"])
    assert format_tensor_shape_kv("layer.0.w_in", [64, 64]) == "tensor.layer.0.w_in.shape=[64,64]"
    assert DTYPE_TAGS[0] == "f32" and DTYPE_TAGS[1] == "f16"
    print(json.dumps({"self_test": "PASS", "wave6c_ckpt_modularity": True}, sort_keys=True))
    return 0


OMNI_MAGIC = b"WUBUOMNI"
OMNI_MODALITY_NAMES = {
    0: "text",
    1: "image",
    2: "zephyr_audio",
    3: "raw_audio",
    4: "video",
    5: "action",
}
OMNI_MODALITY_NS = {
    0: "mod.text",
    1: "mod.vision_zephyr",
    2: "mod.vision_zephyr",
    3: "mod.audio_rvq",
    4: "mod.video",
    5: "mod.action",
}


def _omni_modality_label(modality: int) -> str:
    return OMNI_MODALITY_NAMES.get(int(modality), "omni")


def _parse_omni_modality(spec) -> int:
    if isinstance(spec, int):
        return spec
    text = str(spec).strip().lower()
    if text.isdigit():
        return int(text)
    for mod, name in OMNI_MODALITY_NAMES.items():
        if text == name or text == OMNI_MODALITY_NS.get(mod, ""):
            return mod
    raise ValueError(f"unknown Omni modality: {spec}")


def parse_omni_bundle(path: str) -> dict:
    """OMNI-110: Parse a modality-tagged WUBUOMNI bundle produced by wubu_omni_ckpt_save."""
    if not os.path.isfile(path):
        raise ValueError(f"omni bundle not found: {path}")
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 16 or buf[:8] != OMNI_MAGIC:
        raise ValueError(f"invalid Omni bundle magic: {path}")
    meta_len, n_tensors = struct.unpack_from("<II", buf, 8)
    off = 16
    if off + meta_len > len(buf):
        raise ValueError("truncated Omni bundle metadata")
    meta = buf[off:off + meta_len].decode("utf-8", errors="replace")
    off += meta_len
    tensors = []
    for i in range(n_tensors):
        if off + 4 > len(buf):
            raise ValueError(f"truncated tensor {i} name length")
        name_len, = struct.unpack_from("<I", buf, off)
        off += 4
        if off + name_len > len(buf):
            raise ValueError(f"truncated tensor {i} name")
        name = buf[off:off + name_len].decode("utf-8", errors="replace")
        off += name_len
        if off + 32 > len(buf):
            raise ValueError(f"truncated tensor {i} header")
        modality, ndim = struct.unpack_from("<II", buf, off)
        off += 8
        shape = list(struct.unpack_from("<4I", buf, off))
        off += 16
        numel, = struct.unpack_from("<Q", buf, off)
        off += 8
        nbytes = numel * 4
        if off + nbytes > len(buf):
            raise ValueError(f"truncated tensor {i} payload")
        data = array.array("f")
        data.frombytes(buf[off:off + nbytes])
        off += nbytes
        tensors.append({
            "name": name,
            "modality": int(modality),
            "modality_name": _omni_modality_label(modality),
            "namespace": OMNI_MODALITY_NS.get(int(modality), "mod.omni"),
            "ndim": int(ndim),
            "shape": shape[:max(1, min(4, int(ndim)))],
            "numel": int(numel),
            "data": data,
        })
    return {"meta": meta, "tensors": tensors, "bytes": len(buf)}


def write_omni_bundle(path: str, meta: str, tensors: list) -> None:
    out = bytearray()
    out += OMNI_MAGIC
    meta_bytes = meta.encode("utf-8")
    out += struct.pack("<II", len(meta_bytes), len(tensors))
    out += meta_bytes
    for t in tensors:
        name_bytes = str(t["name"]).encode("utf-8")
        out += struct.pack("<I", len(name_bytes)) + name_bytes
        shape = list(t["shape"])
        while len(shape) < 4:
            shape.append(0)
        data = t["data"]
        if not isinstance(data, array.array):
            data = array.array("f", list(data))
        out += struct.pack("<II", int(t["modality"]), int(t.get("ndim", len(shape))))
        out += struct.pack("<4I", *[int(x) for x in shape[:4]])
        out += struct.pack("<Q", len(data))
        out += data.tobytes()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)


def _omni_bundle_summary(bundle: dict) -> dict:
    per_mod = {}
    for t in bundle["tensors"]:
        key = t["modality_name"]
        per_mod[key] = per_mod.get(key, 0) + 1
    return {
        "meta": bundle["meta"],
        "n_tensors": len(bundle["tensors"]),
        "bytes": bundle["bytes"],
        "per_modality": per_mod,
    }


def cmd_omni_inspect(args) -> int:
    bundle = parse_omni_bundle(args.bundle)
    out = _omni_bundle_summary(bundle)
    out["tensors"] = [
        {
            "name": t["name"],
            "modality": t["modality_name"],
            "shape": t["shape"],
            "numel": t["numel"],
        }
        for t in bundle["tensors"]
    ]
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(f"[omni-inspect] meta={bundle['meta']!r} tensors={len(bundle['tensors'])} bytes={bundle['bytes']}")
        for t in out["tensors"]:
            print(f"  {t['modality']:12s} {t['name']:40s} shape={t['shape']} numel={t['numel']}")
    return 0


def cmd_omni_verify(args) -> int:
    bundle = parse_omni_bundle(args.bundle)
    errors = []
    for t in bundle["tensors"]:
        prod = 1
        for s in t["shape"]:
            prod *= int(s)
        if prod != t["numel"]:
            errors.append(f"{t['name']}: shape product {prod} != numel {t['numel']}")
        for idx, value in enumerate(t["data"]):
            if not math.isfinite(value):
                errors.append(f"{t['name']}[{idx}]: non-finite value {value}")
                break
    healthy = len(errors) == 0 and len(bundle["tensors"]) > 0
    out = {"healthy": healthy, "n_tensors": len(bundle["tensors"]), "errors": errors}
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(f"[omni-verify] healthy={healthy} tensors={len(bundle['tensors'])} errors={len(errors)}")
        for err in errors[:8]:
            print(f"  ERROR: {err}")
    return 0 if healthy else 1


def cmd_omni_extract(args) -> int:
    bundle = parse_omni_bundle(args.bundle)
    tensors = bundle["tensors"]
    if args.modality is not None:
        want = _parse_omni_modality(args.modality)
        tensors = [t for t in tensors if t["modality"] == want]
    if args.name:
        tensors = [t for t in tensors if args.name in t["name"]]
    if not tensors:
        print("[omni-extract] no tensors matched", file=sys.stderr)
        return 1
    write_omni_bundle(args.out, bundle["meta"], tensors)
    print(f"[omni-extract] wrote {len(tensors)} tensors -> {args.out}")
    return 0


def cmd_omni_graft(args) -> int:
    dst = parse_omni_bundle(args.dst)
    src = parse_omni_bundle(args.src)
    mod = _parse_omni_modality(args.modality)
    replaced = [t for t in dst["tensors"] if t["modality"] == mod]
    kept = [t for t in dst["tensors"] if t["modality"] != mod]
    incoming = [t for t in src["tensors"] if t["modality"] == mod]
    if not incoming:
        print(f"[omni-graft] source has no tensors for modality {args.modality}", file=sys.stderr)
        return 1
    merged = kept + incoming
    out_meta = dst["meta"]
    if args.meta:
        out_meta = args.meta
    if out_meta and "grafted=" not in out_meta:
        out_meta = f"{out_meta};grafted={args.modality}"
    write_omni_bundle(args.out, out_meta, merged)
    print(f"[omni-graft] modality={args.modality} replaced={len(replaced)} incoming={len(incoming)} -> {args.out}")
    return 0


def cmd_omni_diff(args) -> int:
    a = parse_omni_bundle(args.ckpt_a)
    b = parse_omni_bundle(args.ckpt_b)
    amap = {t["name"]: t for t in a["tensors"]}
    bmap = {t["name"]: t for t in b["tensors"]}
    added = sorted(set(bmap) - set(amap))
    removed = sorted(set(amap) - set(bmap))
    changed = []
    for name in sorted(set(amap) & set(bmap)):
        ta, tb = amap[name], bmap[name]
        if ta["shape"] != tb["shape"] or ta["numel"] != tb["numel"]:
            changed.append({"name": name, "shape_changed": True,
                            "shape_a": ta["shape"], "shape_b": tb["shape"]})
            continue
        max_abs = 0.0
        l2 = 0.0
        for va, vb in zip(ta["data"], tb["data"]):
            d = float(va) - float(vb)
            if abs(d) > max_abs:
                max_abs = abs(d)
            l2 += d * d
        if max_abs > 0.0:
            changed.append({
                "name": name,
                "max_abs_delta": max_abs,
                "l2_delta": math.sqrt(l2),
            })
    out = {"added": added, "removed": removed, "changed": changed,
           "meta_a": a["meta"], "meta_b": b["meta"]}
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(f"[omni-diff] added={len(added)} removed={len(removed)} changed={len(changed)}")
        for item in changed:
            if item.get("shape_changed"):
                print(f"  CHANGED {item['name']} shape {item['shape_a']} -> {item['shape_b']}")
            else:
                print(f"  CHANGED {item['name']} max_abs={item['max_abs_delta']:.6g} l2={item['l2_delta']:.6g}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WuBu .wubu checkpoint inspection, verification, diff, manifest & overlap CLI")
    ap.add_argument("--self-test", action="store_true", help="Run offline checkpoint modularity self-test")
    sub = ap.add_subparsers(dest="cmd", required=False)

    p_ins = sub.add_parser("inspect", help="Inspect WUBUWUBU header, KV config, and tensor stats")
    p_ins.add_argument("checkpoint")
    p_ins.add_argument("--tensors", action="store_true", help="Print per-tensor stats table")
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Verify checksum, payload guards, and zero NaN/Inf tensors")
    p_ver.add_argument("checkpoint")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    p_dif = sub.add_parser("diff", help="Diff KV metadata and tensor L2 deltas across two checkpoints")
    p_dif.add_argument("ckpt_a")
    p_dif.add_argument("ckpt_b")
    p_dif.add_argument("--json", action="store_true")
    p_dif.set_defaults(func=cmd_diff)

    p_man = sub.add_parser("manifest", help="Write or verify atomic SHA-256 checkpoint manifest")
    p_man.add_argument("checkpoint")
    p_man.add_argument("--write", default=None)
    p_man.add_argument("--verify", default=None)
    p_man.set_defaults(func=cmd_manifest)

    p_ov = sub.add_parser("overlap", help="Detect train/val data overlap via n-gram hash intersection")
    p_ov.add_argument("--train", required=True)
    p_ov.add_argument("--val", required=True)
    p_ov.add_argument("--ngram", type=int, default=32)
    p_ov.add_argument("--stride", type=int, default=8)
    p_ov.add_argument("--max-hashes", type=int, default=200000)
    p_ov.add_argument("--max-overlap-ratio", type=float, default=0.05)
    p_ov.add_argument("--json", action="store_true")
    p_ov.set_defaults(func=cmd_overlap)

    p_pr = sub.add_parser("prune", help="W2500-1774: Keep newest K checkpoints by step and prune older ones")
    p_pr.add_argument("--dir", required=True)
    p_pr.add_argument("--keep", type=int, default=3)
    p_pr.add_argument("--glob", default="*.wubu")
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.add_argument("--json", action="store_true")
    p_pr.set_defaults(func=cmd_prune)

    p_oi = sub.add_parser("omni-inspect", help="OMNI-110: Inspect a modality-tagged WUBUOMNI bundle")
    p_oi.add_argument("bundle")
    p_oi.add_argument("--json", action="store_true")
    p_oi.set_defaults(func=cmd_omni_inspect)

    p_ovf = sub.add_parser("omni-verify", help="OMNI-110: Verify shapes, numels and finite values in an Omni bundle")
    p_ovf.add_argument("bundle")
    p_ovf.add_argument("--json", action="store_true")
    p_ovf.set_defaults(func=cmd_omni_verify)

    p_oex = sub.add_parser("omni-extract", help="OMNI-110: Extract modality tensors from an Omni bundle")
    p_oex.add_argument("bundle")
    p_oex.add_argument("--modality", default=None)
    p_oex.add_argument("--name", default=None)
    p_oex.add_argument("--out", required=True)
    p_oex.set_defaults(func=cmd_omni_extract)

    p_ogr = sub.add_parser("omni-graft", help="OMNI-110: Graft one modality ball from src into dst")
    p_ogr.add_argument("--dst", required=True)
    p_ogr.add_argument("--src", required=True)
    p_ogr.add_argument("--modality", required=True)
    p_ogr.add_argument("--out", required=True)
    p_ogr.add_argument("--meta", default=None)
    p_ogr.set_defaults(func=cmd_omni_graft)

    p_odf = sub.add_parser("omni-diff", help="OMNI-110: Diff two Omni modality bundles")
    p_odf.add_argument("ckpt_a")
    p_odf.add_argument("ckpt_b")
    p_odf.add_argument("--json", action="store_true")
    p_odf.set_defaults(func=cmd_omni_diff)

    args = ap.parse_args(argv)
    if args.self_test:
        return run_ckpt_self_test()
    if not args.cmd:
        ap.print_help()
        return 2
    try:
        return args.func(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"[ckpt_tool] error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
