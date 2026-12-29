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
import concurrent.futures
import contextlib
import hashlib
import hmac
import io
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

HEADER_ABI_BYTES = HEADER_SIZE
FLOAT_ABI_BYTES = 4
ENDIAN_MAGIC = 0x01020304
CRC32C_POLY = 0x82F63B78

RC_OK = 0
RC_FAIL = 1
RC_USAGE = 2
RC_IO = 3
RC_PARSE = 4
RC_INTEGRITY = 5
RC_CAPACITY = 6
RC_NONFINITE = 7
RC_SCHEMA = 8

ERROR_EXIT_CODES = {
    "E_OK": RC_OK,
    "E_NOT_FOUND": RC_IO,
    "E_IO": RC_IO,
    "E_EMPTY": RC_SCHEMA,
    "E_MAGIC": RC_PARSE,
    "E_TRUNCATED": RC_PARSE,
    "E_CORRUPT_JSON": RC_SCHEMA,
    "E_SCHEMA": RC_SCHEMA,
    "E_UNSUPPORTED": RC_SCHEMA,
    "E_TRIT": RC_SCHEMA,
    "E_CHECKSUM": RC_INTEGRITY,
    "E_INTEGRITY": RC_INTEGRITY,
    "E_TENSOR_MANIFEST": RC_INTEGRITY,
    "E_METADATA": RC_INTEGRITY,
    "E_TRAILING": RC_INTEGRITY,
    "E_BUNDLE_MANIFEST": RC_INTEGRITY,
    "E_SIGNATURE": RC_INTEGRITY,
    "E_ROUNDTRIP": RC_INTEGRITY,
    "E_NONFINITE": RC_NONFINITE,
    "E_CAPACITY_LIMIT": RC_CAPACITY,
}

BITBALL_MAGIC = b"WUBUBBND"
BITBALL_HEADER_FMT = "<8sIIIIQ"
BITBALL_HEADER_SIZE = struct.calcsize(BITBALL_HEADER_FMT)
BITBALL_ENCODING_TWO_BIT = 0
BITBALL_ENCODING_BASE3 = 1
BITBALL_ENCODING_NAMES = {
    BITBALL_ENCODING_TWO_BIT: "two-bit",
    BITBALL_ENCODING_BASE3: "base3",
}
BITBALL_NAME_TO_ENCODING = {
    "two-bit": BITBALL_ENCODING_TWO_BIT,
    "two_bit": BITBALL_ENCODING_TWO_BIT,
    "2bit": BITBALL_ENCODING_TWO_BIT,
    "base3": BITBALL_ENCODING_BASE3,
    "base-3": BITBALL_ENCODING_BASE3,
    "ternary": BITBALL_ENCODING_BASE3,
}
DEFAULT_SIGN_KEY = "wubu-bitball-manifest-integrity-key"
DEFAULT_MAX_TENSORS = 100000
DEFAULT_MAX_ELEMENTS = 1 << 31
DEFAULT_MAX_ARTIFACT_BYTES = 50 * 1024 * 1024
BITBALL_SCHEMA = "wubu.bitball.bundle"

# Byte -> trit lookup tables keep bundle verification linear in bytes rather
# than re-deriving base-3 digits per element. Two-bit code 3 is reserved and
# maps to the sentinel value 2 so the unpacker can reject it.
BITBALL_TWO_BIT_DECODE = tuple(
    tuple(
        2 if ((byte >> (2 * slot)) & 3) == 3 else ((byte >> (2 * slot)) & 3) - 1
        for slot in range(4)
    )
    for byte in range(256)
)
BITBALL_BASE3_DECODE = tuple(
    tuple(((byte // (3 ** slot)) % 3) - 1 for slot in range(5))
    for byte in range(256)
)


def bitball_f64_bytes(values) -> bytes:
    """Pack a double sequence as little-endian bytes without *args blowup."""
    buf = array.array("d", values)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


class CkptError(ValueError):
    """Deterministic, structured checkpoint tool error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def exit_code_for(code: str) -> int:
    return ERROR_EXIT_CODES.get(code, RC_FAIL)


def canonical_json(payload) -> str:
    """Canonical JSON: sorted keys, compact separators, finite numbers only."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def strict_json_loads(text: str):
    """Parse JSON, rejecting NaN/Infinity tokens and corrupted documents."""

    def _reject(token):
        raise CkptError("E_NONFINITE", f"non-finite JSON token rejected: {token}")

    try:
        return json.loads(text, parse_constant=_reject)
    except CkptError:
        raise
    except (ValueError, TypeError) as exc:
        raise CkptError("E_CORRUPT_JSON", f"corrupted JSON: {exc}") from exc


def error_payload(code: str, message: str, **extra) -> dict:
    payload = {"ok": False, "healthy": False, "error_code": code, "error": message}
    payload.update(extra)
    return payload


def _build_crc32c_table() -> tuple:
    table = []
    for value in range(256):
        crc = value
        for _ in range(8):
            crc = (crc >> 1) ^ (CRC32C_POLY if (crc & 1) else 0)
        table.append(crc & 0xFFFFFFFF)
    return tuple(table)


CRC32C_TABLE = _build_crc32c_table()


def crc32c_update(crc: int, data) -> int:
    value = crc & 0xFFFFFFFF
    table = CRC32C_TABLE
    for byte in bytes(data):
        value = (value >> 8) ^ table[(value ^ byte) & 0xFF]
    return value & 0xFFFFFFFF


def crc32c(data) -> int:
    return (~crc32c_update(0xFFFFFFFF, data)) & 0xFFFFFFFF


def tensor_manifest_digest(tensors: list) -> str:
    """Canonical SHA-256 over ordered (name, tensor_sha256) pairs."""
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(str(tensor["name"]).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(tensor.get("sha256", "")).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def sign_manifest(payload: dict, key: str) -> str:
    """HMAC-SHA-256 signature over the canonical manifest body."""
    body = {k: v for k, v in payload.items() if k != "signature"}
    text = canonical_json(body).encode("utf-8")
    return hmac.new(str(key).encode("utf-8"), text, hashlib.sha256).hexdigest()


def verify_manifest_signature(payload: dict, key: str) -> bool:
    signature = payload.get("signature")
    if not isinstance(signature, str):
        return False
    return hmac.compare_digest(signature, sign_manifest(payload, key))


# ---------------------------------------------------------------------------
# Compact machine-readable output schemas and stable summary digests
# ---------------------------------------------------------------------------

OUTPUT_SCHEMAS = {
    "wubu.checkpoint.inspect": (
        "schema", "path", "healthy", "n_tensors", "total_elems",
        "sha256", "tensor_manifest_sha256", "summary_digest",
    ),
    "wubu.checkpoint.inspect_compact": (
        "schema", "path", "healthy", "n_tensors", "total_elems",
        "sha256", "summary_digest",
    ),
    "wubu.checkpoint.verify": (
        "schema", "path", "healthy", "checksum_ok", "n_tensors",
        "sha256", "tensor_manifest_sha256", "summary_digest",
    ),
    "wubu.checkpoint.verify_compact": (
        "schema", "path", "healthy", "checksum_ok", "sha256",
        "summary_digest",
    ),
    "wubu.checkpoint.certificate": (
        "schema", "checkpoint", "file_size", "sha256", "tensors",
        "healthy", "summary_digest",
    ),
    "wubu.checkpoint.manifest": (
        "schema", "checkpoint", "file_size", "sha256", "n_tensors",
        "tensor_manifest_sha256", "summary_digest",
    ),
    "wubu.checkpoint.overlap": (
        "schema", "train", "val", "passed", "summary_digest",
    ),
    "wubu.bitball.export": (
        "schema", "ok", "bundle", "n_tensors", "total_elems",
        "tensor_manifest_sha256", "config_fingerprint", "summary_digest",
    ),
    "wubu.bitball.verify": (
        "schema", "ok", "bundle", "n_tensors", "tensor_manifest_sha256",
        "config_fingerprint", "summary_digest",
    ),
    "wubu.bitball.import": (
        "schema", "ok", "bundle", "n_tensors", "roundtrip_equivalence",
        "max_relative_error", "summary_digest",
    ),
}


def validate_structured_output(payload: dict, schema: str) -> dict:
    """Validate that a machine-readable payload satisfies its schema."""
    required = OUTPUT_SCHEMAS.get(schema)
    if required is None:
        raise CkptError("E_SCHEMA", f"unknown output schema {schema!r}")
    if not isinstance(payload, dict):
        raise CkptError("E_SCHEMA", "structured output is not a JSON object")
    missing = [field for field in required if field not in payload]
    if missing:
        raise CkptError(
            "E_SCHEMA",
            f"schema {schema} missing fields: {','.join(missing)}",
        )
    if payload.get("schema") != schema:
        raise CkptError("E_SCHEMA", f"schema mismatch for {schema}")
    return payload


def summary_body(payload: dict) -> dict:
    return {
        key: value for key, value in payload.items()
        if key not in ("summary_digest", "signature")
    }


def compute_summary_digest(payload: dict) -> str:
    """Stable SHA-256 digest over the canonical payload body."""
    text = canonical_json(summary_body(payload)).encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def attach_summary_digest(payload: dict) -> dict:
    payload.pop("summary_digest", None)
    payload["summary_digest"] = compute_summary_digest(payload)
    return payload


def verify_summary_digest(payload: dict) -> bool:
    stored = payload.get("summary_digest")
    if not isinstance(stored, str) or len(stored) != 64:
        return False
    return hmac.compare_digest(stored, compute_summary_digest(payload))


def emit_machine_output(payload: dict, args, schema: str,
                        compact_payload: dict = None) -> int:
    """Validate schema, attach a stable digest and emit compact JSON/JSONL."""
    compact = bool(getattr(args, "compact", False)) and compact_payload is not None
    if compact:
        target = compact_payload
        schema = schema + "_compact"
        if "schema" in target:
            target["schema"] = schema
    else:
        target = payload
    attach_summary_digest(target)
    validate_structured_output(target, schema)
    if getattr(args, "jsonl", False):
        sys.stdout.write(canonical_json(target) + "\n")
        return 0
    emit_json(target, args)
    return 0



def metric_finite_errors(info: dict) -> list:
    """Return structured errors for any non-finite header metric or KV value."""
    errors = []
    for key in ("step", "tokens_seen"):
        value = info.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            errors.append({"code": "E_NONFINITE", "message": f"{key} is not finite"})
    for key in ("best_val_bpc", "last_train_loss"):
        value = info.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            errors.append({
                "code": "E_NONFINITE",
                "message": f"header metric {key}={value!r} is not finite",
            })
    kv = info.get("kv", {})
    if isinstance(kv, dict):
        for key, value in kv.items():
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                errors.append({
                    "code": "E_NONFINITE",
                    "message": f"KV {key}={value!r} is not finite",
                })
            elif isinstance(value, list):
                for entry in value:
                    if isinstance(entry, (int, float)) and not math.isfinite(float(entry)):
                        errors.append({
                            "code": "E_NONFINITE",
                            "message": f"KV array {key} contains a non-finite value",
                        })
                        break
    return errors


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


def atomic_write_bytes(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wubu_artifact_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def atomic_write_json(path: str, payload: dict, max_bytes=None) -> int:
    """Atomically write canonical JSON, optionally enforcing a byte budget."""
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    encoded = text.encode("utf-8")
    if max_bytes is not None and len(encoded) > int(max_bytes):
        raise CkptError(
            "E_CAPACITY_LIMIT",
            f"JSON artifact {path} is {len(encoded)} bytes, budget {int(max_bytes)}",
        )
    atomic_write_bytes(path, encoded)
    return len(encoded)


def stream_json(payload: dict, out, max_bytes=None) -> int:
    """Stream canonical JSON to `out` in chunks, bounding the total bytes.

    Large checkpoint reports never materialise as one monolithic string: each
    encoder chunk is written as it is produced and the running byte total is
    checked against the artifact budget. Raises E_CAPACITY_LIMIT on overflow.
    """
    encoder = json.JSONEncoder(indent=2, sort_keys=True, ensure_ascii=False)
    written = 0
    budget = None if max_bytes is None else int(max_bytes)
    for chunk in encoder.iterencode(payload):
        written += len(chunk.encode("utf-8"))
        if budget is not None and written > budget:
            raise CkptError(
                "E_CAPACITY_LIMIT",
                f"streamed JSON report exceeded budget {budget} bytes",
            )
        out.write(chunk)
    out.write("\n")
    written += 1
    if budget is not None and written > budget:
        raise CkptError(
            "E_CAPACITY_LIMIT",
            f"streamed JSON report exceeded budget {budget} bytes",
        )
    return written


def emit_json(payload: dict, args, out_path=None) -> int:
    """Emit JSON to stdout or --json-out with a bounded artifact budget."""
    budget = getattr(args, "max_artifact_bytes", DEFAULT_MAX_ARTIFACT_BYTES)
    target = out_path if out_path is not None else getattr(args, "json_out", None)
    if target:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        data = text.encode("utf-8")
        if budget is not None and len(data) > int(budget):
            raise CkptError(
                "E_CAPACITY_LIMIT",
                f"JSON artifact {target} is {len(data)} bytes, budget {int(budget)}",
            )
        atomic_write_bytes(target, data)
        return len(data)
    return stream_json(payload, sys.stdout, max_bytes=budget)


def _tensor_stats_from_bytes(data, nel: int) -> dict:
    arr = array.array("f")
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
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
    return {
        "min": round(t_min, 6),
        "max": round(t_max, 6),
        "mean": round(t_mean, 6),
        "l2_norm": round(t_l2, 6),
        "nan_count": t_nan,
        "inf_count": t_inf,
    }


def load_digest_cache(cache_path: str) -> dict:
    """Load a per-tensor SHA-256 cache; a corrupt cache is ignored, never fatal."""
    if not cache_path or not os.path.isfile(cache_path):
        return {"version": 1, "entries": {}}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            loaded = strict_json_loads(f.read())
    except (OSError, CkptError):
        return {"version": 1, "entries": {}}
    if not isinstance(loaded, dict) or not isinstance(loaded.get("entries"), dict):
        return {"version": 1, "entries": {}}
    return {"version": 1, "entries": loaded["entries"]}


def save_digest_cache(cache_path: str, cache: dict, max_bytes=None) -> None:
    if not cache_path:
        return
    try:
        atomic_write_json(cache_path, cache, max_bytes=max_bytes)
    except (OSError, CkptError):
        pass


def _digest_cache_key(file_size: int, mtime_ns: int, offset: int, nbytes: int) -> str:
    return f"{file_size}:{mtime_ns}:{offset}:{nbytes}"


def _cached_or_thread_worker(task) -> tuple:
    """Serial / cache-hit task: hash + stats for one tensor slice."""
    name, offset, nbytes, nel, want_fnv, raw, cache_entry = task
    if cache_entry is not None:
        stats = dict(cache_entry)
        stats["sha256"] = cache_entry.get("sha256")
        return name, nel, stats, cache_entry.get("fnv1a")
    data = memoryview(raw)[offset:offset + nbytes]
    stats = _tensor_stats_from_bytes(data, nel)
    stats["sha256"] = hashlib.sha256(data).hexdigest()
    t_hash = fnv1a_64_update(FNV_OFFSET, data) if want_fnv else None
    return name, nel, stats, t_hash


def _tensor_process_worker(task) -> tuple:
    """Process-pool task: read one tensor slice, hash it and compute stats."""
    name, path, offset, nbytes, nel, want_fnv = task
    with open(path, "rb") as handle:
        handle.seek(offset)
        data = handle.read(nbytes)
    stats = _tensor_stats_from_bytes(data, nel)
    stats["sha256"] = hashlib.sha256(data).hexdigest()
    t_hash = fnv1a_64_update(FNV_OFFSET, data) if want_fnv else None
    return name, nel, stats, t_hash


def _cached_tensor_result(task) -> tuple:
    name, _, _, nel, _, _, cache_entry = task
    stats = dict(cache_entry)
    stats["sha256"] = cache_entry.get("sha256")
    return name, nel, stats, cache_entry.get("fnv1a")


def parse_wubu_checkpoint(path: str, load_tensor_data: bool = False,
                          workers: int = 1, cache_path: str = None) -> dict:
    if not os.path.isfile(path):
        raise CkptError("E_NOT_FOUND", f"checkpoint not found: {path}")
    file_size = os.path.getsize(path)
    if file_size < HEADER_SIZE:
        raise CkptError(
            "E_TRUNCATED", f"file too small ({file_size} < {HEADER_SIZE} bytes)"
        )

    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) != file_size:
        raise CkptError(
            "E_TRUNCATED",
            f"short read: expected {file_size} bytes, read {len(raw)}",
        )

    (
        magic,
        n_kv,
        n_tensors,
        step,
        tokens_seen,
        best_val_bpc,
        last_train_loss,
        stored_cksum,
    ) = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic != WUBU_MAGIC:
        raise CkptError(
            "E_MAGIC", f"invalid magic {magic!r} (expected {WUBU_MAGIC!r})"
        )
    if n_tensors == 0:
        raise CkptError("E_EMPTY", "empty checkpoint rejected (n_tensors == 0)")

    hdr_zero = struct.pack(
        HEADER_FMT,
        magic,
        n_kv,
        n_tensors,
        step,
        tokens_seen,
        best_val_bpc,
        last_train_loss,
        0,
    )
    payload = memoryview(raw)[HEADER_SIZE:]
    payload_len = len(payload)

    # Verify FNV-1a checksum (metadata + tensor payload).
    calc_cksum = fnv1a_64_update(FNV_OFFSET, hdr_zero)
    calc_cksum = fnv1a_64_update(calc_cksum, raw[HEADER_SIZE:])
    checksum_ok = (calc_cksum == stored_cksum)

    pos = 0
    kv = {}
    kv_raw = []
    duplicate_kv = []
    for i in range(n_kv):
        if pos + 4 > payload_len:
            raise CkptError("E_TRUNCATED", f"truncated KV header at entry {i}")
        (klen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        if pos + klen + 8 > payload_len:
            raise CkptError("E_TRUNCATED", f"truncated KV key/meta at entry {i}")
        key = bytes(payload[pos:pos + klen]).decode("utf-8", errors="replace")
        pos += klen
        vtype, vlen = struct.unpack_from("<II", payload, pos)
        pos += 8
        if pos + vlen > payload_len:
            raise CkptError("E_TRUNCATED", f"truncated KV value for '{key}'")
        vbytes = bytes(payload[pos:pos + vlen])
        pos += vlen
        if key in kv:
            duplicate_kv.append(key)
        kv_raw.append({"key": key, "type": int(vtype), "value": vbytes})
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

    tensors_start = pos
    tensors = []
    tensor_arrays = {} if load_tensor_data else None
    total_elems = 0
    total_nans = 0
    total_infs = 0
    seen_names = set()
    duplicate_tensors = []
    want_manifest_fnv = (
        "tensor_manifest_fnv1a" in kv
        and isinstance(kv["tensor_manifest_fnv1a"], int)
    )
    manifest_fnv_computed = FNV_OFFSET

    # Directory walk: validate every tensor header/guard before touching data.
    entries = []
    for i in range(n_tensors):
        if pos + 4 > payload_len:
            raise CkptError(
                "E_TRUNCATED", f"truncated tensor name length at index {i}"
            )
        (nlen,) = struct.unpack_from("<I", payload, pos)
        pos += 4
        if pos + nlen + 8 > payload_len:
            raise CkptError("E_TRUNCATED", f"truncated tensor header at index {i}")
        tname = bytes(payload[pos:pos + nlen]).decode("utf-8", errors="replace")
        pos += nlen
        (nel,) = struct.unpack_from("<Q", payload, pos)
        pos += 8
        nbytes = nel * 4
        if nbytes > payload_len - pos:
            raise CkptError(
                "E_TRUNCATED",
                f"tensor payload length guard triggered for '{tname}': "
                f"need {nbytes}, have {payload_len - pos}",
            )
        entries.append((tname, pos, nbytes, nel))
        pos += nbytes

    # Optional content-addressed SHA-256 cache keyed by (size, mtime, span).
    mtime_ns = 0
    try:
        mtime_ns = os.stat(path).st_mtime_ns
    except OSError:
        mtime_ns = 0
    digest_cache = load_digest_cache(cache_path) if cache_path else None
    cache_hits = 0
    cache_entries = digest_cache["entries"] if digest_cache is not None else None

    tasks = []
    for tname, start, nbytes, nel in entries:
        entry = None
        if cache_entries is not None:
            key = _digest_cache_key(file_size, mtime_ns,
                                    HEADER_SIZE + start, nbytes)
            candidate = cache_entries.get(key)
            if (isinstance(candidate, dict)
                    and candidate.get("sha256")
                    and candidate.get("n_elems") == nel):
                entry = candidate
                cache_hits += 1
        tasks.append((tname, HEADER_SIZE + start, nbytes, nel,
                      want_manifest_fnv, raw, entry))

    workers = max(1, int(workers or 1))
    tensor_phase_started = time.perf_counter()
    results = [None] * len(tasks)
    pending = []
    for index, task in enumerate(tasks):
        if task[6] is not None:
            results[index] = _cached_tensor_result(task)
        else:
            pending.append(index)

    if pending and workers > 1 and not load_tensor_data:
        proc_tasks = [
            (tasks[i][0], path, tasks[i][1], tasks[i][2], tasks[i][3],
             tasks[i][4])
            for i in pending
        ]
        pool = None
        try:
            import multiprocessing as _mp
            ctx = _mp.get_context("fork") if hasattr(_mp, "get_context") else None
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=min(workers, len(proc_tasks)), mp_context=ctx
            )
            for index, result in zip(pending, pool.map(_tensor_process_worker,
                                                       proc_tasks)):
                results[index] = result
        except Exception:
            for index in pending:
                results[index] = _cached_or_thread_worker(tasks[index])
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
    elif pending:
        for index in pending:
            results[index] = _cached_or_thread_worker(tasks[index])

    tensor_arrays = {} if load_tensor_data else None
    for (tname, start, nbytes, nel), (_, _, stats, t_hash) in zip(entries, results):
        if tname in seen_names:
            duplicate_tensors.append(tname)
        seen_names.add(tname)

        if want_manifest_fnv:
            if t_hash is None:
                t_hash = fnv1a_64_update(
                    FNV_OFFSET, memoryview(raw)[HEADER_SIZE + start:HEADER_SIZE + start + nbytes]
                )
            manifest_fnv_computed = fnv1a_64_update(
                manifest_fnv_computed, struct.pack("<Q", t_hash)
            )

        total_elems += nel
        total_nans += stats["nan_count"]
        total_infs += stats["inf_count"]
        tensors.append({
            "name": tname,
            "n_elems": nel,
            "min": stats["min"],
            "max": stats["max"],
            "mean": stats["mean"],
            "l2_norm": stats["l2_norm"],
            "nan_count": stats["nan_count"],
            "inf_count": stats["inf_count"],
            "sha256": stats["sha256"],
        })
        if digest_cache is not None and cache_entries is not None:
            key = _digest_cache_key(file_size, mtime_ns,
                                    HEADER_SIZE + start, nbytes)
            if key not in cache_entries:
                cache_entries[key] = {
                    "sha256": stats["sha256"],
                    "n_elems": nel,
                    "min": stats["min"],
                    "max": stats["max"],
                    "mean": stats["mean"],
                    "l2_norm": stats["l2_norm"],
                    "nan_count": stats["nan_count"],
                    "inf_count": stats["inf_count"],
                    "fnv1a": t_hash,
                }
        if load_tensor_data:
            arr = array.array("f")
            arr.frombytes(memoryview(raw)[HEADER_SIZE + start:HEADER_SIZE + start + nbytes])
            if sys.byteorder != "little":
                arr.byteswap()
            tensor_arrays[tname] = arr

    if digest_cache is not None:
        save_digest_cache(cache_path, digest_cache)
    tensor_phase_seconds = time.perf_counter() - tensor_phase_started

    tensors_end = pos
    trailing_bytes = payload_len - pos
    tensor_manifest_sha256 = tensor_manifest_digest(tensors)

    crc_info = None
    if "crc32c_tensors" in kv and isinstance(kv["crc32c_tensors"], int):
        stored_crc = int(kv["crc32c_tensors"]) & 0xFFFFFFFF
        computed_crc = crc32c(raw[HEADER_SIZE + tensors_start:])
        crc_info = {
            "stored": f"0x{stored_crc:08x}",
            "computed": f"0x{computed_crc:08x}",
            "ok": stored_crc == computed_crc,
        }

    manifest_fnv_info = None
    if want_manifest_fnv:
        stored_manifest = int(kv["tensor_manifest_fnv1a"]) & MASK64
        manifest_fnv_info = {
            "stored": f"0x{stored_manifest:016x}",
            "computed": f"0x{manifest_fnv_computed:016x}",
            "ok": stored_manifest == manifest_fnv_computed,
        }

    metadata_checks = []

    def add_check(name, ok, detail):
        metadata_checks.append(
            {"check": name, "ok": bool(ok), "detail": str(detail)}
        )

    def int_or_none(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    add_check("n_kv_count", len(kv_raw) == n_kv, f"{len(kv_raw)} == {n_kv}")
    add_check(
        "duplicate_kv",
        not duplicate_kv,
        ",".join(duplicate_kv) if duplicate_kv else "none",
    )
    add_check(
        "n_tensors_count",
        len(tensors) == n_tensors,
        f"{len(tensors)} == {n_tensors}",
    )
    add_check(
        "duplicate_tensors",
        not duplicate_tensors,
        ",".join(duplicate_tensors) if duplicate_tensors else "none",
    )
    add_check(
        "trailing_bytes", trailing_bytes == 0, f"{trailing_bytes} trailing bytes"
    )
    kv_fsize = int_or_none(kv.get("file_size_bytes"))
    if kv_fsize is not None:
        add_check(
            "file_size_bytes",
            kv_fsize == file_size,
            f"{kv_fsize} == {file_size}",
        )
    kv_abi = int_or_none(kv.get("header_abi_bytes"))
    if kv_abi is not None:
        add_check(
            "header_abi_bytes",
            kv_abi == HEADER_ABI_BYTES,
            f"{kv_abi} == {HEADER_ABI_BYTES}",
        )
    kv_float = int_or_none(kv.get("abi_sizeof_float"))
    if kv_float is not None:
        add_check(
            "abi_sizeof_float",
            kv_float == FLOAT_ABI_BYTES,
            f"{kv_float} == {FLOAT_ABI_BYTES}",
        )
    kv_endian = int_or_none(kv.get("endian"))
    if kv_endian is not None:
        add_check(
            "endian", kv_endian == ENDIAN_MAGIC, f"{kv_endian} == {ENDIAN_MAGIC}"
        )
    curvatures = kv.get("curvatures")
    n_layers = int_or_none(kv.get("n_layers"))
    if isinstance(curvatures, list) and n_layers is not None:
        add_check(
            "curvatures_len",
            len(curvatures) == n_layers,
            f"{len(curvatures)} == {n_layers}",
        )
    if crc_info is not None:
        add_check(
            "crc32c_tensors",
            crc_info["ok"],
            f"stored={crc_info['stored']} computed={crc_info['computed']}",
        )
    if manifest_fnv_info is not None:
        add_check(
            "tensor_manifest_fnv1a",
            manifest_fnv_info["ok"],
            f"stored={manifest_fnv_info['stored']} "
            f"computed={manifest_fnv_info['computed']}",
        )

    finite_errors = metric_finite_errors({
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_bpc": best_val_bpc,
        "last_train_loss": last_train_loss,
        "kv": kv,
    })
    add_check(
        "finite_metrics",
        not finite_errors,
        "all finite" if not finite_errors else "; ".join(
            item["message"] for item in finite_errors
        ),
    )
    metadata_ok = all(item["ok"] for item in metadata_checks)
    healthy = bool(
        checksum_ok
        and trailing_bytes == 0
        and total_nans == 0
        and total_infs == 0
        and n_tensors > 0
        and metadata_ok
    )

    errors = []
    if not checksum_ok:
        errors.append({
            "code": "E_CHECKSUM",
            "message": "FNV-1a checksum mismatch over header and payload",
        })
    if total_nans > 0 or total_infs > 0:
        errors.append({
            "code": "E_NONFINITE",
            "message": f"non-finite tensors: nans={total_nans} infs={total_infs}",
        })
    errors.extend(finite_errors)
    for item in metadata_checks:
        if not item["ok"]:
            code = (
                "E_TRAILING"
                if item["check"] == "trailing_bytes"
                else "E_METADATA"
            )
            errors.append({
                "code": code,
                "message": f"metadata check failed: {item['check']} "
                f"({item['detail']})",
            })

    journal_info = None
    jpath = path + ".journal"
    if os.path.isfile(jpath):
        try:
            with open(jpath, "rb") as jf:
                jraw = jf.read(40)
            if len(jraw) == 40:
                j_step, j_tok, j_pcrc, j_ocrc, j_comm, _ = struct.unpack(
                    "<QQQQII", jraw
                )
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
        "crc32c_tensors": crc_info,
        "crc32c_ok": None if crc_info is None else crc_info["ok"],
        "tensor_manifest_fnv1a": manifest_fnv_info,
        "tensor_manifest_sha256": tensor_manifest_sha256,
        "metadata_checks": metadata_checks,
        "metadata_ok": metadata_ok,
        "metadata_errors": [
            item for item in metadata_checks if not item["ok"]
        ],
        "trailing_bytes": trailing_bytes,
        "tensors_start": tensors_start,
        "tensors_end": tensors_end,
        "total_elems": total_elems,
        "total_nans": total_nans,
        "total_infs": total_infs,
        "workers": workers,
        "cache_hits": cache_hits,
        "cache_misses": len(tasks) - cache_hits,
        "tensor_phase_seconds": round(tensor_phase_seconds, 6),
        "errors": errors,
        "healthy": healthy,
        "journal": journal_info,
        "kv": kv,
        "tensors": tensors,
        "_kv_raw": kv_raw,
        "_arrays": tensor_arrays,
    }


def strip_private_checkpoint_info(info: dict) -> dict:
    out = dict(info)
    out.pop("_arrays", None)
    out.pop("_kv_raw", None)
    return out


def _first_error_code(info: dict) -> int:
    errors = info.get("errors") or []
    if errors and isinstance(errors[0], dict) and errors[0].get("code"):
        return exit_code_for(errors[0]["code"])
    return RC_INTEGRITY


def cmd_inspect(args) -> int:
    try:
        info = parse_wubu_checkpoint(
            args.checkpoint, load_tensor_data=False,
            workers=getattr(args, "workers", 1) or 1,
            cache_path=getattr(args, "cache", None),
        )
    except CkptError as exc:
        if args.json:
            print(canonical_json(error_payload(exc.code, exc.message)))
        else:
            sys.stderr.write(f"[ckpt_tool] FAIL {args.checkpoint}: {exc.message}\n")
        return exit_code_for(exc.code)
    info = strip_private_checkpoint_info(info)
    if args.json or getattr(args, "jsonl", False):
        if not args.tensors:
            info["tensors_count"] = len(info.pop("tensors"))
        info["schema"] = "wubu.checkpoint.inspect"
        compact = {
            "schema": "wubu.checkpoint.inspect",
            "path": info.get("path"),
            "healthy": info.get("healthy"),
            "n_tensors": info.get("n_tensors"),
            "total_elems": info.get("total_elems"),
            "sha256": info.get("sha256"),
            "tensor_manifest_sha256": info.get("tensor_manifest_sha256"),
        }
        try:
            emit_machine_output(info, args, "wubu.checkpoint.inspect", compact)
        except CkptError as exc:
            print(canonical_json(error_payload(exc.code, exc.message)))
            return exit_code_for(exc.code)
        return 0 if info["healthy"] else _first_error_code(info)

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
    return 0 if info["healthy"] else _first_error_code(info)


def build_certificate(info: dict, sign_key: str) -> dict:
    """Canonical JSON certificate capturing per-tensor SHA-256 hashes."""
    tensors = info.get("tensors", [])
    body = {
        "schema": "wubu.checkpoint.certificate",
        "checkpoint": os.path.basename(str(info.get("path", ""))),
        "file_size": info.get("file_size"),
        "sha256": info.get("sha256"),
        "fnv1a_stored": info.get("fnv1a_stored"),
        "fnv1a_computed": info.get("fnv1a_computed"),
        "checksum_ok": bool(info.get("checksum_ok")),
        "step": info.get("step"),
        "tokens_seen": info.get("tokens_seen"),
        "best_val_bpc": info.get("best_val_bpc"),
        "last_train_loss": info.get("last_train_loss"),
        "n_tensors": info.get("n_tensors"),
        "total_elems": info.get("total_elems"),
        "total_nans": info.get("total_nans"),
        "total_infs": info.get("total_infs"),
        "trailing_bytes": info.get("trailing_bytes"),
        "tensor_manifest_sha256": info.get("tensor_manifest_sha256"),
        "metadata_checks": info.get("metadata_checks", []),
        "errors": info.get("errors", []),
        "tensors": [
            {
                "name": t["name"],
                "n_elems": t["n_elems"],
                "sha256": t["sha256"],
            }
            for t in tensors
        ],
        "healthy": bool(info.get("healthy")),
    }
    attach_summary_digest(body)
    body["signature"] = sign_manifest(body, sign_key)
    return body


def verify_certificate(path: str, info: dict, sign_key: str) -> tuple:
    """Return (ok, code, detail) after checking a canonical certificate."""
    if not os.path.isfile(path):
        return False, "E_NOT_FOUND", f"certificate not found: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            certificate = strict_json_loads(f.read())
    except OSError as exc:
        return False, "E_IO", f"certificate unreadable: {exc}"
    if not isinstance(certificate, dict) or certificate.get("schema") != (
        "wubu.checkpoint.certificate"
    ):
        return False, "E_SCHEMA", "certificate schema mismatch"
    if not verify_manifest_signature(certificate, sign_key):
        return False, "E_SIGNATURE", "certificate signature mismatch"
    if not verify_summary_digest(certificate):
        return False, "E_INTEGRITY", "certificate summary digest mismatch"
    if certificate.get("sha256") != info.get("sha256"):
        return False, "E_INTEGRITY", "checkpoint sha256 mismatch"
    if certificate.get("file_size") != info.get("file_size"):
        return False, "E_INTEGRITY", "checkpoint file_size mismatch"
    if certificate.get("fnv1a_stored") != info.get("fnv1a_stored"):
        return False, "E_INTEGRITY", "checkpoint fnv1a mismatch"
    expected_tensors = [
        {"name": t["name"], "n_elems": t["n_elems"], "sha256": t["sha256"]}
        for t in info.get("tensors", [])
    ]
    if certificate.get("tensors") != expected_tensors:
        return False, "E_TENSOR_MANIFEST", "per-tensor sha256 manifest mismatch"
    return True, "E_OK", "certificate verified"


def cmd_verify(args) -> int:
    sign_key = getattr(args, "sign_key", None) or DEFAULT_SIGN_KEY
    budget = getattr(args, "max_artifact_bytes", DEFAULT_MAX_ARTIFACT_BYTES)
    started = time.perf_counter()
    try:
        info = parse_wubu_checkpoint(
            args.checkpoint, load_tensor_data=False,
            workers=getattr(args, "workers", 1) or 1,
            cache_path=getattr(args, "cache", None),
        )
    except CkptError as exc:
        if args.json:
            emit_json(error_payload(exc.code, exc.message), args)
        else:
            sys.stderr.write(f"[ckpt_tool] FAIL {args.checkpoint}: {exc.message}\n")
        return exit_code_for(exc.code)
    elapsed = time.perf_counter() - started
    info = strip_private_checkpoint_info(info)
    kv_fsize = info.get("kv", {}).get("file_size_bytes")
    try:
        file_size_ok = (kv_fsize is None) or (int(kv_fsize) == int(info["file_size"]))
    except (TypeError, ValueError):
        file_size_ok = False
    certificate_ok = None
    certificate_error = None
    if getattr(args, "verify_certificate", None):
        certificate_ok, cert_code, cert_detail = verify_certificate(
            args.verify_certificate, info, sign_key
        )
        if not certificate_ok:
            certificate_error = {"code": cert_code, "message": cert_detail}
    healthy_all = bool(
        info["healthy"] and file_size_ok and certificate_ok is not False
    )
    if getattr(args, "certificate", None):
        certificate = build_certificate(info, sign_key)
        cert_bytes = atomic_write_json(args.certificate, certificate,
                                       max_bytes=budget)
        if not args.json:
            print(f"[ckpt_tool] wrote certificate {args.certificate} ({cert_bytes} bytes)")
    summary = {
        "schema": "wubu.checkpoint.verify",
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
        "tensor_manifest_sha256": info["tensor_manifest_sha256"],
        "metadata_ok": info["metadata_ok"],
        "metadata_errors": info["metadata_errors"],
        "certificate_verified": certificate_ok,
        "workers": info.get("workers", 1),
        "cache_hits": info.get("cache_hits", 0),
        "cache_misses": info.get("cache_misses", 0),
        "elapsed_seconds": round(elapsed, 6),
        "artifact_budget_bytes": budget,
        "errors": info["errors"] + ([certificate_error] if certificate_error else []),
    }
    if args.json or getattr(args, "jsonl", False):
        compact = {
            "schema": "wubu.checkpoint.verify",
            "path": summary["path"],
            "healthy": summary["healthy"],
            "checksum_ok": summary["checksum_ok"],
            "sha256": summary["sha256"],
        }
        try:
            emit_machine_output(summary, args, "wubu.checkpoint.verify", compact)
        except CkptError as exc:
            print(canonical_json(error_payload(exc.code, exc.message)))
            return exit_code_for(exc.code)
        sys.stderr.write(
            f"[ckpt_tool] report_bytes={len(canonical_json(summary).encode('utf-8'))}\n"
        )
    else:
        status = "OK" if healthy_all else "FAIL"
        print(
            f"[ckpt_tool] {status} {info['path']} | step={info['step']} "
            f"tensors={info['n_tensors']} elems={info['total_elems']} "
            f"fnv1a_ok={info['checksum_ok']} size_ok={file_size_ok} nans={info['total_nans']} infs={info['total_infs']}"
        )
        if not healthy_all:
            for item in summary["errors"]:
                sys.stderr.write(
                    f"[ckpt_tool]   {item.get('code')}: {item.get('message')}\n"
                )
    if healthy_all:
        return 0
    if summary["errors"]:
        return exit_code_for(summary["errors"][0].get("code"))
    return RC_INTEGRITY


def cmd_benchmark(args) -> int:
    """Measure verify wall-clock scaling across worker counts and cache hits."""
    path = args.checkpoint
    try:
        worker_counts = [int(x) for x in str(args.workers).split(",") if x.strip()]
    except ValueError:
        sys.stderr.write("[ckpt_tool] --workers must be a comma-separated int list\n")
        return RC_USAGE
    worker_counts = sorted({w for w in worker_counts if w >= 1}) or [1]
    repeats = max(1, int(args.repeat))
    curve = []
    signatures = {}
    for workers in worker_counts:
        best = float("inf")
        best_tensor = float("inf")
        info = None
        for _ in range(repeats):
            started = time.perf_counter()
            info = parse_wubu_checkpoint(path, load_tensor_data=False,
                                         workers=workers)
            best = min(best, time.perf_counter() - started)
            best_tensor = min(best_tensor, info.get("tensor_phase_seconds", 0.0))
        signature = [(t["name"], t["sha256"]) for t in info["tensors"]]
        signatures[workers] = signature
        curve.append({
            "workers": workers,
            "seconds": round(best, 6),
            "tensor_seconds": round(best_tensor, 6),
            "n_tensors": info["n_tensors"],
            "tensor_manifest_sha256": info["tensor_manifest_sha256"],
        })
    base = next((c["seconds"] for c in curve if c["workers"] == 1), curve[0]["seconds"])
    base_tensor = next((c["tensor_seconds"] for c in curve if c["workers"] == 1),
                       curve[0]["tensor_seconds"])
    for item in curve:
        item["speedup"] = round(base / item["seconds"], 3) if item["seconds"] > 0 else 0.0
        item["tensor_speedup"] = (
            round(base_tensor / item["tensor_seconds"], 3)
            if item["tensor_seconds"] > 0 else 0.0
        )
    reference = signatures[worker_counts[0]]
    identical = all(signatures[w] == reference for w in worker_counts)
    cache_report = None
    if getattr(args, "cache", None):
        try:
            os.unlink(args.cache)
        except OSError:
            pass
        cold_started = time.perf_counter()
        cold_info = parse_wubu_checkpoint(path, load_tensor_data=False,
                                          workers=worker_counts[-1],
                                          cache_path=args.cache)
        cold_seconds = time.perf_counter() - cold_started
        warm_started = time.perf_counter()
        warm_info = parse_wubu_checkpoint(path, load_tensor_data=False,
                                          workers=worker_counts[-1],
                                          cache_path=args.cache)
        warm_seconds = time.perf_counter() - warm_started
        cache_report = {
            "path": args.cache,
            "cold_seconds": round(cold_seconds, 6),
            "warm_seconds": round(warm_seconds, 6),
            "warm_cache_hits": warm_info.get("cache_hits", 0),
            "cold_cache_hits": cold_info.get("cache_hits", 0),
            "speedup": round(cold_seconds / warm_seconds, 3) if warm_seconds > 0 else 0.0,
        }
    best_speedup = max((c["speedup"] for c in curve), default=1.0)
    best_tensor_speedup = max((c.get("tensor_speedup", 1.0) for c in curve),
                              default=1.0)
    report = {
        "schema": "wubu.checkpoint.verify_benchmark",
        "checkpoint": path,
        "file_size": info["file_size"],
        "n_tensors": info["n_tensors"],
        "repeats": repeats,
        "workers": curve,
        "identical_outputs": identical,
        "baseline_workers": 1 if any(c["workers"] == 1 for c in curve) else worker_counts[0],
        "best_speedup": best_speedup,
        "best_tensor_speedup": best_tensor_speedup,
        "meets_2x_4core_target": bool(best_speedup >= 2.0),
        "meets_2x_tensor_target": bool(best_tensor_speedup >= 2.0),
        "serial_note": "whole-file FNV-1a checksum is inherently serial; "
                       "tensor_seconds isolates the parallel SHA-256/stats phase",
        "cache": cache_report,
    }
    if args.json:
        emit_json(report, args)
    else:
        print(f"[ckpt_tool] benchmark {path} ({report['file_size']} bytes, "
              f"{report['n_tensors']} tensors)")
        for item in curve:
            print(f"  workers={item['workers']}: {item['seconds']:.6f}s "
                  f"speedup={item['speedup']:.2f}x "
                  f"tensor={item['tensor_seconds']:.6f}s "
                  f"tensor_speedup={item['tensor_speedup']:.2f}x")
        if cache_report:
            print(f"  cache warm={cache_report['warm_seconds']:.6f}s "
                  f"hits={cache_report['warm_cache_hits']} "
                  f"speedup={cache_report['speedup']:.2f}x")
        print(f"  identical_outputs={identical} best_speedup={best_speedup:.2f}x "
              f"best_tensor_speedup={best_tensor_speedup:.2f}x")
    return 0 if identical else RC_INTEGRITY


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
    sign_key = getattr(args, "sign_key", None) or DEFAULT_SIGN_KEY
    budget = getattr(args, "max_artifact_bytes", DEFAULT_MAX_ARTIFACT_BYTES)
    try:
        info = parse_wubu_checkpoint(
            args.checkpoint, load_tensor_data=False,
            workers=getattr(args, "workers", 1) or 1,
            cache_path=getattr(args, "cache", None),
        )
    except CkptError as exc:
        sys.stderr.write(f"[ckpt_tool] {exc.code}: {exc.message}\n")
        return exit_code_for(exc.code)
    if args.write:
        if not info["healthy"]:
            sys.stderr.write(f"[ckpt_tool] refusing to seal unhealthy checkpoint: {args.checkpoint}\n")
            return 1
        manifest = {
            "schema": "wubu.checkpoint.manifest",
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
            "tensor_manifest_sha256": info["tensor_manifest_sha256"],
            "healthy": True,
        }
        attach_summary_digest(manifest)
        validate_structured_output(manifest, "wubu.checkpoint.manifest")
        manifest["signature"] = sign_manifest(manifest, sign_key)
        manifest_bytes = atomic_write_json(args.write, manifest, max_bytes=budget)
        print(f"[ckpt_tool] sealed manifest {args.write} ({manifest_bytes} bytes, "
              f"sha256={info['sha256'][:16]}..., step={info['step']})")
        return 0
    if args.verify:
        if not os.path.isfile(args.verify):
            sys.stderr.write(f"[ckpt_tool] manifest missing: {args.verify}\n")
            return 1
        try:
            with open(args.verify, "r", encoding="utf-8") as f:
                m = strict_json_loads(f.read())
            if not isinstance(m, dict):
                raise CkptError("E_SCHEMA", "manifest is not a JSON object")
            manifest_size = int(m.get("file_size", -1))
        except CkptError as exc:
            sys.stderr.write(f"[ckpt_tool] {exc.code}: manifest unreadable {args.verify}: {exc.message}\n")
            return exit_code_for(exc.code)
        except (OSError, ValueError, TypeError) as exc:
            sys.stderr.write(f"[ckpt_tool] manifest unreadable: {args.verify}: {exc}\n")
            return 1
        signature_ok = True
        if "signature" in m:
            signature_ok = verify_manifest_signature(m, sign_key)
        schema_ok = m.get("schema") == "wubu.checkpoint.manifest"
        digest_ok = verify_summary_digest(m)
        ok = (
            info["healthy"]
            and schema_ok
            and digest_ok
            and signature_ok
            and m.get("sha256") == info["sha256"]
            and m.get("fnv1a") == info["fnv1a_stored"]
            and manifest_size == info["file_size"]
            and m.get("tensor_manifest_sha256") == info["tensor_manifest_sha256"]
        )
        if ok:
            print(f"[ckpt_tool] manifest VERIFIED: {args.checkpoint} matches {args.verify}")
            return 0
        if not schema_ok:
            code = "E_SCHEMA"
        elif not digest_ok:
            code = "E_INTEGRITY"
        elif not signature_ok:
            code = "E_SIGNATURE"
        else:
            code = "E_INTEGRITY"
        sys.stderr.write(
            f"[ckpt_tool] {code}: manifest MISMATCH for {args.checkpoint} vs {args.verify}\n"
        )
        return exit_code_for(code)
    sys.stderr.write("[ckpt_tool] specify --write or --verify for manifest\n")
    return RC_USAGE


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
        "schema": "wubu.checkpoint.overlap",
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
    if args.json or getattr(args, "jsonl", False):
        compact = {
            "schema": "wubu.checkpoint.overlap",
            "train": args.train,
            "val": args.val,
            "passed": passed,
            "val_overlap_ratio": round(ratio, 6),
        }
        try:
            emit_machine_output(res, args, "wubu.checkpoint.overlap", compact)
        except CkptError as exc:
            print(canonical_json(error_payload(exc.code, exc.message)))
            return exit_code_for(exc.code)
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


# ---------------------------------------------------------------------------
# BitBall quantized edge-bundle export / import / verify
# ---------------------------------------------------------------------------

def bitball_encoding_from_name(name: str) -> int:
    key = str(name).strip().lower()
    if key not in BITBALL_NAME_TO_ENCODING:
        raise CkptError(
            "E_UNSUPPORTED",
            f"unsupported encoding {name!r} (expected two-bit or base3)",
        )
    return BITBALL_NAME_TO_ENCODING[key]


def bitball_zero_density(values) -> float:
    count = len(values)
    if count == 0:
        return 0.0
    zeros = sum(1 for value in values if float(value) == 0.0)
    return zeros / float(count)


def bitball_select_encoding(values, name: str,
                            zero_density_threshold: float) -> int:
    """Select two-bit or base3 from observed zero density (config-driven)."""
    if not math.isfinite(zero_density_threshold) or not (
        0.0 <= zero_density_threshold <= 1.0
    ):
        raise CkptError("E_SCHEMA", "zero_density_threshold must be in [0, 1]")
    if str(name).strip().lower() == "auto":
        density = bitball_zero_density(values)
        return (
            BITBALL_ENCODING_BASE3
            if density >= zero_density_threshold
            else BITBALL_ENCODING_TWO_BIT
        )
    return bitball_encoding_from_name(name)


def bitball_config_fingerprint(encoding: int, group_size: int,
                               threshold_ratio: float, weight_clip: float,
                               scale_min: float, scale_max: float,
                               zero_density_threshold: float) -> str:
    """Stable fingerprint over every BitBall conversion threshold."""
    payload = {
        "encoding": BITBALL_ENCODING_NAMES.get(encoding, str(encoding)),
        "group_size": int(group_size),
        "threshold_ratio": float(threshold_ratio),
        "weight_clip": float(weight_clip),
        "scale_min": float(scale_min),
        "scale_max": float(scale_max),
        "zero_density_threshold": float(zero_density_threshold),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def bitball_validate_thresholds(group_size: int, threshold_ratio: float,
                                weight_clip: float, scale_min: float,
                                scale_max: float,
                                zero_density_threshold: float) -> None:
    """Range-validate every BitBall threshold mirrored from WuBuConfig.

    Each value arrives through its CLI override (--group-size,
    --threshold-ratio, --weight-clip, --scale-min, --scale-max,
    --zero-density-threshold), is validated here, and is folded into the
    deterministic config fingerprint carried by export/verify/import.
    """
    if not isinstance(group_size, int) or group_size < 0:
        raise CkptError("E_SCHEMA", "group_size must be a non-negative int")
    if not math.isfinite(threshold_ratio) or threshold_ratio < 0.0:
        raise CkptError("E_SCHEMA", "threshold_ratio must be finite and >= 0")
    if not math.isfinite(weight_clip) or weight_clip < 0.0:
        raise CkptError("E_SCHEMA", "weight_clip must be finite and >= 0")
    if not math.isfinite(scale_min) or scale_min <= 0.0:
        raise CkptError("E_SCHEMA", "scale_min must be finite and > 0")
    if not math.isfinite(scale_max) or scale_max < scale_min:
        raise CkptError("E_SCHEMA", "scale_max must be finite and >= scale_min")
    if not math.isfinite(zero_density_threshold) or not (
        0.0 <= zero_density_threshold <= 1.0
    ):
        raise CkptError(
            "E_SCHEMA", "zero_density_threshold must be within [0, 1]"
        )


def bitball_packed_bytes(encoding: int, count: int) -> int:
    if count <= 0:
        return 0
    if encoding == BITBALL_ENCODING_TWO_BIT:
        return (count + 3) // 4
    if encoding == BITBALL_ENCODING_BASE3:
        return (count + 4) // 5
    raise CkptError("E_UNSUPPORTED", f"unsupported encoding id {encoding}")


def bitball_pack_trits(trits: list, encoding: int) -> bytes:
    count = len(trits)
    out = bytearray(bitball_packed_bytes(encoding, count))
    if encoding == BITBALL_ENCODING_TWO_BIT:
        for index, trit in enumerate(trits):
            if trit < -1 or trit > 1:
                raise CkptError("E_TRIT", f"trit out of range at index {index}")
            out[index // 4] |= (trit + 1) << (2 * (index % 4))
        return bytes(out)
    for byte_index in range(len(out)):
        code = 0
        power = 1
        for offset in range(5):
            index = byte_index * 5 + offset
            if index >= count:
                break
            trit = trits[index]
            if trit < -1 or trit > 1:
                raise CkptError("E_TRIT", f"trit out of range at index {index}")
            code += (trit + 1) * power
            power *= 3
        out[byte_index] = code
    return bytes(out)


def bitball_unpack_trits(packed: bytes, count: int, encoding: int) -> list:
    needed = bitball_packed_bytes(encoding, count)
    if len(packed) < needed:
        raise CkptError(
            "E_TRUNCATED",
            f"packed trits truncated: need {needed} bytes, have {len(packed)}",
        )
    if encoding == BITBALL_ENCODING_TWO_BIT:
        trits = []
        full = count // 4
        for byte_index in range(full):
            quad = BITBALL_TWO_BIT_DECODE[packed[byte_index]]
            if 2 in quad:
                raise CkptError(
                    "E_TRIT",
                    f"reserved two-bit code at index {byte_index * 4}",
                )
            trits.extend(quad)
        remaining = count - full * 4
        if remaining:
            quad = BITBALL_TWO_BIT_DECODE[packed[full]]
            for offset in range(remaining):
                if quad[offset] == 2:
                    raise CkptError(
                        "E_TRIT",
                        f"reserved two-bit code at index {full * 4 + offset}",
                    )
                trits.append(quad[offset])
        return trits
    trits = []
    for byte_index in range(needed):
        trits.extend(BITBALL_BASE3_DECODE[packed[byte_index]])
    del trits[count:]
    return trits


def bitball_quantize_values(values, encoding: int, group_size: int,
                           threshold_ratio: float, weight_clip: float,
                           scale_min: float, scale_max: float) -> dict:
    count = len(values)
    if count == 0:
        raise CkptError("E_EMPTY", "cannot quantize an empty tensor")
    if group_size <= 0:
        raise CkptError("E_SCHEMA", "group_size must be positive")
    if not math.isfinite(threshold_ratio) or threshold_ratio < 0.0:
        raise CkptError("E_SCHEMA", "threshold_ratio must be finite and >= 0")
    if not (scale_min > 0.0) or not (scale_max >= scale_min):
        raise CkptError("E_SCHEMA", "invalid scale bounds")
    shadow = []
    for value in values:
        if not math.isfinite(value):
            raise CkptError("E_NONFINITE", "non-finite tensor value")
        if value > weight_clip:
            shadow.append(weight_clip)
        elif value < -weight_clip:
            shadow.append(-weight_clip)
        else:
            shadow.append(float(value))
    trits = [0] * count
    scales = []
    for start in range(0, count, group_size):
        end = min(start + group_size, count)
        width = end - start
        inv = 1.0 / width
        acc = 0.0
        for index in range(start, end):
            acc += abs(shadow[index]) * inv
        if not math.isfinite(acc):
            raise CkptError("E_NONFINITE", "non-finite group absmean")
        scale = min(scale_max, max(scale_min, acc))
        scales.append(scale)
        threshold = threshold_ratio * scale
        if not math.isfinite(threshold):
            threshold = math.inf
        for index in range(start, end):
            value = shadow[index]
            if value > threshold:
                trits[index] = 1
            elif value < -threshold:
                trits[index] = -1
            else:
                trits[index] = 0
    packed = bitball_pack_trits(trits, encoding)
    return {
        "packed": packed,
        "trits": trits,
        "scales": scales,
        "n_elems": count,
        "group_size": group_size,
        "encoding": encoding,
    }


def bitball_dequantize_trits(packed: bytes, scales: list, n_elems: int,
                             group_size: int, encoding: int) -> tuple:
    trits = bitball_unpack_trits(packed, n_elems, encoding)
    groups = (n_elems + group_size - 1) // group_size
    if len(scales) < groups:
        raise CkptError(
            "E_TRUNCATED",
            f"scale table has {len(scales)} groups, need {groups}",
        )
    output = []
    for group_index in range(groups):
        scale = scales[group_index]
        if not math.isfinite(scale):
            raise CkptError("E_NONFINITE", "non-finite group scale")
        start = group_index * group_size
        end = min(start + group_size, n_elems)
        if scale == 0.0:
            output.extend([0.0] * (end - start))
        else:
            output.extend(float(trit) * scale for trit in trits[start:end])
    return trits, output


def bitball_relative_error(original, reconstructed) -> tuple:
    error_sq = 0.0
    reference_sq = 0.0
    max_abs = 0.0
    for left, right in zip(original, reconstructed):
        diff = float(right) - float(left)
        error_sq += diff * diff
        reference_sq += float(left) * float(left)
        magnitude = abs(diff)
        if magnitude > max_abs:
            max_abs = magnitude
    if not math.isfinite(error_sq) or not math.isfinite(reference_sq):
        raise CkptError("E_NONFINITE", "non-finite quantization error")
    relative = math.sqrt(error_sq / reference_sq) if reference_sq > 0.0 else (
        math.sqrt(error_sq) if error_sq > 0.0 else 0.0
    )
    return relative, max_abs


def bitball_read_manifest(manifest_bytes: bytes, sign_key: str) -> dict:
    manifest = strict_json_loads(manifest_bytes.decode("utf-8", errors="strict"))
    if not isinstance(manifest, dict):
        raise CkptError("E_SCHEMA", "bundle manifest is not a JSON object")
    if manifest.get("schema") != BITBALL_SCHEMA:
        raise CkptError("E_SCHEMA", "bundle manifest schema mismatch")
    if not verify_manifest_signature(manifest, sign_key):
        raise CkptError("E_SIGNATURE", "bundle manifest signature mismatch")
    tensors = manifest.get("tensors")
    if not isinstance(tensors, list) or len(tensors) != manifest.get("n_tensors"):
        raise CkptError("E_SCHEMA", "bundle tensor count mismatch")
    return manifest


def bitball_bundle_layout(payload: bytes, manifest: dict) -> dict:
    """Validate offsets and return the raw per-tensor packed/scales slices."""
    total = len(payload)
    seen = set()
    slices = []
    covered = 0
    intervals = []
    for entry in manifest["tensors"]:
        if not isinstance(entry, dict):
            raise CkptError("E_SCHEMA", "bundle tensor entry is not an object")
        name = entry.get("name")
        if not isinstance(name, str) or not name or name in seen:
            raise CkptError("E_SCHEMA", f"invalid or duplicate bundle tensor {name!r}")
        seen.add(name)
        n_elems = entry.get("n_elems")
        group_size = entry.get("group_size")
        packed_offset = entry.get("packed_offset")
        packed_len = entry.get("packed_len")
        scales_offset = entry.get("scales_offset")
        scales_len = entry.get("scales_len")
        for field, value in (
            ("n_elems", n_elems), ("group_size", group_size),
            ("packed_offset", packed_offset), ("packed_len", packed_len),
            ("scales_offset", scales_offset), ("scales_len", scales_len),
        ):
            if not isinstance(value, int) or value < 0:
                raise CkptError("E_SCHEMA", f"bundle {field} invalid for {name}")
        if group_size == 0 or n_elems == 0:
            raise CkptError("E_SCHEMA", f"bundle {name} has zero shape")
        if entry.get("encoding") not in BITBALL_ENCODING_NAMES:
            raise CkptError("E_UNSUPPORTED", f"bundle {name} encoding invalid")
        expected_packed = bitball_packed_bytes(entry["encoding"], n_elems)
        if packed_len != expected_packed:
            raise CkptError(
                "E_SCHEMA",
                f"bundle {name} packed length {packed_len} != {expected_packed}",
            )
        expected_groups = (n_elems + group_size - 1) // group_size
        if "n_groups" in entry and entry["n_groups"] != expected_groups:
            raise CkptError(
                "E_SCHEMA",
                f"bundle {name} n_groups {entry['n_groups']} != {expected_groups}",
            )
        if scales_len != expected_groups * 8:
            raise CkptError(
                "E_SCHEMA",
                f"bundle {name} scales length {scales_len} != {expected_groups * 8}",
            )
        if packed_offset + packed_len > total or scales_offset + scales_len > total:
            raise CkptError("E_TRUNCATED", f"bundle slice out of range for {name}")
        packed = payload[packed_offset:packed_offset + packed_len]
        scale_bytes = payload[scales_offset:scales_offset + scales_len]
        scales = list(struct.unpack(f"<{scales_len // 8}d", scale_bytes))
        for scale in scales:
            if not math.isfinite(scale):
                raise CkptError("E_NONFINITE", f"bundle {name} has non-finite scale")
        if hashlib.sha256(packed).hexdigest() != entry.get("packed_sha256"):
            raise CkptError("E_TENSOR_MANIFEST", f"packed sha256 mismatch for {name}")
        if hashlib.sha256(scale_bytes).hexdigest() != entry.get("scales_sha256"):
            raise CkptError("E_TENSOR_MANIFEST", f"scales sha256 mismatch for {name}")
        covered += packed_len + scales_len
        intervals.append((packed_offset, packed_offset + packed_len))
        intervals.append((scales_offset, scales_offset + scales_len))
        slices.append({
            "entry": entry,
            "packed": packed,
            "scales": scales,
        })
    if covered != total:
        raise CkptError(
            "E_TRAILING",
            f"bundle payload has {total - covered} unexpected/overlapping bytes",
        )
    intervals.sort()
    cursor = 0
    for start, end in intervals:
        if start < cursor:
            raise CkptError(
                "E_BUNDLE_MANIFEST",
                f"bundle payload slices overlap at offset {start}",
            )
        if start != cursor:
            raise CkptError(
                "E_TRAILING",
                f"bundle payload has {start - cursor} uncovered bytes at {cursor}",
            )
        cursor = end
    if cursor != total:
        raise CkptError(
            "E_TRAILING",
            f"bundle payload has {total - cursor} trailing bytes",
        )
    manifest_total = manifest.get("total_elems")
    if isinstance(manifest_total, int) and manifest_total != sum(
        item["entry"]["n_elems"] for item in slices
    ):
        raise CkptError(
            "E_BUNDLE_MANIFEST",
            f"bundle total_elems {manifest_total} does not match tensors",
        )
    return {"slices": slices}


def write_binary_atomic(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wubu_bundle_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def cmd_bitball_export(args) -> int:
    sign_key = args.sign_key or DEFAULT_SIGN_KEY
    try:
        zero_density_threshold = float(
            getattr(args, "zero_density_threshold", 0.5)
        )
        bitball_validate_thresholds(
            args.group_size, args.threshold_ratio, args.weight_clip,
            args.scale_min, args.scale_max, zero_density_threshold,
        )
        if str(args.encoding).strip().lower() != "auto":
            encoding = bitball_encoding_from_name(args.encoding)
        else:
            encoding = BITBALL_ENCODING_BASE3
        info = parse_wubu_checkpoint(args.checkpoint, load_tensor_data=True)
        if not info["healthy"]:
            raise CkptError(
                "E_INTEGRITY", "refusing to export an unhealthy checkpoint"
            )
        if info["n_tensors"] > args.max_tensors:
            raise CkptError(
                "E_CAPACITY_LIMIT",
                f"tensor count {info['n_tensors']} exceeds limit {args.max_tensors}",
            )
        arrays = info["_arrays"]
        if str(args.encoding).strip().lower() == "auto":
            total_values = 0
            total_zeros = 0
            for values in arrays.values():
                total_values += len(values)
                total_zeros += sum(1 for value in values if float(value) == 0.0)
            density = (
                total_zeros / float(total_values) if total_values else 0.0
            )
            encoding = (
                BITBALL_ENCODING_BASE3
                if density >= zero_density_threshold
                else BITBALL_ENCODING_TWO_BIT
            )
        config_fingerprint = bitball_config_fingerprint(
            encoding, args.group_size, args.threshold_ratio, args.weight_clip,
            args.scale_min, args.scale_max, zero_density_threshold,
        )
        payload = bytearray()
        manifest_tensors = []
        detailed = []
        total_elems = 0
        for tensor in info["tensors"]:
            name = tensor["name"]
            values = arrays[name]
            n_elems = len(values)
            if n_elems == 0:
                raise CkptError("E_EMPTY", f"empty tensor {name}")
            if n_elems > args.max_elements:
                raise CkptError(
                    "E_CAPACITY_LIMIT",
                    f"tensor {name} has {n_elems} elems > {args.max_elements}",
                )
            group_size = args.group_size if args.group_size > 0 else n_elems
            if group_size > n_elems:
                group_size = n_elems
            weight_clip = args.weight_clip
            if weight_clip <= 0.0:
                absmax = max((abs(float(v)) for v in values), default=0.0)
                weight_clip = max(absmax, args.scale_min)
            quantized = bitball_quantize_values(
                values, encoding, group_size, args.threshold_ratio,
                weight_clip, args.scale_min, args.scale_max,
            )
            packed = quantized["packed"]
            scales = quantized["scales"]
            scales_bytes = bitball_f64_bytes(scales)
            trits, reconstructed = bitball_dequantize_trits(
                packed, scales, n_elems, group_size, encoding
            )
            if trits != quantized["trits"]:
                raise CkptError(
                    "E_ROUNDTRIP", f"{name} pack/unpack trit mismatch"
                )
            rel_err, max_abs = bitball_relative_error(values, reconstructed)
            if args.max_relative_error is not None and rel_err > args.max_relative_error:
                raise CkptError(
                    "E_ROUNDTRIP",
                    f"{name} relative error {rel_err:.6g} exceeds "
                    f"{args.max_relative_error:.6g}",
                )
            packed_offset = len(payload)
            payload += packed
            scales_offset = len(payload)
            payload += scales_bytes
            dequant_bytes = bitball_f64_bytes(reconstructed)
            entry = {
                "name": name,
                "n_elems": n_elems,
                "n_groups": len(scales),
                "encoding": encoding,
                "group_size": group_size,
                "packed_offset": packed_offset,
                "packed_len": len(packed),
                "packed_sha256": hashlib.sha256(packed).hexdigest(),
                "scales_offset": scales_offset,
                "scales_len": len(scales_bytes),
                "scales_sha256": hashlib.sha256(scales_bytes).hexdigest(),
                "dequant_sha256": hashlib.sha256(dequant_bytes).hexdigest(),
                "original_sha256": tensor["sha256"],
                "relative_error": rel_err,
                "max_abs_error": max_abs,
            }
            manifest_tensors.append(entry)
            detailed.append({
                "name": name,
                "n_elems": n_elems,
                "n_groups": len(scales),
                "relative_error": rel_err,
                "max_abs_error": max_abs,
                "packed_bytes": len(packed),
                "scale_bytes": len(scales_bytes),
            })
            total_elems += n_elems
        manifest = {
            "schema": BITBALL_SCHEMA,
            "source_checkpoint": os.path.basename(args.checkpoint),
            "source_sha256": info["sha256"],
            "encoding": BITBALL_ENCODING_NAMES[encoding],
            "group_size": args.group_size,
            "threshold_ratio": args.threshold_ratio,
            "weight_clip": args.weight_clip,
            "scale_min": args.scale_min,
            "scale_max": args.scale_max,
            "zero_density_threshold": zero_density_threshold,
            "config_fingerprint": config_fingerprint,
            "n_tensors": len(manifest_tensors),
            "total_elems": total_elems,
            "total_packed_bytes": sum(t["packed_len"] for t in manifest_tensors),
            "tensors": manifest_tensors,
        }
        manifest["tensor_manifest_sha256"] = tensor_manifest_digest([
            {"name": t["name"], "sha256": t["packed_sha256"]}
            for t in manifest_tensors
        ])
        attach_summary_digest(manifest)
        manifest["signature"] = sign_manifest(manifest, sign_key)
        manifest_bytes = canonical_json(manifest).encode("utf-8")
        header = struct.pack(
            BITBALL_HEADER_FMT,
            BITBALL_MAGIC,
            encoding,
            int(args.group_size),
            len(manifest_tensors),
            0,
            len(manifest_bytes),
        )
        body = header + manifest_bytes + bytes(payload)
        write_binary_atomic(args.out, body)
        certificate = {
            "schema": "wubu.bitball.certificate",
            "bundle": os.path.basename(args.out),
            "source_sha256": info["sha256"],
            "bundle_sha256": hashlib.sha256(body).hexdigest(),
            "n_tensors": len(manifest_tensors),
            "total_elems": total_elems,
            "tensor_manifest_sha256": manifest["tensor_manifest_sha256"],
            "config_fingerprint": config_fingerprint,
            "signature": manifest["signature"],
            "tensors": detailed,
        }
        attach_summary_digest(certificate)
        if args.certificate:
            atomic_write_json(args.certificate, certificate)
        result = {
            "schema": "wubu.bitball.export",
            "ok": True,
            "bundle": args.out,
            "n_tensors": len(manifest_tensors),
            "total_elems": total_elems,
            "encoding": BITBALL_ENCODING_NAMES[encoding],
            "bundle_bytes": len(body),
            "tensor_manifest_sha256": manifest["tensor_manifest_sha256"],
            "config_fingerprint": config_fingerprint,
            "signature": manifest["signature"],
        }
        if args.json or getattr(args, "jsonl", False):
            attach_summary_digest(result)
            validate_structured_output(result, "wubu.bitball.export")
            if getattr(args, "jsonl", False):
                sys.stdout.write(canonical_json(result) + "\n")
            else:
                print(canonical_json(result))
        else:
            print(
                f"[ckpt_tool] exported {len(manifest_tensors)} tensors "
                f"({total_elems} elems) -> {args.out} "
                f"encoding={result['encoding']} bytes={len(body)}"
            )
        return 0
    except CkptError as exc:
        return _emit_structured_error(args, exc)


def _emit_structured_error(args, exc: CkptError) -> int:
    if getattr(args, "json", False):
        print(canonical_json(error_payload(exc.code, exc.message)))
    else:
        sys.stderr.write(f"[ckpt_tool] {exc.code}: {exc.message}\n")
    return exit_code_for(exc.code)


def _read_bitball_bundle(path: str, sign_key: str) -> tuple:
    if not os.path.isfile(path):
        raise CkptError("E_NOT_FOUND", f"bundle not found: {path}")
    with open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) < BITBALL_HEADER_SIZE:
        raise CkptError(
            "E_TRUNCATED",
            f"bundle too small ({len(raw)} < {BITBALL_HEADER_SIZE} bytes)",
        )
    magic, encoding, group_size, n_tensors, _reserved, manifest_len = (
        struct.unpack_from(BITBALL_HEADER_FMT, raw, 0)
    )
    if magic != BITBALL_MAGIC:
        raise CkptError("E_MAGIC", f"invalid bundle magic {magic!r}")
    if encoding not in BITBALL_ENCODING_NAMES:
        raise CkptError("E_UNSUPPORTED", f"unsupported bundle encoding {encoding}")
    if manifest_len == 0 or BITBALL_HEADER_SIZE + manifest_len > len(raw):
        raise CkptError("E_TRUNCATED", "bundle manifest length out of range")
    manifest = bitball_read_manifest(
        raw[BITBALL_HEADER_SIZE:BITBALL_HEADER_SIZE + manifest_len], sign_key
    )
    if "summary_digest" in manifest and not verify_summary_digest(manifest):
        raise CkptError("E_INTEGRITY", "bundle manifest summary digest mismatch")
    if "config_fingerprint" in manifest:
        expected_fp = bitball_config_fingerprint(
            encoding,
            int(manifest.get("group_size", 0)),
            float(manifest.get("threshold_ratio", 0.0)),
            float(manifest.get("weight_clip", 0.0)),
            float(manifest.get("scale_min", 0.0)),
            float(manifest.get("scale_max", 0.0)),
            float(manifest.get("zero_density_threshold", 0.5)),
        )
        if expected_fp != manifest.get("config_fingerprint"):
            raise CkptError(
                "E_BUNDLE_MANIFEST", "bundle config fingerprint mismatch"
            )
    if manifest.get("n_tensors") != n_tensors:
        raise CkptError("E_BUNDLE_MANIFEST", "bundle tensor count mismatch")
    if manifest.get("encoding") != BITBALL_ENCODING_NAMES[encoding]:
        raise CkptError("E_BUNDLE_MANIFEST", "bundle encoding mismatch")
    payload = memoryview(raw)[BITBALL_HEADER_SIZE + manifest_len:]
    layout = bitball_bundle_layout(payload, manifest)
    for item in layout["slices"]:
        if item["entry"]["encoding"] != encoding:
            raise CkptError(
                "E_BUNDLE_MANIFEST",
                f"per-tensor encoding mismatch for {item['entry']['name']}",
            )
    return {
        "raw": raw,
        "manifest": manifest,
        "layout": layout,
        "encoding": encoding,
        "group_size": group_size,
        "payload": payload,
    }


def cmd_bitball_verify(args) -> int:
    sign_key = args.sign_key or DEFAULT_SIGN_KEY
    try:
        bundle = _read_bitball_bundle(args.bundle, sign_key)
        manifest = bundle["manifest"]
        verified = []
        for item in bundle["layout"]["slices"]:
            entry = item["entry"]
            trits, reconstructed = bitball_dequantize_trits(
                item["packed"], item["scales"], entry["n_elems"],
                entry["group_size"], entry["encoding"],
            )
            dequant_bytes = bitball_f64_bytes(reconstructed)
            if hashlib.sha256(dequant_bytes).hexdigest() != entry.get("dequant_sha256"):
                raise CkptError(
                    "E_TENSOR_MANIFEST",
                    f"dequant sha256 mismatch for {entry['name']}",
                )
            if entry["encoding"] != bundle["encoding"]:
                raise CkptError(
                    "E_BUNDLE_MANIFEST",
                    f"per-tensor encoding mismatch for {entry['name']}",
                )
            verified.append({
                "name": entry["name"],
                "n_elems": entry["n_elems"],
                "n_groups": len(item["scales"]),
                "packed_sha256": entry["packed_sha256"],
                "dequant_sha256": entry["dequant_sha256"],
            })
        digest = tensor_manifest_digest([
            {"name": item["name"], "sha256": item["packed_sha256"]}
            for item in verified
        ])
        if digest != manifest.get("tensor_manifest_sha256"):
            raise CkptError("E_BUNDLE_MANIFEST", "tensor manifest digest mismatch")
        result = {
            "schema": "wubu.bitball.verify",
            "ok": True,
            "bundle": args.bundle,
            "n_tensors": len(verified),
            "encoding": manifest["encoding"],
            "bundle_sha256": hashlib.sha256(bundle["raw"]).hexdigest(),
            "tensor_manifest_sha256": digest,
            "config_fingerprint": manifest.get("config_fingerprint"),
            "signature": manifest["signature"],
        }
        if args.json or getattr(args, "jsonl", False):
            attach_summary_digest(result)
            validate_structured_output(result, "wubu.bitball.verify")
            if getattr(args, "jsonl", False):
                sys.stdout.write(canonical_json(result) + "\n")
            else:
                print(canonical_json(result))
        else:
            print(
                f"[ckpt_tool] bundle VERIFIED: {args.bundle} "
                f"tensors={len(verified)} encoding={manifest['encoding']}"
            )
        return 0
    except CkptError as exc:
        return _emit_structured_error(args, exc)


def cmd_bitball_import(args) -> int:
    sign_key = args.sign_key or DEFAULT_SIGN_KEY
    try:
        bundle = _read_bitball_bundle(args.bundle, sign_key)
        manifest = bundle["manifest"]
        reference = None
        if args.against:
            reference = parse_wubu_checkpoint(args.against, load_tensor_data=True)
            if not reference["healthy"]:
                raise CkptError(
                    "E_INTEGRITY", "reference checkpoint is unhealthy"
                )
        reference_tensors = (
            {t["name"]: t for t in reference["tensors"]}
            if reference is not None else {}
        )
        reports = []
        total_elems = 0
        max_relative = 0.0
        for item in bundle["layout"]["slices"]:
            entry = item["entry"]
            trits, reconstructed = bitball_dequantize_trits(
                item["packed"], item["scales"], entry["n_elems"],
                entry["group_size"], entry["encoding"],
            )
            repacked = bitball_pack_trits(trits, entry["encoding"])
            if repacked != item["packed"]:
                raise CkptError(
                    "E_ROUNDTRIP",
                    f"{entry['name']} fails pack/unpack conversion equivalence",
                )
            dequant_bytes = bitball_f64_bytes(reconstructed)
            if hashlib.sha256(dequant_bytes).hexdigest() != entry.get("dequant_sha256"):
                raise CkptError(
                    "E_TENSOR_MANIFEST",
                    f"dequant sha256 mismatch for {entry['name']}",
                )
            relative = entry.get("relative_error", 0.0)
            if args.against:
                if entry["name"] not in reference_tensors:
                    raise CkptError(
                        "E_TENSOR_MANIFEST",
                        f"reference missing tensor {entry['name']}",
                    )
                ref_tensor = reference_tensors[entry["name"]]
                if ref_tensor["n_elems"] != entry["n_elems"]:
                    raise CkptError(
                        "E_TENSOR_MANIFEST",
                        f"reference shape mismatch for {entry['name']}",
                    )
                if ref_tensor["sha256"] != entry.get("original_sha256"):
                    raise CkptError(
                        "E_TENSOR_MANIFEST",
                        f"reference tensor sha256 mismatch for {entry['name']}",
                    )
                original = reference["_arrays"][entry["name"]]
                relative, max_abs = bitball_relative_error(original, reconstructed)
                if args.max_relative_error is not None and relative > args.max_relative_error:
                    raise CkptError(
                        "E_ROUNDTRIP",
                        f"{entry['name']} relative error {relative:.6g} exceeds "
                        f"{args.max_relative_error:.6g}",
                    )
            total_elems += entry["n_elems"]
            if relative > max_relative:
                max_relative = relative
            reports.append({
                "name": entry["name"],
                "n_elems": entry["n_elems"],
                "group_size": entry["group_size"],
                "relative_error": relative,
                "packed_sha256": entry["packed_sha256"],
                "dequant_sha256": entry["dequant_sha256"],
            })
        result = {
            "schema": "wubu.bitball.import",
            "ok": True,
            "bundle": args.bundle,
            "n_tensors": len(reports),
            "total_elems": total_elems,
            "max_relative_error": max_relative,
            "roundtrip_equivalence": True,
            "tensors": reports,
        }
        attach_summary_digest(result)
        validate_structured_output(result, "wubu.bitball.import")
        if args.out:
            atomic_write_json(args.out, result)
        if args.json or getattr(args, "jsonl", False):
            if getattr(args, "jsonl", False):
                sys.stdout.write(canonical_json(result) + "\n")
            else:
                print(canonical_json(result))
        else:
            print(
                f"[ckpt_tool] imported {len(reports)} tensors "
                f"({total_elems} elems) roundtrip=OK "
                f"max_relative_error={max_relative:.3g}"
            )
        return 0
    except CkptError as exc:
        return _emit_structured_error(args, exc)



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


def bitball_boundary_self_check(max_length: int = 1000) -> int:
    """Deterministic boundary + fuzz sweep for BitBall pack/quantize paths."""
    cases = 0
    for encoding in (BITBALL_ENCODING_TWO_BIT, BITBALL_ENCODING_BASE3):
        for length in range(1, max_length + 1):
            trits = [((index * 7 + length) % 3) - 1 for index in range(length)]
            packed = bitball_pack_trits(trits, encoding)
            assert len(packed) == bitball_packed_bytes(encoding, length)
            decoded = bitball_unpack_trits(packed, length, encoding)
            assert decoded == trits
            group_size = length if length < 3 else max(1, length // 3)
            values = [
                ((((index * 37 + length * 11) % 101) - 50) / 51.0)
                for index in range(length)
            ]
            quantized = bitball_quantize_values(
                values, encoding, group_size, 0.7, 1.0, 1e-6, 1e6
            )
            unpacked, reconstructed = bitball_dequantize_trits(
                quantized["packed"], quantized["scales"], length,
                group_size, encoding,
            )
            assert unpacked == quantized["trits"]
            assert len(reconstructed) == length
            cases += 1
    # Deterministic structured error paths.
    try:
        bitball_quantize_values([], BITBALL_ENCODING_BASE3, 1, 0.7, 1.0, 1e-6, 1e6)
        raise AssertionError("empty tensor must reject")
    except CkptError as exc:
        assert exc.code == "E_EMPTY"
    try:
        bitball_quantize_values([0.5], BITBALL_ENCODING_BASE3, 0, 0.7, 1.0, 1e-6, 1e6)
        raise AssertionError("zero group size must reject")
    except CkptError as exc:
        assert exc.code == "E_SCHEMA"
    try:
        bitball_quantize_values(
            [0.1, float("nan")], BITBALL_ENCODING_BASE3, 1, 0.7, 1.0, 1e-6, 1e6
        )
        raise AssertionError("non-finite values must reject")
    except CkptError as exc:
        assert exc.code == "E_NONFINITE"
    return cases


def _selftest_kv_blob(key: str, vtype: int, value: bytes) -> bytes:
    key_bytes = key.encode("utf-8")
    return (
        struct.pack("<I", len(key_bytes))
        + key_bytes
        + struct.pack("<II", vtype, len(value))
        + value
    )


def _selftest_build_checkpoint(seed: int, tensors: list) -> bytes:
    """Independent brute-force encoder for a canonical WUBUWUBU checkpoint."""
    tensor_bytes = bytearray()
    tensor_fnv = []
    for name, values in tensors:
        raw_floats = struct.pack(f"<{len(values)}f", *values)
        name_bytes = name.encode("utf-8")
        tensor_bytes += (
            struct.pack("<I", len(name_bytes))
            + name_bytes
            + struct.pack("<Q", len(values))
            + raw_floats
        )
        tensor_fnv.append(fnv1a_64_update(FNV_OFFSET, raw_floats))
    manifest_fnv = FNV_OFFSET
    for tensor_hash in tensor_fnv:
        manifest_fnv = fnv1a_64_update(manifest_fnv, struct.pack("<Q", tensor_hash))
    tensor_crc = crc32c(bytes(tensor_bytes))

    curvatures = [0.5, 0.75, 1.0][: 1 + (seed % 3)]
    kv_entries = [
        ("format_rev", KV_U32, struct.pack("<I", 1)),
        ("endian", KV_U32, struct.pack("<I", ENDIAN_MAGIC)),
        ("header_abi_bytes", KV_U32, struct.pack("<I", HEADER_ABI_BYTES)),
        ("abi_sizeof_float", KV_U32, struct.pack("<I", FLOAT_ABI_BYTES)),
        ("n_layers", KV_U32, struct.pack("<I", len(curvatures))),
        ("curvatures", KV_F32_ARR, struct.pack(f"<{len(curvatures)}f", *curvatures)),
        ("crc32c_tensors", KV_U32, struct.pack("<I", tensor_crc)),
        ("tensor_manifest_fnv1a", KV_U64, struct.pack("<Q", manifest_fnv)),
    ]
    kv_bytes = b"".join(_selftest_kv_blob(k, t, v) for k, t, v in kv_entries)
    file_size = (
        HEADER_SIZE
        + len(kv_bytes)
        + len(_selftest_kv_blob("file_size_bytes", KV_U32, struct.pack("<I", 0)))
        + len(tensor_bytes)
    )
    kv_entries.append(("file_size_bytes", KV_U32, struct.pack("<I", file_size)))
    kv_bytes = b"".join(_selftest_kv_blob(k, t, v) for k, t, v in kv_entries)
    payload = kv_bytes + bytes(tensor_bytes)
    assert HEADER_SIZE + len(payload) == file_size
    header_zero = struct.pack(
        HEADER_FMT,
        WUBU_MAGIC,
        len(kv_entries),
        len(tensors),
        seed + 1,
        4096 * (seed + 1),
        2.5 + seed,
        1.5 + seed,
        0,
    )
    checksum = fnv1a_64_update(FNV_OFFSET, header_zero)
    checksum = fnv1a_64_update(checksum, payload)
    header = struct.pack(
        HEADER_FMT,
        WUBU_MAGIC,
        len(kv_entries),
        len(tensors),
        seed + 1,
        4096 * (seed + 1),
        2.5 + seed,
        1.5 + seed,
        checksum,
    )
    return header + payload


def _selftest_rng_values(seed: int, count: int, scale: float) -> list:
    state = (seed + 1) * 0x9E3779B97F4A7C15 & MASK64
    out = []
    for _ in range(count):
        state ^= (state >> 12)
        state ^= (state << 25) & MASK64
        state ^= (state >> 27)
        state &= MASK64
        value = ((state * 2685821657736338717) & MASK64) >> 11
        out.append((value * (1.0 / 9007199254740992.0)) * 2.0 - 1.0)
    return [v * scale for v in out]


def _selftest_checkpoint_oracles(workdir: str) -> dict:
    cases = 0
    for seed in range(3):
        tensors = [
            ("tok.emb", _selftest_rng_values(seed, 24, 0.9)),
            ("layer.0.w_in", _selftest_rng_values(seed + 11, 32, 0.7)),
            ("head.lm_w", [1.0, -1.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0]),
        ]
        raw = _selftest_build_checkpoint(seed, tensors)
        path = os.path.join(workdir, f"oracle_seed{seed}.wubu")
        with open(path, "wb") as handle:
            handle.write(raw)
        info = parse_wubu_checkpoint(path, load_tensor_data=True)
        assert info["healthy"], f"seed {seed} checkpoint unhealthy"
        assert info["checksum_ok"] and info["metadata_ok"]
        assert info["n_tensors"] == len(tensors)
        for (name, values), tensor in zip(tensors, info["tensors"]):
            expected_sha = hashlib.sha256(
                struct.pack(f"<{len(values)}f", *values)
            ).hexdigest()
            assert tensor["name"] == name
            assert tensor["sha256"] == expected_sha
            loaded = list(info["_arrays"][name])
            for got, want in zip(loaded, values):
                assert abs(got - want) <= 1e-6 * (1.0 + abs(want))
        # 100% single-byte corruption detection across every payload region.
        positions = {
            0, 7, HEADER_SIZE - 8, HEADER_SIZE, HEADER_SIZE + 5,
            len(raw) // 2, len(raw) - 5, len(raw) - 1,
        }
        for pos in positions:
            corrupted = bytearray(raw)
            corrupted[pos] ^= 0x01
            bad_path = os.path.join(workdir, f"corrupt_seed{seed}_{pos}.wubu")
            with open(bad_path, "wb") as handle:
                handle.write(bytes(corrupted))
            detected = False
            try:
                bad_info = parse_wubu_checkpoint(bad_path)
                detected = not bad_info["healthy"]
            except CkptError:
                detected = True
            assert detected, f"single-byte corruption at {pos} not detected"
            cases += 1
        # Truncation detection at every structural boundary.
        for length in (0, 1, HEADER_SIZE - 1, HEADER_SIZE, len(raw) - 1):
            trunc_path = os.path.join(workdir, f"trunc_seed{seed}_{length}.wubu")
            with open(trunc_path, "wb") as handle:
                handle.write(raw[:length])
            detected = False
            try:
                trunc_info = parse_wubu_checkpoint(trunc_path)
                detected = not trunc_info["healthy"]
            except CkptError:
                detected = True
            assert detected, f"truncation to {length} bytes not detected"
            cases += 1
        # Canonical signed certificate roundtrip and tamper detection.
        sign_key = "selftest-key"
        certificate = build_certificate(info, sign_key)
        cert_path = os.path.join(workdir, f"cert_seed{seed}.json")
        atomic_write_json(cert_path, certificate)
        ok, code, _ = verify_certificate(cert_path, info, sign_key)
        assert ok and code == "E_OK"
        tampered = json.loads(json.dumps(certificate))
        tampered["tensors"][0]["sha256"] = "0" * 64
        tampered_path = os.path.join(workdir, f"cert_seed{seed}_bad.json")
        atomic_write_json(tampered_path, tampered)
        ok, code, _ = verify_certificate(tampered_path, info, sign_key)
        assert not ok and code in ("E_SIGNATURE", "E_TENSOR_MANIFEST")
        cases += 1
        manifest = {
            "schema": "wubu.checkpoint.manifest",
            "checkpoint": os.path.basename(path),
            "file_size": info["file_size"],
            "sha256": info["sha256"],
            "fnv1a": info["fnv1a_stored"],
            "n_tensors": info["n_tensors"],
            "tensor_manifest_sha256": info["tensor_manifest_sha256"],
        }
        manifest["signature"] = sign_manifest(manifest, sign_key)
        assert verify_manifest_signature(manifest, sign_key)
        manifest["sha256"] = "0" * 64
        assert not verify_manifest_signature(manifest, sign_key)
        cases += 1
    return {"checkpoint_oracle_cases": cases}


def _selftest_bitball_oracles() -> dict:
    cases = 0
    for seed in range(4):
        count = 11 + 7 * seed
        values = _selftest_rng_values(seed + 21, count, 1.3)
        for encoding in (BITBALL_ENCODING_TWO_BIT, BITBALL_ENCODING_BASE3):
            for group_size in (1, 3, count):
                quantized = bitball_quantize_values(
                    values, encoding, group_size, 0.7, 1.0, 1e-6, 1e6
                )
                reference_trits = [0] * count
                reference_scales = []
                for start in range(0, count, group_size):
                    end = min(start + group_size, count)
                    clipped = [max(-1.0, min(1.0, float(v))) for v in values[start:end]]
                    scale = sum(abs(v) for v in clipped) / (end - start)
                    scale = min(1e6, max(1e-6, scale))
                    reference_scales.append(scale)
                    threshold = 0.7 * scale
                    for offset, value in enumerate(clipped):
                        reference_trits[start + offset] = (
                            1 if value > threshold else (-1 if value < -threshold else 0)
                        )
                assert quantized["trits"] == reference_trits
                for got, want in zip(quantized["scales"], reference_scales):
                    assert abs(got - want) <= 1e-12 * (1.0 + abs(want))
                trits, reconstructed = bitball_dequantize_trits(
                    quantized["packed"], quantized["scales"], count,
                    group_size, encoding,
                )
                assert trits == reference_trits
                assert bitball_pack_trits(trits, encoding) == quantized["packed"]
                for index, trit in enumerate(trits):
                    expected = float(trit) * reference_scales[index // group_size]
                    assert reconstructed[index] == expected or abs(
                        reconstructed[index] - expected
                    ) <= 1e-15
                cases += 1
    # Deterministic malformed-input corpus.
    malformed = 0
    for bad in (
        (b"", 4, BITBALL_ENCODING_BASE3),
        (b"\xff", 4, BITBALL_ENCODING_TWO_BIT),
        (b"\x00", 6, BITBALL_ENCODING_BASE3),
        (b"", 1, BITBALL_ENCODING_TWO_BIT),
    ):
        try:
            bitball_unpack_trits(bad[0], bad[1], bad[2])
            raise AssertionError("malformed packed trits accepted")
        except CkptError:
            malformed += 1
    for args in (
        ([], BITBALL_ENCODING_BASE3, 1, 0.7, 1.0, 1e-6, 1e6),
        ([0.5], BITBALL_ENCODING_BASE3, 0, 0.7, 1.0, 1e-6, 1e6),
        ([0.5], 99, 1, 0.7, 1.0, 1e-6, 1e6),
        ([float("nan")], BITBALL_ENCODING_BASE3, 1, 0.7, 1.0, 1e-6, 1e6),
        ([float("inf")], BITBALL_ENCODING_BASE3, 1, 0.7, 1.0, 1e-6, 1e6),
        ([0.5], BITBALL_ENCODING_BASE3, 1, -0.1, 1.0, 1e-6, 1e6),
        ([0.5], BITBALL_ENCODING_BASE3, 1, 0.7, 1.0, 2.0, 1.0),
    ):
        try:
            bitball_quantize_values(*args)
            raise AssertionError("malformed quantization input accepted")
        except CkptError:
            malformed += 1
    for packed, count, encoding in (
        (b"\x00", 1, 3),
        (b"\x00", 1, 16),
        (b"\x00", 6, BITBALL_ENCODING_BASE3),
        (b"\xff", 4, BITBALL_ENCODING_TWO_BIT),
    ):
        try:
            bitball_unpack_trits(packed, count, encoding)
            raise AssertionError("malformed packed stream accepted")
        except CkptError:
            malformed += 1
    return {"bitball_oracle_cases": cases, "malformed_cases": malformed}


def _selftest_bitball_bundle(workdir: str) -> dict:
    tensors = [
        ("tok.emb", [1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.5, -0.5]),
        ("layer.0.w_in", [0.5, -0.5, 0.5, -0.5]),
    ]
    raw = _selftest_build_checkpoint(3, tensors)
    ckpt_path = os.path.join(workdir, "bundle_source.wubu")
    with open(ckpt_path, "wb") as handle:
        handle.write(raw)
    bundle_path = os.path.join(workdir, "bundle.bitball")
    export_args = argparse.Namespace(
        checkpoint=ckpt_path, out=bundle_path, encoding="base3",
        group_size=4, threshold_ratio=0.5, weight_clip=1.0,
        scale_min=1e-6, scale_max=1e6, certificate=None,
        sign_key="selftest-key", max_tensors=32, max_elements=1024,
        max_relative_error=None, json=True,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        assert cmd_bitball_export(export_args) == 0
    verify_args = argparse.Namespace(
        bundle=bundle_path, sign_key="selftest-key", json=True
    )
    with contextlib.redirect_stdout(io.StringIO()):
        assert cmd_bitball_verify(verify_args) == 0
    import_args = argparse.Namespace(
        bundle=bundle_path, against=ckpt_path, max_relative_error=None,
        sign_key="selftest-key", out=None, json=True,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        assert cmd_bitball_import(import_args) == 0
    # Full reconstruct equivalence for the perfectly ternary tensor: exported
    # quantized values must round-trip with zero relative error.
    bundle = _read_bitball_bundle(bundle_path, "selftest-key")
    entry = bundle["layout"]["slices"][0]["entry"]
    assert entry["name"] == "tok.emb"
    _, reconstructed = bitball_dequantize_trits(
        bundle["layout"]["slices"][0]["packed"],
        bundle["layout"]["slices"][0]["scales"],
        entry["n_elems"], entry["group_size"], entry["encoding"],
    )
    relative, max_abs = bitball_relative_error(tensors[0][1], reconstructed)
    assert relative <= 1e-4 and max_abs <= 1e-4
    # Corrupting the signed manifest or payload must always fail verification.
    with open(bundle_path, "rb") as handle:
        bundle_bytes = handle.read()
    assert len(bundle_bytes) > BITBALL_HEADER_SIZE
    corruptions = 0
    for pos in (0, BITBALL_HEADER_SIZE + 2, len(bundle_bytes) - 1):
        corrupted = bytearray(bundle_bytes)
        corrupted[pos] ^= 0x01
        bad_path = os.path.join(workdir, f"bundle_bad_{pos}.bitball")
        with open(bad_path, "wb") as handle:
            handle.write(bytes(corrupted))
        bad_args = argparse.Namespace(
            bundle=bad_path, sign_key="selftest-key", json=True
        )
        failed = False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                failed = cmd_bitball_verify(bad_args) != 0
        except CkptError:
            failed = True
        assert failed, f"bundle corruption at {pos} not detected"
        corruptions += 1
    # Overlapping slice layout must be rejected even when covered == total.
    manifest = bundle["manifest"]
    overlap_payload = bytearray(bundle["payload"])
    first = manifest["tensors"][0]
    second = manifest["tensors"][1]
    if len(first["packed_sha256"]) == 64:
        overlap_manifest = json.loads(json.dumps(manifest))
        overlap_manifest["tensors"][1]["packed_offset"] = first["packed_offset"]
        overlap_manifest["tensors"][1]["packed_len"] = first["packed_len"]
        overlap_manifest["tensors"][1]["packed_sha256"] = first["packed_sha256"]
        overlap_manifest["tensors"][1]["scales_offset"] = first["scales_offset"]
        overlap_manifest["tensors"][1]["scales_len"] = first["scales_len"]
        overlap_manifest["tensors"][1]["scales_sha256"] = first["scales_sha256"]
        overlap_manifest["tensors"][1]["n_elems"] = first["n_elems"]
        overlap_manifest["tensors"][1]["group_size"] = first["group_size"]
        overlap_manifest["tensors"][1]["n_groups"] = first["n_groups"]
        try:
            bitball_bundle_layout(
                bytes(overlap_payload), overlap_manifest
            )
            raise AssertionError("overlapping bundle layout accepted")
        except CkptError as exc:
            assert exc.code in ("E_BUNDLE_MANIFEST", "E_TRAILING", "E_SCHEMA")
    assert second
    return {
        "bundle_corruptions_detected": corruptions,
        "bundle_roundtrip_relative_error": relative,
    }


def _selftest_parallel_cache_and_budget(workdir: str) -> dict:
    """Deterministic parallel verify, digest cache, and artifact-budget checks."""
    tensors = [
        ("tok.emb", _selftest_rng_values(1, 512, 0.9)),
        ("layer.0.w_in", _selftest_rng_values(2, 384, 0.7)),
        ("head.lm_w", _selftest_rng_values(3, 128, 0.4)),
    ]
    raw = _selftest_build_checkpoint(7, tensors)
    path = os.path.join(workdir, "parallel_cache.wubu")
    with open(path, "wb") as handle:
        handle.write(raw)

    serial = parse_wubu_checkpoint(path, workers=1)
    parallel = parse_wubu_checkpoint(path, workers=4)
    assert serial["healthy"] and parallel["healthy"]
    assert serial["tensors"] == parallel["tensors"]
    assert serial["tensor_manifest_sha256"] == parallel["tensor_manifest_sha256"]
    assert parallel["workers"] == 4 and parallel["cache_hits"] == 0

    cache_path = os.path.join(workdir, "digest_cache.json")
    cold = parse_wubu_checkpoint(path, workers=2, cache_path=cache_path)
    assert cold["cache_hits"] == 0 and cold["cache_misses"] == len(tensors)
    warm = parse_wubu_checkpoint(path, workers=2, cache_path=cache_path)
    assert warm["cache_hits"] == len(tensors) and warm["cache_misses"] == 0
    assert warm["tensors"] == serial["tensors"]
    # A corrupt cache file must never be fatal.
    with open(cache_path, "w", encoding="utf-8") as handle:
        handle.write("{not-json")
    recovered = parse_wubu_checkpoint(path, workers=1, cache_path=cache_path)
    assert recovered["healthy"] and recovered["cache_hits"] == 0

    # Streaming JSON byte-for-byte equals the canonical encoder output.
    payload = {"b": [1, 2, 3], "a": {"x": 0.5, "y": "z"}}
    expected = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    buffer = io.StringIO()
    stream_json(payload, buffer, max_bytes=len(expected) + 16)
    assert buffer.getvalue() == expected
    over_budget = 0
    try:
        stream_json(payload, io.StringIO(), max_bytes=8)
    except CkptError as exc:
        assert exc.code == "E_CAPACITY_LIMIT"
        over_budget += 1
    assert over_budget == 1
    out_path = os.path.join(workdir, "bounded_report.json")
    budget_args = argparse.Namespace(max_artifact_bytes=8, json_out=out_path)
    try:
        emit_json(payload, budget_args)
        raise AssertionError("oversized artifact accepted")
    except CkptError as exc:
        assert exc.code == "E_CAPACITY_LIMIT"
    assert not os.path.exists(out_path)
    ok_args = argparse.Namespace(max_artifact_bytes=4096, json_out=out_path)
    written = emit_json(payload, ok_args)
    assert written == len(expected.encode("utf-8"))

    bench_args = argparse.Namespace(
        checkpoint=path, workers="1,2", repeat=1, cache=cache_path,
        max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES, json_out=None, json=True,
    )
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        assert cmd_benchmark(bench_args) == 0
    report = json.loads(captured.getvalue())
    assert report["identical_outputs"] is True
    assert any(item["workers"] == 1 for item in report["workers"])
    assert report["cache"] and report["cache"]["warm_cache_hits"] == len(tensors)
    return {
        "parallel_workers_verified": True,
        "digest_cache_roundtrip": True,
        "artifact_budget_enforced": True,
        "benchmark_identical_outputs": True,
    }


def _selftest_overlap_and_fuzz(workdir: str) -> dict:
    train_path = os.path.join(workdir, "overlap_train.txt")
    val_path = os.path.join(workdir, "overlap_val.txt")
    shared = " ".join(f"token{index}" for index in range(400))
    with open(train_path, "w", encoding="utf-8") as handle:
        handle.write(shared)
    with open(val_path, "w", encoding="utf-8") as handle:
        handle.write(shared)
    train_set = _extract_ngram_hashes(train_path, 8, 4, 20000)
    val_set = _extract_ngram_hashes(val_path, 8, 4, 20000)
    assert train_set and train_set == val_set
    val_new_path = os.path.join(workdir, "overlap_val_new.txt")
    with open(val_new_path, "w", encoding="utf-8") as handle:
        handle.write(" ".join(f"other{index}" for index in range(400)))
    val_new = _extract_ngram_hashes(val_new_path, 8, 4, 20000)
    assert not (train_set & val_new)
    # Malformed checkpoint corpus must fail with structured codes.
    malformed = 0
    bad_docs = [
        b"",
        b"WUBUWUBU",
        b"NOTMAGIC" + b"\x00" * (HEADER_SIZE - 8),
        b"WUBUWUBU" + b"\x00" * 80,
    ]
    for index, doc in enumerate(bad_docs):
        path = os.path.join(workdir, f"malformed_{index}.wubu")
        with open(path, "wb") as handle:
            handle.write(doc)
        try:
            parse_wubu_checkpoint(path)
            raise AssertionError("malformed checkpoint accepted")
        except CkptError:
            malformed += 1
    for text in ("{", '{"a": NaN}', '{"a": Infinity}'):
        try:
            loaded = strict_json_loads(text)
            raise AssertionError(f"malformed JSON accepted: {loaded!r}")
        except CkptError:
            malformed += 1
    return {"overlap_detected": True, "malformed_checkpoint_cases": malformed}


def run_ckpt_self_test() -> int:
    assert align_up_64(0) == 0 and align_up_64(1) == 64 and align_up_64(64) == 64 and align_up_64(65) == 128
    assert is_valid_tensor_prefix("layer.0.w_in") and is_valid_tensor_prefix("mod.vision_zephyr.stem")
    assert not is_valid_tensor_prefix("bad_weight")
    assert is_canonical_tensor_order(["head.lm_w", "layer.0.w_in", "tok.emb"])
    assert not is_canonical_tensor_order(["tok.emb", "head.lm_w"])
    assert format_tensor_shape_kv("layer.0.w_in", [64, 64]) == "tensor.layer.0.w_in.shape=[64,64]"
    assert DTYPE_TAGS[0] == "f32" and DTYPE_TAGS[1] == "f16"
    # Compact machine-readable schema validation and stable summary digest.
    schema_payload = {
        "schema": "wubu.checkpoint.overlap",
        "train": "a", "val": "b", "passed": True,
    }
    attach_summary_digest(schema_payload)
    assert verify_summary_digest(schema_payload)
    validate_structured_output(schema_payload, "wubu.checkpoint.overlap")
    digest_once = schema_payload["summary_digest"]
    attach_summary_digest(schema_payload)
    assert schema_payload["summary_digest"] == digest_once
    schema_payload["passed"] = False
    assert not verify_summary_digest(schema_payload)
    try:
        validate_structured_output(
            {"schema": "wubu.checkpoint.inspect"}, "wubu.checkpoint.inspect"
        )
        raise AssertionError("incomplete schema accepted")
    except CkptError as exc:
        assert exc.code == "E_SCHEMA"
    # BitBall threshold config fingerprint and zero-density encode selection.
    fp = bitball_config_fingerprint(
        BITBALL_ENCODING_BASE3, 4, 0.7, 1.0, 1e-6, 1e6, 0.5
    )
    assert fp == bitball_config_fingerprint(
        BITBALL_ENCODING_BASE3, 4, 0.7, 1.0, 1e-6, 1e6, 0.5
    )
    assert bitball_select_encoding(
        [0.0, 0.0, 1.0], "auto", 0.5
    ) == BITBALL_ENCODING_BASE3
    assert bitball_select_encoding(
        [1.0, 2.0, 3.0], "auto", 0.5
    ) == BITBALL_ENCODING_TWO_BIT
    boundary_cases = bitball_boundary_self_check()
    with tempfile.TemporaryDirectory(prefix="wubu_ckpt_selftest_") as workdir:
        checkpoint_stats = _selftest_checkpoint_oracles(workdir)
        bitball_stats = _selftest_bitball_oracles()
        bundle_stats = _selftest_bitball_bundle(workdir)
        overlap_stats = _selftest_overlap_and_fuzz(workdir)
        parallel_stats = _selftest_parallel_cache_and_budget(workdir)
    summary = {
        "self_test": "PASS",
        "wave6c_ckpt_modularity": True,
        "bitball_boundary_cases": boundary_cases,
    }
    summary.update(checkpoint_stats)
    summary.update(bitball_stats)
    summary.update(bundle_stats)
    summary.update(overlap_stats)
    summary.update(parallel_stats)
    print(json.dumps(summary, sort_keys=True))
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
    p_ins.add_argument("--workers", type=int, default=1, help="Parallel tensor-hash workers")
    p_ins.add_argument("--cache", default=None, help="Per-tensor SHA-256 cache path")
    p_ins.add_argument("--max-artifact-bytes", type=int, default=DEFAULT_MAX_ARTIFACT_BYTES)
    p_ins.add_argument("--json-out", default=None, help="Write bounded JSON report to a file")
    p_ins.add_argument("--json", action="store_true")
    p_ins.add_argument("--jsonl", action="store_true", help="Emit one compact JSON line")
    p_ins.add_argument("--compact", action="store_true", help="Emit minimal schema-valid summary")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Verify checksum, payload guards, and zero NaN/Inf tensors")
    p_ver.add_argument("checkpoint")
    p_ver.add_argument("--json", action="store_true")
    p_ver.add_argument("--jsonl", action="store_true", help="Emit one compact JSON line")
    p_ver.add_argument("--compact", action="store_true", help="Emit minimal schema-valid summary")
    p_ver.add_argument("--workers", type=int, default=1, help="Parallel tensor-hash workers")
    p_ver.add_argument("--cache", default=None, help="Per-tensor SHA-256 cache path")
    p_ver.add_argument("--max-artifact-bytes", type=int, default=DEFAULT_MAX_ARTIFACT_BYTES)
    p_ver.add_argument("--json-out", default=None, help="Write bounded JSON report to a file")
    p_ver.add_argument("--certificate", default=None, help="Write a canonical signed JSON certificate")
    p_ver.add_argument("--verify-certificate", default=None, help="Verify an existing certificate")
    p_ver.add_argument("--sign-key", default=None, help="HMAC key used to sign/verify certificates")
    p_ver.set_defaults(func=cmd_verify)

    p_bench = sub.add_parser(
        "benchmark", help="Measure verify wall-clock scaling across worker counts"
    )
    p_bench.add_argument("checkpoint")
    p_bench.add_argument("--workers", default="1,2,4",
                         help="Comma-separated worker counts, e.g. 1,2,4")
    p_bench.add_argument("--repeat", type=int, default=3)
    p_bench.add_argument("--cache", default=None, help="Exercise cached mode after the cold curve")
    p_bench.add_argument("--max-artifact-bytes", type=int, default=DEFAULT_MAX_ARTIFACT_BYTES)
    p_bench.add_argument("--json-out", default=None)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=cmd_benchmark)

    p_dif = sub.add_parser("diff", help="Diff KV metadata and tensor L2 deltas across two checkpoints")
    p_dif.add_argument("ckpt_a")
    p_dif.add_argument("ckpt_b")
    p_dif.add_argument("--json", action="store_true")
    p_dif.set_defaults(func=cmd_diff)

    p_man = sub.add_parser("manifest", help="Write or verify atomic SHA-256 checkpoint manifest")
    p_man.add_argument("checkpoint")
    p_man.add_argument("--write", default=None)
    p_man.add_argument("--verify", default=None)
    p_man.add_argument("--workers", type=int, default=1, help="Parallel tensor-hash workers")
    p_man.add_argument("--cache", default=None, help="Per-tensor SHA-256 cache path")
    p_man.add_argument("--max-artifact-bytes", type=int, default=DEFAULT_MAX_ARTIFACT_BYTES)
    p_man.add_argument("--sign-key", default=None, help="HMAC key used to sign/verify manifests")
    p_man.add_argument("--json", action="store_true")
    p_man.set_defaults(func=cmd_manifest)

    p_ov = sub.add_parser("overlap", help="Detect train/val data overlap via n-gram hash intersection")
    p_ov.add_argument("--train", required=True)
    p_ov.add_argument("--val", required=True)
    p_ov.add_argument("--ngram", type=int, default=32)
    p_ov.add_argument("--stride", type=int, default=8)
    p_ov.add_argument("--max-hashes", type=int, default=200000)
    p_ov.add_argument("--max-overlap-ratio", type=float, default=0.05)
    p_ov.add_argument("--json", action="store_true")
    p_ov.add_argument("--jsonl", action="store_true", help="Emit one compact JSON line")
    p_ov.add_argument("--compact", action="store_true", help="Emit minimal schema-valid summary")
    p_ov.set_defaults(func=cmd_overlap)

    p_pr = sub.add_parser("prune", help="W2500-1774: Keep newest K checkpoints by step and prune older ones")
    p_pr.add_argument("--dir", required=True)
    p_pr.add_argument("--keep", type=int, default=3)
    p_pr.add_argument("--glob", default="*.wubu")
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.add_argument("--json", action="store_true")
    p_pr.set_defaults(func=cmd_prune)

    p_be = sub.add_parser("bitball-export", help="Export a quantized BitBall edge bundle with signed manifest")
    p_be.add_argument("checkpoint")
    p_be.add_argument("--out", required=True)
    p_be.add_argument("--encoding", default="base3")
    p_be.add_argument("--group-size", type=int, default=0,
                      help="Group width (0 = one group spanning the tensor)")
    p_be.add_argument("--threshold-ratio", type=float, default=0.7)
    p_be.add_argument("--weight-clip", type=float, default=0.0,
                      help="Shadow clip bound (0 = derive from tensor absmax)")
    p_be.add_argument("--scale-min", type=float, default=1e-6)
    p_be.add_argument("--scale-max", type=float, default=1e6)
    p_be.add_argument("--certificate", default=None)
    p_be.add_argument("--sign-key", default=None)
    p_be.add_argument("--max-tensors", type=int, default=DEFAULT_MAX_TENSORS)
    p_be.add_argument("--max-elements", type=int, default=DEFAULT_MAX_ELEMENTS)
    p_be.add_argument("--max-relative-error", type=float, default=None)
    p_be.add_argument("--zero-density-threshold", type=float, default=0.5,
                      help="Zero-density threshold for --encoding auto")
    p_be.add_argument("--json", action="store_true")
    p_be.add_argument("--jsonl", action="store_true", help="Emit one compact JSON line")
    p_be.set_defaults(func=cmd_bitball_export)

    p_bi = sub.add_parser("bitball-import", help="Import a BitBall bundle and verify roundtrip equivalence")
    p_bi.add_argument("bundle")
    p_bi.add_argument("--out", default=None, help="Optional JSON roundtrip report path")
    p_bi.add_argument("--against", default=None, help="Reference checkpoint for equivalence checks")
    p_bi.add_argument("--max-relative-error", type=float, default=None)
    p_bi.add_argument("--sign-key", default=None)
    p_bi.add_argument("--json", action="store_true")
    p_bi.add_argument("--jsonl", action="store_true", help="Emit one compact JSON line")
    p_bi.set_defaults(func=cmd_bitball_import)

    p_bv = sub.add_parser("bitball-verify", help="Verify BitBall bundle signature, hashes and manifest")
    p_bv.add_argument("bundle")
    p_bv.add_argument("--sign-key", default=None)
    p_bv.add_argument("--json", action="store_true")
    p_bv.add_argument("--jsonl", action="store_true", help="Emit one compact JSON line")
    p_bv.set_defaults(func=cmd_bitball_verify)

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
    except CkptError as exc:
        if getattr(args, "json", False):
            print(canonical_json(error_payload(exc.code, exc.message)))
        else:
            sys.stderr.write(f"[ckpt_tool] {exc.code}: {exc.message}\n")
        return exit_code_for(exc.code)
    except OSError as exc:
        if getattr(args, "json", False):
            print(canonical_json(error_payload("E_IO", str(exc))))
        else:
            sys.stderr.write(f"[ckpt_tool] E_IO: {exc}\n")
        return RC_IO
    except (ValueError, json.JSONDecodeError) as exc:
        if getattr(args, "json", False):
            print(canonical_json(error_payload("E_SCHEMA", str(exc))))
        else:
            sys.stderr.write(f"[ckpt_tool] error: {exc}\n")
        return RC_SCHEMA


if __name__ == "__main__":
    sys.exit(main())
