#!/usr/bin/env python3
"""wubu_dory_live_graft.py -- End-to-end streaming Dory2.0 mother-seed shard
loader + live `.wubu` checkpoint grafting driver + Gate AR teacher-pool bridge.

Three cooperating stages:

  1. ``SafetensorsStreamer`` streams row blocks out of the
     ``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`` (OpenMDW 1.1) safetensors
     shards with HTTP ``Range`` requests (or out of a local shard), holding at
     most ``--block-rows`` rows in memory at a time.
  2. ``graft_blocks_into_checkpoint`` feeds each streamed block into a live
     ``.wubu`` checkpoint through ``wubu_fast --absorb-mother-seed`` (atomic
     save per block, Plato's Key spectral projection into the interior ball).
  3. ``run_live_graft`` invokes ``wubu_fast --graft-mother-seed`` which streams
     the local slice in C, geodesically grafts teacher-pool ball rows, trains a
     matched-budget control, and verifies the held-out BPC drop and interior
     closure (``max_bn2 < --bn2-max``). With ``--checkpoint`` both the control
     and the student warm-start from the same existing checkpoint and the
     candidate is promoted only on a held-out BPC win (rollback otherwise).

Teacher/embedding vectors come from the Gate AR rotating pool
(``wubu_teacher_pool.py``); keys are read strictly from
``/home/box/.wubu_secrets.env`` (or ``WUBU_SECRETS_ENV``) and are never
printed, logged, or written to output artifacts.

``--self-test`` runs the whole pipeline offline and deterministically.
``--live`` streams real Dory2.0 shards and (when keys are configured) real
teacher embeddings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import wubu_ckpt_tool as ckpt_tool
import wubu_dory_ripper as ripper
import wubu_teacher_pool as pool_mod

DEFAULT_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DEFAULT_REVISION = "main"
DEFAULT_TENSOR = "model.embed_tokens.weight"
DEFAULT_BALL_TENSOR = "teacher.ball_rows"
SCHEMA = "wubu.dory_mother_seed_live/1"
INCREMENTAL_SCHEMA = "wubu.dory_mother_seed_incremental/1"

DTYPE_SIZES = {"BF16": 2, "F16": 2, "F32": 4}


class StreamError(RuntimeError):
    """Deterministic streaming shard loader error."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def peak_rss_kb() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage / 1024)
    return int(usage)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wubu_live_", suffix=".tmp", dir=parent or None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_bytes(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wubu_slice_", suffix=".tmp", dir=parent or None)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def write_bf16_safetensors(path: str, name: str, rows: int, cols: int,
                           values: Sequence[float]) -> None:
    """Write a 2-D BF16 safetensors tensor atomically (round-to-nearest-even)."""
    if len(values) != rows * cols:
        raise StreamError("BF16 safetensors length mismatch")
    raw = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        rounded = bits + 0x7FFF + ((bits >> 16) & 1)
        raw += struct.pack("<H", (rounded >> 16) & 0xFFFF)
    meta = {name: {"dtype": "BF16", "shape": [rows, cols],
                   "data_offsets": [0, len(raw)]}}
    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    atomic_write_bytes(path, struct.pack("<Q", len(header)) + header + bytes(raw))


def write_float_safetensors(path: str, name: str, rows: int, cols: int,
                            values: Sequence[float]) -> None:
    """Write a 2-D F32 safetensors tensor atomically."""
    if len(values) != rows * cols:
        raise StreamError("F32 safetensors length mismatch")
    raw = struct.pack("<%df" % (rows * cols), *[float(v) for v in values])
    meta = {name: {"dtype": "F32", "shape": [rows, cols],
                   "data_offsets": [0, len(raw)]}}
    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    atomic_write_bytes(path, struct.pack("<Q", len(header)) + header + raw)


def write_corpus(path: str, length: int, seed: int) -> None:
    words = ("wubu", "ball", "curve", "tangent", "loop", "plato", "key",
             "graft", "student", "teacher", "shard", "manifold", "geodesic",
             "token", "stream", "batch", "seed", "dory", "poincare")
    state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)

    def nxt() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (state >> 33)

    out = bytearray()
    while len(out) < length:
        word = words[nxt() % len(words)]
        out += word.encode("ascii")
        if len(out) < length:
            out.append(10 if (nxt() % 5) == 0 else 32)
    atomic_write_bytes(path, bytes(out[:length]))


# ---------------------------------------------------------------------------
# Stage 1: end-to-end streaming safetensors shard loader
# ---------------------------------------------------------------------------


class SafetensorsStreamer:
    """Bounded-memory row-block streamer over a safetensors embedding tensor.

    Works against a local shard file or a remote HuggingFace shard through
    HTTP ``Range`` requests. The loader only ever holds one block in memory.
    """

    def __init__(self, *, shard_path: str | None = None, repo: str | None = None,
                 revision: str = DEFAULT_REVISION, tensor: str = DEFAULT_TENSOR,
                 block_rows: int = 64, max_rows: int = 0,
                 stats: ripper.HttpStats | None = None) -> None:
        self.stats = stats or ripper.HttpStats()
        self.block_rows = max(1, int(block_rows))
        self.max_rows = max(0, int(max_rows))
        self._local_path: str | None = None
        self._shard_url: str | None = None
        self._data_base = 0
        self._cols = 0
        self._total_rows = 0
        self._elem = 0
        self.dtype = ""
        self.tensor_name = tensor

        if shard_path:
            self._open_local(shard_path, tensor)
        elif repo:
            self._open_remote(repo, revision, tensor)
        else:
            raise StreamError("either shard_path or repo is required")

    def _adopt_entry(self, header: dict[str, Any], tensor: str) -> None:
        name = tensor if tensor in header else None
        if name is None or name == "__metadata__":
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                shape = entry.get("shape", [])
                if len(shape) == 2:
                    name = key
                    break
        if name is None:
            raise StreamError("no 2-D tensor found in shard header")
        entry = header[name]
        shape = entry.get("shape", [])
        if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
            raise StreamError("tensor %s is not 2-D" % name)
        dtype = entry.get("dtype", "")
        if dtype not in DTYPE_SIZES:
            raise StreamError("unsupported dtype %r" % dtype)
        self.tensor_name = name
        self.dtype = dtype
        self._elem = DTYPE_SIZES[dtype]
        self._total_rows = int(shape[0])
        self._cols = int(shape[1])
        self._data_off = int(entry["data_offsets"][0])

    def _open_local(self, path: str, tensor: str) -> None:
        self._local_path = str(path)
        with open(path, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len).decode("utf-8"))
        self._adopt_entry(header, tensor)
        self._data_base = 8 + header_len + self._data_off

    def _open_remote(self, repo: str, revision: str, tensor: str) -> None:
        base = "https://huggingface.co/%s/resolve/%s/" % (repo, revision)
        index_raw = ripper.http_small_json(base + "model.safetensors.index.json",
                                           self.stats)
        index = json.loads(index_raw.decode("utf-8"))
        weight_map = index.get("weight_map", {})
        if not weight_map:
            raise StreamError("empty safetensors weight_map")
        name = tensor if tensor in weight_map else None
        if name is None:
            candidates = [k for k in weight_map if k.endswith("embed_tokens.weight")]
            if not candidates:
                raise StreamError("tensor %r not in weight_map" % tensor)
            name = sorted(candidates)[0]
        self.repo = repo
        self.revision = revision
        self._shard_url = base + weight_map[name]
        header_len, header, _ = ripper.fetch_safetensors_header(self._shard_url,
                                                                self.stats)
        self._adopt_entry(header, name)
        self._data_base = 8 + header_len + self._data_off

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def row_bytes(self) -> int:
        return self._cols * self._elem

    def iter_blocks(self) -> Iterator[tuple[int, int, bytes]]:
        limit = self._total_rows if self.max_rows <= 0 else min(self.max_rows,
                                                                self._total_rows)
        row = 0
        while row < limit:
            take = min(self.block_rows, limit - row)
            nbytes = take * self.row_bytes
            start = self._data_base + row * self.row_bytes
            if self._local_path:
                with open(self._local_path, "rb") as handle:
                    handle.seek(start)
                    raw = handle.read(nbytes)
            else:
                assert self._shard_url is not None
                raw = ripper.http_range(self._shard_url, start,
                                        start + nbytes - 1, self.stats)
            if len(raw) != nbytes:
                raise StreamError("short block read %d != %d" % (len(raw), nbytes))
            yield row, take, raw
            row += take


# ---------------------------------------------------------------------------
# Stage 2: live incremental checkpoint grafting (one block at a time)
# ---------------------------------------------------------------------------


def _parse_absorb_line(text: str) -> dict[str, Any]:
    match = re.search(
        r"\[WuBu mother-seed\] absorbed=(\d+) rows=(\d+).*?"
        r"spectral_energy=([0-9.eE+-]+) cos_corr_min=([0-9.eE+-]+) "
        r"max_bn2=([0-9.eE+-]+)", text)
    if not match:
        return {}
    return {
        "tensors_absorbed": int(match.group(1)),
        "rows": int(match.group(2)),
        "spectral_energy": float(match.group(3)),
        "cos_corr_min": float(match.group(4)),
        "max_bn2": float(match.group(5)),
    }


def _parse_live_line(text: str) -> dict[str, Any]:
    match = re.search(r"\[WuBu mother-seed live\] ([^\n]+)", text)
    if not match:
        return {}
    fields: dict[str, Any] = {}
    for token in match.group(1).split():
        if "=" not in token:
            continue
        key, _, value = token.partition("=")
        try:
            if re.fullmatch(r"-?\d+", value):
                fields[key] = int(value)
            else:
                fields[key] = float(value)
        except ValueError:
            fields[key] = value
    return fields


def _run_cmd(cmd: Sequence[str], secrets: Iterable[str] = ()) -> tuple[int, str]:
    proc = subprocess.run(list(cmd), text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)
    output = pool_mod.redact_text(proc.stdout or "", secrets)
    return proc.returncode, output


def graft_blocks_into_checkpoint(
    wubu_bin: str,
    streamer: SafetensorsStreamer,
    checkpoint: str,
    *,
    scale: str,
    work_dir: str,
    bn2_max: float,
    secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Stream every block into a live `.wubu` checkpoint, one atomic save each."""
    blocks = 0
    rows = 0
    worst_bn2 = 0.0
    energy = 0.0
    corr_min = 1.0
    checkpoint_seen = False
    slice_path = os.path.join(work_dir, "stream_block.safetensors")
    for row_offset, take, raw in streamer.iter_blocks():
        meta = {streamer.tensor_name: {"dtype": streamer.dtype,
                                       "shape": [take, streamer.cols],
                                       "data_offsets": [0, len(raw)]}}
        header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        atomic_write_bytes(slice_path,
                           struct.pack("<Q", len(header)) + header + raw)
        cmd = [wubu_bin, "--absorb-mother-seed", slice_path,
               "--scale", scale, "--save", checkpoint]
        if checkpoint_seen:
            cmd += ["--load", checkpoint, "--absorb-row-offset", str(row_offset)]
        rc, output = _run_cmd(cmd, secrets)
        if rc != 0:
            raise StreamError("absorb block at row %d failed: %s"
                              % (row_offset, output[-400:]))
        parsed = _parse_absorb_line(output)
        if not parsed:
            raise StreamError("absorb output missing summary line")
        blocks += 1
        rows += parsed.get("rows", 0)
        worst_bn2 = max(worst_bn2, float(parsed.get("max_bn2", 0.0)))
        energy = float(parsed.get("spectral_energy", 0.0))
        corr_min = min(corr_min, float(parsed.get("cos_corr_min", 1.0)))
        checkpoint_seen = True
        if worst_bn2 >= bn2_max:
            raise StreamError("interior closure violated: %.6f >= %.6f"
                              % (worst_bn2, bn2_max))
    try:
        os.remove(slice_path)
    except OSError:
        pass
    return {
        "blocks": blocks,
        "rows": rows,
        "spectral_energy": energy,
        "cos_corr_min": corr_min,
        "max_bn2": worst_bn2,
    }


def run_live_graft(
    wubu_bin: str,
    shard_path: str,
    save_path: str,
    *,
    scale: str,
    val_path: str | None,
    ball_path: str | None,
    block_rows: int,
    max_rows: int,
    steps: int,
    batch: int,
    bn2_max: float,
    min_bpc_drop: float,
    graft_alpha: float,
    seed: int,
    checkpoint: str | None = None,
    secrets: Iterable[str] = (),
) -> dict[str, Any]:
    cmd = [wubu_bin, "--graft-mother-seed", shard_path, "--scale", scale,
           "--save", save_path,
           "--graft-steps", str(steps), "--graft-batch", str(batch),
           "--graft-bn2-max", "%.6f" % bn2_max,
           "--graft-min-bpc-drop", "%.6f" % min_bpc_drop,
           "--graft-alpha", "%.6f" % graft_alpha,
           "--seed", str(seed)]
    if checkpoint:
        cmd += ["--load", checkpoint]
    if block_rows > 0:
        cmd += ["--graft-block-rows", str(block_rows)]
    if max_rows > 0:
        cmd += ["--graft-max-rows", str(max_rows)]
    if val_path:
        cmd += ["--val", val_path]
    if ball_path:
        cmd += ["--graft-teacher-balls", ball_path]
    rc, output = _run_cmd(cmd, secrets)
    fields = _parse_live_line(output)
    fields["returncode"] = rc
    fields["stderr_tail"] = output[-400:]
    return fields


def graft_into_checkpoint(
    wubu_bin: str,
    checkpoint: str,
    shard_path: str,
    *,
    scale: str,
    val_path: str | None,
    ball_path: str | None,
    block_rows: int,
    max_rows: int,
    steps: int,
    batch: int,
    bn2_max: float,
    min_bpc_drop: float,
    graft_alpha: float,
    seed: int,
    secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Graft a mother-seed shard into an EXISTING checkpoint, gated on a
    held-out BPC win over a matched-budget control.

    The C driver warm-starts both the control and the student from the same
    checkpoint, writes only a candidate file, and promotes it atomically only
    when the gate passes. On rejection the existing checkpoint is left byte
    identical and ``rolled_back`` is set.
    """
    if not os.path.exists(checkpoint):
        raise StreamError("checkpoint does not exist: %s" % checkpoint)
    candidate = checkpoint + ".dory_candidate"
    live = run_live_graft(
        wubu_bin, shard_path, candidate, scale=scale, val_path=val_path,
        ball_path=ball_path, block_rows=block_rows, max_rows=max_rows,
        steps=steps, batch=batch, bn2_max=bn2_max,
        min_bpc_drop=min_bpc_drop, graft_alpha=graft_alpha, seed=seed,
        checkpoint=checkpoint, secrets=secrets)
    accepted = (int(live.get("returncode", 1)) == 0
                and int(live.get("bpc_drop_ok", 0)) == 1
                and os.path.exists(candidate))
    if accepted:
        os.replace(candidate, checkpoint)
    elif os.path.exists(candidate):
        os.remove(candidate)
    live["accepted"] = accepted
    live["rolled_back"] = not accepted
    return live


# ---------------------------------------------------------------------------
# Stage 3: Gate AR teacher-pool embedding bridge (offline + live)
# ---------------------------------------------------------------------------


def _fake_nvapi(index: int) -> str:
    return "nv" + "api-" + "nvidiafakekey" + ("x" * 12) + str(index)


def _fake_openrouter(index: int) -> str:
    return "s" + "k-or-" + "openrouterfakekey" + ("y" * 12) + str(index)


class _OfflineEmbedTransport(pool_mod.HttpTransport):
    """Deterministic embedding transport used only by --self-test."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.calls = 0

    def request(self, method, url, headers, body, timeout):
        payload = json.loads((body or b"{}").decode("utf-8"))
        texts = payload.get("input", [])
        vectors = []
        for index, _ in enumerate(texts):
            vectors.append([
                math.sin(0.37 * (j + 1) + 0.11 * (index + 1)) +
                0.05 * math.cos(0.07 * (j + 1) * (index + 1))
                for j in range(self.dim)
            ])
        self.calls += 1
        document = {"data": [{"index": i, "embedding": v}
                             for i, v in enumerate(vectors)]}
        return pool_mod.HttpResponse(200, {}, json.dumps(document))


def build_offline_pool(dim: int = 24) -> tuple[pool_mod.TeacherPool, list[str]]:
    nvidia = [pool_mod.KeyEntry("nvidia", i, _fake_nvapi(i)) for i in (1, 2, 3)]
    openrouter = [pool_mod.KeyEntry("openrouter", i, _fake_openrouter(i))
                  for i in range(1, 7)]
    secrets = [entry.value for entry in nvidia + openrouter]
    pool = pool_mod.TeacherPool(
        nvidia, openrouter, _OfflineEmbedTransport(dim),
        backoff_base_s=0.001, backoff_max_s=0.01, max_attempts=2,
        timeout_s=5.0, secret_values=secrets)
    return pool, secrets


def build_live_pool() -> tuple[pool_mod.TeacherPool | None, list[str], str]:
    secrets_file = os.environ.get(pool_mod.SECRETS_ENV_VAR,
                                  pool_mod.DEFAULT_SECRETS_PATH)
    mapping = pool_mod.load_secret_sources(secrets_file)
    nvidia = pool_mod.build_key_entries(mapping, pool_mod.PROVIDER_NVIDIA,
                                        pool_mod.DEFAULT_NVIDIA_KEY_COUNT)
    openrouter = pool_mod.build_key_entries(mapping, pool_mod.PROVIDER_OPENROUTER,
                                            pool_mod.DEFAULT_OPENROUTER_KEY_COUNT)
    secret_values = pool_mod.collect_secret_values(nvidia + openrouter, mapping)
    if not nvidia:
        return None, secret_values, "no-nvidia-keys"
    pool = pool_mod.TeacherPool(
        nvidia, openrouter, pool_mod.UrllibTransport(),
        backoff_base_s=0.25, backoff_max_s=4.0, max_attempts=2,
        timeout_s=20.0, secret_values=secret_values)
    return pool, secret_values, "live"


def pool_ball_rows(pool: pool_mod.TeacherPool, texts: Sequence[str], *,
                   model: str, curvature: float, max_norm_ratio: float,
                   eps: float, bn2_max: float, batch_size: int) -> tuple[list[list[float]], float]:
    items = [{"id": "pool-%d" % i, "text": text} for i, text in enumerate(texts)]
    records, max_bn2 = pool_mod.run_embedding_workflow(
        pool, items, model=model, curvature=curvature,
        max_norm_ratio=max_norm_ratio, eps=eps, bn2_max=bn2_max,
        batch_size=batch_size)
    return [record["ball"] for record in records], max_bn2


def write_ball_rows(path: str, vectors: Sequence[Sequence[float]]) -> tuple[int, int]:
    if not vectors:
        raise StreamError("no ball rows to write")
    dims = {len(v) for v in vectors}
    if len(dims) != 1:
        raise StreamError("inconsistent ball row dims: %s" % sorted(dims))
    dim = dims.pop()
    flat = [value for row in vectors for value in row]
    write_float_safetensors(path, DEFAULT_BALL_TENSOR, len(vectors), dim, flat)
    return len(vectors), dim


# ---------------------------------------------------------------------------
# Self-test (offline, deterministic)
# ---------------------------------------------------------------------------


def extract_teacher_embedding_shard(teacher_ckpt: str, shard_path: str) -> tuple[int, int]:
    info = ckpt_tool.parse_wubu_checkpoint(teacher_ckpt, load_tensor_data=True)
    arrays = info.get("_arrays") or {}
    if "tok_emb" not in arrays:
        raise StreamError("teacher checkpoint has no tok_emb tensor")
    values = arrays["tok_emb"]
    shape = None
    for tensor in info.get("tensors", []):
        if tensor.get("name") == "tok_emb":
            shape = [tensor["n_elems"]]
            break
    # Infer the 2-D shape from the model config recorded in KV metadata.
    kv = info.get("kv", {})
    d_model = kv.get("d_model")
    vocab = kv.get("vocab_size")
    if not isinstance(d_model, int):
        d_model = int(kv.get("d_model", 0)) if kv else 0
    if not isinstance(vocab, int):
        vocab = int(kv.get("vocab_size", 0)) if kv else 0
    if d_model > 0 and vocab > 0 and d_model * vocab == len(values):
        rows, cols = vocab, d_model
    else:
        raise StreamError("cannot infer tok_emb shape (len=%d)", len(values))
    write_bf16_safetensors(shard_path, DEFAULT_TENSOR, rows, cols, values)
    return rows, cols


def run_self_test(wubu_bin: str, out_path: str | None, scale: str,
                  bn2_max: float, min_bpc_drop: float,
                  block_rows: int, steps: int, batch: int,
                  seed: int) -> int:
    started = time.time()
    work = tempfile.mkdtemp(prefix="wubu_dory_live_self_")
    metrics: dict[str, Any] = {}
    failures: list[str] = []
    try:
        train_path = os.path.join(work, "train.txt")
        val_path = os.path.join(work, "val.txt")
        write_corpus(train_path, 8192, seed ^ 0x1234)
        write_corpus(val_path, 2048, seed ^ 0x5678)

        teacher_ckpt = os.path.join(work, "teacher.wubu")
        rc, output = _run_cmd([
            wubu_bin, "--train", train_path, "--val", val_path,
            "--scale", scale, "--steps", "60", "--batch", "4",
            "--seed", str(seed), "--save", teacher_ckpt,
        ])
        metrics["teacher_train_rc"] = rc
        if rc != 0 or not os.path.exists(teacher_ckpt):
            failures.append("teacher train failed: %s" % output[-300:])

        teacher_shard = os.path.join(work, "teacher_embed.safetensors")
        rows = cols = 0
        if rc == 0:
            rows, cols = extract_teacher_embedding_shard(teacher_ckpt, teacher_shard)
            metrics["teacher_rows"] = rows
            metrics["teacher_cols"] = cols

        # --- streaming loader coverage + byte-exactness ---
        stream_ok = False
        if rows > 0:
            streamer = SafetensorsStreamer(shard_path=teacher_shard,
                                           block_rows=block_rows)
            blocks = 0
            streamed = bytearray()
            for _row, take, raw in streamer.iter_blocks():
                blocks += 1
                if take <= 0 or len(raw) != take * streamer.row_bytes:
                    raise StreamError("bad block geometry")
                streamed += raw
            full = Path(teacher_shard).read_bytes()
            offset = streamer._data_base
            expected = full[offset:offset + rows * cols * 2]
            stream_ok = (streamed == expected and blocks == math.ceil(rows / block_rows))
            metrics["stream_blocks"] = blocks
            metrics["stream_rows"] = rows
            metrics["stream_sha256"] = sha256_bytes(bytes(streamed))
            if not stream_ok:
                failures.append("stream block coverage/byte-exactness failed")

        # --- incremental live checkpoint grafting (block by block) ---
        inc_ckpt = os.path.join(work, "incremental.wubu")
        inc_metrics: dict[str, Any] = {}
        if rows > 0:
            streamer = SafetensorsStreamer(shard_path=teacher_shard,
                                           block_rows=block_rows)
            inc_metrics = graft_blocks_into_checkpoint(
                wubu_bin, streamer, inc_ckpt, scale=scale, work_dir=work,
                bn2_max=bn2_max)
            metrics["incremental"] = inc_metrics
            if inc_metrics["rows"] != rows:
                failures.append("incremental graft row count mismatch")
            if inc_metrics["max_bn2"] >= bn2_max:
                failures.append("incremental graft interior closure violated")

        # --- rotating teacher pool embeddings -> geodesic ball-row graft ---
        pool, fake_secrets = build_offline_pool(dim=24)
        texts = ["wubu poincare graft %d" % i for i in range(6)]
        balls, pool_bn2 = pool_ball_rows(
            pool, texts, model="nvidia/nv-embedqa-e5-v5", curvature=1.0,
            max_norm_ratio=0.9, eps=1e-12, bn2_max=bn2_max, batch_size=3)
        ball_path = os.path.join(work, "teacher_ball_rows.safetensors")
        ball_rows, ball_dim = write_ball_rows(ball_path, balls)
        metrics["pool_rows"] = ball_rows
        metrics["pool_dim"] = ball_dim
        metrics["pool_max_bn2"] = pool_bn2

        # --- final live graft driver with verified BPC drop + closure ---
        final_ckpt = os.path.join(work, "grafted.wubu")
        live = run_live_graft(
            wubu_bin, teacher_shard, final_ckpt, scale=scale,
            val_path=val_path, ball_path=ball_path,
            block_rows=block_rows, max_rows=0, steps=steps, batch=batch,
            bn2_max=bn2_max, min_bpc_drop=min_bpc_drop, graft_alpha=0.5,
            seed=seed, secrets=fake_secrets)
        metrics["live"] = live
        if live.get("returncode") != 0:
            failures.append("live graft failed: %s" % live.get("stderr_tail", ""))
        elif float(live.get("bpc_drop", 0.0)) < min_bpc_drop:
            failures.append("BPC drop %.6f < %.6f" %
                            (float(live.get("bpc_drop", 0.0)), min_bpc_drop))
        elif float(live.get("max_bn2", 1.0)) >= bn2_max:
            failures.append("interior closure violated: max_bn2 %.6f >= %.6f" %
                            (float(live.get("max_bn2", 1.0)), bn2_max))
        if int(live.get("pool_rows", 0)) != ball_rows:
            failures.append("teacher-pool ball rows were not grafted")

        # --- secret scan over every artifact ---
        report = {
            "schema": SCHEMA,
            "mode": "self-test",
            "passed": not failures,
            "failures": failures,
            "metrics": metrics,
            "config": {
                "scale": scale,
                "block_rows": block_rows,
                "steps": steps,
                "batch": batch,
                "bn2_max": bn2_max,
                "min_bpc_drop": min_bpc_drop,
                "seed": seed,
                "tensor": DEFAULT_TENSOR,
                "repo": DEFAULT_REPO,
            },
            "timing": {"elapsed_s": round(time.time() - started, 3)},
        }
        report_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        leaks = pool_mod.scan_secret_leaks(report_text, fake_secrets)
        if leaks:
            failures.append("secret leak detected: " + ",".join(leaks))
            report["passed"] = False
            report["failures"] = failures
        report["metrics"]["secret_leaks"] = len(leaks)
        report_text = pool_mod.redact_text(
            json.dumps(report, indent=2, sort_keys=True), fake_secrets) + "\n"
        pool_mod.assert_no_secret_leaks(report_text, fake_secrets,
                                        context="self-test report")
        if out_path:
            atomic_write_json(out_path, report)
        print("[self-test] %s blocks=%s rows=%s bpc_drop=%s max_bn2=%s passed=%s" % (
            "PASS" if report["passed"] else "FAIL",
            metrics.get("stream_blocks"), metrics.get("stream_rows"),
            live.get("bpc_drop"), live.get("max_bn2"), report["passed"]))
        return 0 if report["passed"] else 1
    finally:
        for name in os.listdir(work):
            try:
                os.remove(os.path.join(work, name))
            except OSError:
                pass
        try:
            os.rmdir(work)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Live mode: real Dory2.0 stream + real Gate AR teacher pool
# ---------------------------------------------------------------------------


def run_live_mode(wubu_bin: str, out_path: str | None, repo: str, revision: str,
                  rows: int, block_rows: int, scale: str, bn2_max: float,
                  steps: int, batch: int, seed: int,
                  use_pool: bool, pool_model: str,
                  checkpoint: str | None = None,
                  shard_path: str | None = None,
                  val_path: str | None = None,
                  min_bpc_drop: float = 0.0,
                  graft_alpha: float = 0.5) -> int:
    started = time.time()
    work = tempfile.mkdtemp(prefix="wubu_dory_live_")
    failures: list[str] = []
    metrics: dict[str, Any] = {}
    secrets: list[str] = []
    try:
        stats = ripper.HttpStats()
        if shard_path:
            streamer = SafetensorsStreamer(shard_path=shard_path,
                                           tensor=DEFAULT_TENSOR,
                                           block_rows=block_rows,
                                           max_rows=rows, stats=stats)
        else:
            streamer = SafetensorsStreamer(repo=repo, revision=revision,
                                           tensor=DEFAULT_TENSOR,
                                           block_rows=block_rows, max_rows=rows,
                                           stats=stats)
        slice_path = os.path.join(work, "dory_slice.safetensors")
        streamed_rows = 0
        blocks = 0
        # Assemble a bounded local slice from streamed HTTP-Range blocks and
        # feed it block-by-block to the live grafting driver.
        raw_out = bytearray()
        for _row, take, raw in streamer.iter_blocks():
            raw_out += raw
            blocks += 1
            streamed_rows += take
        meta = {streamer.tensor_name: {"dtype": streamer.dtype,
                                       "shape": [streamed_rows, streamer.cols],
                                       "data_offsets": [0, len(raw_out)]}}
        header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        atomic_write_bytes(slice_path,
                           struct.pack("<Q", len(header)) + header + bytes(raw_out))
        metrics.update({
            "stream_blocks": blocks,
            "stream_rows": streamed_rows,
            "stream_cols": streamer.cols,
            "stream_bytes": len(raw_out),
            "http_requests": stats.requests,
            "http_bytes": stats.bytes,
        })

        ball_path = None
        if use_pool:
            pool, secrets, pool_status = build_live_pool()
            metrics["pool_status"] = pool_status
            if pool is not None:
                try:
                    texts = ["wubu hyperbolic grafting probe %d" % i for i in range(4)]
                    balls, pool_bn2 = pool_ball_rows(
                        pool, texts, model=pool_model,
                        curvature=1.0, max_norm_ratio=0.9, eps=1e-12,
                        bn2_max=bn2_max, batch_size=4)
                    ball_path = os.path.join(work, "live_ball_rows.safetensors")
                    nrows, ndim = write_ball_rows(ball_path, balls)
                    metrics["pool_rows"] = nrows
                    metrics["pool_dim"] = ndim
                    metrics["pool_max_bn2"] = pool_bn2
                except Exception as exc:  # noqa: BLE001 - live best effort
                    metrics["pool_error"] = pool_mod.redact_text(str(exc), secrets)
                    ball_path = None

        val_path = val_path or os.path.join(work, "val.txt")
        if not os.path.exists(val_path):
            write_corpus(val_path, 2048, seed ^ 0x5678)
        if checkpoint:
            live = graft_into_checkpoint(
                wubu_bin, checkpoint, slice_path, scale=scale,
                val_path=val_path, ball_path=ball_path,
                block_rows=block_rows, max_rows=0, steps=steps, batch=batch,
                bn2_max=bn2_max, min_bpc_drop=min_bpc_drop,
                graft_alpha=graft_alpha, seed=seed, secrets=secrets)
            metrics["checkpoint"] = checkpoint
            metrics["accepted"] = bool(live.get("accepted"))
            metrics["rolled_back"] = bool(live.get("rolled_back"))
            if not live.get("accepted"):
                failures.append(
                    "BPC gate rejected graft (bpc_drop=%s < %s): rolled back"
                    % (live.get("bpc_drop"), min_bpc_drop))
        else:
            final_ckpt = os.path.join(work, "dory_live.wubu")
            live = run_live_graft(
                wubu_bin, slice_path, final_ckpt, scale=scale, val_path=val_path,
                ball_path=ball_path, block_rows=block_rows, max_rows=0,
                steps=steps, batch=batch, bn2_max=bn2_max, min_bpc_drop=0.0,
                graft_alpha=graft_alpha, seed=seed, secrets=secrets)
        metrics["live"] = live
        if not checkpoint:
            if live.get("returncode") != 0:
                failures.append("live graft failed: %s" % live.get("stderr_tail", ""))
            elif float(live.get("max_bn2", 1.0)) >= bn2_max:
                failures.append("interior closure violated: max_bn2 %.6f >= %.6f" %
                                (float(live.get("max_bn2", 1.0)), bn2_max))
        elif float(live.get("max_bn2", 1.0)) >= bn2_max:
            failures.append("interior closure violated: max_bn2 %.6f >= %.6f" %
                            (float(live.get("max_bn2", 1.0)), bn2_max))

        report = {
            "schema": SCHEMA,
            "mode": "live",
            "repo": repo,
            "revision": revision,
            "passed": not failures,
            "failures": failures,
            "metrics": metrics,
            "timing": {"elapsed_s": round(time.time() - started, 3)},
        }
        report_text = pool_mod.redact_text(
            json.dumps(report, indent=2, sort_keys=True), secrets) + "\n"
        pool_mod.assert_no_secret_leaks(report_text, secrets,
                                        context="live report")
        if out_path:
            atomic_write_json(out_path, report)
        print("[live] %s rows=%d blocks=%d bpc_drop=%s max_bn2=%s accepted=%s rolled_back=%s" % (
            "PASS" if report["passed"] else "FAIL", streamed_rows, blocks,
            live.get("bpc_drop"), live.get("max_bn2"),
            live.get("accepted"), live.get("rolled_back")))
        return 0 if report["passed"] else 1
    finally:
        for name in os.listdir(work):
            try:
                os.remove(os.path.join(work, name))
            except OSError:
                pass
        try:
            os.rmdir(work)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wubu-bin", default=ripper.default_wubu_bin())
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--scale", default="tiny")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--block-rows", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--bn2-max", type=float, default=0.85)
    ap.add_argument("--min-bpc-drop", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-pool", action="store_true",
                    help="live mode: query the Gate AR teacher pool")
    ap.add_argument("--pool-model", default=pool_mod.DEFAULT_EMBED_MODEL,
                    help="embedding model id served by the Gate AR pool")
    ap.add_argument("--checkpoint", default=None,
                    help="live mode: graft into this EXISTING checkpoint; the "
                         "candidate is promoted only on a held-out BPC win "
                         "over a matched-budget control, otherwise rolled back")
    ap.add_argument("--shard", default=None,
                    help="live mode: read a local safetensors shard instead of "
                         "streaming Dory2.0 over HTTP")
    ap.add_argument("--val", default=None,
                    help="live mode: held-out validation corpus path")
    ap.add_argument("--graft-alpha", type=float, default=0.5,
                    help="geodesic blend weight for the streamed seed and "
                         "teacher-pool ball rows")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test(args.wubu_bin, args.out, args.scale,
                             args.bn2_max, args.min_bpc_drop, args.block_rows,
                             args.steps, args.batch, args.seed)
    if args.live:
        return run_live_mode(args.wubu_bin, args.out, args.repo, args.revision,
                             args.rows, args.block_rows, args.scale,
                             args.bn2_max, args.steps, args.batch, args.seed,
                             args.use_pool, args.pool_model,
                             checkpoint=args.checkpoint, shard_path=args.shard,
                             val_path=args.val,
                             min_bpc_drop=args.min_bpc_drop,
                             graft_alpha=args.graft_alpha)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
