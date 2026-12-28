#!/usr/bin/env python3
"""wubu_dory_ripper.py -- Zero-download HTTP-Range mother-seed ripper for WuBu.

Streams individual BF16 tensor slices directly out of a remote HuggingFace
safetensors shard (for example nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
without ever downloading the full model. Only the config, the shard index, the
safetensors JSON header and the requested byte range of one tensor are fetched.

The fetched slice is written to a tiny temporary safetensors file, absorbed into
a WuBu .wubu checkpoint through `wubu_fast --absorb-mother-seed` (Plato's Key
spectral projection), and immediately deleted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DEFAULT_REVISION = "main"
USER_AGENT = "wubu-dory-ripper (+cpu-shard-streaming)"
MAX_JSON_BYTES = 4 * 1024 * 1024


class HttpStats:
    def __init__(self) -> None:
        self.requests = 0
        self.bytes = 0
        self.rss_baseline_kb = peak_rss_kb()

    def add(self, n: int) -> None:
        self.requests += 1
        self.bytes += max(0, int(n))


def resolve_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_wubu_bin() -> str:
    root = resolve_root()
    for name in ("wubu_fast", "wubu"):
        cand = root / name
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return str(root / "wubu_fast")


def http_range(url: str, start: int, end: int, stats: HttpStats,
               timeout: float = 60.0) -> bytes:
    """Fetch bytes [start, end] inclusive. Never buffers more than requested."""
    if end < start:
        return b""
    want = end - start + 1
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Range": f"bytes={start}-{end}",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status == 206:
            data = resp.read(want)
        elif status == 200:
            # Server ignored Range: read only the requested window.
            data = resp.read(want)
        else:
            raise RuntimeError(f"HTTP {status} for {url} range {start}-{end}")
    stats.add(len(data))
    if len(data) != want:
        raise RuntimeError(f"short range read {len(data)} != {want} for {url}")
    return data


def http_small_json(url: str, stats: HttpStats, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Range": f"bytes=0-{MAX_JSON_BYTES - 1}",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(MAX_JSON_BYTES)
    stats.add(len(data))
    return data


def fetch_safetensors_header(url: str, stats: HttpStats):
    """Return (header_len, header_dict, header_bytes)."""
    raw8 = http_range(url, 0, 7, stats)
    header_len = struct.unpack("<Q", raw8)[0]
    if header_len == 0 or header_len > 64 * 1024 * 1024:
        raise RuntimeError(f"unreasonable safetensors header length {header_len}")
    hdr_bytes = http_range(url, 8, 8 + header_len - 1, stats)
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return header_len, hdr, hdr_bytes


def bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def bf16_stats(raw: bytes):
    n = len(raw) // 2
    if n == 0:
        return {"count": 0}
    total = 0.0
    total_sq = 0.0
    vmin = float("inf")
    vmax = float("-inf")
    for i in range(n):
        v = bf16_to_f32(raw[2 * i] | (raw[2 * i + 1] << 8))
        total += v
        total_sq += v * v
        if v < vmin:
            vmin = v
        if v > vmax:
            vmax = v
    mean = total / n
    var = max(0.0, total_sq / n - mean * mean)
    return {
        "count": n,
        "mean": mean,
        "std": math.sqrt(var),
        "min": vmin,
        "max": vmax,
    }


def ensure_parent_dir(path: str) -> str:
    """Create the parent directory for ``path``; return the directory created."""
    parent = os.path.dirname(os.path.abspath(path))
    if not parent:
        return ""
    if os.path.isdir(parent):
        return ""
    os.makedirs(parent, exist_ok=True)
    return parent


def write_slice_safetensors(path: str, name: str, dtype: str,
                            shape, raw: bytes) -> None:
    ensure_parent_dir(path)
    meta = {name: {"dtype": dtype, "shape": list(shape),
                   "data_offsets": [0, len(raw)]}}
    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(raw)


def run_absorb(wubu_bin: str, slice_path: str, out_path: str,
               scale: str) -> subprocess.CompletedProcess:
    cmd = [wubu_bin, "--absorb-mother-seed", slice_path,
           "--scale", scale, "--save", out_path]
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)


def peak_rss_kb() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage / 1024)
    return int(usage)


def slice_row_range(shard_header_len: int, entry: dict, rows: int,
                    dtype_size: int):
    """Compute (absolute_start, absolute_end, sliced_shape)."""
    shape = entry["shape"]
    data_off = entry["data_offsets"][0]
    base = 8 + shard_header_len + data_off
    if len(shape) == 2:
        r, c = shape
        take = min(rows, r) if rows > 0 else r
        nbytes = take * c * dtype_size
        return base, base + nbytes - 1, [take, c], nbytes
    if len(shape) == 1:
        n = shape[0]
        nbytes = n * dtype_size
        return base, base + nbytes - 1, [n], nbytes
    raise RuntimeError(f"unsupported tensor rank for live slice: {shape}")


# ---------------------------------------------------------------------------
# Offline self-test
# ---------------------------------------------------------------------------

def generate_synthetic_bf16(rows: int, cols: int) -> bytes:
    out = bytearray()
    for i in range(rows):
        for j in range(cols):
            a = float(i + 1)
            b = float(j + 1)
            v = (0.35 * math.sin(0.37 * a + 0.11 * b) +
                 0.25 * math.cos(0.07 * a * b) +
                 0.10 * math.sin(0.9 * b) +
                 0.05 * ((i % 5) - 2))
            bits = struct.unpack("<I", struct.pack("<f", v))[0]
            bf16 = (bits >> 16) & 0xFFFF
            out += struct.pack("<H", bf16)
    return bytes(out)


def cmd_offline_self_test(wubu_bin: str, scale: str, out_path: str) -> int:
    baseline_kb = peak_rss_kb()
    tmpdir = tempfile.mkdtemp(prefix="wubu_dory_self_")
    out_preexisting = os.path.exists(out_path)
    journal_path = out_path + ".journal"
    journal_preexisting = os.path.exists(journal_path)
    created_parent = ""
    try:
        created_parent = ensure_parent_dir(out_path)
        shard_path = os.path.join(tmpdir, "synthetic.safetensors")
        rows, cols = 64, 96
        raw = generate_synthetic_bf16(rows, cols)
        write_slice_safetensors(shard_path, "model.embed_tokens.weight",
                                "BF16", [rows, cols], raw)
        # Verify the header parses from bytes the same way live does.
        with open(shard_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        entry = hdr["model.embed_tokens.weight"]
        st = bf16_stats(raw)

        # Emulate a range-fetched slice: read only the first 32 rows.
        take = 32
        sl = raw[:take * cols * 2]
        slice_path = os.path.join(tmpdir, "slice.safetensors")
        write_slice_safetensors(slice_path, "model.embed_tokens.weight",
                                "BF16", [take, cols], sl)
        res = run_absorb(wubu_bin, slice_path, out_path, scale)
        os.remove(slice_path)
        if res.returncode != 0:
            print(res.stdout, file=sys.stderr)
            return 1
        if "absorbed=1" not in res.stdout:
            print(res.stdout, file=sys.stderr)
            return 1
        if not os.path.exists(out_path):
            print("checkpoint not written", file=sys.stderr)
            return 1
        print(f"[offline-self-test] shard_rows={rows} shard_cols={cols} "
              f"slice_rows={take} header_bytes={hlen} "
              f"tensor_bytes={len(raw)} slice_bytes={len(sl)}")
        print(f"[offline-self-test] bf16 mean={st['mean']:.6f} std={st['std']:.6f} "
              f"min={st['min']:.4f} max={st['max']:.4f}")
        for line in res.stdout.strip().splitlines():
            print(f"[offline-self-test] {line}")
        print(f"[offline-self-test] checkpoint={out_path} "
              f"checkpoint_bytes={os.path.getsize(out_path)} "
              f"peak_rss_kb={peak_rss_kb()} "
              f"delta_rss_kb={max(0, peak_rss_kb() - baseline_kb)} status=PASS")
        return 0
    finally:
        for p, pre in ((out_path, out_preexisting),
                       (journal_path, journal_preexisting)):
            if not pre and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        if created_parent:
            try:
                os.rmdir(created_parent)
            except OSError:
                pass
        try:
            for name in os.listdir(tmpdir):
                os.remove(os.path.join(tmpdir, name))
            os.rmdir(tmpdir)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Live probe (HTTP Range against real Dory2.0 on HuggingFace)
# ---------------------------------------------------------------------------

def cmd_live_probe(repo: str, revision: str, wubu_bin: str, scale: str,
                   out_path: str, rows: int, tensor_name: str | None) -> int:
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    stats = HttpStats()
    t0 = time.time()

    cfg_raw = http_small_json(base + "config.json", stats)
    cfg = json.loads(cfg_raw.decode("utf-8"))
    idx_raw = http_small_json(base + "model.safetensors.index.json", stats)
    index = json.loads(idx_raw.decode("utf-8"))
    weight_map = index["weight_map"]
    tensor_count = len(weight_map)
    shards = sorted(set(weight_map.values()))
    print(f"[live-probe] repo={repo} revision={revision}")
    print(f"[live-probe] config model_type={cfg.get('model_type')} "
          f"hidden_size={cfg.get('hidden_size')} "
          f"num_hidden_layers={cfg.get('num_hidden_layers')} "
          f"vocab_size={cfg.get('vocab_size')} "
          f"n_input_layers={cfg.get('n_input_layers')} "
          f"n_recurrent_layers={cfg.get('n_recurrent_layers')} "
          f"n_output_layers={cfg.get('n_output_layers')} "
          f"n_recurrent_loops={cfg.get('n_recurrent_loops')}")
    print(f"[live-probe] index tensors={tensor_count} shards={len(shards)}")

    target = tensor_name or "model.embed_tokens.weight"
    if target not in weight_map:
        candidates = [n for n in weight_map if "norm.weight" in n]
        target = candidates[-1] if candidates else next(iter(weight_map))
    shard_name = weight_map[target]
    shard_url = base + shard_name

    hlen, hdr, hdr_bytes = fetch_safetensors_header(shard_url, stats)
    entry = hdr[target]
    dtype = entry["dtype"]
    if dtype != "BF16":
        raise RuntimeError(f"expected BF16 tensor, got {dtype}")
    print(f"[live-probe] shard={shard_name} header_bytes={hlen} "
          f"shard_tensors={len(hdr) - (1 if '__metadata__' in hdr else 0)}")

    start, end, sliced_shape, nbytes = slice_row_range(hlen, entry, rows, 2)
    raw = http_range(shard_url, start, end, stats)
    st = bf16_stats(raw)
    print(f"[live-probe] slice tensor={target} shape={sliced_shape} "
          f"dtype={dtype} bytes={nbytes}")
    print(f"[live-probe] bf16 stats count={st['count']} mean={st['mean']:.6f} "
          f"std={st['std']:.6f} min={st['min']:.4f} max={st['max']:.4f}")

    tmpdir = tempfile.mkdtemp(prefix="wubu_dory_live_")
    slice_path = os.path.join(tmpdir, "slice.safetensors")
    try:
        write_slice_safetensors(slice_path, target, dtype, sliced_shape, raw)
        ensure_parent_dir(out_path)
        res = run_absorb(wubu_bin, slice_path, out_path, scale)
        os.remove(slice_path)
        if res.returncode != 0:
            print(res.stdout, file=sys.stderr)
            return 1
        for line in res.stdout.strip().splitlines():
            print(f"[live-probe] {line}")
        print(f"[live-probe] http_requests={stats.requests} "
              f"http_bytes_fetched={stats.bytes} "
              f"checkpoint_bytes={os.path.getsize(out_path)} "
              f"peak_rss_kb={peak_rss_kb()} "
              f"delta_rss_kb={max(0, peak_rss_kb() - stats.rss_baseline_kb)} "
              f"elapsed_s={time.time() - t0:.2f}")
        print(f"[live-probe] status=PASS")
        return 0
    finally:
        try:
            if os.path.exists(slice_path):
                os.remove(slice_path)
            os.rmdir(tmpdir)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--wubu-bin", default=default_wubu_bin())
    ap.add_argument("--scale", default="tiny")
    ap.add_argument("--out", default="checkpoints/dory_mother_seed.wubu")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--tensor", default=None)
    ap.add_argument("--offline-self-test", action="store_true")
    ap.add_argument("--live-probe", action="store_true")
    args = ap.parse_args()

    if args.offline_self_test:
        return cmd_offline_self_test(args.wubu_bin, args.scale, args.out)
    if args.live_probe:
        return cmd_live_probe(args.repo, args.revision, args.wubu_bin,
                              args.scale, args.out, args.rows, args.tensor)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())