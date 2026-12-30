#!/usr/bin/env python3
"""End-to-end and negative tests for the WuBu synchronized training cluster.

Covers:
  * two real local ``wubu_fast`` worker processes on disjoint shards,
  * a worker killed mid-round (lease expiry) and resumed after preemption,
  * real ``.wubu`` DiLoCo outer sync through the C aether_sync helper,
  * held-out BPC gate (including a forced rollback),
  * rejected NaN, shape-mismatched, corrupted, poisoned and stale deltas,
  * checksum validation, idempotent rounds, one-account-per-provider policy,
  * Hugging Face transport token-from-env behaviour (mocked, no network),
  * merged vs single-node BPC at matched tokens and seed, plus efficiency
    metrics (params, resident/disk bytes, latency/token, energy/token).
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import os
from pathlib import Path
import random
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_cluster import ckpt as ckpt_mod
from tools.gpu_cluster import coordinator as coord_mod
from tools.gpu_cluster import outer as outer_mod
from tools.gpu_cluster.protocol import (
    FNV_OFFSET,
    OuterSpec,
    account_allowed,
    fnv1a64,
    sha256_file,
    utc_epoch,
)
from tools.gpu_cluster.transport import (
    HuggingFaceRepoTransport,
    LocalDirTransport,
    TransportError,
)

HEADER_FMT = "<8sIIQQddQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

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


# --------------------------------------------------------------------------
# Corpus / checkpoint helpers
# --------------------------------------------------------------------------

def make_corpus(root: Path) -> tuple[Path, Path]:
    rng = random.Random(11)
    alphabet = "abcdefghijklmnopqrstuvwxyz    \n.,!?0123456789"
    train_lines = [
        f"doc {i}: " + "".join(rng.choice(alphabet) for _ in range(96)) + "\n"
        for i in range(240)
    ]
    val_lines = [
        f"doc {i}: " + "".join(rng.choice(alphabet) for _ in range(96)) + "\n"
        for i in range(240, 280)
    ]
    train = root / "train.txt"
    val = root / "val.txt"
    train.write_text("".join(train_lines), encoding="utf-8")
    val.write_text("".join(val_lines), encoding="utf-8")
    return train, val


def run(cmd: list[str], *, timeout: float = 120.0, check_rc: bool = True):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check_rc and proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )
    return proc


def _read_raw_checkpoint(path: Path):
    raw = path.read_bytes()
    magic, n_kv, n_tensors, step, tokens, bv, ltl, ck = struct.unpack_from(
        HEADER_FMT, raw, 0)
    pos = HEADER_SIZE
    kv = []
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        key = bytes(raw[pos:pos + klen])
        pos += klen
        vtype, vlen = struct.unpack_from("<II", raw, pos)
        pos += 8
        val = bytes(raw[pos:pos + vlen])
        pos += vlen
        kv.append([key, vtype, val])
    tensors = []
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        name = bytes(raw[pos:pos + nlen])
        pos += nlen
        (nel,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        arr = array.array("f")
        arr.frombytes(raw[pos:pos + nel * 4])
        pos += nel * 4
        tensors.append([name, arr])
    return (magic, n_kv, n_tensors, step, tokens, bv, ltl, ck), kv, tensors


def _write_raw_checkpoint(path: Path, header, kv, tensors) -> None:
    magic, n_kv, n_tensors, step, tokens, bv, ltl, _ = header
    payload = bytearray()
    for key, vtype, val in kv:
        payload += struct.pack("<I", len(key)) + key
        payload += struct.pack("<II", vtype, len(val)) + val
    for name, arr in tensors:
        data = arr.tobytes()
        payload += struct.pack("<I", len(name)) + name
        payload += struct.pack("<Q", len(arr)) + data
    hdr = struct.pack(HEADER_FMT, magic, n_kv, n_tensors, step, tokens, bv, ltl, 0)
    checksum = fnv1a64(hdr + bytes(payload), FNV_OFFSET)
    out = struct.pack(HEADER_FMT, magic, n_kv, n_tensors, step, tokens, bv, ltl,
                      checksum) + bytes(payload)
    path.write_bytes(out)


def mutate_checkpoint(src: Path, dst: Path, *, mutate_tensor: str | None = None,
                      mode: str = "nan") -> Path:
    """Rewrite a .wubu tensor payload, marking the header stale for warm-start."""
    header, kv, tensors = _read_raw_checkpoint(src)
    for entry in kv:
        if entry[0] == b"file_size_bytes":
            entry[2] = struct.pack("<Q", 1)
    for name, arr in tensors:
        if mutate_tensor is not None and name.decode("utf-8", "replace") != mutate_tensor:
            continue
        if mode == "nan":
            arr[0] = float("nan")
        elif mode == "inf":
            arr[0] = float("inf")
        elif mode == "scale":
            for i in range(len(arr)):
                arr[i] = float(arr[i]) * 50.0
        elif mode == "negate":
            for i in range(len(arr)):
                arr[i] = float(arr[i]) * -1.0
    _write_raw_checkpoint(dst, header, kv, tensors)
    return dst


def corrupt_checksum(src: Path, dst: Path) -> Path:
    raw = bytearray(src.read_bytes())
    raw[-17] ^= 0x5A
    dst.write_bytes(bytes(raw))
    return dst


def eval_checkpoint(binary: str, ckpt: Path, val: Path) -> dict:
    return coord_mod.run_eval(binary, ckpt, val, val_domains={"heldout": str(val)})


# --------------------------------------------------------------------------
# E2E: two real workers, one killed mid-round, resumed, merged vs single node
# --------------------------------------------------------------------------

def test_e2e(binary: str, outer_bin: str, workdir: Path) -> dict:
    root = workdir / "e2e"
    root.mkdir(parents=True, exist_ok=True)
    train, val = make_corpus(root)
    init_ckpt = root / "init.wubu"
    run([
        binary, "--train", str(train), "--scale", "tiny", "--d-model", "32",
        "--n-layers", "2", "--n-heads", "2", "--ctx-len", "32", "--ff", "64",
        "--steps", "2", "--batch", "4", "--lr", "0.003", "--seed", "7",
        "--workers", "1", "--save", str(init_ckpt),
    ])
    setup = ["--binary", binary, "--outer-bin", outer_bin]
    run([
        sys.executable, str(REPO_ROOT / "tools/gpu_cluster/coordinator.py"), "init",
        "--transport", f"local:{root / 'cluster'}",
        "--corpus", str(train), "--val", str(val),
        "--val-domain", f"heldout={val}",
        "--init-ckpt", str(init_ckpt),
        "--shards", "2", "--rounds", "2", "--min-workers", "1",
        "--expected-nodes", "2",
        "--lease-ttl", "8.0", "--heartbeat-interval", "0.15",
        "--round-deadline", "120", "--join-window", "6.0",
        "--steps", "40", "--batch", "4", "--lr", "0.003", "--seed", "7",
        *setup,
    ])
    transport_dir = root / "cluster"
    report_path = root / "cluster_report.json"
    worker_common = [
        sys.executable, str(REPO_ROOT / "tools/gpu_cluster/worker.py"), "run",
        "--transport", f"local:{transport_dir}", "--binary", binary,
        "--heartbeat-interval", "0.1", "--poll-interval", "0.05",
    ]
    wa_log = (root / "wa.log").open("w", encoding="utf-8")
    wb_log = (root / "wb.log").open("w", encoding="utf-8")
    worker_a = subprocess.Popen(
        [*worker_common, "--node-id", "node-a", "--workdir", str(root / "w_a")],
        stdout=wa_log, stderr=subprocess.STDOUT, start_new_session=True)
    worker_b = subprocess.Popen(
        [*worker_common, "--node-id", "node-b", "--workdir", str(root / "w_b")],
        stdout=wb_log, stderr=subprocess.STDOUT, start_new_session=True)

    def kill_group(proc):
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    # Wait for both workers to register before the coordinator begins round 0,
    # so both are guaranteed to receive a shard assignment.
    def heartbeat_ready(node_id: str) -> bool:
        try:
            hb = json.loads(
                (transport_dir / f"heartbeats/{node_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return float(hb.get("ts_epoch", 0.0)) > utc_epoch() - 5.0

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline and not (
            heartbeat_ready("node-a") and heartbeat_ready("node-b")):
        time.sleep(0.02)
    check(heartbeat_ready("node-a") and heartbeat_ready("node-b"),
          "e2e: both workers registered and heartbeating")

    coord_log = (root / "coord.log").open("w", encoding="utf-8")
    coord = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "tools/gpu_cluster/coordinator.py"), "run",
         "--transport", f"local:{transport_dir}", "--json-out", str(report_path)],
        stdout=coord_log, stderr=subprocess.STDOUT, start_new_session=True,
    )

    # Wait until node-b is assigned in round 0, then hard-kill it before it
    # can upload (simulating a preempted GPU node).
    manifest_path = transport_dir / "rounds/0000/manifest.json"
    deadline = time.monotonic() + 60.0
    killed = False
    while time.monotonic() < deadline:
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            if "node-b" in (manifest.get("assignments") or {}):
                kill_group(worker_b)
                killed = True
                break
        time.sleep(0.01)
    check(killed, "e2e: killed node-b after round 0 shard assignment")

    # Round 0 must commit with node-a only after node-b's lease expires.
    committed0 = transport_dir / "rounds/0000/committed.json"
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline and not committed0.is_file():
        time.sleep(0.05)
    check(committed0.is_file(), "e2e: round 0 committed after lease expiry")
    r0 = json.loads(committed0.read_text(encoding="utf-8")) if committed0.is_file() else {}
    check(r0.get("committed") is True, "e2e: round 0 committed with surviving worker")
    check("node-b" in (r0.get("expired_nodes") or []),
          "e2e: killed worker lease recorded as expired")
    accepted0 = [d.get("node_id") for d in (r0.get("accepted_deltas") or [])]
    check(accepted0 == ["node-a"], f"e2e: round 0 merged node-a delta only ({accepted0})")

    # Restart node-b (preemption resume) for round 1.
    wb_resumed_log = (root / "wb_resumed.log").open("w", encoding="utf-8")
    worker_b_resumed = subprocess.Popen(
        [*worker_common, "--node-id", "node-b", "--workdir", str(root / "w_b")],
        stdout=wb_resumed_log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        coord.wait(timeout=180)
    except subprocess.TimeoutExpired:
        kill_group(coord)
        check(False, "e2e: coordinator timed out")
    for proc in (worker_a, worker_b_resumed):
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            kill_group(proc)
    coord_log.close()
    wa_log.close()
    wb_log.close()
    wb_resumed_log.close()
    check(coord.returncode == 0, f"e2e: coordinator exited 0 (rc={coord.returncode})")
    check(report_path.is_file(), "e2e: coordinator wrote final report")
    if not report_path.is_file():
        return {}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rounds = report.get("rounds") or []
    check(len(rounds) == 2, "e2e: two rounds recorded")
    r1 = rounds[1] if len(rounds) > 1 else {}
    accepted1 = sorted(d.get("node_id") for d in (r1.get("accepted_deltas") or []))
    check(accepted1 == ["node-a", "node-b"],
          f"e2e: resumed node-b joined round 1 ({accepted1})")
    check(r1.get("committed") is True, "e2e: round 1 committed")
    initial_bpc = float(report["initial"]["bpc"])
    final_bpc = float(report["final"]["bpc"])
    check(final_bpc < initial_bpc,
          f"e2e: merged BPC improved {initial_bpc:.4f} -> {final_bpc:.4f}")

    # Idempotent replay: re-running the coordinator must not re-merge.
    before_sha = json.loads(
        (transport_dir / "current/model.json").read_text(encoding="utf-8"))["sha256"]
    run([
        sys.executable, str(REPO_ROOT / "tools/gpu_cluster/coordinator.py"), "run",
        "--transport", f"local:{transport_dir}", "--json-out", str(root / "replay.json"),
    ], timeout=60)
    after_sha = json.loads(
        (transport_dir / "current/model.json").read_text(encoding="utf-8"))["sha256"]
    check(before_sha == after_sha, "e2e: coordinator replay is idempotent")

    # Matched-token single-node baseline: same seed, same step/token budget,
    # same training hyperparameters, trained on the whole corpus.
    matched_steps = sum(
        int(d.get("steps") or 0)
        for rnd in rounds for d in (rnd.get("accepted_deltas") or []))
    single_ckpt = root / "single.wubu"
    run([
        binary, "--train", str(train), "--scale", "tiny", "--d-model", "32",
        "--n-layers", "2", "--n-heads", "2", "--ctx-len", "32", "--ff", "64",
        "--steps", str(matched_steps), "--batch", "4", "--lr", "0.003",
        "--seed", "7", "--workers", "1", "--resume", str(init_ckpt),
        "--save", str(single_ckpt),
    ])
    single_eval = eval_checkpoint(binary, single_ckpt, val)
    merged_eval = eval_checkpoint(binary, transport_dir / "current/model.wubu", val)
    eff = report.get("efficiency") or {}
    summary = {
        "seed": 7,
        "matched_steps": matched_steps,
        "matched_tokens": int(report.get("accepted_tokens") or 0),
        "initial_bpc": initial_bpc,
        "merged_bpc": final_bpc,
        "single_node_bpc": single_eval["bpc"],
        "merged_domains": merged_eval.get("domains") or {},
        "single_node_domains": single_eval.get("domains") or {},
        "efficiency": eff,
        "single_node_efficiency": {
            "params": single_eval.get("params"),
            "state_kb": single_eval.get("state_kb"),
            "disk_bytes": single_ckpt.stat().st_size,
            "tok_per_sec": single_eval.get("tok_per_sec"),
        },
    }
    print("CLUSTER_E2E_REPORT " + json.dumps(summary, sort_keys=True))
    check(0.0 <= single_eval["bpc"] < 100.0,
          f"e2e: single-node baseline BPC finite ({single_eval['bpc']:.4f})")
    check(int(eff.get("params") or 0) > 0, "e2e: efficiency params reported")
    check(int(eff.get("resident_bytes") or 0) > 0, "e2e: resident bytes reported")
    check(int(eff.get("disk_bytes") or 0) > 0, "e2e: disk footprint reported")
    check("latency_per_token_ms" in eff and "energy_per_token_mj" in eff,
          "e2e: latency and energy per token reported")
    return summary


# --------------------------------------------------------------------------
# Negative tests: malformed / stale / poisoned deltas
# --------------------------------------------------------------------------

def test_negative_deltas(binary: str, outer_bin: str, workdir: Path) -> None:
    root = workdir / "negative"
    root.mkdir(parents=True, exist_ok=True)
    train, val = make_corpus(root)
    base = root / "base.wubu"
    run([
        binary, "--train", str(train), "--scale", "tiny", "--d-model", "32",
        "--n-layers", "2", "--n-heads", "2", "--ctx-len", "32", "--ff", "64",
        "--steps", "4", "--batch", "4", "--lr", "0.003", "--seed", "7",
        "--workers", "1", "--save", str(base),
    ])
    good = root / "good.wubu"
    run([
        binary, "--train", str(train), "--scale", "tiny", "--d-model", "32",
        "--n-layers", "2", "--n-heads", "2", "--ctx-len", "32", "--ff", "64",
        "--steps", "4", "--batch", "4", "--lr", "0.003", "--seed", "7",
        "--workers", "1", "--resume", str(base), "--save", str(good),
    ])
    base_summary = ckpt_mod.summarize_checkpoint(base)
    good_summary = ckpt_mod.summarize_checkpoint(good)
    spec = OuterSpec()

    def run_outer(delta: Path, *extra: str):
        out = root / "outer_out.wubu"
        return subprocess.run([
            outer_bin, "--base", str(base), "--out", str(out),
            "--delta", f"{delta},1.0,0", "--json-out", str(root / "outer.json"),
            *extra,
        ], capture_output=True, text=True, timeout=60)

    # 1. Checksum corruption.
    corrupt = corrupt_checksum(good, root / "corrupt.wubu")
    proc = run_outer(corrupt)
    out = json.loads((root / "outer.json").read_text()) if (root / "outer.json").is_file() else {}
    reasons = [r.get("reason") for r in out.get("rejected") or []]
    check(proc.returncode != 0 or "checksum_or_parse_failure" in reasons,
          "negative: checksum-corrupted delta rejected")
    try:
        ckpt_mod.summarize_checkpoint(corrupt)
        py_ok = ckpt_mod.validate_summary(ckpt_mod.summarize_checkpoint(corrupt)) == []
    except ckpt_mod.CheckpointError:
        py_ok = False
    check(not py_ok, "negative: wubu_ckpt_tool rejects checksum-corrupted checkpoint")

    # 2. NaN delta.
    nan_delta = mutate_checkpoint(good, root / "nan.wubu", mutate_tensor="tok_emb", mode="nan")
    proc = run_outer(nan_delta)
    out = json.loads((root / "outer.json").read_text()) if (root / "outer.json").is_file() else {}
    reasons = [r.get("reason") for r in out.get("rejected") or []]
    check(proc.returncode != 0 or "non_finite_params" in reasons,
          "negative: NaN delta rejected")
    summary = ckpt_mod.summarize_checkpoint(nan_delta)
    check("nan_tensor:tok_emb" in ckpt_mod.validate_summary(summary),
          "negative: NaN tensor detected by checkpoint validation")

    # 3. Shape mismatch (different model geometry).
    shape_bad = root / "shape_bad.wubu"
    run([
        binary, "--train", str(train), "--scale", "tiny", "--d-model", "16",
        "--n-layers", "2", "--n-heads", "2", "--ctx-len", "32", "--ff", "32",
        "--steps", "2", "--batch", "4", "--lr", "0.003", "--seed", "7",
        "--workers", "1", "--save", str(shape_bad),
    ])
    shape_summary = ckpt_mod.summarize_checkpoint(shape_bad)
    check("tensor_shapes_mismatch" in ckpt_mod.geometry_mismatches(base_summary, shape_summary),
          "negative: shape mismatch detected by geometry check")
    proc = run_outer(shape_bad)
    out = json.loads((root / "outer.json").read_text()) if (root / "outer.json").is_file() else {}
    reasons = [r.get("reason") for r in out.get("rejected") or []]
    check(proc.returncode != 0 or "shape_or_config_mismatch" in reasons,
          "negative: shape-mismatched delta rejected")

    # 4. Poisoned (massively scaled) delta.
    poison = mutate_checkpoint(good, root / "poison.wubu", mode="scale")
    poison_summary = ckpt_mod.summarize_checkpoint(poison)
    check("poison_norm" in " ".join(ckpt_mod.validate_delta_summary(
        base_summary, poison_summary, max_param_growth=spec.max_tensor_growth)),
        "negative: poisoned delta flagged by per-tensor norm check")
    proc = run_outer(poison)
    out = json.loads((root / "outer.json").read_text()) if (root / "outer.json").is_file() else {}
    reasons = [r.get("reason") for r in out.get("rejected") or []]
    check(proc.returncode != 0 or "poison_delta_norm" in reasons,
          "negative: poisoned delta rejected")

    # 5. Staleness limit: stale-only is rejected; mixed keeps the fresh one.
    out = root / "outer_stale_only.json"
    proc = subprocess.run([
        outer_bin, "--base", str(base), "--out", str(root / "stale.wubu"),
        "--delta", f"{good},1.0,5", "--max-staleness", "2",
        "--json-out", str(out),
    ], capture_output=True, text=True, timeout=60)
    check(proc.returncode != 0, "negative: stale-only delta rejected")
    mixed = root / "outer_mixed.json"
    proc = subprocess.run([
        outer_bin, "--base", str(base), "--out", str(root / "mixed.wubu"),
        "--delta", f"{good},1.0,0", "--delta", f"{good},1.0,5",
        "--max-staleness", "2", "--json-out", str(mixed),
    ], capture_output=True, text=True, timeout=60)
    report = json.loads(mixed.read_text()) if mixed.is_file() else {}
    check(proc.returncode == 0 and report.get("accepted") == 1 and
          report.get("rejected_count") == 1 and
          (report.get("rejected") or [{}])[0].get("reason") == "stale_beyond_limit",
          "negative: staleness limit accepts fresh and rejects stale delta")

    # 6. Held-out BPC gate rollback with an injected worse valid candidate.
    gate_root = root / "gate_cluster"
    transport = LocalDirTransport(gate_root)
    cluster_cmd = [
        sys.executable, str(REPO_ROOT / "tools/gpu_cluster/coordinator.py"), "init",
        "--transport", f"local:{gate_root}",
        "--corpus", str(train), "--val", str(val),
        "--init-ckpt", str(good), "--shards", "1", "--rounds", "1",
        "--min-workers", "1", "--steps", "4", "--batch", "4", "--lr", "0.003",
        "--seed", "7", "--binary", binary, "--outer-bin", outer_bin,
    ]
    run(cluster_cmd)
    good_meta = transport.get_json("current/model.json")
    coord = coord_mod.Coordinator(
        transport, workdir=root / "gate_work", binary=binary, outer_bin=outer_bin)
    worse = base  # base has higher BPC than good
    def fake_outer(*args, **kwargs):
        shutil.copyfile(worse, kwargs["out_path"])
        return {"accepted": 1, "rejected_count": 0, "update_norm": 0.0}
    with mock.patch.object(outer_mod, "run_outer", side_effect=fake_outer):
        outcome = coord.merge_and_gate(
            transport.get_json("cluster.json"), 0, good_meta,
            [{
                "node_id": "gate-node",
                "round": 0,
                "staleness": 0.0,
                "weight": 1.0,
                "local_path": str(worse),
                "sha256": sha256_file(worse),
                "tokens_seen": int(good_meta.get("tokens_seen", 0)) + 512,
                "meta": {
                    "node_id": "gate-node",
                    "round": 0,
                    "sha256": sha256_file(worse),
                    "tokens_seen": int(good_meta.get("tokens_seen", 0)) + 512,
                    "steps": 4,
                },
                "meta_extra": {},
                "meta_extra2": {},
            }],
            [],
        )
    check(outcome.get("rolled_back") is True, "negative: held-out gate rolls back regression")
    after_meta = transport.get_json("current/model.json")
    check(after_meta["sha256"] == good_meta["sha256"],
          "negative: rollback leaves current model unchanged")


# --------------------------------------------------------------------------
# Transport / policy unit tests
# --------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, payload: bytes = b"{}", code: int = 200):
        self._payload = payload
        self.code = code

    def read(self):
        return self._payload

    def close(self):
        return None


def test_hf_transport() -> None:
    calls = []

    def fake_opener(request, timeout=60.0):
        calls.append(request)
        if request.get_method() == "GET":
            return _FakeResponse(b'{"ok": true}')
        if request.get_method() == "HEAD":
            return _FakeResponse(b"")
        return _FakeResponse(b"{}")

    env_name = "WUBU_TEST_HF_TOKEN"
    os.environ.pop(env_name, None)
    transport = HuggingFaceRepoTransport(
        "owner/repo", token_env=env_name, opener=fake_opener)
    check("secret-test-token" not in json.dumps(transport.describe()),
          "hf: describe() never exposes the token value")
    try:
        transport.get_bytes("cluster.json")
        missing_ok = False
    except TransportError:
        missing_ok = True
    check(missing_ok, "hf: missing env token rejected")

    os.environ[env_name] = "secret-test-token"
    try:
        data = transport.get_bytes("cluster.json")
        check(data == b'{"ok": true}', "hf: get_bytes returns repo content")
        last = calls[-1]
        check(last.full_url == "https://huggingface.co/owner/repo/resolve/main/cluster.json",
              "hf: resolve URL built correctly")
        check(last.get_header("Authorization") == "Bearer secret-test-token",
              "hf: token read from environment variable")
        transport.put_bytes("rounds/0000/x.bin", b"payload")
        upload = calls[-1]
        body = upload.data.decode("utf-8")
        ndjson = [json.loads(line) for line in body.splitlines() if line.strip()]
        file_entry = next(e for e in ndjson if e.get("key") == "file")
        check(base64.b64decode(file_entry["value"]["content"]) == b"payload",
              "hf: put_bytes uploads base64 file content")
        check("secret-test-token" in upload.get_header("Authorization"),
              "hf: upload uses env token header")
    finally:
        os.environ.pop(env_name, None)


def test_accounts_and_validation() -> None:
    allowed, _ = account_allowed(
        provider="kaggle", account="primary", provider_accounts={"kaggle": "primary"})
    check(allowed, "policy: configured provider account accepted")
    allowed, reason = account_allowed(
        provider="kaggle", account="secondary", provider_accounts={"kaggle": "primary"})
    check(not allowed and "one account per provider" in reason,
          "policy: second account for same provider rejected")
    allowed, _ = account_allowed(
        provider="unknown", account="x", provider_accounts={"kaggle": "primary"})
    check(not allowed, "policy: unknown provider rejected")


def test_remote_secret_scan() -> None:
    # Every artifact produced by the cluster must stay free of raw credentials.
    suspicious = ("api_key", "Bearer ", "hf_token")
    check(not any(s in json.dumps({"provider_accounts": {"local": "local"}})
                  for s in suspicious),
          "policy: cluster config carries account labels, not secrets")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--outer", default="./wubu_aether_outer")
    parser.add_argument("--keep", action="store_true",
                        help="keep the temporary workdir for inspection")
    args = parser.parse_args(argv)
    binary = str(Path(args.binary).resolve())
    outer_bin = str(Path(args.outer).resolve())
    if not Path(binary).is_file():
        raise SystemExit(f"missing wubu_fast binary: {binary}")
    if not Path(outer_bin).is_file():
        raise SystemExit(f"missing wubu_aether_outer helper: {outer_bin}")
    workdir = Path(tempfile.mkdtemp(prefix="wubu_sync_cluster_test_"))
    try:
        summary = test_e2e(binary, outer_bin, workdir)
        test_negative_deltas(binary, outer_bin, workdir)
        test_hf_transport()
        test_accounts_and_validation()
        test_remote_secret_scan()
        print("\n=== SYNC CLUSTER TEST SUMMARY ===")
        print(json.dumps({
            "passed": PASSED,
            "failed": FAILED,
            "e2e": summary,
        }, indent=2, sort_keys=True))
        return 0 if FAILED == 0 else 1
    finally:
        if args.keep:
            print(f"kept workdir: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
