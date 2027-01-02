#!/usr/bin/env python3
"""Local-transport tests for scripts/wubu_peer_sync.py.

Covers publish, adopt, reject (worse overall), reject (domain regression),
corrupt peer checkpoint, incompatible checkpoint geometry, validation file
exchange and the outer-merge adoption path. Everything here runs offline with
stdlib only; the eval binary is a deterministic script driven by a sha256 ->
BPC map, while the checkpoints themselves are real ``.wubu`` files produced by
``wubu_fast`` so checksum/geometry validation is exercised for real.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "wubu_peer_sync.py"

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

weighted = 0.0
tokens_total = 0
lines = []
for name, path in domains:
    bpc = float(entry.get("domains", {}).get(name, entry["bpc"]))
    tokens = 100
    weighted += bpc * tokens
    tokens_total += tokens
    lines.append(
        "  domain %-16s (%d tok): loss=0.0000  BPC=%.4f  PPL=1.00" % (name, tokens, bpc)
    )
overall = weighted / tokens_total
print("  OVERALL val (%d tok): loss=0.0000  BPC=%.4f  PPL=1.00  max_bn2=0.50000" % (
    tokens_total, overall))
print("\n".join(lines))
'''


def make_tiny_checkpoint(binary: Path, workdir: Path, name: str, *, d_model: int,
                         steps: int) -> Path:
    train = workdir / f"train_{name}.txt"
    if not train.is_file():
        train.write_text("the quick brown fox jumps over the lazy dog\n" * 64, encoding="utf-8")
    out = workdir / f"{name}.wubu"
    proc = subprocess.run(
        [
            str(binary), "--train", str(train), "--scale", "tiny",
            "--d-model", str(d_model), "--n-layers", "2", "--n-heads", "2",
            "--ctx-len", "32", "--ff", str(d_model * 2), "--steps", str(steps),
            "--batch", "4", "--lr", "0.003", "--seed", "7", "--workers", "1",
            "--save", str(out),
        ],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"wubu_fast could not build {name}: {proc.stderr[-800:]}")
    return out


def write_manifest(transport_root: Path, node: str, ckpt: Path, bpc: float,
                   val_files: list[dict], *, base_sha: str = "") -> None:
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
        "bpc": bpc,
        "domains": {"val": bpc},
        "val_files": val_files,
        "checkpoint_key": f"peers/{node}/wubu.best.wubu",
        "base_sha256": base_sha,
        "lineage": [base_sha] if base_sha else [sha256_file(ckpt)],
        "updated_at": "2026-01-01T00:00:00Z",
    }
    (peer_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def run_sync(transport_root: Path, node: str, ckpt_dir: Path, vals,
             fake_bin: Path, env_map: Path, extra_env: dict | None = None):
    if isinstance(vals, (str, Path)):
        vals = [vals]
    env = dict(os.environ)
    env["WUBU_PEER_SYNC_TRANSPORT"] = f"local:{transport_root}"
    env["FAKE_EVAL_MAP"] = str(env_map)
    if extra_env:
        env.update(extra_env)
    cmd = [
        sys.executable, str(SCRIPT), "sync",
        "--repo", "owner/repo", "--node", node,
        "--ckpt-dir", str(ckpt_dir), "--bin", str(fake_bin),
    ]
    for val_path in vals:
        cmd.extend(["--val", str(val_path)])
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)


def test_hf_lfs_upload() -> None:
    """The HF transport must use the git-lfs batch flow for large files."""
    sys.path.insert(0, str(REPO_ROOT))
    from tools.gpu_cluster.transport import HuggingFaceRepoTransport

    data = b"x" * 4096
    oid = hashlib.sha256(data).hexdigest()
    calls = []

    class _Resp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self) -> bytes:
            return self._body

        def close(self) -> None:
            return None

    def opener(request, timeout=60.0):
        calls.append(request)
        url = request.full_url
        if url.endswith("/preupload/main"):
            return _Resp(json.dumps({"files": [
                {"path": "peers/hermes/wubu.best.wubu", "uploadMode": "lfs"}
            ]}).encode())
        if url.endswith(".git/info/lfs/objects/batch"):
            return _Resp(json.dumps({"objects": [{
                "oid": oid, "size": len(data),
                "actions": {"upload": {"href": "https://upload.example/put"}},
            }]}).encode())
        if url == "https://upload.example/put":
            return _Resp(b"")
        return _Resp(b"{}")

    os.environ["WUBU_TEST_LFS_TOKEN"] = "secret-test-token"
    try:
        transport = HuggingFaceRepoTransport(
            "owner/repo", token_env="WUBU_TEST_LFS_TOKEN", opener=opener)
        transport.put_bytes("peers/hermes/wubu.best.wubu", data)
    finally:
        os.environ.pop("WUBU_TEST_LFS_TOKEN", None)
    urls = [req.full_url for req in calls]
    check(any(url.endswith("/preupload/main") for url in urls),
          "hf lfs: preupload decides lfs vs regular")
    check(any(url.endswith(".git/info/lfs/objects/batch") for url in urls),
          "hf lfs: batch request issued")
    put_call = next((req for req in calls if req.full_url == "https://upload.example/put"), None)
    check(put_call is not None and put_call.get_method() == "PUT"
          and put_call.data == data,
          "hf lfs: raw bytes uploaded via PUT")
    commit = next(req for req in calls if "/commit/" in req.full_url)
    entries = [json.loads(line) for line in commit.data.decode().splitlines() if line.strip()]
    lfs_entry = next((e for e in entries if e.get("key") == "lfsFile"), None)
    check(lfs_entry is not None
          and lfs_entry["value"]["oid"] == oid
          and lfs_entry["value"]["size"] == len(data),
          "hf lfs: commit references the LFS object, not base64")
    check(not any(e.get("key") == "file" for e in entries),
          "hf lfs: no inline base64 entry for an LFS file")


def test_hf_list_keys_recursive() -> None:
    """HF tree listing must recurse into peer directories and follow cursors."""
    sys.path.insert(0, str(REPO_ROOT))
    from tools.gpu_cluster.transport import HuggingFaceRepoTransport

    class _Resp:
        def __init__(self, body: bytes, headers: dict | None = None):
            self._body = body
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._body

        def close(self) -> None:
            return None

    calls: list[str] = []
    next_link = (
        '<https://huggingface.co/api/models/owner/repo/tree/main'
        '?recursive=true&expand=false&path=peers&cursor=page2>; rel="next"'
    )

    def opener(request, timeout=60.0):
        calls.append(request.full_url)
        if "cursor=page2" in request.full_url:
            return _Resp(json.dumps([
                {"type": "file", "path": "peers/hermes/manifest.json"},
                {"type": "file", "path": "peers/hermes/wubu.best.wubu"},
                {"type": "file", "path": "other/ignore.json"},
            ]).encode())
        if "recursive=true" in request.full_url:
            return _Resp(
                json.dumps([{"type": "directory", "path": "peers/hermes"}]).encode(),
                headers={"Link": next_link},
            )
        return _Resp(b"[]")

    os.environ["WUBU_TEST_LIST_TOKEN"] = "secret-test-token"
    try:
        transport = HuggingFaceRepoTransport(
            "owner/repo", token_env="WUBU_TEST_LIST_TOKEN", opener=opener)
        keys = transport.list_keys("peers/")
    finally:
        os.environ.pop("WUBU_TEST_LIST_TOKEN", None)
    check(keys == ["peers/hermes/manifest.json", "peers/hermes/wubu.best.wubu"],
          f"hf list: recursive listing finds nested peer files ({keys})")
    check(any("recursive=true" in url for url in calls),
          "hf list: tree request asks for recursive listing")
    check(any("cursor=page2" in url for url in calls),
          "hf list: next page followed via Link header")


def main() -> int:
    global PASSED, FAILED
    binary = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (REPO_ROOT / "wubu_fast")
    if not binary.is_file():
        print(f"missing binary: {binary}")
        return 2
    work = Path(tempfile.mkdtemp(prefix="wubu_peer_sync_test_"))
    try:
        test_hf_lfs_upload()
        test_hf_list_keys_recursive()
        fake_bin = work / "fake_eval.py"
        fake_bin.write_text(FAKE_EVAL, encoding="utf-8")
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

        val = work / "val.txt"
        val.write_text("the quick brown fox jumps over the lazy dog\n" * 32, encoding="utf-8")

        base = make_tiny_checkpoint(binary, work, "base", d_model=32, steps=1)
        better = make_tiny_checkpoint(binary, work, "better", d_model=32, steps=3)
        worse = make_tiny_checkpoint(binary, work, "worse", d_model=32, steps=5)
        other_shape = make_tiny_checkpoint(binary, work, "other_shape", d_model=16, steps=1)
        merged_src = make_tiny_checkpoint(binary, work, "merged_src", d_model=32, steps=7)

        bpc_map = {
            sha256_file(base): {"bpc": 2.5, "domains": {"val": 2.5}},
            sha256_file(better): {"bpc": 2.0, "domains": {"val": 2.0}},
            sha256_file(worse): {"bpc": 3.0, "domains": {"val": 3.0}},
            sha256_file(other_shape): {"bpc": 1.5, "domains": {"val": 1.5}},
            sha256_file(merged_src): {"bpc": 1.8, "domains": {"val": 1.8}},
        }
        env_map = work / "fake_eval_map.json"
        env_map.write_text(json.dumps(bpc_map), encoding="utf-8")

        val_sha = sha256_file(val)
        val_record = {"name": "val", "sha256": val_sha, "bytes": val.stat().st_size}

        # ---------------------------------------------------------------- #
        # 1. publish + validation exchange
        # ---------------------------------------------------------------- #
        t1 = work / "t1"
        grok_dir = work / "node_grok"
        grok_dir.mkdir()
        shutil.copy2(better, grok_dir / "wubu.best.wubu")
        shutil.copy2(better, grok_dir / "wubu.wubu")
        proc = run_sync(t1, "grokbot", grok_dir, val, fake_bin, env_map)
        check(proc.returncode == 0, f"publish: sync exits 0 ({proc.stderr[-200:]})")
        check((t1 / "peers" / "grokbot" / "manifest.json").is_file(),
              "publish: peers/<node>/manifest.json written")
        check((t1 / "peers" / "grokbot" / "wubu.best.wubu").is_file(),
              "publish: checkpoint uploaded")
        check(sha256_file(t1 / "peers" / "grokbot" / "wubu.best.wubu") == sha256_file(better),
              "publish: uploaded checkpoint matches local best")
        check((t1 / f"val/{val_sha}.txt").is_file(),
              "publish: validation file exchanged under val/<sha256>.txt")
        manifest = json.loads((t1 / "peers" / "grokbot" / "manifest.json").read_text())
        check(manifest.get("node") == "grokbot" and manifest.get("sha256") == sha256_file(better),
              "publish: manifest carries node + checkpoint sha256")
        check(manifest.get("val_files") and manifest["val_files"][0]["sha256"] == val_sha,
              "publish: manifest lists validation sha256")
        check((grok_dir / "wubu.wubu").is_file()
              and sha256_file(grok_dir / "wubu.wubu") == sha256_file(better),
              "publish: never overwrites wubu.wubu")

        # A worse local best must not replace the published best.
        shutil.copy2(worse, grok_dir / "wubu.best.wubu")
        proc = run_sync(t1, "grokbot", grok_dir, val, fake_bin, env_map)
        check(proc.returncode == 0, f"protect: sync exits 0 ({proc.stderr[-200:]})")
        check(sha256_file(t1 / "peers" / "grokbot" / "wubu.best.wubu") == sha256_file(better),
              "protect: worse local checkpoint does not overwrite published best")
        kept = json.loads((t1 / "peers" / "grokbot" / "manifest.json").read_text())
        check(kept.get("sha256") == sha256_file(better),
              "protect: published manifest still names the better checkpoint")
        archive = t1 / "peers" / "grokbot" / "archive" / f"{sha256_file(better)}.wubu"
        check(archive.is_file() and sha256_file(archive) == sha256_file(better),
              "protect: previous published best is archived before any replacement")
        shutil.copy2(better, grok_dir / "wubu.best.wubu")

        # ---------------------------------------------------------------- #
        # 2. adopt a better peer
        # ---------------------------------------------------------------- #
        hermes_dir = work / "node_hermes"
        hermes_dir.mkdir()
        shutil.copy2(worse, hermes_dir / "wubu.best.wubu")
        shutil.copy2(worse, hermes_dir / "wubu.wubu")
        proc = run_sync(t1, "hermes", hermes_dir, val, fake_bin, env_map)
        check(proc.returncode == 0, "adopt: sync exits 0")
        adopt = hermes_dir / "peer_adopt.wubu"
        check(adopt.is_file() and sha256_file(adopt) == sha256_file(better),
              "adopt: peer_adopt.wubu holds the better peer checkpoint")
        check((hermes_dir / "peer_backup.wubu").is_file()
              and sha256_file(hermes_dir / "peer_backup.wubu") == sha256_file(worse),
              "adopt: replaced local checkpoint backed up")
        check(sha256_file(hermes_dir / "wubu.wubu") == sha256_file(worse),
              "adopt: wubu.wubu is never overwritten")
        result = json.loads((hermes_dir / "peer_sync_result.json").read_text())
        check(result["adopted"] and result["adopted"]["peer"] == "grokbot"
              and result["adopted"]["mode"] == "peer",
              "adopt: result records accepted peer")

        # ---------------------------------------------------------------- #
        # 3. reject a worse peer
        # ---------------------------------------------------------------- #
        t3 = work / "t3"
        write_manifest(t3, "grokbot", base, 2.5, [val_record])
        (t3 / "val").mkdir(parents=True, exist_ok=True)
        shutil.copy2(val, t3 / f"val/{val_sha}.txt")
        local_dir = work / "local_better"
        local_dir.mkdir()
        shutil.copy2(better, local_dir / "wubu.best.wubu")
        proc = run_sync(t3, "hermes", local_dir, val, fake_bin, env_map)
        check(proc.returncode == 0, "reject: sync exits 0")
        check(not (local_dir / "peer_adopt.wubu").exists(),
              "reject: worse peer is not adopted")
        res = json.loads((local_dir / "peer_sync_result.json").read_text())
        attempts = [a for a in res["attempts"] if a["peer"] == "grokbot"]
        check(attempts and attempts[0]["status"] == "rejected"
              and attempts[0]["reason"].startswith("not_better_overall"),
              "reject: worse peer rejected with a reason")

        # ---------------------------------------------------------------- #
        # 4. reject on per-domain regression despite better overall
        # ---------------------------------------------------------------- #
        val2 = work / "val2.txt"
        val2.write_text("pack my box with five dozen liquor jugs\n" * 32, encoding="utf-8")
        val2_record = {"name": "val2", "sha256": sha256_file(val2), "bytes": val2.stat().st_size}
        oscar = make_tiny_checkpoint(binary, work, "oscar", d_model=32, steps=9)
        bpc_map[sha256_file(better)] = {"bpc": 2.0, "domains": {"val": 2.0, "val2": 2.0}}
        bpc_map[sha256_file(oscar)] = {"bpc": 1.8, "domains": {"val": 1.0, "val2": 2.6}}
        env_map.write_text(json.dumps(bpc_map), encoding="utf-8")
        t4 = work / "t4"
        write_manifest(t4, "grokbot", oscar, 1.8, [val_record, val2_record])
        (t4 / "val").mkdir(parents=True)
        shutil.copy2(val, t4 / f"val/{val_sha}.txt")
        shutil.copy2(val2, t4 / f"val/{sha256_file(val2)}.txt")
        local4 = work / "local4"
        local4.mkdir()
        shutil.copy2(better, local4 / "wubu.best.wubu")
        proc = run_sync(t4, "hermes", local4, [val, val2], fake_bin, env_map,
                        extra_env={"WUBU_PEER_SYNC_TOLERANCE": "0.05"})
        check(proc.returncode == 0, "domain-regression: sync exits 0")
        check(not (local4 / "peer_adopt.wubu").exists(),
              "domain-regression: peer is not adopted")
        res4 = json.loads((local4 / "peer_sync_result.json").read_text())
        att4 = [a for a in res4["attempts"] if a["peer"] == "grokbot"]
        check(att4 and "domain_regression" in att4[0]["reason"],
              "domain-regression: rejection names the regressed domain")

        # ---------------------------------------------------------------- #
        # 5. corrupt peer checkpoint (sha mismatch)
        # ---------------------------------------------------------------- #
        t5 = work / "t5"
        write_manifest(t5, "grokbot", better, 2.0, [val_record])
        (t5 / "val").mkdir(parents=True)
        shutil.copy2(val, t5 / f"val/{val_sha}.txt")
        (t5 / "peers" / "grokbot" / "wubu.best.wubu").write_bytes(b"not a checkpoint")
        local5 = work / "local5"
        local5.mkdir()
        shutil.copy2(worse, local5 / "wubu.best.wubu")
        proc = run_sync(t5, "hermes", local5, val, fake_bin, env_map)
        check(proc.returncode == 0, "corrupt: sync exits 0")
        check(not (local5 / "peer_adopt.wubu").exists(),
              "corrupt: corrupted checkpoint is never adopted")
        res5 = json.loads((local5 / "peer_sync_result.json").read_text())
        check(res5["attempts"] and res5["attempts"][0]["reason"] == "sha256_mismatch",
              "corrupt: rejected with sha256_mismatch")

        # ---------------------------------------------------------------- #
        # 6. incompatible checkpoint geometry
        # ---------------------------------------------------------------- #
        t6 = work / "t6"
        write_manifest(t6, "grokbot", other_shape, 1.5, [val_record])
        (t6 / "val").mkdir(parents=True)
        shutil.copy2(val, t6 / f"val/{val_sha}.txt")
        local6 = work / "local6"
        local6.mkdir()
        shutil.copy2(better, local6 / "wubu.best.wubu")
        proc = run_sync(t6, "hermes", local6, val, fake_bin, env_map)
        check(proc.returncode == 0, "incompatible: sync exits 0")
        check(not (local6 / "peer_adopt.wubu").exists(),
              "incompatible: shape-mismatched checkpoint is not adopted")
        res6 = json.loads((local6 / "peer_sync_result.json").read_text())
        check(res6["attempts"] and res6["attempts"][0]["reason"].startswith("incompatible:"),
              "incompatible: rejected with a geometry reason")

        # ---------------------------------------------------------------- #
        # 6b. NaN + width-mismatched peer rejected before evaluation
        # ---------------------------------------------------------------- #
        sys.path.insert(0, str(REPO_ROOT))
        from scripts import wubu_universal_merge as universal_merge

        nan_wide = work / "other_shape_nan.wubu"
        container = universal_merge._parse_container(other_shape)
        payloads = []
        corrupted = False
        for tensor_name, nel, data in container["tensors"]:
            if tensor_name == "tok_emb" and not corrupted:
                buf = bytearray(data)
                buf[0:4] = struct.pack("<f", float("nan"))
                data = bytes(buf)
                corrupted = True
            payloads.append((tensor_name, nel, data))
        nan_wide.write_bytes(universal_merge._encode_checkpoint(
            container, payloads,
            step=container["step"],
            tokens_seen=container["tokens_seen"],
            best_val_bpc=container["best_val_bpc"],
            last_train_loss=container["last_train_loss"]))
        bpc_map[sha256_file(nan_wide)] = {"bpc": 1.0, "domains": {"val": 1.0}}
        env_map.write_text(json.dumps(bpc_map), encoding="utf-8")
        t6b = work / "t6b"
        write_manifest(t6b, "grokbot", nan_wide, 1.0, [val_record])
        (t6b / "val").mkdir(parents=True)
        shutil.copy2(val, t6b / f"val/{val_sha}.txt")
        local6b = work / "local6b"
        local6b.mkdir()
        shutil.copy2(better, local6b / "wubu.best.wubu")
        proc = run_sync(t6b, "hermes", local6b, val, fake_bin, env_map)
        check(proc.returncode == 0, "nan-peer: sync exits 0")
        check(not (local6b / "peer_adopt.wubu").exists(),
              "nan-peer: invalid checkpoint is not adopted")
        res6b = json.loads((local6b / "peer_sync_result.json").read_text())
        att6b = [a for a in res6b["attempts"] if a["peer"] == "grokbot"]
        check(att6b and "nan_tensor" in att6b[0]["reason"],
              "nan-peer: rejected with nan_tensor reason")
        check(att6b and "merge_required" not in att6b[0],
              "nan-peer: invalid checkpoint is not treated as shape-only")
        check(att6b and "local_bpc" not in att6b[0],
              "nan-peer: invalid checkpoint is never evaluated")

        # ---------------------------------------------------------------- #
        # 7. outer merge path (existing aether_outer helper, fake binary here)
        # ---------------------------------------------------------------- #
        t7 = work / "t7"
        shared_base = sha256_file(base)
        grok_ckpt = make_tiny_checkpoint(binary, work, "grok_merge", d_model=32, steps=11)
        hermes_ckpt = make_tiny_checkpoint(binary, work, "hermes_merge", d_model=32, steps=13)
        bpc_map[sha256_file(grok_ckpt)] = {"bpc": 2.2, "domains": {"val": 2.2}}
        bpc_map[sha256_file(hermes_ckpt)] = {"bpc": 2.0, "domains": {"val": 2.0}}
        bpc_map[sha256_file(merged_src)] = {"bpc": 1.8, "domains": {"val": 1.8}}
        env_map.write_text(json.dumps(bpc_map), encoding="utf-8")
        write_manifest(t7, "grokbot", grok_ckpt, 2.2, [val_record], base_sha=shared_base)
        (t7 / "val").mkdir(parents=True)
        shutil.copy2(val, t7 / f"val/{val_sha}.txt")
        local7 = work / "local7"
        local7.mkdir()
        shutil.copy2(hermes_ckpt, local7 / "wubu.best.wubu")
        (local7 / "peer_sync_state.json").write_text(json.dumps({
            "base_sha256": shared_base,
            "lineage": [shared_base, sha256_file(hermes_ckpt)],
        }), encoding="utf-8")
        fake_outer = work / "fake_outer.py"
        fake_outer.write_text(r'''#!/usr/bin/env python3
import json, os, shutil, sys
args = sys.argv[1:]
out = args[args.index("--out") + 1]
shutil.copy2(os.environ["FAKE_OUTER_SOURCE"], out)
if "--json-out" in args:
    with open(args[args.index("--json-out") + 1], "w", encoding="utf-8") as handle:
        json.dump({"accepted": 1, "rejected_count": 0}, handle)
''', encoding="utf-8")
        fake_outer.chmod(fake_outer.stat().st_mode | stat.S_IEXEC)
        proc = run_sync(t7, "hermes", local7, val, fake_bin, env_map,
                        extra_env={"WUBU_PEER_SYNC_OUTER_BIN": str(fake_outer),
                                   "FAKE_OUTER_SOURCE": str(merged_src)})
        check(proc.returncode == 0, "merge: sync exits 0")
        adopt7 = local7 / "peer_adopt.wubu"
        check(adopt7.is_file() and sha256_file(adopt7) == sha256_file(merged_src),
              "merge: accepted outer merge written to peer_adopt.wubu")
        res7 = json.loads((local7 / "peer_sync_result.json").read_text())
        check(res7["adopted"] and res7["adopted"]["mode"] == "merge",
              "merge: result records merge adoption")

        print(f"\n{ PASSED } passed, { FAILED } failed")
        return 0 if FAILED == 0 else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
