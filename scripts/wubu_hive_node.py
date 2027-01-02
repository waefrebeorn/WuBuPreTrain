#!/usr/bin/env python3
"""WuBuHive node runner -- one cycle of the two-machine training hive.

Both machines (the RTX 5050 laptop running WuBuHermes and the cloud CPU
helper) run the exact same command:

    bash scripts/wubu_hive_node.sh --node NAME [--repo OWNER/REPO] [--once]

Each cycle:

1. discover every ``peers/*/`` checkpoint and validation file in the hub
   (a Hugging Face model repo, or a local directory standing in for one),
2. score every checkpoint on the union of all validation sets,
3. merge same-shape peers through ``wubu_aether_outer`` (DiLoCo outer step),
   and different-shape peers through ``scripts/wubu_universal_merge.py``
   when that tool exists,
4. continue training the best checkpoint with ``--gpu-backend auto`` on the
   daemon's streaming Parquet mix with a node-specific data offset and a
   RAM-resident replay store sized from free memory,
5. publish ``peers/NAME/wubu.wubu`` plus ``manifest.json`` only after a
   verified BPC improvement on the shared validation union.

Hub access:
* ``--local-dir``: use a local directory in place of Hugging Face (tests).
* ``huggingface_hub`` when installed.
* otherwise the Hub commit API (A/B from base64 or the Git-LFS batch upload
  protocol) via stdlib ``urllib``.

The Hugging Face token is read only from ``HF_TOKEN`` or the standard
``~/.cache/huggingface/token`` file, fresh on every call, and never logged.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (REPO_ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

HF_ENDPOINT = "https://huggingface.co"
WUBU_MAGIC = b"WUBUWUBU"
CKPT_HEADER_FMT = "<8sIIQQddQ"
CKPT_HEADER_SIZE = struct.calcsize(CKPT_HEADER_FMT)
KV_U32 = 1
KV_F32 = 2
KV_F64 = 3
KV_STR = 4
KV_U64 = 5
KV_F32_ARR = 6
SHAPE_KEYS = (
    "n_layers", "d_model", "n_heads", "d_ff", "vocab_size", "ctx_len",
    "n_loops", "mla_rank", "ssm_mask", "euclidean_mode", "patch_size",
)
LFS_UPLOAD_THRESHOLD = 1 << 20
DEFAULT_TOKEN_FILE = Path("~/.cache/huggingface/token").expanduser()


# --------------------------------------------------------------------------
# Token + checkpoint header helpers
# --------------------------------------------------------------------------

def find_hf_token(token_file: str | None = None) -> str:
    """Return the Hub token from HF_TOKEN or the standard token file only."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    path = Path(token_file).expanduser() if token_file else DEFAULT_TOKEN_FILE
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Shard transport (ARCHITECTURE.md "Model Shard Distribution")
# --------------------------------------------------------------------------
# The Merkle math is the owner's WuBuCore PennyChain scheme: leaf hashes are
# lowercase hex, a pair is sha256(hex_left || hex_right), odd nodes promote and
# an empty tree roots to sha256("empty").  The C helper in src/wubu_ckpt_shard.c
# implements the identical tree; the Python copy is used for proof checks and
# for verification when no binary is available.

SHARD_SCHEME = "wubu.ckpt.shard.manifest"
DEFAULT_SHARD_BYTES = 64 * 1024 * 1024


def shard_hash_pair(left: str, right: str) -> str:
    return hashlib.sha256((left + right).encode("ascii")).hexdigest()


def shard_merkle_root(leaf_hex: list[str]) -> str:
    if not leaf_hex:
        return hashlib.sha256(b"empty").hexdigest()
    level = list(leaf_hex)
    while len(level) > 1:
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(shard_hash_pair(level[i], level[i + 1]))
            else:
                nxt.append(level[i])
        level = nxt
    return level[0]


def shard_merkle_proof(leaf_hex: list[str], index: int) -> list[dict[str, str]]:
    level = list(leaf_hex)
    idx = index
    proof: list[dict[str, str]] = []
    while len(level) > 1:
        has_sibling = (idx % 2 == 0 and idx + 1 < len(level)) or (idx % 2 == 1)
        if has_sibling:
            sibling = idx ^ 1
            proof.append({"side": "R" if idx % 2 == 0 else "L",
                          "hash": level[sibling]})
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(shard_hash_pair(level[i], level[i + 1]))
            else:
                nxt.append(level[i])
        level = nxt
        idx //= 2
    return proof


def shard_verify_proof(leaf_hex: str, index: int, count: int,
                       proof: list[dict[str, str]], root_hex: str) -> bool:
    if count <= 0 or index < 0 or index >= count or not isinstance(proof, list):
        return False
    if len(leaf_hex) != 64 or len(root_hex) != 64:
        return False
    cur = leaf_hex
    n = count
    idx = index
    used = 0
    while n > 1:
        has_sibling = (idx % 2 == 0 and idx + 1 < n) or (idx % 2 == 1)
        if has_sibling:
            if used >= len(proof):
                return False
            step = proof[used]
            if not isinstance(step, dict):
                return False
            sib = str(step.get("hash", ""))
            side = str(step.get("side", ""))
            if len(sib) != 64 or side not in ("L", "R"):
                return False
            cur = shard_hash_pair(cur, sib) if side == "R" else shard_hash_pair(sib, cur)
            used += 1
        n = (n + 1) // 2
        idx //= 2
    return used == len(proof) and cur == root_hex


def manifest_has_shards(manifest: Any) -> bool:
    return isinstance(manifest, dict) and isinstance(manifest.get("shards"), list) \
        and len(manifest["shards"]) > 0


def verify_manifest_shards(manifest: dict[str, Any]) -> bool:
    """Validate the ordered shard list, Merkle root and every leaf proof."""
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        return False
    count = int(manifest.get("shard_count", len(shards)))
    root = str(manifest.get("shard_merkle_root", ""))
    if count != len(shards) or len(root) != 64:
        return False
    leaves: list[str] = []
    for i, shard in enumerate(shards):
        if not isinstance(shard, dict):
            return False
        if int(shard.get("index", i)) != i:
            return False
        sha = str(shard.get("sha256", ""))
        if len(sha) != 64:
            return False
        leaves.append(sha)
    if shard_merkle_root(leaves) != root:
        return False
    for i, shard in enumerate(shards):
        proof = shard.get("proof")
        if not isinstance(proof, list) or not proof:
            return False
        if not shard_verify_proof(str(shard["sha256"]), i, count, proof, root):
            return False
    return True


def run_shard_verify(binary: str | os.PathLike[str],
                     manifest_path: str | os.PathLike[str],
                     shard_dir: str | os.PathLike[str],
                     out_path: str | os.PathLike[str]) -> tuple[bool, str]:
    """Run the C11 shard verifier; fail closed when the binary is missing."""
    if not binary or not os.path.isfile(str(binary)):
        return False, f"wubu shard verifier binary missing: {binary}"
    cmd = [str(binary), "--shard-verify", str(manifest_path),
           "--shard-dir", str(shard_dir), "--shard-out", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def run_shard_split(binary: str | os.PathLike[str], checkpoint: str,
                    shard_bytes: int, shard_dir: Path,
                    manifest_path: Path) -> dict[str, Any] | None:
    """Split a checkpoint with the C11 helper and return its shard manifest."""
    if not binary or not os.path.isfile(str(binary)):
        return None
    shard_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(binary), "--shard-split", checkpoint,
           "--shard-bytes", str(shard_bytes),
           "--shard-dir", str(shard_dir),
           "--shard-manifest", str(manifest_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_ckpt_header(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read only the self-describing KV header (no tensor payload)."""
    with open(path, "rb") as handle:
        raw = handle.read(CKPT_HEADER_SIZE)
        if len(raw) < CKPT_HEADER_SIZE:
            raise ValueError(f"checkpoint too small: {path}")
        (magic, n_kv, n_tensors, step, tokens_seen,
         best_val_bpc, last_train_loss, _cksum) = struct.unpack(CKPT_HEADER_FMT, raw)
        if magic != WUBU_MAGIC:
            raise ValueError(f"bad checkpoint magic in {path}")
        if n_tensors == 0:
            raise ValueError(f"empty checkpoint: {path}")
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            head = handle.read(4)
            if len(head) < 4:
                break
            (klen,) = struct.unpack("<I", head)
            key = handle.read(klen).decode("utf-8", errors="replace")
            meta = handle.read(8)
            if len(meta) < 8:
                break
            vtype, vlen = struct.unpack("<II", meta)
            value = handle.read(vlen)
            if len(value) < vlen:
                break
            if vtype == KV_U32 and vlen == 4:
                kv[key] = struct.unpack("<I", value)[0]
            elif vtype == KV_F32 and vlen == 4:
                kv[key] = struct.unpack("<f", value)[0]
            elif vtype == KV_F64 and vlen == 8:
                kv[key] = struct.unpack("<d", value)[0]
            elif vtype == KV_U64 and vlen == 8:
                kv[key] = struct.unpack("<Q", value)[0]
            elif vtype == KV_STR:
                kv[key] = value.decode("utf-8", errors="replace")
            elif vtype == KV_F32_ARR:
                kv[key] = vlen
            else:
                kv[key] = f"<type={vtype},len={vlen}>"
    return {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_bpc": float(best_val_bpc),
        "last_train_loss": float(last_train_loss),
        "n_tensors": int(n_tensors),
        "kv": kv,
    }


def checkpoint_shape(path: str | os.PathLike[str]) -> str:
    """Canonical shape signature for cross-peer merge routing."""
    try:
        header = _read_ckpt_header(path)
    except (OSError, ValueError):
        return "unknown"
    kv = header["kv"]
    parts = [f"{key}={kv.get(key)}" for key in SHAPE_KEYS if key in kv]
    return "|".join(parts) if parts else "unknown"


def checkpoint_meta(path: str | os.PathLike[str]) -> dict[str, Any]:
    try:
        header = _read_ckpt_header(path)
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}
    kv = header["kv"]
    return {
        "step": header["step"],
        "tokens_seen": header["tokens_seen"],
        "header_best_val_bpc": header["best_val_bpc"],
        "n_tensors": header["n_tensors"],
        "n_layers": kv.get("n_layers"),
        "d_model": kv.get("d_model"),
        "n_heads": kv.get("n_heads"),
        "d_ff": kv.get("d_ff"),
        "vocab_size": kv.get("vocab_size"),
        "ctx_len": kv.get("ctx_len"),
        "shape": checkpoint_shape(path),
        "bytes": os.path.getsize(path),
        "sha256": sha256_file(path),
    }


# --------------------------------------------------------------------------
# Hub backends (local directory / huggingface_hub / stdlib commit API)
# --------------------------------------------------------------------------

class HiveHubError(RuntimeError):
    pass


class HiveHub:
    """Key/value hub rooted at a local directory or a Hugging Face repo."""

    def __init__(self, repo: str, local_dir: str | None = None,
                 token: str | None = None, endpoint: str = HF_ENDPOINT):
        self.repo = repo
        self.local_dir = Path(local_dir).resolve() if local_dir else None
        self.endpoint = endpoint.rstrip("/")
        self._explicit_token = token
        self._hf = None
        if self.local_dir is None:
            try:
                from huggingface_hub import HfApi  # type: ignore
                self._hf = HfApi(endpoint=self.endpoint, token=self._token_or_none())
            except Exception:
                self._hf = None

    def _tok(self) -> str:
        token = self._explicit_token or find_hf_token()
        if not token:
            raise HiveHubError(
                "missing Hugging Face token: set HF_TOKEN or ~/.cache/huggingface/token"
            )
        return token

    def _token_or_none(self) -> str | None:
        token = self._explicit_token or find_hf_token()
        return token or None

    def _open(self, request: urllib.request.Request, timeout: float = 120.0):
        return urllib.request.urlopen(request, timeout=timeout)

    def kind(self) -> str:
        if self.local_dir is not None:
            return "local"
        if self._hf is not None:
            return "huggingface_hub"
        return "hf_http"

    # -- listing ----------------------------------------------------------
    def list_keys(self, prefix: str = "peers/") -> list[str]:
        if self.local_dir is not None:
            base = self.local_dir / prefix.rstrip("/") if prefix else self.local_dir
            if not base.exists():
                return []
            keys = [str(path.relative_to(self.local_dir))
                    for path in base.rglob("*") if path.is_file()]
            return sorted(keys)
        if self._hf is not None:
            try:
                files = self._hf.list_repo_files(repo_id=self.repo)
            except Exception as exc:
                raise HiveHubError(f"HF list_repo_files failed: {exc}") from exc
            return sorted(f for f in files if f.startswith(prefix))
        url = (f"{self.endpoint}/api/models/{self.repo}/tree/main"
               f"?recursive=true&expand=false")
        if prefix:
            url += "&path=" + urllib.parse.quote(prefix.split("/")[0])
        keys: list[str] = []
        cursor: str | None = None
        while True:
            page_url = url + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
            request = urllib.request.Request(
                page_url, headers={"Authorization": f"Bearer {self._tok()}"})
            try:
                with self._open(request) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return []
                raise HiveHubError(f"HF list failed: HTTP {exc.code}") from None
            except urllib.error.URLError as exc:
                raise HiveHubError(f"HF list failed: {exc.reason}") from None
            if isinstance(payload, dict):
                items = payload.get("files") or payload.get("tree") or []
                cursor = payload.get("nextCursor") or payload.get("cursor")
            else:
                items = payload
                cursor = None
            for item in items:
                if isinstance(item, dict) and item.get("type") == "file" and item.get("path"):
                    keys.append(str(item["path"]))
            if not cursor or not isinstance(payload, dict):
                break
        return sorted({k for k in keys if k.startswith(prefix)})

    # -- download ---------------------------------------------------------
    def get_bytes(self, key: str) -> bytes | None:
        if self.local_dir is not None:
            path = self.local_dir / key
            return path.read_bytes() if path.is_file() else None
        if self._hf is not None:
            try:
                return self._hf.hf_hub_download(
                    repo_id=self.repo, filename=key, repo_type="model")
            except Exception:
                return None
        url = f"{self.endpoint}/{self.repo}/resolve/main/{urllib.parse.quote(key)}"
        request = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {self._tok()}"})
        try:
            with self._open(request) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise HiveHubError(f"HF download failed for {key}: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise HiveHubError(f"HF download failed for {key}: {exc.reason}") from None

    def download_file(self, key: str, dest: Path) -> bool:
        """Download one key to ``dest`` (atomic)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.local_dir is not None:
            src = self.local_dir / key
            if not src.is_file():
                return False
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
            return True
        if self._hf is not None:
            try:
                cached = self._hf.hf_hub_download(
                    repo_id=self.repo, filename=key, repo_type="model")
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                shutil.copyfile(cached, tmp)
                os.replace(tmp, dest)
                return True
            except Exception:
                return False
        data = self.get_bytes(key)
        if data is None:
            return False
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return True

    # -- upload -----------------------------------------------------------
    def put_file(self, key: str, src: str | os.PathLike[str], message: str = "") -> None:
        src = Path(src)
        if self.local_dir is not None:
            dest = self.local_dir / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
            return
        if self._hf is not None:
            self._hf.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=key,
                repo_id=self.repo,
                repo_type="model",
                commit_message=message or f"wubu hive: publish {key}",
                token=self._tok(),
            )
            return
        self._put_file_stdio(key, src, message or f"wubu hive: publish {key}")

    def _put_file_stdio(self, key: str, src: Path, message: str) -> None:
        size = src.stat().st_size
        if size >= LFS_UPLOAD_THRESHOLD:
            self._put_lfs_file(key, src, message)
            return
        payload = base64.b64encode(src.read_bytes()).decode("ascii")
        body = [
            json.dumps({"key": "header", "value": {"summary": message, "description": ""}}) + "\n",
            json.dumps({"key": "file", "value": {"path": key, "encoding": "base64",
                                                  "content": payload}}) + "\n",
        ]
        self._commit_ndjson(body, message)

    def _put_lfs_file(self, key: str, src: Path, message: str) -> None:
        """Git-LFS batch upload + NDJSON ``lfsFile`` commit (no deps)."""
        token = self._tok()
        data = src.read_bytes()
        oid = hashlib.sha256(data).hexdigest()
        size = len(data)
        batch_url = f"{self.endpoint}/{self.repo}.git/info/lfs/objects/batch"
        batch_body = json.dumps({
            "operation": "upload",
            "transfers": ["basic"],
            "objects": [{"oid": oid, "size": size}],
        }).encode("utf-8")
        request = urllib.request.Request(
            batch_url, data=batch_body, method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.git-lfs+json",
                "Content-Type": "application/vnd.git-lfs+json",
            })
        try:
            with self._open(request) as response:
                batch = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise HiveHubError(f"LFS batch failed: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise HiveHubError(f"LFS batch failed: {exc.reason}") from None
        objects = batch.get("objects") if isinstance(batch, dict) else None
        if not objects:
            raise HiveHubError("LFS batch returned no objects")
        obj = objects[0]
        actions = obj.get("actions") or {}
        upload = actions.get("upload")
        if upload:
            headers = dict(upload.get("headers") or {})
            headers.setdefault("Content-Type", "application/octet-stream")
            put = urllib.request.Request(
                upload["href"], data=data, method="PUT", headers=headers)
            try:
                with self._open(put) as response:
                    response.read()
            except urllib.error.HTTPError as exc:
                raise HiveHubError(f"LFS upload failed: HTTP {exc.code}") from None
            except urllib.error.URLError as exc:
                raise HiveHubError(f"LFS upload failed: {exc.reason}") from None
        body = [
            json.dumps({"key": "header", "value": {"summary": message, "description": ""}}) + "\n",
            json.dumps({"key": "lfsFile", "value": {"path": key, "oid": oid, "size": size}}) + "\n",
        ]
        self._commit_ndjson(body, message)

    def _commit_ndjson(self, body: list[str], message: str) -> None:
        token = self._tok()
        url = f"{self.endpoint}/api/models/{self.repo}/commit/main"
        request = urllib.request.Request(
            url, data="".join(body).encode("utf-8"), method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/x-ndjson",
                "X-HF-Commit-Message": message,
            })
        try:
            with self._open(request) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            raise HiveHubError(f"HF commit failed: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise HiveHubError(f"HF commit failed: {exc.reason}") from None


# --------------------------------------------------------------------------
# Peer discovery, validation union, scoring
# --------------------------------------------------------------------------

def _peer_name(key: str) -> str | None:
    parts = Path(key).parts
    if len(parts) >= 3 and parts[0] == "peers":
        return parts[1]
    return None


def discover_peer_keys(keys: Iterable[str]) -> dict[str, dict[str, list[str]]]:
    """Group hub keys into per-peer checkpoints / validations / manifests / shards."""
    peers: dict[str, dict[str, list[str]]] = {}
    for key in keys:
        peer = _peer_name(key)
        if peer is None:
            continue
        bucket = peers.setdefault(peer, {"checkpoints": [], "validations": [],
                                          "manifests": [], "shards": []})
        parts = Path(key).parts
        if len(parts) >= 4 and parts[2] == "shards":
            bucket["shards"].append(key)
            continue
        name = Path(key).name.lower()
        if name.endswith(".wubu"):
            bucket["checkpoints"].append(key)
        elif name.endswith(".txt") and "val" in name:
            bucket["validations"].append(key)
        elif name == "manifest.json":
            bucket["manifests"].append(key)
    return peers


def _verified_shard_download(hub: HiveHub, key: str, dest: Path,
                             size: int, sha: str,
                             stats: dict[str, int]) -> bool:
    """Download one shard unless a verified local copy already exists."""
    if dest.is_file():
        try:
            if dest.stat().st_size == size and sha256_file(dest) == sha:
                stats["shards_skipped"] += 1
                stats["bytes_skipped"] += size
                return True
        except OSError:
            pass
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not hub.download_file(key, tmp):
        return False
    ok = False
    try:
        ok = tmp.stat().st_size == size and sha256_file(tmp) == sha
    except OSError:
        ok = False
    if not ok:
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    os.replace(tmp, dest)
    stats["shards_downloaded"] += 1
    stats["bytes_downloaded"] += size
    return True


def fetch_sharded_checkpoint(hub: HiveHub, workdir: Path, manifest: dict[str, Any],
                             manifest_path: Path, peer: str,
                             binary: str | None,
                             stats: dict[str, int]) -> str:
    """Verify and reassemble a sharded checkpoint; resume from verified shards."""
    if not verify_manifest_shards(manifest):
        raise HiveHubError(f"peer {peer}: shard manifest root/proof invalid")
    shard_dir = workdir / "peers" / peer / "shards"
    for shard in manifest["shards"]:
        key = str(shard.get("key", ""))
        if not key:
            raise HiveHubError(f"peer {peer}: shard entry missing key")
        dest = workdir / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not _verified_shard_download(hub, key, dest, int(shard["bytes"]),
                                        str(shard["sha256"]), stats):
            raise HiveHubError(f"peer {peer}: shard rejected {key}")
    checkpoint_key = str(manifest.get("checkpoint_key")
                         or f"peers/{peer}/wubu.wubu")
    out_path = workdir / checkpoint_key
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, message = run_shard_verify(binary, manifest_path, shard_dir, out_path)
    if not ok:
        try:
            out_path.unlink()
        except OSError:
            pass
        raise HiveHubError(f"peer {peer}: C shard verifier rejected: {message}")
    expected = str(manifest.get("file_sha256") or manifest.get("sha256") or "")
    legacy = str(manifest.get("sha256") or "")
    got = sha256_file(out_path)
    if expected and got != expected:
        out_path.unlink(missing_ok=True)
        raise HiveHubError(f"peer {peer}: reassembled sha mismatch {got} != {expected}")
    if legacy and got != legacy:
        out_path.unlink(missing_ok=True)
        raise HiveHubError(f"peer {peer}: unsharded manifest sha mismatch")
    return str(out_path)


def fetch_peers(hub: HiveHub, workdir: Path,
                binary: str | None = None) -> dict[str, dict[str, Any]]:
    """Download every peer's checkpoints and validation files into workdir."""
    peers = discover_peer_keys(hub.list_keys("peers/"))
    fetched: dict[str, dict[str, Any]] = {}
    if binary is None:
        candidate = REPO_ROOT / "wubu_fast"
        binary = str(candidate) if candidate.is_file() else None
    for name in sorted(peers):
        bucket = peers[name]
        entry: dict[str, Any] = {"checkpoints": [], "validations": [],
                                 "manifest": None, "manifest_path": None,
                                 "shards": {"shards_downloaded": 0,
                                            "shards_skipped": 0,
                                            "bytes_downloaded": 0,
                                            "bytes_skipped": 0}}
        for key in bucket["manifests"]:
            dest = workdir / key
            if hub.download_file(key, dest):
                entry["manifest_path"] = str(dest)
                try:
                    entry["manifest"] = json.loads(dest.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    entry["manifest"] = None
        manifest = entry["manifest"]
        if manifest_has_shards(manifest):
            try:
                ckpt = fetch_sharded_checkpoint(
                    hub, workdir, manifest, Path(entry["manifest_path"]), name,
                    binary, entry["shards"])
                entry["checkpoints"].append(
                    {"key": str(manifest.get("checkpoint_key")
                                or f"peers/{name}/wubu.wubu"),
                     "path": ckpt, "peer": name, "sharded": True})
            except (HiveHubError, OSError, ValueError) as exc:
                entry["checkpoint_error"] = str(exc)
                print(f"[hive] {exc}", file=sys.stderr)
        else:
            for key in bucket["checkpoints"]:
                dest = workdir / key
                if hub.download_file(key, dest):
                    entry["checkpoints"].append({"key": key, "path": str(dest), "peer": name})
        for key in bucket["validations"]:
            dest = workdir / key
            if hub.download_file(key, dest):
                entry["validations"].append({"key": key, "path": str(dest), "peer": name})
        fetched[name] = entry
    return fetched


def build_union_validation(fetched: dict[str, dict[str, Any]],
                           workdir: Path,
                           local_val_paths: Iterable[str] = ()) -> tuple[Path, list[tuple[str, str]]]:
    """Concatenate every distinct validation set into one union file.

    Returns ``(union_path, domains)`` where ``domains`` is a list of
    ``(domain_name, path)`` for per-domain BPC reporting.
    """
    seen_hashes: set[str] = set()
    domains: list[tuple[str, str]] = []
    pieces: list[bytes] = []
    candidates: list[tuple[str, str]] = []
    for peer, entry in sorted(fetched.items()):
        for item in entry["validations"]:
            candidates.append((f"{peer}_{Path(item['key']).stem}", item["path"]))
    for path in local_val_paths:
        if os.path.isfile(path):
            candidates.append((f"local_{Path(path).stem}", path))
    for name, path in candidates:
        try:
            data = Path(path).read_bytes()
        except OSError:
            continue
        if not data.strip():
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        domains.append((name, path))
        pieces.append(data)
        if not data.endswith(b"\n"):
            pieces.append(b"\n")
    union_path = workdir / "union_val.txt"
    union_path.write_bytes(b"\n".join(pieces) if pieces else b"")
    return union_path, domains


def parse_eval_output(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {"bpc": None, "loss": None, "ppl": None,
                              "tokens": None, "domains": {}}
    overall = re.search(
        r"OVERALL val\s*\((\d+) tok\):\s*loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)",
        text)
    if overall:
        result["tokens"] = int(overall.group(1))
        result["loss"] = float(overall.group(2))
        result["bpc"] = float(overall.group(3))
    for match in re.finditer(
            r"domain\s+(\S+)\s*\((\d+) tok\):\s*loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)",
            text):
        result["domains"][match.group(1)] = {
            "tokens": int(match.group(2)),
            "loss": float(match.group(3)),
            "bpc": float(match.group(4)),
        }
    ppl = re.search(r"BPC=[0-9.eE+-]+\s+PPL=([0-9.eE+-]+)", text)
    if ppl:
        result["ppl"] = float(ppl.group(1))
    return result


def score_checkpoint(binary: str, checkpoint: str, union_val: str,
                     domains: list[tuple[str, str]],
                     timeout: float = 1800.0) -> dict[str, Any]:
    """Score one checkpoint on the union validation set + per-domain BPC."""
    cmd = [binary, "--eval", checkpoint, "--val", union_val]
    if domains:
        cmd += ["--val-domains", ",".join(f"{name}:{path}" for name, path in domains)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": "eval timeout", "bpc": None, "domains": {}}
    except OSError as exc:
        return {"error": f"eval exec failed: {exc}", "bpc": None, "domains": {}}
    scored = parse_eval_output(proc.stdout + proc.stderr)
    scored["returncode"] = proc.returncode
    if scored["bpc"] is None and proc.returncode != 0:
        scored["error"] = (proc.stderr or proc.stdout)[-400:]
    meta = checkpoint_meta(checkpoint)
    scored.update({k: v for k, v in meta.items() if k not in scored})
    scored["checkpoint"] = checkpoint
    return scored


def clear_domain_entries(score: dict[str, Any]) -> dict[str, Any]:
    """Drop per-domain detail when serialising compact manifests."""
    return {k: v for k, v in score.items() if k != "domains"} | {
        "per_domain_bpc": {name: det["bpc"] for name, det in score.get("domains", {}).items()}
    }


# --------------------------------------------------------------------------
# Merge routing
# --------------------------------------------------------------------------

def group_by_shape(scored: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in scored:
        if item.get("bpc") is None:
            continue
        groups.setdefault(item.get("shape") or "unknown", []).append(item)
    return groups


def try_merge_same_shape(repo_root: Path, best: dict[str, Any],
                         peers: list[dict[str, Any]],
                         out_path: Path,
                         blend_mode: str = "einstein",
                         blend_alpha: float = 0.5) -> dict[str, Any] | None:
    """Merge same-shape peer checkpoints via tools/gpu_cluster/outer.py.

    The parameter blend is the geodesic/Einstein midpoint at weight alpha on
    the peer (docs/GEODESIC_CHECKPOINT_MIDPOINT.md); ``blend_mode=arithmetic``
    is the matched Euclidean control arm.
    """
    if not peers:
        return None
    outer_bin = repo_root / "wubu_aether_outer"
    if not outer_bin.is_file():
        return None
    try:
        from tools.gpu_cluster.outer import run_outer
        from tools.gpu_cluster.protocol import OuterSpec
    except Exception:
        return None
    deltas = [{"path": p["checkpoint"], "weight": 1.0, "staleness": 0.0}
              for p in peers if p["checkpoint"] != best["checkpoint"]]
    if not deltas:
        return None
    try:
        report = run_outer(
            outer_bin,
            base_path=best["checkpoint"],
            deltas=deltas,
            out_path=out_path,
            outer=OuterSpec(blend_mode=blend_mode, blend_alpha=blend_alpha),
            step_add=0,
            tokens_add=0,
            round_id=1,
            best_val_bpc=best.get("bpc"),
        )
    except Exception:
        return None
    if not out_path.is_file():
        return None
    return report


def try_merge_universal(repo_root: Path, best: dict[str, Any],
                        peers: list[dict[str, Any]],
                        out_path: Path) -> bool:
    """Route different-shape peers through wubu_universal_merge.py if present."""
    script = repo_root / "scripts" / "wubu_universal_merge.py"
    if not script.is_file() or not peers:
        return False
    donor = peers[0]["checkpoint"]
    cmd = [sys.executable, str(script), "--base", best["checkpoint"],
           "--donor", donor, "--out", str(out_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and out_path.is_file()


# --------------------------------------------------------------------------
# RAM-resident replay store + streaming Parquet mix
# --------------------------------------------------------------------------

def ram_available_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError):
        return 0


def replay_store_size(available: int, fraction: float = 0.25,
                      cap_bytes: int = 256 * 1024 * 1024,
                      floor_bytes: int = 1 * 1024 * 1024) -> int:
    if available <= 0:
        return floor_bytes
    size = int(available * fraction)
    size = min(size, cap_bytes)
    return max(size, min(floor_bytes, available))


def hive_replay_sources(repo_root: Path, train_file: str = "") -> list[str]:
    """Return non-empty training-only replay sources; validation is never replayed."""
    sources: list[str] = []
    local_replay = repo_root / "data" / "wubu_train.txt"
    if local_replay.is_file() and local_replay.stat().st_size > 0:
        sources.append(str(local_replay))
    if train_file and os.path.isfile(train_file) and os.path.getsize(train_file) > 0:
        sources.append(str(train_file))
    return sources


def build_ram_replay_store(node: str, sources: Iterable[str], budget_bytes: int,
                           ram_dir: str = "/dev/shm") -> Path:
    """Write a RAM-resident replay corpus sized from free memory.

    Raises ValueError when no non-empty training source is available instead of
    writing a placeholder into the replay stream.
    """
    base = Path(ram_dir)
    if not base.is_dir() or not os.access(base, os.W_OK):
        base = Path(tempfile.gettempdir())
    dest = base / f"wubu_hive_replay_{node}.txt"
    buffers: list[bytes] = []
    for src in sources:
        try:
            data = Path(src).read_bytes()
        except OSError:
            continue
        if not data.strip():
            continue
        buffers.append(data if data.endswith(b"\n") else data + b"\n")
    tmp = dest.with_suffix(".tmp")
    written = 0
    with open(tmp, "wb") as handle:
        for buf in buffers:
            room = budget_bytes - written
            if room <= 0:
                break
            chunk = buf[:room]
            handle.write(chunk)
            written += len(chunk)
    if written == 0:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise ValueError("no non-empty training replay sources available")
    os.replace(tmp, dest)
    return dest


def default_mix_spec(node_offset: int = 0) -> list[dict[str, Any]]:
    """The daemon's default streaming Parquet mix with a node-specific offset."""
    entries: list[dict[str, Any]] | None = None
    try:
        import hf_omni_catalog as catalog  # type: ignore
        entries = catalog.stream_profile_specs("default")
    except Exception:
        entries = None
    if not entries:
        entries = [
            {"dataset": "HuggingFaceFW/fineweb-edu", "config": "default",
             "split": "train", "field": "text", "weight": 0.40},
            {"dataset": "PleIAs/SYNTH", "config": "default", "split": "train",
             "field": "query+synthetic_reasoning+synthetic_answer", "weight": 0.25},
            {"dataset": "codeparrot/codeparrot-clean", "config": "default",
             "split": "train", "field": "content", "weight": 0.20},
            {"dataset": "open-r1/OpenR1-Math-220k", "config": "default",
             "split": "train", "field": "problem+solution+answer", "weight": 0.15},
        ]
    mix: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        item["offset"] = int(item.get("offset", 0)) + node_offset
        mix.append(item)
    return mix


def node_data_offset(node: str, slots: int = 256, stride_rows: int = 500) -> int:
    """Deterministic per-node row offset (best-effort stream decorrelation).

    The offset is derived from a bounded hash slot, so two nodes normally
    start at different rows. Slots can collide and streams can still overlap:
    this is not a disjoint shard.
    """
    digest = hashlib.sha256(node.encode("utf-8")).hexdigest()
    slot = int(digest[:8], 16) % max(1, slots)
    return slot * max(0, stride_rows)


def vram_param_budget(bytes_per_param: int = 24,
                      fraction: float = 0.6) -> int | None:
    """Physics-growth parameter ceiling from free GPU VRAM (nvidia-smi)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    best_mib = 0
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            best_mib = max(best_mib, int(line))
    if best_mib <= 0:
        return None
    return max(1_000_000, int(best_mib * 1024 * 1024 * fraction / bytes_per_param))


def build_train_commands(repo_root: Path, node: str, start_ckpt: str,
                         out_ckpt: str, mix_path: Path, replay_path: Path,
                         offsets_path: Path, args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """Return (stream_cmd, wubu_cmd) for one training chunk."""
    seed = args.seed if args.seed >= 0 else int(time.time()) % 1000000
    if args.train_file:
        stream_cmd = ["cat", str(args.train_file)]
    else:
        stream_cmd = [
            sys.executable, str(repo_root / "scripts" / "stream_parquet.py"),
            "--mix-spec", str(mix_path),
            "--offsets-file", str(offsets_path),
            "--seed", str(seed),
            "--max-bytes", str(args.max_bytes),
            "--scheduler", args.scheduler,
            "--curriculum-stage", "stable",
            "--replay-file", str(replay_path),
            "--replay-ratio", str(args.replay_ratio),
        ]
        if args.quality_filter:
            stream_cmd.append("--quality-filter")
        if args.dedup:
            stream_cmd.append("--dedup")
        if args.doremi_weights and os.path.isfile(args.doremi_weights):
            stream_cmd += ["--doremi-weights-file", args.doremi_weights]
    wubu_cmd = [
        str(repo_root / "wubu_fast"),
        "--stream-stdin",
        "--resume", start_ckpt,
        "--save", out_ckpt,
        "--save-opt",
        "--steps", str(args.steps),
        "--batch", str(args.batch),
        "--workers", str(args.workers),
        "--lr", str(args.lr),
        "--gpu-backend", args.gpu_backend,
        "--physics-scale", args.physics_scale,
        "--scale-check-every", str(args.scale_check_every),
        "--schedule", "wsd",
        "--wsd-decay-frac", "0",
        "--seed", str(seed),
    ]
    if args.scale_max_params > 0:
        wubu_cmd += ["--scale-max-params", str(args.scale_max_params)]
    else:
        budget = vram_param_budget()
        if budget:
            wubu_cmd += ["--scale-max-params", str(budget)]
    return stream_cmd, wubu_cmd


def run_training(stream_cmd: list[str], wubu_cmd: list[str],
                 log_path: Path, timeout: float = 0.0) -> int:
    """Pipe the streaming corpus into wubu_fast, logging both ends."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        log.write(("\n[hive] stream: " + " ".join(stream_cmd) + "\n").encode())
        log.write(("[hive] train : " + " ".join(wubu_cmd) + "\n").encode())
        log.flush()
        stream = subprocess.Popen(stream_cmd, stdout=subprocess.PIPE, stderr=log)
        try:
            proc = subprocess.run(wubu_cmd, stdin=stream.stdout, stderr=log,
                                  stdout=log, timeout=timeout or None)
        finally:
            if stream.stdout is not None:
                stream.stdout.close()
            try:
                stream.wait(timeout=30)
            except subprocess.TimeoutExpired:
                stream.kill()
        return proc.returncode


def _gpu_failure_hint(log_path: Path) -> str:
    """Return the last line naming a GPU/CUDA failure from the training log."""
    needles = ("cuda", "illegal memory", "sigsegv", "segmentation", "hip", "rocm")
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines[-40:]):
        low = line.lower()
        if any(n in low for n in needles):
            return line.strip()[:200]
    return ""


def run_training_with_gpu_fallback(stream_cmd: list[str], wubu_cmd: list[str],
                                   log_path: Path) -> tuple[int, bool, str]:
    """Run one training chunk, retrying on CPU when a GPU backend fails.

    Returns (rc, used_cpu_fallback, gpu_failure_hint). The retry only happens
    when a non-CPU backend was requested; the failure is always written to the
    log and stderr so a GPU outage is visible instead of silent.
    """
    rc = run_training(stream_cmd, wubu_cmd, log_path)
    if rc == 0 or "--gpu-backend" not in wubu_cmd:
        return rc, False, ""
    idx = wubu_cmd.index("--gpu-backend")
    backend = wubu_cmd[idx + 1] if idx + 1 < len(wubu_cmd) else ""
    if not backend or backend == "cpu":
        return rc, False, ""
    hint = _gpu_failure_hint(log_path)
    message = (f"[hive] GPU training failed rc={rc} backend={backend}"
               + (f" ({hint})" if hint else "")
               + "; retrying on CPU")
    print(message, file=sys.stderr)
    with open(log_path, "ab") as handle:
        handle.write(("\n" + message + "\n").encode())
    cpu_cmd = list(wubu_cmd)
    cpu_cmd[idx + 1] = "cpu"
    return run_training(stream_cmd, cpu_cmd, log_path), True, hint


# --------------------------------------------------------------------------
# Publish
# --------------------------------------------------------------------------

def upload_shards(hub: HiveHub, node: str, checkpoint: str,
                  shard_bytes: int, binary: str | None) -> dict[str, Any]:
    """Split the checkpoint with the C11 helper and upload each shard."""
    if not shard_bytes or shard_bytes <= 0 or not binary:
        return {}
    tmpdir = Path(tempfile.mkdtemp(prefix="wubu_shards_"))
    try:
        split = run_shard_split(binary, checkpoint, shard_bytes, tmpdir,
                                tmpdir / "shard_manifest.json")
        if not split or not isinstance(split.get("shards"), list):
            return {}
        shards: list[dict[str, Any]] = []
        for entry in split["shards"]:
            name = str(entry.get("name", ""))
            if not name:
                return {}
            key = f"peers/{node}/shards/{name}"
            hub.put_file(key, tmpdir / name,
                         message=f"wubu hive: {node} shard {name}")
            shard = dict(entry)
            shard["key"] = key
            shards.append(shard)
        return {
            "shard_scheme": str(split.get("schema", SHARD_SCHEME)),
            "shard_bytes": split.get("shard_bytes"),
            "shard_count": split.get("shard_count"),
            "shard_merkle_root": split.get("shard_merkle_root"),
            "file_sha256": split.get("file_sha256"),
            "shards": shards,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def publish_checkpoint(hub: HiveHub, node: str, checkpoint: str,
                       score: dict[str, Any], union_val: Path,
                       share_val: bool = True,
                       shard_bytes: int = DEFAULT_SHARD_BYTES,
                       binary: str | None = None) -> dict[str, Any]:
    manifest = {
        "schema": "wubu.hive.peer.manifest",
        "node": node,
        "updated_unix": int(time.time()),
        "checkpoint": "wubu.wubu",
        "checkpoint_key": f"peers/{node}/wubu.wubu",
        "bpc": score.get("bpc"),
        "per_domain_bpc": {name: det["bpc"] for name, det in score.get("domains", {}).items()},
        "tokens_seen": score.get("tokens_seen"),
        "step": score.get("step"),
        "shape": score.get("shape"),
        "sha256": score.get("sha256"),
        "bytes": score.get("bytes"),
    }
    if binary is None:
        candidate = REPO_ROOT / "wubu_fast"
        binary = str(candidate) if candidate.is_file() else None
    manifest["file_sha256"] = score.get("sha256") or sha256_file(checkpoint)
    shard_fields = upload_shards(hub, node, checkpoint, shard_bytes, binary)
    manifest.update(shard_fields)
    hub.put_file(f"peers/{node}/wubu.wubu", checkpoint,
                 message=f"wubu hive: {node} bpc={score.get('bpc')}")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        manifest_path = Path(handle.name)
    try:
        hub.put_file(f"peers/{node}/manifest.json", manifest_path,
                     message=f"wubu hive: {node} manifest bpc={score.get('bpc')}")
        if share_val and union_val.is_file():
            hub.put_file(f"peers/{node}/wubu_val.txt", union_val,
                         message=f"wubu hive: {node} validation union")
    finally:
        try:
            manifest_path.unlink()
        except OSError:
            pass
    return manifest


# --------------------------------------------------------------------------
# One hive cycle
# --------------------------------------------------------------------------

def run_cycle(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    binary = str(repo_root / "wubu_fast")
    if not os.path.isfile(binary):
        print(f"[hive] missing binary {binary}; build with make wubu-fast",
              file=sys.stderr)
        return 1
    workdir = Path(args.work_dir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"node": args.node, "hub": None, "peers": {},
                              "best": None, "trained": False, "published": False}

    hub = HiveHub(args.repo, local_dir=args.local_dir, token=args.token)
    report["hub"] = hub.kind()

    fetched = fetch_peers(hub, workdir, binary=binary)
    local_vals = []
    if not args.no_local_val:
        local_vals = [str(repo_root / "data" / name)
                      for name in ("wubu_val.txt", "val_fineweb_edu.txt")]
    union_val, domains = build_union_validation(fetched, workdir, local_vals)
    if not union_val.is_file() or union_val.stat().st_size == 0:
        print("[hive] no validation sets available yet; nothing to score", file=sys.stderr)
        return 2

    scored: list[dict[str, Any]] = []
    for peer, entry in sorted(fetched.items()):
        for item in entry["checkpoints"]:
            score = score_checkpoint(binary, item["path"], str(union_val), domains)
            score["peer"] = peer
            score["hub_key"] = item["key"]
            scored.append(score)
            report["peers"].setdefault(peer, []).append(
                clear_domain_entries(score) | {"checkpoint": item["key"]})

    # Include the node's own last published checkpoint if present locally.
    local_ckpt = workdir / "peers" / args.node / "wubu.wubu"
    if local_ckpt.is_file():
        score = score_checkpoint(binary, str(local_ckpt), str(union_val), domains)
        score["peer"] = args.node
        score["hub_key"] = f"peers/{args.node}/wubu.wubu"
        if not any(s.get("sha256") == score.get("sha256") for s in scored):
            scored.append(score)

    valid = [s for s in scored if s.get("bpc") is not None]
    if not valid:
        print("[hive] no scorable checkpoints found", file=sys.stderr)
        return 3
    valid.sort(key=lambda s: (s["bpc"], -(s.get("tokens_seen") or 0)))
    best = valid[0]
    report["best"] = {
        "checkpoint": best.get("hub_key"),
        "peer": best.get("peer"),
        "bpc": best["bpc"],
        "shape": best.get("shape"),
    }

    # Merge step: same shape through outer.py; different shape through the
    # universal merge tool when it exists. A merged result is adopted only
    # if it strictly improves the union BPC.
    groups = group_by_shape(valid)
    best_shape = best.get("shape") or "unknown"
    same_shape_peers = [s for s in groups.get(best_shape, [])
                        if s["checkpoint"] != best["checkpoint"]]
    merged_path = workdir / "merged.wubu"
    if args.merge and same_shape_peers:
        report["merge"] = {"kind": "outer", "peers": len(same_shape_peers)}
        if try_merge_same_shape(repo_root, best, same_shape_peers, merged_path,
                                blend_mode=args.merge_blend,
                                blend_alpha=args.merge_alpha):
            merged_score = score_checkpoint(binary, str(merged_path), str(union_val), domains)
            report["merge"]["bpc"] = merged_score.get("bpc")
            if merged_score.get("bpc") is not None and merged_score["bpc"] < best["bpc"]:
                best = merged_score | {"peer": f"merge:{args.node}",
                                       "hub_key": str(merged_path)}
                report["best"] = {
                    "checkpoint": best.get("hub_key"),
                    "peer": best.get("peer"),
                    "bpc": best["bpc"],
                    "shape": best.get("shape"),
                    "merge_adopted": True,
                }
    if args.merge:
        for shape, members in groups.items():
            if shape == best_shape or len(members) < 2:
                continue
            if try_merge_universal(repo_root, members[0], members[1:], merged_path):
                merged_score = score_checkpoint(binary, str(merged_path), str(union_val), domains)
                report.setdefault("merge", {})
                report["merge"]["universal_bpc"] = merged_score.get("bpc")
                if merged_score.get("bpc") is not None and merged_score["bpc"] < best["bpc"]:
                    best = merged_score | {"peer": f"universal:{members[0].get('peer')}",
                                           "hub_key": str(merged_path)}
                    report["best"] = {
                        "checkpoint": best.get("hub_key"),
                        "peer": best.get("peer"),
                        "bpc": best["bpc"],
                        "shape": best.get("shape"),
                        "universal_merge_adopted": True,
                    }
                break

    if args.no_train:
        with open(workdir / "cycle_report.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    # Build the streaming mix with this node's own data offset.
    node_offset = args.data_offset if args.data_offset >= 0 else node_data_offset(args.node)
    mix = default_mix_spec(node_offset)
    mix_path = workdir / f"mix_{args.node}.json"
    mix_path.write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")
    offsets_path = workdir / f"parquet_offsets_{args.node}.json"

    available = ram_available_bytes()
    budget = int(args.replay_bytes) if args.replay_bytes > 0 else replay_store_size(
        available, fraction=args.replay_fraction, cap_bytes=args.replay_cap_bytes)
    if args.train_file:
        # build_train_commands pipes the local file directly via `cat` and never
        # reads --replay-file, so building a RAM replay store would be discarded.
        replay_path = workdir / f"replay_{args.node}.txt"
        report["replay"] = {"skipped": "train-file", "path": None,
                            "ram_available": available, "node_offset": node_offset}
    else:
        replay_sources = hive_replay_sources(repo_root)
        if not replay_sources:
            print("[hive] no training replay corpus: provide "
                  f"{repo_root / 'data' / 'wubu_train.txt'} or pass --train-file",
                  file=sys.stderr)
            return 6
        replay_path = build_ram_replay_store(
            args.node, replay_sources, budget, ram_dir=args.ram_dir)
        report["replay"] = {"path": str(replay_path),
                            "bytes": replay_path.stat().st_size,
                            "ram_available": available, "node_offset": node_offset}

    start_ckpt = best["checkpoint"]
    if not os.path.isfile(start_ckpt):
        print(f"[hive] best checkpoint missing on disk: {start_ckpt}", file=sys.stderr)
        return 4
    next_ckpt = workdir / f"train_{args.node}_next.wubu"
    stream_cmd, wubu_cmd = build_train_commands(
        repo_root, args.node, start_ckpt, str(next_ckpt), mix_path, replay_path,
        offsets_path, args)
    log_path = workdir / f"train_{args.node}.log"
    rc, gpu_fallback, gpu_hint = run_training_with_gpu_fallback(
        stream_cmd, wubu_cmd, log_path)
    report["train_rc"] = rc
    report["trained"] = rc == 0 and next_ckpt.is_file()
    if gpu_fallback:
        report["gpu_fallback"] = True
        if gpu_hint:
            report["gpu_failure_hint"] = gpu_hint
    if not report["trained"]:
        with open(workdir / "cycle_report.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
        print(f"[hive] training failed rc={rc}; see {log_path}", file=sys.stderr)
        return 5

    new_score = score_checkpoint(binary, str(next_ckpt), str(union_val), domains)
    report["candidate"] = clear_domain_entries(new_score)
    improved = (new_score.get("bpc") is not None
                and new_score["bpc"] < best["bpc"] - args.min_bpc_delta)
    report["improved"] = bool(improved)
    if improved and not args.no_publish:
        report["published_manifest"] = publish_checkpoint(
            hub, args.node, str(next_ckpt), new_score, union_val,
            share_val=not args.no_share_val,
            shard_bytes=getattr(args, "shard_bytes", DEFAULT_SHARD_BYTES),
            binary=binary)
        report["published"] = True

    with open(workdir / "cycle_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def default_hub_repo() -> str:
    env = os.environ.get("WUBU_HF_REPO", "").strip()
    if env:
        return env
    try:
        return (REPO_ROOT / "config" / "hive_hub_repo").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="WuBuHive node cycle runner")
    ap.add_argument("--node", required=True, help="this node's name under peers/")
    ap.add_argument("--repo", default=default_hub_repo(),
                    help="Hugging Face model repo for the hive hub (WUBU_HF_REPO or config/hive_hub_repo)")
    ap.add_argument("--local-dir", default=os.environ.get("WUBU_HIVE_LOCAL_DIR"),
                    help="local directory standing in for the Hugging Face hub")
    ap.add_argument("--token", default=None, help="override token (defaults to HF_TOKEN/file)")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "checkpoints" / "hive"))
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--no-share-val", action="store_true")
    ap.add_argument("--no-local-val", action="store_true")
    ap.add_argument("--no-merge", dest="merge", action="store_false", default=True)
    ap.add_argument("--train-file", default="", help="pipe a local file instead of parquet")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--max-bytes", type=int, default=4 * 1024 * 1024)
    ap.add_argument("--scheduler", default="drr", choices=("drr", "weighted"))
    ap.add_argument("--quality-filter", dest="quality_filter", action="store_true", default=True)
    ap.add_argument("--no-quality-filter", dest="quality_filter", action="store_false")
    ap.add_argument("--dedup", dest="dedup", action="store_true", default=True)
    ap.add_argument("--no-dedup", dest="dedup", action="store_false")
    ap.add_argument("--replay-ratio", type=float, default=0.5)
    ap.add_argument("--replay-fraction", type=float, default=0.25)
    ap.add_argument("--replay-cap-bytes", type=int, default=256 * 1024 * 1024)
    ap.add_argument("--replay-bytes", type=int, default=0)
    ap.add_argument("--ram-dir", default="/dev/shm")
    ap.add_argument("--data-offset", type=int, default=-1,
                    help="rows offset added to every mix source (default: node hash)")
    ap.add_argument("--gpu-backend", default="auto", choices=("auto", "cpu", "cuda", "rocm"))
    ap.add_argument("--physics-scale", default="grow",
                    choices=("off", "auto", "grow", "shrink"))
    ap.add_argument("--scale-check-every", type=int, default=50)
    ap.add_argument("--scale-max-params", type=int, default=0,
                    help="0 = derive the ceiling from free GPU VRAM")
    ap.add_argument("--doremi-weights", default="")
    ap.add_argument("--min-bpc-delta", type=float, default=0.0)
    ap.add_argument("--merge-blend", dest="merge_blend", default="einstein",
                    choices=("arithmetic", "einstein", "geodesic"),
                    help="same-shape checkpoint blend: geodesic/Einstein midpoint "
                         "(default) or the Euclidean arithmetic control")
    ap.add_argument("--merge-alpha", dest="merge_alpha", type=float, default=0.5,
                    help="weight placed on the peer checkpoint in the blend")
    ap.add_argument("--shard-bytes", type=int, default=DEFAULT_SHARD_BYTES,
                    help="checkpoint shard size in bytes (0 disables shard publish/fetch)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run_cycle(args)


if __name__ == "__main__":
    raise SystemExit(main())
