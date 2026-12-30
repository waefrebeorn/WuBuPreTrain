"""Pluggable transports for cluster state and checkpoint deltas.

Two backends share one logical key layout:

* :class:`LocalDirTransport` -- atomic local-directory keys (used by tests and
  the CPU coordinator host).
* :class:`HuggingFaceRepoTransport` -- a Hugging Face Hub repo as the shared
  key/value store.  The access token is read from an environment variable at
  call time and never written to disk or included in error messages.  One
  account/token is used per provider; no quota-evasion logic exists here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from . import SCHEMA_TRANSPORT
from .protocol import (
    DEFAULT_CHUNK_SIZE,
    atomic_write_bytes,
    atomic_write_json,
    parse_transport_spec,
)


class TransportError(RuntimeError):
    """Base error for transport operations."""


class MissingKey(TransportError):
    """Raised when a requested key does not exist."""


class Transport(ABC):
    kind = "abstract"

    @abstractmethod
    def put_bytes(self, key: str, data: bytes) -> None:
        ...

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        ...

    @abstractmethod
    def exists(self, key: str) -> bool:
        ...

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        ...

    @abstractmethod
    def delete(self, key: str) -> None:
        ...

    def put_json(self, key: str, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        self.put_bytes(key, text.encode("utf-8"))

    def get_json(self, key: str) -> dict[str, Any]:
        try:
            data = self.get_bytes(key)
        except MissingKey as exc:
            raise MissingKey(key) from exc
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise TransportError(f"key {key!r} does not hold a JSON object")
        return parsed

    def put_file(self, key: str, local_path: str | os.PathLike[str]) -> None:
        self.put_bytes(key, Path(local_path).read_bytes())

    def get_file(self, key: str, local_path: str | os.PathLike[str]) -> None:
        data = self.get_bytes(key)
        atomic_write_bytes(local_path, data)

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind}


class LocalDirTransport(Transport):
    kind = "local"

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict[str, Any]:
        return {"schema": SCHEMA_TRANSPORT, "kind": self.kind, "root": str(self.root)}

    def _path(self, key: str) -> Path:
        rel = Path(key)
        if rel.is_absolute() or ".." in rel.parts:
            raise TransportError(f"unsafe key: {key!r}")
        return self.root / rel

    def put_bytes(self, key: str, data: bytes) -> None:
        atomic_write_bytes(self._path(key), data)

    def get_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise MissingKey(key)
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_keys(self, prefix: str = "") -> list[str]:
        base = self.root
        if prefix:
            rel = Path(prefix)
            if ".." in rel.parts:
                raise TransportError(f"unsafe prefix: {prefix!r}")
            base = self.root / rel
        if base.is_file():
            return [base.relative_to(self.root).as_posix()]
        if not base.is_dir():
            return []
        keys = []
        for path in base.rglob("*"):
            if path.is_file() and not path.name.endswith(".tmp") and ".tmp." not in path.name:
                keys.append(path.relative_to(self.root).as_posix())
        return sorted(keys)

    def delete(self, key: str) -> None:
        path = self._path(key)
        try:
            path.unlink()
        except FileNotFoundError:
            return

    def acquire_lock(self, key: str, *, owner: str, ttl_sec: float) -> dict[str, Any] | None:
        lock_path = self._path(key)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                existing = json.loads(lock_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing = {}
            exp = existing.get("expires_epoch", 0.0)
            if isinstance(exp, (int, float)) and exp > _now():
                return None
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            return self.acquire_lock(key, owner=owner, ttl_sec=ttl_sec)
        payload = {
            "owner": owner,
            "acquired_epoch": _now(),
            "expires_epoch": _now() + float(ttl_sec),
        }
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True))
            handle.flush()
            os.fsync(handle.fileno())
        return payload

    def refresh_lock(self, key: str, *, ttl_sec: float) -> None:
        lock_path = self._path(key)
        try:
            payload = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        payload["expires_epoch"] = _now() + float(ttl_sec)
        atomic_write_json(lock_path, payload)

    def release_lock(self, key: str) -> None:
        try:
            self._path(key).unlink()
        except FileNotFoundError:
            pass


def _now() -> float:
    import time
    return time.time()


def _next_link_url(current_url: str, headers: Any) -> str | None:
    """Return the rel=next URL from an RFC 8288 Link header, if present."""
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    raw = getter("Link") or getter("link") or ""
    for part in str(raw).split(","):
        cleaned = part.replace('"', "").replace("'", "")
        tokens = cleaned.strip().split(";")
        if not any(token.strip() == "rel=next" for token in tokens[1:]):
            continue
        match = re.search(r"<([^>]+)>", part)
        if match:
            return urllib.parse.urljoin(current_url, match.group(1))
    return None


class HuggingFaceRepoTransport(Transport):
    """Hugging Face Hub repo backend using stdlib HTTP.

    Token comes from the environment variable named by ``token_env`` only.
    The constructor never stores the token; every call reads it fresh.
    """

    kind = "hf"

    def __init__(
        self,
        repo_id: str,
        *,
        token_env: str = "HF_TOKEN",
        endpoint: str = "https://huggingface.co",
        revision: str = "main",
        timeout: float = 60.0,
        opener: Callable[..., Any] | None = None,
    ):
        if "/" not in repo_id:
            raise TransportError("HF repo must be '<owner>/<repo>'")
        self.repo_id = repo_id
        self.token_env = token_env
        self.endpoint = endpoint.rstrip("/")
        self.revision = revision
        self.timeout = float(timeout)
        self._opener = opener or urllib.request.urlopen

    def describe(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_TRANSPORT,
            "kind": self.kind,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "token_env": self.token_env,
        }

    def _token(self) -> str:
        token = os.environ.get(self.token_env, "")
        if not token.strip():
            raise TransportError(
                f"missing Hugging Face token in environment variable {self.token_env}"
            )
        return token.strip()

    def _open(self, request: urllib.request.Request):
        # The opener is injectable so unit tests never touch the network.
        return self._opener(request, timeout=self.timeout)

    def _request(self, method: str, url: str, *, data: bytes | None = None,
                 headers: dict[str, str] | None = None, auth: bool = True):
        req_headers = dict(headers or {})
        if auth:
            req_headers["Authorization"] = f"Bearer {self._token()}"
        request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            return self._open(request)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise MissingKey(url) from None
            # Never echo request headers (they contain the token).
            raise TransportError(f"HF request failed: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise TransportError(f"HF request failed: {exc.reason}") from None

    def _resolve_url(self, key: str) -> str:
        return f"{self.endpoint}/{self.repo_id}/resolve/{self.revision}/{key}"

    def get_bytes(self, key: str) -> bytes:
        response = self._request("GET", self._resolve_url(key))
        try:
            return response.read()
        finally:
            close = getattr(response, "close", None)
            if close:
                close()

    def _commit_entries(self, entries: list[dict[str, Any]]) -> None:
        token = self._token()
        body = "".join(json.dumps(entry) + "\n" for entry in entries).encode("utf-8")
        request = urllib.request.Request(
            f"{self.endpoint}/api/models/{self.repo_id}/commit/{self.revision}",
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/x-ndjson",
            },
            method="POST",
        )
        try:
            response = self._open(request)
            close = getattr(response, "close", None)
            if close:
                close()
        except urllib.error.HTTPError as exc:
            raise TransportError(f"HF upload failed: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise TransportError(f"HF upload failed: {exc.reason}") from None

    def _preupload_mode(self, key: str, data: bytes) -> str | None:
        """Ask the Hub whether ``key`` should be a git blob or an LFS object.

        Returns ``"lfs"``/``"regular"`` or ``None`` when the preupload endpoint
        is unavailable (older servers, mocks); callers then use the legacy
        inline base64 commit.
        """
        payload = {
            "files": [{
                "path": key,
                "sample": base64.b64encode(data[:256]).decode("ascii"),
                "size": len(data),
            }]
        }
        request = urllib.request.Request(
            f"{self.endpoint}/api/models/{self.repo_id}/preupload/{self.revision}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._token()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            response = self._open(request)
            try:
                parsed = json.loads(response.read().decode("utf-8"))
            finally:
                close = getattr(response, "close", None)
                if close:
                    close()
        except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
            return None
        files = parsed.get("files") if isinstance(parsed, dict) else None
        if not isinstance(files, list):
            return None
        for item in files:
            if isinstance(item, dict) and item.get("path") == key:
                mode = item.get("uploadMode")
                return mode if mode in ("lfs", "regular") else None
        return None

    def _lfs_upload(self, key: str, data: bytes) -> None:
        """Upload one object through the git-lfs batch protocol, then commit it."""
        oid = hashlib.sha256(data).hexdigest()
        size = len(data)
        batch = {
            "operation": "upload",
            "transfers": ["basic"],
            "objects": [{"oid": oid, "size": size}],
            "hash_algo": "sha256",
            "ref": {"name": self.revision},
        }
        lfs_headers = {
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
            "Authorization": f"Bearer {self._token()}",
        }
        request = urllib.request.Request(
            f"{self.endpoint}/{self.repo_id}.git/info/lfs/objects/batch",
            data=json.dumps(batch).encode("utf-8"),
            headers=lfs_headers,
            method="POST",
        )
        try:
            response = self._open(request)
            try:
                info = json.loads(response.read().decode("utf-8"))
            finally:
                close = getattr(response, "close", None)
                if close:
                    close()
        except urllib.error.HTTPError as exc:
            raise TransportError(f"HF LFS batch failed: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise TransportError(f"HF LFS batch failed: {exc.reason}") from None
        objects = info.get("objects") if isinstance(info, dict) else None
        if not isinstance(objects, list) or not objects:
            raise TransportError("HF LFS batch returned no objects")
        obj = objects[0]
        if not isinstance(obj, dict) or "error" in obj:
            raise TransportError("HF LFS batch rejected the object")
        actions = obj.get("actions") or {}
        upload = actions.get("upload")
        if isinstance(upload, dict) and upload.get("href"):
            put_headers = dict(upload.get("header") or {})
            put_headers.setdefault("Content-Type", "application/octet-stream")
            put = urllib.request.Request(
                str(upload["href"]), data=data, headers=put_headers, method="PUT")
            try:
                response = self._open(put)
                close = getattr(response, "close", None)
                if close:
                    close()
            except urllib.error.HTTPError as exc:
                raise TransportError(f"HF LFS upload failed: HTTP {exc.code}") from None
            except urllib.error.URLError as exc:
                raise TransportError(f"HF LFS upload failed: {exc.reason}") from None
            verify = actions.get("verify")
            if isinstance(verify, dict) and verify.get("href"):
                vreq = urllib.request.Request(
                    str(verify["href"]),
                    data=json.dumps({"oid": oid, "size": size}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self._token()}",
                    },
                    method="POST",
                )
                try:
                    response = self._open(vreq)
                    close = getattr(response, "close", None)
                    if close:
                        close()
                except urllib.error.HTTPError as exc:
                    raise TransportError(f"HF LFS verify failed: HTTP {exc.code}") from None
                except urllib.error.URLError as exc:
                    raise TransportError(f"HF LFS verify failed: {exc.reason}") from None
        self._commit_entries([
            {
                "key": "header",
                "value": {"summary": f"wubu sync cluster: {key}", "description": ""},
            },
            {
                "key": "lfsFile",
                "value": {"path": key, "algo": "sha256", "oid": oid, "size": size},
            },
        ])

    def put_bytes(self, key: str, data: bytes) -> None:
        mode = self._preupload_mode(key, data)
        if mode == "lfs":
            self._lfs_upload(key, data)
            return
        self._commit_entries([
            {
                "key": "header",
                "value": {"summary": f"wubu sync cluster: {key}", "description": ""},
            },
            {
                "key": "file",
                "value": {
                    "path": key,
                    "encoding": "base64",
                    "content": base64.b64encode(data).decode("ascii"),
                },
            },
        ])

    def exists(self, key: str) -> bool:
        try:
            response = self._request("HEAD", self._resolve_url(key))
            close = getattr(response, "close", None)
            if close:
                close()
            return True
        except MissingKey:
            return False

    def list_keys(self, prefix: str = "") -> list[str]:
        # The Hub tree endpoint only returns direct children unless asked to
        # recurse, and children of ``peers/`` are directories. Follow the
        # Link-header cursor so large peer prefixes stay complete.
        url = (
            f"{self.endpoint}/api/models/{self.repo_id}/tree/{self.revision}"
            f"?recursive=true&expand=false"
        )
        if prefix:
            url += "&path=" + urllib.parse.quote(prefix.strip("/"))
        keys: list[str] = []
        seen_urls: set[str] = set()
        while url and url not in seen_urls:
            seen_urls.add(url)
            response = self._request("GET", url, headers={"Accept": "application/json"})
            try:
                next_url = _next_link_url(url, getattr(response, "headers", None))
                payload = json.loads(response.read().decode("utf-8"))
            finally:
                close = getattr(response, "close", None)
                if close:
                    close()
            if isinstance(payload, dict):
                items = payload.get("files") or payload.get("tree") or []
                cursor = payload.get("nextCursor") or payload.get("cursor")
                if cursor and not next_url:
                    sep = "&" if "?" in url else "?"
                    next_url = f"{url}{sep}cursor={urllib.parse.quote(str(cursor))}"
            else:
                items = payload
            if isinstance(items, list):
                for item in items:
                    if not (isinstance(item, dict) and item.get("type") == "file"):
                        continue
                    path = str(item.get("path") or "")
                    if path and (not prefix or path.startswith(prefix)):
                        keys.append(path)
            url = next_url
        return sorted(set(keys))

    def delete(self, key: str) -> None:
        raise TransportError("HF backend does not support single-key delete")

    def acquire_lock(self, key: str, *, owner: str, ttl_sec: float) -> dict[str, Any] | None:
        # A best-effort lease file for read-mostly HF repos: last writer wins.
        # The local coordinator is expected to run from a single host.
        return {"owner": owner, "best_effort": True, "expires_epoch": _now() + ttl_sec}


def make_transport(spec: str, *, token_env: str = "HF_TOKEN") -> Transport:
    kind, value = parse_transport_spec(spec)
    if kind == "local":
        return LocalDirTransport(value)
    return HuggingFaceRepoTransport(value, token_env=token_env)
