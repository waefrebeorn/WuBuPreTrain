"""Durable coordinator state in an external store.

This host can sleep for days while training continues elsewhere, so the single
source of truth (epoch, last committed generation, quota ledger, shard
assignments, cadence observations) lives outside the process in either:

* ``LocalDirStore`` - a shared directory (optionally on a synced volume)
* ``HuggingFaceRepoStore`` - a Hugging Face dataset repo, token from ``HF_TOKEN``

Both implement compare-and-swap so a restarted or different coordinator can
resume safely. Tests use ``MemoryStore`` or the injectable hub seam.
"""

from __future__ import annotations

import abc
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Iterable

try:  # POSIX advisory locking for local CAS; Windows falls back to plain replace.
    import fcntl
except ImportError:  # pragma: no cover - platform fallback
    fcntl = None  # type: ignore[assignment]


class StoreError(RuntimeError):
    """Raised on durable-store transport or validation failures."""


class StateStore(abc.ABC):
    """Minimal byte-keyed, compare-and-swap capable durable store."""

    @abc.abstractmethod
    def read(self, key: str) -> bytes | None:
        ...

    @abc.abstractmethod
    def write(self, key: str, data: bytes) -> None:
        ...

    @abc.abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        ...

    @abc.abstractmethod
    def compare_and_swap(self, key: str, expected: bytes | None, new: bytes) -> bool:
        ...

    def read_json(self, key: str) -> dict[str, Any] | None:
        raw = self.read(key)
        if raw is None:
            return None
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise StoreError(f"expected JSON object at {key}")
        return payload

    def write_json(self, key: str, payload: dict[str, Any]) -> None:
        self.write(key, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    def swap_json(self, key: str, expected: dict[str, Any] | None, new: dict[str, Any]) -> bool:
        expected_bytes = None
        if expected is not None:
            expected_bytes = (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return self.compare_and_swap(
            key, expected_bytes, (json.dumps(new, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )


class MemoryStore(StateStore):
    """In-process store for unit tests; not durable across processes."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def read(self, key: str) -> bytes | None:
        with self._lock:
            return self._data.get(key)

    def write(self, key: str, data: bytes) -> None:
        with self._lock:
            self._data[key] = bytes(data)

    def list_keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(k for k in self._data if k.startswith(prefix))

    def compare_and_swap(self, key: str, expected: bytes | None, new: bytes) -> bool:
        with self._lock:
            if self._data.get(key) != expected:
                return False
            self._data[key] = bytes(new)
            return True


def _validate_key(key: str) -> str:
    cleaned = key.strip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise StoreError(f"unsafe store key: {key!r}")
    return cleaned


class LocalDirStore(StateStore):
    """File-backed store with atomic writes and locked compare-and-swap."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root / ".store.lock"

    def _path(self, key: str) -> Path:
        cleaned = _validate_key(key)
        target = (self.root / cleaned).resolve()
        if self.root not in target.parents and target != self.root:
            raise StoreError(f"store key escapes root: {key!r}")
        return target

    def read(self, key: str) -> bytes | None:
        path = self._path(key)
        if not path.exists():
            return None
        return path.read_bytes()

    def write(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def list_keys(self, prefix: str = "") -> list[str]:
        result: list[str] = []
        for path in self.root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if rel.startswith(".") or ".tmp." in rel:
                continue
            if rel.startswith(prefix):
                result.append(rel)
        return sorted(result)

    def _locked(self):
        return _FileLock(self._lock_path)

    def compare_and_swap(self, key: str, expected: bytes | None, new: bytes) -> bool:
        with self._locked():
            current = self.read(key)
            if current != expected:
                return False
            self.write(key, new)
            return True


class _FileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle = None

    def __enter__(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._path.open("a+b")
        if fcntl is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._handle is not None:
            if fcntl is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
        return False


def store_from_config(config: Any) -> StateStore:
    """Build the durable state store selected by ``ResilienceConfig``.

    ``state_dir`` (``WUBU_RESILIENCE_STATE_DIR``) selects a ``LocalDirStore``;
    otherwise ``hf_state_repo`` (``WUBU_RESILIENCE_HF_REPO``) selects the
    Hugging Face dataset backend. Failing closed when neither is set keeps a
    coordinator from silently running without durable state.
    """
    state_dir = str(getattr(config, "state_dir", "") or "")
    repo = str(getattr(config, "hf_state_repo", "") or "")
    revision = str(getattr(config, "hf_state_revision", "main") or "main")
    if state_dir:
        return LocalDirStore(state_dir)
    if repo:
        return HuggingFaceRepoStore(repo, revision=revision)
    raise StoreError(
        "no resilience state store configured: set WUBU_RESILIENCE_STATE_DIR "
        "or WUBU_RESILIENCE_HF_REPO"
    )


class HuggingFaceRepoStore(StateStore):
    """Hugging Face dataset repo backend with the token read from the environment.

    ``hub`` may be injected in tests; by default a thin adapter around
    ``huggingface_hub`` (imported lazily, so the rest of the package has no
    third-party dependency). The token is never stored in state or logs.
    """

    TOKEN_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

    def __init__(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        token: str | None = None,
        hub: Any | None = None,
        endpoint: str | None = None,
    ) -> None:
        if not repo_id:
            raise StoreError("HuggingFaceRepoStore requires a repo_id")
        self.repo_id = repo_id
        self.revision = revision
        self.endpoint = endpoint or os.environ.get("HF_ENDPOINT")
        self._token = token if token is not None else self._token_from_env()
        self._hub_injected = hub is not None
        self._hub = hub if hub is not None else _HfHubAdapter(repo_id, revision, self._token, self.endpoint)

    @classmethod
    def _token_from_env(cls) -> str | None:
        for name in cls.TOKEN_ENV:
            value = os.environ.get(name)
            if value:
                return value
        return None

    @property
    def token(self) -> str | None:
        return self._token

    def _require_token(self) -> None:
        if not self._token and not self._hub_injected:
            raise StoreError("missing Hugging Face token in HF_TOKEN")

    def read(self, key: str) -> bytes | None:
        self._require_token()
        return self._hub.read_bytes(_validate_key(key))

    def write(self, key: str, data: bytes) -> None:
        self._require_token()
        self._hub.write_bytes(_validate_key(key), bytes(data))

    def list_keys(self, prefix: str = "") -> list[str]:
        self._require_token()
        return sorted(k for k in self._hub.list_keys() if k.startswith(prefix))

    def compare_and_swap(self, key: str, expected: bytes | None, new: bytes) -> bool:
        self._require_token()
        cleaned = _validate_key(key)
        head = self._hub.head()
        if not head:
            raise StoreError(
                "Hugging Face head revision unavailable; refusing unguarded compare-and-swap"
            )
        if self._hub.read_bytes(cleaned) != expected:
            return False
        return self._hub.write_bytes(cleaned, bytes(new), parent_commit=head)


class _HfHubAdapter:
    """Lazy ``huggingface_hub`` adapter; avoids importing it at module load."""

    def __init__(self, repo_id: str, revision: str, token: str | None, endpoint: str | None) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.token = token
        self.endpoint = endpoint

    def _api(self):
        try:
            from huggingface_hub import HfApi  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise StoreError(
                "huggingface_hub is required for the Hugging Face state backend"
            ) from exc
        return HfApi(endpoint=self.endpoint, token=self.token)

    def read_bytes(self, key: str) -> bytes | None:
        api = self._api()
        try:
            path = api.hf_hub_download(
                repo_id=self.repo_id,
                filename=key,
                repo_type="dataset",
                revision=self.revision,
                token=self.token,
            )
        except Exception as exc:  # pragma: no cover - transport dependent
            if "404" in str(exc) or "Entry not found" in str(exc):
                return None
            raise StoreError(f"HF read failed for {key}: {exc}") from exc
        return Path(path).read_bytes()

    def write_bytes(self, key: str, data: bytes, *, parent_commit: str | None = None) -> bool:
        try:
            from huggingface_hub import CommitOperationAdd  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise StoreError("huggingface_hub is required for the Hugging Face state backend") from exc
        api = self._api()
        op = CommitOperationAdd(path_in_repo=key, path_or_fileobj=data)
        try:  # pragma: no cover - transport dependent
            api.create_commit(
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=[op],
                commit_message=f"resilience state: {key}",
                revision=self.revision,
                token=self.token,
                parent_commit=parent_commit,
            )
        except Exception as exc:
            return False
        return True

    def list_keys(self) -> Iterable[str]:
        api = self._api()
        return list(api.list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision))

    def head(self) -> str | None:
        api = self._api()
        try:
            info = api.repo_info(self.repo_id, repo_type="dataset", revision=self.revision)
        except Exception as exc:  # pragma: no cover - transport dependent
            raise StoreError(f"HF head lookup failed: {exc}") from exc
        sha = getattr(info, "sha", None)
        if not sha:
            raise StoreError("HF head lookup returned no revision sha")
        return str(sha)
