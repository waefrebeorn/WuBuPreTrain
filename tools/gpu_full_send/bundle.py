"""Deterministic, secret-scrubbed source bundler for WuBu GPU full-send runs.

Produces a reproducible ``.tar.gz`` (stable ordering, zeroed timestamps/owners,
fixed gzip mtime) plus a SHA-256 manifest. The archive contains the C sources,
headers, scripts, the GPU full-send toolset, the remote bootstrap script and
the verified Hugging Face Parquet mega-catalog. Build artifacts, checkpoints,
VCS metadata and credential files never enter the archive.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
from typing import Any, Iterable, Sequence

BUNDLE_SCHEMA = "wubu.gpu_full_send.bundle_manifest"
BUNDLE_NAME = "wubu_src_bundle.tar.gz"
EMBEDDED_MANIFEST = "WUBU_BUNDLE_MANIFEST.json"
BOOTSTRAP_SOURCE = "tools/gpu_full_send/remote_bootstrap.sh"
BOOTSTRAP_ARCNAME = "remote_bootstrap.sh"
MEGA_CATALOG = "research/hf_parquet_mega_2000.json"

DEFAULT_INCLUDE: tuple[str, ...] = (
    "Makefile",
    "README.md",
    "WUBU_SPEC.md",
    "AGENTS.md",
    "src",
    "include",
    "scripts",
    "tools/gpu_full_send",
    "tools/gpu_cluster",
    "tools/gpu_resilience",
    MEGA_CATALOG,
)

FORBIDDEN_DIRS: tuple[str, ...] = (
    ".git",
    ".github",
    ".venv",
    "venv",
    "checkpoints",
    "data",
    "obj",
    "dist",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
)

FORBIDDEN_GLOBS: tuple[str, ...] = (
    "*.o",
    "*.d",
    "*.a",
    "*.so",
    "*.pyc",
    "*.pyo",
    "*.wubu",
    "*.wubuomni",
    "*.ckpt",
    "*.bin",
    "*.journal",
    "*.part",
    "*.pem",
    "*.key",
    "*.secret",
    "*.log",
    "*.tar.gz",
    ".env",
    ".env.*",
    "id_rsa*",
    "kaggle.json",
    "token.*.json",
    ".netrc",
    "aetherhub-sync.ahauth",
    "*.ahauth",
)

# Root-level build artifacts are excluded even without an extension.
ROOT_BINARIES: frozenset[str] = frozenset(
    {
        "wubu",
        "wubu_fast",
        "wubu_pretrain",
        "wubu_pretrain_fast",
    }
)

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".c", ".h", ".py", ".sh", ".md", ".json", ".jsonl", ".txt", ".toml", ".yaml", ".yml", ".cfg", ".mk", ""}
)
MAX_SCAN_BYTES = 16 * 1024 * 1024


class BundleError(RuntimeError):
    """Base error for bundle build/verify failures."""


class BundleSecretsError(BundleError):
    """Raised when a candidate bundle file contains credential material."""


class BundleVerificationError(BundleError):
    """Raised when a bundle does not match its manifest."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_forbidden_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if any(part in FORBIDDEN_DIRS for part in parts):
        return True
    name = parts[-1] if parts else ""
    if len(parts) == 1 and name in ROOT_BINARIES:
        return True
    if len(parts) == 1 and name.startswith("test_") and not name.endswith(".c"):
        return True
    lower = name.lower()
    for pattern in FORBIDDEN_GLOBS:
        if re.fullmatch(re.escape(pattern).replace(r"\*", ".*"), lower, flags=re.IGNORECASE):
            return True
    return False


def _iter_files(repo_root: Path, include: Sequence[str], exclude_globs: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for entry in include:
        target = repo_root / entry
        if not target.exists():
            continue
        if target.is_file():
            files.append(target)
            continue
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(
                d for d in dirnames if d not in FORBIDDEN_DIRS
            )
            for filename in sorted(filenames):
                files.append(Path(dirpath) / filename)
    unique: dict[str, Path] = {}
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        if _is_forbidden_path(rel):
            continue
        if any(
            re.fullmatch(re.escape(pat).replace(r"\*", ".*"), path.name, flags=re.IGNORECASE)
            for pat in exclude_globs
        ):
            continue
        unique[rel] = path
    return [unique[key] for key in sorted(unique)]


def _scan_for_secrets(rel_path: str, path: Path) -> None:
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return
    try:
        if path.stat().st_size > MAX_SCAN_BYTES:
            return
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            raise BundleSecretsError(
                f"refusing to bundle {rel_path}: it matches a credential pattern"
            )


def _tarinfo(name: str, size: int, executable: bool) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o755 if executable else 0o644
    return info


def build_bundle(
    repo_root: str | os.PathLike[str],
    out_path: str | os.PathLike[str] | None = None,
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    include: Sequence[str] = DEFAULT_INCLUDE,
    exclude_globs: Sequence[str] = FORBIDDEN_GLOBS,
    scan_secrets: bool = True,
) -> dict[str, Any]:
    """Build a deterministic tarball + SHA-256 manifest and return metadata."""

    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise BundleError(f"repository root does not exist: {root}")

    out = Path(out_path) if out_path else root / "dist" / BUNDLE_NAME
    if not out.is_absolute():
        out = root / out
    out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(manifest_path) if manifest_path else Path(str(out) + ".manifest.json")
    if not sidecar.is_absolute():
        sidecar = repo_root / sidecar

    paths = _iter_files(root, include, exclude_globs)
    if not paths:
        raise BundleError(f"no files matched include list under {root}")

    payload_entries: list[dict[str, Any]] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if scan_secrets:
            _scan_for_secrets(rel, path)
        data = path.read_bytes()
        payload_entries.append(
            {
                "path": rel,
                "size": len(data),
                "sha256": sha256_bytes(data),
                "executable": path.suffix == ".sh",
            }
        )

    # Expose the remote bootstrap at the archive root for a short remote command.
    all_entries = [dict(entry) for entry in payload_entries]
    if any(entry["path"] == BOOTSTRAP_SOURCE for entry in payload_entries):
        bootstrap_entry = next(
            entry for entry in payload_entries if entry["path"] == BOOTSTRAP_SOURCE
        )
        all_entries.append(
            {
                "path": BOOTSTRAP_ARCNAME,
                "size": bootstrap_entry["size"],
                "sha256": bootstrap_entry["sha256"],
                "executable": True,
            }
        )

    embedded_manifest = {
        "schema": BUNDLE_SCHEMA,
        "files": [
            {"path": entry["path"], "size": entry["size"], "sha256": entry["sha256"]}
            for entry in all_entries
        ],
        "file_count": len(all_entries),
        "total_bytes": sum(entry["size"] for entry in all_entries),
    }
    embedded_bytes = (
        json.dumps(embedded_manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    all_entries.append(
        {
            "path": EMBEDDED_MANIFEST,
            "size": len(embedded_bytes),
            "sha256": sha256_bytes(embedded_bytes),
            "executable": False,
        }
    )
    all_entries.sort(key=lambda item: item["path"])

    payload_real = {path.relative_to(root).as_posix(): path for path in paths}

    tmp_path = out.with_name(out.name + f".tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
                with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                    for entry in all_entries:
                        rel = entry["path"]
                        if rel == EMBEDDED_MANIFEST:
                            data = embedded_bytes
                        elif rel == BOOTSTRAP_ARCNAME:
                            data = payload_real[BOOTSTRAP_SOURCE].read_bytes()
                        else:
                            data = payload_real[rel].read_bytes()
                        info = _tarinfo(rel, len(data), bool(entry["executable"]))
                        tar.addfile(info, io.BytesIO(data))
        os.replace(tmp_path, out)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    bundle_sha = sha256_file(out)
    bundle_bytes = out.stat().st_size
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "bundle_name": out.name,
        "bundle_sha256": bundle_sha,
        "bundle_bytes": bundle_bytes,
        "file_count": len(all_entries),
        "total_bytes": sum(entry["size"] for entry in all_entries),
        "files": [
            {"path": entry["path"], "size": entry["size"], "sha256": entry["sha256"]}
            for entry in all_entries
        ],
        "bootstrap": BOOTSTRAP_ARCNAME,
        "mega_catalog": MEGA_CATALOG,
    }
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "bundle_path": str(out),
        "manifest_path": str(sidecar),
        "bundle_sha256": bundle_sha,
        "bundle_bytes": bundle_bytes,
        "file_count": len(all_entries),
        "total_bytes": manifest["total_bytes"],
    }


def verify_bundle(
    bundle_path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Verify a bundle against its sidecar SHA-256 and embedded manifest."""

    bundle = Path(bundle_path)
    if not bundle.is_file():
        raise BundleVerificationError(f"bundle does not exist: {bundle}")
    sidecar = Path(manifest_path) if manifest_path else Path(str(bundle) + ".manifest.json")

    manifest: dict[str, Any] | None = None
    sidecar_verified = False
    if sidecar.is_file():
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        actual = sha256_file(bundle)
        expected = str(manifest.get("bundle_sha256", ""))
        if not expected or actual != expected:
            raise BundleVerificationError(
                f"bundle SHA-256 mismatch: expected {expected!r}, got {actual!r}"
            )
        sidecar_verified = True

    expected_files = {
        entry["path"]: entry for entry in (manifest or {}).get("files", []) if "path" in entry
    }
    seen: dict[str, dict[str, Any]] = {}
    embedded: dict[str, Any] | None = None
    with tarfile.open(bundle, mode="r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            if _is_forbidden_path(name):
                raise BundleVerificationError(f"forbidden path present in bundle: {name}")
            if not member.isfile():
                continue
            extracted = tar.extractfile(member)
            data = extracted.read() if extracted else b""
            digest = sha256_bytes(data)
            seen[name] = {"size": len(data), "sha256": digest}
            if name == EMBEDDED_MANIFEST:
                embedded = json.loads(data.decode("utf-8"))
            if name in expected_files:
                expected = expected_files[name]
                if expected["sha256"] != digest or int(expected["size"]) != len(data):
                    raise BundleVerificationError(
                        f"file mismatch inside bundle: {name}"
                    )

    if manifest is not None:
        missing = sorted(set(expected_files) - set(seen))
        if missing:
            raise BundleVerificationError(f"bundle is missing files: {missing[:5]}")
    if embedded is None:
        raise BundleVerificationError("embedded bundle manifest is missing")
    for entry in embedded.get("files", []):
        got = seen.get(entry["path"])
        if got is None:
            raise BundleVerificationError(
                f"embedded manifest lists missing file: {entry['path']}"
            )
        if got["sha256"] != entry["sha256"]:
            raise BundleVerificationError(
                f"embedded manifest hash mismatch: {entry['path']}"
            )

    return {
        "ok": True,
        "bundle_path": str(bundle),
        "bundle_sha256": sha256_file(bundle),
        "sidecar_verified": sidecar_verified,
        "file_count": len(seen),
        "has_bootstrap": BOOTSTRAP_ARCNAME in seen,
        "has_mega_catalog": MEGA_CATALOG in seen,
    }


def inspect_bundle(bundle_path: str | os.PathLike[str]) -> dict[str, Any]:
    """List archive members without extracting."""

    with tarfile.open(bundle_path, mode="r:gz") as tar:
        members = [
            {"path": member.name, "size": member.size}
            for member in tar.getmembers()
            if member.isfile()
        ]
    return {
        "bundle_path": str(bundle_path),
        "file_count": len(members),
        "members": members,
    }
