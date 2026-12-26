"""Atomic ``.wubu`` checkpoint + ``sitrep.json`` sync, verify, and handoff bridge.

Each ephemeral free-GPU session publishes its checkpoint and sitrep into a
shared local state directory. The publication is atomic, SHA-256 verified,
resumable across interrupted transfers, and carries handoff metadata so the
next grabbed node resumes at the exact step.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

HANDOFF_SCHEMA = "wubu.gpu_full_send.handoff"
CHECKPOINT_MANIFEST_SCHEMA = "wubu.gpu_full_send.checkpoint_manifest"
TRANSFER_MANIFEST_SCHEMA = "wubu.gpu_full_send.transfer_manifest"

DEFAULT_CHUNK_SIZE = 1024 * 1024


class CheckpointBridgeError(RuntimeError):
    """Base error for checkpoint bridge operations."""


class ChecksumMismatch(CheckpointBridgeError):
    """Raised when a file's SHA-256 does not match its recorded value."""


class TransferError(CheckpointBridgeError):
    """Raised when a sync/resume operation cannot proceed."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: str | os.PathLike[str], *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def atomic_write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise CheckpointBridgeError(f"expected JSON object in {path}")
    return data


def atomic_copy_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    source = Path(src)
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    with source.open("rb") as reader, tmp.open("wb") as writer:
        for chunk in iter(lambda: reader.read(DEFAULT_CHUNK_SIZE), b""):
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    os.replace(tmp, target)


def _load_transfer_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            data = read_json(path)
            if isinstance(data.get("transfers"), dict):
                return data
        except (OSError, ValueError, CheckpointBridgeError):
            pass
    return {"schema": TRANSFER_MANIFEST_SCHEMA, "transfers": {}}


def resumable_copy(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    key: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_bytes_per_call: int | None = None,
) -> dict[str, Any]:
    """Copy ``src`` to ``dst`` in resumable chunks, recording progress in a manifest.

    Returns the transfer record. When ``max_bytes_per_call`` is set the copy can
    pause mid-file (``complete: False``); calling again with the same manifest
    resumes from the exact byte offset already written.
    """

    source = Path(src)
    target = Path(dst)
    if not source.is_file():
        raise TransferError(f"source file does not exist: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest_file = (
        Path(manifest_path)
        if manifest_path is not None
        else target.parent / "transfer_manifest.json"
    )
    manifest = _load_transfer_manifest(manifest_file)
    entry_key = key or str(target)

    src_size = source.stat().st_size
    src_sha = sha256_file(source, chunk_size=chunk_size)

    if target.is_file() and target.stat().st_size == src_size:
        dst_sha = sha256_file(target, chunk_size=chunk_size)
        if dst_sha != src_sha:
            raise ChecksumMismatch(
                f"existing destination {target} does not match source SHA-256"
            )
        record = {
            "src": str(source),
            "dst": str(target),
            "size": src_size,
            "sha256": src_sha,
            "bytes_copied": src_size,
            "complete": True,
            "updated_at": utc_now(),
        }
        manifest["transfers"][entry_key] = record
        atomic_write_json(manifest_file, manifest)
        return record

    part = target.with_name(target.name + ".part")
    start = part.stat().st_size if part.is_file() else 0
    if start > src_size:
        part.unlink()
        start = 0

    written = start
    with source.open("rb") as reader, part.open("ab" if start else "wb") as writer:
        reader.seek(start)
        budget = max_bytes_per_call if max_bytes_per_call is not None else src_size - start
        remaining = max(0, budget)
        while remaining > 0:
            chunk = reader.read(min(chunk_size, remaining))
            if not chunk:
                break
            writer.write(chunk)
            written += len(chunk)
            remaining -= len(chunk)
        writer.flush()
        os.fsync(writer.fileno())

    complete = written == src_size
    if complete:
        part_sha = sha256_file(part, chunk_size=chunk_size)
        if part_sha != src_sha:
            part.unlink()
            record = {
                "src": str(source),
                "dst": str(target),
                "size": src_size,
                "sha256": src_sha,
                "bytes_copied": 0,
                "complete": False,
                "updated_at": utc_now(),
                "error": "checksum_mismatch",
            }
            manifest["transfers"][entry_key] = record
            atomic_write_json(manifest_file, manifest)
            raise ChecksumMismatch(
                f"transferred data for {source.name} failed SHA-256 verification"
            )
        os.replace(part, target)

    record = {
        "src": str(source),
        "dst": str(target),
        "size": src_size,
        "sha256": src_sha,
        "bytes_copied": written,
        "complete": complete,
        "updated_at": utc_now(),
    }
    manifest["transfers"][entry_key] = record
    atomic_write_json(manifest_file, manifest)
    return record


def build_resume_command(
    checkpoint_path: str | os.PathLike[str],
    *,
    steps: int = 500,
    batch: int = 16,
    workers: int = 4,
    scale: str = "base",
    stream: bool = True,
    extra: Sequence[str] = (),
) -> list[str]:
    """Build the ``wubu_fast`` resume command for the next ephemeral node."""

    command = ["wubu_fast"]
    if stream:
        command.append("--stream-stdin")
    command.extend(
        [
            "--resume",
            str(checkpoint_path),
            "--save",
            str(checkpoint_path),
            "--save-opt",
            "--steps",
            str(int(steps)),
            "--batch",
            str(int(batch)),
            "--workers",
            str(int(workers)),
            "--scale",
            str(scale),
        ]
    )
    command.extend(str(item) for item in extra)
    return command


class CheckpointBridge:
    """Manages atomic checkpoint publication, verification, and resume handoff."""

    def __init__(self, state_dir: str | os.PathLike[str]):
        self.state_dir = Path(state_dir)
        self.checkpoints_dir = self.state_dir / "checkpoints"
        self.manifests_dir = self.state_dir / "manifests"
        self.handoffs_dir = self.state_dir / "handoffs"
        self.transfers_dir = self.state_dir / "transfers"
        self.handoff_path = self.state_dir / "handoff.json"
        for directory in (
            self.checkpoints_dir,
            self.manifests_dir,
            self.handoffs_dir,
            self.transfers_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def publish_checkpoint(
        self,
        checkpoint_path: str | os.PathLike[str],
        *,
        run_id: str,
        step: int,
        sitrep_path: str | os.PathLike[str] | None = None,
        provider: str = "",
        bundle_sha256: str | None = None,
        resume_command: Sequence[str] | None = None,
        tokens_seen: int = 0,
        notes: str = "",
        max_bytes_per_call: int | None = None,
    ) -> dict[str, Any]:
        source = Path(checkpoint_path)
        if not source.is_file():
            raise TransferError(f"checkpoint does not exist: {source}")
        if source.suffix != ".wubu":
            raise TransferError(f"checkpoint must be a .wubu file: {source}")

        dest_dir = self.checkpoints_dir / run_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / source.name
        transfer_manifest = self.transfers_dir / f"{run_id}.json"
        checkpoint_transfer = resumable_copy(
            source,
            dest,
            manifest_path=transfer_manifest,
            key=f"checkpoint:{source.name}",
            max_bytes_per_call=max_bytes_per_call,
        )
        checkpoint_sha = checkpoint_transfer["sha256"]
        if not checkpoint_transfer.get("complete"):
            return {
                "schema": HANDOFF_SCHEMA,
                "run_id": run_id,
                "pending": True,
                "bytes_copied": checkpoint_transfer["bytes_copied"],
                "size": checkpoint_transfer["size"],
                "checkpoint_path": str(dest),
            }

        sitrep_entry: dict[str, Any] | None = None
        if sitrep_path is not None:
            sitrep_source = Path(sitrep_path)
            if sitrep_source.is_file():
                sitrep_dest = dest_dir / "sitrep.json"
                sitrep_transfer = resumable_copy(
                    sitrep_source,
                    sitrep_dest,
                    manifest_path=transfer_manifest,
                    key="sitrep.json",
                )
                if not sitrep_transfer.get("complete"):
                    raise TransferError("sitrep transfer did not complete")
                sitrep_entry = {
                    "name": sitrep_dest.name,
                    "path": str(sitrep_dest),
                    "size": sitrep_transfer["size"],
                    "sha256": sitrep_transfer["sha256"],
                }
                try:
                    sitrep_data = read_json(sitrep_dest)
                except (OSError, ValueError, CheckpointBridgeError):
                    sitrep_data = {}
                if not tokens_seen and isinstance(sitrep_data.get("tokens_seen"), (int, float)):
                    tokens_seen = int(sitrep_data["tokens_seen"])
                if step <= 0 and isinstance(sitrep_data.get("step"), (int, float)):
                    step = int(sitrep_data["step"])

        manifest = {
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "run_id": run_id,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "provider": provider,
            "bundle_sha256": bundle_sha256,
            "checkpoint": {
                "name": dest.name,
                "path": str(dest),
                "size": dest.stat().st_size,
                "sha256": checkpoint_sha,
            },
            "sitrep": sitrep_entry,
            "updated_at": utc_now(),
            "notes": notes,
        }
        manifest_path = self.manifests_dir / f"{run_id}.json"
        atomic_write_json(manifest_path, manifest)

        resume = list(resume_command) if resume_command else build_resume_command(dest)
        handoff = {
            "schema": HANDOFF_SCHEMA,
            "run_id": run_id,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "provider": provider,
            "bundle_sha256": bundle_sha256,
            "checkpoint_name": dest.name,
            "checkpoint_path": str(dest),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_size": dest.stat().st_size,
            "sitrep_path": sitrep_entry["path"] if sitrep_entry else None,
            "sitrep_sha256": sitrep_entry["sha256"] if sitrep_entry else None,
            "manifest_path": str(manifest_path),
            "resume_command": resume,
            "updated_at": manifest["updated_at"],
            "notes": notes,
        }
        atomic_write_json(self.handoffs_dir / f"{run_id}.json", handoff)
        atomic_write_json(self.handoff_path, handoff)
        # Link to the per-run manifest and manifest copy of the handoff.
        return handoff

    def verify(self, run_id: str | None = None) -> dict[str, Any]:
        """Verify the latest (or named) checkpoint against its manifest."""

        manifest = self._manifest_for(run_id)
        checkpoint = manifest.get("checkpoint") or {}
        path = Path(checkpoint.get("path", ""))
        if not path.is_file():
            raise TransferError(f"checkpoint file missing for run {manifest.get('run_id')}: {path}")
        actual = sha256_file(path)
        expected = str(checkpoint.get("sha256", ""))
        if not expected or actual != expected:
            raise ChecksumMismatch(
                f"checkpoint SHA-256 mismatch for run {manifest.get('run_id')}: "
                f"expected {expected!r}, got {actual!r}"
            )
        if int(checkpoint.get("size", -1)) != path.stat().st_size:
            raise ChecksumMismatch(
                f"checkpoint size mismatch for run {manifest.get('run_id')}"
            )
        sitrep = manifest.get("sitrep")
        if isinstance(sitrep, dict):
            sitrep_path = Path(sitrep.get("path", ""))
            if sitrep_path.is_file():
                sitrep_actual = sha256_file(sitrep_path)
                if sitrep_actual != sitrep.get("sha256"):
                    raise ChecksumMismatch(
                        f"sitrep SHA-256 mismatch for run {manifest.get('run_id')}"
                    )
        return {
            "ok": True,
            "run_id": manifest.get("run_id"),
            "step": manifest.get("step"),
            "checkpoint_path": str(path),
            "checkpoint_sha256": actual,
        }

    def handoff(self, run_id: str | None = None) -> dict[str, Any]:
        if run_id is None:
            if not self.handoff_path.is_file():
                raise TransferError("no handoff metadata has been published yet")
            return read_json(self.handoff_path)
        path = self.handoffs_dir / f"{run_id}.json"
        if not path.is_file():
            raise TransferError(f"no handoff metadata for run {run_id}")
        return read_json(path)

    def resolve_resume(self, run_id: str | None = None) -> dict[str, Any]:
        """Return verified resume state for the next grabbed node."""

        handoff = self.handoff(run_id)
        verification = self.verify(handoff.get("run_id"))
        resume = dict(handoff)
        resume["verified"] = True
        resume["step"] = verification.get("step", handoff.get("step", 0))
        resume["checkpoint_path"] = verification["checkpoint_path"]
        resume["checkpoint_sha256"] = verification["checkpoint_sha256"]
        return resume

    def sync_from(
        self,
        source_dir: str | os.PathLike[str],
        *,
        run_id: str,
        provider: str = "",
        bundle_sha256: str | None = None,
        step: int | None = None,
        checkpoint_pattern: str = "*.wubu",
        sitrep_name: str = "sitrep.json",
        notes: str = "",
    ) -> dict[str, Any]:
        """Publish the newest checkpoint + sitrep found in ``source_dir``."""

        source = Path(source_dir)
        if not source.is_dir():
            raise TransferError(f"checkpoint source directory does not exist: {source}")
        candidates = sorted(
            (path for path in source.glob(checkpoint_pattern) if path.is_file()),
            key=lambda path: (path.stat().st_mtime, path.name),
        )
        if not candidates:
            raise TransferError(
                f"no checkpoints matching {checkpoint_pattern!r} in {source}"
            )
        newest = candidates[-1]
        sitrep_path = source / sitrep_name
        resolved_step = int(step or 0)
        if resolved_step <= 0 and sitrep_path.is_file():
            try:
                sitrep_data = read_json(sitrep_path)
                if isinstance(sitrep_data.get("step"), (int, float)):
                    resolved_step = int(sitrep_data["step"])
            except (OSError, ValueError, CheckpointBridgeError):
                resolved_step = 0
        return self.publish_checkpoint(
            newest,
            run_id=run_id,
            step=resolved_step,
            sitrep_path=sitrep_path if sitrep_path.is_file() else None,
            provider=provider,
            bundle_sha256=bundle_sha256,
            notes=notes,
        )

    def _manifest_for(self, run_id: str | None) -> dict[str, Any]:
        if run_id is None:
            handoff_file = self.handoff_path
            if not handoff_file.is_file():
                raise TransferError("no checkpoint has been published yet")
            handoff = read_json(handoff_file)
            run_id = str(handoff.get("run_id") or "")
        if not run_id:
            raise TransferError("run_id is required to locate a checkpoint manifest")
        manifest_path = self.manifests_dir / f"{run_id}.json"
        if not manifest_path.is_file():
            raise TransferError(f"no checkpoint manifest for run {run_id}")
        return read_json(manifest_path)
