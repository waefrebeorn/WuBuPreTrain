"""Atomic two-phase checkpoint commit with checksums and N good generations.

Phase 1 stages and fsyncs a complete copy of the payload plus a SHA-256
manifest inside ``.staging``. Phase 2 atomically renames the staged directory
into place and only then atomically flips ``CURRENT.json``. A crash in either
phase leaves the previous committed generation untouched; ``latest_manifest``
verifies every checksum and falls back to older good generations if a newer
generation is corrupt. Only the last ``keep_generations`` good generations are
retained.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
from typing import Any, Mapping

from .clock import Clock, SystemClock


CHECKPOINT_SCHEMA = "wubu.gpu_resilience.checkpoint"
CURRENT_SCHEMA = "wubu.gpu_resilience.current"


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be staged, published, or verified."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _safe_relpath(name: str) -> str:
    cleaned = name.strip("/")
    if not cleaned or ".." in cleaned.split("/") or not cleaned:
        raise CheckpointError(f"unsafe checkpoint file name: {name!r}")
    return cleaned


@dataclass(frozen=True)
class CheckpointManifest:
    generation: int
    step: int
    token_offset: int
    epoch: int
    created_at: float
    files: dict[str, dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "generation": self.generation,
            "step": self.step,
            "token_offset": self.token_offset,
            "epoch": self.epoch,
            "created_at": self.created_at,
            "files": self.files,
        }

    def canonical_bytes(self) -> bytes:
        return (json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")

    def manifest_sha256(self) -> str:
        return _sha256_bytes(self.canonical_bytes())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CheckpointManifest":
        files = payload.get("files")
        if not isinstance(files, dict):
            raise CheckpointError("manifest missing files table")
        return cls(
            generation=int(payload["generation"]),
            step=int(payload["step"]),
            token_offset=int(payload["token_offset"]),
            epoch=int(payload["epoch"]),
            created_at=float(payload["created_at"]),
            files={str(k): dict(v) for k, v in files.items()},
        )


@dataclass
class StagedCheckpoint:
    generation: int
    staging_dir: Path
    manifest: CheckpointManifest


class CheckpointManager:
    """Two-phase, checksummed generation store."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        keep_generations: int = 3,
        clock: Clock | None = None,
    ) -> None:
        if keep_generations < 1:
            raise ValueError("keep_generations must be >= 1")
        self.root = Path(root).expanduser().resolve()
        self.generations_dir = self.root / "generations"
        self.staging_dir = self.root / ".staging"
        self.current_path = self.root / "CURRENT.json"
        self.keep_generations = int(keep_generations)
        self.clock = clock or SystemClock()
        self.generations_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

    def _generation_dir(self, generation: int) -> Path:
        return self.generations_dir / f"gen-{int(generation):08d}"

    def stage(
        self,
        generation: int,
        payload_files: Mapping[str, str | os.PathLike[str]],
        *,
        step: int,
        token_offset: int,
        epoch: int,
        now: float | None = None,
    ) -> StagedCheckpoint:
        if int(generation) < 1:
            raise CheckpointError("generation must be >= 1")
        created_at = self.clock.now() if now is None else float(now)
        stage_dir = self.staging_dir / f"gen-{int(generation):08d}-{uuid.uuid4().hex}"
        stage_dir.mkdir(parents=True, exist_ok=False)
        files_table: dict[str, dict[str, Any]] = {}
        try:
            for name, source in payload_files.items():
                rel = _safe_relpath(name)
                destination = stage_dir / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(source), destination)
                with destination.open("rb") as handle:
                    os.fsync(handle.fileno())
                files_table[rel] = {
                    "sha256": _sha256_file(destination),
                    "bytes": destination.stat().st_size,
                }
            manifest = CheckpointManifest(
                generation=int(generation),
                step=int(step),
                token_offset=int(token_offset),
                epoch=int(epoch),
                created_at=created_at,
                files=files_table,
            )
            manifest_path = stage_dir / "manifest.json"
            _atomic_write(manifest_path, manifest.canonical_bytes())
            return StagedCheckpoint(generation=int(generation), staging_dir=stage_dir, manifest=manifest)
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    def publish(self, staged: StagedCheckpoint, *, now: float | None = None) -> CheckpointManifest:
        target = self._generation_dir(staged.generation)
        if target.exists():
            raise CheckpointError(f"generation {staged.generation} already exists")
        # Phase 2a: atomically make the generation visible.
        os.replace(staged.staging_dir, target)
        staged.staging_dir = target
        # Phase 2b: atomically advance CURRENT only after the generation is complete.
        if not self.verify_generation(staged.generation):
            raise CheckpointError(f"staged generation {staged.generation} failed verification")
        pointer = {
            "schema": CURRENT_SCHEMA,
            "generation": staged.generation,
            "manifest_sha256": staged.manifest.manifest_sha256(),
        }
        if now is not None:
            pointer["published_at"] = float(now)
        _atomic_write(
            self.current_path,
            (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        self.prune()
        return staged.manifest

    def commit(
        self,
        generation: int,
        payload_files: Mapping[str, str | os.PathLike[str]],
        *,
        step: int,
        token_offset: int,
        epoch: int,
        now: float | None = None,
    ) -> CheckpointManifest:
        staged = self.stage(
            generation,
            payload_files,
            step=step,
            token_offset=token_offset,
            epoch=epoch,
            now=now,
        )
        return self.publish(staged, now=now)

    def list_generations(self) -> list[int]:
        generations: list[int] = []
        if not self.generations_dir.exists():
            return generations
        for path in self.generations_dir.iterdir():
            if not path.is_dir() or not path.name.startswith("gen-"):
                continue
            try:
                generations.append(int(path.name.split("-", 1)[1]))
            except ValueError:
                continue
        return sorted(generations)

    def verify_generation(self, generation: int) -> bool:
        gen_dir = self._generation_dir(generation)
        manifest_path = gen_dir / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = CheckpointManifest.from_dict(payload)
        except Exception:
            return False
        if manifest.generation != int(generation):
            return False
        for name, meta in manifest.files.items():
            path = gen_dir / _safe_relpath(name)
            if not path.is_file():
                return False
            if path.stat().st_size != int(meta.get("bytes", -1)):
                return False
            if _sha256_file(path) != meta.get("sha256"):
                return False
        return True

    def read_current_pointer(self) -> dict[str, Any] | None:
        if not self.current_path.is_file():
            return None
        try:
            payload = json.loads(self.current_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    def latest_manifest(self, *, repair: bool = True) -> CheckpointManifest | None:
        pointer = self.read_current_pointer()
        candidates: list[int] = []
        pointer_generation: int | None = None
        if pointer is not None and "generation" in pointer:
            try:
                pointer_generation = int(pointer["generation"])
            except (TypeError, ValueError):
                pointer_generation = None
        if pointer_generation is not None:
            candidates.append(pointer_generation)
        for generation in reversed(self.list_generations()):
            if generation not in candidates:
                candidates.append(generation)
        for generation in candidates:
            if not self.verify_generation(generation):
                continue
            manifest_path = self._generation_dir(generation) / "manifest.json"
            manifest = CheckpointManifest.from_dict(
                json.loads(manifest_path.read_text(encoding="utf-8"))
            )
            if (
                pointer_generation is not None
                and generation == pointer_generation
                and pointer is not None
                and pointer.get("manifest_sha256") not in (None, manifest.manifest_sha256())
            ):
                # Manifest does not match pointer checksum: treat as corrupt.
                continue
            if repair and pointer_generation != generation:
                self._write_current(generation, manifest)
            return manifest
        return None

    def _write_current(self, generation: int, manifest: CheckpointManifest) -> None:
        pointer = {
            "schema": CURRENT_SCHEMA,
            "generation": int(generation),
            "manifest_sha256": manifest.manifest_sha256(),
        }
        _atomic_write(
            self.current_path,
            (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )

    def prune(self) -> list[int]:
        """Keep the last N good generations; remove corrupt/older generations."""
        good = [g for g in self.list_generations() if self.verify_generation(g)]
        keep = set(good[-self.keep_generations :])
        removed: list[int] = []
        for generation in self.list_generations():
            if generation in keep:
                continue
            shutil.rmtree(self._generation_dir(generation), ignore_errors=True)
            removed.append(generation)
        return removed

    def cleanup_staging(self) -> int:
        """Remove abandoned phase-1 staging directories (safe at any time)."""
        removed = 0
        if self.staging_dir.exists():
            for child in self.staging_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
        return removed
