"""Wire the sync cluster to the real remote executor with one idempotent ``tick``.

Desired state is exactly two free GPU nodes -- ``kaggle_dual_t4`` and
``colab_t4`` -- running concurrently on separate shards with one account per
provider, a hard $0.00 budget cap, and the local CPU trainer as fallback.
Every other provider is rejected at admission.

``ClusterSupervisor.tick()`` is a level-triggered reconciler: it reads the
durable node records, compares them with the provider sessions observed
through :mod:`tools.gpu_full_send.us_gpu_executor`, and only launches when a
desired node is absent, expired, or failed. It never blocks on a session, so
an external cron can call it every few minutes. A live matching session is
never relaunched, tick invocations are serialized with an exclusive ``flock``
plus the fenced coordinator lease from :mod:`tools.gpu_resilience`, and a
``STOP`` file disables every launch and asks live sessions to stop cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_full_send import bundle as bundle_mod
    from tools.gpu_full_send import checkpoint_bridge as bridge_mod
    from tools.gpu_full_send import us_gpu_executor as us_mod
    from tools.gpu_cluster import ckpt as ckpt_mod
    from tools.gpu_resilience import (
        CheckpointManifest,
        CheckpointManager,
        LeaseDenied,
        NodeReport,
        ResilienceConfig,
        ResilienceCoordinator,
        SystemClock,
    )
    from tools.gpu_resilience.config import NodeSpec, ProviderQuota
else:
    from tools.gpu_full_send import bundle as bundle_mod
    from tools.gpu_full_send import checkpoint_bridge as bridge_mod
    from tools.gpu_full_send import us_gpu_executor as us_mod
    from . import ckpt as ckpt_mod
    from tools.gpu_resilience import (
        CheckpointManifest,
        CheckpointManager,
        LeaseDenied,
        NodeReport,
        ResilienceConfig,
        ResilienceCoordinator,
        SystemClock,
    )
    from tools.gpu_resilience.config import NodeSpec, ProviderQuota


SCHEMA_NODE_SESSION = "wubu.gpu_cluster.node_session"
SCHEMA_TICK_REPORT = "wubu.gpu_cluster.tick_report"
SCHEMA_MERGE_LEDGER = "wubu.gpu_cluster.merge_ledger"
SCHEMA_QUARANTINE = "wubu.gpu_cluster.quarantine"
SCHEMA_CHECKPOINT_STATE = "wubu.gpu_cluster.checkpoint_state"
SCHEMA_ATTEMPTS = "wubu.gpu_cluster.attempts"

DESIRED_PROVIDERS: tuple[str, ...] = ("kaggle_dual_t4", "colab_t4")
DESIRED_SHARDS: dict[str, str] = {
    "kaggle_dual_t4": "shard-0",
    "colab_t4": "shard-1",
}
BUDGET_CAP_USD = 0.0
WUBU_MAGIC = b"WUBUWUBU"
REQUIRED_CHECKPOINT_KEYS = (
    "weights_sha256",
    "optimizer_state",
    "rng_state",
    "step",
    "data_offsets",
)
COLAB_STOP_RELATIVE = "STOP"
COLAB_PID_RELATIVE = "run/bootstrap.pid"

# Mirrors the C presets in src/wubu_model.c so a resumed checkpoint picks the
# exact same architecture without re-typing hyperparameters on each tick.
SCALE_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"n_layers": 2, "d_model": 64, "n_heads": 8, "d_ff": 128, "ctx_len": 64},
    "base": {"n_layers": 4, "d_model": 128, "n_heads": 16, "d_ff": 256, "ctx_len": 128},
    "cluster": {"n_layers": 8, "d_model": 256, "n_heads": 32, "d_ff": 512, "ctx_len": 256},
    "thin16": {"n_layers": 16, "d_model": 96, "n_heads": 6, "d_ff": 256, "ctx_len": 64},
}
SCALE_GEOMETRY_KEYS = ("n_layers", "d_model", "d_ff", "n_heads", "ctx_len")


def _read_json_object(path: Path) -> tuple[dict[str, Any], str | None]:
    """Parse a remote JSON artifact, returning ({}, error) instead of raising."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {}, f"{path.name}: {type(exc).__name__}"
    if not isinstance(value, dict):
        return {}, f"{path.name}: not_object"
    return value, None


def scale_from_geometry(geometry: Mapping[str, Any]) -> str | None:
    """Return the scale preset matching the full checkpoint geometry.

    A partial or malformed geometry is never treated as a preset match: the
    caller must fail closed rather than launch an unknown architecture.
    """
    if not geometry:
        return None
    parsed: dict[str, int] = {}
    for key in SCALE_GEOMETRY_KEYS:
        if key not in geometry or geometry[key] is None:
            return None
        try:
            parsed[key] = int(geometry[key])
        except (TypeError, ValueError):
            return None
    matches: list[str] = []
    for name, preset in SCALE_PRESETS.items():
        if all(preset[key] == parsed[key] for key in SCALE_GEOMETRY_KEYS):
            matches.append(name)
    if len(matches) == 1:
        return matches[0]
    return None


def seed_geometry_reason(
    seed_summary: Mapping[str, Any], latest_summary: Mapping[str, Any]
) -> str | None:
    """Reject a seed whose architecture is unknown or differs from latest."""
    seed_scale = scale_from_geometry(dict(seed_summary.get("geometry") or {}))
    latest_scale = scale_from_geometry(dict(latest_summary.get("geometry") or {}))
    if seed_scale is None or latest_scale is None:
        return "unknown_geometry"
    if seed_scale != latest_scale:
        return "incompatible_geometry"
    if ckpt_mod.geometry_mismatches(dict(latest_summary), dict(seed_summary)):
        return "incompatible_geometry"
    return None


class SupervisorError(RuntimeError):
    """Base error for the cluster supervisor."""


class ProviderPolicyError(SupervisorError):
    """A provider outside the two $0 free-GPU nodes was requested."""


class CheckpointCorruption(SupervisorError):
    """A fetched remote checkpoint failed integrity or schema checks."""


CAPACITY_ERROR_MARKERS = (
    "maximum batch gpu session count",
    "toomanyassignmentserror",
    "too many assignments",
)

HOLD_SCHEMA = "wubu.gpu_cluster.hold"
HOLD_FAILURE_THRESHOLD = 3
HOLD_AUTO_RELEASE_MAX = 3
HOLD_AUTO_RELEASE_WINDOW_SEC = 6.0 * 3600.0


def is_capacity_error(detail: str) -> bool:
    """True when a launch failed because the free provider is temporarily full.

    These are admission-control refusals (GPU slot concurrency reached), not
    permanent errors: they must wait and retry without spending failure budget.
    """
    text = str(detail).lower()
    return any(marker in text for marker in CAPACITY_ERROR_MARKERS)


@dataclass(frozen=True)
class DesiredNode:
    """One desired GPU node: provider, shard and single account."""

    node_id: str
    provider: str
    shard: str
    account: str = "primary"
    max_session_sec: float = 9 * 3600.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_desired_nodes() -> tuple[DesiredNode, ...]:
    """Exactly two concurrently running free GPU nodes on separate shards."""
    return (
        DesiredNode(
            node_id="kaggle",
            provider="kaggle_dual_t4",
            shard=DESIRED_SHARDS["kaggle_dual_t4"],
            account="primary",
            max_session_sec=9 * 3600.0,
        ),
        DesiredNode(
            node_id="colab",
            provider="colab_t4",
            shard=DESIRED_SHARDS["colab_t4"],
            account="primary",
            max_session_sec=12 * 3600.0,
        ),
    )


def validate_desired_nodes(
    nodes: Sequence[DesiredNode], *, budget_cap_usd: float = BUDGET_CAP_USD
) -> None:
    """Fail closed on any provider/account/price outside the two-node $0 plan."""
    if float(budget_cap_usd) > 0.0:
        raise ProviderPolicyError(
            f"remote executor is free-tier only: budget cap must be $0.00, got ${budget_cap_usd:.2f}"
        )
    seen_providers: set[str] = set()
    seen_accounts: dict[str, str] = {}
    for node in nodes:
        if node.provider not in DESIRED_PROVIDERS:
            raise ProviderPolicyError(
                f"provider {node.provider!r} is disabled; only {', '.join(DESIRED_PROVIDERS)} may run"
            )
        if node.provider in seen_providers:
            raise ProviderPolicyError(
                f"provider {node.provider!r} appears more than once: at most one session per provider"
            )
        seen_providers.add(node.provider)
        previous = seen_accounts.get(node.provider)
        if previous is not None and previous != node.account:
            raise ProviderPolicyError(
                f"provider {node.provider!r} permits one account; {previous!r} != {node.account!r}"
            )
        seen_accounts[node.provider] = node.account


@dataclass
class SessionHandle:
    """Durable identity of one launched remote session."""

    provider: str
    node_id: str
    shard: str
    session_id: str
    attempt: int
    attempt_token: str
    started_at: float
    deadline_epoch: float
    account: str = "primary"
    status: str = "running"
    stop_requested: bool = False
    last_heartbeat: float = 0.0
    step: int = 0
    token_offset: int = 0
    gpu_seconds: float = 0.0
    gpu_utilization: float = 0.0
    tokens_per_second: float = 0.0
    shard_offset: int = 0
    descriptor: dict[str, Any] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("descriptor", None)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SessionHandle":
        return cls(
            provider=str(payload["provider"]),
            node_id=str(payload["node_id"]),
            shard=str(payload["shard"]),
            session_id=str(payload["session_id"]),
            attempt=int(payload.get("attempt", 1)),
            attempt_token=str(payload.get("attempt_token", "")),
            started_at=float(payload.get("started_at", 0.0)),
            deadline_epoch=float(payload.get("deadline_epoch", 0.0)),
            account=str(payload.get("account", "primary")),
            status=str(payload.get("status", "running")),
            stop_requested=bool(payload.get("stop_requested", False)),
            last_heartbeat=float(payload.get("last_heartbeat", 0.0)),
            step=int(payload.get("step", 0)),
            token_offset=int(payload.get("token_offset", 0)),
            gpu_seconds=float(payload.get("gpu_seconds", 0.0)),
            gpu_utilization=float(payload.get("gpu_utilization", 0.0)),
            tokens_per_second=float(payload.get("tokens_per_second", 0.0)),
            shard_offset=int(payload.get("shard_offset", 0)),
            descriptor=dict(payload.get("descriptor", {})),
        )


# ---------------------------------------------------------------------------
# Provider seam: real executors from tools.gpu_full_send
# ---------------------------------------------------------------------------


class FullSendSessionBackend:
    """Non-blocking session lifecycle over the real ``gpu_full_send`` backends.

    ``USGPUExecutor.execute`` is a blocking poll loop intended for one-shot
    launches. ``tick`` needs the opposite: start a remote session and return,
    then observe it on later ticks. This wrapper reuses the same
    ``KaggleBackend`` / ``ColabBackend`` primitives without waiting for a run.
    """

    kind = "gpu_full_send"

    def __init__(
        self,
        root: Path,
        *,
        kaggle: Any | None = None,
        colab: Any | None = None,
        bundle_path: str | os.PathLike[str] | None = None,
        steps: int = 500,
        lr_horizon: int = 0,
        max_seconds: float = 0.0,
        batch: int = 16,
        workers: int = 4,
        scale: str = "base",
        seed: int = 42,
        step_timeout_sec: float = 120.0,
        cluster_transport: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.kaggle = kaggle if kaggle is not None else us_mod.KaggleBackend()
        self.colab = colab if colab is not None else us_mod.ColabBackend(self.root)
        self.bundle_path = Path(bundle_path) if bundle_path else None
        self.steps = int(steps)
        self.lr_horizon = int(lr_horizon)
        self.max_seconds = float(max_seconds)
        self.batch = int(batch)
        self.workers = int(workers)
        self.scale = str(scale)
        self.seed = int(seed)
        self.step_timeout_sec = float(step_timeout_sec)
        self.cluster_transport = cluster_transport

    def _remote_paths(
        self, node: DesiredNode, *, root: str | None = None
    ) -> dict[str, str]:
        """Remote paths shared by the launch env and the stop/collector code."""
        if node.provider == us_mod.KAGGLE_PROVIDER_KEY:
            stop = f"{us_mod.KAGGLE_REMOTE}/run/STOP"
            shared = f"{us_mod.KAGGLE_REMOTE}/checkpoints"
        else:
            base = root or us_mod.COLAB_REMOTE
            stop = us_mod.colab_abs_path(COLAB_STOP_RELATIVE, root=base)
            shared = us_mod.colab_abs_path("checkpoints", root=base)
        return {"stop": stop, "shared": shared}

    def _bootstrap_env(
        self, node: DesiredNode, *, root: str | None = None
    ) -> dict[str, str]:
        paths = self._remote_paths(node, root=root)
        transport = (
            self.cluster_transport
            or os.environ.get("WUBU_CLUSTER_TRANSPORT")
            or f"local:{paths['shared']}/transport"
        )
        return {
            "WUBU_PROVIDER_KEY": node.provider,
            "WUBU_CLUSTER_TRANSPORT": transport,
            "WUBU_CLUSTER_NODE_ID": node.node_id,
            "WUBU_CLUSTER_SHARD": node.shard,
            "WUBU_SHARED_CHECKPOINT_DIR": paths["shared"],
            "WUBU_STOP_FILE": paths["stop"],
        }

    def available(self, provider: str) -> tuple[bool, str]:
        if provider not in DESIRED_PROVIDERS:
            return False, f"provider {provider!r} is disabled"
        if provider == us_mod.KAGGLE_PROVIDER_KEY:
            return self.kaggle.available()
        return self.colab.available()

    def _bundle_bytes(self) -> bytes:
        if self.bundle_path is not None and self.bundle_path.is_file():
            return self.bundle_path.read_bytes()
        target = self.root / "dist" / bundle_mod.BUNDLE_NAME
        built = bundle_mod.build_bundle(self.root, target)
        return Path(built["bundle_path"]).read_bytes()

    def _bootstrap_argv(
        self,
        *,
        deadline_epoch: float,
        resume_remote: str,
        save_remote: str,
    ) -> list[str]:
        argv = [
            "bash",
            bundle_mod.BOOTSTRAP_ARCNAME,
            "--steps",
            str(self.steps),
            "--batch",
            str(self.batch),
            "--workers",
            str(self.workers),
            "--scale",
            self.scale,
            "--seed",
            str(self.seed),
            "--session-deadline-epoch",
            str(int(deadline_epoch)),
            "--save",
            save_remote,
        ]
        if self.lr_horizon > 0:
            argv.extend(["--lr-horizon", str(self.lr_horizon)])
        if self.max_seconds > 0.0:
            argv.extend(["--max-seconds", str(int(self.max_seconds))])
        if resume_remote:
            argv.extend(["--resume", resume_remote])
        return argv

    def launch(
        self,
        node: DesiredNode,
        *,
        run_id: str,
        attempt: int,
        attempt_token: str,
        deadline_epoch: float,
        resume_bytes: bytes | None,
        now: float,
    ) -> SessionHandle:
        bundle_bytes = self._bundle_bytes()
        remaining = max(60.0, float(deadline_epoch) - float(now))
        if node.provider == us_mod.KAGGLE_PROVIDER_KEY:
            session = self.kaggle.allocate(
                node.provider, run_id=f"{run_id}-{node.shard}"
            )
            self.kaggle.upload(
                session,
                bundle_bytes=bundle_bytes,
                resume_bytes=resume_bytes,
            )
            save_remote = f"{us_mod.KAGGLE_REMOTE}/checkpoints/{us_mod.KAGGLE_CHECKPOINT_NAME}"
            resume_remote = (
                f"{us_mod.KAGGLE_REMOTE}/checkpoints/{us_mod.KAGGLE_RESUME_NAME}"
                if resume_bytes is not None
                else ""
            )
            argv = self._bootstrap_argv(
                deadline_epoch=deadline_epoch,
                resume_remote=resume_remote,
                save_remote=save_remote,
            )
            self.kaggle.start(
                session,
                bootstrap_argv=argv,
                resume_remote=resume_remote,
                save_remote=save_remote,
                run_timeout_sec=remaining,
                env=self._bootstrap_env(node),
            )
            session_id = session.kernel_ref
            descriptor = asdict(session)
        else:
            session = self.colab.allocate(
                node.provider, run_id=f"{run_id}-{node.shard}"
            )
            root = session.remote
            save_remote = us_mod.colab_abs_path(
                us_mod.COLAB_CHECKPOINT_REMOTE, root=root
            )
            resume_remote = (
                us_mod.colab_abs_path(us_mod.COLAB_RESUME_REMOTE, root=root)
                if resume_bytes is not None
                else ""
            )
            argv = self._bootstrap_argv(
                deadline_epoch=deadline_epoch,
                resume_remote=resume_remote,
                save_remote=save_remote,
            )
            self.colab.run_script(
                session,
                us_mod._colab_prepare_code(root),
                timeout=self.step_timeout_sec,
            )
            self.colab.put(
                session,
                us_mod.colab_proxy_path(
                    us_mod.colab_abs_path(us_mod.COLAB_BUNDLE_REMOTE, root=root)
                ),
                bundle_bytes,
            )
            if resume_bytes is not None:
                self.colab.put(
                    session,
                    us_mod.colab_proxy_path(resume_remote),
                    resume_bytes,
                )
            self.colab.run_script(
                session,
                us_mod._colab_extract_code(root),
                timeout=self.step_timeout_sec,
            )
            started = self.colab.run_script(
                session,
                us_mod._colab_start_code(
                    remote=root,
                    argv=argv,
                    save_path=save_remote,
                    resume_path=resume_remote,
                    env=self._bootstrap_env(node, root=root),
                ),
                timeout=self.step_timeout_sec,
            )
            if not started.get("started"):
                raise SupervisorError("colab bootstrap did not start")
            session_id = f"colab:{session.account}:{session.endpoint}"
            descriptor = us_mod._colab_descriptor(session)
        return SessionHandle(
            provider=node.provider,
            node_id=node.node_id,
            shard=node.shard,
            session_id=session_id,
            attempt=int(attempt),
            attempt_token=attempt_token,
            started_at=float(now),
            deadline_epoch=float(deadline_epoch),
            account=node.account,
            status="running",
            last_heartbeat=float(now),
            descriptor=descriptor,
        )

    def _kaggle_session(self, handle: SessionHandle) -> Any:
        payload = dict(handle.descriptor)
        return us_mod.KaggleSession(
            provider_key=str(payload.get("provider_key", handle.provider)),
            username=str(payload.get("username", "")),
            slug=str(payload.get("slug", "")),
            kernel_ref=str(payload.get("kernel_ref", handle.session_id)),
            dataset_ref=str(payload.get("dataset_ref", "")),
            created_at=str(payload.get("created_at", "")),
        )

    def _colab_session(self, handle: SessionHandle) -> Any:
        payload = dict(handle.descriptor)
        return us_mod.ColabSession(
            provider_key=str(payload.get("provider_key", handle.provider)),
            account=str(payload.get("account", "")),
            endpoint=str(payload.get("endpoint", "")),
            proxy_url=str(payload.get("proxy_url", "")),
            proxy_token=str(payload.get("proxy_token", "")),
            remote=str(payload.get("remote", us_mod.COLAB_REMOTE)),
            created_at=str(payload.get("created_at", "")),
        )

    def status(self, handle: SessionHandle) -> str:
        if handle.provider == us_mod.KAGGLE_PROVIDER_KEY:
            raw = str(self.kaggle.status(self._kaggle_session(handle)) or "").lower()
            if "." in raw:
                raw = raw.rsplit(".", 1)[-1]
            if raw in ("queued", "running", "pending", "starting", "building", "initializing", "provisioning"):
                return "running"
            if raw in ("complete", "completed", "success", "succeeded"):
                return "complete"
            if raw in (
                "error",
                "errored",
                "failed",
                "canceled",
                "cancelled",
                "cancel_acknowledged",
                "cancel_requested",
                "cancelacknowledged",
                "cancelrequested",
            ):
                return "failed"
            # Unknown non-terminal state must never delete a live kernel.
            return "running"
        session = self._colab_session(handle)
        root = session.remote
        result_path = us_mod.colab_proxy_path(
            us_mod.colab_abs_path(us_mod.COLAB_RESULT_REMOTE, root=root)
        )
        try:
            raw = self.colab.read(session, result_path)
        except FileNotFoundError:
            try:
                self.colab.read(
                    session,
                    us_mod.colab_proxy_path(
                        us_mod.colab_abs_path(COLAB_PID_RELATIVE, root=root)
                    ),
                )
            except FileNotFoundError:
                return "missing"
            return "running"
        try:
            result = json.loads(raw.decode("utf-8"))
        except ValueError:
            return "failed"
        return "complete" if int(result.get("returncode", 1)) == 0 else "failed"

    def collect(self, handle: SessionHandle, dest_dir: Path) -> dict[str, Any]:
        """Fetch the remote checkpoint + telemetry without waiting for a run."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_bytes: bytes | None = None
        sitrep: dict[str, Any] = {}
        bootstrap: dict[str, Any] = {}
        logs: list[dict[str, str]] = []
        parse_errors: list[str] = []
        if handle.provider == us_mod.KAGGLE_PROVIDER_KEY:
            self.kaggle.download(self._kaggle_session(handle), dest_dir)
            for path in dest_dir.rglob(us_mod.KAGGLE_CHECKPOINT_NAME):
                checkpoint_bytes = path.read_bytes()
                break
            for path in dest_dir.rglob(us_mod.KAGGLE_SITREP_NAME):
                sitrep, error = _read_json_object(path)
                if error:
                    parse_errors.append(error)
                break
            for path in dest_dir.rglob(us_mod.KAGGLE_RESULT_NAME):
                bootstrap, error = _read_json_object(path)
                if error:
                    parse_errors.append(error)
                break
            for path in sorted(dest_dir.rglob("*")):
                if not path.is_file():
                    continue
                name = path.name
                if name not in (
                    "bootstrap.log",
                    "wubu_remote_train.log",
                    us_mod.KAGGLE_RESULT_NAME,
                ):
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                logs.append({"name": path.relative_to(dest_dir).as_posix(), "text": text[-65536:]})
            return {
                "checkpoint_bytes": checkpoint_bytes,
                "sitrep": sitrep,
                "bootstrap_result": bootstrap,
                "logs": logs,
                "parse_errors": parse_errors,
            }
        session = self._colab_session(handle)
        root = session.remote
        for relative in ("run/bootstrap.log", "checkpoints/wubu_remote_train.log"):
            try:
                raw = self.colab.read(
                    session,
                    us_mod.colab_proxy_path(
                        us_mod.colab_abs_path(relative, root=root)
                    ),
                )
            except Exception:  # noqa: BLE001 - logs are best effort
                continue
            logs.append(
                {
                    "name": relative,
                    "text": raw.decode("utf-8", errors="replace")[-65536:],
                }
            )
        try:
            checkpoint_bytes = self.colab.read(
                session,
                us_mod.colab_proxy_path(
                    us_mod.colab_abs_path(us_mod.COLAB_CHECKPOINT_REMOTE, root=root)
                ),
            )
        except FileNotFoundError:
            checkpoint_bytes = None
        except Exception:  # noqa: BLE001 - transient proxy failure
            checkpoint_bytes = None
        try:
            sitrep = json.loads(
                self.colab.read(
                    session,
                    us_mod.colab_proxy_path(
                        us_mod.colab_abs_path(us_mod.COLAB_SITREP_REMOTE, root=root)
                    ),
                ).decode("utf-8")
            )
        except Exception:  # noqa: BLE001 - logs are best effort
            sitrep = {}
        try:
            bootstrap = json.loads(
                self.colab.read(
                    session,
                    us_mod.colab_proxy_path(
                        us_mod.colab_abs_path(us_mod.COLAB_RESULT_REMOTE, root=root)
                    ),
                ).decode("utf-8")
            )
        except Exception:  # noqa: BLE001 - logs are best effort
            bootstrap = {}
        return {
            "checkpoint_bytes": checkpoint_bytes,
            "sitrep": sitrep,
            "bootstrap_result": bootstrap,
            "logs": logs,
        }

    def request_stop(self, handle: SessionHandle) -> dict[str, Any]:
        if handle.provider != us_mod.COLAB_PROVIDER_KEY:
            # Kaggle kernels expose no shared filesystem, so the only real stop
            # channel is deleting the running kernel (which also cancels it).
            result = self.kaggle.release(self._kaggle_session(handle))
            stopped = bool(result.get("kernel_deleted", False))
            return {
                "stop_requested": stopped,
                "channel": "kaggle_kernel_delete",
                "release": result,
            }
        session = self._colab_session(handle)
        root = session.remote
        target = us_mod.colab_proxy_path(
            us_mod.colab_abs_path(COLAB_STOP_RELATIVE, root=root)
        )
        self.colab.put(session, target, b"stop\n")
        return {"stop_requested": True, "channel": "colab_stop_file"}

    def release(self, handle: SessionHandle) -> dict[str, Any]:
        if handle.provider == us_mod.KAGGLE_PROVIDER_KEY:
            return self.kaggle.release(self._kaggle_session(handle))
        return self.colab.release(self._colab_session(handle))


# ---------------------------------------------------------------------------
# Checkpoint verification / commit
# ---------------------------------------------------------------------------


def checkpoint_fingerprint(checkpoint_bytes: bytes) -> str:
    return hashlib.sha256(checkpoint_bytes).hexdigest()


def merge_checkpoint_files(
    base_path: str | os.PathLike[str],
    delta_paths: Sequence[str | os.PathLike[str]],
    out_path: str | os.PathLike[str],
    *,
    outer_bin: str | os.PathLike[str],
    round_id: int = 0,
    step_add: int = 0,
    tokens_add: int = 0,
) -> dict[str, Any]:
    """Merge same-shape checkpoints through the DiLoCo outer optimizer."""
    from tools.gpu_cluster.outer import run_outer
    from tools.gpu_cluster.protocol import OuterSpec

    out = Path(out_path)
    deltas = [
        {"path": str(path), "weight": 1.0, "staleness": 0.0}
        for path in delta_paths
    ]
    report = run_outer(
        outer_bin,
        base_path=str(base_path),
        deltas=deltas,
        out_path=str(out),
        outer=OuterSpec(),
        step_add=int(step_add),
        tokens_add=int(tokens_add),
        round_id=int(round_id),
    )
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("outer optimizer produced no merged artifact")
    data = out.read_bytes()
    return {
        "merged": True,
        "path": str(out),
        "sha256": checkpoint_fingerprint(data),
        "bytes": len(data),
        "report": report,
    }


def validate_checkpoint_state(
    state: Mapping[str, Any],
    checkpoint_bytes: bytes,
) -> dict[str, Any]:
    """Validate the required save fields and file integrity, fail closed."""
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in state]
    if missing:
        raise CheckpointCorruption(f"checkpoint state missing required keys: {missing}")
    if not isinstance(state.get("data_offsets"), dict) or not state["data_offsets"]:
        raise CheckpointCorruption("checkpoint state missing per-shard data_offsets")
    if not isinstance(state.get("rng_state"), (int, float, str)):
        raise CheckpointCorruption("checkpoint state has invalid rng_state")
    if int(state.get("step", -1)) < 0:
        raise CheckpointCorruption("checkpoint state has invalid step")
    if not checkpoint_bytes.startswith(WUBU_MAGIC):
        raise CheckpointCorruption(
            "checkpoint bytes lack the self-describing .wubu magic header"
        )
    digest = checkpoint_fingerprint(checkpoint_bytes)
    expected = str(state.get("weights_sha256") or "").strip()
    if not expected:
        raise CheckpointCorruption(
            "checkpoint state missing weights_sha256 (refusing an unverifiable upload)"
        )
    if expected != digest:
        raise CheckpointCorruption(
            f"checkpoint sha256 mismatch: manifest {expected} != bytes {digest}"
        )
    return {"weights_sha256": digest, "bytes": len(checkpoint_bytes)}


class ClusterCheckpointStore:
    """Atomic temp -> verify -> commit checkpoint store (two-phase)."""

    def __init__(self, root: Path, *, clock: Any | None = None) -> None:
        self.root = Path(root)
        self.clock = clock or SystemClock()
        self.manager = CheckpointManager(
            self.root, keep_generations=3, clock=self.clock
        )
        self.quarantine_dir = self.root / "quarantine"

    def commit(
        self,
        *,
        generation: int,
        step: int,
        token_offset: int,
        epoch: int,
        checkpoint_bytes: bytes,
        state: dict[str, Any],
        now: float,
    ) -> CheckpointManifest:
        verified = validate_checkpoint_state(state, checkpoint_bytes)
        payload_state = dict(state)
        payload_state["weights_sha256"] = verified["weights_sha256"]
        payload_state["bytes"] = verified["bytes"]
        payload_state.setdefault("schema", SCHEMA_CHECKPOINT_STATE)
        with tempfile.TemporaryDirectory(prefix="wubu_cluster_ckpt_") as tmp:
            tmp_dir = Path(tmp)
            weights_path = tmp_dir / "weights.wubu"
            state_path = tmp_dir / "state.json"
            with weights_path.open("wb") as handle:
                handle.write(checkpoint_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            with state_path.open("w", encoding="utf-8") as handle:
                json.dump(payload_state, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            manifest = self.manager.commit(
                generation,
                {"weights.wubu": weights_path, "state.json": state_path},
                step=int(step),
                token_offset=int(token_offset),
                epoch=int(epoch),
                now=now,
            )
        return manifest

    def quarantine(self, *, provider: str, reason: str, checkpoint_bytes: bytes, now: float) -> dict[str, Any]:
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        path = self.quarantine_dir / f"{provider}-{int(now)}-{uuid.uuid4().hex[:8]}.json"
        payload = {
            "schema": SCHEMA_QUARANTINE,
            "provider": provider,
            "reason": str(reason),
            "bytes": len(checkpoint_bytes),
            "sha256": checkpoint_fingerprint(checkpoint_bytes),
            "quarantined_at": float(now),
        }
        bridge_mod.atomic_write_json(path, payload)
        return payload

    def latest(self) -> CheckpointManifest | None:
        return self.manager.latest_manifest()

    def read_state(self, manifest: CheckpointManifest) -> dict[str, Any]:
        state_path = (
            self.manager._generation_dir(manifest.generation) / "state.json"
        )
        return json.loads(state_path.read_text(encoding="utf-8"))

    @staticmethod
    def _resumable_for_shard(
        state: Mapping[str, Any], shard: str | None
    ) -> bool:
        if shard is None:
            return True
        if bool(state.get("merged")):
            return True
        owner = str(state.get("shard") or "")
        if owner in ("merged", "seed"):
            return True
        return owner == str(shard)

    def latest_weights_bytes(self, *, shard: str | None = None) -> bytes | None:
        for generation in reversed(self.manager.list_generations()):
            generation_dir = self.manager._generation_dir(generation)
            weights_path = generation_dir / "weights.wubu"
            state_path = generation_dir / "state.json"
            if not weights_path.is_file() or not state_path.is_file():
                continue
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not self._resumable_for_shard(state, shard):
                continue
            return weights_path.read_bytes()
        return None


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------


@dataclass
class TickResult:
    ok: bool
    leader: bool
    stopped: bool
    busy: bool
    launched: list[dict[str, Any]] = field(default_factory=list)
    merges: list[dict[str, Any]] = field(default_factory=list)
    nodes: list[dict[str, Any]] = field(default_factory=list)
    quarantine: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_TICK_REPORT,
            "ok": bool(self.ok),
            "leader": bool(self.leader),
            "stopped": bool(self.stopped),
            "busy": bool(self.busy),
            "launched": list(self.launched),
            "merges": list(self.merges),
            "nodes": list(self.nodes),
            "quarantine": list(self.quarantine),
            "metrics": dict(self.metrics),
            "error": self.error,
        }


class ClusterSupervisor:
    """Reconcile the two desired free GPU nodes against live sessions."""

    def __init__(
        self,
        root: Path,
        state_dir: Path,
        *,
        backends: Any | None = None,
        clock: Any | None = None,
        desired: Sequence[DesiredNode] | None = None,
        stop_file: str | os.PathLike[str] | None = None,
        run_id: str | None = None,
        steps: int = 500,
        batch: int = 16,
        workers: int = 4,
        scale: str = "base",
        seed: int = 42,
        bundle_path: str | os.PathLike[str] | None = None,
        config: ResilienceConfig | None = None,
        host_id: str | None = None,
        live: bool = False,
        seed_ckpt: str | os.PathLike[str] | None = None,
        export_ckpt: str | os.PathLike[str] | None = None,
        session_minutes: float | None = None,
    ) -> None:
        self.root = Path(root)
        self.state_dir = Path(state_dir)
        self.cluster_dir = self.state_dir / "cluster"
        self.nodes_dir = self.cluster_dir / "nodes"
        self.sessions_dir = self.cluster_dir / "sessions"
        self.merged_dir = self.cluster_dir / "merged"
        self.quarantine_dir = self.cluster_dir / "quarantine"
        self.logs_dir = self.cluster_dir / "logs"
        self.hold_path = self.cluster_dir / "HOLD"
        self.tick_lock_path = self.cluster_dir / "tick.lock"
        self.stop_file = (
            Path(stop_file) if stop_file is not None else self.state_dir / "STOP"
        )
        for directory in (
            self.nodes_dir,
            self.sessions_dir,
            self.merged_dir,
            self.quarantine_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.clock = clock or SystemClock()
        self.desired = tuple(desired) if desired is not None else default_desired_nodes()
        validate_desired_nodes(self.desired)
        self.run_id = run_id or "wubu-cluster"
        self.host_id = host_id or f"{os.uname().nodename}:{os.getpid()}"
        self.live = bool(live)
        self.steps = int(steps)
        self.scale = str(scale)
        self.seed_ckpt = Path(seed_ckpt) if seed_ckpt else None
        self.export_ckpt = Path(export_ckpt) if export_ckpt else None
        self.session_minutes = (
            float(session_minutes)
            if session_minutes is not None and float(session_minutes) > 0.0
            else None
        )
        self.training_state_path = self.cluster_dir / "training.json"
        self._training_state = self._load_training_state()
        self.last_scale: str | None = None

        self.backends = backends or FullSendSessionBackend(
            self.root,
            bundle_path=bundle_path,
            steps=steps,
            batch=batch,
            workers=workers,
            scale=scale,
            seed=seed,
        )

        resilience_cfg = config or self._default_resilience_config()
        self.coordinator = ResilienceCoordinator.from_config(
            resilience_cfg,
            checkpoint_root=self.cluster_dir / "checkpoints",
            clock=self.clock,
            coordinator_id=self.host_id,
        )
        self.checkpoint_store = ClusterCheckpointStore(
            self.cluster_dir / "checkpoints", clock=self.clock
        )

    def _default_resilience_config(self) -> ResilienceConfig:
        base = ResilienceConfig()
        # Kaggle/Colab enforce a 2-concurrent-session admission cap (handled as
        # a temporary capacity wait) and a 30 GPU-hour weekly budget.  The
        # ledger's ``max_sessions`` must not model the concurrency cap as a
        # weekly session count or two failures would idle the cluster for 7
        # days; the weekly limit here is the GPU-hour budget.
        providers = (
            ProviderQuota(
                provider="kaggle_dual_t4",
                max_sessions=32,
                max_gpu_hours=base.provider("kaggle_dual_t4").max_gpu_hours,
                window_sec=base.provider("kaggle_dual_t4").window_sec,
                cooldown_sec=base.provider("kaggle_dual_t4").cooldown_sec,
                stagger_sec=0.0,
                account_id="primary",
            ),
            ProviderQuota(
                provider="colab_t4",
                max_sessions=32,
                max_gpu_hours=base.provider("colab_t4").max_gpu_hours,
                window_sec=base.provider("colab_t4").window_sec,
                cooldown_sec=base.provider("colab_t4").cooldown_sec,
                stagger_sec=0.0,
                account_id="primary",
            ),
            ProviderQuota(
                provider="cpu",
                max_sessions=base.provider("cpu").max_sessions,
                max_gpu_hours=base.provider("cpu").max_gpu_hours,
                window_sec=0.0,
                cooldown_sec=0.0,
                stagger_sec=0.0,
                account_id="primary",
            ),
        )
        nodes = (
            NodeSpec(
                name="kaggle",
                provider="kaggle_dual_t4",
                shard_count=1,
                max_session_sec=9 * 3600.0,
                account_id="primary",
            ),
            NodeSpec(
                name="colab",
                provider="colab_t4",
                shard_count=1,
                max_session_sec=12 * 3600.0,
                account_id="primary",
            ),
            NodeSpec(
                name="cpu",
                provider="cpu",
                shard_count=1,
                max_session_sec=0.0,
                account_id="primary",
            ),
        )
        return base.with_overrides(
            state_dir=str(self.cluster_dir / "resilience"),
            state_namespace="wubu-gpu-cluster",
            providers=providers,
            nodes=nodes,
        )

    # -- training state / checkpoint helpers ----------------------------

    def _load_training_state(self) -> dict[str, Any]:
        if self.training_state_path.is_file():
            try:
                payload = json.loads(self.training_state_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    return payload
            except (OSError, ValueError):
                pass
        return {}

    def _save_training_state(self) -> None:
        self.training_state_path.parent.mkdir(parents=True, exist_ok=True)
        bridge_mod.atomic_write_json(self.training_state_path, self._training_state)

    def _lr_horizon(self) -> int:
        """Fixed LR schedule horizon persisted across sessions and resumes."""
        horizon = int(self._training_state.get("lr_horizon") or 0)
        if horizon <= 0:
            horizon = max(1, int(self.steps))
            self._training_state["lr_horizon"] = horizon
            self._save_training_state()
        return horizon

    def _scale_for_bytes(
        self, checkpoint_bytes: bytes | None
    ) -> tuple[str | None, dict[str, Any] | None, str | None]:
        """Return ``(scale, summary, error_reason)`` for a checkpoint payload.

        Unreadable checkpoints and geometries outside the known presets fail
        closed (``error_reason`` set) instead of silently falling back.
        """
        if not checkpoint_bytes:
            return None, None, None
        digest = hashlib.sha256(checkpoint_bytes).hexdigest()
        cache = self._training_state.setdefault("scale_by_sha", {})
        cached = cache.get(digest)
        if isinstance(cached, str) and cached:
            return cached, None, None
        try:
            with tempfile.TemporaryDirectory(prefix="wubu_scale_probe_") as tmp:
                probe = Path(tmp) / "probe.wubu"
                probe.write_bytes(checkpoint_bytes)
                summary = ckpt_mod.summarize_checkpoint(probe)
        except Exception:  # noqa: BLE001 - fail closed on corrupt checkpoints
            return None, None, "checkpoint_unreadable"
        scale = scale_from_geometry(summary.get("geometry") or {})
        if scale is None:
            return None, summary, "unknown_checkpoint_geometry"
        cache[digest] = scale
        self._save_training_state()
        return scale, summary, None

    def _session_steps(self, max_seconds: float, horizon_remaining: int) -> int:
        """Size a session's step count from ``--session-minutes`` and the measured rate."""
        remaining = max(1, int(horizon_remaining))
        if self.session_minutes is None or max_seconds <= 0.0:
            return remaining
        rate = float(self._training_state.get("steps_per_second") or 0.0)
        if not math.isfinite(rate) or rate <= 0.0:
            return remaining
        budgeted = max(1, int(math.floor(max_seconds * rate)))
        return min(remaining, budgeted)

    def _configure_backend(
        self,
        *,
        steps: int,
        lr_horizon: int,
        scale: str,
        max_seconds: float,
    ) -> None:
        for attr, value in (
            ("steps", int(steps)),
            ("lr_horizon", int(lr_horizon)),
            ("scale", str(scale)),
            ("max_seconds", float(max_seconds)),
        ):
            try:
                setattr(self.backends, attr, value)
            except Exception:  # noqa: BLE001 - fake backends may be frozen
                pass
        self.last_scale = str(scale)

    def _validation_path(self) -> Path | None:
        for candidate in (
            self.cluster_dir / "val.txt",
            self.root / "data" / "wubu_val.txt",
        ):
            try:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate
            except OSError:
                continue
        return None

    def _export_latest(self) -> dict[str, Any] | None:
        if self.export_ckpt is None:
            return None
        data = self.checkpoint_store.latest_weights_bytes()
        if data is None:
            return None
        self.export_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.export_ckpt.with_name(
            f".{self.export_ckpt.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        try:
            with open(tmp, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.export_ckpt)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return {
            "path": str(self.export_ckpt),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }

    def _maybe_adopt_seed(self, now: float, result: TickResult) -> dict[str, Any] | None:
        """Adopt --seed-ckpt when it beats the cluster latest on the same val set."""
        if self.seed_ckpt is None:
            return None
        if not self.seed_ckpt.is_file():
            return {"adopted": False, "reason": "seed_missing"}
        latest = self.checkpoint_store.latest()
        latest_bytes = self.checkpoint_store.latest_weights_bytes()
        try:
            seed_bytes = self.seed_ckpt.read_bytes()
        except OSError as exc:
            return {"adopted": False, "reason": f"seed_unreadable:{type(exc).__name__}"}
        seed_sha = hashlib.sha256(seed_bytes).hexdigest()
        if latest is None or latest_bytes is None:
            try:
                with tempfile.TemporaryDirectory(prefix="wubu_seed_store_") as tmp:
                    seed_path = Path(tmp) / "seed.wubu"
                    seed_path.write_bytes(seed_bytes)
                    seed_summary = ckpt_mod.summarize_checkpoint(seed_path)
            except Exception as exc:  # noqa: BLE001 - fail closed on bad seed
                return {
                    "adopted": False,
                    "reason": f"seed_unreadable:{type(exc).__name__}",
                }
            state = {
                "schema": SCHEMA_CHECKPOINT_STATE,
                "weights_sha256": seed_sha,
                "optimizer_state": True,
                "rng_state": 0,
                "step": int(seed_summary.get("step") or 0),
                "data_offsets": {
                    "seed": int(seed_summary.get("tokens_seen") or 0)
                },
                "provider": "seed",
                "shard": "seed",
                "source": "seed_store_init",
            }
            try:
                manifest = self.checkpoint_store.commit(
                    generation=max(int(self.coordinator.generation), 0) + 1,
                    step=int(state["step"]),
                    token_offset=int(seed_summary.get("tokens_seen") or 0),
                    epoch=self.coordinator.epoch,
                    checkpoint_bytes=seed_bytes,
                    state=state,
                    now=now,
                )
            except Exception as exc:  # noqa: BLE001 - fail closed
                return {
                    "adopted": False,
                    "reason": f"seed_commit_failed:{type(exc).__name__}",
                }
            self.coordinator.generation = manifest.generation
            self.coordinator.step = max(self.coordinator.step, int(state["step"]))
            self.coordinator.token_offset = max(
                self.coordinator.token_offset,
                int(seed_summary.get("tokens_seen") or 0),
            )
            decision = {
                "adopted": True,
                "reason": "seeded_empty_store",
                "seed_sha256": seed_sha,
                "generation": manifest.generation,
                "step": int(state["step"]),
                "at": float(now),
            }
            exported = self._export_latest()
            if exported is not None:
                decision["export"] = exported
            self._record_outcome(
                "seed",
                {
                    "outcome": "seed_committed",
                    "seed_sha256": seed_sha,
                    "step": int(state["step"]),
                    "at": now,
                },
            )
            result.merges.append(
                {
                    "provider": "seed",
                    "seed_sha256": seed_sha,
                    "adopted": True,
                    "generation": manifest.generation,
                }
            )
            return decision
        if seed_bytes == latest_bytes:
            return {"adopted": False, "reason": "already_latest"}
        val_path = self._validation_path()
        binary = self.root / "wubu_fast"
        if val_path is None:
            return {"adopted": False, "reason": "no_validation_data"}
        if not binary.is_file():
            return {"adopted": False, "reason": "no_binary"}
        val_sha = hashlib.sha256(val_path.read_bytes()).hexdigest()
        seed_sha = hashlib.sha256(seed_bytes).hexdigest()
        latest_sha = hashlib.sha256(latest_bytes).hexdigest()
        key = f"{seed_sha}:{latest_sha}:{val_sha}"
        decisions = self._training_state.setdefault("seed_adoption", {})
        previous = decisions.get(key)
        if isinstance(previous, dict):
            return previous
        try:
            from tools.gpu_cluster.coordinator import run_eval
        except Exception as exc:  # noqa: BLE001
            return {"adopted": False, "reason": f"eval_import_failed:{type(exc).__name__}"}
        try:
            with tempfile.TemporaryDirectory(prefix="wubu_adopt_eval_") as tmp:
                seed_path = Path(tmp) / "seed.wubu"
                latest_path = Path(tmp) / "latest.wubu"
                seed_path.write_bytes(seed_bytes)
                latest_path.write_bytes(latest_bytes)
                try:
                    seed_summary = ckpt_mod.summarize_checkpoint(seed_path)
                    latest_summary = ckpt_mod.summarize_checkpoint(latest_path)
                except Exception as exc:  # noqa: BLE001 - fail closed
                    return {
                        "adopted": False,
                        "reason": f"checkpoint_unreadable:{type(exc).__name__}",
                    }
                geometry_reason = seed_geometry_reason(seed_summary, latest_summary)
                if geometry_reason is not None:
                    decision = {
                        "adopted": False,
                        "seed_sha256": seed_sha,
                        "latest_sha256": latest_sha,
                        "val_sha256": val_sha,
                        "at": float(now),
                        "reason": geometry_reason,
                    }
                    decisions[key] = decision
                    self._save_training_state()
                    return decision
                seed_eval = run_eval(binary, seed_path, val_path)
                latest_eval = run_eval(binary, latest_path, val_path)
        except Exception as exc:  # noqa: BLE001 - evaluation must never kill the tick
            return {"adopted": False, "reason": f"eval_failed:{type(exc).__name__}"}
        seed_bpc = float(seed_eval.get("bpc", float("nan")))
        latest_bpc = float(latest_eval.get("bpc", float("nan")))
        decision: dict[str, Any] = {
            "adopted": False,
            "seed_sha256": seed_sha,
            "latest_sha256": latest_sha,
            "val_sha256": val_sha,
            "seed_tokens": int(seed_eval.get("tokens", 0)),
            "latest_tokens": int(latest_eval.get("tokens", 0)),
            "seed_bpc": seed_bpc,
            "latest_bpc": latest_bpc,
            "at": float(now),
        }
        same_val = (
            decision["seed_tokens"] > 0
            and decision["seed_tokens"] == decision["latest_tokens"]
            and math.isfinite(seed_bpc)
            and math.isfinite(latest_bpc)
        )
        better = same_val and seed_bpc < latest_bpc - 1e-9
        if not better:
            decision["reason"] = "not_better" if same_val else "incomparable"
            decisions[key] = decision
            self._save_training_state()
            return decision
        state = {
            "schema": SCHEMA_CHECKPOINT_STATE,
            "weights_sha256": seed_sha,
            "optimizer_state": True,
            "rng_state": 0,
            "step": int(seed_summary.get("step") or 0),
            "data_offsets": {"seed": int(seed_summary.get("tokens_seen") or 0)},
            "provider": "seed",
            "shard": "seed",
            "source": "seed_adoption",
            "validation_bpc": seed_bpc,
            "validation_sha256": val_sha,
        }
        try:
            manifest = self.checkpoint_store.commit(
                generation=max(self.coordinator.generation, latest.generation) + 1,
                step=int(state["step"]),
                token_offset=int(seed_summary.get("tokens_seen") or 0),
                epoch=self.coordinator.epoch,
                checkpoint_bytes=seed_bytes,
                state=state,
                now=now,
            )
        except Exception as exc:  # noqa: BLE001
            decision["reason"] = f"commit_failed:{type(exc).__name__}"
            decisions[key] = decision
            self._save_training_state()
            return decision
        self.coordinator.generation = manifest.generation
        self.coordinator.step = max(self.coordinator.step, int(state["step"]))
        self.coordinator.token_offset = max(
            self.coordinator.token_offset, int(seed_summary.get("tokens_seen") or 0)
        )
        exported = self._export_latest()
        if exported is not None:
            decision["export"] = exported
        decision["adopted"] = True
        decision["reason"] = "better_bpc"
        decisions[key] = decision
        self._save_training_state()
        self._record_outcome(
            "seed",
            {
                "outcome": "seed_adopted",
                "seed_bpc": seed_bpc,
                "latest_bpc": latest_bpc,
                "at": now,
            },
        )
        result.merges.append(
            {
                "provider": "seed",
                "seed_sha256": seed_sha,
                "adopted": True,
                "generation": manifest.generation,
            }
        )
        return decision

    # -- durable node state ---------------------------------------------

    def node_path(self, provider: str) -> Path:
        return self.nodes_dir / f"{provider}.json"

    def session_path(self, provider: str) -> Path:
        return self.sessions_dir / f"{provider}.json"

    def _write_private_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def load_handle(self, provider: str) -> SessionHandle | None:
        path = self.node_path(provider)
        if not path.is_file():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        session_file = self.session_path(provider)
        if session_file.is_file():
            record["descriptor"] = json.loads(
                session_file.read_text(encoding="utf-8")
            )
        return SessionHandle.from_dict(record)

    def save_handle(self, handle: SessionHandle) -> None:
        payload = handle.public_dict()
        bridge_mod.atomic_write_json(self.node_path(handle.provider), payload)
        if handle.descriptor:
            self._write_private_json(self.session_path(handle.provider), handle.descriptor)

    def clear_handle(self, provider: str) -> None:
        for path in (self.node_path(provider), self.session_path(provider)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def _attempts_path(self) -> Path:
        return self.cluster_dir / "attempts.json"

    def next_attempt(self, provider: str) -> int:
        payload: dict[str, int] = {}
        path = self._attempts_path()
        if path.is_file():
            try:
                payload = {
                    str(k): int(v)
                    for k, v in json.loads(path.read_text(encoding="utf-8")).items()
                }
            except (ValueError, TypeError):
                payload = {}
        payload[provider] = int(payload.get(provider, 0)) + 1
        bridge_mod.atomic_write_json(path, payload)
        return payload[provider]

    # -- merging --------------------------------------------------------

    def _latest_per_shard(self) -> dict[str, dict[str, Any]]:
        """Return the newest non-merged checkpoint bytes for each shard."""
        found: dict[str, dict[str, Any]] = {}
        for generation in reversed(self.checkpoint_store.manager.list_generations()):
            generation_dir = self.checkpoint_store.manager._generation_dir(generation)
            state_path = generation_dir / "state.json"
            weights_path = generation_dir / "weights.wubu"
            if not weights_path.is_file() or not state_path.is_file():
                continue
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            owner = str(state.get("shard") or "")
            if bool(state.get("merged")) or owner in ("", "merged", "seed"):
                continue
            if owner in found:
                continue
            found[owner] = {
                "generation": int(generation),
                "state": state,
                "path": str(weights_path),
                "bytes": weights_path.read_bytes(),
            }
            if len(found) >= len(self.desired):
                break
        return found

    def _merged_group_exists(self, group_key: str) -> bool:
        for generation in reversed(self.checkpoint_store.manager.list_generations()):
            generation_dir = self.checkpoint_store.manager._generation_dir(generation)
            state_path = generation_dir / "state.json"
            if not state_path.is_file():
                continue
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if bool(state.get("merged")) and str(state.get("merged_from") or "") == group_key:
                return True
        return False

    def _perform_merge(
        self,
        commits: Mapping[str, Mapping[str, Any]],
        *,
        round_id: int,
        now: float,
    ) -> dict[str, Any]:
        shards = sorted(commits)
        if len(shards) < 2:
            return {
                "merged": False,
                "reason": "need_two_shards",
                "shards": shards,
            }
        outer_bin = self.root / "wubu_aether_outer"
        if not outer_bin.is_file():
            return {
                "merged": False,
                "reason": "outer_binary_missing",
                "shards": shards,
            }
        group_key = ":".join(
            checkpoint_fingerprint(commits[shard]["bytes"])[:16] for shard in shards
        )
        if self._merged_group_exists(group_key):
            return {
                "merged": False,
                "reason": "already_merged",
                "shards": shards,
                "merged_from": group_key,
            }
        with tempfile.TemporaryDirectory(prefix="wubu_cluster_merge_") as tmp:
            out_path = Path(tmp) / "merged.wubu"
            try:
                report = merge_checkpoint_files(
                    commits[shards[0]]["path"],
                    [commits[shard]["path"] for shard in shards[1:]],
                    out_path,
                    outer_bin=outer_bin,
                    round_id=int(round_id),
                )
            except Exception as exc:  # noqa: BLE001 - never claim a merge that failed
                return {
                    "merged": False,
                    "reason": f"merge_failed:{type(exc).__name__}",
                    "detail": str(exc)[:200],
                    "shards": shards,
                }
            merged_bytes = out_path.read_bytes()
        offsets: dict[str, int] = {}
        for shard in shards:
            for key, value in (commits[shard]["state"].get("data_offsets") or {}).items():
                try:
                    offsets[str(key)] = max(offsets.get(str(key), 0), int(value))
                except (TypeError, ValueError):
                    continue
        step = max(int(commits[shard]["state"].get("step") or 0) for shard in shards)
        token_offset = max(
            int(offsets.get(shard, 0)) for shard in shards
        ) if offsets else 0
        state = {
            "schema": SCHEMA_CHECKPOINT_STATE,
            "weights_sha256": checkpoint_fingerprint(merged_bytes),
            "optimizer_state": True,
            "rng_state": commits[shards[0]]["state"].get("rng_state", 0),
            "step": step,
            "data_offsets": offsets or {shard: 0 for shard in shards},
            "provider": "merge",
            "shard": "merged",
            "shards": shards,
            "merged": True,
            "merged_from": group_key,
        }
        latest = self.checkpoint_store.latest()
        generation = max(
            int(self.coordinator.generation),
            int(latest.generation) if latest is not None else 0,
        ) + 1
        manifest = self.checkpoint_store.commit(
            generation=generation,
            step=step,
            token_offset=token_offset,
            epoch=int(self.coordinator.epoch),
            checkpoint_bytes=merged_bytes,
            state=state,
            now=now,
        )
        self.coordinator.generation = manifest.generation
        return {
            "merged": True,
            "generation": manifest.generation,
            "shards": shards,
            "sha256": state["weights_sha256"],
            "bytes": len(merged_bytes),
            "artifacts": len(shards),
            "report": report,
        }

    def merge_round(
        self,
        *,
        provider: str,
        shard: str,
        round_key: str,
        step: int,
        token_offset: int,
        manifest: CheckpointManifest,
        now: float,
    ) -> dict[str, Any]:
        ledger_path = self.merged_dir / f"{provider}-{round_key}.json"
        if ledger_path.is_file():
            return {
                "provider": provider,
                "round": round_key,
                "duplicate": True,
                "merged": False,
            }
        commits = self._latest_per_shard()
        merge = self._perform_merge(commits, round_id=int(step), now=now)
        ledger = {
            "schema": SCHEMA_MERGE_LEDGER,
            "provider": provider,
            "shard": shard,
            "round": round_key,
            "step": int(step),
            "token_offset": int(token_offset),
            "generation": int(manifest.generation),
            "manifest_sha256": manifest.manifest_sha256(),
            "merged": bool(merge.get("merged")),
            "merge": {
                key: value
                for key, value in merge.items()
                if key in ("reason", "generation", "shards", "sha256", "bytes", "artifacts")
            },
            "merged_at": float(now),
        }
        bridge_mod.atomic_write_json(ledger_path, ledger)
        result = {
            "provider": provider,
            "round": round_key,
            "duplicate": False,
            "merged": bool(merge.get("merged")),
            "step": int(step),
            "token_offset": int(token_offset),
        }
        if merge.get("merged"):
            result["merged_generation"] = int(merge["generation"])
            result["shards"] = list(merge.get("shards") or [])
            result["sha256"] = merge.get("sha256")
        elif merge.get("reason"):
            result["reason"] = merge.get("reason")
        return result

    # -- reconciliation --------------------------------------------------

    def tick(self, now: float | None = None) -> dict[str, Any]:
        when = self.clock.now() if now is None else float(now)
        result = TickResult(ok=True, leader=False, stopped=False, busy=False)
        self.cluster_dir.mkdir(parents=True, exist_ok=True)
        lock_handle = open(self.tick_lock_path, "a+")
        try:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                result.busy = True
                result.metrics = self._metrics()
                return result.as_dict()

            if self.stop_file.exists():
                result.stopped = True
                result.nodes = self._request_stop_live(when)
                result.metrics = self._metrics()
                return result.as_dict()

            try:
                self.coordinator.acquire_leadership(now=when)
            except LeaseDenied:
                result.leader = False
                result.metrics = self._metrics()
                return result.as_dict()
            result.leader = True
            self._maybe_release_hold(when, result)

            adoption = self._maybe_adopt_seed(when, result)
            for node in self.desired:
                node_result = self._reconcile_node(node, when, result)
                result.nodes.append(node_result)
            self.coordinator.persist(now=when)
            result.metrics = self._metrics()
            if adoption is not None:
                result.metrics["seed_adoption"] = adoption
            return result.as_dict()
        except Exception as exc:  # noqa: BLE001 - fail closed with a report
            result.ok = False
            result.error = f"{type(exc).__name__}: {exc}"
            result.metrics = self._metrics()
            return result.as_dict()
        finally:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            finally:
                lock_handle.close()

    def _request_stop_live(self, now: float) -> list[dict[str, Any]]:
        reports = []
        for node in self.desired:
            handle = self.load_handle(node.provider)
            if handle is None:
                reports.append({"provider": node.provider, "action": "none"})
                continue
            if handle.stop_requested:
                reports.append(
                    {
                        "provider": node.provider,
                        "action": "already_stop_requested",
                        "session": handle.public_dict(),
                    }
                )
                continue
            if not self.live:
                reports.append(
                    {
                        "provider": node.provider,
                        "action": "dry_run_stop_requested",
                        "session": handle.public_dict(),
                    }
                )
                continue
            try:
                stop = self.backends.request_stop(handle)
            except Exception as exc:  # noqa: BLE001
                stop = {"stop_requested": False, "error": f"{type(exc).__name__}: {exc}"}
            handle.stop_requested = bool(stop.get("stop_requested"))
            handle.last_heartbeat = now
            self.save_handle(handle)
            reports.append(
                {
                    "provider": node.provider,
                    "action": "stop_requested",
                    "session": handle.public_dict(),
                    "stop": stop,
                }
            )
        return reports

    def _reconcile_node(
        self, node: DesiredNode, now: float, result: TickResult
    ) -> dict[str, Any]:
        handle = self.load_handle(node.provider)
        if handle is not None:
            if handle.attempt_token == "":
                handle.attempt_token = f"{node.provider}-{handle.attempt}-{uuid.uuid4().hex[:8]}"
            try:
                state = self.backends.status(handle)
            except Exception as exc:  # noqa: BLE001 - host sleep/transient probe
                detail = f"{type(exc).__name__}: {exc}"[:300]
                if not self.live:
                    return {
                        "provider": node.provider,
                        "action": "dry_run_reconcile",
                        "observed": "probe_error",
                        "detail": detail,
                        "session": handle.public_dict(),
                    }
                handle.status = f"probe_error:{type(exc).__name__}"
                handle.last_heartbeat = max(handle.last_heartbeat, now)
                self.save_handle(handle)
                return {
                    "provider": node.provider,
                    "action": "noop",
                    "status": "probe_error",
                    "observed": "probe_error",
                    "detail": detail,
                    "session": handle.public_dict(),
                }
            if state in ("running", "queued"):
                if not self.live:
                    return {
                        "provider": node.provider,
                        "action": "noop",
                        "status": "running",
                        "session": handle.public_dict(),
                    }
                handle.status = "running"
                handle.last_heartbeat = now
                quota_left = self.coordinator.quota.remaining(
                    node.provider, now=now
                )
                deadline_reached = handle.deadline_epoch > 0 and now >= handle.deadline_epoch
                if deadline_reached or quota_left.gpu_seconds_left <= max(
                    0.0, now - handle.started_at
                ):
                    # Measured usage already consumed the remaining quota:
                    # ask the session to drain and save instead of overrunning.
                    try:
                        stop = self.backends.request_stop(handle)
                    except Exception as exc:  # noqa: BLE001
                        stop = {
                            "stop_requested": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    handle.stop_requested = bool(
                        handle.stop_requested or stop.get("stop_requested")
                    )
                self.save_handle(handle)
                return {
                    "provider": node.provider,
                    "action": "noop",
                    "status": "running",
                    "session": handle.public_dict(),
                }
            if not self.live:
                return {
                    "provider": node.provider,
                    "action": "dry_run_reconcile",
                    "observed": state,
                    "session": handle.public_dict(),
                }
            if state == "complete":
                finished = self._finish_session(node, handle, now, result)
                self.clear_handle(node.provider)
                # A completed session may be followed by a fresh one only when
                # policy (quota/breaker/stagger) still allows it.
                launch = self._maybe_launch(node, now, result)
                return {
                    "provider": node.provider,
                    "action": "completed",
                    "finished": finished,
                    "launch": launch,
                }
            # failed / missing / garbage
            self._abort_session(node, handle, now, state)
            self.clear_handle(node.provider)
            launch = self._maybe_launch(node, now, result)
            return {
                "provider": node.provider,
                "action": "recovered",
                "observed": state,
                "launch": launch,
            }
        launch = self._maybe_launch(node, now, result)
        return {
            "provider": node.provider,
            "action": "launched" if launch.get("launched") else "idle",
            "launch": launch,
        }

    def _record_session_end(
        self, provider: str, *, now: float, gpu_seconds: float | None = None
    ) -> float:
        seconds = self.coordinator.quota.record_session_end(
            provider, now=now, gpu_seconds=gpu_seconds
        )
        if self.coordinator.lease is not None:
            try:
                self.coordinator.persist(now=now)
            except Exception:  # noqa: BLE001 - persisted at tick end
                pass
        return float(seconds)

    def _abort_session(
        self, node: DesiredNode, handle: SessionHandle, now: float, observed: str
    ) -> None:
        info = self._capture_logs(
            handle, outcome="session_lost", reason=f"session_{observed}"
        )
        try:
            self.backends.release(handle)
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass
        measured = max(0.0, now - handle.started_at)
        try:
            self._record_session_end(
                node.provider, now=now, gpu_seconds=measured
            )
        except Exception:  # noqa: BLE001
            pass
        self.coordinator.relaunch.on_provider_failure(node.provider, now=now)
        try:
            self.coordinator.cadence.record_failure(now=now)
        except Exception:  # noqa: BLE001
            pass
        attempts = self._register_failure(node.provider, f"session_{observed}")
        self._record_outcome(
            node.provider,
            {
                "outcome": "session_lost",
                "observed": observed,
                "wasted_gpu_seconds": measured,
                "failure_reason": info.get("failure_reason") or f"session_{observed}",
                "log_path": info.get("log_path"),
                "log_tail": info.get("log_tail", ""),
                "consecutive_failures": attempts,
                "held": self._hold_reason() is not None,
                "at": now,
            },
        )

    def _finish_session(
        self, node: DesiredNode, handle: SessionHandle, now: float, result: TickResult
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="wubu_cluster_collect_") as tmp:
            payload = self.backends.collect(handle, Path(tmp))
        checkpoint_bytes = payload.get("checkpoint_bytes")
        sitrep = payload.get("sitrep") or {}
        bootstrap = payload.get("bootstrap_result") or {}
        log_info = self._persist_logs(
            handle, payload, outcome="session_complete", reason=""
        )

        self._record_session_end(
            node.provider, now=now, gpu_seconds=max(0.0, now - handle.started_at)
        )
        try:
            self.backends.release(handle)
        except Exception:  # noqa: BLE001 - best effort
            pass
        self.coordinator.relaunch.on_provider_success(node.provider, now=now)

        step = int(sitrep.get("step", handle.step))
        elapsed = max(0.0, now - handle.started_at)
        step_delta = max(0, step - int(handle.step))
        if elapsed > 1e-6 and step_delta > 0:
            rate = step_delta / elapsed
            if math.isfinite(rate) and rate > 0.0:
                self._training_state["steps_per_second"] = rate
                self._save_training_state()
        token_offset = int(
            sitrep.get("tokens_seen", sitrep.get("token_offset", handle.token_offset))
        )
        shard_offset = int(
            sitrep.get(
                "shard_offset",
                (sitrep.get("data_offsets") or {}).get(node.shard, handle.shard_offset),
            )
        )
        utilization = float(sitrep.get("gpu_utilization", 0.0))
        tokens_per_second = float(sitrep.get("tokens_per_second", 0.0))
        gpu_seconds = float(sitrep.get("gpu_seconds", max(0.0, now - handle.started_at)))
        self._record_metrics(
            node.provider,
            {
                "gpu_seconds": gpu_seconds,
                "gpu_utilization": utilization,
                "tokens_per_second": tokens_per_second,
                "step": step,
            },
        )

        if checkpoint_bytes is None:
            attempts = self._register_failure(node.provider, "no_checkpoint")
            self._record_outcome(
                node.provider,
                {
                    "outcome": "no_checkpoint",
                    "failure_reason": log_info.get("failure_reason")
                    or "remote_checkpoint_missing",
                    "log_path": log_info.get("log_path"),
                    "log_tail": log_info.get("log_tail", ""),
                    "consecutive_failures": attempts,
                    "held": self._hold_reason() is not None,
                    "at": now,
                    "step": step,
                },
            )
            return {
                "committed": False,
                "reason": "no_checkpoint",
                "log_path": log_info.get("log_path"),
            }

        state = {
            "schema": SCHEMA_CHECKPOINT_STATE,
            "weights_sha256": str(sitrep.get("checkpoint_sha256", "")),
            "optimizer_state": bool(sitrep.get("optimizer_state", True)),
            "rng_state": sitrep.get("rng_state", 0),
            "step": step,
            "data_offsets": sitrep.get("data_offsets")
            or {node.shard: shard_offset},
            "provider": node.provider,
            "shard": node.shard,
            "gpu_seconds": gpu_seconds,
            "gpu_utilization": utilization,
            "tokens_per_second": tokens_per_second,
        }
        commit_started = self.clock.now()
        latest_before = self.checkpoint_store.latest()
        next_generation = max(
            int(self.coordinator.generation),
            int(latest_before.generation) if latest_before is not None else 0,
        ) + 1
        try:
            manifest = self.checkpoint_store.commit(
                generation=next_generation,
                step=step,
                token_offset=token_offset,
                epoch=self.coordinator.epoch,
                checkpoint_bytes=checkpoint_bytes,
                state=state,
                now=now,
            )
            self.coordinator.generation = manifest.generation
            self.coordinator.step = max(self.coordinator.step, step)
            self.coordinator.token_offset = max(
                self.coordinator.token_offset, token_offset
            )
            self._register_success(node.provider)
            try:
                self.coordinator.cadence.recorded_checkpoint_cost(
                    max(0.0, self.clock.now() - commit_started), now=now
                )
            except Exception:  # noqa: BLE001
                pass
        except CheckpointCorruption as exc:
            quarantined = self.checkpoint_store.quarantine(
                provider=node.provider,
                reason=str(exc),
                checkpoint_bytes=checkpoint_bytes,
                now=now,
            )
            result.quarantine.append(quarantined)
            self._record_outcome(
                node.provider,
                {
                    "outcome": "corrupt_upload",
                    "reason": str(exc),
                    "failure_reason": str(exc),
                    "log_path": log_info.get("log_path"),
                    "at": now,
                },
            )
            return {
                "committed": False,
                "reason": "corrupt_upload",
                "quarantined": quarantined,
                "log_path": log_info.get("log_path"),
            }

        round_key = str(
            sitrep.get("round", bootstrap.get("round", f"{node.shard}-s{step}"))
        )
        merge = self.merge_round(
            provider=node.provider,
            shard=node.shard,
            round_key=round_key,
            step=step,
            token_offset=token_offset,
            manifest=manifest,
            now=now,
        )
        result.merges.append(merge)
        if not merge["duplicate"]:
            try:
                self.coordinator.commit_round(
                    f"{node.provider}-{round_key}",
                    [
                        NodeReport(
                            node=node.node_id,
                            step=step,
                            token_offset=token_offset,
                            shard_offsets={int(node.shard.rsplit("-", 1)[-1]): shard_offset}
                            if node.shard.rsplit("-", 1)[-1].isdigit()
                            else {},
                        )
                    ],
                    now=now,
                )
            except Exception:  # noqa: BLE001 - quorum bookkeeping is best effort
                pass
        exported = self._export_latest()
        self._record_outcome(
            node.provider,
            {
                "outcome": "committed",
                "round": round_key,
                "step": step,
                "token_offset": token_offset,
                "shard_offset": shard_offset,
                "log_path": log_info.get("log_path"),
                "at": now,
            },
        )
        return {
            "committed": True,
            "merge": merge,
            "generation": manifest.generation,
            "step": step,
            **({"log_path": log_info.get("log_path")} if log_info.get("log_path") else {}),
            **({"export": exported} if exported is not None else {}),
        }

    def _maybe_launch(
        self, node: DesiredNode, now: float, result: TickResult
    ) -> dict[str, Any]:
        hold = self._hold_reason(node.provider)
        if hold is not None:
            return {
                "launched": False,
                "reason": "hold_after_failures",
                "detail": hold,
            }
        available = self.backends.available(node.provider)
        if not available[0]:
            return {"launched": False, "reason": "backend_unavailable", "detail": available[1]}
        decision = self.coordinator.plan_relaunch([node.provider], now=now)
        if decision.provider != node.provider:
            return {
                "launched": False,
                "reason": decision.reason,
                "delay_sec": decision.delay_sec,
            }
        if decision.delay_sec > 0.0:
            return {
                "launched": False,
                "reason": decision.reason,
                "delay_sec": decision.delay_sec,
            }
        remaining = self.coordinator.quota.remaining(node.provider, now=now)
        if not remaining.can_start:
            return {"launched": False, "reason": "quota_exhausted"}
        if not self.live:
            return {
                "launched": False,
                "reason": "dry_run",
                "would_launch": True,
                "shard": node.shard,
                "quota_seconds_left": remaining.gpu_seconds_left,
            }

        attempt = self.next_attempt(node.provider)
        attempt_token = f"{node.provider}-{attempt}-{uuid.uuid4().hex[:8]}"
        window = min(node.max_session_sec, remaining.gpu_seconds_left)
        if self.session_minutes is not None:
            window = min(window, self.session_minutes * 60.0)
        window = max(0.0, float(window))
        if self.session_minutes is not None:
            margin = min(180.0, window * 0.1)
            max_seconds = max(0.0, window - margin)
        else:
            max_seconds = 0.0
        horizon = self._lr_horizon()
        session_steps = self._session_steps(max_seconds, max(1, horizon - int(self.coordinator.step)))
        resume_bytes = self.checkpoint_store.latest_weights_bytes(shard=node.shard)
        if resume_bytes is None and self.seed_ckpt is not None and self.seed_ckpt.is_file():
            try:
                resume_bytes = self.seed_ckpt.read_bytes()
            except OSError:
                resume_bytes = None
        derived_scale, resume_summary, scale_error = self._scale_for_bytes(resume_bytes)
        if scale_error is not None:
            # A real checkpoint must be readable and map to a known preset;
            # refuse to launch a mismatched architecture and burn GPU quota.
            return {
                "launched": False,
                "reason": scale_error,
                "geometry": (resume_summary or {}).get("geometry") or {},
            }
        scale = derived_scale if derived_scale is not None else self.scale
        latest = self.checkpoint_store.latest()
        resume_step = int(latest.step) if latest is not None else 0
        if resume_summary:
            resume_step = max(resume_step, int(resume_summary.get("step") or 0))
        self._configure_backend(
            steps=session_steps,
            lr_horizon=horizon,
            scale=scale,
            max_seconds=max_seconds,
        )
        # Reserve before the network call so a concurrent tick can never
        # launch a second session for the same provider.
        reservation = SessionHandle(
            provider=node.provider,
            node_id=node.node_id,
            shard=node.shard,
            session_id="",
            attempt=attempt,
            attempt_token=attempt_token,
            started_at=now,
            deadline_epoch=now + window,
            account=node.account,
            status="launching",
            last_heartbeat=now,
            step=resume_step,
        )
        try:
            self.coordinator.record_session_start(node.provider, now=now)
        except Exception as exc:  # noqa: BLE001 - quota refused
            return {"launched": False, "reason": "quota_exhausted", "detail": str(exc)}
        self.save_handle(reservation)
        try:
            launched = self.backends.launch(
                node,
                run_id=self.run_id,
                attempt=attempt,
                attempt_token=attempt_token,
                deadline_epoch=reservation.deadline_epoch,
                resume_bytes=resume_bytes,
                now=now,
            )
        except Exception as exc:  # noqa: BLE001 - record failure and back off
            self.clear_handle(node.provider)
            detail = f"{type(exc).__name__}: {exc}"
            if is_capacity_error(detail):
                # The provider refused admission (slot concurrency limit).
                # Refund the reserved slot, wait, and leave the breaker and
                # failure counter untouched so this never creates a HOLD.
                try:
                    self.coordinator.cancel_session_start(node.provider, now=now)
                except Exception:  # noqa: BLE001 - quota refund is best effort
                    pass
                delay = self.coordinator.relaunch.on_capacity_wait(
                    node.provider, now=now
                )
                self._record_outcome(
                    node.provider,
                    {
                        "outcome": "capacity_wait",
                        "temporary": True,
                        "failure_reason": detail[:400],
                        "delay_sec": delay,
                        "consecutive_failures": int(
                            self._training_state.get("consecutive_failures", 0)
                        ),
                        "held": self._hold_reason() is not None,
                        "at": now,
                    },
                )
                return {
                    "launched": False,
                    "reason": "capacity_wait",
                    "delay_sec": delay,
                    "detail": detail,
                }
            try:
                self._record_session_end(node.provider, now=now, gpu_seconds=0.0)
            except Exception:  # noqa: BLE001
                pass
            self.coordinator.relaunch.on_provider_failure(node.provider, now=now)
            attempts = self._register_failure(node.provider, "launch_failed")
            self._record_outcome(
                node.provider,
                {
                    "outcome": "launch_failed",
                    "failure_reason": detail[:400],
                    "consecutive_failures": attempts,
                    "held": self._hold_reason() is not None,
                    "at": now,
                },
            )
            return {
                "launched": False,
                "reason": "launch_failed",
                "detail": detail,
                "consecutive_failures": attempts,
                "held": self._hold_reason() is not None,
            }
        self.save_handle(launched)
        self.coordinator.relaunch.clear_cpu_fallback()
        entry = launched.public_dict()
        result.launched.append(entry)
        return {"launched": True, "session": entry}

    # -- metrics / outcomes ---------------------------------------------

    def _metrics_path(self) -> Path:
        return self.cluster_dir / "metrics.json"

    def _outcomes_path(self) -> Path:
        return self.cluster_dir / "outcomes.jsonl"

    def _record_metrics(self, provider: str, values: Mapping[str, Any]) -> None:
        path = self._metrics_path()
        payload: dict[str, Any] = {"providers": {}}
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                payload = {"providers": {}}
        providers = payload.setdefault("providers", {})
        entry = providers.setdefault(provider, {})
        for key, value in values.items():
            if key in ("gpu_seconds",):
                entry[key] = float(entry.get(key, 0.0)) + float(value)
            else:
                entry[key] = value
        bridge_mod.atomic_write_json(path, payload)

    def _record_outcome(self, provider: str, payload: Mapping[str, Any]) -> None:
        record = {"provider": provider, **dict(payload)}
        with open(self._outcomes_path(), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _current_tip(self) -> str | None:
        """Return the checkout the running code comes from, or None without git."""
        try:
            result = subprocess.run(
                ["git", "-C", str(self.root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10.0,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        tip = (result.stdout or "").strip()
        return tip or None

    def _load_holds(self) -> dict[str, dict[str, Any]]:
        """Read the per-provider hold records; tolerate the legacy text file."""
        if not self.hold_path.is_file():
            return {}
        try:
            text = self.hold_path.read_text(encoding="utf-8").strip()
        except OSError:
            return {"*": {"reason": "hold"}}
        if not text:
            return {"*": {"reason": "hold"}}
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("holds"), dict):
            holds: dict[str, dict[str, Any]] = {}
            for provider, entry in payload["holds"].items():
                if isinstance(entry, dict):
                    holds[str(provider)] = dict(entry)
                elif entry is not None:
                    holds[str(provider)] = {"reason": str(entry)}
            return holds
        # Legacy free-text hold, e.g. "colab_t4: 4 consecutive failures".
        provider = text.split(":", 1)[0].strip()
        if provider in DESIRED_PROVIDERS:
            return {provider: {"reason": text[:300]}}
        return {"*": {"reason": text[:300]}}

    def _save_holds(self, holds: Mapping[str, Mapping[str, Any]]) -> None:
        if not holds:
            try:
                self.hold_path.unlink()
            except OSError:
                pass
            return
        payload = {
            "schema": HOLD_SCHEMA,
            "holds": {str(k): dict(v) for k, v in holds.items()},
        }
        try:
            self.hold_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.hold_path.with_name(
                f".{self.hold_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            )
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.hold_path)
        except OSError:
            pass

    def _hold_reason(self, provider: str | None = None) -> str | None:
        holds = self._load_holds()
        if not holds:
            return None
        if provider is not None:
            entry = holds.get(provider) or holds.get("*")
            if entry is None:
                return None
            return str(entry.get("reason") or "hold")[:300]
        for entry in holds.values():
            return str(entry.get("reason") or "hold")[:300]
        return "hold"

    def _set_hold(self, provider: str, reason: str, failures: int) -> None:
        holds = self._load_holds()
        holds[provider] = {
            "reason": str(reason)[:300],
            "failures": int(failures),
            "tip": self._current_tip(),
            "at": float(self.clock.now()),
        }
        self._save_holds(holds)
        self._record_outcome(
            "cluster", {"outcome": "cluster_held", "failure_reason": str(reason)}
        )

    def _clear_hold(self, provider: str | None = None) -> None:
        holds = self._load_holds()
        if not holds:
            return
        if provider is None:
            self._save_holds({})
            return
        holds.pop(provider, None)
        if "*" in holds and len(holds) == 1:
            holds = {}
        self._save_holds(holds)

    def _maybe_release_hold(self, now: float, result: TickResult) -> list[dict[str, Any]]:
        """Release a provider hold once a different code tip has landed.

        Bounded so a persistent failure cannot loop on free GPU quota: at most
        ``HOLD_AUTO_RELEASE_MAX`` automatic releases per six hours, and only
        when the checkout tip changed since the hold was written.
        """
        holds = self._load_holds()
        if not holds:
            return []
        tip = self._current_tip()
        if not tip:
            return []
        history = [
            float(value)
            for value in (self._training_state.get("hold_auto_releases") or [])
            if isinstance(value, (int, float))
        ]
        history = [value for value in history if now - value < HOLD_AUTO_RELEASE_WINDOW_SEC]
        released: list[dict[str, Any]] = []
        for provider, entry in list(holds.items()):
            hold_tip = entry.get("tip")
            if not hold_tip or hold_tip == tip:
                continue
            if len(history) >= HOLD_AUTO_RELEASE_MAX:
                continue
            holds.pop(provider, None)
            history.append(now)
            by_provider = self._training_state.get("failures_by_provider")
            if isinstance(by_provider, dict):
                by_provider.pop(provider, None)
            if int(self._training_state.get("consecutive_failures", 0)) != 0:
                self._training_state["consecutive_failures"] = 0
            if provider in DESIRED_PROVIDERS:
                self.coordinator.relaunch.on_provider_success(provider, now=now)
            record = {
                "provider": provider,
                "outcome": "hold_released",
                "reason": "fix_landed",
                "from_tip": str(hold_tip),
                "to_tip": tip,
                "at": now,
            }
            released.append(record)
            self._record_outcome("cluster", record)
        if released:
            self._training_state["hold_auto_releases"] = history
            self._save_training_state()
            self._save_holds(holds)
            for record in released:
                result.merges.append({"hold_released": record})
        return released

    def _register_failure(self, provider: str, reason: str) -> int:
        by_provider = self._training_state.setdefault("failures_by_provider", {})
        if not isinstance(by_provider, dict):
            by_provider = {}
            self._training_state["failures_by_provider"] = by_provider
        provider_failures = int(by_provider.get(provider, 0)) + 1
        by_provider[provider] = provider_failures
        failures = int(self._training_state.get("consecutive_failures", 0)) + 1
        self._training_state["consecutive_failures"] = failures
        self._save_training_state()
        if provider_failures >= HOLD_FAILURE_THRESHOLD:
            self._set_hold(
                provider,
                f"{provider}: {provider_failures} consecutive failures ({reason})",
                provider_failures,
            )
        return failures

    def _register_success(self, provider: str | None = None) -> None:
        if provider is not None:
            by_provider = self._training_state.get("failures_by_provider")
            if isinstance(by_provider, dict):
                by_provider.pop(provider, None)
            self._clear_hold(provider)
        if int(self._training_state.get("consecutive_failures", 0)) != 0:
            self._training_state["consecutive_failures"] = 0
        if provider is not None:
            self._save_training_state()

    def _persist_logs(
        self,
        handle: SessionHandle,
        payload: Mapping[str, Any],
        *,
        outcome: str,
        reason: str,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {"failure_reason": reason}
        try:
            logs = list(payload.get("logs") or [])
            bootstrap = payload.get("bootstrap_result") or {}
            if isinstance(bootstrap, dict) and bootstrap.get("failure_reason"):
                info["failure_reason"] = str(bootstrap["failure_reason"])
            lines = [
                "# WuBu cluster remote log",
                f"provider={handle.provider}",
                f"session_id={handle.session_id}",
                f"attempt={handle.attempt}",
                f"outcome={outcome}",
                f"reason={info['failure_reason']}",
                f"at={self.clock.now()}",
                "",
            ]
            chunks = []
            for entry in logs:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "log")
                text = str(entry.get("text") or "")
                chunks.append(f"=== {name} ===\n{text}")
            if chunks:
                lines.extend(chunks)
            else:
                lines.append("(no remote log content available)")
            body = "\n".join(lines)
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            safe = handle.provider.replace("/", "_")
            path = self.logs_dir / (
                f"{safe}-a{handle.attempt}-{int(self.clock.now())}.log"
            )
            path.write_text(body, encoding="utf-8")
            info["log_path"] = str(path)
            info["log_tail"] = body[-4000:]
        except Exception as exc:  # noqa: BLE001 - never block cleanup
            info["log_error"] = f"{type(exc).__name__}: {exc}"
        return info

    def _capture_logs(
        self,
        handle: SessionHandle,
        *,
        outcome: str,
        reason: str,
    ) -> dict[str, Any]:
        """Best-effort remote log download saved locally BEFORE cleanup."""
        try:
            with tempfile.TemporaryDirectory(prefix="wubu_cluster_logs_") as tmp:
                payload = self.backends.collect(handle, Path(tmp))
        except Exception as exc:  # noqa: BLE001 - never block cleanup
            return {
                "failure_reason": reason,
                "log_error": f"{type(exc).__name__}: {exc}",
            }
        return self._persist_logs(handle, payload, outcome=outcome, reason=reason)

    def _metrics(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"providers": {}}
        path = self._metrics_path()
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                payload = {"providers": {}}
        providers = payload.get("providers", {})
        total_gpu = sum(float(v.get("gpu_seconds", 0.0)) for v in providers.values())
        total_tps = sum(float(v.get("tokens_per_second", 0.0)) for v in providers.values())
        avg_util = (
            sum(float(v.get("gpu_utilization", 0.0)) for v in providers.values())
            / max(1, len(providers))
            if providers
            else 0.0
        )
        return {
            "providers": providers,
            "gpu_seconds_total": total_gpu,
            "gpu_minutes_total": total_gpu / 60.0,
            "tokens_per_second_total": total_tps,
            "gpu_utilization_avg": avg_util,
            "checkpoint_interval_sec": self.coordinator.cadence.interval(),
            "quota": {
                "kaggle_dual_t4": self.coordinator.quota.remaining(
                    "kaggle_dual_t4"
                ).can_start,
                "colab_t4": self.coordinator.quota.remaining("colab_t4").can_start,
            },
        }


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------


def run_tick(
    root: Path,
    state_dir: Path,
    *,
    stop_file: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    steps: int = 500,
    batch: int = 16,
    workers: int = 4,
    scale: str = "base",
    seed: int = 42,
    bundle_path: str | os.PathLike[str] | None = None,
    backends: Any | None = None,
    clock: Any | None = None,
    live: bool = False,
    seed_ckpt: str | os.PathLike[str] | None = None,
    export_ckpt: str | os.PathLike[str] | None = None,
    session_minutes: float | None = None,
) -> dict[str, Any]:
    supervisor = ClusterSupervisor(
        root,
        state_dir,
        backends=backends,
        clock=clock,
        stop_file=stop_file,
        run_id=run_id,
        steps=steps,
        batch=batch,
        workers=workers,
        scale=scale,
        seed=seed,
        bundle_path=bundle_path,
        live=live,
        seed_ckpt=seed_ckpt,
        export_ckpt=export_ckpt,
        session_minutes=session_minutes,
    )
    return supervisor.tick()
