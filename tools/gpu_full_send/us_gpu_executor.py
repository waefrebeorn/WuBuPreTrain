"""Real executors for the USA-only free GPU pools (Kaggle Dual T4, Colab T4).

The AetherHub notebook-gateway executor (``remote_executor.py``) only covers
the ModelScope and Radeon pools.  The owner can use two further free pools:

  * ``kaggle_dual_t4`` — the installed Kaggle CLI/SDK authenticating through
    ``~/.kaggle/credentials.json``.  The pipeline stages the source bundle and
    resume checkpoint in a private dataset, runs a private dual-T4 GPU kernel
    (``kaggle kernels push --accelerator NvidiaTeslaT4``) that executes
    ``remote_bootstrap.sh``, polls with ``kaggle kernels status`` and fetches
    the checkpoint with ``kaggle kernels output``.  The kernel and staging
    dataset are always deleted afterwards.
  * ``colab_t4`` — the OAuth token at
    ``~/.config/colab-cli/token.account1.json`` driven through AetherHub's
    ``compute/colab.py`` and ``compute/colab_runtime.py`` helpers (the plain
    ``colab --auth adc`` flow does not accept that file).  A T4 runtime is
    allocated, files are transferred through the runtime contents proxy, the
    bootstrap is launched through ``execute_script``, the result is polled,
    the checkpoint is fetched, and the assignment is always unassigned.

Both executors keep the zero-spend circuit breaker: a non-zero budget cap is
refused before any allocation happens.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_full_send import checkpoint_bridge as bridge_mod
    from tools.gpu_full_send import provider_registry as registry
    from tools.gpu_full_send import remote_executor as gateway_mod
else:
    from . import checkpoint_bridge as bridge_mod
    from . import provider_registry as registry
    from . import remote_executor as gateway_mod

ExecutorError = gateway_mod.ExecutorError
ExecutorUnavailable = gateway_mod.ExecutorUnavailable
AllocationError = gateway_mod.AllocationError
UploadError = gateway_mod.UploadError
RemoteRunError = gateway_mod.RemoteRunError
PollTimeout = gateway_mod.PollTimeout
FetchError = gateway_mod.FetchError
ReleaseError = gateway_mod.ReleaseError

EXECUTOR_SCHEMA = gateway_mod.EXECUTOR_SCHEMA

KAGGLE_PROVIDER_KEY = "kaggle_dual_t4"
COLAB_PROVIDER_KEY = "colab_t4"
US_SUPPORTED_PROVIDERS = frozenset({KAGGLE_PROVIDER_KEY, COLAB_PROVIDER_KEY})

KAGGLE_CREDENTIALS_ENV = "WUBU_KAGGLE_CREDENTIALS"
KAGGLE_CREDENTIALS_RELPATH = Path(".kaggle") / "credentials.json"
KAGGLE_BIN_ENV = "KAGGLE_BIN"
KAGGLE_REMOTE = "/kaggle/working"
KAGGLE_ACCELERATOR = "NvidiaTeslaT4"
KAGGLE_BUNDLE_NAME = "wubu_src_bundle.tar.gz"
KAGGLE_RESUME_NAME = "resume.wubu"
KAGGLE_RESULT_NAME = "bootstrap_result.json"
KAGGLE_CHECKPOINT_NAME = "wubu_remote.wubu"
KAGGLE_SITREP_NAME = "sitrep.json"
KAGGLE_DATASET_LICENSE = "other"

COLAB_CONFIG_ENV = "AETHERHUB_COLAB_CONFIG_DIR"
COLAB_ACCOUNT_ENV = "WUBU_COLAB_ACCOUNT"
COLAB_ACCOUNT_DEFAULT = "token.account1.json"
COLAB_PROXY_ROOT = "/content"
COLAB_REMOTE_RELATIVE = "wubu-full-send"
COLAB_REMOTE = f"{COLAB_PROXY_ROOT}/{COLAB_REMOTE_RELATIVE}"
COLAB_BUNDLE_REMOTE = "run/wubu_src_bundle.tar.gz"
COLAB_RESUME_REMOTE = "checkpoints/resume.wubu"
COLAB_RESULT_REMOTE = "run/bootstrap_result.json"
COLAB_SITREP_REMOTE = "run/sitrep.json"
COLAB_CHECKPOINT_REMOTE = "checkpoints/wubu_remote.wubu"
COLAB_HELPER_NAME = "us_colab_session.py"

DEFAULT_POLL_INTERVAL_SEC = 15.0
DEFAULT_RUN_TIMEOUT_SEC = 4.0 * 3600.0
DEFAULT_STEP_TIMEOUT_SEC = 120.0
KAGGLE_DATASET_READY_ATTEMPTS = 60
KAGGLE_DATASET_READY_INTERVAL_SEC = 2.0
KAGGLE_INPUT_WAIT_SEC = 60.0


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _slug(text: str, limit: int = 32) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    cleaned = cleaned[:limit].strip("-")
    return cleaned or "wubu"


# ---------------------------------------------------------------------------
# Credential discovery (kept dependency-free so tests can isolate it)
# ---------------------------------------------------------------------------


def kaggle_credentials_path() -> Path:
    """Return the Kaggle OAuth credentials path (``~/.kaggle/credentials.json``)."""

    override = os.environ.get(KAGGLE_CREDENTIALS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / KAGGLE_CREDENTIALS_RELPATH


def kaggle_credentials_present() -> bool:
    return kaggle_credentials_path().is_file()


def colab_config_dir() -> Path:
    override = os.environ.get(COLAB_CONFIG_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "colab-cli"


def colab_account_name() -> str:
    return os.environ.get(COLAB_ACCOUNT_ENV) or COLAB_ACCOUNT_DEFAULT


def colab_token_path() -> Path:
    return colab_config_dir() / colab_account_name()


def colab_token_present() -> bool:
    return colab_token_path().is_file()


def discover_aetherhub_python() -> Path | None:
    """Locate the AetherHub virtualenv Python that ships ``compute/*``."""

    candidates: list[Path] = []
    env_venv = os.environ.get("WUBU_GPU_VENV")
    if env_venv:
        candidates.append(Path(env_venv) / "bin" / "python")
    aetherhub_bin = os.environ.get("AETHERHUB_BIN")
    if aetherhub_bin:
        candidates.append(Path(aetherhub_bin).resolve().parent / "python")
    candidates.append(Path("/workspace/.venvs/wubu-gpu/bin/python"))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


WUBU_GPU_VENV_DEFAULT = "/workspace/.venvs/wubu-gpu"


def provider_path_entries() -> list[str]:
    """Venv bin directories that must be on PATH for provider CLIs."""
    entries: list[str] = []
    env_venv = os.environ.get("WUBU_GPU_VENV")
    if env_venv:
        entries.append(str(Path(env_venv) / "bin"))
    entries.append(str(Path(WUBU_GPU_VENV_DEFAULT) / "bin"))
    return entries


def provider_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for provider CLIs with the GPU venv bin prepended to PATH."""
    env = dict(os.environ if base is None else base)
    current = env.get("PATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    prepend: list[str] = []
    for entry in provider_path_entries():
        if entry in parts or entry in prepend:
            continue
        if Path(entry).is_dir():
            prepend.append(entry)
    if prepend:
        env["PATH"] = os.pathsep.join(prepend + parts)
    return env


# ---------------------------------------------------------------------------
# Generic CLI plumbing
# ---------------------------------------------------------------------------


@dataclass
class CLIRunResult:
    args: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""


def run_cli(
    args: Sequence[str],
    *,
    timeout: float = 120.0,
    env: dict[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> CLIRunResult:
    argv = [str(arg) for arg in args]
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(cwd) if cwd else None,
        )
        return CLIRunResult(argv, proc.returncode, proc.stdout or "", proc.stderr or "")
    except FileNotFoundError as exc:
        return CLIRunResult(argv, 127, "", str(exc))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CLIRunResult(argv, 124, stdout, stderr + f"\ntimeout after {timeout}s")


class KaggleCLI:
    """Thin wrapper around the installed ``kaggle`` CLI (OAuth credentials)."""

    def __init__(
        self,
        binary: Path | None = None,
        *,
        runner: Callable[..., CLIRunResult] | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.binary = Path(binary) if binary is not None else self.discover_binary()
        self._runner = runner or run_cli
        self.timeout = float(timeout)

    @staticmethod
    def discover_binary() -> Path | None:
        override = os.environ.get(KAGGLE_BIN_ENV)
        if override:
            candidate = Path(override)
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        venv_python = discover_aetherhub_python()
        if venv_python is not None:
            sibling = venv_python.parent / "kaggle"
            if sibling.is_file() and os.access(sibling, os.X_OK):
                return sibling
        found = shutil.which("kaggle", path=provider_env().get("PATH"))
        return Path(found) if found else None

    def available(self) -> tuple[bool, str]:
        if not kaggle_credentials_present():
            return (
                False,
                f"Kaggle OAuth credentials missing at {kaggle_credentials_path()}",
            )
        if self.binary is None or not self.binary.is_file():
            return False, "kaggle CLI not found"
        return True, "ready"

    def run(self, args: Sequence[str], *, timeout: float | None = None) -> CLIRunResult:
        if self.binary is None:
            raise ExecutorError("kaggle CLI not found")
        argv = [str(self.binary), *[str(arg) for arg in args]]
        return self._runner(
            argv, timeout=timeout or self.timeout, env=provider_env()
        )

    def whoami(self) -> str:
        result = self.run(["config", "view"], timeout=30.0)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise AllocationError(f"kaggle config view failed: {detail[-300:]}")
        for line in (result.stdout or "").splitlines():
            match = re.match(r"\s*-?\s*username:\s*(\S+)", line)
            if match:
                return match.group(1)
        raise AllocationError("kaggle config view did not report a username")


@dataclass
class KaggleSession:
    provider_key: str
    username: str
    slug: str
    kernel_ref: str
    dataset_ref: str
    created_at: str = field(default_factory=utc_now)

    def public_dict(self) -> dict[str, Any]:
        return {
            "provider_key": self.provider_key,
            "kernel_ref": self.kernel_ref,
            "dataset_ref": self.dataset_ref,
            "created_at": self.created_at,
        }


class KaggleBackend:
    """Private dual-T4 Kaggle kernel lifecycle driven through the Kaggle CLI."""

    def __init__(self, cli: KaggleCLI | None = None) -> None:
        self.cli = cli or KaggleCLI()

    def available(self) -> tuple[bool, str]:
        return self.cli.available()

    def allocate(self, provider_key: str, *, run_id: str = "") -> KaggleSession:
        ok, reason = self.available()
        if not ok:
            raise ExecutorUnavailable(reason)
        username = self.cli.whoami()
        digest = hashlib.sha256(f"{run_id}:{time.time()}".encode("utf-8")).hexdigest()[:8]
        slug = f"{_slug('wubu-' + (run_id or 'manual'))}-{digest}"
        return KaggleSession(
            provider_key=provider_key,
            username=username,
            slug=slug,
            kernel_ref=f"{username}/{slug}",
            dataset_ref=f"{username}/{slug}-data",
        )

    def upload(
        self,
        session: KaggleSession,
        *,
        bundle_bytes: bytes,
        resume_bytes: bytes | None,
    ) -> dict[str, Any]:
        expected_ref = f"{session.username}/{session.slug}-data"
        if session.dataset_ref != expected_ref:
            raise UploadError(
                f"invalid Kaggle dataset ref {session.dataset_ref!r}: expected {expected_ref!r}"
            )
        if not re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", session.slug):
            raise UploadError(f"invalid Kaggle dataset slug {session.slug!r}")
        metadata = {
            "id": session.dataset_ref,
            "title": session.slug,
            # The Kaggle JSON schema requires exactly one license entry and
            # rejects a create payload without it; privacy is the CLI default.
            "licenses": [{"name": KAGGLE_DATASET_LICENSE}],
        }
        if not metadata["id"] or not metadata["title"]:
            raise UploadError("Kaggle dataset metadata requires id and title")
        with tempfile.TemporaryDirectory(prefix="wubu_kaggle_dataset_") as tmp:
            stage = Path(tmp)
            (stage / KAGGLE_BUNDLE_NAME).write_bytes(bundle_bytes)
            uploads = 1
            if resume_bytes is not None:
                (stage / KAGGLE_RESUME_NAME).write_bytes(resume_bytes)
                uploads += 1
            (stage / "dataset-metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
            )
            result = self.cli.run(
                [
                    "datasets",
                    "create",
                    "-p",
                    str(stage),
                    "--dir-mode",
                    "zip",
                    "--quiet",
                ],
                timeout=600.0,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise UploadError(
                    f"kaggle datasets create failed for {session.dataset_ref}: {detail[-400:]}"
                )
            self._wait_dataset_ready(session.dataset_ref)
        return {"uploads": uploads, "dataset": session.dataset_ref}

    def _wait_dataset_ready(self, dataset_ref: str) -> None:
        """Wait until Kaggle finishes ingesting the private dataset.

        A kernel pushed before the dataset reports ready mounts an empty
        ``/kaggle/input`` and fails with ``wubu bundle missing``.  The wait is
        bounded so an ingest failure cannot hang a tick.
        """
        last = ""
        for attempt in range(int(KAGGLE_DATASET_READY_ATTEMPTS)):
            result = self.cli.run(
                ["datasets", "status", dataset_ref, "--format", "json"],
                timeout=60.0,
            )
            if result.returncode == 0:
                text = (result.stdout or "").strip()
                last = text
                payload: dict[str, Any] = {}
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        payload = parsed
                except ValueError:
                    payload = {}
                status = str(payload.get("status") or text).strip().lower()
                if status.startswith("ready"):
                    return
                if status.startswith(("failed", "error")):
                    raise UploadError(
                        f"kaggle dataset {dataset_ref} not usable: {last[-200:]}"
                    )
            if attempt + 1 < int(KAGGLE_DATASET_READY_ATTEMPTS):
                time.sleep(float(KAGGLE_DATASET_READY_INTERVAL_SEC))
        raise UploadError(
            f"kaggle dataset {dataset_ref} not ready after "
            f"{KAGGLE_DATASET_READY_ATTEMPTS} checks: {last[-200:]}"
        )

    def start(
        self,
        session: KaggleSession,
        *,
        bootstrap_argv: Sequence[str],
        resume_remote: str,
        save_remote: str,
        run_timeout_sec: float,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        source = _kaggle_kernel_source(
            argv=list(bootstrap_argv),
            resume_path=resume_remote,
            save_path=save_remote,
            env=env,
        )
        with tempfile.TemporaryDirectory(prefix="wubu_kaggle_kernel_") as tmp:
            folder = Path(tmp)
            (folder / "wubu_kernel.py").write_text(source, encoding="utf-8")
            metadata = {
                "id": session.kernel_ref,
                "title": session.slug,
                "code_file": "wubu_kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "machine_shape": KAGGLE_ACCELERATOR,
                "enable_internet": True,
                "dataset_sources": [session.dataset_ref],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            (folder / "kernel-metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
            )
            result = self.cli.run(
                [
                    "kernels",
                    "push",
                    "-p",
                    str(folder),
                    "--accelerator",
                    KAGGLE_ACCELERATOR,
                    "--timeout",
                    str(int(run_timeout_sec)),
                ],
                timeout=300.0,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise RemoteRunError(
                    f"kaggle kernels push failed for {session.kernel_ref}: {detail[-400:]}"
                )
        return {
            "started": True,
            "kernel_ref": session.kernel_ref,
            "private": True,
            "accelerator": KAGGLE_ACCELERATOR,
        }

    def status(self, session: KaggleSession) -> str:
        result = self.cli.run(["kernels", "status", session.kernel_ref], timeout=60.0)
        text = (result.stdout or "") + "\n" + (result.stderr or "")
        if result.returncode != 0:
            detail = text.strip()
            raise ExecutorError(
                f"kaggle kernels status failed for {session.kernel_ref}: {detail[-300:]}"
            )
        match = re.search(r'has status "([^"]+)"', text)
        if match:
            raw = match.group(1).strip().lower()
            # Kaggle CLI 2.2+ prints the worker enum (e.g.
            # "KernelWorkerStatus.QUEUED"), not a bare state word.
            if "." in raw:
                raw = raw.rsplit(".", 1)[-1]
            return raw
        lowered = text.lower()
        for candidate in (
            "complete",
            "completed",
            "running",
            "queued",
            "pending",
            "error",
            "failed",
            "canceled",
            "cancelled",
        ):
            if candidate in lowered:
                return candidate
        raise ExecutorError(
            f"kaggle kernels status returned an unknown state: {text.strip()[-200:]}"
        )

    def download(self, session: KaggleSession, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        result = self.cli.run(
            [
                "kernels",
                "output",
                session.kernel_ref,
                "-p",
                str(dest_dir),
                "-o",
                "-q",
            ],
            timeout=600.0,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise FetchError(
                f"kaggle kernels output failed for {session.kernel_ref}: {detail[-400:]}"
            )

    def release(self, session: KaggleSession) -> dict[str, Any]:
        results: dict[str, Any] = {"ok": True}
        kernel = self.cli.run(
            ["kernels", "delete", "-y", session.kernel_ref], timeout=60.0
        )
        results["kernel_deleted"] = kernel.returncode == 0
        if kernel.returncode != 0:
            detail = (kernel.stderr or kernel.stdout or "").strip()
            results["kernel_error"] = detail[-300:]
            results["ok"] = False
        dataset = self.cli.run(
            ["datasets", "delete", "-y", session.dataset_ref], timeout=60.0
        )
        results["dataset_deleted"] = dataset.returncode == 0
        if dataset.returncode != 0:
            detail = (dataset.stderr or dataset.stdout or "").strip()
            results["dataset_error"] = detail[-300:]
            results["ok"] = False
        return results


def _kaggle_kernel_source(
    *,
    argv: Sequence[str],
    resume_path: str,
    save_path: str,
    env: Mapping[str, str] | None = None,
) -> str:
    """Build the standalone Kaggle kernel script that runs the bootstrap."""

    full_argv = gateway_mod._strip_flag(list(argv), "--resume")
    full_argv = gateway_mod._strip_flag(full_argv, "--save")
    if resume_path:
        full_argv.extend(["--resume", resume_path])
    full_argv.extend(["--save", save_path])
    extra_env = "\n".join(
        f"    env[{key!r}] = {value!r}" for key, value in sorted((env or {}).items())
    )
    template = _KAGGLE_KERNEL_TEMPLATE
    return (
        template.replace("__WUBU_ARGV__", repr(full_argv))
        .replace("__WUBU_BUNDLE_NAME__", repr(KAGGLE_BUNDLE_NAME))
        .replace("__WUBU_RESUME_NAME__", repr(KAGGLE_RESUME_NAME))
        .replace("__WUBU_SAVE_PATH__", repr(save_path))
        .replace("__WUBU_RESULT_NAME__", repr(KAGGLE_RESULT_NAME))
        .replace("__WUBU_EXTRA_ENV__", extra_env)
        .replace("__WUBU_INPUT_WAIT_SEC__", repr(float(KAGGLE_INPUT_WAIT_SEC)))
    )


_KAGGLE_KERNEL_TEMPLATE = '''import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import time
import traceback

WORK = pathlib.Path("/kaggle/working")
INPUT = pathlib.Path("/kaggle/input")
RUN = WORK / "run"
RUN.mkdir(parents=True, exist_ok=True)
CHECKPOINT = pathlib.Path(__WUBU_SAVE_PATH__)
LOG = RUN / "bootstrap.log"
result = {
    "schema": "wubu.gpu_full_send.bootstrap_result",
    "returncode": 1,
    "attempts": 1,
    "checkpoint": str(CHECKPOINT),
    "checkpoint_bytes": 0,
    "backend": "cuda",
    "log": str(LOG),
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}

try:
    input_deadline = time.time() + __WUBU_INPUT_WAIT_SEC__
    matches = list(INPUT.rglob(__WUBU_BUNDLE_NAME__))
    while not matches and time.time() < input_deadline:
        time.sleep(2)
        matches = list(INPUT.rglob(__WUBU_BUNDLE_NAME__))
    if not matches:
        raise SystemExit("wubu bundle missing from /kaggle/input")
    src = WORK / "src"
    src.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(matches[0]), "r:gz") as archive:
        archive.extractall(str(src))

    resume_matches = list(INPUT.rglob(__WUBU_RESUME_NAME__))
    if resume_matches:
        resume_target = CHECKPOINT.parent / __WUBU_RESUME_NAME__
        resume_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(resume_matches[0]), str(resume_target))

    argv = list(__WUBU_ARGV__)
    env = os.environ.copy()
    env["WUBU_LOG_DIR"] = str(RUN)
    env["WUBU_BUNDLE_ROOT"] = str(src)
__WUBU_EXTRA_ENV__
    with LOG.open("wb") as log:
        log.write(b"[bootstrap] kaggle kernel running\\n")
        log.flush()
        proc = subprocess.run(
            argv, cwd=str(src), env=env, stdout=log, stderr=subprocess.STDOUT
        )
    result["returncode"] = int(proc.returncode)
    if proc.returncode != 0:
        result["failure_reason"] = f"bootstrap_exit_{proc.returncode}"
except BaseException as exc:
    result["returncode"] = 1
    result["failure_reason"] = f"{type(exc).__name__}: {exc}"
    with LOG.open("a", encoding="utf-8") as log:
        log.write(f"[bootstrap] kernel failure: {type(exc).__name__}: {exc}\\n")
    traceback.print_exc()
finally:
    result["checkpoint_bytes"] = CHECKPOINT.stat().st_size if CHECKPOINT.is_file() else 0
    result["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (RUN / __WUBU_RESULT_NAME__).write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
if result["returncode"] != 0:
    raise SystemExit(result["returncode"])
'''


# ---------------------------------------------------------------------------
# Colab backend (AetherHub compute/colab.py + compute/colab_runtime.py)
# ---------------------------------------------------------------------------


def colab_abs_path(relative: str, *, root: str = COLAB_REMOTE) -> str:
    """Join a root-relative name onto the canonical Colab remote root."""

    return f"{str(root).rstrip('/')}/{str(relative).lstrip('/')}"


def colab_proxy_path(absolute_remote: str) -> str:
    """Map an absolute ``/content/...`` path to the contents-proxy path.

    ``us_colab_session.py`` sends ``PUT``/``GET`` to
    ``<proxy_url>/api/contents/content/<path>``, i.e. ``<path>`` is relative
    to ``/content``.  Everything outside ``/content`` is rejected so the
    upload and the script paths cannot drift apart again.
    """

    root = COLAB_PROXY_ROOT.rstrip("/")
    text = str(absolute_remote or "").strip()
    if text == root:
        return ""
    prefix = root + "/"
    if text.startswith(prefix):
        return text[len(prefix) :].lstrip("/")
    raise ExecutorError(
        f"colab remote path {absolute_remote!r} is outside the canonical root {root!r}"
    )


@dataclass
class ColabSession:
    provider_key: str
    account: str
    endpoint: str
    proxy_url: str
    proxy_token: str = field(repr=False)
    remote: str = COLAB_REMOTE
    created_at: str = field(default_factory=utc_now)

    def public_dict(self) -> dict[str, Any]:
        host = ""
        match = re.match(r"https?://([^/]+)", self.proxy_url or "")
        if match:
            host = match.group(1)
        return {
            "provider_key": self.provider_key,
            "account": self.account,
            "endpoint": self.endpoint,
            "runtime_host": host,
            "remote": self.remote,
            "created_at": self.created_at,
        }


class ColabBackend:
    """Colab T4 runtime lifecycle delegated to AetherHub's compute helpers."""

    def __init__(
        self,
        root: Path,
        *,
        helper: Path | None = None,
        python: Path | None = None,
        runner: Callable[..., CLIRunResult] | None = None,
    ) -> None:
        self.root = Path(root)
        self.helper = helper or (Path(__file__).resolve().with_name(COLAB_HELPER_NAME))
        self.python = python if python is not None else discover_aetherhub_python()
        self._runner = runner or run_cli

    def available(self) -> tuple[bool, str]:
        if not colab_token_present():
            return False, f"Colab OAuth token missing at {colab_token_path()}"
        if self.python is None or not Path(self.python).is_file():
            return False, "AetherHub virtualenv python not found"
        if not Path(self.helper).is_file():
            return False, f"Colab session helper missing: {self.helper}"
        return True, "ready"

    def _call(self, args: Sequence[str], *, timeout: float = 300.0) -> dict[str, Any]:
        ok, reason = self.available()
        if not ok:
            raise ExecutorUnavailable(reason)
        argv = [str(self.python), str(self.helper), *[str(a) for a in args]]
        result = self._runner(argv, timeout=timeout, env=provider_env())
        payload: dict[str, Any] = {}
        text = (result.stdout or "").strip()
        if text:
            try:
                parsed = json.loads(text.splitlines()[-1])
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                payload = {}
        if result.returncode != 0 or payload.get("ok") is False:
            detail = str(payload.get("error") or result.stderr or result.stdout or "").strip()
            raise ExecutorError(f"colab helper failed ({result.returncode}): {detail[-400:]}")
        return payload

    def allocate(self, provider_key: str, *, run_id: str = "") -> ColabSession:
        with tempfile.TemporaryDirectory(prefix="wubu_colab_session_") as tmp:
            out_path = Path(tmp) / "session.json"
            payload = self._call(
                [
                    "allocate",
                    "--account",
                    colab_account_name(),
                    "--out",
                    str(out_path),
                ],
                timeout=600.0,
            )
            descriptor = payload.get("session") or {}
            if not descriptor and out_path.is_file():
                descriptor = json.loads(out_path.read_text(encoding="utf-8"))
        required = ("endpoint", "proxy_url", "proxy_token")
        missing = [key for key in required if not descriptor.get(key)]
        if missing:
            raise AllocationError(f"colab session descriptor missing {missing}")
        return ColabSession(
            provider_key=provider_key,
            account=str(descriptor.get("account") or colab_account_name()),
            endpoint=str(descriptor["endpoint"]),
            proxy_url=str(descriptor["proxy_url"]),
            proxy_token=str(descriptor["proxy_token"]),
            remote=str(descriptor.get("remote") or COLAB_REMOTE),
        )

    def put(self, session: ColabSession, remote_name: str, data: bytes) -> None:
        """Upload ``data`` to a contents-proxy path (relative to ``/content``)."""

        with tempfile.TemporaryDirectory(prefix="wubu_colab_put_") as tmp:
            source = Path(tmp) / "payload.bin"
            source.write_bytes(data)
            session_file = Path(tmp) / "session.json"
            _write_colab_descriptor(session_file, session)
            self._call(
                [
                    "put-file",
                    "--session",
                    str(session_file),
                    "--remote",
                    remote_name,
                    "--source",
                    str(source),
                ],
                timeout=600.0,
            )

    def read(self, session: ColabSession, remote_name: str) -> bytes:
        """Read a contents-proxy path (relative to ``/content``)."""

        with tempfile.TemporaryDirectory(prefix="wubu_colab_get_") as tmp:
            out_path = Path(tmp) / "payload.bin"
            session_file = Path(tmp) / "session.json"
            _write_colab_descriptor(session_file, session)
            try:
                self._call(
                    [
                        "get-file",
                        "--session",
                        str(session_file),
                        "--remote",
                        remote_name,
                        "--out",
                        str(out_path),
                    ],
                    timeout=600.0,
                )
            except ExecutorError as exc:
                if "not found" in str(exc).lower() or "404" in str(exc):
                    raise FileNotFoundError(remote_name) from None
                raise
            return out_path.read_bytes()

    def exists(self, session: ColabSession, remote_name: str) -> bool:
        try:
            self.read(session, remote_name)
        except FileNotFoundError:
            return False
        return True

    def run_script(
        self,
        session: ColabSession,
        code: str,
        *,
        timeout: float = DEFAULT_STEP_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="wubu_colab_script_") as tmp:
            source = Path(tmp) / "script.py"
            source.write_text(code, encoding="utf-8")
            session_file = Path(tmp) / "session.json"
            _write_colab_descriptor(session_file, session)
            payload = self._call(
                [
                    "run-script",
                    "--session",
                    str(session_file),
                    "--source",
                    str(source),
                    "--timeout",
                    str(int(timeout)),
                ],
                timeout=float(timeout) + 60.0,
            )
        return payload.get("result") or {}

    def release(self, session: ColabSession) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="wubu_colab_release_") as tmp:
            session_file = Path(tmp) / "session.json"
            _write_colab_descriptor(session_file, session)
            payload = self._call(
                ["release", "--session", str(session_file)], timeout=120.0
            )
        return {"ok": True, **payload}


def _colab_descriptor(session: ColabSession) -> dict[str, Any]:
    return {
        "account": session.account,
        "endpoint": session.endpoint,
        "proxy_url": session.proxy_url,
        "proxy_token": session.proxy_token,
        "remote": session.remote,
    }


def _write_colab_descriptor(path: Path, session: ColabSession) -> None:
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(_colab_descriptor(session), handle, indent=2, sort_keys=True)
        handle.write("\n")


# ---------------------------------------------------------------------------
# Shared bundle / checkpoint validation
# ---------------------------------------------------------------------------


def _load_bundle(bundle_info: dict[str, Any]) -> tuple[Path, bytes, str]:
    bundle_path = Path(str(bundle_info["path"]))
    bundle_bytes = bundle_path.read_bytes()
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    expected_sha = str(bundle_info.get("sha256") or "")
    if expected_sha and bundle_sha != expected_sha:
        raise UploadError(
            f"local bundle SHA-256 mismatch: expected {expected_sha}, got {bundle_sha}"
        )
    return bundle_path, bundle_bytes, bundle_sha


def _load_resume(
    resume_info: dict[str, Any] | None,
) -> tuple[Path | None, bytes | None]:
    if not resume_info:
        return None, None
    resume_path = Path(str(resume_info.get("checkpoint_path") or ""))
    if not resume_path.is_file():
        raise UploadError(f"resume checkpoint missing: {resume_path}")
    payload = resume_path.read_bytes()
    resume_sha = hashlib.sha256(payload).hexdigest()
    expected = str(resume_info.get("checkpoint_sha256") or "")
    if expected and resume_sha != expected:
        raise UploadError(
            f"resume checkpoint SHA-256 mismatch: expected {expected}, got {resume_sha}"
        )
    return resume_path, payload


def _publish(
    bridge: bridge_mod.CheckpointBridge,
    *,
    checkpoint_bytes: bytes,
    sitrep_bytes: bytes | None,
    run_id: str,
    provider_key: str,
    bundle_sha: str,
    steps: int,
    resume_info: dict[str, Any] | None,
    bootstrap_result: dict[str, Any] | None,
) -> dict[str, Any]:
    sitrep_data: dict[str, Any] = {}
    if sitrep_bytes:
        try:
            parsed = json.loads(sitrep_bytes.decode("utf-8"))
            if isinstance(parsed, dict):
                sitrep_data = parsed
        except (UnicodeDecodeError, ValueError):
            sitrep_data = {}
    result = bootstrap_result or {}
    step = int(
        sitrep_data.get("step")
        or result.get("step")
        or int((resume_info or {}).get("step") or 0) + int(steps)
    )
    tokens_seen = int(sitrep_data.get("tokens_seen") or result.get("tokens_seen") or 0)
    with tempfile.TemporaryDirectory(prefix="wubu_us_fetch_") as tmp:
        local_checkpoint = Path(tmp) / "wubu_remote.wubu"
        local_checkpoint.write_bytes(checkpoint_bytes)
        local_sitrep: Path | None = None
        if sitrep_bytes:
            local_sitrep = Path(tmp) / "sitrep.json"
            local_sitrep.write_bytes(sitrep_bytes)
        handoff = bridge.publish_checkpoint(
            local_checkpoint,
            run_id=run_id,
            step=step,
            sitrep_path=local_sitrep,
            provider=provider_key,
            bundle_sha256=bundle_sha,
            tokens_seen=tokens_seen,
        )
    return {"handoff": handoff, "step": step, "tokens_seen": tokens_seen}


# ---------------------------------------------------------------------------
# USGPUExecutor
# ---------------------------------------------------------------------------


class USGPUExecutor:
    """Allocate -> upload -> bootstrap -> poll -> fetch -> always release."""

    kind = "us-gpu-executor"
    providers = US_SUPPORTED_PROVIDERS

    def __init__(
        self,
        root: Path,
        state_dir: Path,
        *,
        kaggle: KaggleBackend | None = None,
        colab: ColabBackend | None = None,
        bridge: bridge_mod.CheckpointBridge | None = None,
        poll_interval_sec: float | None = None,
        run_timeout_sec: float | None = None,
        step_timeout_sec: float | None = None,
    ) -> None:
        self.root = Path(root)
        self.state_dir = Path(state_dir)
        self.kaggle = kaggle or KaggleBackend()
        self.colab = colab or ColabBackend(self.root)
        self.bridge = bridge or bridge_mod.CheckpointBridge(self.state_dir)
        self.poll_interval_sec = float(
            poll_interval_sec
            if poll_interval_sec is not None
            else _env_float("WUBU_GPU_POLL_INTERVAL_SEC", DEFAULT_POLL_INTERVAL_SEC)
        )
        self.run_timeout_sec = float(
            run_timeout_sec
            if run_timeout_sec is not None
            else _env_float("WUBU_GPU_RUN_TIMEOUT_SEC", DEFAULT_RUN_TIMEOUT_SEC)
        )
        self.step_timeout_sec = float(
            step_timeout_sec
            if step_timeout_sec is not None
            else _env_float("WUBU_GPU_STEP_TIMEOUT_SEC", DEFAULT_STEP_TIMEOUT_SEC)
        )

    def available(self, provider_key: str) -> tuple[bool, str]:
        if provider_key not in US_SUPPORTED_PROVIDERS:
            return (
                False,
                f"no US GPU executor for provider {provider_key!r} "
                f"(supported: {', '.join(sorted(US_SUPPORTED_PROVIDERS))})",
            )
        if provider_key == KAGGLE_PROVIDER_KEY:
            return self.kaggle.available()
        return self.colab.available()

    def execute(
        self,
        provider_spec: registry.ProviderSpec,
        *,
        run_id: str,
        bundle_info: dict[str, Any],
        resume_info: dict[str, Any] | None,
        bootstrap_argv: Sequence[str],
        steps: int,
        batch: int,
        workers: int,
        scale: str,
        estimated_cost_usd: float,
        budget_cap_usd: float,
    ) -> dict[str, Any]:
        ok, reason = self.available(provider_spec.key)
        if not ok:
            raise ExecutorUnavailable(reason)
        breaker = registry.CircuitBreaker(budget_cap_usd=budget_cap_usd)
        try:
            breaker.check(estimated_cost_usd)
        except registry.CircuitBreakerOpen as exc:
            raise ExecutorError(str(exc)) from None
        if budget_cap_usd > 0.0:
            raise ExecutorError(
                "remote executor is free-tier only: set the budget cap to $0.00"
            )
        if provider_spec.key == KAGGLE_PROVIDER_KEY:
            return self._execute_kaggle(
                provider_spec,
                run_id=run_id,
                bundle_info=bundle_info,
                resume_info=resume_info,
                bootstrap_argv=bootstrap_argv,
                steps=steps,
            )
        return self._execute_colab(
            provider_spec,
            run_id=run_id,
            bundle_info=bundle_info,
            resume_info=resume_info,
            bootstrap_argv=bootstrap_argv,
            steps=steps,
        )

    # -- Kaggle ------------------------------------------------------------

    def _execute_kaggle(
        self,
        provider_spec: registry.ProviderSpec,
        *,
        run_id: str,
        bundle_info: dict[str, Any],
        resume_info: dict[str, Any] | None,
        bootstrap_argv: Sequence[str],
        steps: int,
    ) -> dict[str, Any]:
        counted = {
            "allocations": 0,
            "uploads": 0,
            "bootstrap_runs": 0,
            "polls": 0,
            "fetches": 0,
            "releases": 0,
        }
        started = time.monotonic()
        session: KaggleSession | None = None
        error: BaseException | None = None
        result_payload: dict[str, Any] | None = None
        release_info: dict[str, Any] = {}
        try:
            session = self.kaggle.allocate(provider_spec.key, run_id=run_id)
            counted["allocations"] = 1
            bundle_path, bundle_bytes, bundle_sha = _load_bundle(bundle_info)
            _, resume_bytes = _load_resume(resume_info)
            uploads = self.kaggle.upload(
                session, bundle_bytes=bundle_bytes, resume_bytes=resume_bytes
            )
            counted["uploads"] = int(uploads.get("uploads") or 0)

            save_remote = f"{KAGGLE_REMOTE}/checkpoints/{KAGGLE_CHECKPOINT_NAME}"
            resume_remote = (
                f"{KAGGLE_REMOTE}/checkpoints/{KAGGLE_RESUME_NAME}"
                if resume_bytes is not None
                else ""
            )
            start_info = self.kaggle.start(
                session,
                bootstrap_argv=bootstrap_argv,
                resume_remote=resume_remote,
                save_remote=save_remote,
                run_timeout_sec=self.run_timeout_sec,
            )
            counted["bootstrap_runs"] += 1

            deadline = time.monotonic() + self.run_timeout_sec
            final_status = ""
            while True:
                counted["polls"] += 1
                final_status = self.kaggle.status(session)
                if final_status in {"complete", "completed"}:
                    break
                if final_status in {
                    "error",
                    "canceled",
                    "cancelled",
                    "cancelacknowledged",
                    "cancelrequested",
                }:
                    raise RemoteRunError(
                        f"kaggle kernel {session.kernel_ref} ended with status {final_status!r}"
                    )
                if time.monotonic() >= deadline:
                    raise PollTimeout(
                        f"kaggle kernel {session.kernel_ref} did not finish within "
                        f"{self.run_timeout_sec:g}s (last status {final_status!r})"
                    )
                time.sleep(
                    max(0.0, min(self.poll_interval_sec, deadline - time.monotonic()))
                )

            with tempfile.TemporaryDirectory(prefix="wubu_kaggle_fetch_") as tmp:
                fetch_dir = Path(tmp)
                self.kaggle.download(session, fetch_dir)
                counted["fetches"] += 1
                result_files = sorted(fetch_dir.rglob(KAGGLE_RESULT_NAME))
                if not result_files:
                    raise FetchError(
                        f"kaggle output missing {KAGGLE_RESULT_NAME} for {session.kernel_ref}"
                    )
                try:
                    bootstrap_result = json.loads(result_files[0].read_text(encoding="utf-8"))
                except ValueError as exc:
                    raise FetchError(f"{KAGGLE_RESULT_NAME} is not valid JSON: {exc}") from None
                if int(bootstrap_result.get("returncode", 1)) != 0:
                    raise RemoteRunError(
                        f"bootstrap exited with returncode {bootstrap_result.get('returncode')}"
                    )
                checkpoint_files = sorted(fetch_dir.rglob(KAGGLE_CHECKPOINT_NAME))
                if not checkpoint_files:
                    raise FetchError(
                        f"kaggle output missing {KAGGLE_CHECKPOINT_NAME} for {session.kernel_ref}"
                    )
                checkpoint_bytes = checkpoint_files[0].read_bytes()
                expected_size = bootstrap_result.get("checkpoint_bytes")
                if isinstance(expected_size, int) and expected_size != len(checkpoint_bytes):
                    raise FetchError(
                        "checkpoint size mismatch: remote said "
                        f"{expected_size}, fetched {len(checkpoint_bytes)}"
                    )
                sitrep_files = sorted(fetch_dir.rglob(KAGGLE_SITREP_NAME))
                sitrep_bytes = sitrep_files[0].read_bytes() if sitrep_files else None

            published = _publish(
                self.bridge,
                checkpoint_bytes=checkpoint_bytes,
                sitrep_bytes=sitrep_bytes,
                run_id=run_id,
                provider_key=provider_spec.key,
                bundle_sha=bundle_sha,
                steps=steps,
                resume_info=resume_info,
                bootstrap_result=bootstrap_result,
            )
            result_payload = {
                "schema": EXECUTOR_SCHEMA,
                "ok": True,
                "run_id": run_id,
                "provider": provider_spec.key,
                "executor": self.kind,
                "session": session.public_dict(),
                "bootstrap": {
                    "result": bootstrap_result,
                    "start": start_info,
                    "final_status": final_status,
                },
                "uploads": {
                    "bundle_bytes": len(bundle_bytes),
                    "bundle_sha256": bundle_sha,
                    "resume_bytes": len(resume_bytes) if resume_bytes else 0,
                },
                "downloads": {
                    "checkpoint_bytes": len(checkpoint_bytes),
                    "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
                    "sitrep_bytes": len(sitrep_bytes) if sitrep_bytes else 0,
                },
                "step": published["step"],
                "tokens_seen": published["tokens_seen"],
                "handoff": published["handoff"],
                "counts": dict(counted),
                "latency_sec": round(time.monotonic() - started, 3),
            }
        except BaseException as exc:  # noqa: BLE001 - always release, then re-raise
            error = exc
        finally:
            if session is not None:
                try:
                    release_info = self.kaggle.release(session)
                except Exception as exc:  # pragma: no cover - defensive
                    release_info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                counted["releases"] += 1
                if not release_info.get("ok"):
                    if error is None:
                        detail = (
                            release_info.get("error")
                            or release_info.get("kernel_error")
                            or release_info.get("dataset_error")
                            or "unknown"
                        )
                        error = ReleaseError(
                            f"failed to release kaggle kernel {session.kernel_ref}: {detail}"
                        )
                    elif isinstance(error, ExecutorError):
                        error = type(error)(
                            f"{error} (release also failed: {release_info.get('kernel_error')})"
                        )

        if error is not None:
            raise error
        assert result_payload is not None
        result_payload["release"] = release_info
        result_payload["counts"]["releases"] = counted["releases"]
        result_payload["latency_sec"] = round(time.monotonic() - started, 3)
        return result_payload

    # -- Colab -------------------------------------------------------------

    def _execute_colab(
        self,
        provider_spec: registry.ProviderSpec,
        *,
        run_id: str,
        bundle_info: dict[str, Any],
        resume_info: dict[str, Any] | None,
        bootstrap_argv: Sequence[str],
        steps: int,
    ) -> dict[str, Any]:
        counted = {
            "allocations": 0,
            "uploads": 0,
            "bootstrap_runs": 0,
            "polls": 0,
            "fetches": 0,
            "releases": 0,
        }
        started = time.monotonic()
        session: ColabSession | None = None
        error: BaseException | None = None
        result_payload: dict[str, Any] | None = None
        release_info: dict[str, Any] = {}
        try:
            session = self.colab.allocate(provider_spec.key, run_id=run_id)
            counted["allocations"] = 1
            _, bundle_bytes, bundle_sha = _load_bundle(bundle_info)
            _, resume_bytes = _load_resume(resume_info)

            root = session.remote
            bundle_remote = colab_abs_path(COLAB_BUNDLE_REMOTE, root=root)
            resume_remote = (
                colab_abs_path(COLAB_RESUME_REMOTE, root=root)
                if resume_bytes is not None
                else ""
            )
            save_remote = colab_abs_path(COLAB_CHECKPOINT_REMOTE, root=root)

            # The Colab contents API refuses uploads into missing parent
            # directories, so create run/ and checkpoints/ on the runtime first.
            self.colab.run_script(
                session, _colab_prepare_code(root), timeout=self.step_timeout_sec
            )
            self.colab.put(session, colab_proxy_path(bundle_remote), bundle_bytes)
            counted["uploads"] += 1
            if resume_bytes is not None:
                self.colab.put(session, colab_proxy_path(resume_remote), resume_bytes)
                counted["uploads"] += 1

            save_code = _colab_extract_code(root)
            self.colab.run_script(session, save_code, timeout=self.step_timeout_sec)
            start_code = _colab_start_code(
                remote=session.remote,
                argv=list(bootstrap_argv),
                save_path=save_remote,
                resume_path=resume_remote,
            )
            started_result = self.colab.run_script(
                session, start_code, timeout=self.step_timeout_sec
            )
            if not started_result.get("started"):
                raise RemoteRunError("colab bootstrap did not start")
            counted["bootstrap_runs"] += 1

            deadline = time.monotonic() + self.run_timeout_sec
            poll_result: dict[str, Any] | None = None
            result_remote = colab_proxy_path(colab_abs_path(COLAB_RESULT_REMOTE, root=root))
            while True:
                counted["polls"] += 1
                try:
                    raw = self.colab.read(session, result_remote)
                    poll_result = json.loads(raw.decode("utf-8"))
                    break
                except FileNotFoundError:
                    if time.monotonic() >= deadline:
                        raise PollTimeout(
                            f"colab bootstrap produced no result within {self.run_timeout_sec:g}s"
                        ) from None
                    time.sleep(
                        max(0.0, min(self.poll_interval_sec, deadline - time.monotonic()))
                    )

            if int(poll_result.get("returncode", 1)) != 0:
                raise RemoteRunError(
                    f"colab bootstrap exited with returncode {poll_result.get('returncode')}"
                )
            checkpoint_remote = colab_proxy_path(
                colab_abs_path(COLAB_CHECKPOINT_REMOTE, root=root)
            )
            try:
                checkpoint_bytes = self.colab.read(session, checkpoint_remote)
            except FileNotFoundError:
                raise FetchError(f"remote checkpoint missing: {checkpoint_remote}") from None
            counted["fetches"] += 1
            expected_size = poll_result.get("checkpoint_bytes")
            if isinstance(expected_size, int) and expected_size != len(checkpoint_bytes):
                raise FetchError(
                    f"checkpoint size mismatch: remote said {expected_size}, "
                    f"fetched {len(checkpoint_bytes)}"
                )

            sitrep_bytes: bytes | None = None
            sitrep_remote = colab_proxy_path(colab_abs_path(COLAB_SITREP_REMOTE, root=root))
            if self.colab.exists(session, sitrep_remote):
                sitrep_bytes = self.colab.read(session, sitrep_remote)

            published = _publish(
                self.bridge,
                checkpoint_bytes=checkpoint_bytes,
                sitrep_bytes=sitrep_bytes,
                run_id=run_id,
                provider_key=provider_spec.key,
                bundle_sha=bundle_sha,
                steps=steps,
                resume_info=resume_info,
                bootstrap_result=poll_result,
            )
            result_payload = {
                "schema": EXECUTOR_SCHEMA,
                "ok": True,
                "run_id": run_id,
                "provider": provider_spec.key,
                "executor": self.kind,
                "session": session.public_dict(),
                "bootstrap": {
                    "result": poll_result,
                    "start": started_result,
                },
                "uploads": {
                    "bundle_bytes": len(bundle_bytes),
                    "bundle_sha256": bundle_sha,
                    "resume_bytes": len(resume_bytes) if resume_bytes else 0,
                },
                "downloads": {
                    "checkpoint_bytes": len(checkpoint_bytes),
                    "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
                    "sitrep_bytes": len(sitrep_bytes) if sitrep_bytes else 0,
                },
                "step": published["step"],
                "tokens_seen": published["tokens_seen"],
                "handoff": published["handoff"],
                "counts": dict(counted),
                "latency_sec": round(time.monotonic() - started, 3),
            }
        except BaseException as exc:  # noqa: BLE001 - always release, then re-raise
            error = exc
        finally:
            if session is not None:
                try:
                    release_info = self.colab.release(session)
                except Exception as exc:  # pragma: no cover - defensive
                    release_info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                counted["releases"] += 1
                if not release_info.get("ok"):
                    if error is None:
                        error = ReleaseError(
                            f"failed to release colab runtime {session.endpoint}: "
                            f"{release_info.get('error', 'unknown error')}"
                        )
                    elif isinstance(error, ExecutorError):
                        error = type(error)(
                            f"{error} (release also failed: {release_info.get('error')})"
                        )

        if error is not None:
            raise error
        assert result_payload is not None
        result_payload["release"] = release_info
        result_payload["counts"]["releases"] = counted["releases"]
        result_payload["latency_sec"] = round(time.monotonic() - started, 3)
        return result_payload


_COLAB_RESULT_PRINT = 'print("WORKBENCH_JSON=" + json.dumps(result))'


def _colab_prepare_code(remote: str) -> str:
    return (
        "import json,pathlib\n"
        f"root=pathlib.Path({remote!r})\n"
        "for name in ('src','run','checkpoints'):\n"
        " (root/name).mkdir(parents=True,exist_ok=True)\n"
        "result={'prepared':True,'root':str(root)}\n"
        f"{_COLAB_RESULT_PRINT}\n"
    )


def _colab_extract_code(remote: str) -> str:
    bundle = colab_abs_path(COLAB_BUNDLE_REMOTE, root=remote)
    return (
        "import json,pathlib,tarfile\n"
        f"root=pathlib.Path({remote!r})\n"
        f"bundle={bundle!r}\n"
        "for name in ('src','run','checkpoints'):\n"
        " (root/name).mkdir(parents=True,exist_ok=True)\n"
        "with tarfile.open(bundle,'r:gz') as tf:\n"
        " tf.extractall(root/'src')\n"
        "result={'extracted':True,'files':sum(1 for _ in (root/'src').rglob('*'))}\n"
        f"{_COLAB_RESULT_PRINT}\n"
    )


def _colab_start_code(
    *,
    remote: str,
    argv: Sequence[str],
    save_path: str,
    resume_path: str,
    env: Mapping[str, str] | None = None,
) -> str:
    full_argv = gateway_mod._strip_flag(list(argv), "--resume")
    full_argv = gateway_mod._strip_flag(full_argv, "--save")
    if resume_path:
        full_argv.extend(["--resume", resume_path])
    full_argv.extend(["--save", save_path])
    extra_env = "".join(
        f"env[{key!r}]={value!r}\n" for key, value in sorted((env or {}).items())
    )
    return (
        "import json,os,pathlib,subprocess\n"
        f"root=pathlib.Path({remote!r})\n"
        "log_dir=root/'run'\n"
        "log_dir.mkdir(parents=True,exist_ok=True)\n"
        f"argv={full_argv!r}\n"
        "log=(log_dir/'bootstrap.log').open('wb')\n"
        "env=os.environ.copy()\n"
        "env['WUBU_LOG_DIR']=str(log_dir)\n"
        "env['WUBU_BUNDLE_ROOT']=str(root/'src')\n"
        f"{extra_env}"
        "p=subprocess.Popen(argv,cwd=str(root/'src'),stdout=log,stderr=log,"
        "stdin=subprocess.DEVNULL,start_new_session=True,env=env)\n"
        "(log_dir/'bootstrap.pid').write_text(str(p.pid))\n"
        "result={'started':True,'pid':p.pid,'argv':argv}\n"
        f"{_COLAB_RESULT_PRINT}\n"
    )
