"""WuBu GPU Full Send orchestrator.

Wraps the local AetherHub install (``/workspace/.venvs/wubu-gpu/bin/aetherhub``
or PATH), enforces a zero-spend circuit breaker and a hard validation preflight
gate, and schedules free-GPU failover across the five AetherHub compute pools.

Subcommands: status, doctor, plan, bundle, preflight, launch, sync, failover,
release.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_cluster import registry as provider_sources
    from tools.gpu_full_send import bundle as bundle_mod
    from tools.gpu_full_send import checkpoint_bridge as bridge_mod
    from tools.gpu_full_send import provider_registry as registry
    from tools.gpu_full_send import remote_executor as executor_mod
    from tools.gpu_full_send import us_gpu_executor as us_executor_mod
else:
    from tools.gpu_cluster import registry as provider_sources
    from . import bundle as bundle_mod
    from . import checkpoint_bridge as bridge_mod
    from . import provider_registry as registry
    from . import remote_executor as executor_mod
    from . import us_gpu_executor as us_executor_mod

DEFAULT_AETHERHUB_PATHS = ("/workspace/.venvs/wubu-gpu/bin/aetherhub",)
BUNDLE_DEFAULT_RELPATH = Path("dist") / bundle_mod.BUNDLE_NAME

REQUIRED_SOURCE_FILES = (
    "Makefile",
    "src/wubu_main.c",
    "scripts/stream_parquet.py",
    "scripts/wubu_regression_eval.sh",
    "scripts/wubu_launch_preflight.sh",
    "research/hf_parquet_mega_2000.json",
    "tools/gpu_full_send/remote_bootstrap.sh",
)

AUTH_READY_VALUES = {"configured", "ready", "ok", "valid", "authenticated", "1 account(s)"}
AUTH_ACCOUNT_PATTERN = re.compile(r"^[1-9]\d*\s+account\(s\)$")


@dataclass
class CommandResult:
    args: list[str]
    returncode: int
    stdout: str
    stderr: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "args": self.args,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def repo_root() -> Path:
    env = os.environ.get("WUBU_REPO_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def default_state_dir(root: Path | None = None) -> Path:
    env = os.environ.get("WUBU_GPU_FULL_SEND_STATE")
    if env:
        return Path(env).resolve()
    base = (root or repo_root()).resolve()
    return base / "checkpoints" / "gpu_full_send"


def validation_stamp_path(state_dir: Path) -> Path:
    env = os.environ.get("WUBU_GPU_VALIDATED_STAMP")
    if env:
        return Path(env)
    return state_dir / "validated.stamp"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_command(
    args: Sequence[str],
    *,
    timeout: float = 120.0,
    env: dict[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> CommandResult:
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
        return CommandResult(argv, proc.returncode, proc.stdout or "", proc.stderr or "")
    except FileNotFoundError as exc:
        return CommandResult(argv, 127, "", str(exc))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CommandResult(argv, 124, stdout, stderr + f"\ntimeout after {timeout}s")


def git_commit(root: Path) -> str | None:
    result = run_command(["git", "rev-parse", "HEAD"], cwd=root, timeout=15)
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


def discover_aetherhub() -> Path | None:
    env = os.environ.get("AETHERHUB_BIN")
    if env:
        candidate = Path(env)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    for raw in DEFAULT_AETHERHUB_PATHS:
        candidate = Path(raw)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("aetherhub")
    return Path(found) if found else None


@dataclass
class AetherHubAdapter:
    """Thin wrapper around the local AetherHub CLI."""

    binary: Path | None

    @property
    def available(self) -> bool:
        return self.binary is not None

    def version(self) -> str | None:
        if self.binary is None:
            return None
        result = run_command([str(self.binary), "--version"], timeout=20)
        if result.returncode != 0:
            return None
        text = (result.stdout or result.stderr).strip()
        return text or None

    def doctor(self) -> dict[str, Any] | None:
        if self.binary is None:
            return None
        result = run_command([str(self.binary), "doctor", "--json"], timeout=45)
        if result.returncode != 0:
            return None
        try:
            data = json.loads(result.stdout)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def status(self) -> dict[str, Any]:
        if self.binary is None:
            return {"running": False, "text": "aetherhub not found"}
        result = run_command([str(self.binary), "status"], timeout=20)
        text = (result.stdout + "\n" + result.stderr).strip()
        running = result.returncode == 0 and "not running" not in text.lower()
        return {"running": running, "text": text, "returncode": result.returncode}

    def auth_status(self) -> dict[str, str]:
        data = self.doctor() or {}
        auth = data.get("auth")
        if not isinstance(auth, dict):
            return {}
        return {str(key): str(value) for key, value in auth.items()}

    def provider_auth_map(self) -> dict[str, str | None]:
        auth = self.auth_status()
        kaggle = auth.get("kaggle")
        kaggle_ready, kaggle_reason = us_executor_mod.KaggleCLI().available()
        if not kaggle_ready:
            kaggle = kaggle_reason
        elif not AetherHubAdapter.is_authenticated(kaggle):
            kaggle = "configured"
        mapping = {
            "modelscope_amd": auth.get("modelscope"),
            "radeon_cloud": auth.get("radeon"),
            "kaggle_dual_t4": kaggle,
            "modelscope_nvidia_a10": auth.get("modelscope"),
            "colab_t4": auth.get("colab"),
        }
        return mapping

    @staticmethod
    def is_authenticated(value: str | None) -> bool:
        if not value:
            return False
        text = value.strip().lower()
        if text in AUTH_READY_VALUES:
            return True
        return AUTH_ACCOUNT_PATTERN.match(text) is not None

    def ensure_server(self) -> CommandResult:
        if self.binary is None:
            return CommandResult(["aetherhub"], 127, "", "aetherhub not found")
        status = self.status()
        if status.get("running"):
            return CommandResult([str(self.binary), "serve", "--daemon"], 0, "already running", "")
        return run_command([str(self.binary), "serve", "--daemon"], timeout=60)

    def stop(self) -> CommandResult:
        if self.binary is None:
            return CommandResult(["aetherhub", "stop"], 127, "", "aetherhub not found")
        return run_command([str(self.binary), "stop"], timeout=30)


def _flatten(values: Iterable[str] | None) -> list[str]:
    items: list[str] = []
    for value in values or ():
        for part in str(value).split(","):
            part = part.strip()
            if part:
                items.append(part)
    return items


def _read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def validation_status(root: Path, state_dir: Path) -> dict[str, Any]:
    stamp_path = validation_stamp_path(state_dir)
    current_commit = git_commit(root)
    if not stamp_path.is_file():
        return {
            "validated": False,
            "reason": f"missing validation stamp {stamp_path}",
            "stamp_path": str(stamp_path),
            "commit": current_commit,
        }
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "validated": False,
            "reason": f"unreadable validation stamp: {exc}",
            "stamp_path": str(stamp_path),
            "commit": current_commit,
        }
    if not isinstance(stamp, dict) or stamp.get("validated") is not True:
        return {
            "validated": False,
            "reason": "validation stamp does not record a passing gate",
            "stamp_path": str(stamp_path),
            "commit": current_commit,
        }
    stamp_commit = stamp.get("commit")
    if current_commit and stamp_commit and stamp_commit != current_commit:
        return {
            "validated": False,
            "reason": (
                f"validation stamp commit {stamp_commit[:12]} does not match "
                f"current HEAD {current_commit[:12]}"
            ),
            "stamp_path": str(stamp_path),
            "commit": current_commit,
            "stamp_commit": stamp_commit,
        }
    return {
        "validated": True,
        "stamp_path": str(stamp_path),
        "commit": current_commit,
        "stamp_commit": stamp_commit,
        "validated_at": stamp.get("validated_at"),
        "gate": stamp.get("gate"),
    }


def write_validation_stamp(
    root: Path,
    state_dir: Path,
    *,
    gate: str = "STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh",
    validated: bool = True,
) -> dict[str, Any]:
    stamp_path = validation_stamp_path(state_dir)
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "validated": bool(validated),
        "commit": git_commit(root),
        "validated_at": utc_now(),
        "gate": gate,
    }
    bridge_mod.atomic_write_json(stamp_path, payload)
    return payload


def run_validation_gate(root: Path, *, timeout: float = 3600.0) -> CommandResult:
    env = os.environ.copy()
    env["STRICT_TIMELESS"] = "1"
    return run_command(
        ["bash", "scripts/wubu_regression_eval.sh"], cwd=root, env=env, timeout=timeout
    )


def _check(name: str, ok: bool, detail: str, *, required: bool = True) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "required": bool(required), "detail": detail}


def doctor_report(root: Path, state_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    missing = [rel for rel in REQUIRED_SOURCE_FILES if not (root / rel).is_file()]
    checks.append(
        _check(
            "repo_required_files",
            not missing,
            "all required sources present" if not missing else f"missing: {missing}",
        )
    )

    adapter = AetherHubAdapter(discover_aetherhub())
    version = adapter.version() if adapter.available else None
    checks.append(
        _check(
            "aetherhub_cli",
            adapter.available and bool(version),
            f"{adapter.binary} ({version})" if adapter.available and version else "aetherhub CLI not found or not runnable",
        )
    )
    hub_doctor = adapter.doctor() if adapter.available else None
    if hub_doctor is not None:
        checks.append(
            _check(
                "aetherhub_doctor",
                bool(hub_doctor.get("ok")),
                f"aetherhub version {hub_doctor.get('version')} on {hub_doctor.get('platform')}",
            )
        )
    else:
        checks.append(
            _check(
                "aetherhub_doctor",
                False,
                "aetherhub doctor --json did not return valid JSON",
                required=False,
            )
        )

    providers = registry.default_providers()
    problems = registry.validate_registry(providers)
    checks.append(
        _check(
            "provider_registry",
            not problems,
            f"{len(providers)} providers" if not problems else "; ".join(problems),
        )
    )

    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        probe = state_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = True
    except OSError as exc:
        writable = False
        detail = str(exc)
    checks.append(
        _check(
            "state_dir_writable",
            writable,
            str(state_dir) if writable else f"state dir not writable: {detail}",
        )
    )

    validation = validation_status(root, state_dir)
    checks.append(
        _check(
            "validation_stamp",
            validation["validated"],
            "validated" if validation["validated"] else validation.get("reason", "not validated"),
            required=False,
        )
    )

    auth_map = adapter.provider_auth_map() if adapter.available else {}
    healthy = all(check["ok"] for check in checks if check["required"])
    return {
        "healthy": healthy,
        "repo_root": str(root),
        "python": sys.version.split()[0],
        "commit": git_commit(root),
        "state_dir": str(state_dir),
        "aetherhub": {
            "binary": str(adapter.binary) if adapter.binary else None,
            "version": version,
            "doctor_ok": bool(hub_doctor.get("ok")) if hub_doctor else False,
            "platform": hub_doctor.get("platform") if hub_doctor else None,
            "install_mode": hub_doctor.get("install_mode") if hub_doctor else None,
        },
        "auth": auth_map,
        "budget_cap_usd": registry.default_budget_cap_usd(),
        "validation": validation,
        "checks": checks,
    }


def provider_sources_report(
    root: Path,
    *,
    eligible_only: bool = False,
    exclude: Sequence[str] = (),
) -> dict[str, Any]:
    relpath = Path("tools") / "gpu_cluster" / "providers.json"
    try:
        data = provider_sources.load_provider_registry(root / relpath)
    except provider_sources.ProviderRegistryError as exc:
        return {"ok": False, "registry": relpath.as_posix(), "error": str(exc)}
    errors = provider_sources.validate_provider_registry(data)
    if errors:
        return {
            "ok": False,
            "registry": relpath.as_posix(),
            "errors": errors,
        }
    selected = provider_sources.select_providers(
        data, eligible_only=eligible_only, exclude=exclude
    )
    fields = (
        "id",
        "name",
        "status",
        "gpu_types",
        "vram",
        "free_quota",
        "recurring",
        "credit_card_required",
        "application_required",
        "unattended_training",
        "cli_api",
        "source_urls",
        "verified_at",
    )
    return {
        "ok": True,
        "schema": "wubu.gpu_cluster.selection",
        "registry": relpath.as_posix(),
        "generated": data["generated"],
        "count": len(selected),
        "providers": [{name: provider[name] for name in fields} for provider in selected],
    }


def plan_report(
    root: Path,
    state_dir: Path,
    *,
    vendor: str | None = None,
    min_vram: float | None = None,
    exclude: Sequence[str] = (),
    only_provider: str | None = None,
) -> dict[str, Any]:
    adapter = AetherHubAdapter(discover_aetherhub())
    auth_map = adapter.provider_auth_map() if adapter.available else {}
    specs = registry.failover_order(
        vendor=vendor, min_vram_gb=min_vram, exclude=exclude
    )
    if only_provider:
        wanted = registry.get_provider(only_provider).key
        specs = [spec for spec in specs if spec.key == wanted]

    entries = []
    for order, spec in enumerate(specs, start=1):
        status = auth_map.get(spec.key)
        entries.append(
            {
                "order": order,
                "key": spec.key,
                "display_name": spec.display_name,
                "aetherhub_provider": spec.aetherhub_provider,
                "vendor": spec.vendor,
                "vram_gb": spec.vram_gb,
                "vram_gb_per_gpu": spec.vram_gb_per_gpu,
                "max_session_hours": spec.max_session_hours,
                "idle_release_minutes": spec.idle_release_minutes,
                "budget_cap_usd": spec.circuit_breaker.budget_cap_usd,
                "circuit_breaker": asdict(spec.circuit_breaker),
                "auto_grab": asdict(spec.auto_grab),
                "auth_status": status,
                "authenticated": AetherHubAdapter.is_authenticated(status),
                "auth_command": " ".join(spec.auth_command),
                "login_hint": spec.login_hint,
                "notes": spec.notes,
            }
        )

    bundle_path = root / BUNDLE_DEFAULT_RELPATH
    bundle_info = None
    if bundle_path.is_file():
        bundle_info = {
            "path": str(bundle_path),
            "sha256": bundle_mod.sha256_file(bundle_path),
            "bytes": bundle_path.stat().st_size,
        }

    handoff_info = None
    try:
        handoff = bridge_mod.CheckpointBridge(state_dir).handoff()
        handoff_info = {
            "run_id": handoff.get("run_id"),
            "step": handoff.get("step"),
            "provider": handoff.get("provider"),
            "checkpoint": handoff.get("checkpoint_name"),
            "checkpoint_sha256": handoff.get("checkpoint_sha256"),
            "updated_at": handoff.get("updated_at"),
        }
    except bridge_mod.CheckpointBridgeError:
        handoff_info = None

    validation = validation_status(root, state_dir)
    return {
        "repo_root": str(root),
        "state_dir": str(state_dir),
        "budget_cap_usd": registry.default_budget_cap_usd(),
        "validated": validation["validated"],
        "validation": validation,
        "providers": entries,
        "bundle": bundle_info,
        "handoff": handoff_info,
        "aetherhub": {
            "binary": str(adapter.binary) if adapter.binary else None,
            "version": adapter.version() if adapter.available else None,
        },
    }


def _bundle_roundtrip_check(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="wubu_bundle_check_") as tmp:
        out = Path(tmp) / bundle_mod.BUNDLE_NAME
        built = bundle_mod.build_bundle(root, out)
        verified = bundle_mod.verify_bundle(out, built["manifest_path"])
        return {
            "ok": bool(verified.get("ok")) and verified.get("has_bootstrap", False),
            "bundle_sha256": built["bundle_sha256"],
            "file_count": built["file_count"],
        }


def preflight_report(
    root: Path,
    state_dir: Path,
    *,
    run_gate: bool = False,
    force_unvalidated: bool = False,
    write_stamp: bool = True,
    deep: bool = False,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    missing = [rel for rel in REQUIRED_SOURCE_FILES if not (root / rel).is_file()]
    checks.append(
        _check(
            "repo_required_files",
            not missing,
            "all required sources present" if not missing else f"missing: {missing}",
        )
    )

    binary = root / "wubu_fast"
    checks.append(
        _check(
            "wubu_fast_binary",
            binary.is_file() and os.access(binary, os.X_OK),
            str(binary) if binary.is_file() else f"missing: {binary} (run make -j4 fast)",
            required=False,
        )
    )
    launch_script = root / "scripts" / "wubu_launch_preflight.sh"
    checks.append(
        _check(
            "launch_preflight_script",
            launch_script.is_file() and os.access(launch_script, os.X_OK),
            str(launch_script) if launch_script.is_file() else f"missing: {launch_script}",
            required=False,
        )
    )

    adapter = AetherHubAdapter(discover_aetherhub())
    checks.append(
        _check(
            "aetherhub_cli",
            adapter.available,
            str(adapter.binary) if adapter.binary else "aetherhub CLI not found",
        )
    )

    providers = registry.default_providers()
    problems = registry.validate_registry(providers)
    checks.append(
        _check(
            "provider_registry",
            not problems,
            f"{len(providers)} providers" if not problems else "; ".join(problems),
        )
    )

    breaker = registry.CircuitBreaker.from_env()
    try:
        breaker.check(0.0)
        breaker_ok = True
        breaker_detail = f"budget cap ${breaker.budget_cap_usd:.2f}"
    except registry.CircuitBreakerOpen as exc:
        breaker_ok = False
        breaker_detail = str(exc)
    checks.append(_check("zero_spend_circuit_breaker", breaker_ok, breaker_detail))

    bundle_check = _bundle_roundtrip_check(root)
    checks.append(
        _check(
            "bundle_roundtrip",
            bundle_check["ok"],
            f"{bundle_check['file_count']} files, sha256 {bundle_check['bundle_sha256'][:16]}...",
        )
    )

    gate_result: dict[str, Any] | None = None
    if run_gate:
        gate = run_validation_gate(root)
        gate_result = {
            "command": "STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh",
            "returncode": gate.returncode,
            "stdout_tail": gate.stdout[-2000:],
            "stderr_tail": gate.stderr[-2000:],
        }
        if gate.returncode == 0 and write_stamp:
            write_validation_stamp(root, state_dir)
        checks.append(
            _check(
                "validation_gate_run",
                gate.returncode == 0,
                "regression gate passed" if gate.returncode == 0 else f"gate exited {gate.returncode}",
            )
        )

    validation = validation_status(root, state_dir)
    validated_ok = validation["validated"] or force_unvalidated
    detail = (
        "validated"
        if validation["validated"]
        else ("forced unvalidated" if force_unvalidated else validation.get("reason", "not validated"))
    )
    checks.append(_check("validation_gate", validated_ok, detail))

    deep_report: dict[str, Any] | None = None
    if deep:
        if launch_script.is_file():
            proc = run_command(["bash", str(launch_script), "--json"], timeout=900)
            try:
                deep_report = json.loads(proc.stdout)
            except (TypeError, ValueError) as exc:
                deep_report = {
                    "ok": False,
                    "error": f"invalid JSON from launch preflight: {exc}",
                    "stderr_tail": proc.stderr[-500:],
                }
            deep_ok = proc.returncode == 0 and bool(deep_report.get("ok"))
            checks.append(
                _check(
                    "launch_preflight_deep",
                    deep_ok,
                    (
                        "wubu_fast build + warm-start + smoke train + Parquet + AetherHub ok"
                        if deep_ok
                        else f"launch preflight failed (rc={proc.returncode}): "
                        f"{deep_report.get('failed') or proc.stderr[-300:]}"
                    ),
                )
            )
        else:
            checks.append(_check("launch_preflight_deep", False, "launch preflight script missing"))

    required_ok = all(check["ok"] for check in checks if check["required"])
    return {
        "ok": required_ok,
        "ready_for_live": required_ok and validation["validated"],
        "validated": validation["validated"],
        "force_unvalidated": force_unvalidated,
        "repo_root": str(root),
        "state_dir": str(state_dir),
        "budget_cap_usd": registry.default_budget_cap_usd(),
        "checks": checks,
        "validation": validation,
        "gate_run": gate_result,
        "deep": deep_report,
    }


def _choose_provider(
    specs: Sequence[registry.ProviderSpec], auth_map: dict[str, str | None]
) -> registry.ProviderSpec | None:
    if not specs:
        return None
    for spec in specs:
        if AetherHubAdapter.is_authenticated(auth_map.get(spec.key)):
            return spec
    return specs[0]


def _remote_bootstrap_command(
    *,
    steps: int,
    batch: int,
    workers: int,
    scale: str,
    resume_path: str | None = None,
    stage: str = "stage1_base_pretrain",
    max_seconds: int = 0,
) -> list[str]:
    command = [
        "bash",
        bundle_mod.BOOTSTRAP_ARCNAME,
        "--steps",
        str(int(steps)),
        "--batch",
        str(int(batch)),
        "--workers",
        str(int(workers)),
        "--scale",
        str(scale),
        "--stage",
        str(stage),
    ]
    if resume_path:
        command.extend(["--resume", str(resume_path)])
    if max_seconds:
        command.extend(["--max-seconds", str(int(max_seconds))])
    return command


def launch_plan(
    root: Path,
    state_dir: Path,
    *,
    live: bool = False,
    provider: str | None = None,
    vendor: str | None = None,
    min_vram: float | None = None,
    exclude: Sequence[str] = (),
    run_id: str | None = None,
    resume: bool = True,
    steps: int = 500,
    batch: int = 16,
    workers: int = 4,
    scale: str = "base",
    estimated_cost_usd: float = 0.0,
    force_unvalidated: bool = False,
    bundle_path: str | None = None,
    executor: Any | None = None,
    allocator: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    validation = validation_status(root, state_dir)
    if live and not validation["validated"] and not force_unvalidated:
        return 2, {
            "ok": False,
            "error": "preflight gate refused --live: no validated stamp present",
            "validation": validation,
            "hint": (
                "Run STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (or "
                "`preflight --run-gate`) or pass --force-unvalidated explicitly."
            ),
        }

    breaker = registry.CircuitBreaker.from_env()
    try:
        breaker.check(estimated_cost_usd)
    except registry.CircuitBreakerOpen as exc:
        return 2, {"ok": False, "error": str(exc), "circuit_breaker": breaker.as_dict()}

    adapter = AetherHubAdapter(discover_aetherhub())
    auth_map = adapter.provider_auth_map() if adapter.available else {}
    specs = registry.failover_order(
        vendor=vendor, min_vram_gb=min_vram, exclude=exclude
    )
    selected: registry.ProviderSpec | None = None
    if provider:
        try:
            spec = registry.get_provider(provider)
        except KeyError as exc:
            return 2, {"ok": False, "error": str(exc)}
        if any(item.key == spec.key for item in specs):
            selected = spec
        else:
            return 2, {
                "ok": False,
                "error": f"provider {spec.key} filtered out by vendor/min-vram/exclude",
            }
    else:
        selected = _choose_provider(specs, auth_map)
    if selected is None:
        return 2, {"ok": False, "error": "no providers match the requested filters"}

    if bundle_path:
        bundle_target = Path(bundle_path)
        if not bundle_target.is_file():
            return 2, {"ok": False, "error": f"bundle not found: {bundle_target}"}
        bundle_info = {
            "path": str(bundle_target),
            "sha256": bundle_mod.sha256_file(bundle_target),
            "bytes": bundle_target.stat().st_size,
        }
    else:
        default_bundle = root / BUNDLE_DEFAULT_RELPATH
        if default_bundle.is_file():
            bundle_info = {
                "path": str(default_bundle),
                "sha256": bundle_mod.sha256_file(default_bundle),
                "bytes": default_bundle.stat().st_size,
            }
        else:
            built = bundle_mod.build_bundle(root, default_bundle)
            bundle_info = {
                "path": built["bundle_path"],
                "sha256": built["bundle_sha256"],
                "bytes": built["bundle_bytes"],
            }

    resume_info = None
    if resume:
        bridge = bridge_mod.CheckpointBridge(state_dir)
        try:
            resume_info = bridge.resolve_resume()
        except bridge_mod.CheckpointBridgeError:
            resume_info = None

    resolved_run_id = run_id or f"wubu-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    bootstrap_argv = _remote_bootstrap_command(
        steps=steps,
        batch=batch,
        workers=workers,
        scale=scale,
        resume_path=resume_info.get("checkpoint_path") if resume_info else None,
    )
    bootstrap_line = " ".join(bootstrap_argv)
    auth_status = auth_map.get(selected.key)
    authenticated = AetherHubAdapter.is_authenticated(auth_status)

    report: dict[str, Any] = {
        "ok": True,
        "executed": False,
        "live": bool(live),
        "run_id": resolved_run_id,
        "provider": {
            "key": selected.key,
            "display_name": selected.display_name,
            "aetherhub_provider": selected.aetherhub_provider,
            "vendor": selected.vendor,
            "vram_gb": selected.vram_gb,
            "max_session_hours": selected.max_session_hours,
            "idle_release_minutes": selected.idle_release_minutes,
            "auth_status": auth_status,
            "authenticated": authenticated,
            "auth_command": " ".join(selected.auth_command),
            "login_hint": selected.login_hint,
        },
        "bundle": bundle_info,
        "resume": (
            {
                "run_id": resume_info.get("run_id"),
                "step": resume_info.get("step"),
                "checkpoint_path": resume_info.get("checkpoint_path"),
                "checkpoint_sha256": resume_info.get("checkpoint_sha256"),
            }
            if resume_info
            else None
        ),
        "bootstrap_command": bootstrap_line,
        "bootstrap_argv": bootstrap_argv,
        "steps": steps,
        "batch": batch,
        "workers": workers,
        "scale": scale,
        "validation": validation,
        "circuit_breaker": breaker.as_dict(),
        "aetherhub": {
            "binary": str(adapter.binary) if adapter.binary else None,
            "server": adapter.status() if adapter.available else {"running": False},
        },
        "commands": {
            "server": [str(adapter.binary), "serve", "--daemon"] if adapter.binary else [],
            "stop": [str(adapter.binary), "stop"] if adapter.binary else [],
            "auth": list(selected.auth_command),
        },
    }

    if not live:
        report["auth_required"] = not authenticated
        return 0, report

    if not adapter.available:
        return 3, {"ok": False, "error": "aetherhub CLI not found; cannot launch live"}
    if not authenticated:
        return 4, {
            "ok": False,
            "error": (
                f"provider {selected.key} is not authenticated "
                f"(aetherhub doctor reports {auth_status!r})"
            ),
            "login_hint": selected.login_hint,
            "auth_command": " ".join(selected.auth_command),
        }
    if not adapter.status().get("running"):
        server = adapter.ensure_server()
        report["server_start"] = server.as_dict()
        if server.returncode != 0:
            return 5, {**report, "ok": False, "error": "failed to start aetherhub server"}

    dispatch_dir = state_dir / "dispatches"
    dispatch_dir.mkdir(parents=True, exist_ok=True)
    dispatch = {
        "schema": "wubu.gpu_full_send.dispatch",
        "created_at": utc_now(),
        "run_id": resolved_run_id,
        "provider": report["provider"],
        "bundle": bundle_info,
        "resume": report["resume"],
        "bootstrap_command": bootstrap_line,
        "force_unvalidated": bool(force_unvalidated),
    }
    dispatch_path = dispatch_dir / f"{resolved_run_id}.json"
    bridge_mod.atomic_write_json(dispatch_path, dispatch)
    report["dispatch_path"] = str(dispatch_path)

    remote_hook = os.environ.get("WUBU_GPU_REMOTE_LAUNCH_CMD")
    state_path = state_dir / "state.json"
    executor_result: dict[str, Any] | None = None
    if remote_hook:
        command_line = remote_hook.format(
            bundle=bundle_info["path"],
            provider=selected.aetherhub_provider,
            provider_key=selected.key,
            bootstrap=bootstrap_line,
            run_id=resolved_run_id,
        )
        hook_result = run_command(["bash", "-lc", command_line], timeout=600)
        report["remote_hook"] = hook_result.as_dict()
        report["executor"] = {"kind": "hook", "ok": hook_result.returncode == 0}
        if hook_result.returncode != 0:
            state = _read_json_if_present(state_path) or {}
            state.update(
                {
                    "run_id": resolved_run_id,
                    "provider": selected.key,
                    "aetherhub_provider": selected.aetherhub_provider,
                    "status": "failed",
                    "updated_at": utc_now(),
                }
            )
            bridge_mod.atomic_write_json(state_path, state)
            report["status"] = "failed"
            return 6, {**report, "ok": False, "error": "remote launch hook failed"}
        state = _read_json_if_present(state_path) or {}
        state.update(
            {
                "run_id": resolved_run_id,
                "provider": selected.key,
                "aetherhub_provider": selected.aetherhub_provider,
                "status": "launched",
                "updated_at": utc_now(),
                "bundle_sha256": bundle_info["sha256"],
            }
        )
        bridge_mod.atomic_write_json(state_path, state)
        report["status"] = "launched"
        report["executed"] = False
        return 0, report
    else:
        if executor is not None:
            exec_obj = executor
        elif selected.key in us_executor_mod.US_SUPPORTED_PROVIDERS:
            exec_obj = us_executor_mod.USGPUExecutor(root, state_dir)
        else:
            exec_obj = executor_mod.RemoteExecutor(root, state_dir, allocator=allocator)
        executor_kind = getattr(exec_obj, "kind", "aetherhub-notebook-gateway")
        available, reason = exec_obj.available(selected.key)
        if not available:
            state = _read_json_if_present(state_path) or {}
            state.update(
                {
                    "run_id": resolved_run_id,
                    "provider": selected.key,
                    "aetherhub_provider": selected.aetherhub_provider,
                    "status": "executor_unavailable",
                    "updated_at": utc_now(),
                    "executor_error": reason,
                }
            )
            bridge_mod.atomic_write_json(state_path, state)
            report["executor"] = {
                "kind": executor_kind,
                "available": False,
                "reason": reason,
            }
            report["status"] = "refused"
            return 6, {
                **report,
                "ok": False,
                "error": f"no working remote executor for {selected.key}: {reason}",
            }

        try:
            executor_result = exec_obj.execute(
                selected,
                run_id=resolved_run_id,
                bundle_info=bundle_info,
                resume_info=resume_info,
                bootstrap_argv=bootstrap_argv,
                steps=steps,
                batch=batch,
                workers=workers,
                scale=scale,
                estimated_cost_usd=estimated_cost_usd,
                budget_cap_usd=float(breaker.budget_cap_usd),
            )
        except executor_mod.ExecutorError as exc:
            state = _read_json_if_present(state_path) or {}
            state.update(
                {
                    "run_id": resolved_run_id,
                    "provider": selected.key,
                    "aetherhub_provider": selected.aetherhub_provider,
                    "status": "failed",
                    "updated_at": utc_now(),
                    "executor_error": str(exc),
                }
            )
            bridge_mod.atomic_write_json(state_path, state)
            report["executor"] = {
                "kind": executor_kind,
                "available": True,
                "ok": False,
                "error": str(exc),
            }
            report["status"] = "failed"
            return 6, {**report, "ok": False, "error": f"remote execution failed: {exc}"}

        report["executor"] = executor_result
        report["handoff"] = executor_result.get("handoff")

    state = _read_json_if_present(state_path) or {}
    state.update(
        {
            "run_id": resolved_run_id,
            "provider": selected.key,
            "aetherhub_provider": selected.aetherhub_provider,
            "status": "completed",
            "updated_at": utc_now(),
            "bundle_sha256": bundle_info["sha256"],
            "resume_step": report["resume"]["step"] if report["resume"] else 0,
        }
    )
    if executor_result and isinstance(executor_result.get("handoff"), dict):
        handoff = executor_result["handoff"]
        state.update(
            {
                "handoff_run_id": handoff.get("run_id"),
                "handoff_step": handoff.get("step"),
                "handoff_checkpoint_sha256": handoff.get("checkpoint_sha256"),
            }
        )
    bridge_mod.atomic_write_json(state_path, state)

    report["executed"] = True
    report["status"] = "completed"
    return 0, report


def sync_report(
    root: Path,
    state_dir: Path,
    *,
    source: str | None = None,
    run_id: str | None = None,
    provider: str = "",
    step: int | None = None,
    show_handoff: bool = False,
) -> tuple[int, dict[str, Any]]:
    bridge = bridge_mod.CheckpointBridge(state_dir)
    if show_handoff:
        try:
            handoff = bridge.resolve_resume(run_id)
        except bridge_mod.CheckpointBridgeError as exc:
            return 1, {"ok": False, "error": str(exc)}
        return 0, {"ok": True, "handoff": handoff}

    source_dir = Path(source) if source else root / "checkpoints"
    resolved_run_id = run_id or f"wubu-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    bundle_path = root / BUNDLE_DEFAULT_RELPATH
    bundle_sha = bundle_mod.sha256_file(bundle_path) if bundle_path.is_file() else None
    try:
        handoff = bridge.sync_from(
            source_dir,
            run_id=resolved_run_id,
            provider=provider,
            bundle_sha256=bundle_sha,
            step=step,
        )
        verification = bridge.verify(resolved_run_id)
    except bridge_mod.CheckpointBridgeError as exc:
        return 1, {"ok": False, "error": str(exc)}
    return 0, {"ok": True, "handoff": handoff, "verification": verification}


def failover_report(
    root: Path,
    state_dir: Path,
    *,
    from_provider: str | None = None,
    exclude: Sequence[str] = (),
    vendor: str | None = None,
    min_vram: float | None = None,
) -> tuple[int, dict[str, Any]]:
    state_path = state_dir / "state.json"
    state = _read_json_if_present(state_path) or {}
    current = from_provider or state.get("provider")
    excluded = list(exclude)
    if current:
        try:
            excluded.append(registry.get_provider(str(current)).key)
        except KeyError:
            excluded.append(str(current))
    specs = registry.failover_order(
        vendor=vendor, min_vram_gb=min_vram, exclude=excluded
    )
    adapter = AetherHubAdapter(discover_aetherhub())
    auth_map = adapter.provider_auth_map() if adapter.available else {}
    selected = _choose_provider(specs, auth_map)
    if selected is None:
        return 1, {
            "ok": False,
            "error": "no failover providers remain after filters/exclusions",
            "from": current,
            "excluded": excluded,
        }
    state.update(
        {
            "previous_provider": current,
            "provider": selected.key,
            "aetherhub_provider": selected.aetherhub_provider,
            "status": "failover_ready",
            "updated_at": utc_now(),
        }
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    bridge_mod.atomic_write_json(state_path, state)
    return 0, {
        "ok": True,
        "from": current,
        "next": selected.as_dict(),
        "authenticated": AetherHubAdapter.is_authenticated(auth_map.get(selected.key)),
        "auth_status": auth_map.get(selected.key),
        "candidates": [spec.key for spec in specs],
        "state_path": str(state_path),
    }


def release_report(
    root: Path,
    state_dir: Path,
    *,
    dry_run: bool = False,
) -> tuple[int, dict[str, Any]]:
    adapter = AetherHubAdapter(discover_aetherhub())
    command = [str(adapter.binary), "stop"] if adapter.binary else ["aetherhub", "stop"]
    report: dict[str, Any] = {
        "ok": True,
        "executed": False,
        "command": command,
        "note": "aetherhub stop releases the gateway and triggers provider release_on_stop (Colab/Radeon).",
    }
    if dry_run:
        return 0, report
    if not adapter.available:
        return 1, {"ok": False, "error": "aetherhub CLI not found", "command": command}
    result = adapter.stop()
    report["executed"] = True
    report["returncode"] = result.returncode
    report["stdout"] = result.stdout
    report["stderr"] = result.stderr
    if result.returncode != 0:
        report["ok"] = False
    else:
        state_path = state_dir / "state.json"
        state = _read_json_if_present(state_path) or {}
        if state:
            state["status"] = "released"
            state["updated_at"] = utc_now()
            bridge_mod.atomic_write_json(state_path, state)
    return (0 if report["ok"] else 1), report


def status_report(root: Path, state_dir: Path) -> dict[str, Any]:
    state = _read_json_if_present(state_dir / "state.json")
    handoff = None
    try:
        handoff = bridge_mod.CheckpointBridge(state_dir).handoff()
    except bridge_mod.CheckpointBridgeError:
        handoff = None
    adapter = AetherHubAdapter(discover_aetherhub())
    return {
        "repo_root": str(root),
        "state_dir": str(state_dir),
        "state": state,
        "handoff": (
            {
                "run_id": handoff.get("run_id"),
                "step": handoff.get("step"),
                "provider": handoff.get("provider"),
                "checkpoint_path": handoff.get("checkpoint_path"),
                "updated_at": handoff.get("updated_at"),
            }
            if handoff
            else None
        ),
        "validation": validation_status(root, state_dir),
        "aetherhub": {
            "binary": str(adapter.binary) if adapter.binary else None,
            "version": adapter.version() if adapter.available else None,
            "server": adapter.status() if adapter.available else {"running": False},
        },
        "budget_cap_usd": registry.default_budget_cap_usd(),
    }


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_provider_sources(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    del state_dir
    report = provider_sources_report(
        root, eligible_only=args.eligible, exclude=args.exclude
    )
    if args.json:
        _print_json(report)
    elif report.get("ok"):
        for provider in report["providers"]:
            print(f"{provider['id']}: {provider['status']} ({provider['vram']})")
    else:
        for error in report.get("errors", [report.get("error", "unknown error")]):
            print(error, file=sys.stderr)
    return 0 if report.get("ok") else 1


def _cmd_status(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    report = status_report(root, state_dir)
    if args.json:
        _print_json(report)
        return 0
    state = report["state"] or {}
    print(f"repo: {report['repo_root']}")
    print(f"state_dir: {report['state_dir']}")
    print(f"run_id: {state.get('run_id', '-')} | provider: {state.get('provider', '-')} | status: {state.get('status', '-')}")
    print(f"validated: {report['validation']['validated']}")
    handoff = report["handoff"] or {}
    print(f"handoff: run={handoff.get('run_id', '-')} step={handoff.get('step', '-')} checkpoint={handoff.get('checkpoint_path', '-')}")
    print(f"aetherhub: {report['aetherhub'].get('version') or 'not found'} (server running={report['aetherhub'].get('server', {}).get('running')})")
    return 0


def _cmd_doctor(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    report = doctor_report(root, state_dir)
    if args.json:
        _print_json(report)
    else:
        print(f"healthy: {report['healthy']}")
        for check in report["checks"]:
            marker = "ok" if check["ok"] else ("WARN" if not check["required"] else "FAIL")
            print(f"  [{marker}] {check['name']}: {check['detail']}")
    return 0 if report["healthy"] else 1


def _cmd_plan(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    report = plan_report(
        root,
        state_dir,
        vendor=args.vendor,
        min_vram=args.min_vram,
        exclude=_flatten(args.exclude),
        only_provider=args.provider,
    )
    if args.json:
        _print_json(report)
        return 0
    print(f"budget_cap_usd: ${report['budget_cap_usd']:.2f} | validated: {report['validated']}")
    for entry in report["providers"]:
        auth = entry["auth_status"] or "unknown"
        print(
            f"{entry['order']}. {entry['display_name']} [{entry['key']}] "
            f"vendor={entry['vendor']} vram={entry['vram_gb']:g}GB "
            f"session<={entry['max_session_hours']:g}h idle_release={entry['idle_release_minutes']}m "
            f"auth={auth} cmd='{entry['auth_command']}'"
        )
    return 0


def _cmd_bundle(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    out = Path(args.out) if args.out else root / BUNDLE_DEFAULT_RELPATH
    if not out.is_absolute():
        out = root / out
    try:
        built = bundle_mod.build_bundle(
            root, out, manifest_path=args.manifest or None
        )
        verified = bundle_mod.verify_bundle(out, built["manifest_path"])
    except bundle_mod.BundleError as exc:
        payload = {"ok": False, "error": str(exc)}
        _print_json(payload) if args.json else print(f"bundle failed: {exc}", file=sys.stderr)
        return 1
    payload = {"ok": True, **built, "verified": verified}
    if args.json:
        _print_json(payload)
    else:
        print(f"bundle: {built['bundle_path']}")
        print(f"sha256: {built['bundle_sha256']}")
        print(f"files: {built['file_count']} | bytes: {built['bundle_bytes']}")
        print(f"manifest: {built['manifest_path']}")
    return 0


def _cmd_preflight(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    report = preflight_report(
        root,
        state_dir,
        run_gate=args.run_gate,
        force_unvalidated=args.force_unvalidated,
        deep=getattr(args, "deep", False),
    )
    if args.json:
        _print_json(report)
    else:
        print(f"preflight ok: {report['ok']} | ready_for_live: {report['ready_for_live']}")
        for check in report["checks"]:
            marker = "ok" if check["ok"] else ("WARN" if not check["required"] else "FAIL")
            print(f"  [{marker}] {check['name']}: {check['detail']}")
    return 0 if report["ok"] else 1


def _cmd_launch(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    live = bool(args.live)
    code, report = launch_plan(
        root,
        state_dir,
        live=live,
        provider=args.provider,
        vendor=args.vendor,
        min_vram=args.min_vram,
        exclude=_flatten(args.exclude),
        run_id=args.run_id,
        resume=not args.no_resume,
        steps=args.steps,
        batch=args.batch,
        workers=args.workers,
        scale=args.scale,
        estimated_cost_usd=args.estimated_cost_usd,
        force_unvalidated=args.force_unvalidated,
        bundle_path=args.bundle,
    )
    if args.json:
        _print_json(report)
    elif not report.get("ok"):
        print(f"launch refused: {report.get('error')}", file=sys.stderr)
        if report.get("hint"):
            print(report["hint"], file=sys.stderr)
    else:
        provider = report["provider"]
        print(f"mode: {'LIVE' if live else 'DRY-RUN'} | run_id: {report['run_id']}")
        print(
            f"provider: {provider['display_name']} [{provider['key']}] "
            f"vendor={provider['vendor']} vram={provider['vram_gb']:g}GB "
            f"authenticated={provider['authenticated']}"
        )
        print(f"bundle: {report['bundle']['path']} sha256={report['bundle']['sha256']}")
        resume = report.get("resume")
        if resume:
            print(f"resume: step={resume['step']} checkpoint={resume['checkpoint_path']}")
        print(f"remote: {report['bootstrap_command']}")
        if not live and report.get("auth_required"):
            print(f"auth needed: {provider['login_hint']}")
        if report.get("dispatch_path"):
            print(f"dispatch: {report['dispatch_path']}")
    return code


def _cmd_sync(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    code, report = sync_report(
        root,
        state_dir,
        source=args.source,
        run_id=args.run_id,
        provider=args.provider or "",
        step=args.step,
        show_handoff=args.show_handoff,
    )
    if args.json:
        _print_json(report)
    elif not report.get("ok"):
        print(f"sync failed: {report.get('error')}", file=sys.stderr)
    elif args.show_handoff:
        handoff = report["handoff"]
        print(
            f"handoff: run={handoff.get('run_id')} step={handoff.get('step')} "
            f"checkpoint={handoff.get('checkpoint_path')} sha256={handoff.get('checkpoint_sha256')}"
        )
    else:
        handoff = report["handoff"]
        print(
            f"synced: run={handoff['run_id']} step={handoff['step']} "
            f"checkpoint={handoff['checkpoint_path']} sha256={handoff['checkpoint_sha256']}"
        )
    return code


def _cmd_failover(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    code, report = failover_report(
        root,
        state_dir,
        from_provider=args.from_provider,
        exclude=_flatten(args.exclude),
        vendor=args.vendor,
        min_vram=args.min_vram,
    )
    if args.json:
        _print_json(report)
    elif report.get("ok"):
        print(
            f"failover: {report.get('from') or '-'} -> {report['next']['display_name']} "
            f"[{report['next']['key']}] (authenticated={report['authenticated']})"
        )
    else:
        print(f"failover failed: {report.get('error')}", file=sys.stderr)
    return code


def _cmd_release(args: argparse.Namespace, root: Path, state_dir: Path) -> int:
    code, report = release_report(root, state_dir, dry_run=args.dry_run)
    if args.json:
        _print_json(report)
    elif report.get("ok"):
        if report["executed"]:
            print(f"released via: {' '.join(report['command'])}")
        else:
            print(f"would release via: {' '.join(report['command'])}")
    else:
        print(f"release failed: {report.get('error')}", file=sys.stderr)
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wubu_gpu_full_send",
        description="WuBu GPU Full Send - free-GPU AetherHub orchestration for WuBu training.",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="State directory (default: <repo>/checkpoints/gpu_full_send or WUBU_GPU_FULL_SEND_STATE)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root override (default: auto-detect or WUBU_REPO_ROOT)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    status_p = sub.add_parser("status", help="Show run state, handoff, validation, and AetherHub status")
    status_p.add_argument("--json", action="store_true")
    status_p.set_defaults(func=_cmd_status)

    doctor_p = sub.add_parser("doctor", help="Check local environment, AetherHub CLI, and auth status")
    doctor_p.add_argument("--json", action="store_true")
    doctor_p.set_defaults(func=_cmd_doctor)

    sources_p = sub.add_parser(
        "providers", help="Select providers from the validated US free-GPU registry"
    )
    sources_p.add_argument(
        "--eligible",
        action="store_true",
        help="Only verified, no-card, unattended CLI/API providers",
    )
    sources_p.add_argument("--exclude", action="append", default=[])
    sources_p.add_argument("--json", action="store_true")
    sources_p.set_defaults(func=_cmd_provider_sources)

    plan_p = sub.add_parser("plan", help="Show the free-GPU failover plan")
    plan_p.add_argument("--json", action="store_true")
    plan_p.add_argument("--vendor", choices=("rocm", "cuda"), default=None)
    plan_p.add_argument("--min-vram", type=float, default=None)
    plan_p.add_argument("--exclude", action="append", default=[])
    plan_p.add_argument("--provider", default=None)
    plan_p.set_defaults(func=_cmd_plan)

    bundle_p = sub.add_parser("bundle", help="Build the deterministic source tarball + SHA-256 manifest")
    bundle_p.add_argument("--out", default=None)
    bundle_p.add_argument("--manifest", default=None)
    bundle_p.add_argument("--json", action="store_true")
    bundle_p.set_defaults(func=_cmd_bundle)

    preflight_p = sub.add_parser("preflight", help="Run the hard validation preflight gate")
    preflight_p.add_argument("--json", action="store_true")
    preflight_p.add_argument(
        "--run-gate",
        action="store_true",
        help="Run STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh and write the validation stamp on success",
    )
    preflight_p.add_argument(
        "--force-unvalidated",
        action="store_true",
        help="Allow proceeding without a validated stamp (explicit override)",
    )
    preflight_p.add_argument(
        "--deep",
        action="store_true",
        help="Also run scripts/wubu_launch_preflight.sh (build, warm-start, smoke train, Parquet, AetherHub)",
    )
    preflight_p.set_defaults(func=_cmd_preflight)

    launch_p = sub.add_parser("launch", help="Plan or execute a GPU training launch")
    mode = launch_p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print the launch plan only (default)")
    mode.add_argument("--live", action="store_true", help="Execute the launch through AetherHub")
    launch_p.add_argument("--provider", default=None)
    launch_p.add_argument("--vendor", choices=("rocm", "cuda"), default=None)
    launch_p.add_argument("--min-vram", type=float, default=None)
    launch_p.add_argument("--exclude", action="append", default=[])
    launch_p.add_argument("--run-id", default=None)
    launch_p.add_argument("--no-resume", action="store_true")
    launch_p.add_argument("--steps", type=int, default=500)
    launch_p.add_argument("--batch", type=int, default=16)
    launch_p.add_argument("--workers", type=int, default=4)
    launch_p.add_argument("--scale", default="base")
    launch_p.add_argument("--estimated-cost-usd", type=float, default=0.0)
    launch_p.add_argument("--force-unvalidated", action="store_true")
    launch_p.add_argument("--bundle", default=None)
    launch_p.add_argument("--json", action="store_true")
    launch_p.set_defaults(func=_cmd_launch)

    sync_p = sub.add_parser("sync", help="Sync checkpoints + sitrep.json into the handoff bridge")
    sync_p.add_argument("--source", default=None, help="Checkpoint source directory (default: <repo>/checkpoints)")
    sync_p.add_argument("--run-id", default=None)
    sync_p.add_argument("--provider", default=None)
    sync_p.add_argument("--step", type=int, default=None)
    sync_p.add_argument("--show-handoff", action="store_true")
    sync_p.add_argument("--json", action="store_true")
    sync_p.set_defaults(func=_cmd_sync)

    failover_p = sub.add_parser("failover", help="Advance to the next free-GPU provider")
    failover_p.add_argument("--from-provider", default=None)
    failover_p.add_argument("--exclude", action="append", default=[])
    failover_p.add_argument("--vendor", choices=("rocm", "cuda"), default=None)
    failover_p.add_argument("--min-vram", type=float, default=None)
    failover_p.add_argument("--json", action="store_true")
    failover_p.set_defaults(func=_cmd_failover)

    release_p = sub.add_parser("release", help="Release the ephemeral GPU session / stop the gateway")
    release_p.add_argument("--provider", default=None)
    release_p.add_argument("--dry-run", action="store_true")
    release_p.add_argument("--json", action="store_true")
    release_p.set_defaults(func=_cmd_release)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve() if args.repo_root else repo_root()
    state_dir = Path(args.state_dir).resolve() if args.state_dir else default_state_dir(root)
    try:
        return int(args.func(args, root, state_dir))
    except registry.CircuitBreakerOpen as exc:
        print(f"circuit breaker open: {exc}", file=sys.stderr)
        return 2
    except bridge_mod.CheckpointBridgeError as exc:
        print(f"checkpoint bridge error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
