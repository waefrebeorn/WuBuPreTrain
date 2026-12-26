"""Structured registry of the free AetherHub GPU pools for WuBu full-send training.

The five pools are pure data: VRAM, vendor, session policy, idle-release
policy, zero-spend circuit breaker, auto-grab retry policy, and the mapping to
the AetherHub adapter/CLI provider key. Values can be overridden through a JSON
config file (``WUBU_GPU_PROVIDER_CONFIG``) or environment variables rather than
being patched into code.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

BUDGET_CAP_ENV = "WUBU_GPU_BUDGET_CAP_USD"
REGISTRY_CONFIG_ENV = "WUBU_GPU_PROVIDER_CONFIG"

VALID_VENDORS = ("rocm", "cuda")


class CircuitBreakerOpen(RuntimeError):
    """Raised when a spend request would breach the zero-spend budget cap."""


@dataclass(frozen=True)
class CircuitBreakerPolicy:
    """Hard spend guard. A cap of 0.00 means strictly free resources only."""

    budget_cap_usd: float = 0.0
    min_ccu_floor: float = 0.0
    min_credits_floor: float = 0.0
    on_breach: str = "refuse"


@dataclass(frozen=True)
class AutoGrabPolicy:
    """Retry behaviour for grabbing an ephemeral free-GPU session."""

    enabled: bool = True
    retry_interval_sec: int = 60
    max_retries: int = 30
    backoff: str = "exponential"
    release_on_idle: bool = True


@dataclass(frozen=True)
class ProviderSpec:
    """One free cloud GPU pool reachable through AetherHub."""

    key: str
    display_name: str
    aetherhub_provider: str
    vendor: str
    vram_gb: float
    vram_gb_per_gpu: float
    max_session_hours: float
    idle_release_minutes: int
    auth_env: tuple[str, ...]
    auth_command: tuple[str, ...]
    auth_verify_command: tuple[str, ...]
    login_hint: str
    circuit_breaker: CircuitBreakerPolicy
    auto_grab: AutoGrabPolicy
    priority: int
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["auth_command"] = " ".join(self.auth_command)
        payload["auth_verify_command"] = " ".join(self.auth_verify_command)
        return payload


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def default_budget_cap_usd() -> float:
    """Budget cap from ``WUBU_GPU_BUDGET_CAP_USD`` (default 0.00, zero spend)."""

    return _env_float(BUDGET_CAP_ENV, 0.0)


def _default_providers(budget_cap_usd: float) -> tuple[ProviderSpec, ...]:
    """Return the five free pools ordered for failover (VRAM descending)."""

    return (
        ProviderSpec(
            key="modelscope_amd",
            display_name="ModelScope AMD",
            aetherhub_provider="modelscope-amd",
            vendor="rocm",
            vram_gb=192.0,
            vram_gb_per_gpu=192.0,
            max_session_hours=12.0,
            idle_release_minutes=0,
            auth_env=("MODELSCOPE_API_TOKEN", "MODELSCOPE_ACCESS_TOKEN"),
            auth_command=("aetherhub", "auth", "modelscope", "--token-stdin"),
            auth_verify_command=("aetherhub", "doctor", "--json"),
            login_hint="echo \"<modelscope token>\" | aetherhub auth modelscope --token-stdin",
            circuit_breaker=CircuitBreakerPolicy(budget_cap_usd=budget_cap_usd),
            auto_grab=AutoGrabPolicy(
                enabled=True, retry_interval_sec=90, max_retries=20, backoff="exponential"
            ),
            priority=1,
            notes="Largest pool (ROCm/HIP). Sessions are ephemeral; checkpoint often.",
        ),
        ProviderSpec(
            key="radeon_cloud",
            display_name="AMD Radeon Cloud",
            aetherhub_provider="radeon",
            vendor="rocm",
            vram_gb=48.0,
            vram_gb_per_gpu=48.0,
            max_session_hours=8.0,
            idle_release_minutes=480,
            auth_env=(),
            auth_command=("aetherhub", "auth", "radeon", "--start"),
            auth_verify_command=("aetherhub", "doctor", "--json"),
            login_hint="aetherhub auth radeon --start  (then --poll <TX_ID>)",
            circuit_breaker=CircuitBreakerPolicy(
                budget_cap_usd=budget_cap_usd, min_credits_floor=5.0
            ),
            auto_grab=AutoGrabPolicy(
                enabled=True, retry_interval_sec=60, max_retries=30, backoff="exponential"
            ),
            priority=2,
            notes="Radeon pool credits floor and 8h auto-reclaim ceiling are enforced by AetherHub.",
        ),
        ProviderSpec(
            key="kaggle_dual_t4",
            display_name="Kaggle Dual T4",
            aetherhub_provider="kaggle",
            vendor="cuda",
            vram_gb=30.0,
            vram_gb_per_gpu=15.0,
            max_session_hours=12.0,
            idle_release_minutes=0,
            auth_env=("KAGGLE_USERNAME", "KAGGLE_KEY"),
            auth_command=("aetherhub", "auth", "kaggle", "--start"),
            auth_verify_command=("aetherhub", "doctor", "--json"),
            login_hint="aetherhub auth kaggle --start  (or --key-file kaggle.json)",
            circuit_breaker=CircuitBreakerPolicy(budget_cap_usd=budget_cap_usd),
            auto_grab=AutoGrabPolicy(
                enabled=True, retry_interval_sec=120, max_retries=15, backoff="exponential"
            ),
            priority=3,
            notes="Dual T4 (2 x 15GB). Weekly GPU quota applies; session length is capped.",
        ),
        ProviderSpec(
            key="modelscope_nvidia_a10",
            display_name="ModelScope NVIDIA A10",
            aetherhub_provider="modelscope-nvidia",
            vendor="cuda",
            vram_gb=24.0,
            vram_gb_per_gpu=24.0,
            max_session_hours=12.0,
            idle_release_minutes=0,
            auth_env=("MODELSCOPE_API_TOKEN", "MODELSCOPE_ACCESS_TOKEN"),
            auth_command=("aetherhub", "auth", "modelscope", "--token-stdin"),
            auth_verify_command=("aetherhub", "doctor", "--json"),
            login_hint="echo \"<modelscope token>\" | aetherhub auth modelscope --token-stdin",
            circuit_breaker=CircuitBreakerPolicy(budget_cap_usd=budget_cap_usd),
            auto_grab=AutoGrabPolicy(
                enabled=True, retry_interval_sec=90, max_retries=20, backoff="exponential"
            ),
            priority=4,
            notes="Shares the ModelScope token with the 192GB AMD pool.",
        ),
        ProviderSpec(
            key="colab_t4",
            display_name="Google Colab T4",
            aetherhub_provider="colab",
            vendor="cuda",
            vram_gb=15.0,
            vram_gb_per_gpu=15.0,
            max_session_hours=12.0,
            idle_release_minutes=60,
            auth_env=("COLAB_CREDENTIALS",),
            auth_command=("aetherhub", "auth", "colab", "--start"),
            auth_verify_command=("aetherhub", "doctor", "--json"),
            login_hint="aetherhub auth colab --start  (then --code <oauth code>)",
            circuit_breaker=CircuitBreakerPolicy(
                budget_cap_usd=budget_cap_usd, min_ccu_floor=2.0
            ),
            auto_grab=AutoGrabPolicy(
                enabled=True, retry_interval_sec=60, max_retries=30, backoff="exponential"
            ),
            priority=5,
            notes="Free T4; Pro/Ultra accounts expose L4/A100/H100/G4 via the same Colab adapter.",
        ),
    )


def _apply_overrides(
    providers: Sequence[ProviderSpec], overrides: dict[str, Any]
) -> tuple[ProviderSpec, ...]:
    by_key = {spec.key: spec for spec in providers}
    for key, patch in (overrides.get("providers") or {}).items():
        if key not in by_key or not isinstance(patch, dict):
            continue
        spec = by_key[key]
        data = {
            "key": spec.key,
            "display_name": spec.display_name,
            "aetherhub_provider": spec.aetherhub_provider,
            "vendor": spec.vendor,
            "vram_gb": spec.vram_gb,
            "vram_gb_per_gpu": spec.vram_gb_per_gpu,
            "max_session_hours": spec.max_session_hours,
            "idle_release_minutes": spec.idle_release_minutes,
            "auth_env": spec.auth_env,
            "auth_command": spec.auth_command,
            "auth_verify_command": spec.auth_verify_command,
            "login_hint": spec.login_hint,
            "circuit_breaker": asdict(spec.circuit_breaker),
            "auto_grab": asdict(spec.auto_grab),
            "priority": spec.priority,
            "notes": spec.notes,
        }
        for field_name in (
            "display_name",
            "aetherhub_provider",
            "vendor",
            "vram_gb",
            "vram_gb_per_gpu",
            "max_session_hours",
            "idle_release_minutes",
            "login_hint",
            "priority",
            "notes",
        ):
            if field_name in patch:
                data[field_name] = patch[field_name]
        if isinstance(patch.get("circuit_breaker"), dict):
            data["circuit_breaker"].update(patch["circuit_breaker"])
        if isinstance(patch.get("auto_grab"), dict):
            data["auto_grab"].update(patch["auto_grab"])
        if isinstance(patch.get("auth_env"), list):
            data["auth_env"] = tuple(patch["auth_env"])
        if isinstance(patch.get("auth_command"), list):
            data["auth_command"] = tuple(patch["auth_command"])
        by_key[key] = ProviderSpec(
            key=data["key"],
            display_name=data["display_name"],
            aetherhub_provider=data["aetherhub_provider"],
            vendor=data["vendor"],
            vram_gb=float(data["vram_gb"]),
            vram_gb_per_gpu=float(data["vram_gb_per_gpu"]),
            max_session_hours=float(data["max_session_hours"]),
            idle_release_minutes=int(data["idle_release_minutes"]),
            auth_env=tuple(data["auth_env"]),
            auth_command=tuple(data["auth_command"]),
            auth_verify_command=tuple(data["auth_verify_command"]),
            login_hint=data["login_hint"],
            circuit_breaker=CircuitBreakerPolicy(**data["circuit_breaker"]),
            auto_grab=AutoGrabPolicy(**data["auto_grab"]),
            priority=int(data["priority"]),
            notes=data["notes"],
        )
    return tuple(sorted(by_key.values(), key=lambda spec: (-spec.vram_gb, spec.priority, spec.key)))


def default_providers(
    budget_cap_usd: float | None = None, config_path: str | os.PathLike[str] | None = None
) -> tuple[ProviderSpec, ...]:
    """Build the provider registry, applying env/config overrides."""

    cap = default_budget_cap_usd() if budget_cap_usd is None else float(budget_cap_usd)
    if cap < 0.0:
        raise ValueError("budget_cap_usd must be >= 0")
    providers = _default_providers(cap)
    resolved = config_path or os.environ.get(REGISTRY_CONFIG_ENV)
    if resolved:
        path = Path(resolved)
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                overrides = json.load(handle)
            if isinstance(overrides, dict):
                if "budget_cap_usd" in overrides:
                    cap = float(overrides["budget_cap_usd"])
                    if cap < 0.0:
                        raise ValueError("budget_cap_usd must be >= 0")
                    providers = _default_providers(cap)
                providers = _apply_overrides(providers, overrides)
    return tuple(sorted(providers, key=lambda spec: (-spec.vram_gb, spec.priority, spec.key)))


def iter_providers(
    budget_cap_usd: float | None = None, config_path: str | os.PathLike[str] | None = None
) -> Iterator[ProviderSpec]:
    return iter(default_providers(budget_cap_usd=budget_cap_usd, config_path=config_path))


def get_provider(
    identifier: str,
    budget_cap_usd: float | None = None,
    config_path: str | os.PathLike[str] | None = None,
) -> ProviderSpec:
    """Look up a provider by canonical key, AetherHub provider key, or display name."""

    needle = identifier.strip().lower()
    for spec in default_providers(budget_cap_usd=budget_cap_usd, config_path=config_path):
        if needle in {
            spec.key.lower(),
            spec.aetherhub_provider.lower(),
            spec.display_name.lower(),
            spec.aetherhub_provider.lower().replace("-", "_"),
        }:
            return spec
    known = ", ".join(spec.key for spec in default_providers(config_path=config_path))
    raise KeyError(f"unknown provider {identifier!r} (known: {known})")


def failover_order(
    *,
    vendor: str | None = None,
    min_vram_gb: float | None = None,
    exclude: Iterable[str] = (),
    budget_cap_usd: float | None = None,
    config_path: str | os.PathLike[str] | None = None,
) -> list[ProviderSpec]:
    """Return providers in failover order filtered by vendor/VRAM/exclusions."""

    if vendor is not None and vendor not in VALID_VENDORS:
        raise ValueError(f"vendor must be one of {VALID_VENDORS}, got {vendor!r}")
    excluded = {str(item).strip().lower() for item in exclude if str(item).strip()}

    def is_excluded(spec: ProviderSpec) -> bool:
        aliases = {
            spec.key.lower(),
            spec.aetherhub_provider.lower(),
            spec.aetherhub_provider.lower().replace("-", "_"),
        }
        return bool(aliases & excluded)

    ordered = [
        spec
        for spec in default_providers(budget_cap_usd=budget_cap_usd, config_path=config_path)
        if (vendor is None or spec.vendor == vendor)
        and (min_vram_gb is None or spec.vram_gb >= float(min_vram_gb))
        and not is_excluded(spec)
    ]
    return ordered


def validate_registry(providers: Sequence[ProviderSpec]) -> list[str]:
    """Return a list of registry problems (empty list means healthy)."""

    problems: list[str] = []
    if len(providers) != 5:
        problems.append(f"expected 5 providers, found {len(providers)}")
    seen_keys: set[str] = set()
    for spec in providers:
        if spec.key in seen_keys:
            problems.append(f"duplicate provider key: {spec.key}")
        seen_keys.add(spec.key)
        if spec.vendor not in VALID_VENDORS:
            problems.append(f"{spec.key}: invalid vendor {spec.vendor!r}")
        if spec.vram_gb <= 0.0:
            problems.append(f"{spec.key}: vram_gb must be > 0")
        if spec.circuit_breaker.budget_cap_usd < 0.0:
            problems.append(f"{spec.key}: budget cap must be >= 0")
        if not spec.aetherhub_provider:
            problems.append(f"{spec.key}: missing AetherHub adapter mapping")
        if not spec.auth_command:
            problems.append(f"{spec.key}: missing auth command")
    return problems


@dataclass
class CircuitBreaker:
    """Zero-spend circuit breaker with a configurable hard budget cap."""

    budget_cap_usd: float = 0.0
    spent_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.budget_cap_usd < 0.0:
            raise ValueError("budget_cap_usd must be >= 0")
        if self.spent_usd < 0.0:
            raise ValueError("spent_usd must be >= 0")

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.budget_cap_usd - self.spent_usd)

    @property
    def is_open(self) -> bool:
        if self.budget_cap_usd <= 0.0:
            return self.spent_usd > 0.0
        return self.spent_usd >= self.budget_cap_usd

    def check(self, incremental_usd: float = 0.0) -> None:
        """Refuse any spend that would breach the configured cap."""

        if incremental_usd < 0.0:
            raise ValueError("incremental_usd must be >= 0")
        if self.budget_cap_usd <= 0.0:
            if incremental_usd > 0.0 or self.spent_usd > 0.0:
                raise CircuitBreakerOpen(
                    "zero-spend circuit breaker open: budget cap is $0.00 and this "
                    f"action would spend ${incremental_usd + self.spent_usd:.2f}"
                )
            return
        if self.spent_usd + incremental_usd > self.budget_cap_usd + 1e-9:
            raise CircuitBreakerOpen(
                f"circuit breaker open: ${self.spent_usd + incremental_usd:.2f} would exceed "
                f"cap ${self.budget_cap_usd:.2f}"
            )

    def record(self, usd: float) -> float:
        self.check(usd)
        self.spent_usd += usd
        return self.spent_usd

    def as_dict(self) -> dict[str, Any]:
        return {
            "budget_cap_usd": round(self.budget_cap_usd, 4),
            "spent_usd": round(self.spent_usd, 4),
            "remaining_usd": round(self.remaining_usd, 4),
            "is_open": self.is_open,
        }

    @classmethod
    def from_env(cls, spent_usd: float = 0.0) -> "CircuitBreaker":
        return cls(budget_cap_usd=default_budget_cap_usd(), spent_usd=spent_usd)


def registry_snapshot(
    budget_cap_usd: float | None = None, config_path: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    """JSON-serializable snapshot of the whole registry."""

    providers = default_providers(budget_cap_usd=budget_cap_usd, config_path=config_path)
    cap = default_budget_cap_usd() if budget_cap_usd is None else float(budget_cap_usd)
    return {
        "budget_cap_usd": cap,
        "count": len(providers),
        "providers": [spec.as_dict() for spec in providers],
        "problems": validate_registry(providers),
    }
