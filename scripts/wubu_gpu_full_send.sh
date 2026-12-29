#!/usr/bin/env bash
# WuBu GPU Full Send CLI wrapper.
#
# Activates the isolated AetherHub virtualenv when it exists, then dispatches to
# the Python orchestrator: python3 -m tools.gpu_full_send.orchestrator "$@".
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${WUBU_GPU_VENV:-/workspace/.venvs/wubu-gpu}"

if [ -x "$VENV_DIR/bin/python" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  export VIRTUAL_ENV="$VENV_DIR"
  export PATH="$VENV_DIR/bin:$PATH"
fi

if [ -x "$VENV_DIR/bin/aetherhub" ] && [ -z "${AETHERHUB_BIN:-}" ]; then
  export AETHERHUB_BIN="$VENV_DIR/bin/aetherhub"
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT_DIR"

if [ "${1:-}" = "--dry-run" ]; then
  shift
  exec "${PYTHON:-python3}" - "$ROOT_DIR" "$@" <<'PYEOF'
#!/usr/bin/env python3
"""Strict dry-run self-check for the WuBu GPU Full Send toolset.

Verifies, without touching any GPU or live service:
  * the isolated AetherHub CLI in /workspace/.venvs/wubu-gpu is runnable,
  * the five target GPU pool manifest (VRAM/vendor/display names),
  * the validation-stamp gate refuses unvalidated live launches,
  * bundle candidate files and emitted JSON leak zero credentials.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

root = Path(sys.argv[1]).resolve()
extra_args = sys.argv[2:]
sys.path.insert(0, str(root))

from tools.gpu_full_send import bundle as bundle_mod
from tools.gpu_full_send import orchestrator
from tools.gpu_full_send import provider_registry as registry

errors: list[str] = []
checks: list[dict[str, object]] = []


def record(name: str, ok: bool, detail: str) -> bool:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        errors.append(f"{name}: {detail}")
    return bool(ok)


# 1. AetherHub CLI availability in the isolated virtualenv.
expected_venv = Path(os.environ.get("WUBU_GPU_VENV", "/workspace/.venvs/wubu-gpu"))
venv_cli = expected_venv / "bin" / "aetherhub"
venv_cli_ok = venv_cli.is_file() and os.access(venv_cli, os.X_OK)
adapter = orchestrator.AetherHubAdapter(orchestrator.discover_aetherhub())
binary_ok = bool(adapter.available and adapter.binary)
version = adapter.version() if binary_ok else None
explicit_venv = "WUBU_GPU_VENV" in os.environ or "AETHERHUB_BIN" in os.environ
cli_detail = (
    f"venv_cli={venv_cli} executable={venv_cli_ok} "
    f"binary={adapter.binary} version={version}"
)
if (venv_cli_ok and binary_ok) or (binary_ok and version and not explicit_venv):
    cli_ok = record("aetherhub_cli", bool(binary_ok and version), cli_detail)
    aether_scope = "live"
elif explicit_venv or expected_venv.is_dir() or venv_cli.exists():
    # An isolated venv was configured or exists but is broken: fail loudly.
    cli_ok = record("aetherhub_cli", False, cli_detail)
    aether_scope = "live"
else:
    # CPU-only host without the external AetherHub install: report honestly
    # and keep the hermetic self-check green (same scope as Gate T).
    cli_ok = False
    aether_scope = "hermetic"
    checks.append(
        {
            "name": "aetherhub_cli",
            "ok": False,
            "required": False,
            "detail": f"{cli_detail} (hermetic: external CLI not installed on this host)",
        }
    )

# 2. Target free-GPU pool manifest.
expected_pools = (
    ("modelscope_amd", ("modelscope", "amd"), 192.0, "rocm"),
    ("radeon_cloud", ("radeon",), 48.0, "rocm"),
    ("kaggle_dual_t4", ("kaggle", "t4"), 30.0, "cuda"),
    ("modelscope_nvidia_a10", ("modelscope", "a10"), 24.0, "cuda"),
    ("colab_t4", ("colab", "t4"), 15.0, "cuda"),
)
providers = list(registry.default_providers())
manifest_problems = list(registry.validate_registry(providers))
if len(providers) != len(expected_pools):
    manifest_problems.append(
        f"expected {len(expected_pools)} pools, found {len(providers)}"
    )
by_key = {provider.key: provider for provider in providers}
pools_payload: list[dict[str, object]] = []
for key, name_tokens, vram_gb, vendor in expected_pools:
    provider = by_key.get(key)
    if provider is None:
        manifest_problems.append(f"missing pool {key}")
        continue
    display = (provider.display_name or "").lower()
    if abs(float(provider.vram_gb) - vram_gb) > 1e-6:
        manifest_problems.append(
            f"{key}: vram_gb={provider.vram_gb} expected {vram_gb}"
        )
    if provider.vendor != vendor:
        manifest_problems.append(f"{key}: vendor={provider.vendor} expected {vendor}")
    if not all(token in display for token in name_tokens):
        manifest_problems.append(
            f"{key}: display_name={provider.display_name!r} lacks {name_tokens}"
        )
    pools_payload.append(
        {
            "key": provider.key,
            "display_name": provider.display_name,
            "aetherhub_provider": provider.aetherhub_provider,
            "vendor": provider.vendor,
            "vram_gb": provider.vram_gb,
            "priority": provider.priority,
        }
    )
manifest_ok = record(
    "pool_manifest",
    not manifest_problems,
    "five target pools verified" if not manifest_problems else "; ".join(manifest_problems),
)

# 3. Validation-stamp gating: an unvalidated live launch must be refused.
state_dir_env = os.environ.get("WUBU_GPU_FULL_SEND_STATE")
state_dir = (
    Path(state_dir_env).resolve()
    if state_dir_env
    else orchestrator.default_state_dir(root)
)
validation = orchestrator.validation_status(root, state_dir)
with tempfile.TemporaryDirectory(prefix="wubu_gpu_dryrun_") as tmp_state:
    gate_code, gate_report = orchestrator.launch_plan(
        root, Path(tmp_state), live=True, force_unvalidated=False
    )
gating_refused = gate_code == 2 and "preflight gate refused" in str(
    gate_report.get("error", "")
)
gating_ok = record(
    "validation_stamp_gating",
    gating_refused,
    (
        f"unvalidated live launch refused (rc={gate_code})"
        if gating_refused
        else f"expected refusal rc=2, got rc={gate_code} error={gate_report.get('error')!r}"
    ),
)

# 4. Zero secret leakage in bundle candidates and emitted status.
candidate_paths = bundle_mod._iter_files(
    root, bundle_mod.DEFAULT_INCLUDE, bundle_mod.FORBIDDEN_GLOBS
)
leaks: list[str] = []
for path in candidate_paths:
    rel = path.relative_to(root).as_posix()
    try:
        bundle_mod._scan_for_secrets(rel, path)
    except bundle_mod.BundleSecretsError as exc:
        leaks.append(str(exc))
secret_env_names = (
    "MODELSCOPE_API_TOKEN",
    "MODELSCOPE_ACCESS_TOKEN",
    "KAGGLE_KEY",
    "KAGGLE_USERNAME",
    "COLAB_CREDENTIALS",
    "AETHERHUB_TOKEN",
)
enabled_secret_values = {
    name: os.environ.get(name, "").strip()
    for name in secret_env_names
    if os.environ.get(name, "").strip()
}
secret_scan_ok = record(
    "secret_leak_scan",
    not leaks,
    f"{len(candidate_paths)} bundle candidates scanned, {len(leaks)} leaks",
)

launch_script = root / "scripts" / "wubu_launch_preflight.sh"
binary_path = root / "wubu_fast"
checkpoint_candidates = [
    root / "checkpoints" / "wubu.wubu",
    root.parent / "WuBuPreTrain" / "checkpoints" / "wubu.wubu",
]
checkpoint_path = next((p for p in checkpoint_candidates if p.is_file()), None)
launch_readiness = {
    "ok": bool(
        launch_script.is_file()
        and os.access(launch_script, os.X_OK)
        and binary_path.is_file()
        and os.access(binary_path, os.X_OK)
    ),
    "launch_preflight_script": str(launch_script),
    "launch_preflight_script_ok": launch_script.is_file()
    and os.access(launch_script, os.X_OK),
    "wubu_fast_binary": str(binary_path),
    "wubu_fast_binary_ok": binary_path.is_file()
    and os.access(binary_path, os.X_OK),
    "checkpoint": str(checkpoint_path) if checkpoint_path else None,
    "checkpoint_found": checkpoint_path is not None,
    "hint": "run ./scripts/wubu_launch_preflight.sh before launch --live",
}

payload = {
    "schema": "wubu.gpu_full_send.dry_run",
    "mode": "dry-run",
    "ok": not errors,
    "repo_root": str(root),
    "state_dir": str(state_dir),
    "extra_args": extra_args,
    "launch_readiness": launch_readiness,
    "aetherhub": {
        "ok": cli_ok,
        "scope": aether_scope,
        "required": aether_scope != "hermetic",
        "venv_dir": str(expected_venv),
        "venv_cli": str(venv_cli),
        "venv_cli_ok": venv_cli_ok,
        "binary": str(adapter.binary) if adapter.binary else None,
        "version": version,
    },
    "manifest": {
        "ok": manifest_ok,
        "pools": pools_payload,
    },
    "validation": {
        "ok": gating_ok,
        "validated": bool(validation.get("validated")),
        "gating_enforced": gating_ok,
        "stamp_path": str(orchestrator.validation_stamp_path(state_dir)),
        "reason": validation.get("reason", "validated"),
    },
    "secret_scan": {
        "ok": secret_scan_ok,
        "files_scanned": len(candidate_paths),
        "leaks": leaks,
    },
    "checks": checks,
    "errors": errors,
}
payload_text = json.dumps(payload, indent=2, sort_keys=True)
output_leaks = [
    name for name, value in enabled_secret_values.items() if value in payload_text
]
if output_leaks:
    payload["ok"] = False
    payload["secret_scan"]["ok"] = False
    payload["secret_scan"]["output_env_leaks"] = output_leaks
    payload["errors"].append(
        "output_env_leaks: credential env values appeared in dry-run status"
    )
    payload_text = json.dumps(payload, indent=2, sort_keys=True)
else:
    payload["secret_scan"]["output_env_leaks"] = []

print(payload_text)
sys.exit(0 if payload["ok"] else 1)
PYEOF
fi

exec "${PYTHON:-python3}" -m tools.gpu_full_send.orchestrator "$@"
