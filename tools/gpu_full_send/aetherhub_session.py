#!/usr/bin/env python3
"""Allocate / release a free AetherHub GPU session for the WuBu executor.

This helper must be run with the AetherHub virtualenv's Python (it imports the
installed AetherHub 0.2.8 modules).  It calls the real provider adapters:

  * ``modelscope_amd`` / ``modelscope_nvidia_a10``:
    ``ModelScopeClient.notebooks()`` -> free running notebook -> notebook
    gateway (``api/contents`` + ``api/terminals``).  Never starts an instance.
  * ``radeon_cloud``: ``compute.radeon.radeon_notebook()``.

Allocation writes a 0600 JSON descriptor (gateway URL + cookies + remote
paths) to ``--out``; the orchestrator reads it into memory and deletes it.
Release stops the ModelScope notebook or destroys the Radeon instance through
the same AetherHub adapters.

Secrets are never printed; failure messages are redacted.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import NoReturn

SECRET_PATTERNS = (
    (re.compile(r"(?i)(token=)[^&\s]+"), r"\1[redacted]"),
    (re.compile(r"(?i)(authorization:\s*bearer\s+)[^\s]+"), r"\1[redacted]"),
    (re.compile(r"(?i)(cookie:\s*)[^\r\n]+"), r"\1[redacted]"),
)

MODELSCOPE_PROVIDERS = {
    "modelscope_amd": "modelscope-amd",
    "modelscope_nvidia_a10": "modelscope-nvidia",
}
MODELSCOPE_REMOTE = "/mnt/workspace/wubu-full-send"
RADEON_REMOTE = "/workspace/wubu-full-send"
REMOTE_RELATIVE = "wubu-full-send"


def _redact(text: str) -> str:
    value = str(text or "")
    for pattern, replacement in SECRET_PATTERNS:
        value = pattern.sub(replacement, value)
    return value[:400]


def _fail(message: str, code: int = 2) -> NoReturn:
    print(
        json.dumps({"ok": False, "error": _redact(message)}, ensure_ascii=True),
        file=sys.stderr,
    )
    raise SystemExit(code)


def _load_config() -> dict:
    import aetherhub_paths
    import bootstrap

    root = aetherhub_paths.default_data_root()
    return bootstrap.configuration(root)


def _emit(message) -> None:
    text = getattr(message, "message", message)
    print(_redact(str(text)), file=sys.stderr)


def _allocate_modelscope(provider_key: str) -> dict:
    import providers
    from modelscope_adapter import choose_notebook

    config = _load_config()
    core = providers.load_image_core(config)
    client = core.ModelScopeClient(config["image_root"])
    notebooks = client.notebooks()
    notebook = choose_notebook(notebooks, MODELSCOPE_PROVIDERS[provider_key])
    gateway = client.gateway(notebook)
    state = getattr(gateway, "state", {}) or {}
    api = str(state.get("api") or "")
    cookies = dict(state.get("cookies") or {})
    if not api or not cookies:
        _fail("ModelScope notebook gateway did not return an authenticated session")
    return {
        "schema": "wubu.gpu_full_send.session",
        "provider_key": provider_key,
        "api": api,
        "cookies": cookies,
        "relative": REMOTE_RELATIVE,
        "remote": MODELSCOPE_REMOTE,
        "instance": str(state.get("instance") or notebook.get("InstanceId") or ""),
        "accelerator": str(notebook.get("AcceleratorType") or ""),
        "headers": {"User-Agent": "Mozilla/5.0"},
        "created_at": _utc_now(),
    }


def _allocate_radeon(provider_key: str) -> dict:
    from compute import radeon as radeon_mod

    config = _load_config()
    gateway = radeon_mod.radeon_notebook(
        config,
        _emit,
        remote_name=REMOTE_RELATIVE,
        remote_dir=RADEON_REMOTE,
    )
    cookies = {cookie.name: cookie.value for cookie in gateway.http.cookies}
    if not gateway.api or not cookies:
        _fail("Radeon notebook gateway did not return an authenticated session")
    return {
        "schema": "wubu.gpu_full_send.session",
        "provider_key": provider_key,
        "api": gateway.api,
        "cookies": cookies,
        "relative": gateway.relative,
        "remote": gateway.remote,
        "instance": "",
        "accelerator": "AMD",
        "headers": {
            "User-Agent": gateway.http.headers.get("User-Agent", "Mozilla/5.0")
        },
        "created_at": _utc_now(),
    }


def _release_modelscope(instance: str, accelerator: str) -> dict:
    if not instance:
        return {"ok": True, "state": "already_stopped", "note": "no instance id"}
    import providers

    config = _load_config()
    core = providers.load_image_core(config)
    client = core.ModelScopeClient(config["image_root"])
    response = client.session.put(
        "https://modelscope.cn/api/v1/notebooks/stop",
        json={
            "InstanceId": instance,
            "AcceleratorType": accelerator or "AMD",
            "Channel": "dsw",
        },
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json() if response.content else {}
    if not payload.get("Success"):
        _fail("ModelScope did not accept the stop request", code=1)
    return {"ok": True, "state": "stopped", "instance": instance}


def _release_radeon() -> dict:
    from compute import radeon as radeon_mod

    config = _load_config()
    result = radeon_mod.destroy_radeon_notebook(config)
    return {"ok": True, "state": str(result.get("state") or "released"), **result}


def _utc_now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_descriptor(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _cmd_allocate(args: argparse.Namespace) -> int:
    if args.provider in MODELSCOPE_PROVIDERS:
        payload = _allocate_modelscope(args.provider)
    elif args.provider == "radeon_cloud":
        payload = _allocate_radeon(args.provider)
    else:
        _fail(
            f"no AetherHub notebook-gateway allocator for provider {args.provider!r}; "
            "supported: modelscope_amd, modelscope_nvidia_a10, radeon_cloud"
        )
    _write_descriptor(Path(args.out), payload)
    print(json.dumps({"ok": True, "provider": args.provider}, ensure_ascii=True))
    return 0


def _cmd_release(args: argparse.Namespace) -> int:
    if args.provider in MODELSCOPE_PROVIDERS:
        payload = _release_modelscope(args.instance, args.accelerator)
    elif args.provider == "radeon_cloud":
        payload = _release_radeon()
    else:
        _fail(f"no AetherHub release hook for provider {args.provider!r}")
    print(json.dumps(payload, ensure_ascii=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wubu_aetherhub_session")
    sub = parser.add_subparsers(dest="command", required=True)
    allocate = sub.add_parser("allocate", help="Allocate a free AetherHub session")
    allocate.add_argument("--provider", required=True)
    allocate.add_argument("--out", required=True)
    allocate.set_defaults(func=_cmd_allocate)
    release = sub.add_parser("release", help="Release an allocated AetherHub session")
    release.add_argument("--provider", required=True)
    release.add_argument("--instance", default="")
    release.add_argument("--accelerator", default="")
    release.set_defaults(func=_cmd_release)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - redacted, fail closed
        _fail(f"{type(exc).__name__}: {exc}", code=1)


if __name__ == "__main__":
    sys.exit(main())
