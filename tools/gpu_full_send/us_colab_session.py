#!/usr/bin/env python3
"""Colab T4 runtime bridge for ``us_gpu_executor.py``.

Runs with the AetherHub virtualenv Python (it imports the installed
``compute.colab_runtime`` / ``compute.colab`` helpers and ``colab_cli``).

The OAuth token at ``~/.config/colab-cli/token.account1.json`` works here even
though the plain ``colab --auth adc`` path rejects that file: this helper loads
the token exactly the way AetherHub's own ``compute/colab.py`` does
(``resolve_colab_helpers`` -> ``credentials(account)``) and uses
``execute_script`` from ``compute/colab_runtime.py``.

Subcommands::

    allocate     --account token.account1.json --out session.json
    put-file     --session session.json --remote run/x --source /local/x
    get-file     --session session.json --remote run/y --out /local/y
    run-script   --session session.json --source /local/code.py --timeout 120
    release      --session session.json

Secrets (the runtime proxy token) live only in the 0600 session descriptor and
are never printed.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import sys
import uuid
from typing import Any, NoReturn

EXIT_OK = 0
EXIT_FAILURE = 2
EXIT_NOT_FOUND = 3

WORKBENCH_MARKER = re.compile(r"WORKBENCH_JSON=(\{[^\r\n]*\})")


def _fail(message: str, code: int = EXIT_FAILURE) -> NoReturn:
    print(json.dumps({"ok": False, "error": str(message)[:400]}), file=sys.stderr)
    raise SystemExit(code)


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=True))


def _read_session(path: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _fail(f"invalid session descriptor: {exc}")
    if not isinstance(data, dict):
        _fail("session descriptor is not a JSON object")
    return data


def _write_session(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _helpers():
    from compute import colab_runtime

    settings, credentials, execute_script, _is_owned = (
        colab_runtime.resolve_colab_helpers()
    )
    return settings, credentials, execute_script


def _account_session(account: str):
    settings, credentials, execute_script = _helpers()
    _creds, sess = credentials(account)
    return settings, sess, execute_script


def _client(sess):
    from colab_cli.client import Client, Prod

    return Client(Prod(), sess)


def _proxy_request(sess, session: dict[str, Any], method: str, path: str, **kwargs):
    url = session["proxy_url"].rstrip("/") + "/api/contents/content/" + path.lstrip("/")
    token = session["proxy_token"]
    params = dict(kwargs.pop("params", {}) or {})
    params["colab-runtime-proxy-token"] = token
    headers = dict(kwargs.pop("headers", {}) or {})
    headers["X-Colab-Runtime-Proxy-Token"] = token
    kwargs.setdefault("timeout", 60)
    return sess.request(method, url, params=params, headers=headers, **kwargs)


def _cmd_allocate(args: argparse.Namespace) -> int:
    from colab_cli.client import Accelerator, Variant

    settings, sess, _execute_script = _account_session(args.account)
    cli = _client(sess)
    assignment = cli.assign(uuid.uuid4(), variant=Variant.GPU, accelerator=Accelerator.T4)
    proxy = assignment.runtime_proxy_info
    payload = {
        "account": args.account,
        "endpoint": str(assignment.endpoint),
        "proxy_url": str(proxy.url),
        "proxy_token": str(proxy.token),
        "remote": "/content/wubu-full-send",
    }
    if args.out:
        _write_session(Path(args.out), payload)
    _emit({"ok": True, "account": args.account, "endpoint": payload["endpoint"]})
    return EXIT_OK


def _cmd_put_file(args: argparse.Namespace) -> int:
    session = _read_session(args.session)
    _settings, sess, _execute_script = _account_session(session["account"])
    raw = Path(args.source).read_bytes()
    body = {
        "type": "file",
        "format": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
    }
    response = _proxy_request(sess, session, "PUT", args.remote, json=body)
    if response.status_code >= 400:
        _fail(f"colab contents PUT {args.remote} -> HTTP {response.status_code}")
    _emit({"ok": True, "bytes": len(raw), "remote": args.remote})
    return EXIT_OK


def _cmd_get_file(args: argparse.Namespace) -> int:
    session = _read_session(args.session)
    _settings, sess, _execute_script = _account_session(session["account"])
    response = _proxy_request(sess, session, "GET", args.remote)
    if response.status_code == 404:
        _fail(f"remote file not found: {args.remote} (HTTP 404)", EXIT_NOT_FOUND)
    if response.status_code >= 400:
        _fail(f"colab contents GET {args.remote} -> HTTP {response.status_code}")
    payload = response.json() if response.content else {}
    content = payload.get("content", "")
    if payload.get("format") == "base64":
        raw = base64.b64decode(content)
    elif isinstance(content, list):
        raw = "".join(str(item) for item in content).encode("utf-8")
    else:
        raw = str(content).encode("utf-8")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    _emit({"ok": True, "bytes": len(raw), "remote": args.remote})
    return EXIT_OK


def _cmd_run_script(args: argparse.Namespace) -> int:
    session = _read_session(args.session)
    _settings, sess, execute_script = _account_session(session["account"])
    source = Path(args.source).read_text(encoding="utf-8")
    output = execute_script(
        sess,
        session["proxy_url"],
        session["proxy_token"],
        source,
        timeout=int(args.timeout),
    )
    records = WORKBENCH_MARKER.findall(output or "")
    result: dict[str, Any] = {}
    if records:
        result = json.loads(records[-1])
        if result.get("error"):
            _fail(
                f"remote step failed: {result.get('error')} {result.get('detail', '')}"
            )
    _emit({"ok": True, "result": result, "output": (output or "")[-1000:]})
    return EXIT_OK


def _cmd_release(args: argparse.Namespace) -> int:
    session = _read_session(args.session)
    _settings, sess, _execute_script = _account_session(session["account"])
    cli = _client(sess)
    cli.unassign(session["endpoint"])
    _emit({"ok": True, "state": "unassigned", "endpoint": session["endpoint"]})
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wubu_us_colab_session")
    sub = parser.add_subparsers(dest="command", required=True)

    allocate = sub.add_parser("allocate", help="Allocate a Colab T4 runtime")
    allocate.add_argument("--account", default="token.account1.json")
    allocate.add_argument("--out", required=True)
    allocate.set_defaults(func=_cmd_allocate)

    put_file = sub.add_parser("put-file", help="Upload a file through the runtime proxy")
    put_file.add_argument("--session", required=True)
    put_file.add_argument("--remote", required=True)
    put_file.add_argument("--source", required=True)
    put_file.set_defaults(func=_cmd_put_file)

    get_file = sub.add_parser("get-file", help="Download a file through the runtime proxy")
    get_file.add_argument("--session", required=True)
    get_file.add_argument("--remote", required=True)
    get_file.add_argument("--out", required=True)
    get_file.set_defaults(func=_cmd_get_file)

    run_script = sub.add_parser("run-script", help="Execute Python in the Colab kernel")
    run_script.add_argument("--session", required=True)
    run_script.add_argument("--source", required=True)
    run_script.add_argument("--timeout", default="120")
    run_script.set_defaults(func=_cmd_run_script)

    release = sub.add_parser("release", help="Unassign the Colab runtime")
    release.add_argument("--session", required=True)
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
        _fail(f"{type(exc).__name__}: {exc}")

    return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
