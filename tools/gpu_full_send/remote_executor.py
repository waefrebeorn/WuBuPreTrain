"""Real remote executor for the WuBu GPU full-send orchestrator.

AetherHub 0.2.8 reaches its free-GPU providers through a single notebook
gateway protocol (``gateway.Notebook`` in the installed package):

  * upload/fetch: Jupyter contents ``PUT/GET api/contents/<path>``
  * run commands: ``POST api/terminals`` + ``terminals/websocket/<name>``
    wrapping the command in a ``WORKBENCH_JSON=...`` status line.

This executor mirrors that protocol with the standard library and drives the
whole launch lifecycle::

    allocate -> upload bundle + resume checkpoint -> extract -> start
    bootstrap -> poll bootstrap_result.json -> fetch checkpoint + sitrep ->
    publish through the checkpoint bridge -> always release the session.

Only the providers whose AetherHub integration exposes that gateway are
supported (ModelScope AMD, ModelScope NVIDIA, Radeon Cloud).  Anything else
fails closed with :class:`ExecutorUnavailable` so ``launch --live`` never
reports ``launched`` without a real remote run.  Candidate allocation and
release are delegated to ``aetherhub_session.py`` executed with the AetherHub
virtualenv's Python, which calls AetherHub's real provider adapters.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_full_send import checkpoint_bridge as bridge_mod
    from tools.gpu_full_send import provider_registry as registry
else:
    from . import checkpoint_bridge as bridge_mod
    from . import provider_registry as registry

EXECUTOR_SCHEMA = "wubu.gpu_full_send.executor_result"

SUPPORTED_PROVIDERS = frozenset(
    {"modelscope_amd", "modelscope_nvidia_a10", "radeon_cloud"}
)

DEFAULT_POLL_INTERVAL_SEC = 15.0
DEFAULT_RUN_TIMEOUT_SEC = 4.0 * 3600.0
DEFAULT_STEP_TIMEOUT_SEC = 120.0
DEFAULT_ALLOCATE_TIMEOUT_SEC = 900.0

BUNDLE_REMOTE_NAME = "run/wubu_src_bundle.tar.gz"
RESUME_REMOTE_NAME = "checkpoints/resume.wubu"
BOOTSTRAP_RESULT_REMOTE_NAME = "run/bootstrap_result.json"
SITREP_REMOTE_NAME = "checkpoints/sitrep.json"


class ExecutorError(RuntimeError):
    """Base error for remote execution failures."""


class ExecutorUnavailable(ExecutorError):
    """No working executor exists for the requested provider."""


class AllocationError(ExecutorError):
    """Could not allocate a free GPU session."""


class UploadError(ExecutorError):
    """Could not upload the bundle or resume checkpoint."""


class RemoteRunError(ExecutorError):
    """The remote bootstrap failed or returned an error."""


class PollTimeout(ExecutorError):
    """The remote bootstrap did not publish a result before the deadline."""


class FetchError(ExecutorError):
    """The remote checkpoint or sitrep could not be fetched."""


class ReleaseError(ExecutorError):
    """The remote session could not be released."""


class GatewayHTTPError(ExecutorError):
    """The notebook gateway returned a non-2xx response."""

    def __init__(self, status: int, url: str, detail: str = "") -> None:
        super().__init__(f"GET/PUT {url} -> HTTP {status}: {detail[:200]}")
        self.status = status
        self.url = url
        self.detail = detail


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _quote_path(path: str) -> str:
    return urlparse.quote(path.strip("/"), safe="/")


class RemoteSession:
    """One allocated notebook-gateway session (cookies are never serialized)."""

    def __init__(
        self,
        *,
        provider_key: str,
        api: str,
        relative: str,
        remote: str,
        cookies: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        instance: str = "",
        accelerator: str = "",
        allocated_at: str | None = None,
    ) -> None:
        self.provider_key = str(provider_key)
        self.api = str(api).rstrip("/") + "/"
        self.relative = str(relative).strip("/")
        self.remote = str(remote).rstrip("/")
        self.cookies = dict(cookies or {})
        self.headers = dict(headers or {})
        self.instance = str(instance or "")
        self.accelerator = str(accelerator or "")
        self.allocated_at = allocated_at or utc_now()

    def public_dict(self) -> dict[str, Any]:
        parsed = urlparse.urlsplit(self.api)
        return {
            "provider_key": self.provider_key,
            "gateway_host": parsed.netloc,
            "gateway_scheme": parsed.scheme,
            "relative": self.relative,
            "remote": self.remote,
            "instance": self.instance,
            "accelerator": self.accelerator,
            "allocated_at": self.allocated_at,
            "has_cookies": bool(self.cookies),
        }


class NotebookGateway:
    """Stdlib client for AetherHub's notebook contents + terminals gateway."""

    def __init__(
        self,
        session: RemoteSession,
        *,
        timeout: float = 60.0,
        opener: urlrequest.OpenerDirector | None = None,
    ) -> None:
        self.session = session
        self.api = session.api.rstrip("/") + "/"
        self.relative = session.relative.strip("/")
        self.remote = session.remote.rstrip("/")
        self.timeout = float(timeout)
        self._opener = opener or urlrequest.build_opener(
            urlrequest.ProxyHandler({})
        )
        self._base_headers: dict[str, str] = dict(session.headers)
        if session.cookies:
            cookie_header = "; ".join(
                f"{name}={value}" for name, value in session.cookies.items()
            )
            self._base_headers.setdefault("Cookie", cookie_header)
            xsrf = session.cookies.get("_xsrf")
            if xsrf:
                self._base_headers.setdefault("X-XSRFToken", xsrf)

    def _origin(self) -> str:
        parsed = urlparse.urlsplit(self.api)
        return f"{parsed.scheme}://{parsed.netloc}"

    def request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = self.api + path.lstrip("/")
        headers = dict(self._base_headers)
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        req = urlrequest.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as response:
                raw = response.read()
        except urlerror.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise GatewayHTTPError(exc.code, url, detail) from None
        except urlerror.URLError as exc:
            raise ExecutorError(f"notebook gateway unreachable: {exc.reason}") from None
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise ExecutorError(f"notebook gateway returned non-JSON: {exc}") from None
        return payload if isinstance(payload, dict) else {"value": payload}

    def exists(self, name: str) -> bool:
        target = f"{self.relative}/{name.strip('/')}"
        try:
            self.request("GET", f"api/contents/{_quote_path(target)}?content=0")
        except GatewayHTTPError as exc:
            if exc.status == 404:
                return False
            raise
        return True

    def ensure_dirs(self, suffix: str = "run") -> None:
        path = ""
        parts = (self.relative + ("/" + suffix.strip("/") if suffix else "")).strip("/").split("/")
        for part in parts:
            path += ("/" if path else "") + part
            try:
                self.request("GET", f"api/contents/{_quote_path(path)}?content=0")
            except GatewayHTTPError as exc:
                if exc.status == 404:
                    self.request("PUT", f"api/contents/{_quote_path(path)}", body={"type": "directory"})
                else:
                    raise

    def put(
        self,
        name: str,
        content: str | bytes,
        *,
        binary: bool = False,
        missing_only: bool = False,
    ) -> bool:
        target = f"{self.relative}/{name.strip('/')}"
        if missing_only and self.exists(name):
            return False
        if binary:
            raw = content if isinstance(content, bytes) else str(content).encode("utf-8")
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(raw).decode("ascii"),
            }
        else:
            text = content if isinstance(content, str) else bytes(content).decode("utf-8")
            payload = {"type": "file", "format": "text", "content": text}
        self.request(
            "PUT",
            f"api/contents/{_quote_path(target)}",
            body=payload,
            timeout=max(self.timeout, 100.0),
        )
        return True

    def read_bytes(self, name: str) -> bytes:
        target = f"{self.relative}/{name.strip('/')}"
        try:
            data = self.request("GET", f"api/contents/{_quote_path(target)}?content=1")
        except GatewayHTTPError as exc:
            if exc.status == 404:
                raise FileNotFoundError(target) from None
            raise
        content = data.get("content", "")
        if data.get("format") == "base64":
            return base64.b64decode(content)
        if isinstance(content, list):
            content = "".join(str(item) for item in content)
        return str(content).encode("utf-8")

    def read_json(self, name: str) -> dict[str, Any]:
        raw = self.read_bytes(name)
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise FetchError(f"{name} is not valid JSON: {exc}") from None
        if not isinstance(value, dict):
            raise FetchError(f"{name} did not contain a JSON object")
        return value

    def delete(self, name: str) -> None:
        target = f"{self.relative}/{name.strip('/')}"
        try:
            self.request("DELETE", f"api/contents/{_quote_path(target)}")
        except GatewayHTTPError:
            pass

    def run_script(self, code: str, *, timeout: float | None = None) -> dict[str, Any]:
        """Run a Python snippet on the remote node via a Jupyter terminal."""

        self.ensure_dirs()
        identity = "wubu-" + os.urandom(16).hex() + ".py"
        source = "import json,traceback\ntry:\n"
        source += "\n".join(" " + line for line in code.splitlines())
        source += (
            "\n print('WORKBENCH_JSON='+json.dumps(result,ensure_ascii=True),flush=True)\n"
            "except Exception as e:\n"
            " print('WORKBENCH_JSON='+json.dumps({'error':type(e).__name__,'detail':str(e)[:400]}),flush=True)\n"
        )
        self.put(f"run/{identity}", source)
        terminal: str | None = None
        connection: _WebSocket | None = None
        marker = "__WUBU_END_" + os.urandom(8).hex() + "__"
        try:
            created = self.request("POST", "api/terminals", body={})
            terminal = str(created.get("name") or "")
            if not terminal:
                raise ExecutorError("notebook gateway did not return a terminal name")
            ws_url = (
                self.api.replace("https://", "wss://", 1)
                .replace("http://", "ws://", 1)
                + "terminals/websocket/"
                + terminal
            )
            ws_headers = {
                "Origin": self._origin(),
                "User-Agent": self._base_headers.get("User-Agent", "Mozilla/5.0"),
            }
            if "Cookie" in self._base_headers:
                ws_headers["Cookie"] = self._base_headers["Cookie"]
            connection = _WebSocket(ws_url, headers=ws_headers, timeout=15.0)
            connection.send_text(json.dumps(["stdin", "stty -echo\n"]))
            command = (
                "python3 "
                + shlex.quote(self.remote + "/run/" + identity)
                + f"; wb_exit=$?; printf '\\n{marker}:%s\\n' \"$wb_exit\"\n"
            )
            connection.send_text(json.dumps(["stdin", command]))
            output = ""
            deadline = time.monotonic() + float(timeout or self.timeout)
            while time.monotonic() < deadline:
                try:
                    packet = json.loads(connection.recv_text(deadline))
                except TimeoutError:
                    break
                if isinstance(packet, list) and len(packet) >= 2 and packet[0] == "stdout":
                    output += str(packet[1])
                match = re.search(re.escape(marker) + r":(\d+)", output)
                if match:
                    exit_code = int(match.group(1))
                    if exit_code != 0:
                        raise RemoteRunError(
                            f"remote command exited with status {exit_code}: "
                            + output[-400:].strip()
                        )
                    records = re.findall(r"WORKBENCH_JSON=(\{[^\r\n]*\})", output)
                    if not records:
                        raise RemoteRunError("remote step did not return a status record")
                    result = json.loads(records[-1])
                    if result.get("error"):
                        raise RemoteRunError(
                            "remote step failed: "
                            + str(result.get("error"))
                            + " "
                            + str(result.get("detail", ""))
                        )
                    return result
            raise RemoteRunError("remote step timed out; the terminal may still be running")
        finally:
            if connection is not None:
                connection.close()
            if terminal:
                try:
                    self.request("DELETE", f"api/terminals/{urlparse.quote(terminal)}")
                except Exception:
                    pass
            self.delete(f"run/{identity}")


class _WebSocket:
    """Minimal RFC 6455 text-frame client (stdlib only)."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        parsed = urlparse.urlsplit(url)
        if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
            raise ExecutorError(f"invalid websocket URL: {url!r}")
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        sock = socket.create_connection((host, port), timeout=timeout)
        if parsed.scheme == "wss":
            context = ssl.create_default_context()
            sock = context.wrap_socket(sock, server_hostname=host)
        self.sock = sock
        self._buffer = bytearray()
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        for name, value in (headers or {}).items():
            lines.append(f"{name}: {value}")
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8"))
        raw = b""
        while b"\r\n\r\n" not in raw:
            chunk = sock.recv(4096)
            if not chunk:
                raise ExecutorError("websocket handshake closed by peer")
            raw += chunk
        head, _, rest = raw.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0]
        if b" 101 " not in status_line:
            raise ExecutorError(
                "websocket upgrade failed: "
                + status_line.decode("utf-8", errors="replace")[:120]
            )
        self._buffer.extend(rest)

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        header = bytearray([0x80 | (opcode & 0x0F)])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(text.encode("utf-8"), opcode=0x1)

    def _read_exact(self, length: int, deadline: float) -> bytes:
        while len(self._buffer) < length:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("websocket read timed out")
            self.sock.settimeout(min(remaining, 1.0))
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                raise ExecutorError("websocket closed by peer")
            self._buffer.extend(chunk)
        data = bytes(self._buffer[:length])
        del self._buffer[:length]
        return data

    def recv_text(self, deadline: float) -> str:
        chunks: list[bytes] = []
        while True:
            first, second = self._read_exact(2, deadline)
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            length = second & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2, deadline))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8, deadline))[0]
            mask = self._read_exact(4, deadline) if masked else None
            payload = self._read_exact(length, deadline) if length else b""
            if mask is not None:
                payload = bytes(
                    byte ^ mask[index % 4] for index, byte in enumerate(payload)
                )
            if opcode == 0x9:
                self._send_frame(payload, opcode=0xA)
                continue
            if opcode == 0x8:
                raise ExecutorError("websocket closed by peer")
            if opcode == 0xA:
                continue
            chunks.append(payload)
            if fin:
                return b"".join(chunks).decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self._send_frame(b"", opcode=0x8)
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


class AetherHubNotebookAllocator:
    """Allocate/release a free AetherHub session through its real provider adapters."""

    def __init__(
        self,
        root: Path,
        *,
        helper: Path | None = None,
        venv_python: Path | None = None,
        timeout: float = DEFAULT_ALLOCATE_TIMEOUT_SEC,
    ) -> None:
        self.root = Path(root).resolve()
        self.helper = helper or (self.root / "tools" / "gpu_full_send" / "aetherhub_session.py")
        self.venv_python = venv_python or _discover_venv_python()
        self.timeout = float(timeout)

    def available(self) -> tuple[bool, str]:
        if not self.helper.is_file():
            return False, f"AetherHub session helper missing: {self.helper}"
        if self.venv_python is None or not self.venv_python.is_file():
            return False, "AetherHub virtualenv python not found"
        return True, "ready"

    def allocate(self, provider_key: str, *, run_id: str = "") -> RemoteSession:
        ok, reason = self.available()
        if not ok:
            raise ExecutorUnavailable(reason)
        with tempfile.TemporaryDirectory(prefix="wubu_aether_session_") as tmp:
            out_path = Path(tmp) / "session.json"
            env = os.environ.copy()
            env.pop("AETHERHUB_ADMIN_TOKEN", None)
            result = subprocess.run(
                [
                    str(self.venv_python),
                    str(self.helper),
                    "allocate",
                    "--provider",
                    provider_key,
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise AllocationError(
                    f"AetherHub could not allocate {provider_key}: {detail[-400:]}"
                )
            if not out_path.is_file():
                raise AllocationError("AetherHub session helper produced no descriptor")
            try:
                data = json.loads(out_path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise AllocationError(f"invalid session descriptor: {exc}") from None
        required = ("provider_key", "api", "relative", "remote")
        missing = [key for key in required if not data.get(key)]
        if missing:
            raise AllocationError(f"session descriptor missing {missing}")
        return RemoteSession(
            provider_key=str(data["provider_key"]),
            api=str(data["api"]),
            relative=str(data["relative"]),
            remote=str(data["remote"]),
            cookies={str(k): str(v) for k, v in (data.get("cookies") or {}).items()},
            headers={str(k): str(v) for k, v in (data.get("headers") or {}).items()},
            instance=str(data.get("instance") or ""),
            accelerator=str(data.get("accelerator") or ""),
        )

    def release(self, session: RemoteSession, *, run_id: str = "") -> dict[str, Any]:
        ok, reason = self.available()
        if not ok:
            return {"ok": False, "error": reason}
        env = os.environ.copy()
        env.pop("AETHERHUB_ADMIN_TOKEN", None)
        args = [
            str(self.venv_python),
            str(self.helper),
            "release",
            "--provider",
            session.provider_key,
            "--instance",
            session.instance,
            "--accelerator",
            session.accelerator,
        ]
        try:
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "release timed out"}
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            return {"ok": False, "error": detail[-400:]}
        payload: dict[str, Any] = {"ok": True}
        text = (result.stdout or "").strip()
        if text:
            try:
                parsed = json.loads(text.splitlines()[-1])
                if isinstance(parsed, dict):
                    payload.update(parsed)
            except ValueError:
                payload["detail"] = text[-400:]
        return payload


def _discover_venv_python() -> Path | None:
    env_venv = os.environ.get("WUBU_GPU_VENV")
    candidates: list[Path] = []
    if env_venv:
        candidates.append(Path(env_venv) / "bin" / "python")
    candidates.append(Path("/workspace/.venvs/wubu-gpu/bin/python"))
    aetherhub_bin = os.environ.get("AETHERHUB_BIN")
    if aetherhub_bin:
        candidates.append(Path(aetherhub_bin).resolve().parent / "python")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


class RemoteExecutor:
    """Drives allocate -> upload -> run -> poll -> fetch -> release."""

    def __init__(
        self,
        root: Path,
        state_dir: Path,
        *,
        allocator: Any | None = None,
        bridge: bridge_mod.CheckpointBridge | None = None,
        poll_interval_sec: float | None = None,
        run_timeout_sec: float | None = None,
        step_timeout_sec: float | None = None,
        gateway_timeout_sec: float = 60.0,
    ) -> None:
        self.root = Path(root)
        self.state_dir = Path(state_dir)
        self.bridge = bridge or bridge_mod.CheckpointBridge(self.state_dir)
        self.allocator = allocator or AetherHubNotebookAllocator(self.root)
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
        self.gateway_timeout_sec = float(gateway_timeout_sec)

    def available(self, provider_key: str) -> tuple[bool, str]:
        if provider_key not in SUPPORTED_PROVIDERS:
            return (
                False,
                f"no AetherHub notebook-gateway executor for provider {provider_key!r} "
                f"(supported: {', '.join(sorted(SUPPORTED_PROVIDERS))})",
            )
        allocator_available = getattr(self.allocator, "available", None)
        if callable(allocator_available):
            result = allocator_available()
            if isinstance(result, tuple):
                return bool(result[0]), str(result[1])
            return bool(result), "ready" if result else "allocator unavailable"
        return True, "ready"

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

        count = {
            "allocations": 0,
            "uploads": 0,
            "bootstrap_runs": 0,
            "polls": 0,
            "fetches": 0,
            "releases": 0,
        }
        started = time.monotonic()

        try:
            session = self.allocator.allocate(provider_spec.key, run_id=run_id)
        except ExecutorError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize provider allocation failures
            raise AllocationError(
                f"could not allocate {provider_spec.key}: {type(exc).__name__}: {exc}"
            ) from exc
        count["allocations"] = 1
        gateway: NotebookGateway | None = None
        release_info: dict[str, Any]
        result_payload: dict[str, Any] | None = None
        error: BaseException | None = None
        bootstrap_started = False
        try:
            gateway = NotebookGateway(session, timeout=self.gateway_timeout_sec)
            gateway.ensure_dirs()
            gateway.ensure_dirs("checkpoints")

            bundle_path = Path(str(bundle_info["path"]))
            bundle_bytes = bundle_path.read_bytes()
            bundle_sha = sha256_bytes(bundle_bytes)
            expected_sha = str(bundle_info.get("sha256") or "")
            if expected_sha and bundle_sha != expected_sha:
                raise UploadError(
                    f"local bundle SHA-256 mismatch: expected {expected_sha}, got {bundle_sha}"
                )
            gateway.put(BUNDLE_REMOTE_NAME, bundle_bytes, binary=True)
            count["uploads"] += 1

            resume_bytes = 0
            remote_resume = ""
            if resume_info:
                resume_path = Path(str(resume_info.get("checkpoint_path") or ""))
                if not resume_path.is_file():
                    raise UploadError(f"resume checkpoint missing: {resume_path}")
                resume_payload = resume_path.read_bytes()
                resume_sha = sha256_bytes(resume_payload)
                expected_resume = str(resume_info.get("checkpoint_sha256") or "")
                if expected_resume and resume_sha != expected_resume:
                    raise UploadError(
                        f"resume checkpoint SHA-256 mismatch: expected {expected_resume}, got {resume_sha}"
                    )
                gateway.put(RESUME_REMOTE_NAME, resume_payload, binary=True)
                resume_bytes = len(resume_payload)
                remote_resume = f"{session.remote}/{RESUME_REMOTE_NAME}"
                count["uploads"] += 1

            extract_code = (
                "import pathlib,tarfile\n"
                f"root=pathlib.Path({session.remote!r})\n"
                "for name in ('src','run','checkpoints'):\n"
                " (root/name).mkdir(parents=True,exist_ok=True)\n"
                "with tarfile.open(str(root/'run'/'wubu_src_bundle.tar.gz'),'r:gz') as tf:\n"
                " tf.extractall(root/'src')\n"
                "result={'extracted':True,'files':sum(1 for _ in (root/'src').rglob('*'))}\n"
            )
            extraction = gateway.run_script(extract_code, timeout=self.step_timeout_sec)

            save_path = f"{session.remote}/checkpoints/wubu_remote.wubu"
            start_code = _bootstrap_start_code(
                remote=session.remote,
                argv=list(bootstrap_argv),
                save_path=save_path,
                resume_path=remote_resume,
            )
            gateway.delete(BOOTSTRAP_RESULT_REMOTE_NAME)
            started_result = gateway.run_script(start_code, timeout=self.step_timeout_sec)
            bootstrap_started = bool(started_result.get("started"))
            if not bootstrap_started:
                raise RemoteRunError("bootstrap did not start")
            count["bootstrap_runs"] += 1

            deadline = time.monotonic() + self.run_timeout_sec
            poll_result: dict[str, Any] | None = None
            while True:
                count["polls"] += 1
                try:
                    poll_result = gateway.read_json(BOOTSTRAP_RESULT_REMOTE_NAME)
                    break
                except FileNotFoundError:
                    if time.monotonic() >= deadline:
                        raise PollTimeout(
                            f"bootstrap produced no result within {self.run_timeout_sec:g}s"
                        ) from None
                    time.sleep(max(0.0, min(self.poll_interval_sec, deadline - time.monotonic())))

            returncode = int(poll_result.get("returncode", 1))
            if returncode != 0:
                raise RemoteRunError(
                    f"bootstrap exited with returncode {returncode} "
                    f"(attempts={poll_result.get('attempts')})"
                )

            checkpoint_name = "checkpoints/" + Path(
                str(poll_result.get("checkpoint") or save_path)
            ).name
            try:
                checkpoint_bytes = gateway.read_bytes(checkpoint_name)
            except FileNotFoundError:
                raise FetchError(f"remote checkpoint missing: {checkpoint_name}") from None
            count["fetches"] += 1
            expected_size = poll_result.get("checkpoint_bytes")
            if isinstance(expected_size, int) and expected_size != len(checkpoint_bytes):
                raise FetchError(
                    f"checkpoint size mismatch: remote said {expected_size}, fetched {len(checkpoint_bytes)}"
                )
            expected_remote_sha = str(poll_result.get("checkpoint_sha256") or "")
            if expected_remote_sha and sha256_bytes(checkpoint_bytes) != expected_remote_sha:
                raise FetchError(
                    "checkpoint SHA-256 mismatch: remote said "
                    f"{expected_remote_sha}, fetched {sha256_bytes(checkpoint_bytes)}"
                )

            sitrep_bytes: bytes | None = None
            if gateway.exists(SITREP_REMOTE_NAME):
                try:
                    sitrep_bytes = gateway.read_bytes(SITREP_REMOTE_NAME)
                except FileNotFoundError:
                    sitrep_bytes = None
            sitrep_data: dict[str, Any] = {}
            if sitrep_bytes:
                try:
                    parsed = json.loads(sitrep_bytes.decode("utf-8"))
                    if isinstance(parsed, dict):
                        sitrep_data = parsed
                except (UnicodeDecodeError, ValueError):
                    sitrep_data = {}

            step = int(
                sitrep_data.get("step")
                or poll_result.get("step")
                or int((resume_info or {}).get("step") or 0) + int(steps)
            )
            tokens_seen = int(sitrep_data.get("tokens_seen") or poll_result.get("tokens_seen") or 0)

            with tempfile.TemporaryDirectory(prefix="wubu_remote_fetch_") as fetch_tmp:
                local_checkpoint = Path(fetch_tmp) / "wubu_remote.wubu"
                local_checkpoint.write_bytes(checkpoint_bytes)
                local_sitrep: Path | None = None
                if sitrep_bytes:
                    local_sitrep = Path(fetch_tmp) / "sitrep.json"
                    local_sitrep.write_bytes(sitrep_bytes)
                handoff = self.bridge.publish_checkpoint(
                    local_checkpoint,
                    run_id=run_id,
                    step=step,
                    sitrep_path=local_sitrep,
                    provider=provider_spec.key,
                    bundle_sha256=expected_sha or bundle_sha,
                    tokens_seen=tokens_seen,
                )

            result_payload = {
                "schema": EXECUTOR_SCHEMA,
                "ok": True,
                "run_id": run_id,
                "provider": provider_spec.key,
                "session": session.public_dict(),
                "bootstrap": {
                    "result": poll_result,
                    "extraction": extraction,
                    "start": started_result,
                },
                "uploads": {
                    "bundle_bytes": len(bundle_bytes),
                    "bundle_sha256": bundle_sha,
                    "resume_bytes": resume_bytes,
                },
                "downloads": {
                    "checkpoint_bytes": len(checkpoint_bytes),
                    "checkpoint_sha256": sha256_bytes(checkpoint_bytes),
                    "sitrep_bytes": len(sitrep_bytes) if sitrep_bytes else 0,
                },
                "step": step,
                "tokens_seen": tokens_seen,
                "handoff": handoff,
                "counts": dict(count),
                "latency_sec": round(time.monotonic() - started, 3),
            }
        except BaseException as exc:  # noqa: BLE001 - always release, then re-raise
            error = exc
            if gateway is not None and bootstrap_started:
                _best_effort_kill(gateway, session)
        finally:
            try:
                release_info = self.allocator.release(session, run_id=run_id)
            except Exception as exc:  # pragma: no cover - defensive
                release_info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            count["releases"] += 1
            if not release_info.get("ok"):
                if error is None:
                    error = ReleaseError(
                        f"failed to release {session.provider_key} session: "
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
        result_payload["counts"]["releases"] = count["releases"]
        result_payload["latency_sec"] = round(time.monotonic() - started, 3)
        return result_payload


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _strip_flag(argv: Sequence[str], flag: str) -> list[str]:
    """Return ``argv`` without ``flag VALUE`` / ``flag=VALUE`` entries."""

    out: list[str] = []
    index = 0
    while index < len(argv):
        item = str(argv[index])
        if item == flag:
            index += 2
            continue
        if item.startswith(flag + "="):
            index += 1
            continue
        out.append(item)
        index += 1
    return out


def _bootstrap_start_code(
    *, remote: str, argv: Sequence[str], save_path: str, resume_path: str
) -> str:
    full_argv = _strip_flag(list(argv), "--resume")
    full_argv = _strip_flag(full_argv, "--save")
    if resume_path:
        full_argv.extend(["--resume", resume_path])
    full_argv.extend(["--save", save_path])
    return (
        "import json,os,pathlib,subprocess,sys\n"
        f"root=pathlib.Path({remote!r})\n"
        "log_dir=root/'run'\n"
        "log_dir.mkdir(parents=True,exist_ok=True)\n"
        "for stale in (log_dir/'bootstrap_result.json',log_dir/'sitrep.json',"
        f"pathlib.Path({save_path!r})):\n"
        " if stale.is_file():\n"
        "  stale.unlink()\n"
        f"argv={full_argv!r}\n"
        "log=(log_dir/'bootstrap.log').open('wb')\n"
        "env=os.environ.copy()\n"
        "env['WUBU_LOG_DIR']=str(log_dir)\n"
        "p=subprocess.Popen(argv,cwd=str(root/'src'),stdout=log,stderr=log,"
        "stdin=subprocess.DEVNULL,start_new_session=True,env=env)\n"
        "(log_dir/'bootstrap.pid').write_text(str(p.pid))\n"
        "result={'started':True,'pid':p.pid,'argv':argv}\n"
    )


def _best_effort_kill(gateway: NotebookGateway, session: RemoteSession) -> None:
    code = (
        "import json,os,pathlib,signal\n"
        f"root=pathlib.Path({session.remote!r})\n"
        "pidfile=root/'run'/'bootstrap.pid'\n"
        "killed=False\n"
        "if pidfile.exists():\n"
        " try:\n"
        "  pid=int(pidfile.read_text().strip())\n"
        "  os.killpg(pid,signal.SIGTERM)\n"
        "  killed=True\n"
        " except Exception:\n"
        "  killed=False\n"
        "result={'killed':killed}\n"
    )
    try:
        gateway.run_script(code, timeout=min(gateway.timeout, 30.0))
    except Exception:
        pass
