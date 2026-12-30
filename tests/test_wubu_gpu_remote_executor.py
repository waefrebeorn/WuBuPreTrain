"""Fake-AetherHub-server tests for the real GPU remote executor.

Starts a local HTTP + WebSocket server that implements the same notebook
gateway protocol AetherHub 0.2.8 uses (``api/contents`` + ``api/terminals``
websocket), then drives the full lifecycle:

    allocate -> upload bundle + resume checkpoint -> extract -> run bootstrap
    -> poll -> fetch checkpoint + sitrep -> publish through the checkpoint
    bridge -> release the session.

Also pins the fail-closed contract: a live launch without a working executor
must never report ``launched``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib.parse import parse_qs, unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_full_send import bundle as bundle_mod
from tools.gpu_full_send import checkpoint_bridge as bridge_mod
from tools.gpu_full_send import orchestrator
from tools.gpu_full_send import provider_registry as registry
from tools.gpu_full_send import remote_executor as executor_mod

VENV_AETHERHUB = Path("/workspace/.venvs/wubu-gpu/bin/aetherhub")

COOKIE_SENTINEL = "sentinel-session-cookie-value"
REMOTE_ROOT = "/mnt/workspace/wubu-full-send"
REMOTE_RELATIVE = "wubu-full-send"
CHECKPOINT_BYTES = b"WUBUWUBUfake-remote-checkpoint-payload" * 8
SITREP_PAYLOAD = {"step": 420, "tokens_seen": 12345}


class _FakeAetherHubGateway:
    def __init__(self) -> None:
        self.files: dict[str, dict[str, str]] = {}
        self.dirs: set[str] = set()
        self.requests: list[tuple[str, str]] = []
        self.commands: list[str] = []
        self.terminals_created = 0
        self.terminals_deleted = 0
        self.bootstrap_behavior = "ok"
        self.bootstrap_script = ""
        self.relative = REMOTE_RELATIVE
        self.remote = REMOTE_ROOT
        self.lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeAetherHub/1"
    protocol_version = "HTTP/1.1"

    @property
    def gateway(self) -> _FakeAetherHubGateway:
        return self.server.gateway  # type: ignore[attr-defined]

    def log_message(self, *args) -> None:
        pass

    def _json(self, status: int, payload: dict | None = None) -> None:
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        if payload is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _content_path(self) -> str:
        parsed = urlsplit(self.path)
        return unquote(parsed.path[len("/api/contents/"):]).strip("/")

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed = urlsplit(self.path)
        if parsed.path.startswith("/terminals/websocket/"):
            self._websocket()
            return
        if not parsed.path.startswith("/api/contents/"):
            self._json(404, {"error": "not found"})
            return
        key = self._content_path()
        query = parse_qs(parsed.query)
        with self.gateway.lock:
            self.gateway.requests.append(("GET", key))
            entry = self.gateway.files.get(key)
            is_dir = key in self.gateway.dirs
        if entry is not None:
            payload = {
                "type": "file",
                "format": entry["format"],
            }
            if query.get("content", ["1"])[0] != "0":
                payload["content"] = entry["content"]
            self._json(200, payload)
            return
        if is_dir:
            self._json(200, {"type": "directory"})
            return
        self._json(404, {"error": "not found"})

    def do_PUT(self) -> None:  # noqa: N802 - http.server API
        if not urlsplit(self.path).path.startswith("/api/contents/"):
            self._json(404, {"error": "not found"})
            return
        key = self._content_path()
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        with self.gateway.lock:
            self.gateway.requests.append(("PUT", key))
            if body.get("type") == "directory":
                self.gateway.dirs.add(key)
            else:
                self.gateway.files[key] = {
                    "format": str(body.get("format", "text")),
                    "content": str(body.get("content", "")),
                }
        self._json(201, {})

    def do_DELETE(self) -> None:  # noqa: N802 - http.server API
        parsed = urlsplit(self.path)
        if parsed.path.startswith("/api/terminals/"):
            with self.gateway.lock:
                self.gateway.terminals_deleted += 1
            self._json(204)
            return
        if parsed.path.startswith("/api/contents/"):
            key = self._content_path()
            with self.gateway.lock:
                self.gateway.files.pop(key, None)
                self.gateway.dirs.discard(key)
            self._json(204)
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if urlsplit(self.path).path != "/api/terminals":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        with self.gateway.lock:
            self.gateway.terminals_created += 1
            name = f"term-{self.gateway.terminals_created}"
        self._json(200, {"name": name})

    def _ws_send(self, text: str) -> None:
        payload = text.encode("utf-8")
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))
        self.wfile.write(bytes(header) + payload)
        self.wfile.flush()

    def _ws_recv(self) -> tuple[int, bytes]:
        first, second = self.rfile.read(2)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self.rfile.read(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self.rfile.read(8))[0]
        mask = self.rfile.read(4) if masked else None
        payload = self.rfile.read(length) if length else b""
        if mask is not None:
            payload = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
        return opcode, payload

    def _simulate_command(self, command: str) -> str:
        marker_match = re.search(r"__WUBU_END_[0-9a-f]+__", command)
        marker = marker_match.group(0) if marker_match else "__WUBU_END_MISSING__"
        identity_match = re.search(r"run/(wubu-[0-9a-f]+\.py)", command)
        script = ""
        if identity_match:
            key = f"{self.gateway.relative}/run/{identity_match.group(1)}"
            with self.gateway.lock:
                entry = self.gateway.files.get(key)
            script = entry["content"] if entry else ""
        if "remote_bootstrap.sh" in script:
            with self.gateway.lock:
                self.gateway.bootstrap_script = script
            result = {"started": True, "pid": 4242}
            with self.gateway.lock:
                if self.gateway.bootstrap_behavior == "fail":
                    bootstrap_result = {
                        "returncode": 1,
                        "attempts": 1,
                        "checkpoint": f"{self.gateway.remote}/checkpoints/wubu_remote.wubu",
                        "checkpoint_bytes": 0,
                    }
                else:
                    bootstrap_result = {
                        "returncode": 0,
                        "attempts": 1,
                        "checkpoint": f"{self.gateway.remote}/checkpoints/wubu_remote.wubu",
                        "checkpoint_bytes": len(CHECKPOINT_BYTES),
                    }
                    self.gateway.files[f"{self.gateway.relative}/checkpoints/wubu_remote.wubu"] = {
                        "format": "base64",
                        "content": base64.b64encode(CHECKPOINT_BYTES).decode("ascii"),
                    }
                    self.gateway.files[f"{self.gateway.relative}/checkpoints/sitrep.json"] = {
                        "format": "text",
                        "content": json.dumps(SITREP_PAYLOAD),
                    }
                self.gateway.files[f"{self.gateway.relative}/run/bootstrap_result.json"] = {
                    "format": "text",
                    "content": json.dumps(bootstrap_result),
                }
        elif "tarfile.open" in script:
            result = {"extracted": True, "files": 3}
        elif "os.killpg" in script:
            result = {"killed": True}
        else:
            result = {"ok": True}
        return f"WORKBENCH_JSON={json.dumps(result)}\n{marker}:0\n"

    def _websocket(self) -> None:
        key = self.headers.get("Sec-WebSocket-Key", "")
        accept = base64.b64encode(
            hashlib.sha1(
                (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")
            ).digest()
        ).decode("ascii")
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        while True:
            try:
                opcode, payload = self._ws_recv()
            except Exception:
                break
            if opcode == 0x8:
                break
            if opcode == 0x9:
                self.wfile.write(bytes([0x8A, len(payload)]) + payload)
                self.wfile.flush()
                continue
            if opcode != 0x1:
                continue
            try:
                message = json.loads(payload.decode("utf-8"))
            except ValueError:
                continue
            if not isinstance(message, list) or len(message) < 2:
                continue
            if message[0] != "stdin":
                continue
            command = str(message[1])
            if command.strip().startswith("stty"):
                continue
            with self.gateway.lock:
                self.gateway.commands.append(command)
            self._ws_send(json.dumps(["stdout", self._simulate_command(command)]))
        self.close_connection = True


class _FakeAllocator:
    def __init__(self, session: executor_mod.RemoteSession) -> None:
        self.session = session
        self.allocations = 0
        self.releases = 0
        self.released_sessions: list[executor_mod.RemoteSession] = []

    def available(self) -> tuple[bool, str]:
        return True, "ready"

    def allocate(self, provider_key: str, *, run_id: str = "") -> executor_mod.RemoteSession:
        self.allocations += 1
        return self.session

    def release(self, session: executor_mod.RemoteSession, *, run_id: str = "") -> dict:
        self.releases += 1
        self.released_sessions.append(session)
        return {"ok": True, "state": "released"}


class FakeAetherHubServerTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="wubu_fake_aether_")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.bundle_path = cls.tmp_dir / bundle_mod.BUNDLE_NAME
        bundle_mod.build_bundle(REPO_ROOT, cls.bundle_path)
        cls.bundle_sha = bundle_mod.sha256_file(cls.bundle_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self.gateway = _FakeAetherHubGateway()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.gateway = self.gateway  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        self.port = self.server.server_address[1]
        self.state_dir = Path(tempfile.mkdtemp(prefix="wubu_fake_state_"))

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)
        for path in sorted(self.state_dir.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        self.state_dir.rmdir()

    def _session(self) -> executor_mod.RemoteSession:
        return executor_mod.RemoteSession(
            provider_key="modelscope_amd",
            api=f"http://127.0.0.1:{self.port}/",
            relative=REMOTE_RELATIVE,
            remote=REMOTE_ROOT,
            cookies={"session": COOKIE_SENTINEL},
            instance="fake-instance",
            accelerator="AMD",
        )

    def _resume_info(self) -> dict:
        resume_path = self.tmp_dir / "resume.wubu"
        if not resume_path.is_file():
            resume_path.write_bytes(b"WUBUWUBUresume-payload")
        return {
            "checkpoint_path": str(resume_path),
            "checkpoint_sha256": hashlib.sha256(resume_path.read_bytes()).hexdigest(),
            "step": 100,
        }

    def _executor(self, allocator: _FakeAllocator) -> executor_mod.RemoteExecutor:
        return executor_mod.RemoteExecutor(
            REPO_ROOT,
            self.state_dir,
            allocator=allocator,
            poll_interval_sec=0.01,
            run_timeout_sec=5.0,
            step_timeout_sec=5.0,
        )

    def test_full_lifecycle_with_fake_aetherhub_server(self) -> None:
        allocator = _FakeAllocator(self._session())
        executor = self._executor(allocator)
        result = executor.execute(
            registry.get_provider("modelscope_amd"),
            run_id="fake-lifecycle",
            bundle_info={
                "path": str(self.bundle_path),
                "sha256": self.bundle_sha,
                "bytes": self.bundle_path.stat().st_size,
            },
            resume_info=self._resume_info(),
            bootstrap_argv=[
                "bash",
                "remote_bootstrap.sh",
                "--steps",
                "50",
                "--batch",
                "8",
                "--workers",
                "2",
                "--scale",
                "tiny",
            ],
            steps=50,
            batch=8,
            workers=2,
            scale="tiny",
            estimated_cost_usd=0.0,
            budget_cap_usd=0.0,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["allocations"], 1)
        self.assertEqual(result["counts"]["uploads"], 2)
        self.assertEqual(result["counts"]["bootstrap_runs"], 1)
        self.assertGreaterEqual(result["counts"]["polls"], 1)
        self.assertEqual(result["counts"]["fetches"], 1)
        self.assertEqual(result["counts"]["releases"], 1)
        self.assertEqual(allocator.allocations, 1)
        self.assertEqual(allocator.releases, 1)

        # Bundle + resume checkpoint were uploaded through api/contents.
        bundle_entry = self.gateway.files[f"{REMOTE_RELATIVE}/run/wubu_src_bundle.tar.gz"]
        uploaded = base64.b64decode(bundle_entry["content"])
        self.assertEqual(hashlib.sha256(uploaded).hexdigest(), self.bundle_sha)
        resume_entry = self.gateway.files[f"{REMOTE_RELATIVE}/checkpoints/resume.wubu"]
        self.assertEqual(
            base64.b64decode(resume_entry["content"]),
            Path(self._resume_info()["checkpoint_path"]).read_bytes(),
        )
        # The bootstrap start script carries the remote resume path, never a local path.
        self.assertIn(f"{REMOTE_ROOT}/checkpoints/resume.wubu", self.gateway.bootstrap_script)
        self.assertIn("remote_bootstrap.sh", self.gateway.bootstrap_script)
        self.assertGreater(len(self.gateway.commands), 0)

        # The checkpoint came back through the bridge with verified SHA-256 and step.
        handoff = result["handoff"]
        self.assertEqual(handoff["run_id"], "fake-lifecycle")
        self.assertEqual(handoff["step"], 420)
        self.assertEqual(handoff["tokens_seen"], 12345)
        self.assertEqual(
            handoff["checkpoint_sha256"],
            hashlib.sha256(CHECKPOINT_BYTES).hexdigest(),
        )
        bridge = bridge_mod.CheckpointBridge(self.state_dir)
        verification = bridge.verify("fake-lifecycle")
        self.assertTrue(verification["ok"])
        self.assertEqual(verification["step"], 420)

        # Session secrets never leak into the serialized result.
        payload = json.dumps(result, sort_keys=True)
        self.assertNotIn(COOKIE_SENTINEL, payload)
        self.assertNotIn("cookies", result["session"])

    def test_bootstrap_failure_still_releases_and_publishes_nothing(self) -> None:
        self.gateway.bootstrap_behavior = "fail"
        allocator = _FakeAllocator(self._session())
        executor = self._executor(allocator)
        with self.assertRaises(executor_mod.RemoteRunError):
            executor.execute(
                registry.get_provider("modelscope_amd"),
                run_id="fake-failure",
                bundle_info={
                    "path": str(self.bundle_path),
                    "sha256": self.bundle_sha,
                    "bytes": self.bundle_path.stat().st_size,
                },
                resume_info=None,
                bootstrap_argv=["bash", "remote_bootstrap.sh", "--steps", "5"],
                steps=5,
                batch=4,
                workers=1,
                scale="tiny",
                estimated_cost_usd=0.0,
                budget_cap_usd=0.0,
            )
        self.assertEqual(allocator.allocations, 1)
        self.assertEqual(allocator.releases, 1)
        self.assertFalse((self.state_dir / "manifests" / "fake-failure.json").exists())

    def test_nonzero_budget_is_refused_before_allocation(self) -> None:
        allocator = _FakeAllocator(self._session())
        executor = self._executor(allocator)
        with self.assertRaises(executor_mod.ExecutorError):
            executor.execute(
                registry.get_provider("modelscope_amd"),
                run_id="fake-budget",
                bundle_info={
                    "path": str(self.bundle_path),
                    "sha256": self.bundle_sha,
                    "bytes": self.bundle_path.stat().st_size,
                },
                resume_info=None,
                bootstrap_argv=["bash", "remote_bootstrap.sh"],
                steps=1,
                batch=1,
                workers=1,
                scale="tiny",
                estimated_cost_usd=0.25,
                budget_cap_usd=0.0,
            )
        self.assertEqual(allocator.allocations, 0)
        self.assertEqual(allocator.releases, 0)

    def test_unsupported_provider_fails_closed(self) -> None:
        allocator = _FakeAllocator(self._session())
        executor = self._executor(allocator)
        for provider in ("colab_t4", "kaggle_dual_t4"):
            available, reason = executor.available(provider)
            self.assertFalse(available)
            self.assertIn("no AetherHub notebook-gateway executor", reason)
        available, _ = executor.available("modelscope_amd")
        self.assertTrue(available)

    def test_launch_live_fails_closed_without_working_executor(self) -> None:
        orchestrator.write_validation_stamp(REPO_ROOT, self.state_dir)
        auth = {
            "modelscope_amd": "configured",
            "radeon_cloud": "unconfigured",
            "kaggle_dual_t4": "unconfigured",
            "modelscope_nvidia_a10": "unconfigured",
            "colab_t4": "unconfigured",
        }
        with mock.patch.object(
            orchestrator.AetherHubAdapter, "provider_auth_map", return_value=auth
        ), mock.patch.object(
            orchestrator.AetherHubAdapter,
            "status",
            return_value={"running": True, "text": "running", "returncode": 0},
        ):
            closed_allocator = mock.Mock()
            closed_allocator.available.return_value = (False, "allocator offline")
            code, report = orchestrator.launch_plan(
                REPO_ROOT,
                self.state_dir,
                live=True,
                provider="modelscope_amd",
                run_id="refused-live",
                bundle_path=str(self.bundle_path),
                executor=self._executor(closed_allocator),
            )
        self.assertEqual(code, 6)
        self.assertFalse(report["ok"])
        self.assertIn("no working remote executor", report["error"])
        self.assertFalse(report.get("executed", False))
        self.assertNotEqual(report.get("status"), "launched")
        state = json.loads((self.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "executor_unavailable")
        closed_allocator.allocate.assert_not_called()

    def test_launch_live_full_round_trip_through_fake_server(self) -> None:
        orchestrator.write_validation_stamp(REPO_ROOT, self.state_dir)
        auth = {
            "modelscope_amd": "configured",
            "radeon_cloud": "unconfigured",
            "kaggle_dual_t4": "unconfigured",
            "modelscope_nvidia_a10": "unconfigured",
            "colab_t4": "unconfigured",
        }
        allocator = _FakeAllocator(self._session())
        executor = self._executor(allocator)
        with mock.patch.object(
            orchestrator.AetherHubAdapter, "provider_auth_map", return_value=auth
        ), mock.patch.object(
            orchestrator.AetherHubAdapter,
            "status",
            return_value={"running": True, "text": "running", "returncode": 0},
        ):
            code, report = orchestrator.launch_plan(
                REPO_ROOT,
                self.state_dir,
                live=True,
                provider="modelscope_amd",
                run_id="live-fake-server",
                bundle_path=str(self.bundle_path),
                steps=50,
                batch=8,
                workers=2,
                scale="tiny",
                executor=executor,
            )
        self.assertEqual(code, 0, json.dumps(report, indent=2)[:2000])
        self.assertTrue(report["ok"])
        self.assertTrue(report["executed"])
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["executor"]["counts"]["allocations"], 1)
        self.assertEqual(report["executor"]["counts"]["bootstrap_runs"], 1)
        self.assertEqual(report["executor"]["counts"]["fetches"], 1)
        self.assertEqual(report["executor"]["counts"]["releases"], 1)
        state = json.loads((self.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["handoff_run_id"], "live-fake-server")
        # No session secret in any persisted file.
        for persisted in (
            state,
            json.loads(Path(report["dispatch_path"]).read_text(encoding="utf-8")),
            report,
        ):
            self.assertNotIn(COOKIE_SENTINEL, json.dumps(persisted, sort_keys=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
