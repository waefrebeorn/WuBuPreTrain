"""Fake-only tests for the US GPU executors (Kaggle Dual T4 and Colab T4).

No real credentials are read and no remote job is launched: the Kaggle CLI is
replaced by a recording fake and the Colab runtime bridge is replaced by an
in-memory fake.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_full_send import checkpoint_bridge as bridge_mod
from tools.gpu_full_send import orchestrator
from tools.gpu_full_send import provider_registry as registry
from tools.gpu_full_send import remote_executor as gateway_mod
from tools.gpu_full_send import us_gpu_executor as us_mod

CHECKPOINT_BYTES = b"WUBUWUBUfake-us-checkpoint-payload" * 8
SITREP_PAYLOAD = {"step": 512, "tokens_seen": 2048}
# ``us_colab_session.py run-script`` only returns a result that the remote
# script emitted via this marker (``WORKBENCH_MARKER``).
WORKBENCH_PRINT = 'print("WORKBENCH_JSON=" + json.dumps(result))'


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeKaggleRunner:
    """Records kaggle CLI invocations and simulates kernel execution."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.username = "fakeuser"
        self.status_sequence = ["queued", "running", "complete"]
        self.dataset_status_sequence = ["ready"]
        self.dataset_stage: dict = {}
        self.kernel_metadata: dict = {}
        self.kernel_script = ""
        self.deleted_kernels: list[str] = []
        self.deleted_datasets: list[str] = []
        self.remote_output: dict[str, bytes] = {}
        self.fail_dataset_delete = False

    def __call__(self, argv, *, timeout=120.0, env=None):
        self.calls.append([str(arg) for arg in argv])
        args = [str(arg) for arg in argv[1:]]
        if args[:2] == ["config", "view"]:
            return us_mod.CLIRunResult(argv, 0, f"- username: {self.username}\n", "")
        if args[:2] == ["datasets", "create"]:
            stage = Path(args[args.index("-p") + 1])
            metadata = json.loads(
                (stage / "dataset-metadata.json").read_text(encoding="utf-8")
            )
            licenses = metadata.get("licenses")
            if (
                not isinstance(licenses, list)
                or len(licenses) != 1
                or not isinstance(licenses[0], dict)
                or not licenses[0].get("name")
            ):
                return us_mod.CLIRunResult(
                    argv,
                    1,
                    "",
                    "Invalid dataset metadata: 'licenses' is a required property",
                )
            if not re.fullmatch(
                r"[a-z0-9]+(?:[_-][a-z0-9]+)*/[a-z0-9]+(?:[_-][a-z0-9]+)*",
                metadata.get("id", ""),
            ):
                return us_mod.CLIRunResult(
                    argv, 1, "", "Invalid dataset metadata: bad id"
                )
            self.dataset_stage = {
                "files": sorted(path.name for path in stage.iterdir()),
                "metadata": metadata,
                "bundle": (stage / "wubu_src_bundle.tar.gz").read_bytes(),
                "resume": (
                    (stage / "resume.wubu").read_bytes()
                    if (stage / "resume.wubu").is_file()
                    else None
                ),
            }
            return us_mod.CLIRunResult(argv, 0, "dataset created", "")
        if args[:2] == ["datasets", "status"]:
            if len(self.dataset_status_sequence) > 1:
                status = self.dataset_status_sequence.pop(0)
            else:
                status = self.dataset_status_sequence[0]
            return us_mod.CLIRunResult(
                argv, 0, json.dumps({"status": status, "current_version_number": 1}), ""
            )
        if args[:2] == ["kernels", "push"]:
            folder = Path(args[args.index("-p") + 1])
            self.kernel_metadata = json.loads(
                (folder / "kernel-metadata.json").read_text(encoding="utf-8")
            )
            self.kernel_script = (folder / self.kernel_metadata["code_file"]).read_text(
                encoding="utf-8"
            )
            self.remote_output = {
                "run/bootstrap_result.json": json.dumps(
                    {
                        "schema": "wubu.gpu_full_send.bootstrap_result",
                        "returncode": 0,
                        "attempts": 1,
                        "checkpoint": "/kaggle/working/checkpoints/wubu_remote.wubu",
                        "checkpoint_bytes": len(CHECKPOINT_BYTES),
                    }
                ).encode("utf-8"),
                "checkpoints/wubu_remote.wubu": CHECKPOINT_BYTES,
                "checkpoints/sitrep.json": json.dumps(SITREP_PAYLOAD).encode("utf-8"),
            }
            return us_mod.CLIRunResult(argv, 0, "kernel pushed", "")
        if args[:2] == ["kernels", "status"]:
            status = (
                self.status_sequence.pop(0)
                if self.status_sequence
                else "complete"
            )
            return us_mod.CLIRunResult(
                argv, 0, f'{args[2]} has status "{status}"\n', ""
            )
        if args[:2] == ["kernels", "output"]:
            dest = Path(args[args.index("-p") + 1])
            dest.mkdir(parents=True, exist_ok=True)
            for name, data in self.remote_output.items():
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            return us_mod.CLIRunResult(argv, 0, "output", "")
        if args[:2] == ["kernels", "delete"]:
            self.deleted_kernels.append(args[-1])
            return us_mod.CLIRunResult(argv, 0, "deleted", "")
        if args[:2] == ["datasets", "delete"]:
            if self.fail_dataset_delete:
                return us_mod.CLIRunResult(
                    argv, 1, "", "403 Forbidden: dataset is still used by a kernel"
                )
            self.deleted_datasets.append(args[-1])
            return us_mod.CLIRunResult(argv, 0, "deleted", "")
        return us_mod.CLIRunResult(argv, 0, "", "")


class FakeColabBackend:
    """In-memory stand-in that models the Colab runtime contents proxy.

    ``us_colab_session.py`` sends ``PUT``/``GET`` to
    ``<proxy_url>/api/contents/content/<path>``, so the path handed to it is
    relative to ``/content``.  The fake keys its virtual filesystem on the
    absolute remote path (``/content/...``) and rejects uploads into missing
    directories, exactly like the real contents API.  Scripts executed through
    ``run_script`` read the absolute paths embedded in the generated code.
    """

    _ROOT_PATTERN = re.compile(r"root\s*=\s*pathlib\.Path\((['\"])(.*?)\1\)")
    _BUNDLE_PATTERN = re.compile(r"bundle\s*=\s*(['\"])(.*?)\1")

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.dirs: set[str] = {"/content"}
        self.events: list[tuple[str, str]] = []
        self.scripts: list[str] = []
        self.allocations = 0
        self.releases = 0
        self.released_sessions: list = []
        self.bootstrap_returncode = 0

    @staticmethod
    def _remote_path(remote_name: str) -> str:
        return "/content/" + str(remote_name).lstrip("/")

    def available(self) -> tuple[bool, str]:
        return True, "ready"

    def allocate(self, provider_key: str, *, run_id: str = ""):
        self.allocations += 1
        return us_mod.ColabSession(
            provider_key=provider_key,
            account="token.account1.json",
            endpoint="fake-endpoint",
            proxy_url="https://fake-colab-proxy.example/",
            proxy_token="fake-proxy-token",
        )

    def put(self, session, remote_name: str, data: bytes) -> None:
        remote = self._remote_path(remote_name)
        self.events.append(("put", remote))
        parent = str(Path(remote).parent)
        if parent not in self.dirs:
            raise RuntimeError(
                f"HTTP 404 PUT /api/contents/content/{remote_name}: "
                f"parent directory {parent} does not exist"
            )
        self.files[remote] = data

    def read(self, session, remote_name: str) -> bytes:
        remote = self._remote_path(remote_name)
        self.events.append(("read", remote))
        if remote not in self.files:
            raise FileNotFoundError(remote)
        return self.files[remote]

    def exists(self, session, remote_name: str) -> bool:
        self.events.append(("exists", self._remote_path(remote_name)))
        return self._remote_path(remote_name) in self.files

    def run_script(self, session, code: str, *, timeout: float = 120.0):
        self.scripts.append(code)
        if "Popen" in code:
            kind = "start"
        elif "tarfile" in code:
            kind = "extract"
        elif "mkdir" in code:
            kind = "prepare"
        else:
            kind = "other"
        self.events.append(("script", kind))
        match = self._ROOT_PATTERN.search(code)
        root = match.group(2) if match else None
        if WORKBENCH_PRINT not in code:
            return {}
        if kind == "prepare" and root:
            self.dirs.add(root)
            for name in ("src", "run", "checkpoints"):
                self.dirs.add(f"{root}/{name}")
            return {"prepared": True}
        if kind == "extract" and root:
            bundle = self._BUNDLE_PATTERN.search(code)
            if not bundle or bundle.group(2) not in self.files:
                raise RuntimeError("bundle missing at extract step")
            self.dirs.add(f"{root}/src")
            return {"extracted": True, "files": 3}
        if kind == "start" and root:
            self.files[f"{root}/run/bootstrap_result.json"] = json.dumps(
                {
                    "schema": "wubu.gpu_full_send.bootstrap_result",
                    "returncode": self.bootstrap_returncode,
                    "checkpoint_bytes": len(CHECKPOINT_BYTES),
                }
            ).encode("utf-8")
            if self.bootstrap_returncode == 0:
                self.files[f"{root}/checkpoints/wubu_remote.wubu"] = CHECKPOINT_BYTES
                self.files[f"{root}/run/sitrep.json"] = json.dumps(
                    SITREP_PAYLOAD
                ).encode("utf-8")
            return {"started": True, "pid": 4242}
        return {"ok": True}

    def release(self, session):
        self.releases += 1
        self.released_sessions.append(session)
        return {"ok": True, "state": "unassigned"}


class _USExecutorTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wubu_us_exec_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.state_dir = self.tmp_dir / "state"
        self.state_dir.mkdir()
        self.bundle_path = self.tmp_dir / "wubu_src_bundle.tar.gz"
        self.bundle_bytes = b"WUBU-fake-bundle-bytes" * 8
        self.bundle_path.write_bytes(self.bundle_bytes)
        self.resume_path = self.tmp_dir / "resume.wubu"
        self.resume_bytes = b"WUBUWUBUresume-payload"
        self.resume_path.write_bytes(self.resume_bytes)
        self._creds_tmp = tempfile.TemporaryDirectory(prefix="wubu_us_creds_")
        creds = Path(self._creds_tmp.name) / "credentials.json"
        creds.write_text("{}", encoding="utf-8")
        self._env = mock.patch.dict(
            os.environ,
            {
                "WUBU_KAGGLE_CREDENTIALS": str(creds),
                "WUBU_GPU_POLL_INTERVAL_SEC": "0.001",
                "WUBU_GPU_RUN_TIMEOUT_SEC": "2",
                "WUBU_GPU_STEP_TIMEOUT_SEC": "2",
            },
            clear=False,
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._creds_tmp.cleanup()
        self._tmp.cleanup()

    def _bundle_info(self) -> dict:
        return {
            "path": str(self.bundle_path),
            "sha256": _sha256(self.bundle_bytes),
            "bytes": len(self.bundle_bytes),
        }

    def _resume_info(self) -> dict:
        return {
            "checkpoint_path": str(self.resume_path),
            "checkpoint_sha256": _sha256(self.resume_bytes),
            "step": 100,
        }

    def _kaggle_executor(self, runner: FakeKaggleRunner) -> us_mod.USGPUExecutor:
        cli = us_mod.KaggleCLI(
            binary=Path("/bin/true"),
            runner=runner,
        )
        return us_mod.USGPUExecutor(
            REPO_ROOT,
            self.state_dir,
            kaggle=us_mod.KaggleBackend(cli),
        )


class KaggleExecutorTests(_USExecutorTestCase):
    def _run(self, executor: us_mod.USGPUExecutor, run_id: str = "kaggle-fake"):
        return executor.execute(
            registry.get_provider("kaggle_dual_t4"),
            run_id=run_id,
            bundle_info=self._bundle_info(),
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
                "--resume",
                "/local/should/not/leak/resume.wubu",
            ],
            steps=50,
            batch=8,
            workers=2,
            scale="tiny",
            estimated_cost_usd=0.0,
            budget_cap_usd=0.0,
        )

    def test_kaggle_full_lifecycle_uses_private_gpu_kernel(self) -> None:
        runner = FakeKaggleRunner()
        executor = self._kaggle_executor(runner)
        result = self._run(executor)
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["allocations"], 1)
        self.assertEqual(result["counts"]["uploads"], 2)
        self.assertEqual(result["counts"]["bootstrap_runs"], 1)
        self.assertEqual(result["counts"]["polls"], 3)
        self.assertEqual(result["counts"]["fetches"], 1)
        self.assertEqual(result["counts"]["releases"], 1)

        metadata = runner.kernel_metadata
        self.assertTrue(metadata["is_private"])
        self.assertTrue(metadata["enable_gpu"])
        self.assertTrue(metadata["enable_internet"])
        self.assertEqual(metadata["language"], "python")
        self.assertEqual(metadata["kernel_type"], "script")
        self.assertEqual(len(metadata["dataset_sources"]), 1)

        pushed = [
            call for call in runner.calls if call[1:3] == ["kernels", "push"]
        ]
        self.assertEqual(len(pushed), 1)
        self.assertIn("NvidiaTeslaT4", pushed[0])
        self.assertIn("--accelerator", pushed[0])

        dataset = runner.dataset_stage
        # Kaggle's create schema requires exactly one license entry; privacy
        # comes from the CLI default (no --public flag is passed).
        self.assertEqual(len(dataset["metadata"]["licenses"]), 1)
        self.assertNotIn("--public", runner.calls[1])
        self.assertEqual(dataset["bundle"], self.bundle_bytes)
        self.assertEqual(dataset["resume"], self.resume_bytes)

        script = runner.kernel_script
        self.assertIn("remote_bootstrap.sh", script)
        self.assertIn("/kaggle/working/checkpoints/resume.wubu", script)
        self.assertIn("/kaggle/working/checkpoints/wubu_remote.wubu", script)
        self.assertNotIn("/local/should/not/leak", script)

        handoff = result["handoff"]
        self.assertEqual(handoff["run_id"], "kaggle-fake")
        self.assertEqual(handoff["step"], 512)
        self.assertEqual(handoff["tokens_seen"], 2048)
        self.assertEqual(handoff["checkpoint_sha256"], _sha256(CHECKPOINT_BYTES))
        verification = bridge_mod.CheckpointBridge(self.state_dir).verify("kaggle-fake")
        self.assertTrue(verification["ok"])

        self.assertEqual(runner.deleted_kernels, ["fakeuser/" + metadata["id"].split("/", 1)[1]])
        self.assertEqual(runner.deleted_datasets, ["fakeuser/" + metadata["id"].split("/", 1)[1] + "-data"])

    def test_kaggle_error_status_still_releases(self) -> None:
        runner = FakeKaggleRunner()
        runner.status_sequence = ["running", "error"]
        executor = self._kaggle_executor(runner)
        with self.assertRaises(gateway_mod.RemoteRunError):
            self._run(executor, run_id="kaggle-error")
        self.assertEqual(len(runner.deleted_kernels), 1)
        self.assertEqual(len(runner.deleted_datasets), 1)
        self.assertFalse((self.state_dir / "manifests" / "kaggle-error.json").exists())

    def test_kaggle_dataset_delete_failure_is_not_a_clean_release(self) -> None:
        runner = FakeKaggleRunner()
        runner.fail_dataset_delete = True
        executor = self._kaggle_executor(runner)
        with self.assertRaises(gateway_mod.ReleaseError):
            self._run(executor, run_id="kaggle-leaked-dataset")
        self.assertEqual(len(runner.deleted_kernels), 1)
        self.assertEqual(runner.deleted_datasets, [])

    def test_kaggle_release_reports_dataset_failure_flag(self) -> None:
        runner = FakeKaggleRunner()
        runner.fail_dataset_delete = True
        backend = us_mod.KaggleBackend(us_mod.KaggleCLI(binary=Path("/bin/true"), runner=runner))
        session = us_mod.KaggleSession(
            provider_key="kaggle_dual_t4",
            username="fakeuser",
            slug="slug",
            kernel_ref="fakeuser/slug",
            dataset_ref="fakeuser/slug-data",
        )
        report = backend.release(session)
        self.assertFalse(report["ok"])
        self.assertTrue(report["kernel_deleted"])
        self.assertFalse(report["dataset_deleted"])
        self.assertIn("dataset_error", report)

    def test_kaggle_nonzero_budget_refused_before_allocation(self) -> None:
        runner = FakeKaggleRunner()
        executor = self._kaggle_executor(runner)
        with self.assertRaises(gateway_mod.ExecutorError):
            executor.execute(
                registry.get_provider("kaggle_dual_t4"),
                run_id="kaggle-budget",
                bundle_info=self._bundle_info(),
                resume_info=None,
                bootstrap_argv=["bash", "remote_bootstrap.sh"],
                steps=1,
                batch=1,
                workers=1,
                scale="tiny",
                estimated_cost_usd=0.25,
                budget_cap_usd=0.0,
            )
        self.assertEqual(runner.calls, [])

    def test_unsupported_provider_fails_closed(self) -> None:
        executor = self._kaggle_executor(FakeKaggleRunner())
        available, reason = executor.available("modelscope_amd")
        self.assertFalse(available)
        self.assertIn("no US GPU executor", reason)


class ColabExecutorTests(_USExecutorTestCase):
    def _executor(self, colab: FakeColabBackend) -> us_mod.USGPUExecutor:
        return us_mod.USGPUExecutor(REPO_ROOT, self.state_dir, colab=colab)

    def _run(self, executor: us_mod.USGPUExecutor, run_id: str = "colab-fake"):
        return executor.execute(
            registry.get_provider("colab_t4"),
            run_id=run_id,
            bundle_info=self._bundle_info(),
            resume_info=self._resume_info(),
            bootstrap_argv=[
                "bash",
                "remote_bootstrap.sh",
                "--steps",
                "25",
                "--batch",
                "4",
                "--workers",
                "1",
                "--scale",
                "tiny",
            ],
            steps=25,
            batch=4,
            workers=1,
            scale="tiny",
            estimated_cost_usd=0.0,
            budget_cap_usd=0.0,
        )

    def test_colab_full_lifecycle(self) -> None:
        colab = FakeColabBackend()
        executor = self._executor(colab)
        result = self._run(executor)
        self.assertTrue(result["ok"])
        self.assertEqual(result["counts"]["allocations"], 1)
        self.assertEqual(result["counts"]["uploads"], 2)
        self.assertEqual(result["counts"]["bootstrap_runs"], 1)
        self.assertEqual(result["counts"]["fetches"], 1)
        self.assertEqual(result["counts"]["releases"], 1)
        self.assertEqual(colab.allocations, 1)
        self.assertEqual(colab.releases, 1)

        self.assertEqual(
            colab.files[f"{us_mod.COLAB_REMOTE}/run/wubu_src_bundle.tar.gz"],
            self.bundle_bytes,
        )
        self.assertEqual(
            colab.files[f"{us_mod.COLAB_REMOTE}/checkpoints/resume.wubu"],
            self.resume_bytes,
        )

        start_scripts = [script for script in colab.scripts if "Popen" in script]
        self.assertEqual(len(start_scripts), 1)
        self.assertIn("/content/wubu-full-send/checkpoints/resume.wubu", start_scripts[0])
        self.assertIn("/content/wubu-full-send/checkpoints/wubu_remote.wubu", start_scripts[0])

        handoff = result["handoff"]
        self.assertEqual(handoff["step"], 512)
        self.assertEqual(handoff["tokens_seen"], 2048)
        verification = bridge_mod.CheckpointBridge(self.state_dir).verify("colab-fake")
        self.assertTrue(verification["ok"])

        # The runtime proxy token must never be serialized in the result.
        self.assertNotIn("fake-proxy-token", json.dumps(result, sort_keys=True))
        self.assertNotIn("proxy_token", result["session"])

    def test_colab_uploads_and_checkpoint_share_remote_root(self) -> None:
        colab = FakeColabBackend()
        executor = self._executor(colab)
        result = self._run(executor, run_id="colab-root")
        self.assertTrue(result["ok"])
        root = us_mod.COLAB_REMOTE
        self.assertEqual(result["session"]["remote"], root)
        self.assertEqual(
            set(colab.files),
            {
                f"{root}/run/wubu_src_bundle.tar.gz",
                f"{root}/checkpoints/resume.wubu",
                f"{root}/run/bootstrap_result.json",
                f"{root}/checkpoints/wubu_remote.wubu",
                f"{root}/run/sitrep.json",
            },
        )

    def test_colab_prepares_remote_directories_before_upload(self) -> None:
        colab = FakeColabBackend()
        executor = self._executor(colab)
        self._run(executor, run_id="colab-mkdir")
        root = us_mod.COLAB_REMOTE
        self.assertIn(root, colab.dirs)
        self.assertIn(f"{root}/run", colab.dirs)
        self.assertIn(f"{root}/checkpoints", colab.dirs)
        kinds = [kind for kind, _ in colab.events]
        self.assertIn("script", kinds)
        first_put = kinds.index("put")
        prepare_index = colab.events.index(("script", "prepare"))
        self.assertLess(prepare_index, first_put)

    def test_colab_scripts_emit_workbench_result_marker(self) -> None:
        colab = FakeColabBackend()
        executor = self._executor(colab)
        result = self._run(executor, run_id="colab-marker")
        self.assertTrue(result["ok"])
        self.assertTrue(colab.scripts)
        for script in colab.scripts:
            self.assertIn(WORKBENCH_PRINT, script)

    def test_colab_failed_bootstrap_still_releases(self) -> None:
        colab = FakeColabBackend()
        colab.bootstrap_returncode = 1
        executor = self._executor(colab)
        with self.assertRaises(gateway_mod.RemoteRunError):
            self._run(executor, run_id="colab-error")
        self.assertEqual(colab.releases, 1)
        self.assertFalse((self.state_dir / "manifests" / "colab-error.json").exists())


class OrchestratorUSRoutingTests(_USExecutorTestCase):
    def test_launch_live_routes_kaggle_through_us_executor(self) -> None:
        runner = FakeKaggleRunner()
        executor = self._kaggle_executor(runner)
        orchestrator.write_validation_stamp(REPO_ROOT, self.state_dir)
        auth = {
            "modelscope_amd": "unconfigured",
            "radeon_cloud": "unconfigured",
            "kaggle_dual_t4": "configured",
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
            code, report = orchestrator.launch_plan(
                REPO_ROOT,
                self.state_dir,
                live=True,
                provider="kaggle_dual_t4",
                run_id="kaggle-live-fake",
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
        self.assertEqual(report["executor"]["counts"]["releases"], 1)
        state = json.loads((self.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["handoff_run_id"], "kaggle-live-fake")


class USExecutorAuthDetectionTests(unittest.TestCase):
    def test_account_count_auth_value_is_ready(self) -> None:
        self.assertTrue(orchestrator.AetherHubAdapter.is_authenticated("1 account(s)"))
        self.assertTrue(orchestrator.AetherHubAdapter.is_authenticated("2 account(s)"))
        self.assertFalse(orchestrator.AetherHubAdapter.is_authenticated("0 account(s)"))
        self.assertFalse(orchestrator.AetherHubAdapter.is_authenticated("unconfigured"))

    def test_kaggle_credentials_file_is_detected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_us_creds_detect_") as tmp:
            creds = Path(tmp) / "credentials.json"
            creds.write_text("{}", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {"WUBU_KAGGLE_CREDENTIALS": str(creds)}, clear=False
            ), mock.patch.object(
                us_mod.KaggleCLI, "discover_binary", return_value=Path("/bin/true")
            ):
                self.assertTrue(us_mod.kaggle_credentials_present())
                adapter = orchestrator.AetherHubAdapter(binary=None)
                with mock.patch.object(
                    orchestrator.AetherHubAdapter,
                    "auth_status",
                    return_value={
                        "modelscope": "unconfigured",
                        "radeon": "unconfigured",
                        "kaggle": "unconfigured",
                        "colab": "unconfigured",
                    },
                ):
                    auth = adapter.provider_auth_map()
            self.assertTrue(
                orchestrator.AetherHubAdapter.is_authenticated(auth["kaggle_dual_t4"])
            )

    def test_kaggle_auth_is_not_reported_without_cli_binary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_us_creds_no_cli_") as tmp:
            creds = Path(tmp) / "credentials.json"
            creds.write_text("{}", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {"WUBU_KAGGLE_CREDENTIALS": str(creds)}, clear=False
            ), mock.patch.object(
                us_mod.KaggleCLI, "discover_binary", return_value=None
            ):
                adapter = orchestrator.AetherHubAdapter(binary=None)
                with mock.patch.object(
                    orchestrator.AetherHubAdapter,
                    "auth_status",
                    return_value={
                        "modelscope": "unconfigured",
                        "radeon": "unconfigured",
                        "kaggle": "unconfigured",
                        "colab": "unconfigured",
                    },
                ):
                    auth = adapter.provider_auth_map()
                self.assertFalse(us_mod.KaggleCLI().available()[0])
            self.assertFalse(
                orchestrator.AetherHubAdapter.is_authenticated(auth["kaggle_dual_t4"])
            )
            self.assertIn("CLI", auth["kaggle_dual_t4"] or "")

    def test_missing_kaggle_credentials_reported_unavailable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_us_no_creds_") as tmp:
            missing = Path(tmp) / "missing.json"
            with mock.patch.dict(
                os.environ, {"WUBU_KAGGLE_CREDENTIALS": str(missing)}, clear=False
            ):
                available, reason = us_mod.KaggleCLI(
                    binary=Path("/bin/true")
                ).available()
        self.assertFalse(available)
        self.assertIn("credentials", reason)

    def test_colab_helper_reports_subcommands(self) -> None:
        helper = REPO_ROOT / "tools" / "gpu_full_send" / "us_colab_session.py"
        result = us_mod.run_cli([sys.executable, str(helper), "--help"], timeout=30.0)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("allocate", "put-file", "get-file", "run-script", "release"):
            self.assertIn(command, result.stdout)


class ProviderPathAndUploadValidationTests(unittest.TestCase):
    def test_provider_env_prepends_wubu_gpu_venv_bin_and_finds_kaggle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wubu_venv_bin_") as tmp:
            venv = Path(tmp)
            bin_dir = venv / "bin"
            bin_dir.mkdir()
            kaggle = bin_dir / "kaggle"
            kaggle.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            kaggle.chmod(0o755)
            (bin_dir / "python").symlink_to(sys.executable)
            with mock.patch.dict(
                os.environ,
                {"WUBU_GPU_VENV": str(venv), "PATH": "/usr/bin:/bin"},
                clear=False,
            ):
                env = us_mod.provider_env({"WUBU_GPU_VENV": str(venv), "PATH": "/usr/bin:/bin"})
                self.assertEqual(env["PATH"].split(os.pathsep)[0], str(bin_dir))
                found = us_mod.KaggleCLI.discover_binary()
                self.assertEqual(found, kaggle)

    def test_kaggle_upload_rejects_invalid_dataset_ref_before_cli(self) -> None:
        runner = FakeKaggleRunner()
        backend = us_mod.KaggleBackend(
            us_mod.KaggleCLI(binary=Path("/bin/true"), runner=runner)
        )
        session = us_mod.KaggleSession(
            provider_key=us_mod.KAGGLE_PROVIDER_KEY,
            username="fakeuser",
            slug="valid-slug",
            kernel_ref="fakeuser/valid-slug",
            dataset_ref="someone-else/valid-slug-data",
        )
        with self.assertRaises(us_mod.UploadError):
            backend.upload(
                session, bundle_bytes=b"bundle", resume_bytes=None
            )
        self.assertEqual(runner.calls, [])

    def test_kaggle_upload_metadata_matches_cli_schema(self) -> None:
        runner = FakeKaggleRunner()
        backend = us_mod.KaggleBackend(
            us_mod.KaggleCLI(binary=Path("/bin/true"), runner=runner)
        )
        session = us_mod.KaggleSession(
            provider_key=us_mod.KAGGLE_PROVIDER_KEY,
            username="fakeuser",
            slug="valid-slug",
            kernel_ref="fakeuser/valid-slug",
            dataset_ref="fakeuser/valid-slug-data",
        )
        result = backend.upload(session, bundle_bytes=b"bundle", resume_bytes=None)
        self.assertEqual(result["dataset"], "fakeuser/valid-slug-data")
        metadata = runner.dataset_stage["metadata"]
        self.assertEqual(metadata["id"], "fakeuser/valid-slug-data")
        self.assertEqual(len(metadata["licenses"]), 1)
        create_call = next(
            call for call in runner.calls if call[1:3] == ["datasets", "create"]
        )
        self.assertNotIn("--public", create_call)
        status_calls = [
            call for call in runner.calls if call[1:3] == ["datasets", "status"]
        ]
        self.assertEqual(len(status_calls), 1)

    def test_kaggle_upload_waits_for_dataset_ingest(self) -> None:
        runner = FakeKaggleRunner()
        runner.dataset_status_sequence = ["processing", "ready"]
        backend = us_mod.KaggleBackend(
            us_mod.KaggleCLI(binary=Path("/bin/true"), runner=runner)
        )
        session = us_mod.KaggleSession(
            provider_key=us_mod.KAGGLE_PROVIDER_KEY,
            username="fakeuser",
            slug="valid-slug",
            kernel_ref="fakeuser/valid-slug",
            dataset_ref="fakeuser/valid-slug-data",
        )
        original = us_mod.KAGGLE_DATASET_READY_INTERVAL_SEC
        us_mod.KAGGLE_DATASET_READY_INTERVAL_SEC = 0.0
        try:
            backend.upload(session, bundle_bytes=b"bundle", resume_bytes=None)
        finally:
            us_mod.KAGGLE_DATASET_READY_INTERVAL_SEC = original
        status_calls = [
            call for call in runner.calls if call[1:3] == ["datasets", "status"]
        ]
        self.assertEqual(len(status_calls), 2)

    def test_kaggle_kernel_source_waits_for_bundle_mount(self) -> None:
        source = us_mod._kaggle_kernel_source(
            argv=["/bin/true"],
            resume_path="/kaggle/working/checkpoints/resume.wubu",
            save_path="/kaggle/working/checkpoints/wubu_remote.wubu",
            env={},
        )
        self.assertIn("input_deadline", source)
        self.assertIn("wubu bundle missing from /kaggle/input", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
