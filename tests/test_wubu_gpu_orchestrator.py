"""End-to-end tests for the WuBu GPU Full Send toolset.

Covers:
  * real AetherHub installation discovery, CLI help, and Python imports
  * provider registry, failover ordering, zero-spend circuit breaker
  * deterministic bundle build, SHA-256 verification, secret/artifact exclusion
  * checkpoint bridge round-trip, corruption detection, resumable transfer, handoff
  * orchestrator doctor/plan/preflight/launch --dry-run/sync/failover/release
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.gpu_full_send import bundle as bundle_mod
from tools.gpu_full_send import checkpoint_bridge as bridge_mod
from tools.gpu_full_send import orchestrator
from tools.gpu_full_send import provider_registry as registry

VENV_DIR = Path("/workspace/.venvs/wubu-gpu")
VENV_AETHERHUB = VENV_DIR / "bin" / "aetherhub"
VENV_PYTHON = VENV_DIR / "bin" / "python"


def _cli(argv: list[str]) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = orchestrator.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _orchestrator_argv(subcommand: str, *extra: str, state_dir: Path) -> list[str]:
    return [
        "--state-dir",
        str(state_dir),
        "--repo-root",
        str(REPO_ROOT),
        subcommand,
        *extra,
    ]


class AetherHubInstallationTests(unittest.TestCase):
    """Verify the live AetherHub install in the isolated virtualenv."""

    def test_venv_aetherhub_cli_help_and_version(self) -> None:
        self.assertTrue(
            VENV_AETHERHUB.is_file(),
            f"expected aetherhub CLI at {VENV_AETHERHUB}",
        )
        self.assertTrue(os.access(VENV_AETHERHUB, os.X_OK))

        help_result = subprocess.run(
            [str(VENV_AETHERHUB), "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("doctor", "status", "serve", "auth", "stop"):
            self.assertIn(command, help_result.stdout)
        for provider in ("modelscope", "radeon", "colab", "kaggle"):
            self.assertIn(provider, help_result.stdout)

        version_result = subprocess.run(
            [str(VENV_AETHERHUB), "--version"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(version_result.returncode, 0, version_result.stderr)
        self.assertIn("aetherhub", version_result.stdout.lower())

        doctor_result = subprocess.run(
            [str(VENV_AETHERHUB), "doctor", "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(doctor_result.returncode, 0, doctor_result.stderr)
        doctor = json.loads(doctor_result.stdout)
        self.assertTrue(doctor.get("ok"))
        self.assertEqual(doctor.get("platform"), "linux")
        self.assertRegex(str(doctor.get("version")), r"^\d+\.\d+\.\d+$")
        self.assertIn("auth", doctor)
        for provider in ("modelscope", "radeon", "colab", "kaggle"):
            self.assertIn(provider, doctor["auth"])

    def test_venv_python_modules_import(self) -> None:
        self.assertTrue(VENV_PYTHON.is_file(), f"expected venv python at {VENV_PYTHON}")
        result = subprocess.run(
            [
                str(VENV_PYTHON),
                "-c",
                "import desktop, providers, compute_status, mcp_server;"
                " import compute; import kaggle, colab_cli, amd_oneclick_sdk;"
                " import importlib.metadata as m; print(m.version('aetherhub'))",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        dist_version = result.stdout.strip().splitlines()[-1]
        self.assertRegex(dist_version, r"^\d+\.\d+\.\d+$")

        # Upstream packages the distribution as top-level modules, not an
        # importable `aetherhub` package; verify the quirk stays documented.
        package_probe = subprocess.run(
            [str(VENV_PYTHON), "-c", "import aetherhub"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(package_probe.returncode, 0)
        self.assertIn("ModuleNotFoundError", package_probe.stderr)

    def test_orchestrator_discovery_finds_venv_binary(self) -> None:
        previous = os.environ.pop("AETHERHUB_BIN", None)
        try:
            discovered = orchestrator.discover_aetherhub()
        finally:
            if previous is not None:
                os.environ["AETHERHUB_BIN"] = previous
        self.assertIsNotNone(discovered)
        self.assertEqual(Path(discovered).resolve(), VENV_AETHERHUB.resolve())


class ProviderRegistryTests(unittest.TestCase):
    def test_registry_has_five_expected_pools(self) -> None:
        providers = registry.default_providers()
        self.assertEqual(len(providers), 5)
        self.assertEqual(registry.validate_registry(providers), [])
        by_key = {spec.key: spec for spec in providers}
        self.assertEqual(by_key["modelscope_amd"].vram_gb, 192.0)
        self.assertEqual(by_key["modelscope_amd"].vendor, "rocm")
        self.assertEqual(by_key["radeon_cloud"].vram_gb, 48.0)
        self.assertEqual(by_key["radeon_cloud"].vendor, "rocm")
        self.assertEqual(by_key["kaggle_dual_t4"].vram_gb, 30.0)
        self.assertEqual(by_key["kaggle_dual_t4"].vendor, "cuda")
        self.assertEqual(by_key["modelscope_nvidia_a10"].vram_gb, 24.0)
        self.assertEqual(by_key["modelscope_nvidia_a10"].vendor, "cuda")
        self.assertEqual(by_key["colab_t4"].vram_gb, 15.0)
        self.assertEqual(by_key["colab_t4"].vendor, "cuda")

        for spec in providers:
            self.assertEqual(spec.circuit_breaker.budget_cap_usd, 0.0)
            self.assertTrue(spec.auto_grab.enabled)
            self.assertGreater(spec.auto_grab.max_retries, 0)
            self.assertTrue(spec.aetherhub_provider)
            self.assertTrue(spec.auth_command)
            self.assertGreater(spec.max_session_hours, 0.0)

        self.assertEqual(by_key["colab_t4"].idle_release_minutes, 60)
        self.assertEqual(by_key["colab_t4"].circuit_breaker.min_ccu_floor, 2.0)
        self.assertEqual(by_key["radeon_cloud"].circuit_breaker.min_credits_floor, 5.0)

    def test_failover_ordering_by_vram_and_vendor(self) -> None:
        ordered = [spec.key for spec in registry.failover_order()]
        self.assertEqual(
            ordered,
            [
                "modelscope_amd",
                "radeon_cloud",
                "kaggle_dual_t4",
                "modelscope_nvidia_a10",
                "colab_t4",
            ],
        )
        self.assertEqual(
            [spec.key for spec in registry.failover_order(vendor="rocm")],
            ["modelscope_amd", "radeon_cloud"],
        )
        self.assertEqual(
            [spec.key for spec in registry.failover_order(vendor="cuda")],
            ["kaggle_dual_t4", "modelscope_nvidia_a10", "colab_t4"],
        )
        self.assertEqual(
            [spec.key for spec in registry.failover_order(min_vram_gb=30)],
            ["modelscope_amd", "radeon_cloud", "kaggle_dual_t4"],
        )
        self.assertEqual(
            [
                spec.key
                for spec in registry.failover_order(
                    exclude=("modelscope_amd", "colab")
                )
            ],
            ["radeon_cloud", "kaggle_dual_t4", "modelscope_nvidia_a10"],
        )
        with self.assertRaises(ValueError):
            registry.failover_order(vendor="tpu")

    def test_provider_lookup_aliases(self) -> None:
        spec = registry.get_provider("modelscope-amd")
        self.assertEqual(spec.key, "modelscope_amd")
        self.assertEqual(registry.get_provider("ModelScope AMD").key, "modelscope_amd")
        self.assertEqual(registry.get_provider("colab").key, "colab_t4")
        with self.assertRaises(KeyError):
            registry.get_provider("nonexistent_pool")

    def test_zero_spend_circuit_breaker_enforced(self) -> None:
        breaker = registry.CircuitBreaker(budget_cap_usd=0.0)
        breaker.check(0.0)
        with self.assertRaises(registry.CircuitBreakerOpen):
            breaker.check(0.01)
        with self.assertRaises(registry.CircuitBreakerOpen):
            breaker.record(0.01)
        self.assertEqual(breaker.spent_usd, 0.0)
        self.assertFalse(breaker.is_open)

        allowed = registry.CircuitBreaker(budget_cap_usd=1.0)
        allowed.record(0.6)
        with self.assertRaises(registry.CircuitBreakerOpen):
            allowed.record(0.5)
        self.assertEqual(allowed.spent_usd, 0.6)
        allowed.record(0.4)
        self.assertTrue(allowed.is_open)
        self.assertAlmostEqual(allowed.remaining_usd, 0.0)

        with self.assertRaises(ValueError):
            registry.CircuitBreaker(budget_cap_usd=-1.0)

    def test_budget_cap_env_and_config_overrides(self) -> None:
        with mock.patch.dict(os.environ, {"WUBU_GPU_BUDGET_CAP_USD": "2.5"}, clear=False):
            snapshot = registry.registry_snapshot()
            self.assertEqual(snapshot["budget_cap_usd"], 2.5)
            for entry in snapshot["providers"]:
                self.assertEqual(entry["circuit_breaker"]["budget_cap_usd"], 2.5)

        with mock.patch.dict(os.environ, {"WUBU_GPU_BUDGET_CAP_USD": "-1"}, clear=False):
            with self.assertRaises(ValueError):
                registry.default_budget_cap_usd()

        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "providers.json"
            config_path.write_text(
                json.dumps(
                    {
                        "providers": {
                            "colab_t4": {
                                "max_session_hours": 3.0,
                                "circuit_breaker": {"budget_cap_usd": 0.0},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"WUBU_GPU_BUDGET_CAP_USD": "0"},
                clear=False,
            ):
                spec = registry.get_provider("colab_t4", config_path=config_path)
                self.assertEqual(spec.max_session_hours, 3.0)

    def test_registry_snapshot_is_json_serializable(self) -> None:
        snapshot = registry.registry_snapshot()
        encoded = json.dumps(snapshot)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["count"], 5)
        self.assertEqual(decoded["problems"], [])


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="wubu_bundle_test_")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.bundle_path = cls.tmp_dir / bundle_mod.BUNDLE_NAME
        cls.built = bundle_mod.build_bundle(REPO_ROOT, cls.bundle_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_real_bundle_builds_and_verifies(self) -> None:
        self.assertTrue(self.bundle_path.is_file())
        self.assertTrue(Path(self.built["manifest_path"]).is_file())
        self.assertGreater(self.built["bundle_bytes"], 100_000)
        self.assertGreater(self.built["file_count"], 20)

        verification = bundle_mod.verify_bundle(self.bundle_path, self.built["manifest_path"])
        self.assertTrue(verification["ok"])
        self.assertTrue(verification["sidecar_verified"])
        self.assertTrue(verification["has_bootstrap"])
        self.assertTrue(verification["has_mega_catalog"])
        self.assertEqual(verification["bundle_sha256"], self.built["bundle_sha256"])

        with tarfile.open(self.bundle_path, "r:gz") as tar:
            names = set(tar.getnames())
        self.assertIn("remote_bootstrap.sh", names)
        self.assertIn("Makefile", names)
        self.assertIn("src/wubu_main.c", names)
        self.assertIn("research/hf_parquet_mega_2000.json", names)
        self.assertIn("tools/gpu_full_send/remote_bootstrap.sh", names)

    def test_bundle_excludes_vcs_artifacts_and_secrets(self) -> None:
        with tarfile.open(self.bundle_path, "r:gz") as tar:
            names = tar.getnames()
        for name in names:
            self.assertFalse(name.startswith(".git/"), name)
            self.assertFalse(name.startswith("checkpoints/"), name)
            self.assertFalse(name.startswith("obj/"), name)
            self.assertNotIn("__pycache__", name)
            self.assertFalse(name.endswith((".wubu", ".wubuomni", ".o", ".a", ".pyc")), name)
            self.assertNotIn(name.split("/")[-1], {".env", "kaggle.json", "id_rsa", ".netrc"})

    def test_bundle_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            second = Path(tmp) / bundle_mod.BUNDLE_NAME
            built_again = bundle_mod.build_bundle(REPO_ROOT, second)
        self.assertEqual(built_again["bundle_sha256"], self.built["bundle_sha256"])

    def test_verify_detects_tampered_bundle(self) -> None:
        tampered = self.tmp_dir / "tampered.tar.gz"
        data = bytearray(self.bundle_path.read_bytes())
        data[-1] ^= 0xFF
        tampered.write_bytes(bytes(data))
        with self.assertRaises(bundle_mod.BundleVerificationError):
            bundle_mod.verify_bundle(tampered, self.built["manifest_path"])

    def test_secret_content_blocks_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "src").mkdir(parents=True)
            (root / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
            (root / "src" / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
            fake_token = "ghp_" + ("A" * 24)
            (root / "src" / "leak.c").write_text(
                f'const char *tok = "{fake_token}";\n', encoding="utf-8"
            )
            with self.assertRaises(bundle_mod.BundleSecretsError):
                bundle_mod.build_bundle(root, Path(tmp) / "leak.tar.gz", include=(".",))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "src").mkdir(parents=True)
            (root / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
            (root / "src" / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
            (root / ".env").write_text("HF_TOKEN=do-not-bundle\n", encoding="utf-8")
            (root / "kaggle.json").write_text("{}", encoding="utf-8")
            (root / "token.account1.json").write_text("{}", encoding="utf-8")
            (root / "id_rsa").write_text("not-a-real-key", encoding="utf-8")
            (root / "checkpoints").mkdir()
            (root / "checkpoints" / "model.wubu").write_bytes(b"weights")
            (root / "obj").mkdir()
            (root / "obj" / "main.o").write_bytes(b"obj")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "x.pyc").write_bytes(b"pyc")
            out = Path(tmp) / "clean.tar.gz"
            built = bundle_mod.build_bundle(root, out, include=(".",))
            verification = bundle_mod.verify_bundle(out, built["manifest_path"])
            self.assertTrue(verification["ok"])
            with tarfile.open(out, "r:gz") as tar:
                names = set(tar.getnames())
            self.assertIn("Makefile", names)
            self.assertIn("src/main.c", names)
            self.assertNotIn(".env", names)
            self.assertNotIn("kaggle.json", names)
            self.assertNotIn("token.account1.json", names)
            self.assertNotIn("id_rsa", names)
            self.assertFalse(any(name.startswith("checkpoints/") for name in names))
            self.assertFalse(any(name.startswith("obj/") for name in names))
            self.assertFalse(any("__pycache__" in name for name in names))


class CheckpointBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wubu_bridge_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.state_dir = self.tmp_dir / "state"
        self.bridge = bridge_mod.CheckpointBridge(self.state_dir)
        self.source_ckpt = self.tmp_dir / "source" / "model.wubu"
        self.source_ckpt.parent.mkdir(parents=True, exist_ok=True)
        self.source_ckpt.write_bytes(b"WUBUWUBU" + os.urandom(4096))
        self.sitrep = self.tmp_dir / "source" / "sitrep.json"
        self.sitrep.write_text(
            json.dumps({"step": 42, "tokens_seen": 123456, "status": "training"}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_publish_verify_and_resume_round_trip(self) -> None:
        handoff = self.bridge.publish_checkpoint(
            self.source_ckpt,
            run_id="run-roundtrip",
            step=42,
            sitrep_path=self.sitrep,
            provider="colab_t4",
            bundle_sha256="a" * 64,
        )
        self.assertEqual(handoff["run_id"], "run-roundtrip")
        self.assertEqual(handoff["step"], 42)
        self.assertEqual(handoff["tokens_seen"], 123456)
        self.assertEqual(handoff["provider"], "colab_t4")
        self.assertTrue(Path(handoff["checkpoint_path"]).is_file())
        self.assertEqual(
            handoff["checkpoint_sha256"], bridge_mod.sha256_file(self.source_ckpt)
        )
        self.assertIn("--resume", handoff["resume_command"])
        self.assertIn("--steps", handoff["resume_command"])

        verification = self.bridge.verify()
        self.assertTrue(verification["ok"])
        self.assertEqual(verification["step"], 42)

        resume = self.bridge.resolve_resume()
        self.assertTrue(resume["verified"])
        self.assertEqual(resume["step"], 42)
        self.assertEqual(resume["checkpoint_sha256"], handoff["checkpoint_sha256"])

        latest = self.bridge.handoff()
        self.assertEqual(latest["run_id"], "run-roundtrip")

    def test_corrupted_checkpoint_is_rejected(self) -> None:
        handoff = self.bridge.publish_checkpoint(
            self.source_ckpt,
            run_id="run-corrupt",
            step=7,
            sitrep_path=self.sitrep,
            provider="kaggle_dual_t4",
        )
        stored = Path(handoff["checkpoint_path"])
        with stored.open("ab") as handle:
            handle.write(b"X")
        with self.assertRaises(bridge_mod.ChecksumMismatch):
            self.bridge.verify("run-corrupt")
        with self.assertRaises(bridge_mod.ChecksumMismatch):
            self.bridge.resolve_resume("run-corrupt")

    def test_corrupted_sitrep_and_manifest_are_rejected(self) -> None:
        handoff = self.bridge.publish_checkpoint(
            self.source_ckpt,
            run_id="run-sitrep",
            step=9,
            sitrep_path=self.sitrep,
        )
        sitrep_path = Path(handoff["sitrep_path"])
        sitrep_path.write_text('{"step": 999}', encoding="utf-8")
        with self.assertRaises(bridge_mod.ChecksumMismatch):
            self.bridge.verify("run-sitrep")

        manifest_path = self.bridge.manifests_dir / "run-sitrep.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["checkpoint"]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(bridge_mod.ChecksumMismatch):
            self.bridge.verify("run-sitrep")

    def test_resumable_copy_pauses_and_resumes(self) -> None:
        src = self.tmp_dir / "big.bin"
        src.write_bytes(os.urandom(10_000))
        dst = self.tmp_dir / "dest" / "big.bin"
        manifest = self.tmp_dir / "transfer.json"

        first = bridge_mod.resumable_copy(
            src, dst, manifest_path=manifest, max_bytes_per_call=4096, chunk_size=1024
        )
        self.assertFalse(first["complete"])
        self.assertEqual(first["bytes_copied"], 4096)
        self.assertFalse(dst.exists())
        self.assertTrue(dst.with_name(dst.name + ".part").is_file())

        second = bridge_mod.resumable_copy(
            src, dst, manifest_path=manifest, max_bytes_per_call=4096, chunk_size=1024
        )
        self.assertFalse(second["complete"])
        self.assertEqual(second["bytes_copied"], 8192)

        third = bridge_mod.resumable_copy(
            src, dst, manifest_path=manifest, max_bytes_per_call=4096, chunk_size=1024
        )
        self.assertTrue(third["complete"])
        self.assertEqual(third["bytes_copied"], 10_000)
        self.assertTrue(dst.is_file())
        self.assertFalse(dst.with_name(dst.name + ".part").exists())
        self.assertEqual(bridge_mod.sha256_file(dst), bridge_mod.sha256_file(src))

        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertTrue(recorded["transfers"][str(dst)]["complete"])

        tampered = bytearray(dst.read_bytes())
        tampered[0] ^= 0xFF
        dst.write_bytes(bytes(tampered))
        with self.assertRaises(bridge_mod.ChecksumMismatch):
            bridge_mod.resumable_copy(src, dst, manifest_path=manifest)

    def test_sync_from_publishes_handoff(self) -> None:
        source_dir = self.tmp_dir / "remote"
        source_dir.mkdir()
        (source_dir / "wubu.wubu").write_bytes(b"WUBUWUBUremote-checkpoint")
        (source_dir / "sitrep.json").write_text(
            json.dumps({"step": 88, "tokens_seen": 777}), encoding="utf-8"
        )
        handoff = self.bridge.sync_from(
            source_dir, run_id="run-sync", provider="radeon_cloud"
        )
        self.assertEqual(handoff["step"], 88)
        self.assertEqual(handoff["provider"], "radeon_cloud")
        self.assertTrue(self.bridge.verify("run-sync")["ok"])
        self.assertTrue(self.bridge.resolve_resume("run-sync")["verified"])

    def test_resume_command_builder(self) -> None:
        command = bridge_mod.build_resume_command(
            "/tmp/model.wubu", steps=64, batch=8, workers=2, scale="tiny"
        )
        self.assertEqual(command[0], "wubu_fast")
        self.assertIn("--stream-stdin", command)
        self.assertEqual(command[command.index("--resume") + 1], "/tmp/model.wubu")
        self.assertEqual(command[command.index("--steps") + 1], "64")
        self.assertEqual(command[command.index("--scale") + 1], "tiny")


class OrchestratorEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="wubu_orch_test_")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.bundle_path = cls.tmp_dir / bundle_mod.BUNDLE_NAME
        bundle_mod.build_bundle(REPO_ROOT, cls.bundle_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self._state_tmp = tempfile.TemporaryDirectory(prefix="wubu_orch_state_")
        self.state_dir = Path(self._state_tmp.name)
        # Isolate from the host's real OAuth credentials: aetherhub doctor reads
        # ~/.kaggle and ~/.config/colab-cli straight from HOME.
        self._home_tmp = tempfile.TemporaryDirectory(prefix="wubu_orch_home_")
        home = Path(self._home_tmp.name)
        self._env = mock.patch.dict(
            os.environ,
            {
                "HOME": str(home),
                "AETHERHUB_BIN": str(VENV_AETHERHUB),
                "WUBU_GPU_FULL_SEND_STATE": "",
                "WUBU_GPU_VALIDATED_STAMP": "",
                "WUBU_GPU_BUDGET_CAP_USD": "",
                "WUBU_KAGGLE_CREDENTIALS": str(home / "absent-kaggle-credentials.json"),
                "AETHERHUB_COLAB_CONFIG_DIR": str(home / "absent-colab-cli"),
                "WUBU_COLAB_ACCOUNT": "token.account1.json",
            },
            clear=False,
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._home_tmp.cleanup()
        self._state_tmp.cleanup()

    def test_doctor_end_to_end(self) -> None:
        code, out, _ = _cli(_orchestrator_argv("doctor", "--json", state_dir=self.state_dir))
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertTrue(report["healthy"])
        self.assertEqual(report["aetherhub"]["binary"], str(VENV_AETHERHUB))
        self.assertIn("aetherhub", report["aetherhub"]["version"])
        self.assertEqual(report["budget_cap_usd"], 0.0)
        checks = {check["name"]: check for check in report["checks"]}
        self.assertTrue(checks["repo_required_files"]["ok"])
        self.assertTrue(checks["aetherhub_cli"]["ok"])
        self.assertTrue(checks["provider_registry"]["ok"])
        self.assertFalse(checks["validation_stamp"]["ok"])
        self.assertFalse(checks["validation_stamp"]["required"])
        self.assertEqual(len(report["auth"]), 5)

    def test_plan_end_to_end(self) -> None:
        code, out, _ = _cli(_orchestrator_argv("plan", "--json", state_dir=self.state_dir))
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["budget_cap_usd"], 0.0)
        self.assertFalse(report["validated"])
        self.assertEqual(len(report["providers"]), 5)
        self.assertEqual(
            [item["key"] for item in report["providers"]],
            [
                "modelscope_amd",
                "radeon_cloud",
                "kaggle_dual_t4",
                "modelscope_nvidia_a10",
                "colab_t4",
            ],
        )
        vrams = [item["vram_gb"] for item in report["providers"]]
        self.assertEqual(vrams, sorted(vrams, reverse=True))
        for item in report["providers"]:
            self.assertEqual(item["budget_cap_usd"], 0.0)
            self.assertTrue(item["auth_command"])
            self.assertFalse(item["authenticated"])

        code, out, _ = _cli(
            _orchestrator_argv(
                "plan", "--json", "--vendor", "cuda", state_dir=self.state_dir
            )
        )
        self.assertEqual(code, 0)
        cuda_report = json.loads(out)
        self.assertEqual(
            [item["key"] for item in cuda_report["providers"]],
            ["kaggle_dual_t4", "modelscope_nvidia_a10", "colab_t4"],
        )

    def test_preflight_gate_requires_validation_stamp(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv("preflight", "--json", state_dir=self.state_dir)
        )
        self.assertEqual(code, 1)
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertFalse(report["validated"])
        checks = {check["name"]: check for check in report["checks"]}
        self.assertFalse(checks["validation_gate"]["ok"])
        self.assertTrue(checks["bundle_roundtrip"]["ok"])
        self.assertTrue(checks["zero_spend_circuit_breaker"]["ok"])

        code, out, _ = _cli(
            _orchestrator_argv(
                "preflight", "--json", "--force-unvalidated", state_dir=self.state_dir
            )
        )
        self.assertEqual(code, 0)
        forced = json.loads(out)
        self.assertTrue(forced["ok"])
        self.assertFalse(forced["validated"])
        self.assertTrue(forced["force_unvalidated"])

        orchestrator.write_validation_stamp(REPO_ROOT, self.state_dir)
        code, out, _ = _cli(
            _orchestrator_argv("preflight", "--json", state_dir=self.state_dir)
        )
        self.assertEqual(code, 0)
        validated = json.loads(out)
        self.assertTrue(validated["validated"])
        self.assertTrue(validated["ready_for_live"])

        stamp_path = orchestrator.validation_stamp_path(self.state_dir)
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        stamp["commit"] = "0" * 40
        stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
        code, out, _ = _cli(
            _orchestrator_argv("preflight", "--json", state_dir=self.state_dir)
        )
        self.assertEqual(code, 1)
        stale = json.loads(out)
        self.assertFalse(stale["validated"])
        self.assertIn("does not match", stale["validation"]["reason"])

    def test_launch_dry_run_end_to_end(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv(
                "launch",
                "--dry-run",
                "--json",
                "--bundle",
                str(self.bundle_path),
                "--run-id",
                "dry-run-test",
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertFalse(report["executed"])
        self.assertFalse(report["live"])
        self.assertEqual(report["run_id"], "dry-run-test")
        self.assertEqual(report["provider"]["key"], "modelscope_amd")
        self.assertEqual(report["provider"]["vendor"], "rocm")
        self.assertEqual(report["provider"]["vram_gb"], 192.0)
        self.assertEqual(report["bundle"]["sha256"], bundle_mod.sha256_file(self.bundle_path))
        self.assertIn("remote_bootstrap.sh", report["bootstrap_command"])
        self.assertIn("--steps 500", report["bootstrap_command"])
        self.assertIsNone(report["resume"])
        self.assertEqual(report["circuit_breaker"]["budget_cap_usd"], 0.0)
        self.assertFalse((self.state_dir / "state.json").exists())

    def test_launch_live_refused_without_validation(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv(
                "launch", "--live", "--json", "--bundle", str(self.bundle_path),
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 2)
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertIn("preflight gate refused", report["error"])

    def test_launch_zero_spend_circuit_breaker(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv(
                "launch",
                "--dry-run",
                "--json",
                "--bundle",
                str(self.bundle_path),
                "--estimated-cost-usd",
                "0.25",
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 2)
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertIn("circuit breaker", report["error"])

    def test_launch_live_with_valid_stamp_and_mocked_auth(self) -> None:
        orchestrator.write_validation_stamp(REPO_ROOT, self.state_dir)
        auth = {
            "modelscope_amd": "unconfigured",
            "radeon_cloud": "unconfigured",
            "kaggle_dual_t4": "unconfigured",
            "modelscope_nvidia_a10": "unconfigured",
            "colab_t4": "configured",
        }
        with mock.patch.object(
            orchestrator.AetherHubAdapter, "provider_auth_map", return_value=auth
        ), mock.patch.object(
            orchestrator.AetherHubAdapter,
            "status",
            return_value={"running": True, "text": "running", "returncode": 0},
        ):
            code, out, _ = _cli(
                _orchestrator_argv(
                    "launch",
                    "--live",
                    "--json",
                    "--bundle",
                    str(self.bundle_path),
                    "--run-id",
                    "live-test",
                    state_dir=self.state_dir,
                )
            )
        # colab_t4 has no notebook-gateway executor: fail closed, never report launched.
        self.assertEqual(code, 6, out)
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertIn("no working remote executor", report["error"])
        self.assertFalse(report.get("executed", False))
        self.assertEqual(report["provider"]["key"], "colab_t4")
        self.assertTrue(report["provider"]["authenticated"])
        dispatch_path = Path(report["dispatch_path"])
        self.assertTrue(dispatch_path.is_file())
        dispatch = json.loads(dispatch_path.read_text(encoding="utf-8"))
        self.assertEqual(dispatch["run_id"], "live-test")
        self.assertEqual(dispatch["provider"]["key"], "colab_t4")
        state = json.loads((self.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "executor_unavailable")
        self.assertNotEqual(state["status"], "launched")

    def test_launch_live_refuses_unauthenticated_provider(self) -> None:
        orchestrator.write_validation_stamp(REPO_ROOT, self.state_dir)
        auth = {key: "unconfigured" for key in (
            "modelscope_amd",
            "radeon_cloud",
            "kaggle_dual_t4",
            "modelscope_nvidia_a10",
            "colab_t4",
        )}
        with mock.patch.object(
            orchestrator.AetherHubAdapter, "provider_auth_map", return_value=auth
        ):
            code, out, _ = _cli(
                _orchestrator_argv(
                    "launch",
                    "--live",
                    "--json",
                    "--bundle",
                    str(self.bundle_path),
                    state_dir=self.state_dir,
                )
            )
        self.assertEqual(code, 4)
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertIn("not authenticated", report["error"])

    def test_sync_end_to_end_and_show_handoff(self) -> None:
        source_dir = self.tmp_dir / "repo_checkpoints"
        source_dir.mkdir(exist_ok=True)
        (source_dir / "wubu.wubu").write_bytes(b"WUBUWUBUsync-test-payload")
        (source_dir / "sitrep.json").write_text(
            json.dumps({"step": 321, "tokens_seen": 98765}), encoding="utf-8"
        )
        code, out, _ = _cli(
            _orchestrator_argv(
                "sync",
                "--json",
                "--source",
                str(source_dir),
                "--run-id",
                "sync-run",
                "--provider",
                "radeon_cloud",
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertEqual(report["handoff"]["step"], 321)
        self.assertEqual(report["handoff"]["run_id"], "sync-run")

        code, out, _ = _cli(
            _orchestrator_argv(
                "sync", "--json", "--show-handoff", state_dir=self.state_dir
            )
        )
        self.assertEqual(code, 0, out)
        handoff = json.loads(out)["handoff"]
        self.assertTrue(handoff["verified"])
        self.assertEqual(handoff["step"], 321)

        code, out, _ = _cli(
            _orchestrator_argv(
                "launch",
                "--dry-run",
                "--json",
                "--bundle",
                str(self.bundle_path),
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 0, out)
        launch_report = json.loads(out)
        self.assertIsNotNone(launch_report["resume"])
        self.assertEqual(launch_report["resume"]["step"], 321)
        self.assertIn("--resume", launch_report["bootstrap_command"])

    def test_failover_end_to_end(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv(
                "failover",
                "--json",
                "--from-provider",
                "modelscope_amd",
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertEqual(report["from"], "modelscope_amd")
        self.assertEqual(report["next"]["key"], "radeon_cloud")
        state = json.loads((self.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["provider"], "radeon_cloud")

        code, out, _ = _cli(
            _orchestrator_argv(
                "failover",
                "--json",
                "--from-provider",
                "kaggle_dual_t4",
                "--vendor",
                "cuda",
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 0, out)
        cuda_report = json.loads(out)
        self.assertEqual(cuda_report["next"]["key"], "modelscope_nvidia_a10")

        code, out, _ = _cli(
            _orchestrator_argv(
                "failover",
                "--json",
                "--vendor",
                "cuda",
                "--exclude",
                "modelscope_nvidia_a10,colab_t4,kaggle_dual_t4",
                state_dir=self.state_dir,
            )
        )
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["ok"])

    def test_release_dry_run(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv(
                "release", "--json", "--dry-run", state_dir=self.state_dir
            )
        )
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertFalse(report["executed"])
        self.assertTrue(report["command"][-1] == "stop")

    def test_bundle_subcommand(self) -> None:
        out_path = self.tmp_dir / "cli_bundle" / bundle_mod.BUNDLE_NAME
        code, out, _ = _cli(
            _orchestrator_argv(
                "bundle", "--json", "--out", str(out_path), state_dir=self.state_dir
            )
        )
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertTrue(report["verified"]["ok"])
        self.assertTrue(out_path.is_file())
        self.assertTrue(Path(report["manifest_path"]).is_file())

    def test_status_end_to_end(self) -> None:
        code, out, _ = _cli(
            _orchestrator_argv("status", "--json", state_dir=self.state_dir)
        )
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertIn("validation", report)
        self.assertIn("aetherhub", report)
        self.assertFalse(report["validation"]["validated"])

    def test_wrapper_script_doctor_and_plan(self) -> None:
        wrapper = REPO_ROOT / "scripts" / "wubu_gpu_full_send.sh"
        self.assertTrue(wrapper.is_file())
        self.assertTrue(os.access(wrapper, os.X_OK))
        env = os.environ.copy()
        env["WUBU_GPU_FULL_SEND_STATE"] = str(self.state_dir)
        env.pop("AETHERHUB_BIN", None)

        doctor_result = subprocess.run(
            [str(wrapper), "doctor", "--json"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(doctor_result.returncode, 0, doctor_result.stderr)
        doctor = json.loads(doctor_result.stdout)
        self.assertTrue(doctor["healthy"])
        self.assertEqual(doctor["aetherhub"]["binary"], str(VENV_AETHERHUB))

        plan_result = subprocess.run(
            [str(wrapper), "plan", "--json"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(plan_result.returncode, 0, plan_result.stderr)
        plan = json.loads(plan_result.stdout)
        self.assertEqual(len(plan["providers"]), 5)


if __name__ == "__main__":
    unittest.main()
