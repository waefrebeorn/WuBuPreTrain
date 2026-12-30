"""Validator for the US free-GPU provider registry and its documentation.

Gate EC: refuses to pass unless tools/gpu_cluster/providers.json is schema-clean,
status-consistent, sourced from official HTTPS pages, and mirrored in
docs/US_FREE_GPU_SOURCES.md.
"""

from __future__ import annotations

import contextlib
import copy
from datetime import date
import io
import json
import re
import sys
import unittest
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.gpu_cluster import registry as registry_mod
from tools.gpu_full_send import orchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVIDERS_JSON = REPO_ROOT / "tools" / "gpu_cluster" / "providers.json"
DOC_PATH = REPO_ROOT / "docs" / "US_FREE_GPU_SOURCES.md"

STATUSES = {
    "verified",
    "needs_card",
    "needs_application",
    "needs_card_and_application",
    "unsuitable",
    "discontinued",
}
LEVELS = {"yes", "limited", "no"}
REQUIRED_IDS = {
    "lightning_ai",
    "modal",
    "sagemaker_studio_lab",
    "huggingface_zerogpu",
    "paperspace_gradient",
    "amd_developer_cloud",
    "intel_tiber_ai_cloud",
    "nvidia_brev",
    "saturn_cloud",
    "beam_cloud",
    "cerebrium",
    "ai_horde",
    "psyche_network",
    "gensyn",
    "prime_intellect",
    "thunder_compute_students",
    "nairr_pilot",
    "google_tpu_research_cloud",
    "shadeform",
}
REQUIRED_FIELDS = (
    "id",
    "name",
    "status",
    "official_domains",
    "region",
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
    "evidence",
    "notes",
)


def load_registry() -> dict:
    return json.loads(PROVIDERS_JSON.read_text(encoding="utf-8"))


def _host(url: str) -> str:
    match = re.match(r"^https://([^/]+)(/.*)?$", url)
    assert match is not None, f"not an https URL: {url}"
    return match.group(1).lower()


class ProviderRegistrySchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_registry()
        self.providers = self.data["providers"]

    def test_top_level_schema(self) -> None:
        self.assertEqual(self.data["schema"], "wubu.gpu_cluster.providers")
        self.assertEqual(self.data["region_scope"], "US")
        self.assertRegex(self.data["generated"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertIsInstance(self.providers, list)
        self.assertEqual(len(self.providers), len(REQUIRED_IDS))

    def test_required_providers_present(self) -> None:
        ids = {p["id"] for p in self.providers}
        self.assertEqual(ids, REQUIRED_IDS, f"provider id drift: missing={sorted(REQUIRED_IDS - ids)}, extra={sorted(ids - REQUIRED_IDS)}")
        self.assertEqual(len(ids), len(self.providers), "duplicate provider ids")

    def test_each_provider_is_complete(self) -> None:
        for provider in self.providers:
            with self.subTest(provider=provider.get("id")):
                for field in REQUIRED_FIELDS:
                    self.assertIn(field, provider)
                self.assertRegex(provider["id"], r"^[a-z0-9_]+$")
                self.assertTrue(provider["name"].strip())
                self.assertIn(provider["status"], STATUSES)
                self.assertGreaterEqual(len(provider["gpu_types"]), 1)
                self.assertTrue(all(g.strip() for g in provider["gpu_types"]))
                self.assertTrue(provider["vram"].strip())
                self.assertTrue(provider["free_quota"].strip())
                self.assertTrue(provider["notes"].strip())
                self.assertIsInstance(provider["recurring"], bool)
                self.assertIsInstance(provider["credit_card_required"], bool)
                self.assertIsInstance(provider["application_required"], bool)
                self.assertIn(provider["unattended_training"], LEVELS)
                self.assertIn(provider["cli_api"], LEVELS)
                self.assertRegex(provider["verified_at"], r"^\d{4}-\d{2}-\d{2}$")

    def test_status_matches_access_gates(self) -> None:
        for provider in self.providers:
            with self.subTest(provider=provider["id"]):
                status = provider["status"]
                if status == "verified":
                    self.assertFalse(provider["credit_card_required"], "verified must not need a card")
                    self.assertFalse(provider["application_required"], "verified must not need an application")
                elif status == "needs_card":
                    self.assertTrue(provider["credit_card_required"], "needs_card must require a card")
                elif status == "needs_application":
                    self.assertTrue(provider["application_required"], "needs_application must require an application")

    def test_sources_are_official_https_urls(self) -> None:
        for provider in self.providers:
            with self.subTest(provider=provider["id"]):
                self.assertGreaterEqual(len(provider["source_urls"]), 1)
                domains = [d.lower() for d in provider["official_domains"]]
                self.assertGreaterEqual(len(domains), 1)
                for url in provider["source_urls"]:
                    host = _host(url)
                    self.assertTrue(
                        any(host == d or host.endswith("." + d) for d in domains),
                        f"{url} is not on any official domain {domains}",
                    )


    def test_strict_validator_accepts_current_registry(self) -> None:
        self.assertEqual(
            registry_mod.validate_provider_registry(self.data, today=date(2026, 12, 30)),
            [],
        )

    def test_rejects_bare_tld_and_unlisted_subdomain(self) -> None:
        bare = copy.deepcopy(self.data)
        provider = bare["providers"][0]
        provider["official_domains"] = ["com"]
        self.assertTrue(registry_mod.validate_provider_registry(bare, today=date(2026, 12, 30)))

        subdomain = copy.deepcopy(self.data)
        provider = subdomain["providers"][0]
        provider["official_domains"] = ["example.com"]
        provider["source_urls"] = ["https://attacker.example.com/pricing"]
        self.assertTrue(registry_mod.validate_provider_registry(subdomain, today=date(2026, 12, 30)))

        arbitrary = copy.deepcopy(self.data)
        provider = arbitrary["providers"][0]
        provider["official_domains"] = ["attacker.example"]
        provider["source_urls"] = ["https://attacker.example/pricing"]
        provider["evidence"] = [
            {
                "url": "https://attacker.example/pricing",
                "fetched_at": arbitrary["generated"],
                "content_sha256": "0" * 64,
                "excerpt": "An arbitrary attacker-controlled page.",
                "supports": ["status", "quota", "access_gate", "hardware"],
            }
        ]
        self.assertTrue(registry_mod.validate_provider_registry(arbitrary, today=date(2026, 12, 30)))

    def test_rejects_conflicting_status_gates_and_quota(self) -> None:
        def errors_for(mutator) -> list[str]:
            data = copy.deepcopy(self.data)
            mutator(data["providers"][0])
            return registry_mod.validate_provider_registry(data, today=date(2026, 12, 30))

        def card_plus_application(provider: dict) -> None:
            provider["status"] = "needs_card"
            provider["credit_card_required"] = True
            provider["application_required"] = True
            provider["free_quota"] = "$10 free monthly GPU credit"

        def application_plus_card(provider: dict) -> None:
            provider["status"] = "needs_application"
            provider["credit_card_required"] = True
            provider["application_required"] = True
            provider["free_quota"] = "$10 free monthly GPU credit"

        def unsuitable_with_quota(provider: dict) -> None:
            provider["status"] = "unsuitable"
            provider["free_quota"] = "$10 free monthly GPU credit"

        def discontinued_with_quota(provider: dict) -> None:
            provider["status"] = "discontinued"
            provider["free_quota"] = "10 free GPU hours for new users"

        def verified_without_quota(provider: dict) -> None:
            provider["status"] = "verified"
            provider["free_quota"] = "none"

        for name, mutator in (
            ("needs_card+application", card_plus_application),
            ("needs_application+card", application_plus_card),
            ("unsuitable+quota", unsuitable_with_quota),
            ("discontinued+quota", discontinued_with_quota),
            ("verified+none", verified_without_quota),
        ):
            with self.subTest(case=name):
                self.assertTrue(errors_for(mutator), f"{name} unexpectedly passed")

    def test_rejects_missing_required_provider(self) -> None:
        data = copy.deepcopy(self.data)
        data["providers"] = [p for p in data["providers"] if p["id"] != "shadeform"]
        errors = registry_mod.validate_provider_registry(data, today=date(2026, 12, 30))
        self.assertTrue(any("shadeform" in error for error in errors), errors)

    def test_requires_fresh_bound_evidence(self) -> None:
        missing = copy.deepcopy(self.data)
        missing["providers"][0].pop("evidence")
        self.assertTrue(
            registry_mod.validate_provider_registry(missing, today=date(2026, 12, 30))
        )

        stale = copy.deepcopy(self.data)
        stale["generated"] = "2020-01-01"
        stale["providers"][0]["verified_at"] = "2020-01-01"
        for evidence in stale["providers"][0]["evidence"]:
            evidence["fetched_at"] = "2020-01-01"
        self.assertTrue(
            registry_mod.validate_provider_registry(stale, today=date(2026, 12, 30))
        )

        unbound = copy.deepcopy(self.data)
        unbound["providers"][0]["evidence"][0]["url"] = "https://example.com/not-official"
        self.assertTrue(
            registry_mod.validate_provider_registry(unbound, today=date(2026, 12, 30))
        )


class ProviderSelectionTests(unittest.TestCase):
    def test_runtime_selection_filters_unusable_providers(self) -> None:
        selected = registry_mod.select_providers(
            self._data(), eligible_only=True
        )
        self.assertGreaterEqual(len(selected), 1)
        for provider in selected:
            self.assertEqual(provider["status"], "verified")
            self.assertFalse(provider["credit_card_required"])
            self.assertFalse(provider["application_required"])
            self.assertEqual(provider["unattended_training"], "yes")
            self.assertEqual(provider["cli_api"], "yes")

    def test_orchestrator_cli_consumes_real_registry(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = orchestrator.main(["providers", "--eligible", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["registry"], "tools/gpu_cluster/providers.json")
        self.assertGreaterEqual(report["count"], 1)
        self.assertTrue(all(p["status"] == "verified" for p in report["providers"]))

    def _data(self) -> dict:
        return load_registry()


class ProviderDocsSyncTests(unittest.TestCase):
    def test_docs_structured_mirror_has_no_drift(self) -> None:
        data = load_registry()
        doc = DOC_PATH.read_text(encoding="utf-8")
        self.assertEqual(registry_mod.document_mismatches(data, doc), [])

    def test_docs_drift_detection_rejects_contradictions(self) -> None:
        data = load_registry()
        doc = DOC_PATH.read_text(encoding="utf-8")
        wrong_status = doc.replace(
            "| Lightning AI | lightning_ai | verified |",
            "| Lightning AI | lightning_ai | unsuitable |",
        )
        self.assertTrue(registry_mod.document_mismatches(data, wrong_status))

        wrong_quota = doc.replace(
            "| Modal | modal | needs_card |",
            "| Modal | modal | verified |",
        )
        self.assertTrue(registry_mod.document_mismatches(data, wrong_quota))

        stale_row = doc.replace(
            "## Notes per provider",
            "| Ghost GPU | ghost_gpu | unsuitable | no | no | no | no | no | none | https://ghost.example/ |\n\n## Notes per provider",
        )
        self.assertTrue(registry_mod.document_mismatches(data, stale_row))

        stale_url = doc + "\nhttps://stale.example/not-in-registry\n"
        self.assertTrue(registry_mod.document_mismatches(data, stale_url))


class RegressionGateWiringTests(unittest.TestCase):
    def test_gate_ec_runs_provider_validator_and_is_manifested(self) -> None:
        regression = (REPO_ROOT / "scripts" / "wubu_regression_eval.sh").read_text(encoding="utf-8")
        self.assertIn("gate_EC()", regression)
        ec_body = regression[regression.index("gate_EC() {"):]
        ec_body = ec_body[:ec_body.index("\n}\n")]
        self.assertIn("tests/test_gpu_cluster_providers.py", ec_body)
        self.assertRegex(regression, r"GATE_ORDER=\([^)]*\bEC\b[^)]*\)")
        self.assertRegex(regression, r"SCHEDULE_ORDER=\([^)]*\bEC\b[^)]*\)")
        manifest = (REPO_ROOT / "scripts" / "check_all_headers.sh").read_text(encoding="utf-8")
        gates_block = manifest[manifest.index('"regression_gates": ['):]
        gates_block = gates_block[:gates_block.index("]")]
        self.assertIn('"EC"', gates_block)


if __name__ == "__main__":
    unittest.main(verbosity=2)
