"""Validator for the US free-GPU provider registry and its documentation.

Gate DB: refuses to pass unless tools/gpu_cluster/providers.json is schema-clean,
status-consistent, sourced from official HTTPS pages, and mirrored in
docs/US_FREE_GPU_SOURCES.md.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVIDERS_JSON = REPO_ROOT / "tools" / "gpu_cluster" / "providers.json"
DOC_PATH = REPO_ROOT / "docs" / "US_FREE_GPU_SOURCES.md"

STATUSES = {"verified", "needs_card", "needs_application", "unsuitable", "discontinued"}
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
        self.assertGreaterEqual(len(self.providers), len(REQUIRED_IDS))

    def test_required_providers_present(self) -> None:
        ids = {p["id"] for p in self.providers}
        self.assertLessEqual(REQUIRED_IDS, ids, f"missing required ids: {sorted(REQUIRED_IDS - ids)}")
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


class ProviderDocsSyncTests(unittest.TestCase):
    def test_docs_mirror_registry(self) -> None:
        data = load_registry()
        doc = DOC_PATH.read_text(encoding="utf-8")
        for provider in data["providers"]:
            with self.subTest(provider=provider["id"]):
                self.assertIn(provider["name"], doc, f"{provider['name']} missing from {DOC_PATH.name}")
                for url in provider["source_urls"]:
                    self.assertIn(url, doc, f"{url} missing from {DOC_PATH.name}")
        for status in STATUSES:
            self.assertIn(status, doc, f"status {status} not documented")


if __name__ == "__main__":
    unittest.main(verbosity=2)
