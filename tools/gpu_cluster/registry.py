"""Strict, runtime-consumed registry for US free-GPU provider research."""

from __future__ import annotations

from datetime import date
import json
import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
PROVIDERS_PATH = REPO_ROOT / "tools" / "gpu_cluster" / "providers.json"

SCHEMA = "wubu.gpu_cluster.providers"
REGION_SCOPE = "US"
MAX_SNAPSHOT_AGE_DAYS = 90

REQUIRED_PROVIDER_IDS = frozenset(
    {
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
)
OFFICIAL_DOMAIN_ALLOWLIST = {
    "lightning_ai": frozenset({"lightning.ai", "code.lightning.ai", "api.lightning.ai"}),
    "modal": frozenset({"modal.com"}),
    "huggingface_zerogpu": frozenset({"huggingface.co"}),
    "intel_tiber_ai_cloud": frozenset(
        {"ai.cloud.intel.com", "console.cloud.intel.com", "cloud.intel.com"}
    ),
    "paperspace_gradient": frozenset(
        {"paperspace.com", "gradient.paperspace.com", "docs.paperspace.com", "www.paperspace.com"}
    ),
    "saturn_cloud": frozenset({"saturncloud.io"}),
    "amd_developer_cloud": frozenset({"amd.com"}),
    "prime_intellect": frozenset({"primeintellect.ai"}),
    "thunder_compute_students": frozenset({"thundercompute.com"}),
    "nairr_pilot": frozenset({"nairrpilot.org", "nairr.org"}),
    "google_tpu_research_cloud": frozenset({"sites.research.google", "tensorflow.org"}),
    "nvidia_brev": frozenset({"nvidia.com", "docs.nvidia.com", "brev.nvidia.com"}),
    "beam_cloud": frozenset({"beam.cloud", "www.beam.cloud"}),
    "cerebrium": frozenset({"cerebrium.ai", "www.cerebrium.ai"}),
    "ai_horde": frozenset({"aihorde.net"}),
    "psyche_network": frozenset({"psyche.network", "docs.psyche.network"}),
    "gensyn": frozenset({"gensyn.ai", "docs.gensyn.ai", "www.gensyn.ai"}),
    "shadeform": frozenset({"shadeform.com", "shadeform.ai", "docs.shadeform.ai"}),
    "sagemaker_studio_lab": frozenset(
        {"studiolab.sagemaker.aws", "docs.aws.amazon.com", "aws.amazon.com"}
    ),
}
STATUSES = frozenset(
    {
        "verified",
        "needs_card",
        "needs_application",
        "needs_card_and_application",
        "unsuitable",
        "discontinued",
    }
)
LEVELS = frozenset({"yes", "limited", "no"})
EVIDENCE_CLAIMS = frozenset({"status", "quota", "access_gate", "hardware", "recurrence"})
REQUIRED_EVIDENCE_CLAIMS = frozenset({"status", "quota", "access_gate", "hardware"})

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
EVIDENCE_FIELDS = ("url", "fetched_at", "content_sha256", "excerpt", "supports")
_BARE_PUBLIC_SUFFIXES = frozenset(
    {
        "com",
        "org",
        "net",
        "edu",
        "gov",
        "io",
        "ai",
        "co",
        "uk",
        "cloud",
        "co.uk",
        "org.uk",
        "ac.uk",
        "com.au",
        "co.jp",
    }
)
_HOST_RE = re.compile(
    r"^(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProviderRegistryError(ValueError):
    """Raised when the provider registry cannot be loaded or safely selected."""


def load_provider_registry(path: str | Path | None = None) -> dict[str, Any]:
    registry_path = Path(path) if path is not None else PROVIDERS_PATH
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProviderRegistryError(f"cannot load provider registry {registry_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ProviderRegistryError("provider registry root must be an object")
    return data


def _parse_day(value: Any) -> date | None:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _domain_is_valid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    domain = value.strip().lower()
    if domain != value or domain in _BARE_PUBLIC_SUFFIXES:
        return False
    if not _HOST_RE.fullmatch(domain):
        return False
    return True


def _source_host(url: Any) -> str | None:
    if not isinstance(url, str) or not url.startswith("https://"):
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return parsed.hostname.lower()


def _quota_word(provider: dict[str, Any]) -> str:
    text = " ".join(
        str(provider.get(name, "")) for name in ("free_quota", "notes")
    ).lower()
    return text


def _quota_is_none(provider: dict[str, Any]) -> bool:
    quota = str(provider.get("free_quota", "")).strip().lower()
    return (
        quota.startswith("none")
        or quota.startswith("no longer")
        or quota.startswith("closed")
        or "not gpu allocation" in quota
        or "not a source of free gpus" in quota
    )


def _validate_domains_and_sources(provider: dict[str, Any], prefix: str, errors: list[str]) -> set[str]:
    domains = provider.get("official_domains")
    if not isinstance(domains, list) or not 1 <= len(domains) <= 4:
        errors.append(f"{prefix}: official_domains must contain 1-4 entries")
        return set()
    normalized: list[str] = []
    allowed = OFFICIAL_DOMAIN_ALLOWLIST.get(provider.get("id"), frozenset())
    for domain in domains:
        normalized_domain = domain.lower() if isinstance(domain, str) else ""
        if not _domain_is_valid(domain):
            errors.append(f"{prefix}: invalid official domain {domain!r}")
            continue
        if normalized_domain not in allowed:
            errors.append(
                f"{prefix}: official domain {domain!r} is not in the independent provider allowlist"
            )
            continue
        normalized.append(normalized_domain)
    if len(set(normalized)) != len(normalized):
        errors.append(f"{prefix}: duplicate official domain")
    domain_set = set(normalized)

    urls = provider.get("source_urls")
    if not isinstance(urls, list) or not urls:
        errors.append(f"{prefix}: source_urls must be a non-empty list")
        return domain_set
    if len(set(urls)) != len(urls):
        errors.append(f"{prefix}: duplicate source URL")
    for url in urls:
        host = _source_host(url)
        if host is None:
            errors.append(f"{prefix}: invalid HTTPS source URL {url!r}")
            continue
        if host not in domain_set:
            errors.append(
                f"{prefix}: source host {host!r} is not an exact official_domains entry"
            )
    return domain_set


def _validate_evidence(
    provider: dict[str, Any],
    prefix: str,
    today: date,
    generated_day: date | None,
    errors: list[str],
) -> None:
    evidence = provider.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append(f"{prefix}: evidence must be a non-empty list")
        return
    source_urls = provider.get("source_urls")
    source_set = set(source_urls) if isinstance(source_urls, list) else set()
    evidenced_urls: set[str] = set()
    supported: set[str] = set()
    for index, item in enumerate(evidence):
        item_prefix = f"{prefix}.evidence[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{item_prefix}: must be an object")
            continue
        missing = [field for field in EVIDENCE_FIELDS if field not in item]
        if missing:
            errors.append(f"{item_prefix}: missing fields {missing}")
            continue
        url = item["url"]
        if url not in source_set:
            errors.append(f"{item_prefix}: evidence URL is not in source_urls")
        evidenced_urls.add(url)
        fetched_day = _parse_day(item["fetched_at"])
        if fetched_day is None:
            errors.append(f"{item_prefix}: fetched_at must be YYYY-MM-DD")
        else:
            age = (today - fetched_day).days
            if age < 0 or age > MAX_SNAPSHOT_AGE_DAYS:
                errors.append(
                    f"{item_prefix}: fetched_at is outside the {MAX_SNAPSHOT_AGE_DAYS}-day freshness window"
                )
            if generated_day is not None and abs((generated_day - fetched_day).days) > 1:
                errors.append(f"{item_prefix}: fetched_at does not match registry generation")
        if not isinstance(item["content_sha256"], str) or not _SHA256_RE.fullmatch(
            item["content_sha256"]
        ):
            errors.append(f"{item_prefix}: content_sha256 must be lowercase SHA-256")
        excerpt = item["excerpt"]
        if not isinstance(excerpt, str) or len(excerpt.strip()) < 16:
            errors.append(f"{item_prefix}: excerpt must quote at least 16 characters")
        supports = item["supports"]
        if not isinstance(supports, list) or not supports or len(set(supports)) != len(supports):
            errors.append(f"{item_prefix}: supports must be a non-empty unique list")
            continue
        unknown = set(supports) - EVIDENCE_CLAIMS
        if unknown:
            errors.append(f"{item_prefix}: unknown evidence claims {sorted(unknown)}")
        supported.update(supports)
    missing_urls = sorted(source_set - evidenced_urls)
    if missing_urls:
        errors.append(f"{prefix}: source URLs lack evidence records: {missing_urls}")
    missing_claims = sorted(REQUIRED_EVIDENCE_CLAIMS - supported)
    if missing_claims:
        errors.append(f"{prefix}: evidence does not cover claims {missing_claims}")


def _validate_provider(
    provider: Any,
    index: int,
    today: date,
    generated_day: date | None,
    errors: list[str],
) -> None:
    if not isinstance(provider, dict):
        errors.append(f"providers[{index}]: must be an object")
        return
    provider_id = provider.get("id")
    prefix = f"provider {provider_id!r}" if isinstance(provider_id, str) else f"providers[{index}]"
    missing = [field for field in REQUIRED_FIELDS if field not in provider]
    if missing:
        errors.append(f"{prefix}: missing fields {missing}")
        return
    if not isinstance(provider_id, str) or not re.fullmatch(r"[a-z0-9_]+", provider_id):
        errors.append(f"{prefix}: invalid id")
    if not isinstance(provider["name"], str) or not provider["name"].strip():
        errors.append(f"{prefix}: name must be non-empty")
    if provider["status"] not in STATUSES:
        errors.append(f"{prefix}: unknown status {provider['status']!r}")
    if provider["region"] != REGION_SCOPE:
        errors.append(f"{prefix}: region must be {REGION_SCOPE}")
    for field in ("gpu_types", "source_urls"):
        if not isinstance(provider[field], list) or not provider[field]:
            errors.append(f"{prefix}: {field} must be non-empty")
    for field in ("vram", "free_quota", "notes"):
        if not isinstance(provider[field], str) or not provider[field].strip():
            errors.append(f"{prefix}: {field} must be non-empty")
    for field in ("recurring", "credit_card_required", "application_required"):
        if not isinstance(provider[field], bool):
            errors.append(f"{prefix}: {field} must be boolean")
    if provider["unattended_training"] not in LEVELS:
        errors.append(f"{prefix}: invalid unattended_training level")
    if provider["cli_api"] not in LEVELS:
        errors.append(f"{prefix}: invalid cli_api level")
    verified_day = _parse_day(provider["verified_at"])
    if verified_day is None:
        errors.append(f"{prefix}: verified_at must be YYYY-MM-DD")
    elif generated_day is not None and verified_day != generated_day:
        errors.append(f"{prefix}: verified_at must equal registry generated date")

    status = provider["status"]
    card = provider["credit_card_required"]
    application = provider["application_required"]
    has_quota = not _quota_is_none(provider)
    expected_gates = {
        "verified": (False, False),
        "needs_card": (True, False),
        "needs_application": (False, True),
        "needs_card_and_application": (True, True),
    }
    if status in expected_gates:
        expected_card, expected_application = expected_gates[status]
        if (card, application) != (expected_card, expected_application):
            errors.append(
                f"{prefix}: status {status} requires gates card={expected_card}, application={expected_application}"
            )
        if not has_quota:
            errors.append(f"{prefix}: status {status} requires a free quota")
    elif status in ("unsuitable", "discontinued") and has_quota:
        errors.append(f"{prefix}: status {status} must not claim a free GPU quota")

    _validate_domains_and_sources(provider, prefix, errors)
    _validate_evidence(provider, prefix, today, generated_day, errors)


def validate_provider_registry(
    data: dict[str, Any], *, today: date | None = None
) -> list[str]:
    """Return every structural, truth-consistency and freshness defect."""

    errors: list[str] = []
    if not isinstance(data, dict):
        return ["registry root must be an object"]
    if data.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA}")
    if data.get("region_scope") != REGION_SCOPE:
        errors.append(f"region_scope must be {REGION_SCOPE}")
    current_day = today or date.today()
    generated_day = _parse_day(data.get("generated"))
    if generated_day is None:
        errors.append("generated must be YYYY-MM-DD")
    else:
        age = (current_day - generated_day).days
        if age < 0 or age > MAX_SNAPSHOT_AGE_DAYS:
            errors.append(
                f"generated is outside the {MAX_SNAPSHOT_AGE_DAYS}-day freshness window"
            )
    research_method = data.get("research_method")
    if not isinstance(research_method, str) or "keenable" not in research_method.lower():
        errors.append("research_method must record Keenable verification")
    status_vocabulary = data.get("status_vocabulary")
    if not isinstance(status_vocabulary, dict) or set(status_vocabulary) != STATUSES:
        errors.append("status_vocabulary must define exactly the supported statuses")
    providers = data.get("providers")
    if not isinstance(providers, list):
        errors.append("providers must be a list")
        return errors
    ids = [p.get("id") for p in providers if isinstance(p, dict)]
    actual_ids = {provider_id for provider_id in ids if isinstance(provider_id, str)}
    if actual_ids != REQUIRED_PROVIDER_IDS:
        errors.append(
            "provider id set drift: "
            f"missing={sorted(REQUIRED_PROVIDER_IDS - actual_ids)}, "
            f"extra={sorted(actual_ids - REQUIRED_PROVIDER_IDS)}"
        )
    if len(ids) != len(set(ids)):
        errors.append("duplicate provider ids")
    for index, provider in enumerate(providers):
        _validate_provider(provider, index, current_day, generated_day, errors)
    return errors


def select_providers(
    data: dict[str, Any],
    *,
    eligible_only: bool = False,
    statuses: Iterable[str] | None = None,
    min_vram_gb: float | None = None,
    exclude: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Select runtime candidates from the validated registry."""

    errors = validate_provider_registry(data)
    if errors:
        raise ProviderRegistryError("; ".join(errors))
    excluded = set(exclude)
    allowed_statuses = set(statuses) if statuses is not None else None
    selected: list[dict[str, Any]] = []
    for provider in data["providers"]:
        if provider["id"] in excluded:
            continue
        if allowed_statuses is not None and provider["status"] not in allowed_statuses:
            continue
        if eligible_only:
            if provider["status"] != "verified":
                continue
            if provider["credit_card_required"] or provider["application_required"]:
                continue
            if provider["unattended_training"] != "yes":
                continue
            if provider["cli_api"] != "yes":
                continue
            if min_vram_gb is not None:
                match = re.search(r"(\d+(?:\.\d+)?)", provider["vram"])
                if match is None or float(match.group(1)) < min_vram_gb:
                    continue
        selected.append(provider)
    return selected


def _table_rows(doc: str) -> list[list[str]] | None:
    lines = doc.splitlines()
    header = "| Provider | ID | Status | Recurring | Card | Application | Unattended | CLI/API | Free quota | Sources |"
    try:
        start = lines.index(header)
    except ValueError:
        return None
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 10:
            return None
        rows.append(cells)
    return rows


def _source_list(cell: str) -> list[str]:
    return [item.strip() for item in cell.split("<br>") if item.strip()]


def document_mismatches(data: dict[str, Any], doc: str) -> list[str]:
    """Return exact Markdown-summary and stale-URL mismatches."""

    rows = _table_rows(doc)
    if rows is None:
        return ["document summary table is missing or malformed"]
    by_id = {provider["id"]: provider for provider in data["providers"]}
    seen: set[str] = set()
    mismatches: list[str] = []
    for row in rows:
        name, provider_id, status, recurring, card, application, unattended, cli_api, quota, sources = row
        provider = by_id.get(provider_id)
        if provider is None:
            mismatches.append(f"document has unknown provider {provider_id!r}")
            continue
        seen.add(provider_id)
        expected = {
            "name": provider["name"],
            "status": provider["status"],
            "recurring": "yes" if provider["recurring"] else "no",
            "card": "yes" if provider["credit_card_required"] else "no",
            "application": "yes" if provider["application_required"] else "no",
            "unattended": provider["unattended_training"],
            "cli_api": provider["cli_api"],
            "quota": provider["free_quota"],
        }
        actual = {
            "name": name,
            "status": status,
            "recurring": recurring,
            "card": card,
            "application": application,
            "unattended": unattended,
            "cli_api": cli_api,
            "quota": quota,
        }
        for field, expected_value in expected.items():
            if actual[field] != expected_value:
                mismatches.append(
                    f"{provider_id}: {field} doc={actual[field]!r} registry={expected_value!r}"
                )
        if sorted(_source_list(sources)) != sorted(provider["source_urls"]):
            mismatches.append(f"{provider_id}: source URL list differs from registry")
    missing = sorted(set(by_id) - seen)
    if missing:
        mismatches.append(f"document summary is missing providers {missing}")

    known_urls = {
        url for provider in data["providers"] for url in provider["source_urls"]
    }
    for url in sorted(set(re.findall(r"https://[^\s,)<]+", doc))):
        if url not in known_urls:
            mismatches.append(f"document contains stale URL {url}")
    return mismatches


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Validate and select US free-GPU providers")
    parser.add_argument("--path", default=None, help="Registry JSON path")
    parser.add_argument("--eligible", action="store_true", help="Only verified unattended CLI/API providers")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = load_provider_registry(args.path)
    errors = validate_provider_registry(data)
    if errors:
        if args.json:
            print(json.dumps({"ok": False, "errors": errors}, indent=2))
        else:
            for error in errors:
                print(error)
        return 1
    providers = select_providers(data, eligible_only=args.eligible)
    report = {"ok": True, "count": len(providers), "providers": providers}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for provider in providers:
            print(f"{provider['id']}: {provider['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
