#!/usr/bin/env python3
"""Code-cron entry for the WuBu data atlas.

  --weekly-crawl  re-run the HF Parquet search crawl and rebuild the atlas.
  --daily-bpc     append the measured per-domain BPC table to docs/NOW.md.
  --print-cron    print ready-to-install crontab lines.

The daily table only reports numbers present in the measurement artifact
(default ``obj/gate/domain_bpc.json``); missing domains are marked UNMEASURED
and are never estimated.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
START_MARKER = "<!-- data-atlas-bpc:start -->"
END_MARKER = "<!-- data-atlas-bpc:end -->"


def load_domain_bpc(path: str) -> dict:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("domains"), dict):
        payload = payload["domains"]
    out = {}
    for domain, value in payload.items():
        if isinstance(value, dict):
            value = value.get("bpc", value.get("val_bpc"))
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number:  # finite, never estimate missing values
            out[str(domain)] = number
    return out


def render_table(domain_bpc: dict, atlas_path: str) -> str:
    atlas = {}
    if os.path.isfile(atlas_path):
        try:
            with open(atlas_path, "r", encoding="utf-8") as handle:
                atlas = json.load(handle)
        except (OSError, json.JSONDecodeError):
            atlas = {}
    domains = list((atlas.get("domains") or {}).keys()) or sorted(domain_bpc)
    for domain in sorted(domain_bpc):
        if domain not in domains:
            domains.append(domain)
    lines = [
        START_MARKER,
        f"### Data atlas per-domain held-out BPC ({datetime.date.today().isoformat()})",
        "",
        "| domain | held-out BPC |",
        "| --- | --- |",
    ]
    for domain in domains:
        if domain in domain_bpc:
            lines.append(f"| {domain} | {domain_bpc[domain]:.4f} |")
        else:
            lines.append(f"| {domain} | UNMEASURED |")
    lines.append("")
    lines.append("Source: `obj/gate/domain_bpc.json` (measured only, never estimated).")
    lines.append(END_MARKER)
    return "\n".join(lines)


def update_now(now_path: str, block: str) -> bool:
    existing = ""
    if os.path.isfile(now_path):
        with open(now_path, "r", encoding="utf-8") as handle:
            existing = handle.read()
    if START_MARKER in existing and END_MARKER in existing:
        start = existing.index(START_MARKER)
        end = existing.index(END_MARKER) + len(END_MARKER)
        updated = existing[:start] + block + existing[end:]
    else:
        updated = existing.rstrip("\n") + "\n\n" + block + "\n"
    if updated == existing:
        return False
    with open(now_path, "w", encoding="utf-8") as handle:
        handle.write(updated)
    return True


def run_weekly_crawl(args) -> int:
    search_cmd = [
        sys.executable, os.path.join(SCRIPT_DIR, "hf_parquet_search.py"),
        "--limit-per-domain", str(args.limit_per_domain),
    ]
    build_cmd = [
        sys.executable, os.path.join(SCRIPT_DIR, "build_data_atlas.py"),
    ]
    for cmd in (search_cmd, build_cmd):
        proc = subprocess.run(cmd, cwd=REPO_ROOT)
        if proc.returncode != 0:
            return proc.returncode
    return 0


def print_cron() -> int:
    print("# weekly HF Parquet crawl + atlas rebuild")
    print(f"0 3 * * 0 cd {REPO_ROOT} && python3 scripts/data_cron.py --weekly-crawl >> /tmp/wubu_data_cron.log 2>&1")
    print("# daily measured per-domain BPC table into docs/NOW.md")
    print(f"10 3 * * * cd {REPO_ROOT} && python3 scripts/data_cron.py --daily-bpc >> /tmp/wubu_data_cron.log 2>&1")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekly-crawl", action="store_true")
    parser.add_argument("--daily-bpc", action="store_true")
    parser.add_argument("--print-cron", action="store_true")
    parser.add_argument("--bpc-file", default="obj/gate/domain_bpc.json")
    parser.add_argument("--atlas", default="data/atlas/atlas.json")
    parser.add_argument("--now-doc", default="docs/NOW.md")
    parser.add_argument("--limit-per-domain", type=int, default=5)
    args = parser.parse_args()

    if args.print_cron:
        return print_cron()
    if args.weekly_crawl:
        return run_weekly_crawl(args)
    if args.daily_bpc:
        bpc_path = args.bpc_file
        if not os.path.isabs(bpc_path) and not os.path.exists(bpc_path):
            bpc_path = os.path.join(REPO_ROOT, args.bpc_file)
        domain_bpc = load_domain_bpc(bpc_path)
        if not domain_bpc:
            print(json.dumps({"daily_bpc": "skipped", "reason": "no_measurement_artifact",
                              "artifact": args.bpc_file}, sort_keys=True))
            return 0
        block = render_table(domain_bpc, os.path.join(REPO_ROOT, args.atlas))
        changed = update_now(os.path.join(REPO_ROOT, args.now_doc), block)
        print(json.dumps({"daily_bpc": "updated" if changed else "unchanged",
                          "domains": len(domain_bpc)}, sort_keys=True))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
