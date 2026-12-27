#!/usr/bin/env python3
"""Gate S proof board for the HF Parquet mega-catalog charges (D32/D33/D34).

The canonical three-role board lives in ``scripts/wubu_devils_advocate.py``.
This entry point validates the deterministic catalog proofs (text columns,
Parquet-footer row counts and the opt-in live stream/decontamination probe),
runs the canonical board to regenerate the docket, and fails loudly if any of
D32/D33/D34 is not upgraded to ``REBUTTED_WITH_PROOF``.

Usage:
  python3 scripts/devils_advocacy_board.py --audit-repo
  python3 scripts/devils_advocacy_board.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

GATE_S_CHARGES = ("D32", "D33", "D34")
DEFAULT_CATALOG = "research/hf_parquet_mega_2000.json"
DEFAULT_DOCKET = "research/devils_advocacy_docket.json"
DEFAULT_REPORT = "docs/DEVILS_ADVOCACY_REPORT.md"


def evaluate_catalog_proof(catalog: dict) -> dict:
    """Evaluate D32/D33/D34 evidence from the enriched catalog JSON."""
    entries = catalog.get("datasets", []) if isinstance(catalog, dict) else []
    proof = catalog.get("gate_s_proof", {}) if isinstance(catalog, dict) else {}
    if not isinstance(proof, dict):
        proof = {}
    d33 = proof.get("d33_row_counts", {})
    if not isinstance(d33, dict):
        d33 = {}
    d34 = proof.get("d34_live_probe", {})
    if not isinstance(d34, dict):
        d34 = {}
    try:
        min_rows = int(d33.get("s_tier_min_rows", 10) or 10)
    except (TypeError, ValueError):
        min_rows = 10
    n_entries = len(entries)
    missing_field = [e for e in entries if not (e.get("field") or e.get("text_column"))]
    missing_rows = [e for e in entries if not isinstance(e.get("num_rows"), int)]
    s_tier = [e for e in entries if str(e.get("quality_tier", "")).upper() == "S"]
    s_below = [e.get("dataset_id") for e in s_tier
               if isinstance(e.get("num_rows"), int) and e["num_rows"] < min_rows]
    s_missing = [e.get("dataset_id") for e in s_tier
                 if not isinstance(e.get("num_rows"), int)]
    duplicate_ids = n_entries - len({str(e.get("dataset_id") or "") for e in entries})
    try:
        live_bps = float(d34.get("bytes_per_sec") or 0.0)
    except (TypeError, ValueError):
        live_bps = 0.0
    try:
        rows_checked = int(d34.get("rows_checked") or 0)
    except (TypeError, ValueError):
        rows_checked = 0
    d32_ok = n_entries > 0 and not missing_field
    d33_ok = n_entries > 0 and not missing_rows and not s_below and not s_missing \
        and duplicate_ids == 0
    d34_ok = (
        str(d34.get("status") or "") == "measured"
        and live_bps > 0.0
        and int(d34.get("decontam_window") or 0) == 13
        and bool(d34.get("decontam_known_benchmark_detected"))
        and bool(d34.get("decontam_clean_text_passed"))
        and rows_checked > 0
    )
    return {
        "D32": {
            "rebutted": d32_ok,
            "n_entries": n_entries,
            "missing_text_field_schema": len(missing_field),
            "text_columns_resolved": n_entries - len(missing_field),
        },
        "D33": {
            "rebutted": d33_ok,
            "n_entries": n_entries,
            "missing_num_rows": len(missing_rows),
            "s_tier_count": len(s_tier),
            "s_tier_min_rows": min_rows,
            "s_tier_below_min_rows": len(s_below),
            "s_tier_missing_num_rows": len(s_missing),
            "duplicate_ids": duplicate_ids,
        },
        "D34": {
            "rebutted": d34_ok,
            "status": str(d34.get("status") or ""),
            "bytes_per_sec": live_bps,
            "rows_checked": rows_checked,
            "decontam_window": int(d34.get("decontam_window") or 0),
            "decontam_known_benchmark_detected": bool(
                d34.get("decontam_known_benchmark_detected")),
            "decontam_clean_text_passed": bool(d34.get("decontam_clean_text_passed")),
        },
    }


def _board_verdicts(docket_path: Path) -> dict:
    with docket_path.open("r", encoding="utf-8") as handle:
        docket = json.load(handle)
    verdicts = {}
    for charge in docket.get("charges", []):
        if charge.get("id") in GATE_S_CHARGES:
            verdicts[charge["id"]] = charge.get("judge_verdict")
    return verdicts


def run_board(repo_root: Path, catalog: str, docket: str, report: str,
              skip_board: bool) -> int:
    catalog_path = Path(catalog)
    if not catalog_path.is_absolute():
        catalog_path = repo_root / catalog_path
    with catalog_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    proof = evaluate_catalog_proof(payload)
    failed = [cid for cid in GATE_S_CHARGES if not proof[cid]["rebutted"]]
    if failed:
        print(json.dumps({"phase": "catalog_proof", "proof": proof, "failed": failed},
                         sort_keys=True), file=sys.stderr)
        return 1
    if not skip_board:
        board = repo_root / "scripts" / "wubu_devils_advocate.py"
        result = subprocess.run(
            [sys.executable, str(board), "--self-test", "--audit-repo",
             "--repo", str(repo_root), "--docket", docket, "--report", report],
            cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, check=False,
        )
        if result.returncode != 0:
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            return result.returncode
    docket_path = Path(docket)
    if not docket_path.is_absolute():
        docket_path = repo_root / docket_path
    if not docket_path.is_file():
        print(json.dumps({"phase": "docket", "error": "docket missing"}), file=sys.stderr)
        return 1
    verdicts = _board_verdicts(docket_path)
    not_upgraded = [cid for cid in GATE_S_CHARGES
                    if verdicts.get(cid) != "REBUTTED_WITH_PROOF"]
    if not_upgraded:
        print(json.dumps({"phase": "docket", "verdicts": verdicts,
                          "not_upgraded": not_upgraded}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps({"passed": True, "verdicts": verdicts, "proof": proof},
                     sort_keys=True))
    return 0


def _self_test(repo_root: Path) -> int:
    good = {
        "datasets": [
            {"dataset_id": "org/clean", "quality_tier": "S", "field": "text",
             "text_column": "text", "num_rows": 1000},
            {"dataset_id": "org/tiny", "quality_tier": "B", "field": "content",
             "text_column": "content", "num_rows": 4},
        ],
        "gate_s_proof": {
            "d32_text_columns": {"missing": 0, "resolved": 2},
            "d33_row_counts": {"s_tier_min_rows": 10,
                               "s_tier_below_min_rows": 0},
            "d34_live_probe": {
                "status": "measured", "bytes_per_sec": 12345.0,
                "rows_checked": 20, "decontam_window": 13,
                "decontam_known_benchmark_detected": True,
                "decontam_clean_text_passed": True,
            },
        },
    }
    proof = evaluate_catalog_proof(good)
    if not all(proof[cid]["rebutted"] for cid in GATE_S_CHARGES):
        print(json.dumps({"phase": "self_test", "proof": proof}, sort_keys=True))
        return 1
    bad = json.loads(json.dumps(good))
    bad["datasets"][0]["num_rows"] = 3
    bad["datasets"][1]["field"] = ""
    bad["datasets"][1]["text_column"] = ""
    bad["gate_s_proof"]["d34_live_probe"]["status"] = "skipped"
    bad_proof = evaluate_catalog_proof(bad)
    if any(bad_proof[cid]["rebutted"] for cid in GATE_S_CHARGES):
        print(json.dumps({"phase": "self_test_bad", "proof": bad_proof}, sort_keys=True))
        return 1
    print(json.dumps({"suite": "devils_advocacy_board_self_test",
                      "passed": True, "checks": 2}, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Gate S mega-catalog proof board")
    parser.add_argument("--repo", default=".", help="repository root")
    parser.add_argument("--catalog", default=DEFAULT_CATALOG, help="catalog JSON path")
    parser.add_argument("--docket", default=DEFAULT_DOCKET, help="docket JSON path")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="report markdown path")
    parser.add_argument("--audit-repo", action="store_true",
                        help="validate proofs and regenerate the canonical docket")
    parser.add_argument("--skip-board", action="store_true",
                        help="only validate recorded proofs without running the board")
    parser.add_argument("--self-test", action="store_true",
                        help="run offline self-test of the evidence evaluator")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo).resolve()
    if args.self_test:
        return _self_test(repo_root)
    if not args.audit_repo and not args.skip_board:
        parser.error("--audit-repo or --skip-board is required")
    return run_board(repo_root, args.catalog, args.docket, args.report, args.skip_board)


if __name__ == "__main__":
    raise SystemExit(main())
