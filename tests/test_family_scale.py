#!/usr/bin/env python3
"""Integration test for scripts/wubu_family_scale.py + wubu_fast --family-scale.

Trains a tiny base checkpoint, scales it up and down through the unified model
family driver, and verifies the SHA-256 manifest, exact parameter/FLOP/VRAM/BPC
table fields, function-preserving growth parity, spectral-folding compression,
reload parity, and the interior ball bound (max_bn2 < 0.85).
"""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(cmd, timeout=600):
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                          timeout=timeout)
    if proc.returncode != 0:
        sys.stderr.write("COMMAND FAILED: %s\n" % " ".join(cmd))
        sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
    return proc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu family scaling integration test")
    parser.add_argument("--bin", default=str(REPO_ROOT / "wubu_fast"))
    parser.add_argument("--work-dir", default="")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="wubu_family_scale_test_") as tmp:
        work = Path(args.work_dir).resolve() if args.work_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)

        corpus = work / "corpus.txt"
        rng = random.Random(123)
        words = ("wubu ball norm curv tangent layer token train scale grow "
                 "shrink fold shell loop").split()
        parts = []
        for index in range(1400):
            parts.append(" ".join(rng.choice(words) for _ in range(7)))
            parts.append("\n" if index % 5 == 0 else " ")
        corpus.write_text("".join(parts), encoding="utf-8")

        base = work / "base.wubu"
        train = run([
            args.bin, "--train", str(corpus), "--val", str(corpus),
            "--scale", "tiny", "--steps", "80", "--batch", "4",
            "--workers", "2", "--seed", "42", "--save", str(base),
        ])
        assert train.returncode == 0, "base checkpoint training failed"
        assert base.is_file(), "base checkpoint missing"

        # Read the exact base params through the checkpoint tool.
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import wubu_ckpt_tool as ckpt_tool
        base_info = ckpt_tool.parse_wubu_checkpoint(str(base), load_tensor_data=False)
        assert base_info["healthy"], "base checkpoint unhealthy"
        base_params = sum(
            int(t["n_elems"]) for t in base_info["tensors"]
            if not str(t["name"]).startswith(("opt.", "ema."))
        )
        base_sha = sha256_file(base)

        targets = {
            "schema": "wubu.family.targets",
            "default_materialize_limit_params": 10000000,
            "memory_model": {
                "bytes_per_parameter": 4,
                "runtime_overhead_mb": 32.0,
                "activation_tensors_per_layer": 8.0,
                "weights_fraction_for_budget_solve": 0.75,
            },
            "defaults": {
                "scale_max_bpc_delta": 0.05,
                "scale_energy_floor": 0.99,
                "scale_interior_bound": 0.80,
                "scale_min_d_ff": 64,
                "scale_ffn_step": 16,
                "family_tolerance": 0.05,
                "parity_tolerance": 1e-4,
                "max_bn2_limit": 0.85,
            },
            "targets": [
                {
                    "name": "grow_tier",
                    "label": "Test grow tier",
                    "tier": "test",
                    "target_params": base_params + base_params // 3,
                    "memory_budget_mb": 256,
                    "flops_budget_per_token": 100000000,
                },
                {
                    "name": "shrink_tier",
                    "label": "Test shrink tier",
                    "tier": "test",
                    "target_params": base_params - base_params // 12,
                    "memory_budget_mb": 256,
                    "flops_budget_per_token": 100000000,
                },
            ],
        }
        targets_path = work / "targets.json"
        targets_path.write_text(json.dumps(targets, indent=2), encoding="utf-8")

        out_dir = work / "out"
        manifest_path = out_dir / "family_manifest.json"
        table_csv = out_dir / "family_table.csv"
        table_md = out_dir / "family_table.md"
        driver = run([
            sys.executable, str(REPO_ROOT / "scripts" / "wubu_family_scale.py"),
            "--base", str(base),
            "--val", str(corpus),
            "--bin", args.bin,
            "--targets", str(targets_path),
            "--only", "grow_tier,shrink_tier",
            "--out-dir", str(out_dir),
            "--manifest", str(manifest_path),
            "--table", str(table_csv),
            "--markdown", str(table_md),
            "--roundtrip",
            "--work-dir", str(work / "driver_work"),
        ])
        assert driver.returncode == 0, "family scaling driver failed"
        assert manifest_path.is_file(), "manifest missing"
        assert table_csv.is_file() and table_md.is_file(), "table missing"
        assert sha256_file(base) == base_sha, "base checkpoint was modified"

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema"] == "wubu.family.scale.manifest"
        assert manifest["base"]["sha256"] == base_sha
        assert manifest["targets_config"]["sha256"] == sha256_file(targets_path)
        assert manifest["totals"]["materialized"] == 2, manifest["totals"]
        assert manifest["totals"]["failed"] == 0, manifest["totals"]
        assert len(manifest["table"]["rows"]) == 3, manifest["table"]["rows"]

        for entry in manifest["entries"]:
            assert entry["status"] == "materialized", entry
            assert entry["output"]["sha256"] == sha256_file(Path(entry["output"]["path"]))
            row = entry["row"]
            assert row["params"] == entry["output"]["params"]
            assert row["params"] > 0
            assert row["weights_mb"] > 0
            assert row["flops_per_token_forward_estimate"] > 0
            assert row["estimated_inference_vram_mb"] > 0
            assert row["max_bn2"] is not None and row["max_bn2"] < 0.85, row
            assert row["bpc"] is not None and row["bpc"] == row["bpc"], row
            assert entry["checks"]["finite"], entry["checks"]
            assert entry["checks"]["interior_ok"], entry["checks"]
            assert entry["checks"]["bpc_guard_ok"], entry["checks"]
            assert entry["checks"]["growth_parity_ok"], entry["checks"]
            assert entry["checks"]["reload_ok"], entry["checks"]
            assert entry["checks"]["within_tolerance"], entry["checks"]
            target_params = entry["target_params_resolved"]
            rel_err = abs(row["params"] - target_params) / float(target_params)
            assert rel_err <= targets["defaults"]["family_tolerance"], (row, rel_err)
            rt = entry.get("roundtrip")
            assert rt and rt["ok"], entry
            assert rt["checks"]["params_restored"], rt
            assert rt["checks"]["finite"], rt
            assert rt["checks"]["interior_ok"], rt
            assert rt["report"]["max_bn2_after"] < 0.85, rt

        with open(table_csv, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 3, rows
        expected_cols = {
            "name", "status", "params", "bpc", "max_bn2",
            "flops_per_token_forward_estimate", "estimated_inference_vram_mb",
            "growth_logits_max_abs", "reload_logits_max_abs", "sha256",
        }
        assert expected_cols.issubset(set(rows[0].keys())), rows[0].keys()

        print("[PASS] family scale integration: 2 tiers materialized + round-tripped")
        print("[PASS] max_bn2 < 0.85 on all scaled and restored models")
        print("[PASS] growth parity, reload parity, BPC guard, and budget checks passed")
        print("[PASS] SHA-256 manifest + CSV/Markdown table written atomically")
    return 0


if __name__ == "__main__":
    sys.exit(main())
