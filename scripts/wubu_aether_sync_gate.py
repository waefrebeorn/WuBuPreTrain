#!/usr/bin/env python3
"""WuBu Gate AE: AetherHub multi-pool sync + Omni curation aggregated gate.

Executes:
  1. the C ``test_aether_sync`` harness (DiLoCo outer momentum, geodesic
     absorption, heterogeneity, drop/join, donor merge),
  2. the ``wubu_omni_curator_pipeline.py`` curation pipeline (SemDeDup,
     classifier quality filter, multimodal metadata, SDG, D10/D11/D12 sniff
     scoreboard before/after),
  3. the AetherHub manifest + validation-stamp contract (config-only, no
     endpoints or secrets).

Every numeric gate is strict and fail-closed: a missing or non-finite metric
fails the gate, and planted-failing fixtures prove the evaluator rejects each
violation class.  All thresholds come from CLI/config arguments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "wubu.aether_sync.gate/1"
SYNC_SCHEMA = "wubu.aether_sync_gate_report/1"
CURATION_SCHEMA = "wubu.omni_curator_report/1"
MARKER = "AETHER_SYNC_GATE_JSON "
SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)
REQUIRED_SYNC_METRICS = (
    "pools", "inner_steps", "comms_reduction", "diloco_bytes_per_token",
    "sync_bytes_per_token", "diloco_bpc", "sync_bpc", "bpc_parity",
    "equal_speed_bpc", "hetero_bpc", "hetero_gap", "absorb_bpc_before",
    "absorb_bpc_after", "absorb_bpc_delta", "absorb_max_bn2", "absorb_donors",
    "dropped_rounds", "resumed_pools", "stalled_rounds", "max_bn2", "finite",
)


def _finite(value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def _parse_marker(text: str, marker: str):
    for line in text.splitlines():
        idx = line.find(marker)
        if idx < 0:
            continue
        payload = line[idx + len(marker):].strip()
        try:
            return _strict_loads(payload)
        except ValueError:
            continue
    return None


def _sanitizer_hit(text: str):
    for item in SANITIZER_MARKERS:
        if item in text:
            return item
    return None


def _load_curator_module(path: Path):
    spec = importlib.util.spec_from_file_location("wubu_curator_gate_mod", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load curator module: %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _evaluate_sync(metrics: dict, cfg: dict) -> list[str]:
    problems = []
    for key in REQUIRED_SYNC_METRICS:
        if key not in metrics:
            problems.append("sync: missing metric %s" % key)
        elif key not in ("pools", "inner_steps", "absorb_donors",
                         "dropped_rounds", "resumed_pools", "stalled_rounds",
                         "finite") and not _finite(metrics[key]):
            problems.append("sync: non-finite metric %s" % key)
    if problems:
        return problems
    if metrics.get("finite") is not True:
        problems.append("sync: finite flag is not true")
    if int(metrics["pools"]) != cfg["pools"]:
        problems.append("sync: pools %s != %d" % (metrics["pools"], cfg["pools"]))
    if int(metrics["inner_steps"]) != cfg["inner_steps"]:
        problems.append("sync: inner_steps %s != %d" % (
            metrics["inner_steps"], cfg["inner_steps"]))
    if int(metrics["absorb_donors"]) != cfg["donors"]:
        problems.append("sync: absorb_donors %s != %d" % (
            metrics["absorb_donors"], cfg["donors"]))
    if float(metrics["comms_reduction"]) < cfg["min_comms_reduction"]:
        problems.append("sync: comms_reduction %.4f < %.4f" % (
            float(metrics["comms_reduction"]), cfg["min_comms_reduction"]))
    if float(metrics["bpc_parity"]) > cfg["max_bpc_parity"]:
        problems.append("sync: bpc_parity %.6f > %.6f" % (
            float(metrics["bpc_parity"]), cfg["max_bpc_parity"]))
    if float(metrics["hetero_gap"]) > cfg["max_bpc_parity"]:
        problems.append("sync: hetero_gap %.6f > %.6f" % (
            float(metrics["hetero_gap"]), cfg["max_bpc_parity"]))
    if float(metrics["absorb_bpc_delta"]) > cfg["max_merge_bpc_delta"]:
        problems.append("sync: absorb_bpc_delta %.6f > %.6f" % (
            float(metrics["absorb_bpc_delta"]), cfg["max_merge_bpc_delta"]))
    for key in ("max_bn2", "absorb_max_bn2"):
        if float(metrics[key]) > cfg["bn2_max"]:
            problems.append("sync: %s %.6f > %.6f" % (
                key, float(metrics[key]), cfg["bn2_max"]))
    for key, minimum in (("dropped_rounds", 1), ("resumed_pools", 1)):
        if int(metrics[key]) < minimum:
            problems.append("sync: %s %s < %d" % (key, metrics[key], minimum))
    if int(metrics["stalled_rounds"]) != 0:
        problems.append("sync: stalled_rounds %s != 0" % metrics["stalled_rounds"])
    return problems


def _evaluate_curation(report: dict, cfg: dict) -> list[str]:
    problems = []
    if report.get("schema") != CURATION_SCHEMA:
        problems.append("curation: unexpected schema %r" % report.get("schema"))
    m = report.get("metrics") or {}
    dedup = m.get("dedup") or {}
    for key, low in (("removed_pct", cfg["min_dedup_removed_pct"]),
                     ("recall", cfg["dedup_min_recall"])):
        val = dedup.get(key)
        if not _finite(val):
            problems.append("curation: missing/non-finite dedup.%s" % key)
        elif float(val) < low:
            problems.append("curation: dedup.%s %.4f < %.4f" % (key, float(val), low))
    fpr = dedup.get("false_positive_rate")
    if not _finite(fpr):
        problems.append("curation: missing/non-finite dedup.false_positive_rate")
    elif float(fpr) > cfg["dedup_max_fpr"]:
        problems.append("curation: dedup.false_positive_rate %.4f > %.4f" % (
            float(fpr), cfg["dedup_max_fpr"]))

    clf = m.get("classifier") or {}
    for key, op, threshold in (
        ("lowq_rejected_pct", ">=", cfg["min_lowq_rejected_pct"]),
        ("highq_retained_pct", ">=", cfg["min_highq_retained_pct"]),
    ):
        val = clf.get(key)
        if not _finite(val):
            problems.append("curation: missing/non-finite classifier.%s" % key)
        elif float(val) < threshold:
            problems.append("curation: classifier.%s %.4f < %.4f" % (
                key, float(val), threshold))

    mm = m.get("multimodal") or {}
    if mm.get("ok") is not True:
        problems.append("curation: multimodal curation not ok: %s" %
                        (mm.get("problems") or "missing ok flag"))
    payload = report.get("multimodal_payload") or {}
    required_fields = (
        ("images", "aesthetic_score"),
        ("videos", "scene_segments"),
        ("videos", "boundaries"),
        ("audios", "snr_db"),
        ("audios", "speaker_count"),
    )
    for group, field in required_fields:
        rows = payload.get(group) or []
        if not rows:
            problems.append("curation: multimodal.%s is empty" % group)
            continue
        for row in rows:
            if field not in row or row[field] is None:
                problems.append("curation: multimodal.%s.%s missing" % (group, field))
                break
            value = row[field]
            if field == "boundaries":
                if not isinstance(value, list) or any(
                        not _finite(x) for x in value):
                    problems.append("curation: multimodal.%s.%s invalid" % (group, field))
                    break
            elif not _finite(value):
                problems.append("curation: multimodal.%s.%s non-finite" % (group, field))
                break

    sdg = m.get("sdg") or {}
    for key in ("rows", "duplicate_prompts", "invalid_verifications"):
        if not _finite(sdg.get(key)):
            problems.append("curation: missing/non-finite sdg.%s" % key)
    if all(_finite(sdg.get(k)) for k in ("rows", "duplicate_prompts",
                                         "invalid_verifications")):
        if int(sdg["rows"]) < cfg["min_sdg_rows"]:
            problems.append("curation: sdg.rows %d < %d" % (
                int(sdg["rows"]), cfg["min_sdg_rows"]))
        if int(sdg["duplicate_prompts"]) != 0:
            problems.append("curation: sdg.duplicate_prompts != 0")
        if int(sdg["invalid_verifications"]) != 0:
            problems.append("curation: sdg.invalid_verifications != 0")

    sniff = m.get("sniff") or {}
    deltas = sniff.get("deltas_pp") or {}
    for charge in ("D10", "D11", "D12"):
        if not _finite(deltas.get(charge)):
            problems.append("curation: missing/non-finite sniff delta %s" % charge)
    if all(_finite(deltas.get(c)) for c in ("D10", "D11", "D12")):
        if max(float(deltas[c]) for c in ("D10", "D11", "D12")) < cfg["min_sniff_gain_pp"]:
            problems.append("curation: no sniff charge gained >= %.4f pp" %
                            cfg["min_sniff_gain_pp"])
        if min(float(deltas[c]) for c in ("D10", "D11", "D12")) < -cfg["max_sniff_regress_pp"]:
            problems.append("curation: sniff charge regressed > %.4f pp" %
                            cfg["max_sniff_regress_pp"])
    return problems


def _self_test_evaluator(sync_metrics: dict, curation_report: dict, cfg: dict):
    """Plant failing mutations and confirm the evaluators reject every one."""
    failures = []
    sync_cases = []

    m = copy.deepcopy(sync_metrics)
    m["comms_reduction"] = max(0.0, cfg["min_comms_reduction"] * 0.5)
    sync_cases.append(("comms_reduction", m, "comms_reduction"))

    m = copy.deepcopy(sync_metrics)
    m["bpc_parity"] = cfg["max_bpc_parity"] * 2.0 + 1e-3
    sync_cases.append(("bpc_parity", m, "bpc_parity"))

    m = copy.deepcopy(sync_metrics)
    m["hetero_gap"] = cfg["max_bpc_parity"] * 2.0 + 1e-3
    sync_cases.append(("hetero_gap", m, "hetero_gap"))

    m = copy.deepcopy(sync_metrics)
    m["absorb_bpc_delta"] = cfg["max_merge_bpc_delta"] * 2.0 + 1e-3
    sync_cases.append(("absorb_bpc_delta", m, "absorb_bpc_delta"))

    m = copy.deepcopy(sync_metrics)
    m["max_bn2"] = cfg["bn2_max"] + 0.01
    sync_cases.append(("max_bn2", m, "max_bn2"))

    m = copy.deepcopy(sync_metrics)
    m["stalled_rounds"] = 1
    sync_cases.append(("stalled_rounds", m, "stalled_rounds"))

    m = copy.deepcopy(sync_metrics)
    del m["comms_reduction"]
    sync_cases.append(("missing_metric", m, "missing metric"))

    m = copy.deepcopy(sync_metrics)
    m["comms_reduction"] = float("nan")
    sync_cases.append(("non_finite", m, "non-finite"))

    for label, mutated, needle in sync_cases:
        got = _evaluate_sync(mutated, cfg)
        if not any(needle in p for p in got):
            failures.append("sync planted fixture not rejected: %s (%s)" % (label, got))

    cur_cases = []

    m = copy.deepcopy(curation_report)
    m["metrics"]["dedup"]["recall"] = 0.1
    cur_cases.append(("dedup_recall", m, "dedup.recall"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["dedup"]["false_positive_rate"] = 0.9
    cur_cases.append(("dedup_fpr", m, "dedup.false_positive_rate"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["classifier"]["lowq_rejected_pct"] = 1.0
    cur_cases.append(("lowq_rejected", m, "lowq_rejected_pct"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["classifier"]["highq_retained_pct"] = 1.0
    cur_cases.append(("highq_retained", m, "highq_retained_pct"))

    m = copy.deepcopy(curation_report)
    m["multimodal_payload"]["images"][0].pop("aesthetic_score", None)
    cur_cases.append(("multimodal_missing", m, "aesthetic_score"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["sdg"]["duplicate_prompts"] = 1
    cur_cases.append(("sdg_duplicate", m, "duplicate_prompts"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["sdg"]["invalid_verifications"] = 1
    cur_cases.append(("sdg_invalid", m, "invalid_verifications"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["sniff"]["deltas_pp"] = {"D10": 0.0, "D11": 0.0, "D12": 0.0}
    cur_cases.append(("sniff_no_gain", m, "gained"))

    m = copy.deepcopy(curation_report)
    m["metrics"]["sniff"]["deltas_pp"]["D12"] = -100.0
    cur_cases.append(("sniff_regression", m, "regressed"))

    for label, mutated, needle in cur_cases:
        got = _evaluate_curation(mutated, cfg)
        if not any(needle in p for p in got):
            failures.append("curation planted fixture not rejected: %s (%s)" % (
                label, got))
    return failures


def _builtin_self_test(cfg: dict) -> dict:
    """Offline evaluator contract test that needs no C binary or curator."""
    sync_valid = {
        "pools": cfg["pools"],
        "inner_steps": cfg["inner_steps"],
        "comms_reduction": max(cfg["min_comms_reduction"] * 2.0, 1.0),
        "diloco_bytes_per_token": 0.0,
        "sync_bytes_per_token": 0.0,
        "diloco_bpc": 0.0,
        "sync_bpc": 0.0,
        "bpc_parity": 0.0,
        "equal_speed_bpc": 0.0,
        "hetero_bpc": 0.0,
        "hetero_gap": 0.0,
        "absorb_bpc_before": 0.0,
        "absorb_bpc_after": 0.0,
        "absorb_bpc_delta": 0.0,
        "absorb_max_bn2": 0.0,
        "absorb_donors": cfg["donors"],
        "dropped_rounds": 1,
        "resumed_pools": 1,
        "stalled_rounds": 0,
        "max_bn2": 0.0,
        "finite": True,
    }
    curation_valid = {
        "schema": CURATION_SCHEMA,
        "metrics": {
            "dedup": {
                "removed_pct": cfg["min_dedup_removed_pct"] + 1.0,
                "recall": min(1.0, cfg["dedup_min_recall"] + 0.05),
                "false_positive_rate": 0.0,
            },
            "classifier": {
                "lowq_rejected_pct": min(100.0, cfg["min_lowq_rejected_pct"]),
                "highq_retained_pct": min(100.0, cfg["min_highq_retained_pct"]),
            },
            "multimodal": {"ok": True},
            "sdg": {
                "rows": max(cfg["min_sdg_rows"], 1),
                "duplicate_prompts": 0,
                "invalid_verifications": 0,
            },
            "sniff": {"deltas_pp": {
                "D10": cfg["min_sniff_gain_pp"] + 0.5,
                "D11": cfg["min_sniff_gain_pp"] + 0.5,
                "D12": cfg["min_sniff_gain_pp"] + 0.5,
            }},
        },
        "multimodal_payload": {
            "images": [{"aesthetic_score": 0.5}],
            "videos": [{"scene_segments": 1, "boundaries": [0.0, 1.0]}],
            "audios": [{"snr_db": 10.0, "speaker_count": 1}],
        },
    }
    failures = list(_evaluate_sync(sync_valid, cfg))
    failures += list(_evaluate_curation(curation_valid, cfg))
    failures += _self_test_evaluator(sync_valid, curation_valid, cfg)
    try:
        _strict_loads('{"value": NaN}')
        failures.append("non-finite JSON constant was accepted")
    except ValueError:
        pass
    return {
        "schema": "wubu.aether_sync.self_test/1",
        "passed": not failures,
        "failures": failures,
        "config": cfg,
    }


def _git_commit(root: Path):
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _write_manifest(state_dir: Path, cfg: dict, pools_manifest: list) -> dict:
    payload = {
        "schema": "wubu.aether_sync.manifest/1",
        "pools": pools_manifest,
        "config": cfg,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    payload["manifest_sha256"] = digest
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "aether_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _write_stamp(state_dir: Path, root: Path, manifest_digest: str) -> dict:
    commit = _git_commit(root)
    stamp = {
        "validated": True,
        "commit": commit,
        "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate": "STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh",
        "manifest_sha256": manifest_digest,
    }
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "validated.stamp").write_text(
        json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stamp


def _validate_stamp(state_dir: Path, root: Path, manifest_digest: str) -> tuple[bool, str]:
    stamp_path = state_dir / "validated.stamp"
    if not stamp_path.is_file():
        return False, "missing validation stamp %s" % stamp_path
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, "unreadable validation stamp: %s" % exc
    if not isinstance(stamp, dict) or stamp.get("validated") is not True:
        return False, "validation stamp does not record a passing gate"
    commit = _git_commit(root)
    if commit and stamp.get("commit") and stamp["commit"] != commit:
        return False, "validation stamp commit does not match HEAD"
    if stamp.get("manifest_sha256") != manifest_digest:
        return False, "validation stamp manifest digest mismatch"
    if not str(stamp.get("gate") or "").strip():
        return False, "validation stamp missing gate provenance"
    return True, "valid"


def _run_sync(binary: str, cfg: dict, json_out: Path, timeout: int):
    cmd = [
        binary, "--gate",
        "--pools", str(cfg["pools"]),
        "--inner-steps", str(cfg["inner_steps"]),
        "--donors", str(cfg["donors"]),
        "--rounds", str(cfg["rounds"]),
        "--seed", str(cfg["seed"]),
        "--max-bn2", repr(cfg["bn2_max"]),
        "--speed-spread", repr(cfg["speed_spread"]),
        "--json-out", str(json_out),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, {"error": str(exc)}
    out = proc.stdout
    err = proc.stderr
    if proc.returncode != 0:
        return None, {"error": "sync binary rc=%d" % proc.returncode,
                      "stderr_tail": err[-2000:]}
    hit = _sanitizer_hit(out + "\n" + err)
    if hit:
        return None, {"error": "sanitizer finding: %s" % hit}
    report = _parse_marker(out, MARKER)
    if report is None and json_out.is_file():
        try:
            report = _strict_loads(json_out.read_text(encoding="utf-8"))
        except ValueError:
            report = None
    if report is None:
        return None, {"error": "no AETHER_SYNC_GATE_JSON report emitted"}
    if report.get("schema") != SYNC_SCHEMA:
        return None, {"error": "unexpected sync report schema: %r" %
                      report.get("schema")}
    return report, None


def _run_curator(curator: str, cfg: dict, out: Path, timeout: int):
    cmd = [
        sys.executable, curator,
        "--seed", str(cfg["seed"]),
        "--seed-b", str(cfg["seed_b"]),
        "--device", cfg["device"],
        "--out", str(out),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, {"error": str(exc)}
    if proc.returncode != 0:
        return None, {"error": "curator rc=%d" % proc.returncode,
                      "stderr_tail": proc.stderr[-2000:]}
    hit = _sanitizer_hit(proc.stdout + "\n" + proc.stderr)
    if hit:
        return None, {"error": "sanitizer finding: %s" % hit}
    try:
        report = _strict_loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, {"error": "cannot read curation report: %s" % exc}
    if report.get("schema") != CURATION_SCHEMA:
        return None, {"error": "unexpected curation schema: %r" %
                      report.get("schema")}
    return report, None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="WuBu Gate AE AetherHub sync + Omni curation")
    p.add_argument("--binary", default="./test_aether_sync")
    p.add_argument("--curator", default="scripts/wubu_omni_curator_pipeline.py")
    p.add_argument("--sniff", default="scripts/wubu_sniff_tests.py")
    p.add_argument("--pools", type=int, default=8)
    p.add_argument("--inner-steps", type=int, default=100)
    p.add_argument("--donors", type=int, default=3)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--seed-b", type=int, default=20261227)
    p.add_argument("--device", default="cpu")
    p.add_argument("--speed-spread", type=float, default=4.0)
    p.add_argument("--min-comms-reduction", type=float, default=10.0)
    p.add_argument("--max-bpc-parity", type=float, default=0.02)
    p.add_argument("--max-merge-bpc-delta", type=float, default=0.03)
    p.add_argument("--bn2-max", type=float, default=0.80)
    p.add_argument("--min-dedup-removed-pct", type=float, default=15.0)
    p.add_argument("--dedup-min-recall", type=float, default=0.90)
    p.add_argument("--dedup-max-fpr", type=float, default=0.05)
    p.add_argument("--min-lowq-rejected-pct", type=float, default=80.0)
    p.add_argument("--min-highq-retained-pct", type=float, default=95.0)
    p.add_argument("--min-sdg-rows", type=int, default=64)
    p.add_argument("--min-sniff-gain-pp", type=float, default=1.0)
    p.add_argument("--max-sniff-regress-pp", type=float, default=0.5)
    p.add_argument("--state-dir", default="")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--json-out", default="")
    p.add_argument("--self-test", action="store_true",
                   help="run the offline evaluator/planted-failure contract test")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    cfg = {
        "pools": args.pools,
        "inner_steps": args.inner_steps,
        "donors": args.donors,
        "rounds": args.rounds,
        "seed": args.seed,
        "seed_b": args.seed_b,
        "device": args.device,
        "speed_spread": args.speed_spread,
        "min_comms_reduction": args.min_comms_reduction,
        "max_bpc_parity": args.max_bpc_parity,
        "max_merge_bpc_delta": args.max_merge_bpc_delta,
        "bn2_max": args.bn2_max,
        "min_dedup_removed_pct": args.min_dedup_removed_pct,
        "dedup_min_recall": args.dedup_min_recall,
        "dedup_max_fpr": args.dedup_max_fpr,
        "min_lowq_rejected_pct": args.min_lowq_rejected_pct,
        "min_highq_retained_pct": args.min_highq_retained_pct,
        "min_sdg_rows": args.min_sdg_rows,
        "min_sniff_gain_pp": args.min_sniff_gain_pp,
        "max_sniff_regress_pp": args.max_sniff_regress_pp,
    }
    if args.self_test:
        result = _builtin_self_test(cfg)
        text = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0 if result["passed"] else 1
    violations = []
    checks = []
    sync_report = None
    curation_report = None
    fixture_results = {}
    artifacts_text = []
    workdir = Path(tempfile.mkdtemp(prefix="wubu_aether_gate_"))
    try:
        binary = Path(args.binary).resolve()
        curator = Path(args.curator).resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            violations.append("sync binary missing or not executable: %s" % binary)
        if not curator.is_file():
            violations.append("curator script missing: %s" % curator)
        sniff = Path(args.sniff)
        if not sniff.is_file():
            sniff = root / args.sniff
        if not sniff.is_file():
            violations.append("sniff script missing: %s" % sniff)

        if not violations:
            sync_report, err = _run_sync(str(binary), cfg, workdir / "sync.json",
                                         args.timeout)
            if err is not None:
                violations.append(err.get("error", "sync run failed"))
            else:
                artifacts_text.append(json.dumps(sync_report, sort_keys=True))
                violations.extend(_evaluate_sync(sync_report.get("metrics") or {}, cfg))

        if not violations:
            curation_report, err = _run_curator(str(curator), cfg,
                                                workdir / "curation.json",
                                                args.timeout)
            if err is not None:
                violations.append(err.get("error", "curation run failed"))
            else:
                artifacts_text.append(json.dumps(curation_report, sort_keys=True))
                violations.extend(_evaluate_curation(curation_report, cfg))

        if sync_report is not None and curation_report is not None:
            fixture_results["planted_failures"] = _self_test_evaluator(
                sync_report.get("metrics") or {}, curation_report, cfg)
            if fixture_results["planted_failures"]:
                violations.extend(fixture_results["planted_failures"])

        # Manifest + validation stamp contract (config only, no endpoints).
        pools_manifest = [
            {"id": "pool_%02d" % i, "weight": 1.0,
             "speed_scale": max(0.25, 1.0 - 0.75 * i / max(1, cfg["pools"] - 1))}
            for i in range(cfg["pools"])
        ]
        state_dir = Path(args.state_dir) if args.state_dir else workdir / "state"
        manifest = _write_manifest(state_dir, cfg, pools_manifest)
        stamp_ok, stamp_reason = (False, "not written")
        if not violations:
            _write_stamp(state_dir, root, manifest["manifest_sha256"])
            stamp_ok, stamp_reason = _validate_stamp(
                state_dir, root, manifest["manifest_sha256"])
            if not stamp_ok:
                violations.append("validation stamp invalid: %s" % stamp_reason)
        checks.append({"name": "validation_stamp", "passed": bool(stamp_ok),
                       "detail": stamp_reason})

        # Secret / credential leak scan across every produced artifact.
        secrets = []
        for text in artifacts_text:
            secrets.extend(_load_curator_module(curator).scan_for_secrets(text))
        if secrets:
            violations.append("secret/credential leak detected: %s" %
                              ",".join(sorted(set(secrets))))
        checks.append({"name": "secret_scan", "passed": not secrets,
                       "detail": "leaks=%d" % len(set(secrets))})

        fixture_results["secret_pattern_planted"] = bool(
            _load_curator_module(curator).scan_for_secrets(
                "api_key = 'abcdefghijklmnop0123'"))
        if not fixture_results["secret_pattern_planted"]:
            violations.append("planted fixture not rejected: secret pattern")

        for v in violations:
            checks.append({"name": "violation", "passed": False, "detail": v})

        metrics_block = {
            "sync": (sync_report or {}).get("metrics") or {},
            "curation": (curation_report or {}).get("metrics") or {},
            "sniff": ((curation_report or {}).get("metrics") or {}).get("sniff") or {},
            "secret_leaks": len(set(secrets)),
            "validation_stamp_valid": bool(stamp_ok),
        }
        sync_fixtures = (sync_report or {}).get("fixtures") or {}
        fixture_results.update({"sync_" + k: bool(v) for k, v in sync_fixtures.items()})
        for key, value in sync_fixtures.items():
            if value is not True:
                violations.append("sync planted fixture not rejected: %s" % key)
        fixture_results["validation_stamp_planted_bad"] = not _validate_stamp(
            state_dir, root, "0" * 64)[0]
        if not fixture_results["validation_stamp_planted_bad"]:
            violations.append("planted fixture not rejected: bad validation stamp")

        passed = not violations
        result = {
            "schema": SCHEMA,
            "passed": passed,
            "config": cfg,
            "metrics": metrics_block,
            "checks": checks,
            "violations": violations,
            "fixtures": fixture_results,
            "manifest": {
                "state_dir": str(state_dir),
                "manifest_sha256": manifest["manifest_sha256"],
                "pools": len(pools_manifest),
            },
            "provenance": {
                "binary": str(binary),
                "curator": str(curator),
                "sniff": str(sniff),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                               time.gmtime()),
            },
        }
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0 if passed else 1
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
