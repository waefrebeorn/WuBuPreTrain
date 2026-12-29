#!/usr/bin/env bash
# WuBu Safety Checklist Self-Check.
#
# The gate list is no longer hardcoded: it is read from the single manifest
# owned by scripts/check_all_headers.sh (--manifest), and that manifest is in
# turn verified against include/wubu_*.h and the gate ids emitted by
# scripts/wubu_regression_eval.sh. Every run can emit a compact JSON summary
# and a replayable archive (source/binary hashes, seeds, gate results).
#
# Modes:
#   (default)          run every manifest safety gate, print checklist summary
#   --json             emit a compact machine-readable result document
#   --list             list gateway ids from the manifest
#   --self-test        malformed-fixture / validator / timeout self-test
#   --archive PATH     write a replayable run archive
#   --replay PATH      re-run gates from an archive and compare statuses
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export WUBU_REPO_ROOT="$ROOT_DIR"
cd "$ROOT_DIR"

exec python3 - "$@" <<'WUBU_SAFETY_GATE_PY'
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("WUBU_REPO_ROOT", os.getcwd())).resolve()
HEADER_SCRIPT = ROOT / "scripts" / "check_all_headers.sh"
REGRESSION_SCRIPT = ROOT / "scripts" / "wubu_regression_eval.sh"

SUMMARY_SCHEMA = "wubu-safety-gate-result"
ARCHIVE_SCHEMA = "wubu-safety-gate-archive"

EXIT_OK = 0
EXIT_GATE_FAILED = 1
EXIT_GATE_MANIFEST_DRIFT = 11
EXIT_REPLAY_MISMATCH = 12
EXIT_MALFORMED_INPUT = 14
EXIT_BUDGET_EXCEEDED = 15
EXIT_INVALID_CONFIG = 16

LOG_TAIL_BYTES = 4096

SAFETY_CONFIG_RANGES = {
    "jobs": (1, 1024),
    "gate_timeout_seconds": (1.0, 86400.0),
    "compile_timeout_seconds": (0.0, 3600.0),
    "artifact_budget_bytes": (1024, 1 << 30),
    "fuzz_max_length": (1, 100000),
    "seed": (0, (1 << 32) - 1),
    "stderr_tail_bytes": (128, 1 << 16),
    "log_tail_bytes": (128, 1 << 16),
    "history_max_entries": (1, 10000),
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def emit_error(code, message, **details):
    payload = {"schema": "wubu-gate-error", "ok": False, "error_code": code, "message": message}
    payload.update(details)
    sys.stderr.write(canonical(payload) + "\n")
    raise SystemExit(code)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def load_json_artifact(path):
    """Return (obj, error_code, message); error_code is 0 on success."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return None, EXIT_MALFORMED_INPUT, "cannot read artifact: %s" % exc
    if not raw.strip():
        return None, EXIT_MALFORMED_INPUT, "empty artifact"
    try:
        obj = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, EXIT_MALFORMED_INPUT, "corrupted JSON artifact: %s" % exc
    if not isinstance(obj, dict):
        return None, EXIT_MALFORMED_INPUT, "artifact root must be a JSON object"
    return obj, 0, ""


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


# ---------------------------------------------------------------------------
# Manifest loading + config
# ---------------------------------------------------------------------------

def load_manifest():
    try:
        proc = subprocess.run(
            [str(HEADER_SCRIPT), "--manifest"],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        emit_error(EXIT_MALFORMED_INPUT, "cannot run check_all_headers.sh: %s" % exc)
    if proc.returncode != 0:
        emit_error(EXIT_GATE_MANIFEST_DRIFT, "manifest unavailable",
                   stderr=proc.stderr[-LOG_TAIL_BYTES:], exit_code=proc.returncode)
    if not proc.stdout.strip():
        emit_error(EXIT_MALFORMED_INPUT, "manifest output is empty")
    try:
        obj = json.loads(proc.stdout, parse_constant=_reject_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        emit_error(EXIT_MALFORMED_INPUT, "manifest parse failed: %s" % exc)
    if not isinstance(obj, dict):
        emit_error(EXIT_MALFORMED_INPUT, "manifest must be a JSON object")
    for key in ("schema", "safety_gates", "regression_gates", "thresholds"):
        if key not in obj:
            emit_error(EXIT_MALFORMED_INPUT, "manifest missing key: %s" % key)
    gates = obj["safety_gates"]
    if not isinstance(gates, list) or not gates:
        emit_error(EXIT_MALFORMED_INPUT, "manifest safety_gates must be a non-empty list")
    ids = [g.get("id") for g in gates]
    if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
        emit_error(EXIT_MALFORMED_INPUT, "manifest safety gate ids must be unique non-empty strings")
    return obj


def resolve_config(args, manifest):
    thresholds = manifest.get("thresholds", {})
    cfg = {
        "jobs": thresholds.get("jobs", 4),
        "gate_timeout_seconds": thresholds.get("gate_timeout_seconds", 3600.0),
        "compile_timeout_seconds": thresholds.get("compile_timeout_seconds", 60.0),
        "artifact_budget_bytes": thresholds.get("artifact_budget_bytes", 50 * 1024 * 1024),
        "fuzz_max_length": thresholds.get("fuzz_max_length", 1000),
        "seed": thresholds.get("seed", 42),
        "stderr_tail_bytes": thresholds.get("stderr_tail_bytes", 2048),
        "log_tail_bytes": thresholds.get("log_tail_bytes", LOG_TAIL_BYTES),
        "history_max_entries": thresholds.get("history_max_entries", 128),
    }
    env_path = os.environ.get("WUBU_GATE_CONFIG", "").strip()
    if env_path:
        overrides, code, message = load_json_artifact(env_path)
        if code:
            emit_error(EXIT_INVALID_CONFIG, "WUBU_GATE_CONFIG: %s" % message)
        for key, value in overrides.items():
            if key not in SAFETY_CONFIG_RANGES:
                emit_error(EXIT_INVALID_CONFIG, "unknown config key: %s" % key, key=key)
            cfg[key] = value

    if args.jobs is not None:
        cfg["jobs"] = args.jobs
    if args.gate_timeout is not None:
        cfg["gate_timeout_seconds"] = args.gate_timeout
    if args.budget_bytes is not None:
        cfg["artifact_budget_bytes"] = args.budget_bytes
    if args.seed is not None:
        cfg["seed"] = args.seed

    for key, (low, high) in SAFETY_CONFIG_RANGES.items():
        value = cfg.get(key)
        if key in ("gate_timeout_seconds", "compile_timeout_seconds"):
            if not _is_finite_number(value) or not (low <= float(value) <= high):
                emit_error(EXIT_INVALID_CONFIG, "%s out of range [%s, %s]" % (key, low, high),
                           key=key, value=str(value))
            cfg[key] = float(value)
        else:
            if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
                emit_error(EXIT_INVALID_CONFIG, "%s out of range [%s, %s]" % (key, low, high),
                           key=key, value=str(value))

    cfg["fingerprint"] = sha256_text(canonical({k: cfg[k] for k in sorted(SAFETY_CONFIG_RANGES)}))
    return cfg


# ---------------------------------------------------------------------------
# Gate execution
# ---------------------------------------------------------------------------

def build_gate_command(gate, jobs):
    kind = gate.get("kind")
    if kind == "make":
        return ["make", "-j%d" % jobs, str(gate["target"])]
    if kind == "python":
        return [sys.executable, str(ROOT / gate["path"])] + list(gate.get("args", []))
    if kind == "script":
        return [str(ROOT / gate["path"])] + list(gate.get("args", []))
    raise ValueError("unknown gate kind: %r" % (kind,))


def gate_label(gate):
    kind = gate.get("kind")
    if kind == "make":
        return "make %s" % gate.get("target", "")
    if kind in ("python", "script"):
        return " ".join([str(gate.get("path", ""))] + [str(a) for a in gate.get("args", [])])
    return kind or "unknown"


def run_command(cmd, env_overrides, timeout, log_dir, label, tail_bytes=LOG_TAIL_BYTES):
    """Run a command capturing bounded logs; return a gate result record."""
    tail_bytes = max(1, int(tail_bytes))
    log_path = Path(log_dir) / ("gate_%s.log" % sha256_text(label)[:16])
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in (env_overrides or {}).items()})
    started = time.monotonic()
    timed_out = False
    full_bytes = 0
    try:
        with log_path.open("wb") as log_handle:
            proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT,
                                    env=env, cwd=str(ROOT))
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                proc.wait()
        full_bytes = log_path.stat().st_size if log_path.exists() else 0
        exit_code = 124 if timed_out else (proc.returncode if proc.returncode is not None else 1)
    except OSError as exc:
        log_path.write_text("cannot execute: %s\n" % exc, encoding="utf-8")
        exit_code = 127
        full_bytes = log_path.stat().st_size
    duration_ms = int((time.monotonic() - started) * 1000)
    tail = ""
    if log_path.exists():
        with log_path.open("rb") as handle:
            handle.seek(max(0, full_bytes - tail_bytes))
            tail = handle.read().decode("utf-8", errors="replace")
    status = "PASS" if (exit_code == 0 and not timed_out) else "FAIL"
    return {
        "status": status,
        "exit_code": exit_code,
        "duration_ms": duration_ms,
        "log_bytes": full_bytes,
        "log_tail": tail,
    }


def run_gate(gate, cfg, log_dir):
    cmd = build_gate_command(gate, cfg["jobs"])
    record = run_command(cmd, gate.get("env", {}), cfg["gate_timeout_seconds"], log_dir,
                         "%s:%s" % (gate["id"], gate_label(gate)), cfg["log_tail_bytes"])
    record["id"] = gate["id"]
    record["label"] = gate_label(gate)
    return record


def append_history_jsonl(path, record, max_entries):
    """Append one compact counter/timing record to a bounded history JSONL."""
    target = Path(path)
    lines = []
    try:
        if target.exists():
            lines = [line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        lines = []
    lines.append(canonical(record))
    if len(lines) > max_entries:
        lines = lines[-max_entries:]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp.%d" % os.getpid())
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return len(lines)


# ---------------------------------------------------------------------------
# Validation + summaries + archives
# ---------------------------------------------------------------------------

def validate_gate_record(record):
    problems = []
    if not isinstance(record, dict):
        return ["gate record must be an object"]
    for key in ("id", "status", "exit_code", "duration_ms", "log_bytes"):
        if key not in record:
            problems.append("missing key: %s" % key)
    if problems:
        return problems
    if not isinstance(record["id"], str) or not record["id"]:
        problems.append("id must be a non-empty string")
    if record["status"] not in ("PASS", "FAIL"):
        problems.append("status must be PASS or FAIL")
    if isinstance(record["exit_code"], bool) or not isinstance(record["exit_code"], int):
        problems.append("exit_code must be an integer")
    if not _is_finite_number(record["duration_ms"]) or float(record["duration_ms"]) < 0.0:
        problems.append("duration_ms must be a finite non-negative number")
    if isinstance(record["log_bytes"], bool) or not isinstance(record["log_bytes"], int) or record["log_bytes"] < 0:
        problems.append("log_bytes must be a non-negative integer")
    return problems


def summary_digest(manifest_digest, cfg_fingerprint, results):
    return sha256_text(canonical({
        "schema": SUMMARY_SCHEMA,
        "manifest_digest": manifest_digest,
        "config_fingerprint": cfg_fingerprint,
        "gates": [{"id": r["id"], "status": r["status"], "exit_code": r["exit_code"]} for r in results],
    }))


def build_summary(manifest_digest, cfg, results, duration_ms):
    summary = {
        "schema": SUMMARY_SCHEMA,
        "ok": all(r["status"] == "PASS" for r in results),
        "manifest_digest": manifest_digest,
        "config_fingerprint": cfg["fingerprint"],
        "gates_total": len(results),
        "gates_passed": sum(1 for r in results if r["status"] == "PASS"),
        "gates_failed": sum(1 for r in results if r["status"] != "PASS"),
        "error_total": sum(1 for r in results if r["status"] != "PASS"),
        "duration_ms": duration_ms,
        "gates": [{"id": r["id"], "status": r["status"], "exit_code": r["exit_code"],
                   "duration_ms": r["duration_ms"], "log_bytes": r["log_bytes"]} for r in results],
        "summary_digest": summary_digest(manifest_digest, cfg["fingerprint"], results),
    }
    summary["artifact_bytes"] = len(canonical(summary))
    return summary


def validate_summary_document(doc):
    problems = []
    for key in ("schema", "manifest_digest", "config_fingerprint", "gates_total",
                "gates_passed", "gates_failed", "duration_ms", "gates", "summary_digest"):
        if key not in doc:
            problems.append("missing key: %s" % key)
    if problems:
        return problems
    if doc["schema"] != SUMMARY_SCHEMA:
        problems.append("unexpected schema: %r" % (doc["schema"],))
    if not _is_finite_number(doc["duration_ms"]) or float(doc["duration_ms"]) < 0.0:
        problems.append("duration_ms must be a finite non-negative number")
    gates = doc["gates"]
    if not isinstance(gates, list):
        problems.append("gates must be a list")
        return problems
    for record in gates:
        problems.extend(validate_gate_record(record))
    recomputed = summary_digest(doc["manifest_digest"], doc["config_fingerprint"], gates)
    if recomputed != doc["summary_digest"]:
        problems.append("summary_digest mismatch")
    if doc["gates_total"] != len(gates):
        problems.append("gates_total does not match gates length")
    return problems


def source_hashes():
    hashes = {}
    for rel in ("scripts/check_all_headers.sh", "scripts/safety_check.sh",
                "scripts/wubu_regression_eval.sh"):
        path = ROOT / rel
        hashes[rel] = sha256_file(path) if path.exists() else ""
    return hashes


def binary_hashes():
    hashes = {}
    for rel in ("wubu", "wubu_fast"):
        path = ROOT / rel
        hashes[rel] = sha256_file(path) if path.exists() else ""
    return hashes


def build_archive(manifest_digest, cfg, results, summary):
    return {
        "schema": ARCHIVE_SCHEMA,
        "manifest_digest": manifest_digest,
        "config_fingerprint": cfg["fingerprint"],
        "config": {k: cfg[k] for k in sorted(SAFETY_CONFIG_RANGES)},
        "seeds": [cfg["seed"]],
        "source_hashes": source_hashes(),
        "binary_hashes": binary_hashes(),
        "toolchain": {"python": platform.python_version(), "platform": platform.platform()},
        "gate_results": [{"id": r["id"], "status": r["status"], "exit_code": r["exit_code"]} for r in results],
        "summary_digest": summary["summary_digest"],
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test(cfg, manifest):
    failures = []

    # Manifest checks: unique gate ids, regression gate ids present.
    ids = [g["id"] for g in manifest["safety_gates"]]
    if len(ids) != len(set(ids)):
        failures.append("duplicate safety gate ids")
    if not manifest.get("regression_gates"):
        failures.append("manifest has no regression gates")
    try:
        proc = subprocess.run([str(HEADER_SCRIPT), "--verify-manifest"],
                              capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            failures.append("manifest verification failed: %s" % proc.stderr[-200:])
    except (OSError, subprocess.SubprocessError) as exc:
        failures.append("cannot verify manifest: %s" % exc)

    # Malformed-fixture rejection: empty, corrupted JSON, non-finite, missing keys.
    with tempfile.TemporaryDirectory() as tmpdir:
        fixtures = {
            "empty": "",
            "truncated": '{"schema": "wubu-safety-gate-result"',
            "non_finite": '{"schema": "wubu-safety-gate-result", "duration_ms": NaN}',
            "not_object": "[]",
        }
        for label, raw in fixtures.items():
            path = Path(tmpdir) / ("bad_%s.json" % label)
            path.write_text(raw, encoding="utf-8")
            _obj, code, _message = load_json_artifact(path)
            if code == 0:
                failures.append("malformed artifact accepted: %s" % label)

        valid_record = {"id": "S1", "status": "PASS", "exit_code": 0, "duration_ms": 1.5, "log_bytes": 4}
        if validate_gate_record(valid_record):
            failures.append("valid gate record rejected")
        for label, record in (
            ("missing_key", {"id": "S1", "status": "PASS", "exit_code": 0, "duration_ms": 1.0}),
            ("nan_metric", {"id": "S1", "status": "PASS", "exit_code": 0, "duration_ms": float("nan"), "log_bytes": 0}),
            ("negative_metric", {"id": "S1", "status": "PASS", "exit_code": 0, "duration_ms": -1.0, "log_bytes": 0}),
            ("bad_status", {"id": "S1", "status": "MAYBE", "exit_code": 0, "duration_ms": 1.0, "log_bytes": 0}),
        ):
            if not validate_gate_record(record):
                failures.append("malformed gate record accepted: %s" % label)

        good_summary = build_summary(sha256_text("manifest"), cfg, [valid_record], 3)
        if validate_summary_document(good_summary):
            failures.append("valid summary document rejected")
        tampered = json.loads(json.dumps(good_summary))
        tampered["summary_digest"] = "0" * 64
        if not validate_summary_document(tampered):
            failures.append("tampered summary digest accepted")
        empty_gates = json.loads(json.dumps(good_summary))
        empty_gates["gates"] = []
        empty_gates["gates_total"] = 0
        if not validate_summary_document(empty_gates):
            failures.append("inconsistent summary counts accepted")

        # Timeout path must fail closed with deterministic exit code 124.
        result = run_command([sys.executable, "-c", "import time; time.sleep(5)"],
                             {}, 0.05, tmpdir, "self-test-timeout")
        if result["status"] != "FAIL" or result["exit_code"] != 124:
            failures.append("timeout path did not fail closed (status=%s exit=%s)" % (
                result["status"], result["exit_code"]))

        # Archive determinism: identical inputs -> byte-identical archive.
        archive_a = build_archive(sha256_text("manifest"), cfg,
                                  [{"id": "S1", "status": "PASS", "exit_code": 0}], good_summary)
        archive_b = build_archive(sha256_text("manifest"), cfg,
                                  [{"id": "S1", "status": "PASS", "exit_code": 0}], good_summary)
        if canonical(archive_a) != canonical(archive_b):
            failures.append("archive is not deterministic")

        if len(canonical(archive_a)) > cfg["artifact_budget_bytes"]:
            failures.append("archive exceeds configured artifact budget")

        # History JSONL cardinality must stay bounded to history_max_entries.
        hist = Path(tmpdir) / "safety_history.jsonl"
        cap = int(cfg["history_max_entries"])
        for index in range(cap + 5):
            append_history_jsonl(hist, {"schema": "wubu-safety-gate-history", "n": index}, cap)
        rows = [line for line in hist.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != cap:
            failures.append("history cardinality not bounded: %d vs %d" % (len(rows), cap))
        if rows and json.loads(rows[-1]).get("n") != cap + 4:
            failures.append("history newest record missing")

    if failures:
        emit_error(EXIT_MALFORMED_INPUT, "safety_check self-test failed", failures=failures[:20])

    print("[PASS] safety_check.sh self-test: malformed fixtures rejected, validators strict, "
          "timeout fails closed, archive deterministic")
    return EXIT_OK


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description="WuBu safety checklist self-check")
    parser.add_argument("--json", action="store_true", help="emit compact JSON result")
    parser.add_argument("--list", action="store_true", help="list manifest safety gate ids")
    parser.add_argument("--self-test", action="store_true", help="run validator self-test")
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--gate-timeout", type=float, default=None)
    parser.add_argument("--budget-bytes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--archive", default=None, help="write replayable archive JSON")
    parser.add_argument("--replay", default=None, help="replay gates from an archive JSON")
    parser.add_argument("--history-jsonl", default=None,
                        help="append one bounded compact counter record per run")
    parser.add_argument("--only", default=None, help="comma-separated safety gate ids to run")
    return parser


def main(argv):
    args = build_parser().parse_args(argv)
    manifest = load_manifest()
    cfg = resolve_config(args, manifest)
    manifest_digest = sha256_text(canonical(manifest))

    if args.list:
        for gate in manifest["safety_gates"]:
            print("%s | %s | %s" % (gate["id"], gate.get("kind", ""), gate_label(gate)))
        return EXIT_OK

    if args.self_test:
        return run_self_test(cfg, manifest)

    gates = list(manifest["safety_gates"])
    if args.only:
        wanted = [item.strip() for item in args.only.split(",") if item.strip()]
        known = {g["id"] for g in gates}
        unknown = [item for item in wanted if item not in known]
        if unknown:
            emit_error(EXIT_GATE_MANIFEST_DRIFT, "unknown gate ids in --only", unknown=unknown)
        gates = [g for g in gates if g["id"] in {item for item in wanted}]
    archived_results = None
    if args.replay:
        archived, code, message = load_json_artifact(args.replay)
        if code:
            emit_error(code, "replay: %s" % message)
        if archived.get("schema") != ARCHIVE_SCHEMA:
            emit_error(EXIT_MALFORMED_INPUT, "replay: unexpected archive schema")
        archived_results = {item["id"]: item["status"] for item in archived.get("gate_results", [])}
        known = {g["id"] for g in gates}
        unknown = sorted(set(archived_results) - known)
        if unknown:
            emit_error(EXIT_GATE_MANIFEST_DRIFT, "replay: archived gate ids not in manifest",
                       unknown=unknown)

    results = []
    with tempfile.TemporaryDirectory(prefix="wubu_safety_") as log_dir:
        for gate in gates:
            record = run_gate(gate, cfg, log_dir)
            results.append(record)
            if record["status"] != "PASS":
                sys.stderr.write("--- FAILED GATE: %s (%s) ---\n" % (record["id"], record["label"]))
                sys.stderr.write(record["log_tail"])
                if record["log_tail"] and not record["log_tail"].endswith("\n"):
                    sys.stderr.write("\n")

    duration_ms = sum(r["duration_ms"] for r in results)
    summary = build_summary(manifest_digest, cfg, results, duration_ms)

    if args.history_jsonl:
        append_history_jsonl(args.history_jsonl, {
            "schema": "wubu-safety-gate-history",
            "manifest_digest": manifest_digest,
            "config_fingerprint": cfg["fingerprint"],
            "gates_total": summary["gates_total"],
            "gates_passed": summary["gates_passed"],
            "gates_failed": summary["gates_failed"],
            "error_total": summary["error_total"],
            "duration_ms": summary["duration_ms"],
            "artifact_bytes": summary["artifact_bytes"],
            "summary_digest": summary["summary_digest"],
        }, cfg["history_max_entries"])

    if args.replay:
        mismatches = []
        for record in results:
            expected = archived_results.get(record["id"])
            if expected is not None and expected != record["status"]:
                mismatches.append({"id": record["id"], "expected": expected, "actual": record["status"]})
        if mismatches:
            emit_error(EXIT_REPLAY_MISMATCH, "replay status mismatch", mismatches=mismatches)

    if args.archive:
        archive = build_archive(manifest_digest, cfg, results, summary)
        if len(canonical(archive)) > cfg["artifact_budget_bytes"]:
            emit_error(EXIT_BUDGET_EXCEEDED, "archive exceeds artifact budget",
                       artifact_bytes=len(canonical(archive)),
                       budget_bytes=cfg["artifact_budget_bytes"])
        Path(args.archive).write_text(canonical(archive) + "\n", encoding="utf-8")

    if summary["artifact_bytes"] > cfg["artifact_budget_bytes"]:
        emit_error(EXIT_BUDGET_EXCEEDED, "summary exceeds artifact budget",
                   artifact_bytes=summary["artifact_bytes"],
                   budget_bytes=cfg["artifact_budget_bytes"])

    if args.json:
        sys.stdout.write(canonical(summary) + "\n")
    else:
        print("=== WuBu Safety Checklist Summary ===")
        for record in results:
            print("  %s | %s | %s" % (record["status"], record["id"], record["label"]))
        print("Total: %d passed, %d failed" % (summary["gates_passed"], summary["gates_failed"]))
        print("summary_sha256=%s" % summary["summary_digest"])

    return EXIT_OK if summary["ok"] else EXIT_GATE_FAILED


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
WUBU_SAFETY_GATE_PY
