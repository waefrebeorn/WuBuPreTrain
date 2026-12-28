#!/usr/bin/env python3
"""WuBu automated, unmodified external frontier benchmark gauntlet.

The gauntlet evaluates any sealed ``.wubu`` checkpoint against published
Qwen2.5-0.5B, Qwen3-0.6B, Gemma 4 E4B, and Claude Opus 5.5 frontier targets by
driving the real upstream benchmark harnesses without wrapping or rewriting
their questions:

  lm_eval        EleutherAI/lm-evaluation-harness (``lm_eval --model
                 local-completions`` over an OpenAI-compatible completions
                 endpoint served from the sealed checkpoint)
  evalplus       evalplus/evalplus (``evalplus.evaluate --backend openai``)
  ruler          NVIDIA/RULER 1M context suite (``run.sh <model> synthetic``)
  livecodebench  LiveCodeBench/LiveCodeBench (``lcb_runner.runner.main``)
  swebench       SWE-bench/SWE-bench Verified (``swebench.harness.run_evaluation``)
  wubuos         WuBuOS runtime smoke gate (``scripts/wubu_os_smoke.sh``)

No custom quiz wrapper exists in this file: every score comes from an upstream
harness command line recorded verbatim in the plan, and every published target
number is copied from ``research/frontier_gauntlet_targets.json`` where each
non-null value carries its primary source URL.

Guarantees
----------
* The checkpoint is never modified: it is copied to a read-only evaluation copy
  whose SHA-256 is verified before and after the run.
* Provenance is a SHA-256 manifest over the checkpoint, binaries, pinned
  upstream harness entrypoints, the target document, the deterministic plan,
  subprocess logs and every result artifact.
* The ``-o`` output path is never opened for writing directly: the report is
  written to a sibling temporary file and atomically replaced on success, so a
  failed run never truncates or corrupts an earlier report.
* Missing harnesses, missing predictions, non-zero subprocess exits and
  unparseable artifacts fail closed with deterministic exit codes instead of
  being silently scored as zero.

Modes
-----
``--self-test``             deterministic offline self-test (no checkpoint, no
                            network, no external harness needed)
``--checkpoint PATH``       live checkpoint mode: seals the checkpoint, builds
                            the plan and emits the provenance manifest; add
                            ``--execute`` to run the upstream harnesses
``--verify-targets-only``   validate the published target document
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REPORT_SCHEMA = "wubu.frontier.report/1"
PLAN_SCHEMA = "wubu.frontier.plan/1"
MANIFEST_SCHEMA = "wubu.frontier.manifest/1"
TARGETS_SCHEMA = "wubu.frontier.targets/1"
SELFTEST_SCHEMA = "wubu.frontier.selftest/1"

DEFAULT_TARGETS = "research/frontier_gauntlet_targets.json"
DEFAULT_ARTIFACT_DIR = "obj/gate/frontier_gauntlet"
DEFAULT_OUT = "obj/gate/frontier_gauntlet.json"
DEFAULT_ENDPOINT = "http://127.0.0.1:8000/v1/completions"

SUITES = ("lm_eval", "evalplus", "ruler", "livecodebench", "swebench", "wubuos")

WILSON_Z95 = 1.959963984540054
PLANTED_ALPHA = 0.05
CI_COMPARE_TOLERANCE_PCT = 0.01
NON_STATISTICAL_METRIC_SOURCES = ("wubuos_smoke",)

REQUIRED_TARGET_MODELS = (
    "Qwen2.5-0.5B",
    "Qwen3-0.6B",
    "Gemma-4-E4B",
    "Claude-Opus-5.5",
)

DEFAULT_LM_EVAL_TASKS = (
    "mmlu,mmlu_pro,gsm8k,arc_challenge,hellaswag,gpqa_diamond,aime24,aime25"
)
DEFAULT_EVALPLUS_DATASETS = "humaneval,mbpp"
DEFAULT_RULER_TASKS = (
    "niah_single_1,niah_single_2,niah_single_3,niah_multikey_1,niah_multikey_2,"
    "niah_multikey_3,niah_multivalue,niah_multiquery,vt,cwe,fwe,qa_1,qa_2"
)
DEFAULT_RULER_CONTEXT_LENGTHS = (
    "4096,8192,16384,32768,65536,131072,262144,524288,1000000"
)
DEFAULT_LIVE_CODEBENCH_RELEASE = "release_v2"
DEFAULT_LIVE_CODEBENCH_SCENARIO = "codegeneration"
DEFAULT_SWE_BENCH_DATASET = "SWE-bench/SWE-bench_Verified"

EXIT_OK = 0
EXIT_RUNTIME_FAILED = 1
EXIT_CHECKPOINT = 10
EXIT_TARGETS = 11
EXIT_HARNESS_MISSING = 12
EXIT_SUITE_FAILED = 13
EXIT_MALFORMED = 14
EXIT_CONFIG = 16

SUITE_TARGET_METRICS = {
    "lm_eval": (
        "mmlu", "mmlu_pro", "gsm8k", "arc_challenge", "hellaswag",
        "gpqa_diamond", "aime24", "aime25",
    ),
    "evalplus": ("humaneval_plus", "mbpp_plus"),
    "ruler": ("ruler_1m",),
    "livecodebench": ("livecodebench_v6",),
    "swebench": ("swebench_verified",),
    "wubuos": ("wubuos_smoke",),
}

LM_EVAL_TARGET_MAP = {
    "mmlu": "mmlu",
    "mmlu_pro": "mmlu_pro",
    "gsm8k": "gsm8k",
    "arc_challenge": "arc_challenge",
    "hellaswag": "hellaswag",
    "gpqa_diamond": "gpqa_diamond",
    "aime24": "aime24",
    "aime25": "aime25",
}

LM_EVAL_RANDOM_BASELINE_PCT = {
    "mmlu": 25.0,
    "mmlu_pro": 10.0,
    "arc_challenge": 25.0,
    "hellaswag": 25.0,
    "gpqa_diamond": 25.0,
    "gsm8k": 0.0,
    "aime24": 0.0,
    "aime25": 0.0,
}

ARTIFACT_BUDGET_BYTES = 64 * 1024 * 1024
LOG_TAIL_CHARS = 600


class GauntletError(RuntimeError):
    """Fatal gauntlet error carrying a deterministic exit code."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = int(code)
        self.message = message


# ---------------------------------------------------------------------------
# Canonical bytes, digests and strict JSON
# ---------------------------------------------------------------------------

def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_tree(root: Path, suffixes: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    if not root.is_dir():
        return digest.hexdigest()
    files = sorted(
        item for item in root.rglob("*")
        if item.is_file() and item.suffix in suffixes
    )
    for item in files:
        digest.update(item.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(_sha256_file(item).encode("ascii"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _is_finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _load_json(path: Path):
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise GauntletError(EXIT_MALFORMED, "cannot read JSON %s: %s" % (path, exc))
    if not raw.strip():
        raise GauntletError(EXIT_MALFORMED, "empty JSON file: %s" % path)
    try:
        return json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        raise GauntletError(EXIT_MALFORMED, "invalid JSON %s: %s" % (path, exc))


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a sibling temporary file and os.replace; never touch path directly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _tail(text: str, limit: int = LOG_TAIL_CHARS) -> str:
    text = (text or "").strip()
    return text[-limit:] if len(text) > limit else text


def _resolve_repo_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _parse_int_csv(value: str, field: str) -> list[int]:
    out = []
    for part in _split_csv(value):
        try:
            out.append(int(part))
        except ValueError:
            raise GauntletError(
                EXIT_CONFIG, "%s must be comma-separated integers: %r" % (field, value)
            )
    return out


def wilson_ci95(correct: int, n: int, z: float = WILSON_Z95) -> dict:
    """Exact Wilson score 95% interval in percentage points."""
    correct = int(correct)
    n = int(n)
    if n <= 0 or correct < 0 or correct > n:
        raise GauntletError(
            EXIT_MALFORMED,
            "Wilson interval requires 0 <= correct <= n and n > 0, got %d/%d"
            % (correct, n),
        )
    p = float(correct) / float(n)
    denom = 1.0 + (z * z) / float(n)
    centre = (p + (z * z) / (2.0 * float(n))) / denom
    spread = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n)))
                            / float(n))) / denom
    return {
        "method": "wilson_score",
        "confidence": 0.95,
        "correct": correct,
        "n": n,
        "score_pct": round(100.0 * p, 4),
        "lower_pct": round(100.0 * max(0.0, centre - spread), 4),
        "upper_pct": round(100.0 * min(1.0, centre + spread), 4),
        "half_width_pp": round(100.0 * spread, 4),
    }


def constant_answer_baseline_pct(random_baseline_pct: float, n: int) -> float:
    """Conservative constant-answer control for an upstream lm_eval row.

    A policy that always emits the same option letter scores the answer-key
    majority-class rate.  Upstream ``lm_eval`` result files do not expose the
    answer key, so the control is the one-sided 95% Wilson upper limit of the
    balanced-key expectation ``n / choices`` at the observed sample size.  It is
    never below the random control and tightens as ``n`` grows.
    """
    random_pct = float(random_baseline_pct)
    if random_pct <= 0.0 or n <= 0:
        return round(max(0.0, random_pct), 4)
    expected = float(n) / (100.0 / random_pct)
    upper = wilson_ci95(int(math.ceil(expected)), int(n))["upper_pct"]
    return round(max(random_pct, upper), 4)


def metric_record(value: float, correct: int, n: int, random_baseline_pct: float,
                  constant_baseline_pct: float, source: str,
                  statistical: bool = True) -> dict:
    """Build a fail-closed score record with exact Wilson bounds and controls."""
    if not _is_finite(value):
        raise GauntletError(EXIT_MALFORMED, "metric value must be finite")
    record = {
        "value": round(float(value), 4),
        "source": source,
        "statistical": bool(statistical),
    }
    if not statistical:
        record["planted_failure"] = {
            "gate_passed": None,
            "rejected_as_planted": None,
            "reason": "non-statistical smoke gate",
        }
        return record
    interval = wilson_ci95(correct, n)
    record["ci95"] = interval
    ceiling = max(float(random_baseline_pct), float(constant_baseline_pct))
    record["planted_failure"] = {
        "schema": "wubu.planted_failure/1",
        "random_baseline_pct": round(float(random_baseline_pct), 4),
        "constant_baseline_pct": round(float(constant_baseline_pct), 4),
        "alpha": PLANTED_ALPHA,
        "candidate_ci95_lower_pct": interval["lower_pct"],
        "gate_passed": bool(interval["lower_pct"] > ceiling),
        "rejected_as_planted": bool(interval["lower_pct"] <= ceiling),
        "reason": ("candidate Wilson lower bound clears both controls"
                   if interval["lower_pct"] > ceiling else
                   "candidate cannot be distinguished from random/constant baseline"),
    }
    return record


# ---------------------------------------------------------------------------
# Published targets
# ---------------------------------------------------------------------------

def validate_targets(document, required_models=REQUIRED_TARGET_MODELS) -> list[str]:
    problems = []
    if not isinstance(document, dict):
        return ["targets root must be a JSON object"]
    if document.get("schema") != TARGETS_SCHEMA:
        problems.append("targets.schema must be %s" % TARGETS_SCHEMA)
    if not isinstance(document.get("retrieved"), str) or not document["retrieved"].strip():
        problems.append("targets.retrieved must be a non-empty date string")
    if not isinstance(document.get("retrieval_tool"), str) or not document["retrieval_tool"].strip():
        problems.append("targets.retrieval_tool must name the retrieval tool")
    targets = document.get("targets")
    if not isinstance(targets, dict) or not targets:
        return problems + ["targets.targets must be a non-empty object"]
    for model_name in required_models:
        if model_name not in targets:
            problems.append("required target model missing: %s" % model_name)
    for model_name, model in targets.items():
        if not isinstance(model, dict):
            problems.append("%s: model entry must be an object" % model_name)
            continue
        sources = model.get("sources")
        if not isinstance(sources, dict) or not sources:
            problems.append("%s: sources must be a non-empty object" % model_name)
            sources = {}
        for source_key, source in sources.items():
            if not isinstance(source, dict):
                problems.append("%s.%s: source must be an object" % (model_name, source_key))
                continue
            url = source.get("url", "")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                problems.append("%s.%s: source url must be http(s)" % (model_name, source_key))
        metrics = model.get("metrics")
        if not isinstance(metrics, dict) or not metrics:
            problems.append("%s: metrics must be a non-empty object" % model_name)
            continue
        for metric_name, metric in metrics.items():
            if not isinstance(metric, dict):
                problems.append("%s.%s: metric must be an object" % (model_name, metric_name))
                continue
            value = metric.get("value")
            if value is None:
                if not isinstance(metric.get("note"), str) or not metric["note"].strip():
                    problems.append(
                        "%s.%s: null target requires an explanatory note" % (model_name, metric_name)
                    )
            else:
                if not _is_finite(value):
                    problems.append("%s.%s: target value is not finite" % (model_name, metric_name))
                source_key = metric.get("source")
                if source_key not in sources:
                    problems.append(
                        "%s.%s: cites unknown source %r" % (model_name, metric_name, source_key)
                    )
    return problems


def load_targets(path: Path) -> dict:
    document = _load_json(path)
    problems = validate_targets(document)
    if problems:
        raise GauntletError(EXIT_TARGETS, "invalid targets file: " + "; ".join(problems))
    return document


def count_reference_numbers(targets_document: dict) -> int:
    count = 0
    for model in targets_document.get("targets", {}).values():
        for metric in model.get("metrics", {}).values():
            if _is_finite(metric.get("value")):
                count += 1
    return count


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WuBu automated unmodified external frontier benchmark gauntlet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="", help="sealed .wubu checkpoint to evaluate")
    parser.add_argument("--bin", default="./wubu_fast", help="wubu_fast binary for provenance")
    parser.add_argument("--wubuos-bin", default="./wubuos", help="wubuos binary")
    parser.add_argument("--targets", default=DEFAULT_TARGETS, help="published targets JSON")
    parser.add_argument("-o", "--out", default=DEFAULT_OUT, help="report JSON path (atomic write)")
    parser.add_argument("--scorecard-jsonl", default="",
                        help="deterministic JSONL scorecard path (default: sibling of --out)")
    parser.add_argument("--execute", action="store_true",
                        help="run the upstream harness commands (default: plan + provenance only)")
    parser.add_argument("--suites", default=",".join(SUITES), help="comma-separated suite list")
    parser.add_argument("--seed", type=int, default=20261227, help="evaluation seed")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT,
                        help="OpenAI-compatible completions endpoint serving the sealed checkpoint")
    parser.add_argument("--model-id", default="",
                        help="model id reported to harnesses (default wubu-<checkpoint sha prefix>)")
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR,
                        help="directory for harness artifacts, logs and the sealed copy")
    parser.add_argument("--timeout-seconds", type=float, default=7200.0,
                        help="per-subprocess timeout in seconds")

    parser.add_argument("--lm-eval-tasks", default=DEFAULT_LM_EVAL_TASKS)
    parser.add_argument("--lm-eval-batch-size", default="auto")
    parser.add_argument("--lm-eval-num-fewshot", type=int, default=-1,
                        help="few-shot count; negative uses the task default")
    parser.add_argument("--lm-eval-num-concurrent", type=int, default=1)
    parser.add_argument("--lm-eval-max-retries", type=int, default=2)

    parser.add_argument("--evalplus-datasets", default=DEFAULT_EVALPLUS_DATASETS)
    parser.add_argument("--evalplus-backend", default="openai")

    parser.add_argument("--ruler-root", default="third_party/RULER",
                        help="RULER checkout root (upstream repo unmodified)")
    parser.add_argument("--ruler-entrypoint", default="",
                        help="override RULER run.sh path; defaults to <ruler-root>/run.sh")
    parser.add_argument("--ruler-tasks", default=DEFAULT_RULER_TASKS)
    parser.add_argument("--ruler-context-lengths", default=DEFAULT_RULER_CONTEXT_LENGTHS)

    parser.add_argument("--livecodebench-release", default=DEFAULT_LIVE_CODEBENCH_RELEASE)
    parser.add_argument("--livecodebench-scenario", default=DEFAULT_LIVE_CODEBENCH_SCENARIO)
    parser.add_argument("--livecodebench-n", type=int, default=10)
    parser.add_argument("--livecodebench-temperature", type=float, default=0.2)

    parser.add_argument("--swebench-dataset", default=DEFAULT_SWE_BENCH_DATASET)
    parser.add_argument("--swebench-predictions", default="",
                        help="agent predictions JSONL for the SWE-bench harness")
    parser.add_argument("--swebench-max-workers", type=int, default=4)

    parser.add_argument("--wubuos-smoke-script", default="scripts/wubu_os_smoke.sh")

    parser.add_argument("--verify-targets-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit compact JSON on stdout")
    return parser


def normalize_config(args) -> dict:
    requested = _split_csv(args.suites)
    if not requested:
        raise GauntletError(EXIT_CONFIG, "--suites must not be empty")
    unknown = [name for name in requested if name not in SUITES]
    if unknown:
        raise GauntletError(EXIT_CONFIG, "unknown suite(s): %s" % ",".join(unknown))
    suites = [name for name in SUITES if name in set(requested)]

    cfg = {
        "checkpoint": str(args.checkpoint),
        "bin": str(args.bin),
        "wubuos_bin": str(args.wubuos_bin),
        "targets": str(args.targets),
        "out": str(args.out),
        "scorecard_jsonl": str(args.scorecard_jsonl),
        "execute": bool(args.execute),
        "suites": suites,
        "seed": int(args.seed),
        "endpoint": str(args.endpoint),
        "model_id": str(args.model_id),
        "artifact_dir": str(args.artifact_dir),
        "timeout_seconds": float(args.timeout_seconds),
        "lm_eval_tasks": _split_csv(args.lm_eval_tasks),
        "lm_eval_batch_size": str(args.lm_eval_batch_size),
        "lm_eval_num_fewshot": int(args.lm_eval_num_fewshot),
        "lm_eval_num_concurrent": int(args.lm_eval_num_concurrent),
        "lm_eval_max_retries": int(args.lm_eval_max_retries),
        "evalplus_datasets": _split_csv(args.evalplus_datasets),
        "evalplus_backend": str(args.evalplus_backend),
        "ruler_root": str(args.ruler_root),
        "ruler_entrypoint": str(args.ruler_entrypoint),
        "ruler_tasks": _split_csv(args.ruler_tasks),
        "ruler_context_lengths": _parse_int_csv(
            args.ruler_context_lengths, "--ruler-context-lengths"
        ),
        "livecodebench_release": str(args.livecodebench_release),
        "livecodebench_scenario": str(args.livecodebench_scenario),
        "livecodebench_n": int(args.livecodebench_n),
        "livecodebench_temperature": float(args.livecodebench_temperature),
        "swebench_dataset": str(args.swebench_dataset),
        "swebench_predictions": str(args.swebench_predictions),
        "swebench_max_workers": int(args.swebench_max_workers),
        "wubuos_smoke_script": str(args.wubuos_smoke_script),
    }
    problems = validate_config(cfg)
    if problems:
        raise GauntletError(EXIT_CONFIG, "; ".join(problems))
    cfg["fingerprint"] = _sha256_text(_canonical(cfg))
    return cfg


def validate_config(cfg: dict) -> list[str]:
    problems = []
    if not cfg["suites"]:
        problems.append("at least one suite is required")
    if cfg["seed"] < 0:
        problems.append("seed must be >= 0")
    if not cfg["endpoint"].startswith(("http://", "https://")):
        problems.append("endpoint must be an http(s) URL")
    if cfg["timeout_seconds"] <= 0.0 or not math.isfinite(cfg["timeout_seconds"]):
        problems.append("timeout-seconds must be a positive finite number")
    if not cfg["lm_eval_tasks"]:
        problems.append("lm-eval-tasks must not be empty")
    if len(set(cfg["lm_eval_tasks"])) != len(cfg["lm_eval_tasks"]):
        problems.append("lm-eval-tasks must not contain duplicates")
    if cfg["lm_eval_num_fewshot"] < -1:
        problems.append("lm-eval-num-fewshot must be >= -1")
    if cfg["lm_eval_num_concurrent"] < 1:
        problems.append("lm-eval-num-concurrent must be >= 1")
    if cfg["lm_eval_max_retries"] < 0:
        problems.append("lm-eval-max-retries must be >= 0")
    if not cfg["evalplus_datasets"]:
        problems.append("evalplus-datasets must not be empty")
    for dataset in cfg["evalplus_datasets"]:
        if dataset not in ("humaneval", "mbpp"):
            problems.append("unknown evalplus dataset: %s" % dataset)
    if len(set(cfg["evalplus_datasets"])) != len(cfg["evalplus_datasets"]):
        problems.append("evalplus-datasets must not contain duplicates")
    if not cfg["ruler_tasks"]:
        problems.append("ruler-tasks must not be empty")
    if not cfg["ruler_context_lengths"]:
        problems.append("ruler-context-lengths must not be empty")
    for value in cfg["ruler_context_lengths"]:
        if value <= 0:
            problems.append("ruler-context-lengths must be positive")
            break
    if len(set(cfg["ruler_context_lengths"])) != len(cfg["ruler_context_lengths"]):
        problems.append("ruler-context-lengths must not contain duplicates")
    if cfg["livecodebench_n"] < 1:
        problems.append("livecodebench-n must be >= 1")
    if cfg["livecodebench_temperature"] < 0.0:
        problems.append("livecodebench-temperature must be >= 0")
    if cfg["swebench_max_workers"] < 1:
        problems.append("swebench-max-workers must be >= 1")
    if not cfg["artifact_dir"]:
        problems.append("artifact-dir must not be empty")
    return problems


# ---------------------------------------------------------------------------
# Sealed checkpoint handling
# ---------------------------------------------------------------------------

def seal_checkpoint(source_path: Path, scratch_dir: Path) -> dict:
    source_path = Path(source_path).resolve()
    if not source_path.is_file():
        raise GauntletError(EXIT_CHECKPOINT, "checkpoint not found: %s" % source_path)
    size = source_path.stat().st_size
    if size <= 0:
        raise GauntletError(EXIT_CHECKPOINT, "checkpoint is empty: %s" % source_path)
    source_sha = _sha256_file(source_path)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    copy_path = scratch_dir / "sealed_checkpoint.wubu"
    if copy_path.exists():
        copy_path.unlink()
    shutil.copyfile(source_path, copy_path)
    os.chmod(copy_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    copy_sha = _sha256_file(copy_path)
    if copy_sha != source_sha:
        raise GauntletError(EXIT_CHECKPOINT, "sealed copy digest mismatch")
    mode = stat.S_IMODE(copy_path.stat().st_mode)
    if mode & 0o222:
        raise GauntletError(EXIT_CHECKPOINT, "sealed copy is still writable: 0%o" % mode)
    return {
        "source_path": str(source_path),
        "sha256": source_sha,
        "size_bytes": size,
        "sealed_copy_path": str(copy_path),
        "sealed_copy_sha256": copy_sha,
        "sealed_copy_mode": "0%o" % mode,
        "read_only": True,
    }


def verify_sealed(sealed: dict) -> dict:
    source = Path(sealed["source_path"])
    copy_path = Path(sealed["sealed_copy_path"])
    if not source.is_file() or not copy_path.is_file():
        raise GauntletError(EXIT_CHECKPOINT, "sealed checkpoint files disappeared")
    source_after = _sha256_file(source)
    copy_after = _sha256_file(copy_path)
    if source_after != sealed["sha256"]:
        raise GauntletError(EXIT_CHECKPOINT, "source checkpoint changed during evaluation")
    if copy_after != sealed["sha256"]:
        raise GauntletError(EXIT_CHECKPOINT, "sealed copy changed during evaluation")
    mode = stat.S_IMODE(copy_path.stat().st_mode)
    if mode & 0o222:
        raise GauntletError(EXIT_CHECKPOINT, "sealed copy became writable during evaluation")
    return {
        "source_sha256_before": sealed["sha256"],
        "source_sha256_after": source_after,
        "sealed_sha256_before": sealed["sealed_copy_sha256"],
        "sealed_sha256_after": copy_after,
        "unchanged": True,
        "read_only": True,
    }


# ---------------------------------------------------------------------------
# Harness detection (records the unmodified upstream entrypoint bytes)
# ---------------------------------------------------------------------------

def _module_origin(top: str):
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError, ModuleNotFoundError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    if spec.origin and spec.origin not in ("built-in", "frozen"):
        return Path(spec.origin)
    return None


def _distribution_version(top: str):
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover
        return None
    for candidate in (top.replace("_", "-"), top):
        try:
            return metadata.version(candidate)
        except Exception:
            continue
    return None


def _harness_defs(cfg: dict) -> dict:
    return {
        "lm_eval": {
            "name": "lm-evaluation-harness",
            "repo": "https://github.com/EleutherAI/lm-evaluation-harness",
            "kind": "external_upstream",
            "entrypoint": "lm_eval",
            "module": "lm_eval",
            "install": "pip install lm-eval",
            "custom_quiz_wrapper": False,
            "unmodified": True,
        },
        "evalplus": {
            "name": "EvalPlus",
            "repo": "https://github.com/evalplus/evalplus",
            "kind": "external_upstream",
            "entrypoint": "evalplus.evaluate",
            "module": "evalplus",
            "install": "pip install evalplus",
            "custom_quiz_wrapper": False,
            "unmodified": True,
        },
        "ruler": {
            "name": "RULER",
            "repo": "https://github.com/NVIDIA/RULER",
            "kind": "external_upstream",
            "entrypoint": "run.sh",
            "install": "git clone https://github.com/NVIDIA/RULER <ruler-root>",
            "custom_quiz_wrapper": False,
            "unmodified": True,
        },
        "livecodebench": {
            "name": "LiveCodeBench",
            "repo": "https://github.com/LiveCodeBench/LiveCodeBench",
            "kind": "external_upstream",
            "entrypoint": "lcb_runner.runner.main",
            "module": "lcb_runner",
            "install": "pip install livecodebench",
            "custom_quiz_wrapper": False,
            "unmodified": True,
        },
        "swebench": {
            "name": "SWE-bench",
            "repo": "https://github.com/SWE-bench/SWE-bench",
            "kind": "external_upstream",
            "entrypoint": "swebench.harness.run_evaluation",
            "module": "swebench",
            "install": "pip install swebench",
            "custom_quiz_wrapper": False,
            "unmodified": True,
        },
        "wubuos": {
            "name": "wubuos",
            "repo": "local",
            "kind": "local_harness",
            "entrypoint": "scripts/wubu_os_smoke.sh",
            "install": "make wubuos",
            "custom_quiz_wrapper": False,
            "unmodified": True,
        },
    }


def detect_harness(suite: str, cfg: dict) -> dict:
    definitions = _harness_defs(cfg)
    definition = dict(definitions[suite])
    result = {
        "suite": suite,
        "available": False,
        "resolved_path": None,
        "sha256": None,
        "version": None,
        "detail": "",
        **definition,
    }
    if suite == "wubuos":
        binary = _resolve_repo_path(cfg["wubuos_bin"])
        script = _resolve_repo_path(cfg["wubuos_smoke_script"])
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            result["detail"] = "wubuos binary missing or not executable: %s" % binary
            return result
        if not script.is_file():
            result["detail"] = "wubuos smoke script missing: %s" % script
            return result
        tree = hashlib.sha256()
        for item in (binary, script):
            tree.update(str(item).encode("utf-8"))
            tree.update(b"\x00")
            tree.update(_sha256_file(item).encode("ascii"))
        result.update({
            "available": True,
            "resolved_path": str(binary),
            "sha256": tree.hexdigest(),
            "version": None,
            "detail": "wubuos binary %s + smoke script %s" % (binary, script),
        })
        return result

    if suite == "ruler":
        root = _resolve_repo_path(cfg["ruler_root"])
        entry = Path(cfg["ruler_entrypoint"]) if cfg["ruler_entrypoint"] else root / "run.sh"
        if not entry.is_absolute():
            entry = _resolve_repo_path(str(entry))
        if not entry.is_file():
            result["detail"] = "RULER entrypoint missing: %s" % entry
            return result
        result.update({
            "available": True,
            "resolved_path": str(entry),
            "sha256": _sha256_file(entry),
            "version": _git_head(root),
            "detail": "RULER checkout %s" % root,
        })
        return result

    module = definition.get("module")
    origin = _module_origin(module) if module else None
    executable = shutil.which(definition["entrypoint"]) if "." not in definition["entrypoint"] else None
    if origin is None and executable is None:
        result["detail"] = "%s not installed (%s)" % (definition["name"], definition.get("install", ""))
        return result

    if origin is not None and origin.is_dir():
        digest = _sha256_tree(origin, (".py",))
    elif origin is not None:
        digest = _sha256_file(origin)
    else:
        digest = _sha256_file(Path(executable))

    result.update({
        "available": True,
        "resolved_path": str(origin) if origin is not None else executable,
        "sha256": digest,
        "version": _distribution_version(module),
        "detail": "module %s" % module,
    })
    return result


def _git_head(root: Path):
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


# ---------------------------------------------------------------------------
# Deterministic command plan
# ---------------------------------------------------------------------------

def _endpoint_base(endpoint: str) -> str:
    trimmed = endpoint.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if trimmed.endswith(suffix):
            return trimmed[: -len(suffix)]
    return trimmed


def _lm_eval_target_metric(task: str):
    base = task
    for suffix in ("_zeroshot", "_fewshot", "_n_shot", "_generative", "_multiple_choice"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    for candidate in sorted(LM_EVAL_TARGET_MAP, key=len, reverse=True):
        if base == candidate or base.startswith(candidate + "_"):
            return LM_EVAL_TARGET_MAP[candidate]
    return None


def build_plan(cfg: dict, checkpoint_sha: str) -> dict:
    model_id = cfg["model_id"] or ("wubu-" + checkpoint_sha[:16])
    artifact_root = _resolve_repo_path(cfg["artifact_dir"])
    endpoint_base = _endpoint_base(cfg["endpoint"])

    suite_plans = []
    for suite in cfg["suites"]:
        harness = _harness_defs(cfg)[suite]
        steps = []
        metadata = {}

        if suite == "lm_eval":
            output_path = artifact_root / "lm_eval" / "results.json"
            model_args = (
                "model=%s,base_url=%s,num_concurrent=%d,max_retries=%d,timeout=%d"
                % (model_id, cfg["endpoint"], cfg["lm_eval_num_concurrent"],
                   cfg["lm_eval_max_retries"], int(cfg["timeout_seconds"]))
            )
            argv = [
                "lm_eval",
                "--model", "local-completions",
                "--model_args", model_args,
                "--tasks", ",".join(cfg["lm_eval_tasks"]),
                "--output_path", str(output_path),
                "--batch_size", str(cfg["lm_eval_batch_size"]),
                "--seed", str(cfg["seed"]),
            ]
            if cfg["lm_eval_num_fewshot"] >= 0:
                argv += ["--num_fewshot", str(cfg["lm_eval_num_fewshot"])]
            steps.append({
                "id": "lm_eval.run",
                "argv": argv,
                "cwd": str(output_path.parent),
                "parser": "lm_eval_results_json",
                "produces": [str(output_path)],
                "tasks": list(cfg["lm_eval_tasks"]),
            })
            metadata = {
                "tasks": list(cfg["lm_eval_tasks"]),
                "target_metrics": [
                    _lm_eval_target_metric(task) for task in cfg["lm_eval_tasks"]
                ],
                "random_baseline_pct": {
                    task: LM_EVAL_RANDOM_BASELINE_PCT.get(task, 0.0)
                    for task in cfg["lm_eval_tasks"]
                },
                "scoring": "unmodified upstream lm_eval task default",
            }

        elif suite == "evalplus":
            for dataset in cfg["evalplus_datasets"]:
                dataset_dir = artifact_root / "evalplus" / dataset
                argv = [
                    "evalplus.evaluate",
                    "--model", model_id,
                    "--dataset", dataset,
                    "--backend", cfg["evalplus_backend"],
                    "--base-url", endpoint_base,
                    "--greedy",
                ]
                steps.append({
                    "id": "evalplus.%s" % dataset,
                    "argv": argv,
                    "cwd": str(dataset_dir),
                    "parser": "evalplus_stdout",
                    "dataset": dataset,
                    "produces": [],
                })
            metadata = {"datasets": list(cfg["evalplus_datasets"])}

        elif suite == "ruler":
            root = _resolve_repo_path(cfg["ruler_root"])
            entry = Path(cfg["ruler_entrypoint"]) if cfg["ruler_entrypoint"] else root / "run.sh"
            if not entry.is_absolute():
                entry = _resolve_repo_path(str(entry))
            argv = ["bash", str(entry), model_id, "synthetic"]
            steps.append({
                "id": "ruler.run",
                "argv": argv,
                "cwd": str(artifact_root / "ruler"),
                "parser": "ruler_json",
                "produces": [],
                "tasks": list(cfg["ruler_tasks"]),
                "context_lengths": list(cfg["ruler_context_lengths"]),
            })
            metadata = {
                "tasks": list(cfg["ruler_tasks"]),
                "context_lengths": list(cfg["ruler_context_lengths"]),
            }

        elif suite == "livecodebench":
            argv = [
                sys.executable, "-m", "lcb_runner.runner.main",
                "--model", model_id,
                "--scenario", cfg["livecodebench_scenario"],
                "--evaluate",
                "--release_version", cfg["livecodebench_release"],
                "--n", str(cfg["livecodebench_n"]),
                "--temperature", str(cfg["livecodebench_temperature"]),
            ]
            steps.append({
                "id": "livecodebench.run",
                "argv": argv,
                "cwd": str(artifact_root / "livecodebench"),
                "parser": "livecodebench_json",
                "produces": [],
                "release_version": cfg["livecodebench_release"],
                "scenario": cfg["livecodebench_scenario"],
            })
            metadata = {
                "release_version": cfg["livecodebench_release"],
                "scenario": cfg["livecodebench_scenario"],
                "n": cfg["livecodebench_n"],
                "temperature": cfg["livecodebench_temperature"],
            }

        elif suite == "swebench":
            predictions = cfg["swebench_predictions"] or str(
                artifact_root / "swebench" / "predictions.jsonl"
            )
            run_id = "wubu-frontier-" + checkpoint_sha[:12]
            argv = [
                sys.executable, "-m", "swebench.harness.run_evaluation",
                "--dataset_name", cfg["swebench_dataset"],
                "--predictions_path", predictions,
                "--max_workers", str(cfg["swebench_max_workers"]),
                "--run_id", run_id,
            ]
            step = {
                "id": "swebench.run",
                "argv": argv,
                "cwd": str(artifact_root / "swebench"),
                "parser": "swebench_json",
                "produces": [],
                "dataset": cfg["swebench_dataset"],
            }
            if cfg["swebench_predictions"]:
                step["requires_existing_file"] = predictions
            steps.append(step)
            metadata = {
                "dataset": cfg["swebench_dataset"],
                "run_id": run_id,
                "predictions_path": predictions,
                "predictions_supplied": bool(cfg["swebench_predictions"]),
            }

        else:  # wubuos
            smoke = _resolve_repo_path(cfg["wubuos_smoke_script"])
            binary = _resolve_repo_path(cfg["wubuos_bin"])
            argv = ["bash", str(smoke), str(binary)]
            steps.append({
                "id": "wubuos.smoke",
                "argv": argv,
                "cwd": str(artifact_root / "wubuos"),
                "parser": "wubuos_exit",
                "produces": [],
            })
            metadata = {"smoke_script": str(smoke), "binary": str(binary)}

        suite_plans.append({
            "suite": suite,
            "harness": harness,
            "steps": steps,
            "target_metrics": list(SUITE_TARGET_METRICS[suite]),
            "metadata": metadata,
        })

    plan = {
        "schema": PLAN_SCHEMA,
        "checkpoint_sha256": checkpoint_sha,
        "model_id": model_id,
        "endpoint": cfg["endpoint"],
        "seed": cfg["seed"],
        "suites": suite_plans,
    }
    plan["plan_sha256"] = _sha256_text(_canonical(plan))
    return plan


# ---------------------------------------------------------------------------
# Metric parsing
# ---------------------------------------------------------------------------

def _iter_json_docs(root: Path):
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.json")):
        try:
            document = _load_json(path)
        except GauntletError:
            continue
        yield path, document


def _exact_count_pair(block, value=None):
    """Return (correct, n) only when the upstream artifact states both."""
    if not isinstance(block, dict):
        return None
    correct = None
    total = None
    for key in ("correct", "num_correct", "n_correct"):
        if isinstance(block.get(key), int) and not isinstance(block.get(key), bool):
            correct = block[key]
            break
    for key in ("n", "total", "num_samples", "sample_count", "samples"):
        if isinstance(block.get(key), int) and not isinstance(block.get(key), bool):
            total = block[key]
            break
    if correct is not None and total is not None and total > 0 and 0 <= correct <= total:
        return correct, total
    samples = block.get("samples")
    if isinstance(samples, list) and samples:
        flags = []
        for sample in samples:
            if isinstance(sample, dict) and isinstance(sample.get("correct"), bool):
                flags.append(sample["correct"])
        if len(flags) == len(samples):
            return sum(1 for flag in flags if flag), len(flags)
    return None


def _find_key_numeric(document, keys):
    if isinstance(document, dict):
        for key in keys:
            value = document.get(key)
            if _is_finite(value):
                return float(value)
        for value in document.values():
            found = _find_key_numeric(value, keys)
            if found is not None:
                return found
    elif isinstance(document, list):
        for item in document:
            found = _find_key_numeric(item, keys)
            if found is not None:
                return found
    return None


def _to_percent(value: float) -> float:
    return float(value) * 100.0 if 0.0 <= float(value) <= 1.0 else float(value)


def parse_lm_eval_records(document, tasks) -> dict:
    if not isinstance(document, dict):
        return {}
    results = document.get("results")
    if not isinstance(results, dict):
        return {}
    records = {}
    baselines = {}
    for task in tasks:
        baselines[task] = LM_EVAL_RANDOM_BASELINE_PCT.get(
            _lm_eval_target_metric(task) or task, 0.0
        )
    for task in tasks:
        block = results.get(task)
        if not isinstance(block, dict):
            for key, value in results.items():
                if isinstance(value, dict) and (key == task or key.startswith(task + "_")):
                    block = value
                    break
        if not isinstance(block, dict):
            continue
        value = None
        for field in ("acc,none", "acc_norm,none", "exact_match,none", "pass@1,none"):
            if _is_finite(block.get(field)):
                value = float(block[field])
                break
        if value is None:
            acc_values = [
                float(item) for key, item in block.items()
                if key.startswith("acc") and _is_finite(item)
            ]
            if acc_values:
                value = max(acc_values)
        if value is None:
            continue
        target = _lm_eval_target_metric(task) or task
        percent = round(_to_percent(value), 4)
        counts = _exact_count_pair(block)
        if counts is None:
            records[target] = {
                "value": percent,
                "source": "lm_eval",
                "statistical": True,
                "ci95": None,
                "ci95_status": "upstream artifact did not expose exact correct/n counts",
            }
            continue
        correct, total = counts
        exact = round(100.0 * correct / total, 4)
        if abs(exact - percent) > 1e-4:
            percent = exact
        random_baseline = float(baselines.get(task, 0.0))
        explicit_constant = block.get("constant_baseline_pct")
        if _is_finite(explicit_constant):
            constant_baseline = float(explicit_constant)
        else:
            constant_baseline = constant_answer_baseline_pct(random_baseline, total)
        records[target] = metric_record(
            percent, correct, total, random_baseline, constant_baseline, "lm_eval"
        )
    return records


def parse_lm_eval_document(document, tasks) -> dict:
    return {
        key: record["value"]
        for key, record in parse_lm_eval_records(document, tasks).items()
        if _is_finite(record.get("value"))
    }


def parse_evalplus_records(stdout: str, dataset: str) -> dict:
    value = None
    for pattern in (
        r"Base\s*\+\s*Extra\s*\{[^{}]*?['\"]pass@1['\"]\s*:\s*([-0-9.eE+]+)",
        r"Base\s*\+\s*Extra[^\n]*\n[^\n{]*\{[^{}]*?['\"]pass@1['\"]\s*:\s*([-0-9.eE+]+)",
        r"['\"]pass@1['\"]\s*:\s*([-0-9.eE+]+)",
    ):
        matches = re.findall(pattern, stdout or "")
        if matches:
            value = float(matches[-1])
            break
    if value is None:
        return {}
    metric = {"humaneval": "humaneval_plus", "mbpp": "mbpp_plus"}.get(dataset, dataset)
    return {
        metric: {
            "value": round(_to_percent(value), 4),
            "source": "evalplus",
            "statistical": True,
            "ci95": None,
            "ci95_status": "evalplus stdout does not expose exact correct/n counts",
        }
    }


def parse_evalplus_stdout(stdout: str, dataset: str) -> dict:
    return {
        key: record["value"]
        for key, record in parse_evalplus_records(stdout, dataset).items()
    }


def parse_ruler_records(root: Path) -> dict:
    for _path, document in _iter_json_docs(root):
        if not isinstance(document, dict):
            continue
        tasks = document.get("tasks")
        if isinstance(tasks, dict):
            values = []
            pairs = []
            for entry in tasks.values():
                if isinstance(entry, dict):
                    value = entry.get("score")
                    count = _exact_count_pair(entry, value)
                    if _is_finite(value):
                        values.append(_to_percent(float(value)))
                    if count is not None and _is_finite(value):
                        pairs.append(count)
                elif _is_finite(entry):
                    values.append(_to_percent(float(entry)))
            if pairs and len(pairs) == len(values) and sum(n for _c, n in pairs) > 0:
                total = sum(n for _c, n in pairs)
                correct = sum(c for c, _n in pairs)
                return {"ruler_1m": metric_record(
                    100.0 * correct / total, correct, total, 0.0, 0.0, "ruler"
                )}
            if values:
                return {"ruler_1m": {
                    "value": round(sum(values) / len(values), 4),
                    "source": "ruler",
                    "statistical": True,
                    "ci95": None,
                    "ci95_status": "RULER task artifact did not expose exact counts",
                }}
        for key in ("ruler_1m", "average", "average_score", "avg"):
            value = document.get(key)
            if _is_finite(value):
                return {"ruler_1m": {
                    "value": round(_to_percent(float(value)), 4),
                    "source": "ruler",
                    "statistical": True,
                    "ci95": None,
                    "ci95_status": "RULER summary did not expose exact correct/n counts",
                }}
        found = _find_key_numeric(document, ("ruler_1m",))
        if found is not None:
            return {"ruler_1m": {
                "value": round(_to_percent(found), 4),
                "source": "ruler",
                "statistical": True,
                "ci95": None,
                "ci95_status": "RULER summary did not expose exact correct/n counts",
            }}
    return {}


def parse_ruler_directory(root: Path) -> dict:
    return {
        key: record["value"]
        for key, record in parse_ruler_records(root).items()
        if _is_finite(record.get("value"))
    }


def parse_livecodebench_records(root: Path) -> dict:
    for _path, document in _iter_json_docs(root):
        if not isinstance(document, dict):
            continue
        counts = _exact_count_pair(document, None)
        found = _find_key_numeric(document, ("pass@1", "pass_at_1", "pass@5", "pass@10"))
        if found is not None:
            if counts is not None:
                correct, total = counts
                return {"livecodebench_v6": metric_record(
                    100.0 * correct / total, correct, total, 0.0, 0.0,
                    "livecodebench"
                )}
            return {"livecodebench_v6": {
                "value": round(_to_percent(found), 4),
                "source": "livecodebench",
                "statistical": True,
                "ci95": None,
                "ci95_status": "LiveCodeBench artifact did not expose exact counts",
            }}
    return {}


def parse_livecodebench_directory(root: Path) -> dict:
    return {
        key: record["value"]
        for key, record in parse_livecodebench_records(root).items()
        if _is_finite(record.get("value"))
    }


def parse_swebench_records(root: Path) -> dict:
    for _path, document in _iter_json_docs(root):
        if not isinstance(document, dict):
            continue
        resolved = document.get("resolved_instances")
        total = document.get("total_instances")
        if _is_finite(resolved) and _is_finite(total) and float(total) > 0.0:
            return {"swebench_verified": metric_record(
                100.0 * float(resolved) / float(total), int(resolved), int(total),
                0.0, 0.0, "swebench"
            )}
        found = _find_key_numeric(document, ("swebench_verified", "resolved_pct"))
        if found is not None:
            return {"swebench_verified": {
                "value": round(_to_percent(found), 4),
                "source": "swebench",
                "statistical": True,
                "ci95": None,
                "ci95_status": "SWE-bench summary did not expose resolved/total counts",
            }}
    return {}


def parse_swebench_directory(root: Path) -> dict:
    return {
        key: record["value"]
        for key, record in parse_swebench_records(root).items()
        if _is_finite(record.get("value"))
    }


def parse_step_records(step: dict, stdout: str, artifact_root: Path) -> dict:
    parser = step.get("parser")
    cwd = Path(step.get("cwd", ""))
    if parser == "lm_eval_results_json":
        for produced in step.get("produces", []):
            path = _resolve_repo_path(produced)
            if path.is_file():
                return parse_lm_eval_records(_load_json(path), step.get("tasks", []))
        return {}
    if parser == "evalplus_stdout":
        return parse_evalplus_records(stdout, step.get("dataset", ""))
    if parser == "ruler_json":
        return parse_ruler_records(cwd)
    if parser == "livecodebench_json":
        return parse_livecodebench_records(cwd)
    if parser == "swebench_json":
        return parse_swebench_records(cwd)
    if parser == "wubuos_exit":
        return {"wubuos_smoke": metric_record(
            100.0, 0, 0, 0.0, 0.0, "wubuos_smoke", statistical=False
        )}
    return {}


def parse_step_metrics(step: dict, stdout: str, artifact_root: Path) -> dict:
    return {
        key: record["value"]
        for key, record in parse_step_records(step, stdout, artifact_root).items()
        if _is_finite(record.get("value"))
    }


def collect_artifacts(root: Path) -> list[dict]:
    if not root.is_dir():
        return []
    artifacts = []
    total = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        if total > ARTIFACT_BUDGET_BYTES:
            raise GauntletError(EXIT_SUITE_FAILED, "artifact budget exceeded under %s" % root)
        artifacts.append({
            "path": str(path),
            "bytes": size,
            "sha256": _sha256_file(path),
        })
    return artifacts


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _resolve_command(argv: list[str]):
    if not argv:
        return None
    first = str(argv[0])
    if first in ("bash", "sh"):
        return shutil.which(first)
    if first.endswith(".py") or os.sep in first:
        path = Path(first)
        if not path.is_absolute():
            path = _resolve_repo_path(first)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    if "." in first:
        top = first.split(".")[0]
        return first if _module_origin(top) is not None else None
    return shutil.which(first)


def execute_suite(suite: str, suite_plan: dict, cfg: dict,
                  artifact_root: Path, harness: dict) -> dict:
    result = {
        "suite": suite,
        "status": "planned",
        "steps": [],
        "metrics": {},
        "metric_details": {},
        "error": None,
    }
    if not harness.get("available"):
        result["status"] = "missing_harness"
        result["error"] = harness.get("detail") or "harness is not installed"
        return result

    for step in suite_plan.get("steps", []):
        cwd = Path(step.get("cwd", artifact_root))
        cwd.mkdir(parents=True, exist_ok=True)
        required = step.get("requires_existing_file")
        if required and not Path(required).is_file():
            result["status"] = "failed"
            result["error"] = "required input file missing: %s" % required
            return result
        command = _resolve_command(step["argv"])
        if command is None:
            result["status"] = "missing_harness"
            result["error"] = "command not found: %s" % step["argv"][0]
            return result

        started = time.monotonic()
        try:
            proc = subprocess.run(
                [str(part) for part in step["argv"]],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=cfg["timeout_seconds"],
                check=False,
            )
        except subprocess.TimeoutExpired:
            result["status"] = "failed"
            result["error"] = "step %s timed out after %.1fs" % (
                step["id"], cfg["timeout_seconds"]
            )
            return result
        except OSError as exc:
            result["status"] = "failed"
            result["error"] = "step %s could not start: %s" % (step["id"], exc)
            return result
        duration = time.monotonic() - started

        result["steps"].append({
            "id": step["id"],
            "argv": [str(part) for part in step["argv"]],
            "cwd": str(cwd),
            "exit_code": proc.returncode,
            "duration_s": round(duration, 4),
            "stdout_sha256": _sha256_text(proc.stdout),
            "stderr_sha256": _sha256_text(proc.stderr),
            "stdout_bytes": len(proc.stdout.encode("utf-8")),
            "stderr_bytes": len(proc.stderr.encode("utf-8")),
            "stdout_tail": _tail(proc.stdout),
            "stderr_tail": _tail(proc.stderr),
        })
        if proc.returncode != 0:
            result["status"] = "failed"
            result["error"] = "step %s exited with rc=%d: %s" % (
                step["id"], proc.returncode, _tail(proc.stderr or proc.stdout, 240)
            )
            return result
        step_records = parse_step_records(step, proc.stdout, artifact_root)
        for name, record in step_records.items():
            result["metric_details"][name] = record
            if _is_finite(record.get("value")):
                result["metrics"][name] = record["value"]

    result["status"] = "passed"
    return result


# ---------------------------------------------------------------------------
# Comparison against published targets
# ---------------------------------------------------------------------------

def build_comparison(metrics: dict, targets: dict) -> dict:
    comparison = {}
    for model_name, model in targets.get("targets", {}).items():
        model_metrics = model.get("metrics", {})
        per_model = {}
        for metric_name, measured in metrics.items():
            definition = model_metrics.get(metric_name)
            if definition is None:
                per_model[metric_name] = {
                    "measured": measured,
                    "target": None,
                    "delta_pp": None,
                    "status": "no_published_target",
                }
                continue
            target_value = definition.get("value")
            if target_value is None:
                per_model[metric_name] = {
                    "measured": measured,
                    "target": None,
                    "delta_pp": None,
                    "status": "target_unreported",
                    "note": definition.get("note", ""),
                }
                continue
            delta = float(measured) - float(target_value)
            per_model[metric_name] = {
                "measured": measured,
                "target": float(target_value),
                "delta_pp": round(delta, 4),
                "status": "win" if delta > 0.0 else ("lose" if delta < 0.0 else "tie"),
                "source": definition.get("source"),
            }
        comparison[model_name] = per_model
    return comparison


SCORECARD_ROW_SCHEMA = "wubu.frontier.scorecard.row/1"


def build_scorecard_records(document: dict) -> list[dict]:
    """Build deterministic, manifest-bound scorecard rows (no timestamps)."""
    checkpoint_sha = (document.get("checkpoint") or {}).get("sha256")
    manifest_sha = (document.get("manifest") or {}).get("manifest_sha256")
    rows = []
    for suite in sorted(document.get("suites", {})):
        block = document["suites"][suite]
        details = block.get("metric_details") or {}
        metrics = sorted(block.get("metrics", {}))
        if not metrics:
            rows.append({
                "schema": SCORECARD_ROW_SCHEMA,
                "suite": suite,
                "metric": None,
                "status": block.get("status"),
                "score_pct": None,
                "ci95_lower_pct": None,
                "ci95_upper_pct": None,
                "n": 0,
                "correct": 0,
                "planted_gate_passed": None,
                "checkpoint_sha256": checkpoint_sha,
                "manifest_sha256": manifest_sha,
            })
            continue
        for metric in metrics:
            detail = details.get(metric, {})
            ci = detail.get("ci95") or {}
            planted = detail.get("planted_failure") or {}
            interval = ci if isinstance(ci, dict) else {}
            rows.append({
                "schema": SCORECARD_ROW_SCHEMA,
                "suite": suite,
                "metric": metric,
                "status": block.get("status"),
                "score_pct": detail.get("value", block["metrics"][metric]),
                "ci95_lower_pct": interval.get("lower_pct"),
                "ci95_upper_pct": interval.get("upper_pct"),
                "n": interval.get("n", 0),
                "correct": interval.get("correct", 0),
                "planted_gate_passed": planted.get("gate_passed"),
                "checkpoint_sha256": checkpoint_sha,
                "manifest_sha256": manifest_sha,
            })
    rows.sort(key=lambda row: (row["suite"], row["metric"] or ""))
    return rows


def serialize_scorecard_jsonl(document: dict) -> bytes:
    records = build_scorecard_records(document)
    lines = [json.dumps(row, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=True, allow_nan=False) for row in records]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


# ---------------------------------------------------------------------------
# Report + manifest
# ---------------------------------------------------------------------------

def _binary_block(path: Path) -> dict:
    present = path.is_file()
    return {
        "path": str(path),
        "present": present,
        "sha256": _sha256_file(path) if present else None,
        "size_bytes": path.stat().st_size if present else None,
    }


def _git_block() -> dict:
    def run(*args):
        try:
            proc = subprocess.run(
                ["git", *args], cwd=str(REPO_ROOT),
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    return {"head": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD")}


def build_manifest(cfg: dict, sealed: dict, sealed_verification: dict, targets_path: Path,
                   targets_document: dict, plan: dict, harnesses: dict,
                   suite_results: dict, artifacts: dict, binary_blocks: dict) -> dict:
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "checkpoint": {
            "source_path": sealed["source_path"],
            "sha256": sealed["sha256"],
            "size_bytes": sealed["size_bytes"],
            "sealed_copy_path": sealed["sealed_copy_path"],
            "sealed_copy_sha256": sealed["sealed_copy_sha256"],
            "sealed_copy_mode": sealed["sealed_copy_mode"],
            "read_only": sealed["read_only"],
            "verification": sealed_verification,
        },
        "binaries": binary_blocks,
        "targets": {
            "path": str(targets_path),
            "sha256": _sha256_file(targets_path),
            "model_count": len(targets_document.get("targets", {})),
            "reference_numbers": count_reference_numbers(targets_document),
        },
        "harnesses": harnesses,
        "plan_sha256": plan["plan_sha256"],
        "config_fingerprint": cfg["fingerprint"],
        "seed": cfg["seed"],
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "git": _git_block(),
        "artifacts": artifacts,
        "suites": {
            suite: {
                "status": block.get("status"),
                "metrics": block.get("metrics", {}),
                "metric_details": block.get("metric_details", {}),
                "step_exit_codes": [step.get("exit_code") for step in block.get("steps", [])],
            }
            for suite, block in suite_results.items()
        },
    }
    manifest["manifest_sha256"] = _sha256_text(_canonical(manifest))
    return manifest


def validate_wilson_detail(suite: str, metric: str, detail: dict) -> list[str]:
    """Recompute the Wilson interval from its own correct/n counts.

    The validator never trusts a recorded interval: a fabricated ``[0, 99]``
    bound around ``1/8`` is rejected even when it is ordered around the score.
    """
    interval = detail.get("ci95")
    if not isinstance(interval, dict):
        return []
    correct = interval.get("correct")
    n = interval.get("n")
    if (isinstance(correct, bool) or isinstance(n, bool)
            or not isinstance(correct, int) or not isinstance(n, int)
            or n <= 0 or correct < 0 or correct > n):
        return ["suite %s metric %s Wilson interval lacks valid correct/n counts"
                % (suite, metric)]
    expected = wilson_ci95(correct, n)
    problems = []
    for field in ("lower_pct", "upper_pct", "score_pct"):
        recorded = interval.get(field)
        if (not _is_finite(recorded)
                or abs(float(recorded) - expected[field]) > CI_COMPARE_TOLERANCE_PCT):
            problems.append(
                "suite %s metric %s Wilson %s %r does not match correct/n %d/%d (exact %r)"
                % (suite, metric, field, recorded, correct, n, expected[field])
            )
    value = detail.get("value")
    if (_is_finite(value)
            and abs(float(value) - expected["score_pct"]) > CI_COMPARE_TOLERANCE_PCT):
        problems.append(
            "suite %s metric %s value %r is not the exact correct/n score %r"
            % (suite, metric, value, expected["score_pct"])
        )
    return problems


def validate_report(document: dict, cfg: dict,
                    check_validation_block: bool = True) -> list[str]:
    problems = []
    if not isinstance(document, dict):
        return ["report root must be an object"]
    if document.get("schema") != REPORT_SCHEMA:
        problems.append("report schema is not %s" % REPORT_SCHEMA)
    if document.get("live_checkpoint") is not True:
        problems.append("report.live_checkpoint must be true")
    checkpoint = document.get("checkpoint")
    if not isinstance(checkpoint, dict):
        problems.append("report.checkpoint is missing")
    else:
        digest = checkpoint.get("sha256")
        if not (isinstance(digest, str) and len(digest) == 64
                and all(ch in "0123456789abcdef" for ch in digest)):
            problems.append("report.checkpoint.sha256 must be a 64-hex digest")
    plan = document.get("plan")
    if not isinstance(plan, dict):
        problems.append("report.plan is missing")
    else:
        plan_copy = dict(plan)
        recorded = plan_copy.pop("plan_sha256", None)
        if recorded != _sha256_text(_canonical(plan_copy)):
            problems.append("report.plan.plan_sha256 does not match the plan payload")
    manifest = document.get("manifest")
    if not isinstance(manifest, dict):
        problems.append("report.manifest is missing")
    else:
        if manifest.get("schema") != MANIFEST_SCHEMA:
            problems.append("report.manifest.schema is wrong")
        manifest_copy = dict(manifest)
        recorded = manifest_copy.pop("manifest_sha256", None)
        if recorded != _sha256_text(_canonical(manifest_copy)):
            problems.append("report.manifest.manifest_sha256 does not match the manifest payload")
        if manifest.get("checkpoint", {}).get("sha256") != (checkpoint or {}).get("sha256"):
            problems.append("manifest checkpoint digest differs from report checkpoint digest")
        if manifest.get("checkpoint", {}).get("verification", {}).get("unchanged") is not True:
            problems.append("manifest checkpoint verification is not sealed and unchanged")
        if manifest.get("plan_sha256") != (plan or {}).get("plan_sha256"):
            problems.append("manifest plan digest differs from report plan digest")
        if document.get("manifest_sha256") != manifest.get("manifest_sha256"):
            problems.append("report.manifest_sha256 differs from manifest.manifest_sha256")
    suites = document.get("suites")
    if not isinstance(suites, dict):
        problems.append("report.suites is missing")
    else:
        for suite in cfg["suites"]:
            block = suites.get(suite)
            if not isinstance(block, dict):
                problems.append("suite %s is missing from the report" % suite)
                continue
            status = block.get("status")
            if status not in ("planned", "passed", "failed", "missing_harness"):
                problems.append("suite %s has invalid status %r" % (suite, status))
            details = block.get("metric_details")
            if not isinstance(details, dict):
                problems.append("suite %s is missing metric_details" % suite)
                continue
            for metric, measured in block.get("metrics", {}).items():
                declared = SUITE_TARGET_METRICS.get(suite)
                if declared is not None and metric not in declared:
                    problems.append(
                        "suite %s metric %s is not a declared metric for that suite"
                        % (suite, metric)
                    )
                detail = details.get(metric)
                if not isinstance(detail, dict):
                    problems.append("suite %s metric %s has no detail record" % (suite, metric))
                    continue
                if not _is_finite(detail.get("value")) or abs(
                        float(detail["value"]) - float(measured)) > 1e-4:
                    problems.append("suite %s metric %s detail/value mismatch" % (suite, metric))
                if detail.get("statistical") is not True:
                    if (detail.get("source") not in NON_STATISTICAL_METRIC_SOURCES
                            or metric not in NON_STATISTICAL_METRIC_SOURCES):
                        problems.append(
                            "suite %s metric %s declares statistical=false but its source "
                            "%r is a scored statistical metric" % (suite, metric, detail.get("source"))
                        )
                    continue
                interval = detail.get("ci95")
                if isinstance(interval, dict):
                    lower = interval.get("lower_pct")
                    upper = interval.get("upper_pct")
                    if not (_is_finite(lower) and _is_finite(upper)
                            and 0.0 <= float(lower) <= float(measured) <= float(upper) <= 100.0):
                        problems.append(
                            "suite %s metric %s has invalid Wilson bounds" % (suite, metric)
                        )
                    if interval.get("method") != "wilson_score":
                        problems.append(
                            "suite %s metric %s uses non-Wilson interval" % (suite, metric)
                        )
                    problems.extend(validate_wilson_detail(suite, metric, detail))
                elif status == "passed":
                    problems.append(
                        "suite %s metric %s lacks exact Wilson bounds" % (suite, metric)
                    )
                planted = detail.get("planted_failure")
                if not isinstance(planted, dict):
                    problems.append(
                        "suite %s metric %s lacks planted-failure control" % (suite, metric)
                    )
                    continue
                gate = planted.get("gate_passed")
                rejected = planted.get("rejected_as_planted")
                if not isinstance(gate, bool):
                    problems.append(
                        "suite %s metric %s planted-failure gate verdict is missing" % (suite, metric)
                    )
                if not isinstance(rejected, bool):
                    problems.append(
                        "suite %s metric %s planted-failure rejection verdict is missing"
                        % (suite, metric)
                    )
                elif isinstance(gate, bool) and rejected == gate:
                    problems.append(
                        "suite %s metric %s planted-failure gate and rejection verdicts "
                        "must be complementary" % (suite, metric)
                    )
                controls = [
                    planted.get("random_baseline_pct"),
                    planted.get("constant_baseline_pct"),
                ]
                if not all(_is_finite(value) for value in controls):
                    problems.append(
                        "suite %s metric %s planted-failure controls are missing" % (suite, metric)
                    )
                    continue
                lower = planted.get("candidate_ci95_lower_pct")
                if not _is_finite(lower):
                    problems.append(
                        "suite %s metric %s planted-failure lower bound is missing"
                        % (suite, metric)
                    )
                    continue
                if interval is not None and _is_finite(interval.get("lower_pct")):
                    if abs(float(lower)
                           - float(interval["lower_pct"])) > CI_COMPARE_TOLERANCE_PCT:
                        problems.append(
                            "suite %s metric %s planted-failure lower bound disagrees "
                            "with the Wilson interval" % (suite, metric)
                        )
                if isinstance(gate, bool):
                    expected = float(lower) > max(
                        float(controls[0]), float(controls[1])
                    )
                    if gate != expected:
                        problems.append(
                            "suite %s metric %s planted-failure verdict disagrees with controls"
                            % (suite, metric)
                        )
    if document.get("executed") is True:
        for suite in cfg["suites"]:
            block = suites.get(suite) if isinstance(suites, dict) else None
            if isinstance(block, dict) and block.get("status") != "passed":
                problems.append(
                    "executed suite %s did not pass (status=%s)"
                    % (suite, block.get("status"))
                )
    if document.get("targets", {}).get("sha256") != document.get("targets_sha256"):
        problems.append("targets digest mismatch")
    scorecard = document.get("scorecard")
    if isinstance(scorecard, dict):
        rebuilt = serialize_scorecard_jsonl(document)
        if scorecard.get("sha256") != _sha256_bytes(rebuilt):
            problems.append("report.scorecard.sha256 does not match deterministic JSONL")
        if scorecard.get("rows") != len(build_scorecard_records(document)):
            problems.append("report.scorecard.rows does not match deterministic JSONL")
    if check_validation_block:
        validation = document.get("validation")
        if not isinstance(validation, dict):
            problems.append("report.validation is missing")
        elif validation.get("passed") != (not problems):
            problems.append("report.validation.passed is inconsistent with the document")
    return problems


def run_live(cfg: dict, targets_path: Path) -> dict:
    if not cfg["checkpoint"]:
        raise GauntletError(EXIT_CHECKPOINT, "--checkpoint is required for live checkpoint mode")
    checkpoint_path = Path(cfg["checkpoint"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    targets_document = load_targets(targets_path)

    artifact_root = _resolve_repo_path(cfg["artifact_dir"])
    artifact_root.mkdir(parents=True, exist_ok=True)
    sealed = seal_checkpoint(checkpoint_path, artifact_root / "sealed")
    plan = build_plan(cfg, sealed["sha256"])
    harnesses = {suite: detect_harness(suite, cfg) for suite in cfg["suites"]}

    suite_results = {}
    suite_artifacts = {}
    for suite in cfg["suites"]:
        suite_dir = artifact_root / suite
        if cfg["execute"]:
            suite_results[suite] = execute_suite(
                suite, next(item for item in plan["suites"] if item["suite"] == suite),
                cfg, artifact_root, harnesses[suite],
            )
            try:
                suite_artifacts[suite] = collect_artifacts(suite_dir)
            except GauntletError as exc:
                suite_results[suite] = {
                    "suite": suite,
                    "status": "failed",
                    "steps": suite_results[suite].get("steps", []),
                    "metrics": suite_results[suite].get("metrics", {}),
                    "metric_details": suite_results[suite].get("metric_details", {}),
                    "error": exc.message,
                }
                suite_artifacts[suite] = []
        else:
            suite_results[suite] = {
                "suite": suite,
                "status": "planned",
                "steps": [],
                "metrics": {},
                "metric_details": {},
                "error": None,
            }
            suite_artifacts[suite] = []

    sealed_verification = verify_sealed(sealed)

    metrics = {}
    for block in suite_results.values():
        metrics.update(block.get("metrics", {}))
    comparison = build_comparison(metrics, targets_document)

    binary_blocks = {
        "wubu_fast": _binary_block(_resolve_repo_path(cfg["bin"])),
        "wubuos": _binary_block(_resolve_repo_path(cfg["wubuos_bin"])),
    }
    manifest = build_manifest(
        cfg, sealed, sealed_verification, targets_path, targets_document, plan,
        harnesses, suite_results, suite_artifacts, binary_blocks,
    )

    document = {
        "schema": REPORT_SCHEMA,
        "live_checkpoint": True,
        "executed": bool(cfg["execute"]),
        "generated_unix": int(time.time()),
        "seed": cfg["seed"],
        "config": {key: cfg[key] for key in cfg if key != "fingerprint"},
        "config_fingerprint": cfg["fingerprint"],
        "checkpoint": {
            "source_path": sealed["source_path"],
            "sha256": sealed["sha256"],
            "size_bytes": sealed["size_bytes"],
            "sealed_copy_path": sealed["sealed_copy_path"],
            "sealed_copy_sha256": sealed["sealed_copy_sha256"],
            "sealed_copy_mode": sealed["sealed_copy_mode"],
            "read_only": True,
            "verification": sealed_verification,
        },
        "targets": {
            "path": str(targets_path),
            "sha256": _sha256_file(targets_path),
            "models": list(targets_document.get("targets", {})),
            "reference_numbers": count_reference_numbers(targets_document),
        },
        "targets_sha256": _sha256_file(targets_path),
        "harnesses": harnesses,
        "plan": plan,
        "suites": suite_results,
        "metrics": metrics,
        "comparison": comparison,
        "manifest": manifest,
        "manifest_sha256": manifest["manifest_sha256"],
    }
    scorecard_bytes = serialize_scorecard_jsonl(document)
    document["scorecard"] = {
        "schema": SCORECARD_ROW_SCHEMA,
        "rows": len(build_scorecard_records(document)),
        "sha256": _sha256_bytes(scorecard_bytes),
    }
    problems = validate_report(document, cfg, check_validation_block=False)
    document["validation"] = {"passed": not problems, "problems": problems}
    return document


# ---------------------------------------------------------------------------
# Deterministic offline self-test
# ---------------------------------------------------------------------------

def _selftest_targets(tmp: Path) -> dict:
    document = load_targets(_resolve_repo_path(DEFAULT_TARGETS))
    good = {
        "schema": TARGETS_SCHEMA,
        "retrieved": "2026-12-27",
        "retrieval_tool": "keenable",
        "targets": {},
    }
    for name in REQUIRED_TARGET_MODELS:
        good["targets"][name] = {
            "sources": {
                "primary": {"title": "synthetic", "url": "https://example.invalid/primary"}
            },
            "metrics": {
                "mmlu": {"value": 50.0, "source": "primary"},
                "gsm8k": {"value": None, "note": "not reported"},
            },
        }
    return {"reference": document, "fixture": good}


def run_self_test() -> dict:
    checks = []
    failures = []

    def check(name, condition, detail=""):
        checks.append({"name": name, "ok": bool(condition), "detail": detail})
        if not condition:
            failures.append("%s%s" % (name, (": " + detail) if detail else ""))

    with tempfile.TemporaryDirectory(prefix="wubu_frontier_selftest_") as tmp_name:
        tmp = Path(tmp_name)

        # 1. canonical bytes and digests
        left = _sha256_text(_canonical({"b": [1, 2], "a": {"y": 2, "x": 1}}))
        right = _sha256_text(_canonical({"a": {"x": 1, "y": 2}, "b": [1, 2]}))
        check("digest_canonical_order_independent", left == right)
        interval = wilson_ci95(50, 100)
        check("wilson_interval_exact_bounds",
              interval["method"] == "wilson_score"
              and 0.0 < interval["lower_pct"] < 50.0 < interval["upper_pct"] < 100.0
              and interval["half_width_pp"] > 0.0)
        random_planted = metric_record(25.0, 25, 100, 25.0, 25.0, "selftest")
        check("planted_random_constant_rejected",
              random_planted["planted_failure"]["gate_passed"] is False
              and random_planted["planted_failure"]["rejected_as_planted"] is True)
        strong_candidate = metric_record(75.0, 75, 100, 25.0, 25.0, "selftest")
        check("planted_strong_candidate_passes",
              strong_candidate["planted_failure"]["gate_passed"] is True)
        try:
            json.loads('{"x": NaN}', parse_constant=_reject_constant)
            rejected = False
        except ValueError:
            rejected = True
        check("non_finite_json_rejected", rejected)

        # 2. published targets validation + malformed fixtures
        loaded = _selftest_targets(tmp)
        reference_problems = validate_targets(loaded["reference"])
        check("published_targets_valid", not reference_problems,
              "; ".join(reference_problems[:3]))
        fixture_ok = validate_targets(loaded["fixture"])
        check("synthetic_targets_valid", not fixture_ok, "; ".join(fixture_ok[:3]))

        malformed_cases = []
        missing_schema = json.loads(json.dumps(loaded["fixture"]))
        missing_schema.pop("schema")
        malformed_cases.append(("missing_schema", missing_schema))

        missing_source = json.loads(json.dumps(loaded["fixture"]))
        missing_source["targets"]["Qwen3-0.6B"]["metrics"]["mmlu"].pop("source")
        malformed_cases.append(("unknown_source", missing_source))

        null_without_note = json.loads(json.dumps(loaded["fixture"]))
        null_without_note["targets"]["Qwen3-0.6B"]["metrics"]["gsm8k"] = {"value": None}
        malformed_cases.append(("null_without_note", null_without_note))

        missing_model = json.loads(json.dumps(loaded["fixture"]))
        missing_model["targets"].pop("Claude-Opus-5.5")
        malformed_cases.append(("missing_required_model", missing_model))

        non_finite = json.loads(json.dumps(loaded["fixture"]))
        non_finite["targets"]["Qwen3-0.6B"]["metrics"]["mmlu"]["value"] = float("nan")
        malformed_cases.append(("non_finite_value", non_finite))

        for label, fixture in malformed_cases:
            check("malformed_targets_rejected_%s" % label,
                  bool(validate_targets(fixture)))

        # 3. config validation
        parser = build_parser()
        args = parser.parse_args(["--checkpoint", "x.wubu", "--suites", "lm_eval"])
        cfg = normalize_config(args)
        plan_a = build_plan(cfg, "a" * 64)
        plan_b = build_plan(normalize_config(parser.parse_args(
            ["--checkpoint", "x.wubu", "--suites", "lm_eval"]
        )), "a" * 64)
        check("plan_deterministic", plan_a["plan_sha256"] == plan_b["plan_sha256"])

        bad_args_list = [
            ["--suites", "not_a_suite"],
            ["--suites", "lm_eval", "--seed", "-1"],
            ["--suites", "lm_eval", "--lm-eval-tasks", ""],
            ["--suites", "lm_eval", "--lm-eval-tasks", "mmlu,mmlu"],
            ["--suites", "evalplus", "--evalplus-datasets", "unknown"],
            ["--suites", "ruler", "--ruler-context-lengths", "0,4096"],
            ["--suites", "ruler", "--ruler-context-lengths", "4096,4096"],
            ["--suites", "livecodebench", "--livecodebench-n", "0"],
            ["--suites", "swebench", "--swebench-max-workers", "0"],
            ["--suites", "lm_eval", "--endpoint", "ftp://bad"],
            ["--suites", "lm_eval", "--timeout-seconds", "0"],
        ]
        rejected_all = True
        for bad in bad_args_list:
            try:
                normalize_config(parser.parse_args(bad))
                rejected_all = False
                failures.append("config accepted: %s" % " ".join(bad))
            except GauntletError:
                continue
        check("invalid_configs_rejected", rejected_all)

        # 4. full plan covers every upstream harness and never wraps questions
        full_cfg = normalize_config(parser.parse_args([]))
        full_plan = build_plan(full_cfg, "b" * 64)
        plan_suites = [item["suite"] for item in full_plan["suites"]]
        check("plan_covers_required_suites", plan_suites == list(SUITES))
        check("plan_includes_ruler_1m",
              1000000 in full_plan["suites"][2]["metadata"]["context_lengths"])
        upstream_map = {
            "lm_eval": "lm_eval",
            "evalplus": "evalplus.evaluate",
            "ruler": "bash",
            "livecodebench": "lcb_runner.runner.main",
            "swebench": "swebench.harness.run_evaluation",
            "wubuos": "bash",
        }
        honest = True
        for item in full_plan["suites"]:
            suite = item["suite"]
            expected = upstream_map[suite]
            argv = item["steps"][0]["argv"]
            if expected not in " ".join(argv):
                honest = False
                failures.append("suite %s does not invoke upstream %s" % (suite, expected))
            if item["harness"].get("custom_quiz_wrapper") is not False:
                honest = False
                failures.append("suite %s declares a custom quiz wrapper" % suite)
        check("zero_custom_quiz_wrappers", honest)
        lcb_args = full_plan["suites"][3]["steps"][0]["argv"]
        check("livecodebench_pinned_release", "--release_version" in lcb_args)
        swe_args = full_plan["suites"][4]["steps"][0]["argv"]
        check("swebench_verified_dataset",
              "SWE-bench/SWE-bench_Verified" in swe_args)
        check("lm_eval_includes_aime24_and_aime25",
              "aime24" in full_cfg["lm_eval_tasks"]
              and "aime25" in full_cfg["lm_eval_tasks"])
        check("lm_eval_includes_mmlu_pro_and_gpqa_diamond",
              "mmlu_pro" in full_cfg["lm_eval_tasks"]
              and "gpqa_diamond" in full_cfg["lm_eval_tasks"])

        # 5. atomic -o write: a failed run must not touch an existing report
        sentinel = "sentinel-report\n"
        out_path = tmp / "report.json"
        out_path.write_text(sentinel, encoding="utf-8")
        try:
            run_live(cfg, _resolve_repo_path(DEFAULT_TARGETS))
            missing_checkpoint_exit = EXIT_OK
        except GauntletError as exc:
            missing_checkpoint_exit = exc.code
        check("missing_checkpoint_fails_closed",
              missing_checkpoint_exit == EXIT_CHECKPOINT)
        check("failed_run_preserved_output",
              out_path.read_text(encoding="utf-8") == sentinel)
        _atomic_write_text(out_path, '{"ok": true}\n')
        leftovers = list(tmp.glob(".report.json.*.tmp"))
        check("atomic_write_replaces_without_temp_leftover",
              out_path.read_text(encoding="utf-8") == '{"ok": true}\n' and not leftovers)

        # 6. sealed checkpoint: read-only copy + mutation detection
        checkpoint = tmp / "model.wubu"
        checkpoint.write_bytes(b"WUBU-SEALED-TEST-CHECKPOINT" * 64)
        sealed = seal_checkpoint(checkpoint, tmp / "sealed")
        copy_path = Path(sealed["sealed_copy_path"])
        check("sealed_copy_read_only",
              stat.S_IMODE(copy_path.stat().st_mode) & 0o222 == 0)
        check("sealed_copy_digest_matches",
              sealed["sealed_copy_sha256"] == sealed["sha256"])
        check("sealed_copy_verification_ok",
              verify_sealed(sealed)["unchanged"] is True)
        resealed = seal_checkpoint(checkpoint, tmp / "sealed")
        check("sealed_copy_reseal_idempotent",
              resealed["sha256"] == sealed["sha256"]
              and verify_sealed(resealed)["unchanged"] is True)
        original_bytes = checkpoint.read_bytes()
        checkpoint.write_bytes(b"mutated" + original_bytes)
        mutated_detected = False
        try:
            verify_sealed(sealed)
        except GauntletError as exc:
            mutated_detected = exc.code == EXIT_CHECKPOINT
        check("checkpoint_mutation_detected", mutated_detected)
        checkpoint.write_bytes(original_bytes)
        check("restored_checkpoint_verifies", verify_sealed(sealed)["unchanged"] is True)

        empty_checkpoint = tmp / "empty.wubu"
        empty_checkpoint.write_bytes(b"")
        empty_rejected = False
        try:
            seal_checkpoint(empty_checkpoint, tmp / "sealed_empty")
        except GauntletError as exc:
            empty_rejected = exc.code == EXIT_CHECKPOINT
        check("empty_checkpoint_rejected", empty_rejected)

        # 7. live checkpoint mode end-to-end with the local wubuos harness
        live_ckpt = tmp / "live.wubu"
        live_ckpt.write_bytes(b"WUBU-LIVE-SELFTEST-CHECKPOINT" * 64)
        fake_bin = tmp / "wubuos"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        fake_smoke = tmp / "smoke.sh"
        fake_smoke.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_smoke.chmod(0o755)
        live_out = tmp / "live_report.json"
        live_args = parser.parse_args([
            "--checkpoint", str(live_ckpt),
            "--suites", "wubuos",
            "--wubuos-bin", str(fake_bin),
            "--wubuos-smoke-script", str(fake_smoke),
            "--artifact-dir", str(tmp / "artifacts"),
            "-o", str(live_out),
            "--execute",
        ])
        live_cfg = normalize_config(live_args)
        live_report = run_live(live_cfg, _resolve_repo_path(DEFAULT_TARGETS))
        _atomic_write_text(live_out, json.dumps(live_report, indent=2, sort_keys=True) + "\n")
        reloaded = _load_json(live_out)
        check("live_checkpoint_report_roundtrips",
              reloaded["checkpoint"]["sha256"] == live_report["checkpoint"]["sha256"])
        check("live_execute_passed_wubuos",
              reloaded["suites"]["wubuos"]["status"] == "passed")
        check("live_execute_metric_present",
              reloaded["metrics"].get("wubuos_smoke") == 100.0)
        check("live_execute_manifest_digest_stable",
              reloaded["manifest"]["manifest_sha256"] == reloaded["manifest_sha256"])
        check("live_report_valid", reloaded["validation"]["passed"] is True,
              "; ".join(reloaded["validation"]["problems"][:3]))
        scorecard_a = serialize_scorecard_jsonl(reloaded)
        scorecard_b = serialize_scorecard_jsonl(reloaded)
        scorecard_rows = [json.loads(line) for line in scorecard_a.decode("utf-8").splitlines()]
        check("scorecard_jsonl_deterministic",
              scorecard_a == scorecard_b and scorecard_rows)
        check("scorecard_jsonl_bound_to_checkpoint_and_manifest",
              all(row.get("checkpoint_sha256") == reloaded["checkpoint"]["sha256"]
                  and row.get("manifest_sha256") == reloaded["manifest_sha256"]
                  for row in scorecard_rows))
        check("scorecard_digest_matches",
              hashlib.sha256(scorecard_a).hexdigest() == reloaded["scorecard"]["sha256"])
        tampered = json.loads(json.dumps(reloaded))
        tampered["manifest"]["checkpoint"]["sha256"] = "0" * 64
        tampered["manifest"].pop("manifest_sha256")
        tampered["manifest"]["manifest_sha256"] = _sha256_text(_canonical(tampered["manifest"]))
        tampered["manifest_sha256"] = tampered["manifest"]["manifest_sha256"]
        tampered_problems = validate_report(tampered, live_cfg, check_validation_block=False)
        check("tampered_checkpoint_manifest_rejected",
              any("manifest checkpoint digest" in item for item in tampered_problems))
        check("plan_only_does_not_execute",
              run_live(normalize_config(parser.parse_args([
                  "--checkpoint", str(live_ckpt),
                  "--suites", "wubuos",
                  "--wubuos-bin", str(fake_bin),
                  "--wubuos-smoke-script", str(fake_smoke),
                  "--artifact-dir", str(tmp / "artifacts_plan"),
              ])), _resolve_repo_path(DEFAULT_TARGETS))["executed"] is False)

        # 8. comparison math against the unpublished/published target mix
        comparison = build_comparison(
            {"mmlu": 55.0, "swebench_verified": 90.0}, loaded["reference"]
        )
        qwen = comparison["Qwen2.5-0.5B"]["mmlu"]
        check("comparison_delta_math",
              qwen["target"] == 47.5 and abs(qwen["delta_pp"] - 7.5) < 1e-6
              and qwen["status"] == "win")
        check("comparison_unreported_target_shown",
              comparison["Gemma-4-E4B"]["swebench_verified"]["status"]
              == "no_published_target")
        check("comparison_nulls_not_zeroed",
              comparison["Claude-Opus-5.5"]["mmlu"]["status"] == "target_unreported")

    result = {
        "schema": SELFTEST_SCHEMA,
        "ok": not failures,
        "checks_total": len(checks),
        "checks_passed": sum(1 for item in checks if item["ok"]),
        "failures": failures,
        "checks": checks,
    }
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _emit(payload, compact: bool) -> None:
    if compact:
        sys.stdout.write(_canonical(payload) + "\n")
    else:
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    targets_path = _resolve_repo_path(args.targets)

    if args.verify_targets_only:
        try:
            document = load_targets(targets_path)
        except GauntletError as exc:
            sys.stderr.write("frontier-gauntlet ERROR: %s\n" % exc.message)
            return exc.code
        payload = {
            "ok": True,
            "targets": str(targets_path),
            "sha256": _sha256_file(targets_path),
            "models": list(document["targets"]),
            "reference_numbers": count_reference_numbers(document),
        }
        _emit(payload, args.json)
        return EXIT_OK

    if args.self_test:
        result = run_self_test()
        _emit(result, args.json)
        return EXIT_OK if result["ok"] else EXIT_MALFORMED

    try:
        cfg = normalize_config(args)
        document = run_live(cfg, targets_path)
    except GauntletError as exc:
        sys.stderr.write("frontier-gauntlet ERROR: %s\n" % exc.message)
        return exc.code

    out_path = _resolve_repo_path(cfg["out"])
    scorecard_path = (
        _resolve_repo_path(cfg["scorecard_jsonl"])
        if cfg["scorecard_jsonl"] else out_path.with_suffix(".jsonl")
    )
    if document["validation"]["passed"]:
        _atomic_write_text(out_path, json.dumps(document, indent=2, sort_keys=True) + "\n")
        scorecard_bytes = serialize_scorecard_jsonl(document)
        _atomic_write_text(scorecard_path, scorecard_bytes.decode("utf-8"))
    else:
        for problem in document["validation"]["problems"]:
            sys.stderr.write("frontier-gauntlet VALIDATION: %s\n" % problem)

    if args.json:
        _emit(document, compact=True)
    else:
        print(
            "frontier-gauntlet: %s suites=%d executed=%s manifest=%s out=%s scorecard=%s"
            % (
                "PASS" if document["validation"]["passed"] else "FAIL",
                len(document["suites"]),
                str(document["executed"]).lower(),
                document["manifest"]["manifest_sha256"],
                out_path,
                scorecard_path,
            )
        )
    if not document["validation"]["passed"]:
        return EXIT_SUITE_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
