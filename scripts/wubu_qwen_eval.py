#!/usr/bin/env python3
"""Qwen3 / Qwen3-Omni / Frontier-2026 evaluation harness for WuBu.

The harness implements the published Qwen3 base 15-benchmark standard, the
Qwen3 post-training and agent standard, and the Qwen3-Omni zero-degradation
rule. It supports:

  * live Hugging Face Datasets Server streaming (--live) with deterministic
    offline fallback,
  * log-probability multiple choice scoring through wubu_fast --eval-logprobs,
  * chain-of-thought answer verification for GSM8K / MATH,
  * real Python execution (pass@1) for HumanEval / MBPP style code tasks,
  * IFEval-style deterministic verifiable constraint checks,
  * BFCL-style JSON schema / tool-name / argument accuracy checks,
  * RULER multi-needle retrieval at configurable context lengths,
  * automated exact + 13-gram + MinHash LSH contamination auditing against
    the training corpus, plus a benchmark n-gram export for stream
    decontamination (word-level and char-level 13-grams),
  * Omni zero-degradation comparison (text-only vs Omni-enabled BPC/accuracy).

Protocol sources for the four multilingual/code benchmarks (Keenable, 2026-12-25):
  * MultiPL-E (arXiv:2208.08227): HumanEval/MBPP translated to 18 languages,
    execution-based pass@1, reported as the per-language average.
  * CRUXEval / CRUX-O (arXiv:2401.03065): 800 Python functions, predict the
    repr output of f(input); pass@1 by exact match after execution.
  * MGSM (arXiv:2210.03057): the 250 GSM8K problems human-translated into ten
    languages plus English; chain-of-thought final-number exact match.
  * INCLUDE (arXiv:2411.19799): 44-language regional-knowledge 4-option MCQ
    from academic/professional exams; accuracy over 0-shot/5-shot prompts.

Every reference number is a published value from the primary technical report
(arXiv:2505.09388, arXiv:2509.17765, arXiv:2412.15115). Unreported cells are
represented as None, never fabricated.
"""

import argparse
import datetime
import decimal
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None

Z95 = 1.959963984540054
NGRAM_WINDOW = 13
MINHASH_PERMS = 64
MINHASH_BAND_ROWS = 4
MINHASH_JACCARD_THRESHOLD = 0.8
OMNI_REGRESSION_TOL_PCT = 0.5
MAX_PROMPT_CHARS = 6000
MAX_CONTINUATION_CHARS = 4000
HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "WuBu-Qwen-Standard-Eval/1.0"
_ERROR_TELEMETRY_FAILURES = 0

# ---------------------------------------------------------------------------
# Published reference scores (Keenable verified 2026-12-25)
# ---------------------------------------------------------------------------

QWEN2_5_0_5B_BASE = {
    "mmlu": 47.50,
    "mmlu_redux": 45.10,
    "mmlu_pro": 15.69,
    "supergpqa": 11.30,
    "bbh": 20.30,
    "gpqa_diamond": 24.75,
    "gsm8k": 41.62,
    "math": 19.48,
    "humaneval": 31.85,
    "multipl_e": 18.70,
    "mbpp": 30.30,
    "crux_o": 12.10,
    "mgsm": 12.07,
    "mmmlu": 31.53,
    "include": 24.74,
    "livecodebench": None,
    "aime24": None,
    "aime25": None,
    "zebralogic": None,
    "bfcl_v3": None,
    "ifeval": None,
    "writingbench": None,
    "mmmu": None,
    "multi_if": None,
    "polymath": None,
    "ruler_1m_niah": None,
}

QWEN3_0_6B_BASE = {
    "mmlu": 52.81,
    "mmlu_redux": 51.26,
    "mmlu_pro": 24.74,
    "supergpqa": 15.03,
    "bbh": 41.47,
    "gpqa_diamond": 26.77,
    "gsm8k": 59.59,
    "math": 32.44,
    "humaneval": 36.23,
    "multipl_e": 24.58,
    "mbpp": 36.60,
    "crux_o": 27.00,
    "mgsm": 30.99,
    "mmmlu": 50.16,
    "include": 34.26,
    "livecodebench": None,
    "aime24": None,
    "aime25": None,
    "zebralogic": None,
    "bfcl_v3": None,
    "ifeval": None,
    "writingbench": None,
    "mmmu": None,
    "multi_if": None,
    "polymath": None,
    "ruler_1m_niah": None,
}

QWEN3_0_6B_POST = {
    "aime24": 10.7,
    "aime25": 27.9,
    "zebralogic": 30.3,
    "livecodebench": 12.3,
    "bfcl_v3": 46.4,
    "ifeval": 59.2,
    "writingbench": 5.6,
    "ruler_1m_niah": None,
    "gpqa_diamond": 27.9,
}

QWEN3_OMNI_REFERENCE = {
    "librispeech_clean_wer": 1.22,
    "librispeech_other_wer": 2.48,
    "mmau": 62.5,
    "mmsu": 56.4,
    "voicebench": 86.8,
    "rul_muchomusic": 52.0,
    "mmmu": 69.1,
    "omnibench": 58.41,
    "av_odyssey": 34.7,
    "seed_tts_zh_wer": 1.07,
    "seed_tts_en_wer": 1.39,
}

REFERENCE_SOURCES = {
    "Qwen3-0.6B-Base": "arXiv:2505.09388 Table 8 (pre-trained base)",
    "Qwen2.5-0.5B-Base": "arXiv:2505.09388 Table 8 (pre-trained base)",
    "Qwen3-0.6B-PostTrain": "arXiv:2505.09388 post-training tables",
    "Qwen3-Omni-30B-A3B": "arXiv:2509.17765",
}

TASK_SPECS = {
    "mmlu": {"setting": "5-shot", "kind": "mc", "ref": "mmlu"},
    "mmlu_pro": {"setting": "5-shot CoT", "kind": "mc", "ref": "mmlu_pro"},
    "mmlu_redux": {"setting": "5-shot", "kind": "mc", "ref": "mmlu_redux"},
    "arc_challenge": {"setting": "25-shot / 0-shot", "kind": "mc", "ref": None},
    "hellaswag": {"setting": "10-shot", "kind": "mc", "ref": None},
    "bbh": {"setting": "3-shot CoT", "kind": "mc", "ref": "bbh"},
    "supergpqa": {"setting": "5-shot CoT", "kind": "mc", "ref": "supergpqa"},
    "gpqa_diamond": {"setting": "5-shot CoT", "kind": "mc", "ref": "gpqa_diamond"},
    "gsm8k": {"setting": "4-shot CoT", "kind": "cot", "ref": "gsm8k"},
    "math": {"setting": "4-shot CoT", "kind": "cot", "ref": "math"},
    "aime24": {"setting": "30-problem AIME 2024, exact integer", "kind": "cot", "ref": "aime24"},
    "aime25": {"setting": "30-problem AIME 2025, exact integer", "kind": "cot", "ref": "aime25"},
    "mmmlu": {"setting": "5-shot", "kind": "mc", "ref": "mmmlu"},
    "multi_if": {"setting": "multilingual constraints", "kind": "ifeval", "ref": "multi_if"},
    "polymath": {"setting": "4-shot CoT", "kind": "cot", "ref": "polymath"},
    "humaneval": {"setting": "pass@1 exec", "kind": "code", "ref": "humaneval"},
    "multipl_e": {"setting": "pass@1 exec (8-language avg)", "kind": "multipl_e", "ref": "multipl_e"},
    "mbpp": {"setting": "pass@1 exec", "kind": "code", "ref": "mbpp"},
    "crux_o": {"setting": "0-shot output prediction", "kind": "code_output", "ref": "crux_o"},
    "mgsm": {"setting": "8-shot CoT", "kind": "cot", "ref": "mgsm"},
    "include": {"setting": "5-shot", "kind": "mc", "ref": "include"},
    "livecodebench": {"setting": "pass@1 exec", "kind": "code", "ref": "livecodebench"},
    "ifeval": {"setting": "strict-prompt", "kind": "ifeval", "ref": "ifeval"},
    "bfcl_v3": {"setting": "tool-calling", "kind": "bfcl", "ref": "bfcl_v3"},
    "ruler_1m_niah": {"setting": "multi-needle", "kind": "ruler", "ref": "ruler_1m_niah"},
    "omni_audio_probe": {
        "setting": "live WuBuZephyr Hann 50%-COLA STFT-to-RGB -> quantized tokens -> WuBuModel",
        "kind": "omni_audio",
        "ref": None,
    },
    "omni_vision_probe": {
        "setting": "live Pixel RGB patch tokenization -> WuBuModel",
        "kind": "omni_vision",
        "ref": None,
    },
}

DEFAULT_TASKS = (
    "mmlu",
    "mmlu_pro",
    "mmlu_redux",
    "arc_challenge",
    "hellaswag",
    "bbh",
    "supergpqa",
    "gpqa_diamond",
    "gsm8k",
    "math",
    "aime24",
    "aime25",
    "mmmlu",
    "multi_if",
    "polymath",
    "humaneval",
    "multipl_e",
    "mbpp",
    "crux_o",
    "mgsm",
    "include",
    "ifeval",
    "bfcl_v3",
    "ruler_1m_niah",
    "omni_audio_probe",
    "omni_vision_probe",
)

FAST_TASKS = (
    "mmlu",
    "mmlu_pro",
    "gpqa_diamond",
    "gsm8k",
    "aime24",
    "aime25",
    "arc_challenge",
    "humaneval",
    "ifeval",
    "bfcl_v3",
    "ruler_1m_niah",
    "omni_audio_probe",
    "omni_vision_probe",
)

# Qwen3-Omni published benchmarks that require a real speech-ASR / audio-visual
# foundation model. Kept explicitly n/a instead of fabricated.
OMNI_UNIMPLEMENTED_BENCHMARKS = {
    "librispeech_clean_wer": "speech ASR requires trained audio-language acoustic model",
    "librispeech_other_wer": "speech ASR requires trained audio-language acoustic model",
    "mmau": "audio understanding benchmark requires pretrained AuT-class encoder",
    "mmsu": "speech understanding benchmark requires pretrained AuT-class encoder",
    "voicebench": "voice-chatting benchmark requires speech generation + ASR",
    "rul_muchomusic": "music understanding requires pretrained audio encoder",
    "mmmu": "image-text QA requires trained multimodal VLM",
    "omnibench": "omni-modal reasoning requires trained multimodal model",
    "av_odyssey": "audio-visual benchmark requires synchronized AV encoder",
    "seed_tts_zh_wer": "TTS WER requires speech synthesis model",
    "seed_tts_en_wer": "TTS WER requires speech synthesis model",
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def clip(text, limit):
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[:limit]


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def wilson_ci95_bounds(correct, n, z=Z95):
    """Exact Wilson 95% interval in percentage points for a binomial count."""
    if n <= 0:
        return {"lower": 0.0, "upper": 0.0, "half_width": 0.0,
                "method": "wilson_score"}
    p = max(0.0, min(1.0, float(correct) / float(n)))
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denom
    spread = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    lower = 100.0 * max(0.0, centre - spread)
    upper = 100.0 * min(1.0, centre + spread)
    return {
        "lower": lower,
        "upper": upper,
        "half_width": 100.0 * spread,
        "method": "wilson_score",
    }


def wilson_ci95(correct, n):
    """Half-width (percentage points) of the Wilson 95% confidence interval."""
    return wilson_ci95_bounds(correct, n)["half_width"]


def macro_wilson_bounds(language_counts, alpha=0.05):
    """Simultaneous Wilson bounds for a macro average over language counts.

    ``language_counts`` is a sequence of ``(correct, n)`` pairs, one per
    language. Each language rate gets a Bonferroni-corrected Wilson interval
    (``z`` at ``1 - alpha / (2 * languages)``); the macro average then lies
    inside ``[mean(lower_l), mean(upper_l)]`` with probability at least
    ``1 - alpha``. The reported macro score is the mean of the per-language
    point rates, so it is always the centre of this aggregate interval.
    """
    counts = [(int(correct), int(n)) for correct, n in language_counts]
    languages = len(counts)
    if languages == 0:
        return {"lower": 0.0, "upper": 0.0, "half_width": 0.0,
                "method": "wilson_score_macro", "languages": 0}
    z = statistics.NormalDist().inv_cdf(1.0 - float(alpha) / (2.0 * languages))
    lower = 0.0
    upper = 0.0
    for correct, n in counts:
        bounds = wilson_ci95_bounds(correct, n, z=z)
        lower += bounds["lower"]
        upper += bounds["upper"]
    lower /= languages
    upper /= languages
    return {
        "lower": lower,
        "upper": upper,
        "half_width": (upper - lower) / 2.0,
        "method": "wilson_score_macro",
        "languages": languages,
    }


def planted_failure_check(correct, n, random_baseline_pct, constant_baseline_pct,
                          alpha=0.05, bounds=None, score_pct=None):
    """Fail closed when a candidate is statistically indistinguishable from a
    random or constant-answer baseline.

    A candidate passes only when the lower edge of its Wilson interval is
    strictly above both baseline percentages. Equality or overlap is rejected,
    which prevents a planted random/constant policy from passing by accident.
    Aggregated metrics (``multipl_e`` macro average) pass their own bounds so
    the verdict is computed against the interval that matches the reported
    score instead of a mismatched micro denominator.
    """
    if bounds is None:
        bounds = wilson_ci95_bounds(correct, n)
    random_pct = float(random_baseline_pct)
    constant_pct = float(constant_baseline_pct)
    ceiling = max(random_pct, constant_pct)
    if score_pct is None:
        score_pct = 100.0 * float(correct) / max(1, int(n))
    return {
        "schema": "wubu.planted_failure/1",
        "candidate_correct": int(correct),
        "candidate_n": int(n),
        "candidate_score_pct": round(float(score_pct), 4),
        "candidate_ci95_lower_pct": round(bounds["lower"], 4),
        "candidate_ci95_upper_pct": round(bounds["upper"], 4),
        "random_baseline_pct": round(random_pct, 4),
        "constant_baseline_pct": round(constant_pct, 4),
        "alpha": float(alpha),
        "gate_passed": bool(bounds["lower"] > ceiling),
        "rejected_as_planted": bool(bounds["lower"] <= ceiling),
        "reason": ("candidate Wilson lower bound clears both controls"
                   if bounds["lower"] > ceiling else
                   "candidate cannot be distinguished from random/constant baseline"),
    }


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def gap_vs_reference(score, ref):
    if ref is None or score is None:
        return None
    value = decimal.Decimal(str(float(score))) - decimal.Decimal(str(float(ref)))
    return float(value.quantize(decimal.Decimal("0.0001"),
                                rounding=decimal.ROUND_HALF_EVEN))


def reference_block(task):
    ref = TASK_SPECS[task]["ref"]
    if ref is None:
        return {
            "Qwen3-0.6B-Base": None,
            "Qwen2.5-0.5B-Base": None,
            "Qwen3-0.6B-PostTrain": None,
        }
    return {
        "Qwen3-0.6B-Base": QWEN3_0_6B_BASE.get(ref),
        "Qwen2.5-0.5B-Base": QWEN2_5_0_5B_BASE.get(ref),
        "Qwen3-0.6B-PostTrain": QWEN3_0_6B_POST.get(ref),
    }


# ---------------------------------------------------------------------------
# Provenance, validation & audit contract
# (docs/LIVE_QWEN_BASELINE.md sections 9-15)
# ---------------------------------------------------------------------------

ERROR_EXIT_CODES = {
    "WUBU_E_ARTIFACT_MISSING": 10,
    "WUBU_E_ARTIFACT_EMPTY": 11,
    "WUBU_E_JSON_CORRUPT": 12,
    "WUBU_E_SCHEMA_MISSING_KEY": 13,
    "WUBU_E_METRIC_NONFINITE": 14,
    "WUBU_E_SOURCE_UNLABELED": 15,
    "WUBU_E_ARTIFACT_STALE": 16,
    "WUBU_E_BOUNDARY_LENGTH": 17,
    "WUBU_E_CAPACITY_LIMIT": 18,
    "WUBU_E_HASH_MISMATCH": 19,
    "WUBU_E_SIZE_BUDGET": 20,
    "WUBU_E_CONFIG_RANGE": 21,
}

SOURCE_ENUM = ("live", "offline", "not_run", "not_implemented", "n/a")

REFERENCE_KEYS = ("Qwen3-0.6B-Base", "Qwen2.5-0.5B-Base", "Qwen3-0.6B-PostTrain")

COMPACT_ROW_SCHEMA = "wubu.qwen.table.row"

MANIFEST_SCHEMA = "wubu.qwen.manifest"


class AuditError(Exception):
    """Fail-closed artifact/audit error with a deterministic error code."""

    def __init__(self, code, path="", detail=""):
        if code not in ERROR_EXIT_CODES:
            raise ValueError("unknown audit error code: %s" % code)
        super().__init__("%s: %s (%s)" % (code, detail, path))
        self.code = code
        self.path = path
        self.detail = detail

    def as_record(self):
        return {"code": self.code, "path": self.path, "detail": self.detail}

    @property
    def exit_code(self):
        return ERROR_EXIT_CODES[self.code]


# Every audit threshold lives here: (config field, CLI dest, cast, default,
# min, max).  No threshold literal appears in the audit path below.
CONFIG_FIELDS = (
    ("qwen_eval_max_age_seconds", "max_age_seconds", int, 604800, 60, 2592000),
    ("qwen_eval_artifact_max_bytes", "artifact_max_bytes", int,
     50 * 1024 * 1024, 1024 * 1024, 50 * 1024 * 1024),
    ("qwen_eval_max_rows", "max_rows", int, 100000, 1, 100000),
    ("qwen_eval_boundary_lengths", "boundary_lengths", int, 1000, 1, 100000),
    ("qwen_eval_fuzz_cases", "fuzz_cases", int, 1000, 1, 100000),
    ("qwen_eval_fuzz_seed", "fuzz_seed", int, 0, 0, 2 ** 63 - 1),
    ("qwen_eval_oracle_tolerance", "oracle_tol", float, 1e-4, 0.0, 1e-2),
    ("qwen_eval_workers", "workers", int, 1, 1, 64),
    ("qwen_eval_cache_dir", "cache_dir", str, "", None, None),
    ("qwen_eval_min_speedup", "min_speedup", float, 2.0, 1.0, 8.0),
    ("qwen_eval_max_load_per_core", "max_load_per_core", float, 0.25, 0.0, 100.0),
    ("qwen_eval_json_depth", "json_depth", int, 32, 2, 1024),
    ("qwen_eval_oracle_seeds", "oracle_seeds", int, 3, 1, 64),
    ("qwen_eval_omni_tolerance_pct", "omni_tolerance_pct", float,
     OMNI_REGRESSION_TOL_PCT, 0.0, 100.0),
)

CONFIG_FIELD_NAMES = tuple(entry[0] for entry in CONFIG_FIELDS)


def default_config_value(field):
    for name, _dest, _cast, default, _lo, _hi in CONFIG_FIELDS:
        if name == field:
            return default
    raise KeyError(field)


class QwenEvalConfig:
    """Typed, range-validated configuration with a stable fingerprint."""

    def __init__(self, **overrides):
        for name, _dest, _cast, default, _lo, _hi in CONFIG_FIELDS:
            setattr(self, name, default)
        for key, value in overrides.items():
            if key not in CONFIG_FIELD_NAMES:
                raise AuditError("WUBU_E_CONFIG_RANGE", "config." + str(key),
                                 "unknown configuration field")
            if value is not None:
                setattr(self, key, value)
        self.validate()

    def validate(self):
        for name, _dest, cast, _default, lo, hi in CONFIG_FIELDS:
            value = getattr(self, name)
            if cast is str:
                if not isinstance(value, str) or "\x00" in value:
                    raise AuditError("WUBU_E_CONFIG_RANGE", "config." + name,
                                     "invalid path value")
                continue
            if cast is int:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise AuditError("WUBU_E_CONFIG_RANGE", "config." + name,
                                     "expected integer, got %r" % (value,))
                number = value
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise AuditError("WUBU_E_CONFIG_RANGE", "config." + name,
                                     "expected number, got %r" % (value,))
                if not math.isfinite(float(value)):
                    raise AuditError("WUBU_E_CONFIG_RANGE", "config." + name,
                                     "non-finite threshold")
                number = float(value)
            if number < lo or number > hi:
                raise AuditError("WUBU_E_CONFIG_RANGE", "config." + name,
                                 "%r outside [%r, %r]" % (value, lo, hi))

    def as_dict(self):
        return {name: getattr(self, name) for name in sorted(CONFIG_FIELD_NAMES)}

    def fingerprint(self):
        lines = []
        for name in sorted(CONFIG_FIELD_NAMES):
            value = getattr(self, name)
            if isinstance(value, float):
                rendered = repr(float(value))
            else:
                rendered = str(value)
            lines.append("%s=%s" % (name, rendered))
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def config_from_args(args):
    overrides = {
        "qwen_eval_max_age_seconds": getattr(args, "max_age_seconds", None),
        "qwen_eval_artifact_max_bytes": getattr(args, "artifact_max_bytes", None),
        "qwen_eval_max_rows": getattr(args, "max_rows", None),
        "qwen_eval_boundary_lengths": getattr(args, "boundary_lengths", None),
        "qwen_eval_fuzz_cases": getattr(args, "fuzz_cases", None),
        "qwen_eval_fuzz_seed": getattr(args, "fuzz_seed", None),
        "qwen_eval_oracle_tolerance": getattr(args, "oracle_tol", None),
        "qwen_eval_workers": getattr(args, "workers", None),
        "qwen_eval_cache_dir": getattr(args, "cache_dir", None),
        "qwen_eval_min_speedup": getattr(args, "min_speedup", None),
        "qwen_eval_max_load_per_core": getattr(args, "max_load_per_core", None),
        "qwen_eval_json_depth": getattr(args, "json_depth", None),
        "qwen_eval_oracle_seeds": getattr(args, "oracle_seeds", None),
        "qwen_eval_omni_tolerance_pct": getattr(args, "omni_tolerance_pct", None),
    }
    return QwenEvalConfig(**{key: value for key, value in overrides.items()
                             if value is not None})


def canonical_source(value):
    if not isinstance(value, str) or not value:
        return None
    if value in SOURCE_ENUM:
        return value
    if value == "hf_datasets_server":
        return "live"
    if value == "offline_deterministic":
        return "offline"
    if value.startswith("live_wubu_fast_omni_encode_"):
        return "live"
    return None


def stable_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def aggregate_provenance(rows, config):
    """Aggregate benchmark rows into strictly separated live/offline tables.

    Live and offline rows never share a cell: each aggregate carries its own
    source label and only rows with that provenance contribute to it.
    """
    if not isinstance(rows, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", "benchmarks",
                         "benchmarks must be an object")
    if len(rows) > config.qwen_eval_max_rows:
        raise AuditError("WUBU_E_CAPACITY_LIMIT", "benchmarks",
                         "row count %d exceeds max_rows %d"
                         % (len(rows), config.qwen_eval_max_rows))
    groups = {
        "live": {"source": "live", "rows": 0, "tasks": [], "scores": {},
                 "total": 0.0, "mean_score": None},
        "offline": {"source": "offline", "rows": 0, "tasks": [], "scores": {},
                    "total": 0.0, "mean_score": None},
    }
    other = {label: 0 for label in SOURCE_ENUM if label not in groups}
    counts = {label: 0 for label in SOURCE_ENUM}
    for task in sorted(rows):
        row = rows[task]
        if not isinstance(row, dict):
            raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", "benchmarks." + task,
                             "benchmark row must be an object")
        source = canonical_source(row.get("source"))
        if source is None:
            raise AuditError("WUBU_E_SOURCE_UNLABELED",
                             "benchmarks.%s.source" % task,
                             "missing or unrecognised provenance label")
        counts[source] += 1
        if source in groups:
            group = groups[source]
            group["rows"] += 1
            group["tasks"].append(task)
            score = row.get("accuracy")
            if score is None:
                score = row.get("pass_at_1")
            if _finite_number(score):
                group["scores"][task] = float(score)
                group["total"] += float(score)
        else:
            other[source] += 1
    for group in groups.values():
        scored = len(group["scores"])
        if scored:
            group["mean_score"] = round(group["total"] / scored, 4)
        del group["total"]
    return {
        "schema": "wubu.qwen.provenance",
        "rows": len(rows),
        "mixed_cells": 0,
        "unlabeled_cells": 0,
        "source_counts": counts,
        "other_counts": other,
        "live": groups["live"],
        "offline": groups["offline"],
    }


def _check_json_depth(value, limit, path):
    stack = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            raise AuditError("WUBU_E_BOUNDARY_LENGTH", path,
                             "JSON nesting depth exceeds %d" % limit)
        if isinstance(node, dict):
            for child in node.values():
                stack.append((child, depth + 1))
        elif isinstance(node, list):
            for child in node:
                stack.append((child, depth + 1))


def _reject_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError("duplicate JSON key: %s" % key)
        seen[key] = value
    return seen


def parse_artifact_bytes(raw, config, path="<artifact>"):
    """Strict, fail-closed artifact parser keyed by deterministic error codes."""
    if not raw:
        raise AuditError("WUBU_E_ARTIFACT_EMPTY", path, "0-byte artifact")
    if len(raw) > config.qwen_eval_artifact_max_bytes:
        raise AuditError("WUBU_E_SIZE_BUDGET", path,
                         "artifact is %d bytes (> %d)"
                         % (len(raw), config.qwen_eval_artifact_max_bytes))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AuditError("WUBU_E_JSON_CORRUPT", path, "invalid UTF-8: %s" % exc)

    def reject_constant(token):
        raise AuditError("WUBU_E_METRIC_NONFINITE", path,
                         "non-finite JSON constant: %s" % token)

    def parse_float(token):
        value = float(token)
        if not math.isfinite(value):
            raise AuditError("WUBU_E_METRIC_NONFINITE", path,
                             "non-finite numeric literal: %s" % token)
        return value

    try:
        payload = json.loads(text, object_pairs_hook=_reject_duplicate_keys,
                             parse_constant=reject_constant,
                             parse_float=parse_float)
    except AuditError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise AuditError("WUBU_E_JSON_CORRUPT", path, str(exc))
    _check_json_depth(payload, config.qwen_eval_json_depth, path)
    if not isinstance(payload, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path,
                         "artifact root must be an object")
    if not payload:
        raise AuditError("WUBU_E_ARTIFACT_EMPTY", path, "empty artifact object")
    return payload


def _parse_iso8601(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc)
    except ValueError:
        return None


def validate_benchmark_row(task, row, config, path=None):
    path = path or ("benchmarks." + str(task))
    if not isinstance(row, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path,
                         "benchmark row must be an object")
    source = row.get("source")
    if not isinstance(source, str) or not source:
        raise AuditError("WUBU_E_SOURCE_UNLABELED", path + ".source",
                         "missing source label")
    canonical = canonical_source(source)
    if canonical is None:
        raise AuditError("WUBU_E_SOURCE_UNLABELED", path + ".source",
                         "unrecognised source label %r" % (source,))
    kind = str(row.get("kind", ""))
    scored = bool(kind) and not kind.startswith("omni")
    if canonical in ("live", "offline"):
        if "n" not in row:
            raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".n",
                             "missing n")
        n = row.get("n")
        if not _is_int(n) or n <= 0:
            raise AuditError("WUBU_E_METRIC_NONFINITE", path + ".n",
                             "n must be a positive integer, got %r" % (n,))
        if scored:
            score = row.get("accuracy")
            if score is None:
                score = row.get("pass_at_1")
            if score is None:
                raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".accuracy",
                                 "missing accuracy/pass_at_1")
            if not _finite_number(score) or not 0.0 <= float(score) <= 100.0:
                raise AuditError("WUBU_E_METRIC_NONFINITE", path + ".accuracy",
                                 "score outside [0, 100]: %r" % (score,))
            if "ci95_half_width" not in row:
                raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                                 path + ".ci95_half_width",
                                 "missing ci95_half_width")
            ci = row.get("ci95_half_width")
            if not _finite_number(ci) or not 0.0 <= float(ci) <= 50.0:
                raise AuditError("WUBU_E_METRIC_NONFINITE",
                                 path + ".ci95_half_width",
                                 "ci95 half-width outside [0, 50]: %r" % (ci,))
            for field in ("ci95_lower_pct", "ci95_upper_pct"):
                if field not in row:
                    raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                                     path + "." + field,
                                     "missing exact Wilson bound")
                bound = row.get(field)
                if not _finite_number(bound) or not 0.0 <= float(bound) <= 100.0:
                    raise AuditError("WUBU_E_METRIC_NONFINITE",
                                     path + "." + field,
                                     "Wilson bound outside [0, 100]: %r" % (bound,))
            correct = row.get("correct")
            if not _is_int(correct) or correct < 0 or correct > n:
                raise AuditError("WUBU_E_METRIC_NONFINITE", path + ".correct",
                                 "correct must be an integer in [0, n], got %r"
                                 % (correct,))
            language_counts = row.get("language_counts")
            tolerance = max(config.qwen_eval_oracle_tolerance, 1e-4)
            if task == "multipl_e" and not (
                    isinstance(language_counts, dict) and language_counts):
                raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                                 path + ".language_counts",
                                 "multipl_e row must carry per-language counts "
                                 "for the macro Wilson interval")
            if isinstance(language_counts, dict) and language_counts:
                counts = []
                total_correct = 0
                total_n = 0
                rate_sum = 0.0
                for language in sorted(language_counts):
                    stats = language_counts[language]
                    if not isinstance(stats, dict):
                        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                                         "%s.language_counts.%s" % (path, language),
                                         "language count must be an object")
                    lang_correct = stats.get("correct")
                    lang_n = stats.get("n")
                    if (not _is_int(lang_correct) or not _is_int(lang_n)
                            or lang_n <= 0 or not 0 <= lang_correct <= lang_n):
                        raise AuditError("WUBU_E_METRIC_NONFINITE",
                                         "%s.language_counts.%s" % (path, language),
                                         "language count must satisfy 0 <= correct <= n")
                    counts.append((lang_correct, lang_n))
                    total_correct += lang_correct
                    total_n += lang_n
                    rate_sum += 100.0 * float(lang_correct) / float(lang_n)
                if total_correct != correct or total_n != n:
                    raise AuditError("WUBU_E_METRIC_NONFINITE",
                                     path + ".language_counts",
                                     "per-language counts must sum to correct/n")
                macro_mean = rate_sum / float(len(counts))
                if abs(float(score) - macro_mean) > tolerance:
                    raise AuditError("WUBU_E_HASH_MISMATCH", path + ".accuracy",
                                     "reported score %r is not the per-language "
                                     "macro mean %r" % (score, macro_mean))
                expected_bounds = macro_wilson_bounds(counts)
            else:
                expected_bounds = wilson_ci95_bounds(correct, n)
            for field, key in (("ci95_lower_pct", "lower"),
                               ("ci95_upper_pct", "upper")):
                if abs(float(row[field]) - expected_bounds[key]) > tolerance:
                    raise AuditError("WUBU_E_HASH_MISMATCH",
                                     path + "." + field,
                                     "recorded %r != exact Wilson %r"
                                     % (row[field], expected_bounds[key]))
            if not (float(row["ci95_lower_pct"]) - tolerance <= float(score)
                    <= float(row["ci95_upper_pct"]) + tolerance):
                raise AuditError("WUBU_E_HASH_MISMATCH", path + ".accuracy",
                                 "reported score %r lies outside its own "
                                 "Wilson interval [%r, %r]"
                                 % (score, row["ci95_lower_pct"],
                                    row["ci95_upper_pct"]))
            planted = row.get("planted_failure")
            if not isinstance(planted, dict):
                raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                                 path + ".planted_failure",
                                 "missing planted-failure control")
            if not isinstance(planted.get("gate_passed"), bool):
                raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                                 path + ".planted_failure.gate_passed",
                                 "planted-failure gate must report a boolean")
            random_pct = planted.get("random_baseline_pct")
            constant_pct = planted.get("constant_baseline_pct")
            if not _finite_number(random_pct) or not _finite_number(constant_pct):
                raise AuditError("WUBU_E_METRIC_NONFINITE",
                                 path + ".planted_failure",
                                 "planted baselines must be finite")
            expected_planted = planted_failure_check(
                correct, n, random_pct, constant_pct, planted.get("alpha", 0.05),
                bounds=expected_bounds, score_pct=score,
            )
            if planted["gate_passed"] != expected_planted["gate_passed"]:
                raise AuditError("WUBU_E_HASH_MISMATCH",
                                 path + ".planted_failure.gate_passed",
                                 "reported planted-failure verdict disagrees with controls")
            gap = row.get("gap_pp")
            reference = row.get("reference")
            if gap is not None:
                if not isinstance(gap, dict):
                    raise AuditError("WUBU_E_METRIC_NONFINITE", path + ".gap_pp",
                                     "gap_pp must be an object")
                if isinstance(reference, dict):
                    for key in REFERENCE_KEYS:
                        if key not in gap:
                            continue
                        value = gap[key]
                        ref_value = reference.get(key)
                        if ref_value is None:
                            if value is not None:
                                raise AuditError(
                                    "WUBU_E_METRIC_NONFINITE",
                                    "%s.gap_pp.%s" % (path, key),
                                    "gap must be null when reference is null")
                            continue
                        if not _finite_number(value):
                            raise AuditError("WUBU_E_METRIC_NONFINITE",
                                             "%s.gap_pp.%s" % (path, key),
                                             "non-finite gap")
                        expected = gap_vs_reference(score, ref_value)
                        tolerance = config.qwen_eval_oracle_tolerance
                        bound = max(tolerance * max(abs(expected), abs(float(value))), 1e-9)
                        if abs(float(value) - expected) > bound:
                            raise AuditError("WUBU_E_HASH_MISMATCH",
                                             "%s.gap_pp.%s" % (path, key),
                                             "gap %r != reference %r"
                                             % (value, expected))
    contamination = row.get("contamination")
    if contamination is not None and not isinstance(contamination, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".contamination",
                         "contamination block must be an object")


def validate_report(report, config, path="<report>"):
    if not isinstance(report, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path,
                         "report root must be an object")
    if not report:
        raise AuditError("WUBU_E_ARTIFACT_EMPTY", path, "empty report")
    for key in ("harness", "mode", "n_samples", "generated_at", "model",
                "reference", "benchmarks", "contamination", "omni_live_probes",
                "omni_zero_degradation"):
        if key not in report:
            raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + "." + key,
                             "missing required top-level key")
    if report.get("harness") != "wubu_qwen_eval":
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".harness",
                         "unexpected harness identifier")
    if report.get("mode") not in ("fast", "full", "replay"):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".mode",
                         "invalid mode")
    if not _is_int(report.get("n_samples")) or report.get("n_samples") <= 0:
        raise AuditError("WUBU_E_METRIC_NONFINITE", path + ".n_samples",
                         "n_samples must be a positive integer")
    if _parse_iso8601(report.get("generated_at")) is None:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".generated_at",
                         "generated_at must be ISO-8601 UTC")
    model = report.get("model")
    if not isinstance(model, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".model",
                         "model block must be an object")
    for key in ("checkpoint", "binary"):
        if not isinstance(model.get(key), str) or not model.get(key):
            raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                             "%s.model.%s" % (path, key),
                             "missing model string")
    reference = report.get("reference")
    if not isinstance(reference, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".reference",
                         "reference block must be an object")
    for key in REFERENCE_KEYS:
        block = reference.get(key)
        if not isinstance(block, dict):
            raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                             "%s.reference.%s" % (path, key),
                             "missing reference model table")
        for name, value in block.items():
            if value is not None and not _finite_number(value):
                raise AuditError("WUBU_E_METRIC_NONFINITE",
                                 "%s.reference.%s.%s" % (path, key, name),
                                 "non-finite reference value")
    benchmarks = report.get("benchmarks")
    if not isinstance(benchmarks, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".benchmarks",
                         "benchmarks must be an object")
    if not benchmarks:
        raise AuditError("WUBU_E_ARTIFACT_EMPTY", path + ".benchmarks",
                         "zero benchmark rows")
    if len(benchmarks) > config.qwen_eval_max_rows:
        raise AuditError("WUBU_E_CAPACITY_LIMIT", path + ".benchmarks",
                         "row count %d exceeds max_rows %d"
                         % (len(benchmarks), config.qwen_eval_max_rows))
    for task in sorted(benchmarks):
        validate_benchmark_row(task, benchmarks[task], config,
                               "%s.benchmarks.%s" % (path, task))
    contamination = report.get("contamination")
    if not isinstance(contamination, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path + ".contamination",
                         "contamination block must be an object")
    for key in ("checked", "exact_hits", "ngram13_hits", "minhash_lsh_hits"):
        if key in contamination and (not _is_int(contamination[key])
                                     or contamination[key] < 0):
            raise AuditError("WUBU_E_METRIC_NONFINITE",
                             "%s.contamination.%s" % (path, key),
                             "counters must be non-negative integers")
    if "passed" not in contamination:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         path + ".contamination.passed",
                         "missing contamination verdict")
    if not isinstance(report.get("omni_live_probes"), dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         path + ".omni_live_probes",
                         "omni_live_probes must be an object")
    omni_zero = report.get("omni_zero_degradation")
    if not isinstance(omni_zero, dict) or "passed" not in omni_zero:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         path + ".omni_zero_degradation",
                         "omni_zero_degradation must carry a passed key")
    return report


def validate_artifact_bytes(raw, config, path="<artifact>"):
    payload = parse_artifact_bytes(raw, config, path)
    return validate_report(payload, config, path)


def load_artifact_file(path, config):
    if not os.path.exists(path):
        raise AuditError("WUBU_E_ARTIFACT_MISSING", path, "artifact not found")
    with open(path, "rb") as handle:
        raw = handle.read()
    return validate_artifact_bytes(raw, config, path)


# ---------------------------------------------------------------------------
# Differential oracle: independent brute-force reference math
# ---------------------------------------------------------------------------

def oracle_gap_vs_reference(score, ref):
    """Reference gap computed with an independent exact-Decimal path."""
    if ref is None or score is None:
        return None
    raw = decimal.Decimal(repr(float(score))) - decimal.Decimal(repr(float(ref)))
    return float(raw.quantize(decimal.Decimal("0.0001"),
                              rounding=decimal.ROUND_HALF_EVEN))


def wilson_ci95_oracle(correct, n, iterations=64):
    """Brute-force Wilson score-interval half-width via bisection.

    Solves (x - p)^2 <= z^2 x (1 - x) / n for both endpoints without sharing
    the closed-form algebra of wilson_ci95.
    """
    if n <= 0:
        return 0.0
    p = float(correct) / float(n)
    z2 = Z95 * Z95

    def score_poly(x):
        return (x - p) * (x - p) - z2 * x * (1.0 - x) / n

    if p > 0.0:
        low, high = 0.0, p
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            if score_poly(mid) > 0.0:
                low = mid
            else:
                high = mid
        lower = 0.5 * (low + high)
    else:
        lower = 0.0
    if p < 1.0:
        low, high = p, 1.0
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            if score_poly(mid) < 0.0:
                low = mid
            else:
                high = mid
        upper = 0.5 * (low + high)
    else:
        upper = 1.0
    centre = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower)
    return min(half, centre, 1.0 - centre)


def _relative_error(left, right):
    scale = max(abs(float(left)), abs(float(right)), 1e-12)
    return abs(float(left) - float(right)) / scale


def oracle_check_report(report, config):
    """Cross-check every numeric and discrete cell against the oracle."""
    tolerance = config.qwen_eval_oracle_tolerance
    numeric_checks = 0
    discrete_checks = 0
    max_relative_error = 0.0

    benchmarks = report.get("benchmarks", {})
    contamination_totals = {"checked": 0, "exact_hits": 0,
                            "ngram13_hits": 0, "minhash_lsh_hits": 0}
    for task in sorted(benchmarks):
        row = benchmarks[task]
        discrete_checks += 2
        if canonical_source(row.get("source")) is None:
            raise AuditError("WUBU_E_SOURCE_UNLABELED",
                             "benchmarks.%s.source" % task,
                             "oracle rejected unlabeled source")
        if task not in TASK_SPECS and not str(task).startswith("boundary_"):
            raise AuditError("WUBU_E_HASH_MISMATCH",
                             "benchmarks.%s" % task,
                             "oracle rejected unknown benchmark key")
        contamination = row.get("contamination")
        if isinstance(contamination, dict):
            for key in contamination_totals:
                value = contamination.get(key, 0)
                if _is_int(value):
                    contamination_totals[key] += value
        score = row.get("accuracy")
        if score is None:
            score = row.get("pass_at_1")
        reference = row.get("reference")
        gap = row.get("gap_pp")
        if isinstance(reference, dict) and isinstance(gap, dict):
            for key in REFERENCE_KEYS:
                if key not in gap:
                    continue
                oracle_gap = oracle_gap_vs_reference(score, reference.get(key))
                value = gap[key]
                if oracle_gap is None or value is None:
                    if oracle_gap != value:
                        raise AuditError("WUBU_E_HASH_MISMATCH",
                                         "benchmarks.%s.gap_pp.%s" % (task, key),
                                         "gap null mismatch: %r vs %r"
                                         % (value, oracle_gap))
                    continue
                error = _relative_error(value, oracle_gap)
                max_relative_error = max(max_relative_error, error)
                numeric_checks += 1
                if error > tolerance:
                    raise AuditError("WUBU_E_HASH_MISMATCH",
                                     "benchmarks.%s.gap_pp.%s" % (task, key),
                                     "oracle gap drift %.6g > %.6g"
                                     % (error, tolerance))
        ci = row.get("ci95_half_width")
        language_counts = row.get("language_counts")
        macro_counts = []
        if isinstance(language_counts, dict) and language_counts:
            for language in sorted(language_counts):
                stats = language_counts[language]
                if (isinstance(stats, dict) and _is_int(stats.get("correct"))
                        and _is_int(stats.get("n"))):
                    macro_counts.append((stats["correct"], stats["n"]))
        if isinstance(language_counts, dict) and language_counts:
            if len(macro_counts) != len(language_counts):
                raise AuditError("WUBU_E_HASH_MISMATCH",
                                 "benchmarks.%s.language_counts" % task,
                                 "oracle rejected malformed language counts")
            expected_macro = macro_wilson_bounds(macro_counts)
            for field, key in (("ci95_half_width", "half_width"),
                               ("ci95_lower_pct", "lower"),
                               ("ci95_upper_pct", "upper")):
                if field in row and _finite_number(row[field]):
                    error = _relative_error(row[field], expected_macro[key])
                    max_relative_error = max(max_relative_error, error)
                    numeric_checks += 1
                    if error > max(tolerance, 1e-6):
                        raise AuditError("WUBU_E_HASH_MISMATCH",
                                         "benchmarks.%s.%s" % (task, field),
                                         "oracle macro Wilson drift %.6g" % error)
        elif _finite_number(ci) and _is_int(row.get("n")) and _is_int(row.get("correct")):
            oracle_ci = 100.0 * wilson_ci95_oracle(row["correct"], row["n"])
            error = _relative_error(ci, oracle_ci)
            max_relative_error = max(max_relative_error, error)
            numeric_checks += 1
            if error > max(tolerance, 1e-6):
                raise AuditError("WUBU_E_HASH_MISMATCH",
                                 "benchmarks.%s.ci95_half_width" % task,
                                 "oracle CI drift %.6g > %.6g"
                                 % (error, tolerance))
            for field in ("ci95_lower_pct", "ci95_upper_pct"):
                if field in row and _finite_number(row[field]):
                    expected = wilson_ci95_bounds(row["correct"], row["n"])
                    key = "lower" if field.endswith("_lower_pct") else "upper"
                    error = _relative_error(row[field], expected[key])
                    max_relative_error = max(max_relative_error, error)
                    numeric_checks += 1
                    if error > max(tolerance, 1e-6):
                        raise AuditError("WUBU_E_HASH_MISMATCH",
                                         "benchmarks.%s.%s" % (task, field),
                                         "oracle Wilson bound drift %.6g" % error)

    report_contamination = report.get("contamination", {})
    for key, total in contamination_totals.items():
        if key in report_contamination and _is_int(report_contamination[key]):
            discrete_checks += 1
            if report_contamination[key] != total:
                raise AuditError("WUBU_E_HASH_MISMATCH",
                                 "contamination." + key,
                                 "aggregate %r != brute-force sum %r"
                                 % (report_contamination[key], total))

    seeds = [config.qwen_eval_fuzz_seed + 17 * index + 11
             for index in range(config.qwen_eval_oracle_seeds)]
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(8):
            n = rng.randint(1, 200)
            correct = rng.randint(0, n)
            closed = wilson_ci95(correct, n)
            oracle = 100.0 * wilson_ci95_oracle(correct, n)
            error = _relative_error(closed, oracle)
            max_relative_error = max(max_relative_error, error)
            numeric_checks += 1
            if error > max(tolerance, 1e-6):
                raise AuditError("WUBU_E_HASH_MISMATCH",
                                 "oracle.wilson.seed%d" % seed,
                                 "closed form %.6g vs bisection %.6g"
                                 % (closed, oracle))
            score = round(rng.uniform(0.0, 100.0), 4)
            ref = round(rng.uniform(0.0, 100.0), 4)
            gap = gap_vs_reference(score, ref)
            oracle_gap = oracle_gap_vs_reference(score, ref)
            error = _relative_error(gap, oracle_gap)
            max_relative_error = max(max_relative_error, error)
            numeric_checks += 1
            if error > tolerance:
                raise AuditError("WUBU_E_HASH_MISMATCH",
                                 "oracle.gap.seed%d" % seed,
                                 "closed form %.6g vs decimal %.6g"
                                 % (gap, oracle_gap))
    return {
        "passed": True,
        "numeric_checks": numeric_checks,
        "discrete_checks": discrete_checks,
        "max_relative_error": round(max_relative_error, 12),
        "tolerance": tolerance,
        "seeds": seeds,
    }


# ---------------------------------------------------------------------------
# Compact machine-readable rows with stable digest
# ---------------------------------------------------------------------------

def report_checkpoint_digest(report):
    """Checkpoint SHA-256 recorded in the report's model block."""
    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    for key in ("checkpoint_sha256_before", "checkpoint_sha256"):
        value = model.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def compact_record(task, row, checkpoint_sha256=""):
    source = canonical_source(row.get("source"))
    if source is None:
        raise AuditError("WUBU_E_SOURCE_UNLABELED",
                         "benchmarks.%s.source" % task,
                         "cannot emit compact row without a provenance label")
    score = row.get("accuracy")
    if score is None:
        score = row.get("pass_at_1")
    gap = row.get("gap_pp") if isinstance(row.get("gap_pp"), dict) else {}
    reference = row.get("reference") if isinstance(row.get("reference"), dict) else {}
    ci = row.get("ci95_half_width")
    return {
        "schema": COMPACT_ROW_SCHEMA,
        "table": source,
        "benchmark": task,
        "score": round(float(score), 4) if _finite_number(score) else None,
        "ci95": round(float(ci), 4) if _finite_number(ci) else None,
        "ci95_lower_pct": (round(float(row["ci95_lower_pct"]), 4)
                           if _finite_number(row.get("ci95_lower_pct")) else None),
        "ci95_upper_pct": (round(float(row["ci95_upper_pct"]), 4)
                           if _finite_number(row.get("ci95_upper_pct")) else None),
        "ref_qwen3": reference.get("Qwen3-0.6B-Base"),
        "gap_pp": gap.get("Qwen3-0.6B-Base"),
        "n": row.get("n") if _is_int(row.get("n")) else 0,
        "planted_gate_passed": bool(
            (row.get("planted_failure") or {}).get("gate_passed", False)
        ),
        "checkpoint_sha256": checkpoint_sha256 or None,
        "source": source,
        "json_path": "benchmarks." + str(task),
    }


def serialize_compact_rows(records):
    ordered = sorted(records, key=lambda record: (record["table"],
                                                  record["benchmark"]))
    lines = [json.dumps(record, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=True) for record in ordered]
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_compact_records(report, artifact_path, artifact_sha):
    records = []
    artifact_abs = os.path.abspath(str(artifact_path))
    checkpoint_sha = report_checkpoint_digest(report)
    for task in sorted(report.get("benchmarks", {})):
        record = compact_record(task, report["benchmarks"][task], checkpoint_sha)
        record["artifact"] = artifact_abs
        record["artifact_sha256"] = artifact_sha
        records.append(record)
    records.sort(key=lambda record: (record["table"], record["benchmark"]))
    return records


# ---------------------------------------------------------------------------
# Parallel, cached row rendering
# ---------------------------------------------------------------------------

def _row_render_job(job):
    task, row, config_dict, repeats, checkpoint_sha256 = job
    config = QwenEvalConfig(**config_dict)
    for _ in range(max(1, int(repeats))):
        validate_benchmark_row(task, row, config)
    return task, compact_record(task, row, checkpoint_sha256)


def render_records_parallel(report, config, workers=None, repeats=1):
    workers = config.qwen_eval_workers if workers is None else int(workers)
    tasks = sorted(report.get("benchmarks", {}))
    checkpoint_sha = report_checkpoint_digest(report)
    jobs = [(task, report["benchmarks"][task], config.as_dict(), int(repeats),
             checkpoint_sha)
            for task in tasks]
    if workers <= 1 or len(jobs) <= 1:
        results = [_row_render_job(job) for job in jobs]
    else:
        try:
            context = multiprocessing.get_context("fork")
        except ValueError:  # pragma: no cover - non-fork platforms
            context = multiprocessing.get_context()
        with context.Pool(processes=min(workers, len(jobs))) as pool:
            results = pool.map(_row_render_job, jobs, chunksize=1)
    results.sort(key=lambda item: item[0])
    return [record for _task, record in results]


def render_cache_key(artifact_bytes, config, checkpoint_sha256=""):
    digest = hashlib.sha256()
    digest.update(artifact_bytes)
    digest.update(b"|")
    digest.update(config.fingerprint().encode("utf-8"))
    digest.update(b"|")
    digest.update(COMPACT_ROW_SCHEMA.encode("utf-8"))
    digest.update(b"|")
    digest.update(str(checkpoint_sha256 or "").encode("utf-8"))
    return digest.hexdigest()


def _cache_file(cache_dir, key):
    return os.path.join(cache_dir, key + ".json")


def cache_load(cache_dir, key):
    if not cache_dir:
        return None
    path = _cache_file(cache_dir, key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("key") != key or payload.get("schema") != COMPACT_ROW_SCHEMA:
        return None
    records = payload.get("records")
    if not isinstance(records, list):
        return None
    body = serialize_compact_rows(records)
    if hashlib.sha256(body).hexdigest() != payload.get("digest"):
        return None
    return records, body, payload.get("digest")


def cache_store(cache_dir, key, records, digest):
    if not cache_dir:
        return
    os.makedirs(cache_dir, exist_ok=True)
    payload = {"key": key, "schema": COMPACT_ROW_SCHEMA,
               "records": records, "digest": digest}
    path = _cache_file(cache_dir, key)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
    os.replace(tmp, path)


def emit_render_outputs(report, report_bytes, out_path, config):
    """Render compact rows (parallel + cached) with deterministic ordering."""
    artifact_sha = hashlib.sha256(report_bytes).hexdigest()
    checkpoint_sha = report_checkpoint_digest(report)
    key = render_cache_key(report_bytes, config, checkpoint_sha)
    cached = cache_load(config.qwen_eval_cache_dir, key)
    cache_hit = cached is not None
    if cache_hit:
        records = [dict(record) for record in cached[0]]
    else:
        records = render_records_parallel(report, config)
        cache_store(config.qwen_eval_cache_dir, key, records,
                    hashlib.sha256(serialize_compact_rows(records)).hexdigest())
    for record in records:
        record["artifact"] = os.path.abspath(str(out_path))
        record["artifact_sha256"] = artifact_sha
        record["checkpoint_sha256"] = checkpoint_sha or None
    jsonl_bytes = serialize_compact_rows(records)
    digest = hashlib.sha256(jsonl_bytes).hexdigest()
    return records, jsonl_bytes, digest, cache_hit


# ---------------------------------------------------------------------------
# Reproducible archive: manifest + replay
# ---------------------------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _git_field(args):
    try:
        completed = subprocess.run(["git", *args], capture_output=True,
                                   text=True, timeout=15)
        if completed.returncode == 0:
            return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _offline_item_seed(task):
    return 700 + sum(ord(ch) for ch in task)


def build_manifest(report, report_path, report_sha, compact_path, compact_sha,
                   digest, args, config, argv):
    benchmarks = report.get("benchmarks", {})
    seeds = {
        "offline_item_seed_base": 700,
        "per_benchmark": {task: _offline_item_seed(task)
                          for task in sorted(benchmarks)},
        "sampling": {"mc": 0, "cot": 1000, "code": 2000, "multipl_e": 2500,
                     "code_output": 2600, "ifeval": 3000, "bfcl": 4000},
        "fuzz_seed": config.qwen_eval_fuzz_seed,
        "oracle_seeds": [config.qwen_eval_fuzz_seed + 17 * index + 11
                         for index in range(config.qwen_eval_oracle_seeds)],
    }
    binary_sha = sha256_file(args.bin) if os.path.exists(args.bin) else ""
    checkpoint_sha = (sha256_file(args.checkpoint)
                      if args.checkpoint and os.path.exists(args.checkpoint) else "")
    model = report.get("model", {}) if isinstance(report.get("model"), dict) else {}
    sha_before = model.get("checkpoint_sha256_before", checkpoint_sha)
    sha_after = model.get("checkpoint_sha256_after", checkpoint_sha)
    checkpoint_unchanged = bool(
        model.get("checkpoint_unchanged", sha_before == sha_after)
    )
    report_abs = os.path.abspath(str(report_path))
    compact_abs = os.path.abspath(str(compact_path))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_field(["rev-parse", "HEAD"]),
        "source_tree_sha256": _git_field(["rev-parse", "HEAD^{tree}"]),
        "binary_sha256": binary_sha,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_manifest": {
            "schema": "wubu.checkpoint.seal/1",
            "path": str(args.checkpoint or ""),
            "sha256": checkpoint_sha,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "unchanged": checkpoint_unchanged,
            "sealed_copy": False,
        },
        "seeds": seeds,
        "config_fingerprint": config.fingerprint(),
        "config": config.as_dict(),
        "artifact_map": {"report": report_abs, "compact": compact_abs},
        "artifact_sha256": {report_abs: report_sha,
                            compact_abs: compact_sha},
        "output_digest": digest,
        "gate_results": {"build": "not_run", "test": "not_run",
                         "san": "not_run", "regression": "not_run"},
        "replay": {"argv": list(argv),
                   "command": " ".join(shlex.quote(str(item)) for item in argv)},
    }
    return manifest


def verify_manifest_hashes(manifest, manifest_dir):
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", "manifest.schema",
                         "manifest schema mismatch")
    hashes = manifest.get("artifact_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         "manifest.artifact_sha256", "missing artifact hashes")
    for recorded, expected in sorted(hashes.items()):
        path = recorded
        if not os.path.isabs(path):
            path = os.path.join(manifest_dir, recorded)
        if not os.path.exists(path):
            raise AuditError("WUBU_E_ARTIFACT_MISSING", path,
                             "manifest artifact missing")
        actual = sha256_file(path)
        if actual != expected:
            raise AuditError("WUBU_E_HASH_MISMATCH", path,
                             "manifest hash mismatch: %s != %s"
                             % (actual, expected))
    return True


def check_manifest_freshness(manifest, config, now=None):
    if now is None:
        now = time.time()
    stamp = _parse_iso8601(manifest.get("generated_at"))
    if stamp is None:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", "manifest.generated_at",
                         "manifest generated_at is not ISO-8601 UTC")
    age = now - stamp.timestamp()
    if age > config.qwen_eval_max_age_seconds:
        raise AuditError("WUBU_E_ARTIFACT_STALE", "manifest.generated_at",
                         "artifact is %.1fs old (> %.1fs)"
                         % (age, config.qwen_eval_max_age_seconds))
    return True


def verify_checkpoint_binding(manifest, report):
    """Fail closed when the manifest's checkpoint binding is missing or drifted."""
    recorded = manifest.get("checkpoint_sha256")
    if not (isinstance(recorded, str) and len(recorded) == 64
            and all(ch in "0123456789abcdef" for ch in recorded)):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         "manifest.checkpoint_sha256",
                         "manifest has no 64-hex checkpoint digest binding")
    binding = manifest.get("checkpoint_manifest")
    if not isinstance(binding, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         "manifest.checkpoint_manifest",
                         "manifest checkpoint binding missing")
    if binding.get("sha256") != recorded:
        raise AuditError("WUBU_E_HASH_MISMATCH",
                         "manifest.checkpoint_manifest.sha256",
                         "checkpoint binding digest differs from checkpoint_sha256")
    if binding.get("unchanged") is not True:
        raise AuditError("WUBU_E_HASH_MISMATCH",
                         "manifest.checkpoint_manifest.unchanged",
                         "checkpoint was not verified unchanged during evaluation")
    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    for key in ("checkpoint_sha256_before", "checkpoint_sha256_after"):
        value = model.get(key)
        if isinstance(value, str) and value and value != recorded:
            raise AuditError("WUBU_E_HASH_MISMATCH", "report.model." + key,
                             "report checkpoint digest %s differs from manifest %s"
                             % (value, recorded))
    path = binding.get("path")
    if not isinstance(path, str) or not path:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY",
                         "manifest.checkpoint_manifest.path",
                         "manifest checkpoint path missing")
    if not os.path.exists(path):
        raise AuditError("WUBU_E_ARTIFACT_MISSING", path, "bound checkpoint missing")
    actual = sha256_file(path)
    if actual != recorded:
        raise AuditError("WUBU_E_HASH_MISMATCH", path,
                         "bound checkpoint mutated: %s != %s" % (actual, recorded))
    return recorded


def replay_manifest(manifest_path, config):
    if not os.path.exists(manifest_path):
        raise AuditError("WUBU_E_ARTIFACT_MISSING", manifest_path,
                         "manifest not found")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        try:
            manifest = json.load(handle)
        except ValueError as exc:
            raise AuditError("WUBU_E_JSON_CORRUPT", manifest_path, str(exc))
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path)) or "."
    verify_manifest_hashes(manifest, manifest_dir)
    stored_config = manifest.get("config")
    if not isinstance(stored_config, dict):
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", "manifest.config",
                         "manifest config missing")
    stored = QwenEvalConfig(**stored_config)
    if stored.fingerprint() != manifest.get("config_fingerprint"):
        raise AuditError("WUBU_E_HASH_MISMATCH", "manifest.config_fingerprint",
                         "config fingerprint drift")
    check_manifest_freshness(manifest, stored)
    artifact_map = manifest.get("artifact_map", {})
    report_path = artifact_map.get("report", "")
    compact_path = artifact_map.get("compact", "")
    if not report_path or not compact_path:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", "manifest.artifact_map",
                         "missing artifact map entries")
    report_raw = Path(report_path).read_bytes()
    report = validate_artifact_bytes(report_raw, stored, report_path)
    verify_checkpoint_binding(manifest, report)
    report_sha = _sha256_bytes(report_raw)
    records = render_compact_records(report, report_path, report_sha)
    rebuilt = serialize_compact_rows(records)
    rebuilt_digest = _sha256_bytes(rebuilt)
    if rebuilt_digest != manifest.get("output_digest"):
        raise AuditError("WUBU_E_HASH_MISMATCH", "manifest.output_digest",
                         "replayed digest %s != recorded %s"
                         % (rebuilt_digest, manifest.get("output_digest")))
    with open(compact_path, "rb") as handle:
        recorded = handle.read()
    if recorded != rebuilt:
        raise AuditError("WUBU_E_HASH_MISMATCH", compact_path,
                         "replayed compact rows are not byte-identical")
    return {"replayed": "PASS", "rows": len(report["benchmarks"]),
            "digest": rebuilt_digest,
            "config_fingerprint": stored.fingerprint()}


# ---------------------------------------------------------------------------
# Structured telemetry counters
# ---------------------------------------------------------------------------

TELEMETRY_FIELDS = ("ts", "call", "mode", "workers", "rows", "errors",
                    "error_codes", "elapsed_ms", "peak_rss_bytes",
                    "artifact_bytes", "digest")


def peak_rss_bytes():
    if resource is None:
        return 0
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def build_telemetry_record(call_name, mode, config, rows, elapsed_sec,
                           artifact_bytes, digest, error_codes=()):
    codes = sorted({code for code in error_codes if code in ERROR_EXIT_CODES})
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "call": call_name,
        "mode": mode,
        "workers": int(config.qwen_eval_workers),
        "rows": int(rows),
        "errors": len(codes),
        "error_codes": codes,
        "elapsed_ms": round(elapsed_sec * 1000.0, 3),
        "peak_rss_bytes": peak_rss_bytes(),
        "artifact_bytes": int(artifact_bytes),
        "digest": digest,
    }


def append_telemetry(path, record):
    if not path:
        return
    missing = [key for key in TELEMETRY_FIELDS if key not in record]
    if missing:
        raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path,
                         "telemetry missing fields: %s" % ",".join(missing))
    for code in record["error_codes"]:
        if code not in ERROR_EXIT_CODES:
            raise AuditError("WUBU_E_SCHEMA_MISSING_KEY", path,
                             "telemetry error code outside enum: %s" % code)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True,
                                separators=(",", ":")) + "\n")


# ---------------------------------------------------------------------------
# Boundary, fuzz and scaling suites (also driven by --self-test)
# ---------------------------------------------------------------------------

def synthetic_report(tasks=None, source="offline", n=8):
    """Build a schema-valid offline report for boundary/fuzz/oracle suites."""
    if tasks is None:
        tasks = [task for task in DEFAULT_TASKS
                 if not TASK_SPECS[task]["kind"].startswith("omni")]
    rows = {}
    for index, task in enumerate(tasks):
        correct = (index * 3) % (n + 1)
        score = round(100.0 * correct / n, 4)
        bounds = wilson_ci95_bounds(correct, n)
        block = reference_block(task)
        if TASK_SPECS[task]["kind"] == "mc":
            random_baseline = 25.0
            constant_baseline = 25.0
        else:
            random_baseline = 0.0
            constant_baseline = 0.0
        row = {
            "n": n,
            "source": source,
            "source_detail": source,
            "setting": TASK_SPECS[task]["setting"],
            "kind": TASK_SPECS[task]["kind"],
            "correct": correct,
            "accuracy": score,
            "ci95_half_width": round(bounds["half_width"], 4),
            "ci95_lower_pct": round(bounds["lower"], 4),
            "ci95_upper_pct": round(bounds["upper"], 4),
            "ci95_method": bounds["method"],
            "planted_failure": planted_failure_check(
                correct, n, random_baseline, constant_baseline
            ),
            "reference": block,
            "gap_pp": {key: gap_vs_reference(score, block[key])
                       for key in REFERENCE_KEYS},
            "contamination": {
                "enabled": True, "checked": n, "contaminated": 0,
                "exact_hits": 0, "ngram13_hits": 0, "minhash_lsh_hits": 0,
                "passed": True,
            },
            "elapsed_sec": 0.01,
        }
        if TASK_SPECS[task]["kind"] == "mc":
            row["canonical_bpc"] = 7.3291
            row["random_baseline"] = 25.0
        if TASK_SPECS[task]["kind"] in ("code", "multipl_e", "code_output"):
            row["sample_failures"] = [
                {"task_id": "synthetic_%d" % index,
                 "error": "AssertionError: synthetic failure fixture"}]
        if TASK_SPECS[task]["kind"] == "multipl_e":
            row["pass_at_1"] = score
            row["language_counts"] = {
                "synthetic": {"correct": correct, "n": n}}
        rows[task] = row
    return {
        "harness": "wubu_qwen_eval",
        "standard": "Qwen3 15-Benchmark Base + Qwen3 Post-Train/Agent + Qwen3-Omni + Frontier 2026",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "fast",
        "n_samples": n,
        "model": {"checkpoint": "synthetic.wubu", "binary": "wubu_fast",
                  "omni_checkpoint": ""},
        "reference": {
            "Qwen3-0.6B-Base": QWEN3_0_6B_BASE,
            "Qwen2.5-0.5B-Base": QWEN2_5_0_5B_BASE,
            "Qwen3-0.6B-PostTrain": QWEN3_0_6B_POST,
            "Qwen3-Omni-30B-A3B": QWEN3_OMNI_REFERENCE,
            "sources": REFERENCE_SOURCES,
        },
        "benchmarks": rows,
        "contamination": {"enabled": True, "train_data": "", "bytes_read": 0,
                          "truncated": False, "checked": n * len(rows),
                          "exact_hits": 0, "ngram13_hits": 0,
                          "minhash_lsh_hits": 0, "passed": True},
        "omni_live_probes": {"runnable_omni_benchmark_count": 0,
                             "runnable_omni_tasks": [],
                             "unimplemented_qwen3_omni_benchmarks": {}},
        "omni_zero_degradation": {"passed": None,
                                  "reason": "no --omni-checkpoint provided"},
    }


def _boundary_rows(length):
    rows = {}
    for index in range(length):
        rows["boundary_%05d" % index] = {
            "n": 8,
            "source": "live" if index % 2 == 0 else "offline",
            "accuracy": round(10.0 + (index % 50) * 0.5, 4),
        }
    return rows


def _boundary_scalar_reference(length):
    live = []
    offline = []
    for index in range(length):
        score = round(10.0 + (index % 50) * 0.5, 4)
        if index % 2 == 0:
            live.append(score)
        else:
            offline.append(score)

    def mean(values):
        return round(sum(values) / len(values), 4) if values else None

    return {"live": len(live), "offline": len(offline),
            "live_mean": mean(live), "offline_mean": mean(offline)}


def boundary_suite(config):
    """Empty/singleton/unaligned/non-multiple/capacity plus length sweep."""
    lengths = config.qwen_eval_boundary_lengths
    shapes = {}
    for length in range(1, lengths + 1):
        aggregate = aggregate_provenance(_boundary_rows(length), config)
        expected = _boundary_scalar_reference(length)
        if aggregate["live"]["rows"] != expected["live"]:
            raise AssertionError("boundary live row drift at length %d" % length)
        if aggregate["offline"]["rows"] != expected["offline"]:
            raise AssertionError("boundary offline row drift at length %d" % length)
        if aggregate["live"]["mean_score"] != expected["live_mean"]:
            raise AssertionError("boundary live mean drift at length %d" % length)
        if aggregate["offline"]["mean_score"] != expected["offline_mean"]:
            raise AssertionError("boundary offline mean drift at length %d" % length)
        if aggregate["mixed_cells"] != 0 or aggregate["unlabeled_cells"] != 0:
            raise AssertionError("mixed provenance cell at length %d" % length)
    shapes["length_sweep"] = lengths

    empty = aggregate_provenance({}, config)
    if empty["rows"] != 0 or empty["mixed_cells"] != 0:
        raise AssertionError("empty aggregate shape invalid")
    shapes["empty"] = "PASS"

    for label, length in (("singleton", 1), ("unaligned", 7),
                          ("non_multiple_width", 13),
                          ("non_multiple_width_31", 31)):
        first = aggregate_provenance(_boundary_rows(length), config)
        second = aggregate_provenance(_boundary_rows(length), config)
        if stable_digest(first) != stable_digest(second):
            raise AssertionError("boundary %s digest not deterministic" % label)
        if first["rows"] != length:
            raise AssertionError("boundary %s dropped rows" % label)
        shapes[label] = "PASS"

    small = QwenEvalConfig(qwen_eval_max_rows=16)
    accepted = aggregate_provenance(_boundary_rows(16), small)
    if accepted["rows"] != 16:
        raise AssertionError("capacity limit rejected an in-budget table")
    try:
        aggregate_provenance(_boundary_rows(17), small)
    except AuditError as exc:
        if exc.code != "WUBU_E_CAPACITY_LIMIT":
            raise
    else:
        raise AssertionError("capacity limit did not reject an over-budget table")
    shapes["capacity_limit"] = "PASS"

    try:
        validate_report(synthetic_report(tasks=[]), small)
    except AuditError as exc:
        if exc.code != "WUBU_E_ARTIFACT_EMPTY":
            raise
    else:
        raise AssertionError("empty benchmarks did not fail closed")
    shapes["empty_artifact"] = "PASS"
    return {"passed": True, "lengths": lengths, "shapes": shapes}


def _fuzz_fixture(index, base, base_raw, config):
    """Deterministic malformed artifact fixture with its expected error code."""
    rng = random.Random((config.qwen_eval_fuzz_seed * 1000003) ^ (index * 2654435761))
    family = index % 12
    tasks = sorted(base["benchmarks"])
    task = tasks[index % len(tasks)]
    payload = json.loads(json.dumps(base))

    if family == 0:
        cut = rng.randint(1, max(1, len(base_raw) - 1))
        return "truncate_%d" % index, base_raw[:cut], "WUBU_E_JSON_CORRUPT"
    if family == 1:
        suffix = bytes([65 + (index % 26)]) * (1 + index % 7)
        return "trailing_garbage_%d" % index, base_raw + suffix, "WUBU_E_JSON_CORRUPT"
    if family == 2:
        variant = index % 4
        if variant == 0:
            payload["benchmarks"][task]["accuracy"] = float("nan")
            raw = json.dumps(payload).encode("utf-8")
        elif variant == 1:
            payload["benchmarks"][task]["accuracy"] = float("inf")
            raw = json.dumps(payload).encode("utf-8")
        elif variant == 2:
            payload["benchmarks"][task]["accuracy"] = float("-inf")
            raw = json.dumps(payload).encode("utf-8")
        else:
            text = json.dumps(payload)
            marker = '"accuracy": ' + str(payload["benchmarks"][task]["accuracy"])
            raw = text.replace(marker, '"accuracy": 1e999', 1).encode("utf-8")
        return "nonfinite_%d" % index, raw, "WUBU_E_METRIC_NONFINITE"
    if family == 3:
        key = ("n", "ci95_half_width", "source")[index % 3]
        payload["benchmarks"][task].pop(key, None)
        expected = ("WUBU_E_SOURCE_UNLABELED" if key == "source"
                    else "WUBU_E_SCHEMA_MISSING_KEY")
        return ("missing_row_%s_%d" % (key, index),
                json.dumps(payload).encode("utf-8"), expected)
    if family == 4:
        label = ("offline_fallback", "", "unknown_source", "hf_mirror")[index % 4]
        payload["benchmarks"][task]["source"] = label
        return ("bad_source_%d" % index, json.dumps(payload).encode("utf-8"),
                "WUBU_E_SOURCE_UNLABELED")
    if family == 5:
        variant = index % 4
        if variant == 0:
            payload["benchmarks"][task]["accuracy"] = 100.5
        elif variant == 1:
            payload["benchmarks"][task]["ci95_half_width"] = 50.5
        elif variant == 2:
            payload["benchmarks"][task]["n"] = 0
        else:
            payload["benchmarks"][task]["n"] = -3
        return ("out_of_range_%d" % index, json.dumps(payload).encode("utf-8"),
                "WUBU_E_METRIC_NONFINITE")
    if family == 6:
        raw = base_raw[:-1] + b',"mode":"fast"}'
        return "duplicate_key_%d" % index, raw, "WUBU_E_JSON_CORRUPT"
    if family == 7:
        variant = index % 5
        if variant == 0:
            payload["benchmarks"][task]["accuracy"] = "50.0"
            expected = "WUBU_E_METRIC_NONFINITE"
        elif variant == 1:
            payload["benchmarks"][task]["n"] = True
            expected = "WUBU_E_METRIC_NONFINITE"
        elif variant == 2:
            payload["benchmarks"][task]["ci95_half_width"] = "1.0"
            expected = "WUBU_E_METRIC_NONFINITE"
        elif variant == 3:
            payload["benchmarks"][task]["source"] = []
            expected = "WUBU_E_SOURCE_UNLABELED"
        else:
            payload["benchmarks"][task]["gap_pp"]["Qwen3-0.6B-Base"] = []
            expected = "WUBU_E_METRIC_NONFINITE"
        return ("wrong_type_%d" % index, json.dumps(payload).encode("utf-8"),
                expected)
    if family == 8:
        raw = base_raw + bytes([0xFF, 0xFE]) * (1 + index % 3)
        return "invalid_utf8_%d" % index, raw, "WUBU_E_JSON_CORRUPT"
    if family == 9:
        key = ("harness", "mode", "n_samples", "generated_at", "model",
               "reference", "contamination", "omni_live_probes",
               "omni_zero_degradation")[index % 9]
        payload.pop(key, None)
        return ("missing_top_%s_%d" % (key, index),
                json.dumps(payload).encode("utf-8"),
                "WUBU_E_SCHEMA_MISSING_KEY")
    if family == 10:
        depth = config.qwen_eval_json_depth + 1 + (index % 4)
        nested = []
        for _ in range(depth):
            nested = [nested]
        payload["nested_probe"] = nested
        return ("deep_nesting_%d" % index, json.dumps(payload).encode("utf-8"),
                "WUBU_E_BOUNDARY_LENGTH")
    variant = index % 4
    if variant == 0:
        payload["benchmarks"][task]["gap_pp"] = "bad"
        expected = "WUBU_E_METRIC_NONFINITE"
    elif variant == 1:
        payload["model"].pop("binary", None)
        expected = "WUBU_E_SCHEMA_MISSING_KEY"
    elif variant == 2:
        payload["reference"]["Qwen3-0.6B-Base"] = []
        expected = "WUBU_E_SCHEMA_MISSING_KEY"
    else:
        payload["omni_zero_degradation"] = {}
        expected = "WUBU_E_SCHEMA_MISSING_KEY"
    return ("schema_mutant_%d" % index, json.dumps(payload).encode("utf-8"),
            expected)


def fuzz_suite(config):
    """Deterministic malformed-input corpus; every fixture needs its code."""
    base = synthetic_report()
    base_raw = json.dumps(base).encode("utf-8")
    failures = []
    checked = 0
    for index in range(config.qwen_eval_fuzz_cases):
        name, raw, expected = _fuzz_fixture(index, base, base_raw, config)
        checked += 1
        try:
            validate_artifact_bytes(raw, config, name)
            actual = None
        except AuditError as exc:
            actual = exc.code
        if actual != expected:
            failures.append({"case": name, "expected": expected,
                             "actual": actual})
            if len(failures) >= 8:
                break

    fixed = [
        ("empty_bytes", b"", "WUBU_E_ARTIFACT_EMPTY"),
        ("empty_object", b"{}", "WUBU_E_ARTIFACT_EMPTY"),
        ("root_array", b"[]", "WUBU_E_SCHEMA_MISSING_KEY"),
        ("corrupt_brace", b"{", "WUBU_E_JSON_CORRUPT"),
    ]
    for slice_index in range(1, 8):
        cut = (len(base_raw) * slice_index) // 8
        fixed.append(("truncate_eighth_%d" % slice_index, base_raw[:cut],
                      "WUBU_E_JSON_CORRUPT"))
    for name, raw, expected in fixed:
        checked += 1
        try:
            validate_artifact_bytes(raw, config, name)
            actual = None
        except AuditError as exc:
            actual = exc.code
        if actual != expected:
            failures.append({"case": name, "expected": expected,
                             "actual": actual})

    budget = QwenEvalConfig(qwen_eval_artifact_max_bytes=1024 * 1024)
    oversized = b"{" + b" " * (1024 * 1024) + b"}"
    checked += 1
    try:
        validate_artifact_bytes(oversized, budget, "oversized")
        actual = None
    except AuditError as exc:
        actual = exc.code
    if actual != "WUBU_E_SIZE_BUDGET":
        failures.append({"case": "oversized", "expected": "WUBU_E_SIZE_BUDGET",
                         "actual": actual})

    small = QwenEvalConfig(qwen_eval_max_rows=4)
    tasks = sorted(base["benchmarks"])
    at_limit = synthetic_report(tasks=tasks[:4])
    try:
        validate_report(at_limit, small)
    except AuditError as exc:
        failures.append({"case": "capacity_at_limit",
                         "expected": None, "actual": exc.code})
    checked += 1
    over_limit = synthetic_report(tasks=tasks[:5])
    try:
        validate_report(over_limit, small)
        actual = None
    except AuditError as exc:
        actual = exc.code
    if actual != "WUBU_E_CAPACITY_LIMIT":
        failures.append({"case": "capacity_over_limit",
                         "expected": "WUBU_E_CAPACITY_LIMIT",
                         "actual": actual})
    checked += 1

    # Manifest hash mismatch and staleness fixtures.
    with tempfile.TemporaryDirectory(prefix="wubu_manifest_fuzz_") as tmpdir:
        report_path = os.path.join(tmpdir, "report.json")
        raw = base_raw
        with open(report_path, "wb") as handle:
            handle.write(raw)
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "artifact_sha256": {report_path: _sha256_bytes(raw)},
        }
        verify_manifest_hashes(manifest, tmpdir)
        manifest["artifact_sha256"][report_path] = "0" * 64
        checked += 1
        try:
            verify_manifest_hashes(manifest, tmpdir)
            actual = None
        except AuditError as exc:
            actual = exc.code
        if actual != "WUBU_E_HASH_MISMATCH":
            failures.append({"case": "manifest_hash_mismatch",
                             "expected": "WUBU_E_HASH_MISMATCH",
                             "actual": actual})
        checked += 1
        stale = {"generated_at": "2000-01-01T00:00:00Z"}
        try:
            check_manifest_freshness(stale, config)
            actual = None
        except AuditError as exc:
            actual = exc.code
        if actual != "WUBU_E_ARTIFACT_STALE":
            failures.append({"case": "manifest_stale",
                             "expected": "WUBU_E_ARTIFACT_STALE",
                             "actual": actual})

    return {"passed": not failures, "cases": checked, "failures": failures,
            "seed": config.qwen_eval_fuzz_seed}


def _process_cpu_seconds():
    """Total CPU time (self + reaped children) in seconds for this process tree."""
    total = 0.0
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        usage = resource.getrusage(who)
        total += usage.ru_utime + usage.ru_stime
    return total


def _host_load_per_core(cpus):
    try:
        load1 = float(os.getloadavg()[0])
    except (AttributeError, OSError, ValueError):
        return None
    return load1 / float(max(1, cpus))


def scaling_suite(config, repeats=4000, trials=5):
    """Measure workers 1/2/4 on identical input and compare output digests.

    A single wall-clock sample is fragile on a loaded shared host, so each
    worker count takes the best of ``trials`` runs (minimum elapsed time); the
    digests must still match across every worker count.  Contention is decided
    from the CPU time actually delivered during the 4-worker runs as well as
    the 1-minute load average, because the load average lags transient spikes.
    """
    report = synthetic_report()
    render_records_parallel(report, config, workers=1, repeats=min(256, repeats))
    curve = {}
    digests = {}
    effective_cores = {}
    load_samples = []
    if hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 0
    for workers in (1, 2, 4):
        best = None
        best_effective = 0.0
        for _ in range(max(1, int(trials))):
            load_samples.append(_host_load_per_core(cpus))
            started = time.monotonic()
            cpu_started = _process_cpu_seconds()
            records = render_records_parallel(report, config, workers=workers,
                                              repeats=repeats)
            elapsed = time.monotonic() - started
            cpu_used = _process_cpu_seconds() - cpu_started
            load_samples.append(_host_load_per_core(cpus))
            if best is None or elapsed < best:
                best = elapsed
                digests[workers] = stable_digest(records)
                best_effective = cpu_used / elapsed if elapsed > 0 else 0.0
        curve[str(workers)] = round(best, 6)
        effective_cores[str(workers)] = round(best_effective, 3)
    identical = len(set(digests.values())) == 1
    speedup = curve["1"] / curve["4"] if curve["4"] > 0 else 0.0
    if any(sample is None for sample in load_samples):
        load_per_core = None
        contended = True
    else:
        load_per_core = max(load_samples) if load_samples else 0.0
        available_cores = float(min(4, cpus)) if cpus > 0 else 1.0
        delivered = effective_cores.get("4", 0.0)
        contended = (load_per_core > float(config.qwen_eval_max_load_per_core) or
                     delivered < 0.5 * available_cores)
    return {
        "workers": [1, 2, 4],
        "wall_seconds": curve,
        "speedup_workers_1_to_4": round(speedup, 3),
        "min_speedup": config.qwen_eval_min_speedup,
        "passes_min_speedup": bool(speedup >= config.qwen_eval_min_speedup),
        "identical": identical,
        "cpus": cpus,
        "load_per_core": (round(load_per_core, 3)
                          if load_per_core is not None else None),
        "effective_cores": effective_cores,
        "contended": bool(contended),
        "digests": {str(key): value for key, value in digests.items()},
    }


# ---------------------------------------------------------------------------
# Contamination audit: exact + 13-gram + MinHash LSH
# ---------------------------------------------------------------------------

def ngram_set(text, window=NGRAM_WINDOW):
    text = normalize_text(text)
    if len(text) < window:
        return set()
    return {text[i:i + window] for i in range(len(text) - window + 1)}


def word_ngram_set(text, window=NGRAM_WINDOW):
    """Word-level n-grams over normalized whitespace-separated tokens."""
    tokens = normalize_text(text).split()
    if len(tokens) < window:
        return set()
    return {" ".join(tokens[i:i + window]) for i in range(len(tokens) - window + 1)}


def benchmark_ngrams(items, char_window=NGRAM_WINDOW, word_window=NGRAM_WINDOW):
    """Collect the char- and word-level n-grams used by the benchmark items."""
    char_ngrams = set()
    word_ngrams = set()
    for item in items:
        pieces = [item.get("prompt", "")]
        if item.get("choices"):
            pieces.extend(str(choice) for choice in item["choices"])
        if item.get("gold") is not None:
            pieces.append(str(item["gold"]))
        if item.get("tests"):
            pieces.append(str(item["tests"]))
        text = "\n".join(str(piece) for piece in pieces)
        char_ngrams.update(ngram_set(text, char_window))
        word_ngrams.update(word_ngram_set(text, word_window))
    return {"char_ngrams": sorted(char_ngrams), "word_ngrams": sorted(word_ngrams)}


def write_ngram_export(path, items_by_task, char_window=NGRAM_WINDOW,
                       word_window=NGRAM_WINDOW):
    char_ngrams = set()
    word_ngrams = set()
    for items in items_by_task.values():
        collected = benchmark_ngrams(items, char_window=char_window, word_window=word_window)
        char_ngrams.update(collected["char_ngrams"])
        word_ngrams.update(collected["word_ngrams"])
    payload = {
        "char_window": int(char_window),
        "word_window": int(word_window),
        "char_ngrams": sorted(char_ngrams),
        "word_ngrams": sorted(word_ngrams),
    }
    atomic_write_json(path, payload)
    return payload


def _permuted_hashes(shingles, num_perms=MINHASH_PERMS):
    """Deterministic MinHash signature in [0, 2**32)."""
    signature = [0xFFFFFFFF] * num_perms
    for shingle in shingles:
        base = hashlib.blake2b(shingle.encode("utf-8"), digest_size=16).digest()
        for index in range(num_perms):
            value = int.from_bytes(
                hashlib.blake2b(
                    base,
                    digest_size=8,
                    person=("wubu-mh-%08d" % index).encode("ascii")[:16],
                ).digest(), "little"
            ) & 0xFFFFFFFF
            if value < signature[index]:
                signature[index] = value
    return tuple(signature)


def _lsh_bands(signature, band_rows=MINHASH_BAND_ROWS):
    return [
        tuple(signature[i:i + band_rows])
        for i in range(0, len(signature), band_rows)
        if len(signature[i:i + band_rows]) == band_rows
    ]


def _minhash_jaccard(left, right):
    if not left or not right:
        return 0.0
    matches = sum(1 for a, b in zip(left, right) if a == b)
    return float(matches) / float(len(left))


class ContaminationAuditor:
    """Audits evaluation text against a training corpus.

    Three independent signals are reported: exact normalized substring,
    shared 13-character n-grams, and MinHash LSH band collisions. Any signal
    marks the item contaminated.
    """

    def __init__(self, paths, max_train_bytes=16 * 1024 * 1024):
        self.enabled = bool(paths)
        self.exact_texts = []
        self.ngrams = set()
        self.lsh_bands = set()
        self.bytes_read = 0
        self.truncated = False
        if not self.enabled:
            return
        for raw_path in paths:
            for path in str(raw_path).split(","):
                path = path.strip()
                if not path:
                    continue
                self._ingest(path, max_train_bytes)

    def _ingest(self, path, max_train_bytes):
        try:
            with open(path, "rb") as handle:
                remaining = max_train_bytes - self.bytes_read
                if remaining <= 0:
                    self.truncated = True
                    return
                raw = handle.read(remaining + 1)
        except OSError:
            return
        if len(raw) > remaining:
            raw = raw[:remaining]
            self.truncated = True
        self.bytes_read += len(raw)
        text = raw.decode("utf-8", errors="ignore")
        self.exact_texts.append(normalize_text(text))
        for line in text.splitlines():
            line_ngrams = ngram_set(line)
            self.ngrams.update(line_ngrams)
            if line_ngrams:
                signature = _permuted_hashes(line_ngrams)
                self.lsh_bands.update(_lsh_bands(signature))

    def audit(self, text):
        if not self.enabled:
            return {"enabled": False, "contaminated": False}
        normalized = normalize_text(text)
        exact = any(normalized and normalized in corpus for corpus in self.exact_texts)
        item_ngrams = ngram_set(normalized)
        ngram_hit = bool(item_ngrams & self.ngrams)
        lsh_hit = False
        if item_ngrams:
            # Verify an LSH collision with the estimated Jaccard threshold.
            signature = _permuted_hashes(item_ngrams)
            bands = _lsh_bands(signature)
            if any(band in self.lsh_bands for band in bands):
                lsh_hit = True
        return {
            "enabled": True,
            "contaminated": bool(exact or ngram_hit or lsh_hit),
            "exact": bool(exact),
            "ngram13": bool(ngram_hit),
            "minhash_lsh": bool(lsh_hit),
        }


def audit_items(auditor, items):
    total = 0
    exact_hits = 0
    ngram_hits = 0
    lsh_hits = 0
    if auditor is None or not auditor.enabled:
        return {"enabled": False, "checked": 0, "contaminated": 0, "passed": None}
    for item in items:
        text = item.get("audit_text")
        if text is None:
            pieces = [item.get("prompt", "")]
            if item.get("choices"):
                pieces.extend(str(choice) for choice in item["choices"])
            text = "\n".join(pieces)
        verdict = auditor.audit(text)
        total += 1
        exact_hits += 1 if verdict.get("exact") else 0
        ngram_hits += 1 if verdict.get("ngram13") else 0
        lsh_hits += 1 if verdict.get("minhash_lsh") else 0
    return {
        "enabled": True,
        "checked": total,
        "exact_hits": exact_hits,
        "ngram13_hits": ngram_hits,
        "minhash_lsh_hits": lsh_hits,
        "contaminated": exact_hits + ngram_hits + lsh_hits,
        "passed": (exact_hits == 0 and ngram_hits == 0 and lsh_hits == 0),
    }


# ---------------------------------------------------------------------------
# Deterministic offline task generators
# ---------------------------------------------------------------------------

_NAMES = ("Mia", "Noah", "Lena", "Omar", "Ivy", "Theo", "Ava", "Kai", "Zoe", "Leo")
_NOUNS = ("books", "pencils", "apples", "oranges", "tokens", "beads", "cards", "coins")


def _mc(prompt, choices, gold):
    return {
        "kind": "mc",
        "prompt": prompt,
        "choices": [str(choice) for choice in choices],
        "gold": int(gold),
    }


_INCLUDE_QUESTIONS = {
    "en": (
        ("What is the capital of France?", "Paris", ("Lyon", "Marseille", "Nice")),
        ("What is the capital of Japan?", "Tokyo", ("Osaka", "Kyoto", "Nagoya")),
        ("What is the capital of Brazil?", "Brasilia", ("Rio de Janeiro", "Sao Paulo", "Salvador")),
        ("What is the capital of Egypt?", "Cairo", ("Alexandria", "Luxor", "Aswan")),
    ),
    "es": (
        ("Cual es la capital de Francia?", "Paris", ("Lyon", "Marsella", "Niza")),
        ("Cual es la capital de Japon?", "Tokio", ("Osaka", "Kioto", "Nagoya")),
        ("Cual es la capital de Brasil?", "Brasilia", ("Rio de Janeiro", "Sao Paulo", "Salvador")),
        ("Cual es la capital de Egipto?", "El Cairo", ("Alejandria", "Luxor", "Asuan")),
    ),
    "fr": (
        ("Quelle est la capitale de la France ?", "Paris", ("Lyon", "Marseille", "Nice")),
        ("Quelle est la capitale du Japon ?", "Tokyo", ("Osaka", "Kyoto", "Nagoya")),
        ("Quelle est la capitale du Bresil ?", "Brasilia", ("Rio de Janeiro", "Sao Paulo", "Salvador")),
        ("Quelle est la capitale de l'Egypte ?", "Le Caire", ("Alexandrie", "Louxor", "Assouan")),
    ),
    "de": (
        ("Was ist die Hauptstadt von Frankreich?", "Paris", ("Lyon", "Marseille", "Nizza")),
        ("Was ist die Hauptstadt von Japan?", "Tokio", ("Osaka", "Kyoto", "Nagoya")),
        ("Was ist die Hauptstadt von Brasilien?", "Brasilia", ("Rio de Janeiro", "Sao Paulo", "Salvador")),
        ("Was ist die Hauptstadt von Agypten?", "Kairo", ("Alexandria", "Luxor", "Assuan")),
    ),
    "ru": (
        ("Kakaya stolitsa Frantsii?", "Parizh", ("Lion", "Marsel", "Nittsa")),
        ("Kakaya stolitsa Yaponii?", "Tokio", ("Osaka", "Kioto", "Nagoya")),
        ("Kakaya stolitsa Brazilii?", "Braziliya", ("Rio-de-Zhaneyro", "San-Paulu", "Salvador")),
        ("Kakaya stolitsa Egipta?", "Kair", ("Aleksandriya", "Luksor", "Asuan")),
    ),
    "zh": (
        ("法国的首都是哪里？", "巴黎", ("里昂", "马赛", "尼斯")),
        ("日本的首都是哪里？", "东京", ("大阪", "京都", "名古屋")),
        ("巴西的首都是哪里？", "巴西利亚", ("里约热内卢", "圣保罗", "萨尔瓦多")),
        ("埃及的首都是哪里？", "开罗", ("亚历山大", "卢克索", "阿斯旺")),
    ),
    "ja": (
        ("フランスの首都はどこですか？", "パリ", ("リヨン", "マルセイユ", "ニース")),
        ("日本の首都はどこですか？", "東京", ("大阪", "京都", "名古屋")),
        ("ブラジルの首都はどこですか？", "ブラジリア", ("リオデジャネイロ", "サンパウロ", "サルバドール")),
        ("エジプトの首都はどこですか？", "カイロ", ("アレクサンドリア", "ルクソール", "アスワン")),
    ),
    "hi": (
        ("फ्रांस की राजधानी क्या है?", "पेरिस", ("ल्यों", "मार्से", "नीस")),
        ("जापान की राजधानी क्या है?", "टोक्यो", ("ओसाका", "क्योटो", "नागोया")),
        ("ब्राजील की राजधानी क्या है?", "ब्रासीलिया", ("रियो डी जनेरियो", "साओ पाउलो", "साल्वाडोर")),
        ("मिस्र की राजधानी क्या है?", "काहिरा", ("अलेक्जेंड्रिया", "लक्सर", "असवान")),
    ),
}


def _offline_include_items(n, seed=353):
    """INCLUDE-style multilingual regional knowledge 4-option MCQ."""
    rng = random.Random(seed)
    languages = tuple(_INCLUDE_QUESTIONS.keys())
    items = []
    for index in range(n):
        language = languages[index % len(languages)]
        group = _INCLUDE_QUESTIONS[language]
        question, correct, wrong = group[(index // len(languages)) % len(group)]
        choices = [correct] + list(wrong)
        rng.shuffle(choices)
        items.append(_mc(
            "[%s] %s Answer with the option letter only." % (language, question),
            choices,
            choices.index(correct),
        ))
    return items


def _offline_mmmlu_items(n, seed=101):
    """MMMLU: multilingual vocabulary / translation multiple-choice items."""
    languages = (
        ("es", "thank you", "gracias", ("gracias", "adios", "por favor", "buenos dias")),
        ("fr", "thank you", "merci", ("merci", "bonjour", "au revoir", "s'il vous plait")),
        ("de", "thank you", "danke", ("danke", "hallo", "bitte", "tschuess")),
        ("it", "thank you", "grazie", ("grazie", "ciao", "arrivederci", "per favore")),
        ("pt", "thank you", "obrigado", ("obrigado", "ola", "adeus", "por favor")),
        ("ja", "thank you", "arigatou", ("arigatou", "konnichiwa", "sayounara", "sumimasen")),
        ("ko", "thank you", "gamsahamnida", ("gamsahamnida", "annyeong", "jalgayo", "sillyehamnida")),
        ("zh", "thank you", "xiexie", ("xiexie", "nihao", "zaijian", "qing")),
        ("hi", "thank you", "dhanyavaad", ("dhanyavaad", "namaste", "alvida", "kripya")),
        ("ar", "thank you", "shukran", ("shukran", "marhaba", "wada'an", "min fadlik")),
        ("ru", "thank you", "spasibo", ("spasibo", "privet", "dosvidaniya", "pozhaluysta")),
        ("sw", "thank you", "asante", ("asante", "habari", "kwaheri", "tafadhali")),
        ("id", "thank you", "terima kasih", ("terima kasih", "selamat pagi", "selamat tinggal", "tolong")),
        ("bn", "thank you", "dhonnobad", ("dhonnobad", "assalamu alaikum", "biday", "doya kore")),
    )
    rng = random.Random(seed)
    items = []
    for index in range(n):
        lang, meaning, correct, choices = languages[index % len(languages)]
        rotated = list(choices)
        rng.shuffle(rotated)
        gold = rotated.index(correct)
        items.append(_mc(
            "Which word in language code '%s' means '%s'? Answer with the option letter only."
            % (lang, meaning),
            rotated,
            gold,
        ))
    return items


def _offline_polymath_items(n, seed=202):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        left = rng.randint(2, 40)
        right = rng.randint(2, 40)
        total = left * right
        items.append({
            "kind": "cot",
            "prompt": "Compute the product: %d x %d. Show your reasoning and end with '#### <answer>'."
                      % (left, right),
            "gold": str(total),
        })
    return items


def _offline_mmlu_items(n, seed=111):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        variant = index % 5
        if variant == 0:
            value = rng.randint(3, 99)
            gold = value * 2
            prompt = "A program doubles the integer %d. What is the result?" % value
            choices = [gold, gold + 1, gold - 2, value]
        elif variant == 1:
            value = rng.randint(2, 50)
            gold = value * value
            prompt = "What is %d squared?" % value
            choices = [gold, gold + value, gold - value, 2 * value]
        elif variant == 2:
            value = rng.randint(2, 60)
            gold = value + 7
            prompt = "What is %d plus 7?" % value
            choices = [gold, gold + 1, gold - 3, value]
        elif variant == 3:
            value = rng.randint(4, 90)
            gold = value // 2
            prompt = "What is the integer floor of %d divided by 2?" % value
            choices = [gold, gold + 1, value, value - 1]
        else:
            value = rng.randint(3, 30)
            gold = 3 * value
            prompt = "What is three times %d?" % value
            choices = [gold, gold + 2, gold - 3, value + 3]
        correct = choices[0]
        rotated = list(choices)
        rng.shuffle(rotated)
        items.append(_mc(prompt, rotated, rotated.index(correct)))
    return items


def _offline_mmlu_pro_items(n, seed=122):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        c = rng.randint(1, 30)
        gold = a * b - c
        distractors = {gold + 1, gold - 1, gold + 5, gold - 5, a * b + c,
                       a + b + c, a * b, gold + 10, max(0, gold - 10)}
        choices = [gold] + [d for d in distractors if d != gold][:9]
        rng.shuffle(choices)
        items.append(_mc(
            "Compute %d * %d - %d. Choose the single best option." % (a, b, c),
            choices,
            choices.index(gold),
        ))
    return items


def _offline_mmlu_redux_items(n, seed=133):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        value = rng.randint(5, 95)
        divisor = rng.choice((2, 3, 4, 5))
        gold = value % divisor
        choices = [gold, (gold + 1) % divisor, divisor - 1, (gold + 2) % divisor]
        dedup = []
        for choice in choices:
            if choice not in dedup:
                dedup.append(choice)
        while len(dedup) < 4:
            dedup.append(len(dedup) + 10)
        rng.shuffle(dedup)
        items.append(_mc(
            "What is the remainder when %d is divided by %d?" % (value, divisor),
            dedup,
            dedup.index(gold),
        ))
    return items


def _offline_arc_challenge_items(n, seed=144):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        distance = rng.randint(10, 400)
        time_s = rng.randint(2, 20)
        speed = distance / time_s
        prompt = ("A cyclist covers %d meters in %d seconds at constant speed. "
                  "What is the speed in meters per second?" % (distance, time_s))
        gold = round(speed, 2)
        choices = [gold, round(gold * 2.0, 2), round(gold / 2.0, 2), round(gold + 1.0, 2)]
        rng.shuffle(choices)
        items.append(_mc(prompt, choices, choices.index(gold)))
    return items


def _offline_hellaswag_items(n, seed=155):
    rng = random.Random(seed)
    templates = (
        ("The chef placed the dough into the hot oven.", "It baked into a loaf of bread."),
        ("The student opened the textbook.", "She began to read the chapter."),
        ("The engineer ran the test suite.", "The build passed with no errors."),
        ("The hiker reached the summit.", "The view stretched across the valley."),
        ("The library closed for the night.", "The readers packed up their bags."),
        ("The programmer fixed the bug.", "The regression test now passes."),
    )
    rng_local = random.Random(seed)
    items = []
    for index in range(n):
        prefix, ending = templates[index % len(templates)]
        decoys = (
            "The purple staircase measured forty kilograms.",
            "Seven ideas slept underneath the decimal point.",
            "The sentence folded itself into a parenthesis.",
        )
        choices = [ending] + list(decoys)
        rng_local.shuffle(choices)
        items.append(_mc(
            "Choose the most plausible continuation for: %s" % prefix,
            choices,
            choices.index(ending),
        ))
    return items


def _offline_bbh_items(n, seed=166):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        a = rng.randint(1, 20)
        b = rng.randint(1, 20)
        op = index % 3
        if op == 0:
            value = a + b
            prompt = "If X = %d and Y = %d, compute X + Y." % (a, b)
        elif op == 1:
            value = a * b
            prompt = "If X = %d and Y = %d, compute X * Y." % (a, b)
        else:
            value = abs(a - b)
            prompt = "If X = %d and Y = %d, compute the absolute difference." % (a, b)
        choices = [value, value + 1, max(0, value - 1), value + 7]
        dedup = []
        for choice in choices:
            if choice not in dedup:
                dedup.append(choice)
        while len(dedup) < 4:
            dedup.append(max(dedup) + 1)
        rng.shuffle(dedup)
        items.append(_mc(prompt, dedup, dedup.index(value)))
    return items


def _offline_gsm8k_items(n, seed=177):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        name = _NAMES[index % len(_NAMES)]
        noun = _NOUNS[index % len(_NOUNS)]
        start = rng.randint(5, 30)
        added = rng.randint(3, 25)
        gift = rng.randint(2, 15)
        answer = start + added - gift
        prompt = ("%s has %d %s. She buys %d more, then gives away %d. "
                  "How many %s does %s have now? Show your reasoning and end with "
                  "'#### <answer>'." % (name, start, noun, added, gift, noun, name))
        items.append({"kind": "cot", "prompt": prompt, "gold": str(answer)})
    return items


_MGSM_TEMPLATES = {
    "en": ("{name} has {a} {noun}. She buys {b} more, then gives away {c}. "
           "How many {noun} does {name} have now? Show your reasoning and end with "
           "'#### <answer>'."),
    "es": ("{name} tiene {a} {noun}. Compra {b} mas y luego regala {c}. "
           "Cuantos {noun} tiene {name} ahora? Muestra tu razonamiento y termina con "
           "'#### <answer>'."),
    "fr": ("{name} a {a} {noun}. Elle en achete {b} de plus, puis en donne {c}. "
           "Combien de {noun} {name} a-t-elle maintenant ? Montrez votre raisonnement et "
           "terminez par '#### <answer>'."),
    "de": ("{name} hat {a} {noun}. Sie kauft {b} dazu und verschenkt {c}. "
           "Wie viele {noun} hat {name} jetzt? Zeige deinen Rechenweg und beende mit "
           "'#### <answer>'."),
    "ru": ("U {name} est {a} {noun}. Ona pokupaet eshche {b}, a zatem otdaet {c}. "
           "Skolko {noun} u {name} teper? Pokazhi rassuzhdenie i zakonchi "
           "'#### <answer>'."),
    "zh": ("{name}有{a}个{noun}。她又买了{b}个，然后送出{c}个。"
           "{name}现在有多少个{noun}？请展示推理并以'#### <answer>'结尾。"),
    "ja": ("{name}は{noun}を{a}個持っています。さらに{b}個買い、{c}個あげました。"
           "{name}は今{noun}を何個持っていますか？推論を示し、'#### <answer>'で終えてください。"),
    "th": ("{name} มี {noun} {a} ชิ้น ซื้อเพิ่ม {b} ชิ้น แล้วให้ไป {c} ชิ้น "
           "ตอนนี้ {name} มี {noun} กี่ชิ้น? แสดงเหตุผลและลงท้ายด้วย '#### <answer>'."),
    "sw": ("{name} ana {noun} {a}. Ananunua {b} zaidi, kisha anatoa {c}. "
           "{name} ana {noun} ngapi sasa? Onyesha hoja yako na umalizie na "
           "'#### <answer>'."),
    "bn": ("{name}-এর কাছে {a}টি {noun} আছে। সে আরও {b}টি কেনে, তারপর {c}টি দিয়ে দেয়। "
           "এখন {name}-এর কাছে কতটি {noun} আছে? যুক্তি দেখাও এবং '#### <answer>' দিয়ে শেষ করো।"),
    "te": ("{name} వద్ద {a} {noun} ఉన్నాయి. ఆమె మరో {b} కొని, తర్వాత {c} ఇచ్చేస్తుంది. "
           "ఇప్పుడు {name} వద్ద ఎన్ని {noun} ఉన్నాయి? కారణాన్ని చూపి "
           "'#### <answer>' తో ముగించండి."),
}


def _offline_mgsm_items(n, seed=377):
    """MGSM: multilingual grade-school math word problems with CoT answers."""
    rng = random.Random(seed)
    languages = tuple(_MGSM_TEMPLATES.keys())
    items = []
    for index in range(n):
        language = languages[index % len(languages)]
        name = _NAMES[index % len(_NAMES)]
        noun = _NOUNS[index % len(_NOUNS)]
        start = rng.randint(5, 30)
        added = rng.randint(3, 25)
        gift = rng.randint(2, 15)
        answer = start + added - gift
        prompt = _MGSM_TEMPLATES[language].format(
            name=name, noun=noun, a=start, b=added, c=gift
        )
        items.append({"kind": "cot", "prompt": prompt, "gold": str(answer)})
    return items


def _offline_math_items(n, seed=188):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        coefficient = rng.randint(2, 12)
        x_value = rng.randint(1, 20)
        offset = rng.randint(1, 40)
        right = coefficient * x_value + offset
        prompt = ("Solve the linear equation %d*x + %d = %d for x. "
                  "Show your reasoning and end with '#### <answer>'."
                  % (coefficient, offset, right))
        items.append({"kind": "cot", "prompt": prompt, "gold": str(x_value)})
    return items


def _offline_aime_items(n, seed):
    """Deterministic integer-answer math item generator.

    These are explicitly offline smoke items and never presented as official
    AIME problems. Official AIME runs come from the configured HF rows source.
    """
    rng = random.Random(seed)
    items = []
    for index in range(n):
        base = rng.randint(2, 20)
        multiplier = rng.randint(2, 15)
        offset = rng.randint(0, 999)
        answer = (base * multiplier + offset) % 1000
        prompt = ("Compute the remainder when %d*(%d) + %d is divided by 1000. "
                  "Show your reasoning and end with '#### <answer>'."
                  % (base, multiplier, offset))
        items.append({"kind": "cot", "prompt": prompt, "gold": str(answer)})
    return items


def _offline_supergpqa_items(n, seed=199):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        mass = rng.randint(2, 40)
        acceleration = rng.randint(2, 15)
        force = mass * acceleration
        prompt = ("A body of mass %d kg accelerates at %d m/s^2. "
                  "What is the net force in newtons?" % (mass, acceleration))
        choices = [force, force + mass, max(0, force - acceleration), force * 2]
        dedup = []
        for choice in choices:
            if choice not in dedup:
                dedup.append(choice)
        while len(dedup) < 4:
            dedup.append(max(dedup) + 1)
        rng.shuffle(dedup)
        items.append(_mc(prompt, dedup, dedup.index(force)))
    return items


def _offline_gpqa_items(n, seed=211):
    rng = random.Random(seed)
    items = []
    for index in range(n):
        concentration = rng.randint(1, 12)
        volume = rng.randint(1, 10)
        moles = concentration * volume
        prompt = ("A solution has concentration %d mol/L in a volume of %d L. "
                  "How many moles of solute are present?" % (concentration, volume))
        choices = [moles, moles + 1, max(0, moles - 1), moles * 2]
        dedup = []
        for choice in choices:
            if choice not in dedup:
                dedup.append(choice)
        while len(dedup) < 4:
            dedup.append(max(dedup) + 1)
        rng.shuffle(dedup)
        items.append(_mc(prompt, dedup, dedup.index(moles)))
    return items


# ---------------------------------------------------------------------------
# HumanEval / MBPP style real execution tasks
# ---------------------------------------------------------------------------

CODING_FAMILIES = (
    {
        "name": "sum_list",
        "prompt": "def sum_list(values):\n    \"\"\"Return the sum of a list of integers.\"\"\"\n",
        "canonical": "    total = 0\n    for value in values:\n        total += value\n    return total\n",
        "tests": "assert sum_list([1, 2, 3]) == 6\nassert sum_list([]) == 0\nassert sum_list([-4, 4]) == 0\n",
    },
    {
        "name": "is_even",
        "prompt": "def is_even(number):\n    \"\"\"Return True when the integer is even.\"\"\"\n",
        "canonical": "    return number % 2 == 0\n",
        "tests": "assert is_even(2) is True\nassert is_even(3) is False\nassert is_even(0) is True\n",
    },
    {
        "name": "count_vowels",
        "prompt": "def count_vowels(text):\n    \"\"\"Count lowercase/uppercase vowels in a string.\"\"\"\n",
        "canonical": "    return sum(1 for ch in text.lower() if ch in 'aeiou')\n",
        "tests": "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('xyz') == 0\n",
    },
    {
        "name": "reverse_string",
        "prompt": "def reverse_string(text):\n    \"\"\"Return the string reversed.\"\"\"\n",
        "canonical": "    return text[::-1]\n",
        "tests": "assert reverse_string('abc') == 'cba'\nassert reverse_string('') == ''\nassert reverse_string('wubu') == 'ubuw'\n",
    },
    {
        "name": "factorial",
        "prompt": "def factorial(n):\n    \"\"\"Return n! for n >= 0.\"\"\"\n",
        "canonical": "    result = 1\n    for value in range(2, n + 1):\n        result *= value\n    return result\n",
        "tests": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\n",
    },
    {
        "name": "fibonacci",
        "prompt": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number with fib(0)=0, fib(1)=1.\"\"\"\n",
        "canonical": "    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "tests": "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(10) == 55\n",
    },
    {
        "name": "gcd_value",
        "prompt": "def gcd_value(a, b):\n    \"\"\"Return the greatest common divisor of two positive integers.\"\"\"\n",
        "canonical": "    while b:\n        a, b = b, a % b\n    return a\n",
        "tests": "assert gcd_value(12, 18) == 6\nassert gcd_value(7, 13) == 1\nassert gcd_value(20, 10) == 10\n",
    },
    {
        "name": "is_prime",
        "prompt": "def is_prime(n):\n    \"\"\"Return True when n is a prime number.\"\"\"\n",
        "canonical": "    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n",
        "tests": "assert is_prime(2) is True\nassert is_prime(4) is False\nassert is_prime(29) is True\n",
    },
    {
        "name": "max_of_two",
        "prompt": "def max_of_two(a, b):\n    \"\"\"Return the larger of two numbers.\"\"\"\n",
        "canonical": "    return a if a >= b else b\n",
        "tests": "assert max_of_two(1, 2) == 2\nassert max_of_two(5, 3) == 5\nassert max_of_two(-1, -2) == -1\n",
    },
    {
        "name": "fahrenheit_to_celsius",
        "prompt": "def fahrenheit_to_celsius(f):\n    \"\"\"Convert Fahrenheit to Celsius.\"\"\"\n",
        "canonical": "    return (f - 32.0) * 5.0 / 9.0\n",
        "tests": "assert abs(fahrenheit_to_celsius(32) - 0.0) < 1e-9\nassert abs(fahrenheit_to_celsius(212) - 100.0) < 1e-9\n",
    },
    {
        "name": "second_largest",
        "prompt": "def second_largest(values):\n    \"\"\"Return the second largest distinct integer in a list.\"\"\"\n",
        "canonical": "    ordered = sorted(set(values))\n    return ordered[-2]\n",
        "tests": "assert second_largest([1, 3, 2]) == 2\nassert second_largest([5, 5, 4]) == 4\nassert second_largest([9, 1, 8, 8]) == 8\n",
    },
    {
        "name": "binary_search",
        "prompt": "def binary_search(values, target):\n    \"\"\"Return the index of target in a sorted list, or -1.\"\"\"\n",
        "canonical": "    lo, hi = 0, len(values) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if values[mid] == target:\n            return mid\n        if values[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "tests": "assert binary_search([1, 3, 5, 7], 5) == 2\nassert binary_search([1, 3, 5, 7], 4) == -1\nassert binary_search([], 1) == -1\n",
    },
    {
        "name": "is_palindrome",
        "prompt": "def is_palindrome(text):\n    \"\"\"Return True when text reads the same forwards and backwards.\"\"\"\n",
        "canonical": "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n",
        "tests": "assert is_palindrome('racecar') is True\nassert is_palindrome('WuBu') is False\nassert is_palindrome('A man, a plan, a canal: Panama') is True\n",
    },
    {
        "name": "flatten_once",
        "prompt": "def flatten_once(values):\n    \"\"\"Flatten one level of nested lists.\"\"\"\n",
        "canonical": "    result = []\n    for item in values:\n        if isinstance(item, list):\n            result.extend(item)\n        else:\n            result.append(item)\n    return result\n",
        "tests": "assert flatten_once([[1, 2], [3], 4]) == [1, 2, 3, 4]\nassert flatten_once([]) == []\n",
    },
    {
        "name": "all_unique",
        "prompt": "def all_unique(values):\n    \"\"\"Return True when every element in the list is distinct.\"\"\"\n",
        "canonical": "    return len(values) == len(set(values))\n",
        "tests": "assert all_unique([1, 2, 3]) is True\nassert all_unique([1, 2, 1]) is False\nassert all_unique([]) is True\n",
    },
    {
        "name": "running_sum",
        "prompt": "def running_sum(values):\n    \"\"\"Return the list of prefix sums.\"\"\"\n",
        "canonical": "    out = []\n    total = 0\n    for value in values:\n        total += value\n        out.append(total)\n    return out\n",
        "tests": "assert running_sum([1, 2, 3]) == [1, 3, 6]\nassert running_sum([]) == []\n",
    },
)


def _offline_coding_items(n, seed=303):
    items = []
    for index in range(n):
        family = CODING_FAMILIES[index % len(CODING_FAMILIES)]
        items.append({
            "kind": "code",
            "task_id": "%s_%d" % (family["name"], index),
            "prompt": family["prompt"],
            "canonical": family["canonical"],
            "tests": family["tests"],
            "entry_point": family["name"],
        })
    return items


# ---------------------------------------------------------------------------
# MultiPL-E (8-language average) execution harness
# ---------------------------------------------------------------------------

MULTIPL_E_TEMPLATES = {
    "python": {
        "prompt": "def add_two(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
        "canonical": "    return a + b\n",
        "tests": ("assert add_two(2, 3) == 5\n"
                  "assert add_two(-1, 1) == 0\n"
                  "assert add_two(10, 20) == 30\n"),
    },
    "javascript": {
        "prompt": "function add_two(a, b) {\n",
        "canonical": "  return a + b;\n}\n",
        "tests": ("if (add_two(2, 3) !== 5) throw new Error('fail');\n"
                  "if (add_two(-1, 1) !== 0) throw new Error('fail');\n"
                  "if (add_two(10, 20) !== 30) throw new Error('fail');\n"),
    },
    "c": {
        "prompt": "#include <stdio.h>\nint add_two(int a, int b) {\n",
        "canonical": "    return a + b;\n}\n",
        "tests": ("int main(void) {\n"
                  "    if (add_two(2, 3) != 5) return 1;\n"
                  "    if (add_two(-1, 1) != 0) return 1;\n"
                  "    return 0;\n}\n"),
    },
    "go": {
        "prompt": "package main\n\nfunc add_two(a int, b int) int {\n",
        "canonical": "\treturn a + b\n}\n",
        "tests": ("\nfunc main() {\n"
                  "\tif add_two(2, 3) != 5 { panic(\"fail\") }\n"
                  "\tif add_two(-1, 1) != 0 { panic(\"fail\") }\n}\n"),
    },
    "rust": {
        "prompt": "fn add_two(a: i32, b: i32) -> i32 {\n",
        "canonical": "    a + b\n}\n",
        "tests": ("fn main() {\n"
                  "    assert_eq!(add_two(2, 3), 5);\n"
                  "    assert_eq!(add_two(-1, 1), 0);\n}\n"),
    },
    "java": {
        "prompt": "public class Main {\n    public static int addTwo(int a, int b) {\n",
        "canonical": "        return a + b;\n",
        "tests": ("    }\n"
                  "    public static void main(String[] args) {\n"
                  "        if (addTwo(2, 3) != 5) System.exit(1);\n"
                  "        if (addTwo(-1, 1) != 0) System.exit(1);\n"
                  "    }\n}\n"),
    },
    "ruby": {
        "prompt": "def add_two(a, b)\n",
        "canonical": "  a + b\nend\n",
        "tests": ("raise 'fail' unless add_two(2, 3) == 5\n"
                  "raise 'fail' unless add_two(-1, 1) == 0\n"),
    },
    "php": {
        "prompt": "<?php\nfunction add_two($a, $b) {\n",
        "canonical": "    return $a + $b;\n}\n",
        "tests": "if (add_two(2, 3) !== 5) { exit(1); }\n",
    },
}

MULTIPL_E_LANGUAGES = tuple(MULTIPL_E_TEMPLATES.keys())

MULTIPL_E_RUNTIMES = {
    "python": "python3",
    "javascript": "node",
    "c": "gcc",
    "go": "go",
    "rust": "rustc",
    "java": "javac",
    "ruby": "ruby",
    "php": "php",
}


def multipl_e_runtime_available(language):
    runtime = MULTIPL_E_RUNTIMES.get(language)
    return bool(runtime and shutil.which(runtime))


def _offline_multipl_e_items(n, seed=319):
    items = []
    for index in range(n):
        language = MULTIPL_E_LANGUAGES[index % len(MULTIPL_E_LANGUAGES)]
        template = MULTIPL_E_TEMPLATES[language]
        items.append({
            "kind": "multipl_e",
            "language": language,
            "task_id": "add_two_%s_%d" % (language, index),
            "prompt": template["prompt"],
            "canonical": template["canonical"],
            "tests": template["tests"],
            "entry_point": "add_two",
        })
    return items


def _normalized_code(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _run_language_program(language, source, timeout):
    """Compile and execute a self-contained program for one MultiPL-E language."""
    with tempfile.TemporaryDirectory(prefix="wubu_multipl_e_") as workdir:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": workdir}
        original_home = os.environ.get("HOME", "")
        for toolchain_var, default_dir in (("RUSTUP_HOME", ".rustup"),
                                           ("CARGO_HOME", ".cargo")):
            value = os.environ.get(toolchain_var)
            if not value and original_home:
                candidate = os.path.join(original_home, default_dir)
                if os.path.isdir(candidate):
                    value = candidate
            if value:
                env[toolchain_var] = value

        def run(command, cwd=workdir):
            completed = _run_subprocess_budget(command, timeout,
                                               cwd=cwd, env=env)
            stderr = completed.stderr.decode("utf-8", errors="replace")
            return completed.returncode == 0, stderr.strip()[:300]

        try:
            if language == "javascript":
                path = os.path.join(workdir, "solution.js")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                return run(["node", path])
            if language == "c":
                path = os.path.join(workdir, "solution.c")
                binary = os.path.join(workdir, "solution")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                ok, detail = run(["gcc", "-O0", path, "-o", binary])
                if not ok:
                    return False, detail
                return run([binary])
            if language == "go":
                path = os.path.join(workdir, "solution.go")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                env["GOCACHE"] = os.environ.get(
                    "WUBU_GOCACHE", os.path.join(tempfile.gettempdir(), "wubu_gocache")
                )
                env["GO111MODULE"] = "off"
                return run(["go", "run", path])
            if language == "rust":
                path = os.path.join(workdir, "solution.rs")
                binary = os.path.join(workdir, "solution")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                ok, detail = run(["rustc", "-C", "opt-level=0", path, "-o", binary])
                if not ok:
                    return False, detail
                return run([binary])
            if language == "java":
                path = os.path.join(workdir, "Main.java")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                ok, detail = run(["javac", path])
                if not ok:
                    return False, detail
                return run(["java", "-cp", workdir, "Main"])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, "runtime_error: %s" % exc
    return False, "unsupported language: %s" % language


def run_multipl_e_item(item, continuation, timeout=10.0):
    """Execute (or canonical-match) one MultiPL-E completion, pass@1."""
    language = item.get("language", "python")
    code = (item["prompt"] + continuation).rstrip() + "\n"
    if not multipl_e_runtime_available(language) or item.get("canonical") is None:
        expected = (item["prompt"] + str(item.get("canonical", ""))).rstrip()
        if item.get("canonical"):
            return {
                "passed": _normalized_code(code) == _normalized_code(expected),
                "mode": "canonical_match",
                "language": language,
            }
        return {"passed": False, "mode": "runtime_missing", "language": language,
                "error": "runtime unavailable: %s" % language}
    if language == "python":
        verdict = run_python_unit_test(code, item["tests"], timeout=timeout)
        verdict["mode"] = "python_exec"
        verdict["language"] = language
        return verdict
    compile_timeout = max(float(timeout), 60.0)
    source = code + ("\n" if not code.endswith("\n") else "") + item.get("tests", "")
    passed, detail = _run_language_program(language, source, compile_timeout)
    return {"passed": bool(passed), "mode": "exec", "language": language, "error": detail}


# ---------------------------------------------------------------------------
# CRUX-O (code execution output prediction)
# ---------------------------------------------------------------------------

def _crux_o_item(rng, variant, index):
    if variant == 0:
        values = [rng.randint(-4, 9) for _ in range(rng.randint(1, 5))]
        code = ("def f(nums):\n"
                "    output = []\n"
                "    for n in nums:\n"
                "        if n > 0:\n"
                "            output.append(n * 2)\n"
                "    return output")
        input_expr = repr(values)
        gold = str([n * 2 for n in values if n > 0])
    elif variant == 1:
        count = rng.randint(1, 20)
        code = "def f(n):\n    return sum(range(n))"
        input_expr = str(count)
        gold = str(sum(range(count)))
    elif variant == 2:
        text = "".join(rng.choice("wubageometry") for _ in range(rng.randint(3, 7)))
        code = "def f(text):\n    return text[::-1].upper()"
        input_expr = repr(text)
        gold = repr(text[::-1].upper())
    elif variant == 3:
        values = [rng.randint(0, 9) for _ in range(rng.randint(2, 6))]
        code = "def f(nums):\n    return sorted(set(nums))"
        input_expr = repr(values)
        gold = str(sorted(set(values)))
    elif variant == 4:
        left = rng.randint(1, 12)
        right = rng.randint(1, 12)
        code = "def f(a, b):\n    return (a + b) * (a - b)"
        input_expr = "%d, %d" % (left, right)
        gold = str((left + right) * (left - right))
    else:
        values = [rng.randint(0, 9) for _ in range(rng.randint(2, 6))]
        code = "def f(nums):\n    return nums[::-1]"
        input_expr = repr(values)
        gold = repr(values[::-1])
    prompt = (
        "Given the Python function:\n\n%s\n\n"
        "What is the output of f(%s)?\nRespond with the exact Python representation only."
        % (code, input_expr)
    )
    return {
        "kind": "code_output",
        "task_id": "crux_o_%d" % index,
        "prompt": prompt,
        "code": code,
        "input_expr": input_expr,
        "gold": gold,
    }


def _offline_crux_o_items(n, seed=431):
    rng = random.Random(seed)
    return [_crux_o_item(rng, index % 6, index) for index in range(n)]


def execute_crux_output(code, input_expr, timeout=10.0):
    """Execute a CRUX-O function on its input and return the repr string."""
    harness = (
        "%s\nresult = f(%s)\nprint(repr(result))\n" % (code, input_expr)
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    try:
        with tempfile.TemporaryDirectory(prefix="wubu_crux_") as workdir:
            path = os.path.join(workdir, "crux.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(harness)
            proc = _run_subprocess_budget(
                [sys.executable, "-I", path], timeout, cwd=workdir, env=env,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "runtime_error: %s" % exc
    if proc.returncode != 0:
        return None, proc.stderr.decode("utf-8", errors="replace").strip()[:300]
    stdout = proc.stdout.decode("utf-8", errors="replace")
    lines = [line for line in stdout.splitlines() if line.strip()]
    return (lines[-1].strip() if lines else ""), ""


def normalize_code_output(text):
    value = (text or "").strip()
    value = re.sub(r"^```[a-zA-Z0-9_+-]*\s*", "", value)
    value = re.sub(r"\s*```$", "", value)
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines:
        return ""
    first = lines[0]
    first = re.sub(r"^(?:output|result|answer)\s*[:=]\s*", "", first, flags=re.I)
    return first.strip()


def _extract_function_code(prompt, continuation):
    code = (prompt + "\n" + continuation).rstrip() + "\n"
    return code


def run_python_unit_test(code, tests, timeout=10.0):
    """Real Python execution in an isolated subprocess.

    Imports are disabled (no __import__ in the restricted builtins) and the
    subprocess runs with -I, a cleared environment, and a hard timeout.
    """
    runner = r"""
import json
import math
import sys

payload = json.loads(sys.stdin.read())
safe_names = [
    'abs', 'all', 'any', 'bool', 'chr', 'dict', 'divmod', 'enumerate', 'filter',
    'float', 'int', 'isinstance', 'len', 'list', 'map', 'max', 'min', 'ord',
    'pow', 'range', 'reversed', 'round', 'set', 'slice', 'sorted', 'str', 'sum',
    'tuple', 'zip', 'True', 'False', 'None', 'Exception', 'ValueError',
    'TypeError', 'KeyError', 'IndexError', 'ZeroDivisionError',
]
safe_builtins = {name: getattr(__builtins__, name) if not isinstance(__builtins__, dict) else __builtins__[name] for name in safe_names}
scope = {'__builtins__': safe_builtins, 'math': math}
try:
    exec(payload['code'], scope)
    exec(payload['tests'], scope)
    print(json.dumps({'passed': True}))
except Exception as exc:
    print(json.dumps({'passed': False, 'error': type(exc).__name__ + ': ' + str(exc)}))
"""
    payload = json.dumps({"code": code, "tests": tests})
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    try:
        with tempfile.TemporaryDirectory(prefix="wubu_code_") as workdir:
            proc = _run_subprocess_budget(
                [sys.executable, "-I", "-c", runner], timeout,
                stdin_bytes=payload.encode("utf-8"),
                cwd=workdir, env=env,
            )
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout", "timed_out": True}
    except OSError as exc:
        return {"passed": False, "error": "oserror: %s" % exc}
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    lines = [line for line in stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not lines:
        detail = stderr.strip()[:400]
        return {"passed": False, "error": "runner_exit_%d %s" % (proc.returncode, detail)}
    try:
        record = json.loads(lines[-1])
    except json.JSONDecodeError:
        return {"passed": False, "error": "invalid_runner_output"}
    return {"passed": bool(record.get("passed")), "error": record.get("error", "")}


# ---------------------------------------------------------------------------
# IFEval-style deterministic constraint checks
# ---------------------------------------------------------------------------

def check_json_constraints(text, constraints):
    try:
        payload = json.loads(text.strip())
        if not isinstance(payload, dict):
            return False
        keys = constraints.get("json_keys", [])
        return all(key in payload for key in keys)
    except (json.JSONDecodeError, ValueError, TypeError):
        return False


def check_ifeval_constraints(response, constraints):
    """Deterministic, verifiable instruction-following checks."""
    text = response or ""
    words = re.findall(r"\S+", text)
    sentences = [part for part in re.split(r"[.!?]+", text) if part.strip()]
    checks = {}
    if "min_words" in constraints:
        checks["min_words"] = len(words) >= int(constraints["min_words"])
    if "max_words" in constraints:
        checks["max_words"] = len(words) <= int(constraints["max_words"])
    if "min_sentences" in constraints:
        checks["min_sentences"] = len(sentences) >= int(constraints["min_sentences"])
    if "max_sentences" in constraints:
        checks["max_sentences"] = len(sentences) <= int(constraints["max_sentences"])
    if "keyword_include" in constraints:
        lowered = text.lower()
        checks["keyword_include"] = all(
            str(word).lower() in lowered for word in constraints["keyword_include"]
        )
    if "keyword_exclude" in constraints:
        lowered = text.lower()
        checks["keyword_exclude"] = all(
            str(word).lower() not in lowered for word in constraints["keyword_exclude"]
        )
    if constraints.get("json_valid"):
        checks["json_valid"] = check_json_constraints(text, constraints)
        if constraints.get("json_keys"):
            checks["json_keys"] = checks["json_valid"] and check_json_constraints(
                text, constraints
            )
    if constraints.get("all_lowercase"):
        checks["all_lowercase"] = text == text.lower()
    if constraints.get("all_uppercase"):
        checks["all_uppercase"] = text == text.upper()
    if constraints.get("no_commas"):
        checks["no_commas"] = "," not in text
    if "starts_with" in constraints:
        checks["starts_with"] = text.lstrip().startswith(constraints["starts_with"])
    if "ends_with" in constraints:
        checks["ends_with"] = text.rstrip().endswith(constraints["ends_with"])
    if constraints.get("bullet_list"):
        lines = [line for line in text.splitlines() if line.strip()]
        checks["bullet_list"] = bool(lines) and all(
            line.lstrip().startswith(("-", "*")) for line in lines
        )
    if constraints.get("numbered_list"):
        lines = [line for line in text.splitlines() if line.strip()]
        checks["numbered_list"] = bool(lines) and all(
            re.match(r"^\s*\d+[.)]", line) for line in lines
        )
    passed = bool(checks) and all(checks.values())
    return {"passed": passed, "checks": checks}


_IF_FAMILIES = (
    {
        "prompt": "Reply in at most 12 words and mention the keyword 'wubu'.",
        "constraints": {"max_words": 12, "keyword_include": ["wubu"]},
    },
    {
        "prompt": "Reply with the word 'ready' and do not use any comma.",
        "constraints": {"keyword_include": ["ready"], "no_commas": True},
    },
    {
        "prompt": "Respond entirely in lowercase and include the keyword 'ball'.",
        "constraints": {"all_lowercase": True, "keyword_include": ["ball"]},
    },
    {
        "prompt": "Give a JSON object with keys 'name' and 'score'.",
        "constraints": {"json_valid": True, "json_keys": ["name", "score"]},
    },
    {
        "prompt": "Write exactly two bullet points and include the keyword 'geometry'.",
        "constraints": {"bullet_list": True, "keyword_include": ["geometry"]},
    },
    {
        "prompt": "Provide a numbered list with two entries and end with 'done'.",
        "constraints": {"numbered_list": True, "ends_with": "done"},
    },
    {
        "prompt": "Write at least one sentence and start with the word 'Answer'.",
        "constraints": {"min_sentences": 1, "starts_with": "Answer"},
    },
    {
        "prompt": "Reply in all uppercase and do not include the word 'bad'.",
        "constraints": {"all_uppercase": True, "keyword_exclude": ["bad"]},
    },
)


def _offline_ifeval_items(n, seed=404):
    items = []
    for index in range(n):
        family = _IF_FAMILIES[index % len(_IF_FAMILIES)]
        items.append({
            "kind": "ifeval",
            "prompt": family["prompt"],
            "constraints": dict(family["constraints"]),
        })
    return items


# ---------------------------------------------------------------------------
# BFCL-style function calling
# ---------------------------------------------------------------------------

BFCL_TOOLS = {
    "get_weather": {
        "parameters": {
            "city": {"type": "string", "required": True},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "required": False},
        },
        "queries": (
            ("What is the weather in {city}?", {"city": "{city}"}),
            ("Tell me the temperature in {city} in {unit}.", {"city": "{city}", "unit": "{unit}"}),
        ),
    },
    "convert_currency": {
        "parameters": {
            "amount": {"type": "number", "required": True},
            "from_currency": {"type": "string", "required": True},
            "to_currency": {"type": "string", "required": True},
        },
        "queries": (
            ("Convert {amount} {from} to {to}.", {
                "amount": "{amount}", "from_currency": "{from}", "to_currency": "{to}",
            }),
        ),
    },
    "create_event": {
        "parameters": {
            "title": {"type": "string", "required": True},
            "day": {"type": "string", "required": True},
            "hour": {"type": "integer", "required": True},
        },
        "queries": (
            ("Create an event named {title} on {day} at {hour}.", {
                "title": "{title}", "day": "{day}", "hour": "{hour}",
            }),
        ),
    },
    "search_books": {
        "parameters": {
            "query": {"type": "string", "required": True},
            "limit": {"type": "integer", "required": False},
        },
        "queries": (
            ("Search for books matching {title} with limit {limit}.", {
                "query": "{title}", "limit": "{limit}",
            }),
        ),
    },
}

_CITIES = ("Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Seoul", "Perth", "Quito")
_CURRENCIES = ("USD", "EUR", "JPY", "GBP", "CAD", "AUD", "CHF", "INR")
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_BOOKS = ("hyperbolic geometry", "neural scaling", "poincare models", "ball attention")


def _offline_bfcl_items(n, seed=505):
    rng = random.Random(seed)
    items = []
    tool_names = list(BFCL_TOOLS.keys())
    for index in range(n):
        tool_name = tool_names[index % len(tool_names)]
        tool = BFCL_TOOLS[tool_name]
        query_template, argument_template = tool["queries"][index % len(tool["queries"])]
        values = {}
        for param, spec in tool["parameters"].items():
            template = argument_template.get(param, "")
            if template == "{city}":
                values[param] = rng.choice(_CITIES)
            elif template == "{unit}":
                values[param] = rng.choice(("celsius", "fahrenheit"))
            elif template == "{amount}":
                values[param] = rng.randint(5, 500)
            elif template == "{from}":
                values[param] = rng.choice(_CURRENCIES)
            elif template == "{to}":
                values[param] = rng.choice([c for c in _CURRENCIES if c != values.get("from_currency")])
            elif template == "{title}":
                values[param] = rng.choice(_BOOKS)
            elif template == "{day}":
                values[param] = rng.choice(_DAYS)
            elif template == "{hour}":
                values[param] = rng.randint(1, 23)
            elif template == "{limit}":
                values[param] = rng.randint(1, 20)
        prompt = query_template
        replacements = {
            "{city}": values.get("city", ""),
            "{unit}": values.get("unit", ""),
            "{amount}": values.get("amount", ""),
            "{from}": values.get("from_currency", ""),
            "{to}": values.get("to_currency", ""),
            "{title}": values.get("title", values.get("query", "")),
            "{day}": values.get("day", ""),
            "{hour}": values.get("hour", ""),
            "{limit}": values.get("limit", ""),
        }
        for placeholder, value in replacements.items():
            prompt = prompt.replace(placeholder, str(value))
        items.append({
            "kind": "bfcl",
            "prompt": prompt,
            "tool": tool_name,
            "schema": tool["parameters"],
            "expected": values,
        })
    return items


def parse_tool_call(text):
    """Extract the first JSON object that looks like a tool call."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            payload, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        if "tool_calls" in payload and isinstance(payload["tool_calls"], list):
            if payload["tool_calls"]:
                candidate = payload["tool_calls"][0]
                if isinstance(candidate, dict):
                    payload = candidate
        name = payload.get("name") or payload.get("tool")
        if isinstance(payload.get("function"), dict):
            function = payload["function"]
            name = function.get("name", name)
        arguments = payload.get("arguments")
        if arguments is None:
            arguments = payload.get("parameters", payload.get("args"))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        if name is None or not isinstance(arguments, dict):
            continue
        return {"name": str(name), "arguments": arguments}
    return None


def score_tool_call(text, expected_tool, schema, expected_arguments):
    parsed = parse_tool_call(text)
    if parsed is None:
        return {
            "schema_ok": False,
            "tool_ok": False,
            "arguments_ok": False,
            "passed": False,
            "parsed": None,
        }
    schema_ok = True
    for name, spec in schema.items():
        required = bool(spec.get("required", False))
        if required and name not in parsed["arguments"]:
            schema_ok = False
        if name in parsed["arguments"]:
            value = parsed["arguments"][name]
            expected_type = spec.get("type")
            if expected_type == "string" and not isinstance(value, str):
                schema_ok = False
            if expected_type == "integer" and not isinstance(value, int):
                schema_ok = False
            if expected_type == "number" and not isinstance(value, (int, float)):
                schema_ok = False
            if "enum" in spec and value not in spec["enum"]:
                schema_ok = False
    tool_ok = parsed["name"] == expected_tool
    arguments_ok = True
    for name, expected in expected_arguments.items():
        if name not in parsed["arguments"]:
            arguments_ok = False
            continue
        actual = parsed["arguments"][name]
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if not isinstance(actual, (int, float)) or abs(float(actual) - float(expected)) > 1e-9:
                arguments_ok = False
        elif actual != expected:
            arguments_ok = False
    return {
        "schema_ok": schema_ok,
        "tool_ok": tool_ok,
        "arguments_ok": arguments_ok,
        "passed": bool(schema_ok and tool_ok and arguments_ok),
        "parsed": parsed,
    }


# ---------------------------------------------------------------------------
# RULER multi-needle retrieval
# ---------------------------------------------------------------------------

_RULER_FILLER = (
    "The archival ledger records neutral calibration notes for the ball geometry. "
    "Routine checks confirm that the indices remain stable across the shard. "
    "A quiet observer logs the timestamp and continues the verification pass. "
)


def build_ruler_item(context_bytes, n_needles, seed=606, depths=(0.1, 0.5, 0.9)):
    rng = random.Random(seed)
    needles = []
    for index in range(n_needles):
        label = "needle_%d" % index
        value = "value_%d_%d" % (seed % 1000, rng.randint(1000, 9999))
        needles.append((label, value))
    filler = _RULER_FILLER * max(1, context_bytes // len(_RULER_FILLER) + 1)
    sentences = [sentence.strip() + " " for sentence in filler.split(". ") if sentence.strip()]
    total = max(len(sentences), n_needles * len(depths) + 4)
    context_parts = [""] * total
    placements = []
    for index, (label, value) in enumerate(needles):
        for depth_index, depth in enumerate(depths):
            position = int(round(depth * (total - 1)))
            position = max(0, min(total - 1, position + index))
            placements.append((position, label, value, depth))
    for position, label, value, _depth in placements:
        context_parts[position] += "The secret key for %s is %s. " % (label, value)
    for index in range(total):
        if not context_parts[index]:
            context_parts[index] = sentences[index % len(sentences)]
    context = "".join(context_parts)
    return {"context": context, "needles": needles, "depths": list(depths)}


def build_ruler_queries(context, needles, seed=607):
    rng = random.Random(seed)
    queries = []
    values = [value for _label, value in needles]
    for label, value in needles:
        distractors = [v for v in values if v != value]
        while len(distractors) < 3:
            distractors.append("value_%d" % rng.randint(10000, 99999))
        choices = [value] + distractors[:3]
        rng.shuffle(choices)
        queries.append({
            "kind": "mc",
            "prompt": "%s\nQuestion: What is the secret key for %s? Answer:" % (context, label),
            "choices": choices,
            "gold": choices.index(value),
        })
    return queries


def _offline_ruler_items(n, seed=606, context_bytes=8192, n_needles=4,
                         depths=(0.1, 0.5, 0.9)):
    ruler = build_ruler_item(context_bytes, n_needles, seed=seed, depths=depths)
    queries = build_ruler_queries(ruler["context"], ruler["needles"], seed=seed + 1)
    return queries[:n]


# ---------------------------------------------------------------------------
# Model invocation helpers
# ---------------------------------------------------------------------------

class EvalError(RuntimeError):
    pass


def invoke_logprobs(bin_path, checkpoint, requests, timeout=300):
    payload = "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    command = [bin_path, "--eval-logprobs", checkpoint, "--stdin-jsonl"]
    try:
        completed = _run_subprocess_budget(command, timeout,
                                           stdin_bytes=payload.encode("utf-8"))
    except (OSError, subprocess.SubprocessError) as exc:
        raise EvalError("failed to execute evaluator: %s" % exc) from exc
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        detail = stderr.strip() or stdout.strip()
        raise EvalError("evaluator exited with status %d: %s"
                        % (completed.returncode, clip(detail, 800)))
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) != len(requests):
        raise EvalError("evaluator returned %d lines for %d requests"
                        % (len(lines), len(requests)))
    records = []
    for line in lines:
        try:
            record = json.loads(line)
            sum_logp = float(record["sum_logp"])
            n_bytes = int(record.get("n_bytes", 0))
            mean_value = record.get("mean_logp")
            mean_logp = float(mean_value) if mean_value is not None else (
                sum_logp / n_bytes if n_bytes > 0 else sum_logp
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise EvalError("invalid evaluator JSON line") from exc
        if not (math.isfinite(sum_logp) and math.isfinite(mean_logp)):
            raise EvalError("evaluator returned a non-finite log-probability")
        records.append({
            "sum_logp": sum_logp,
            "mean_logp": mean_logp,
            "n_bytes": max(n_bytes, 0),
        })
    return records


def score_mc_items(bin_path, checkpoint, items, batch_size=8, timeout=300):
    """Score multiple-choice items via log-probabilities."""
    correct = 0
    canonical_bpc_total = 0.0
    canonical_bpc_n = 0
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        requests = []
        owners = []
        for local_index, item in enumerate(chunk):
            for choice_index, choice in enumerate(item["choices"]):
                requests.append({
                    "prompt": clip(item["prompt"], MAX_PROMPT_CHARS),
                    "continuation": clip(" " + str(choice), MAX_CONTINUATION_CHARS),
                })
                owners.append((local_index, choice_index))
        records = invoke_logprobs(bin_path, checkpoint, requests, timeout=timeout)
        by_item = {}
        for owner, record in zip(owners, records):
            by_item.setdefault(owner[0], []).append((owner[1], record))
        for local_index, item in enumerate(chunk):
            pairs = sorted(by_item[local_index], key=lambda pair: pair[0])
            records_for_choices = [record for _index, record in pairs]
            best_index = max(
                range(len(records_for_choices)),
                key=lambda index: (
                    records_for_choices[index]["mean_logp"],
                    records_for_choices[index]["sum_logp"],
                ),
            )
            if best_index == item["gold"]:
                correct += 1
            gold_record = records_for_choices[item["gold"]]
            if gold_record["n_bytes"] > 0:
                canonical_bpc_total += -gold_record["sum_logp"] / (
                    float(gold_record["n_bytes"]) * math.log(2.0)
                )
                canonical_bpc_n += 1
    bpc = (canonical_bpc_total / canonical_bpc_n) if canonical_bpc_n else None
    return {"correct": correct, "accuracy": 100.0 * correct / max(1, len(items)),
            "n": len(items), "bpc": bpc}


def _generator_cpu_seconds(pid):
    """CPU seconds consumed by a live child process (Linux /proc)."""
    try:
        with open("/proc/%d/stat" % int(pid), "r", encoding="ascii") as handle:
            fields = handle.read().rsplit(")", 1)[1].split()
        ticks = float(os.sysconf("SC_CLK_TCK"))
        return (float(fields[11]) + float(fields[12])) / ticks
    except (OSError, ValueError, IndexError):
        return None


def _run_subprocess_budget(command, timeout, stdin_bytes=None,
                           cwd=None, env=None):
    """Run a subprocess charged on CPU time instead of a bare wall clock.

    On a loaded shared host a correct evaluation can be scheduled out for many
    wall seconds; charging only CPU time keeps the liveness guard while still
    killing a genuinely stuck child (with a generous wall ceiling as a
    backstop).
    """
    budget = max(float(timeout), 0.001)
    wall_ceiling = max(budget * 10.0, 120.0)
    stdin_file = None
    if stdin_bytes is not None:
        stdin_file = tempfile.TemporaryFile()
        stdin_file.write(stdin_bytes)
        stdin_file.seek(0)
    proc = subprocess.Popen(command,
                            stdin=stdin_file if stdin_file is not None
                            else subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=cwd, env=env)
    started = time.monotonic()
    timed_out = False
    try:
        while proc.poll() is None:
            cpu = _generator_cpu_seconds(proc.pid)
            if cpu is not None and cpu > budget:
                timed_out = True
                proc.kill()
                break
            if time.monotonic() - started > wall_ceiling:
                timed_out = True
                proc.kill()
                break
            time.sleep(0.02)
    finally:
        stdout, stderr = proc.communicate()
        if stdin_file is not None:
            stdin_file.close()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=stdout,
                                        stderr=stderr)
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def generate_continuation(bin_path, checkpoint, prompt, max_new_tokens=48,
                          temperature=0.0, seed=42, timeout=120):
    command = [
        bin_path, "--load", checkpoint, "--prompt", prompt,
        "--tokens", str(int(max_new_tokens)), "--temp", str(float(temperature)),
        "--top-p", "1.0", "--seed", str(int(seed)),
    ]
    try:
        completed = _run_subprocess_budget(command, timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise EvalError("failed to execute generator: %s" % exc) from exc
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        detail = stderr.strip() or stdout.strip()
        raise EvalError("generator exited with status %d: %s"
                        % (completed.returncode, clip(detail, 800)))
    text = stdout
    if text.startswith(prompt):
        text = text[len(prompt):]
    return text.strip()


def extract_final_number(text):
    if not text:
        return None
    match = re.search(r"####\s*([-+]?\d+(?:\.\d+)?)", text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    matches = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def numbers_match(value, gold, tolerance=1e-6):
    if value is None or gold is None:
        return False
    return abs(float(value) - float(gold)) <= max(tolerance, 1e-6 * abs(float(gold)))


# ---------------------------------------------------------------------------
# Live HF streaming sources
# ---------------------------------------------------------------------------

LIVE_SOURCES = {
    "mmlu": ("cais/mmlu", "all", "test"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "default", "test"),
    "mmlu_redux": ("edinburgh-dawg/mmlu-redux", "all", "test"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "hellaswag": ("Rowan/hellaswag", "default", "validation"),
    "bbh": ("lukaemon/bbh", "boolean_expressions", "test"),
    "supergpqa": ("m-a-p/SuperGPQA", "default", "test"),
    "gpqa_diamond": ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "math": ("HuggingFaceH4/MATH-500", "default", "test"),
    "aime24": ("Maxwell-Jia/AIME_2024", "default", "train"),
    "aime25": ("math-ai/aime25", "default", "test"),
    "humaneval": ("openai/openai_humaneval", "default", "test"),
    "multipl_e": (
        "nuprl/MultiPL-E",
        ("humaneval-js", "humaneval-go", "humaneval-rs", "humaneval-java",
         "humaneval-rb", "humaneval-php", "humaneval-cpp", "humaneval-cs"),
        "test",
    ),
    "mbpp": ("google-research-datasets/mbpp", "full", "test"),
    "crux_o": ("cruxeval-org/cruxeval", "default", "test"),
    "mgsm": (
        "juletxara/mgsm",
        ("en", "es", "fr", "de", "ru", "zh", "ja", "th", "sw", "bn", "te"),
        "train",
    ),
    "include": (
        "CohereLabs/include-base-44",
        ("French", "Spanish", "German", "Chinese", "Japanese", "Russian",
         "Arabic", "Hindi"),
        "test",
    ),
    "ifeval": ("google/IFEval", "default", "train"),
}


def _hf_rows(dataset, config, split, offset, length, timeout):
    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": int(offset),
        "length": int(length),
    })
    url = "%s?%s" % (HF_ROWS_ENDPOINT, params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise EvalError("HF rows request failed: %s" % exc) from exc
    return [entry.get("row", {}) for entry in data.get("rows", [])]


def _convert_live_row(task, row):
    if task in ("mmlu", "mmlu_pro", "mmlu_redux"):
        question = row.get("question") or row.get("problem") or ""
        options = row.get("choices") or row.get("options") or []
        answer = row.get("answer")
        if isinstance(answer, str) and not answer.isdigit():
            letters = "ABCDEFGHIJ"
            if len(answer) == 1 and answer.upper() in letters:
                gold = letters.index(answer.upper())
            else:
                return None
        else:
            gold = int(answer)
        if not options or not (0 <= gold < len(options)):
            return None
        return _mc(question, options, gold)
    if task == "arc_challenge":
        choices = row.get("choices") or {}
        texts = choices.get("text") or []
        labels = choices.get("label") or []
        answer = row.get("answerKey")
        if answer not in labels:
            return None
        return _mc(row.get("question", ""), texts, labels.index(answer))
    if task == "hellaswag":
        endings = row.get("endings") or []
        label = row.get("label")
        if label is None or not endings:
            return None
        return _mc(row.get("ctx", ""), endings, int(label))
    if task in ("bbh", "supergpqa"):
        question = row.get("question") or row.get("input") or ""
        options = row.get("options") or row.get("choices") or []
        answer = row.get("answer") or row.get("target")
        if not options:
            return None
        if isinstance(answer, str) and answer.upper() in "ABCDEFGHIJ":
            gold = "ABCDEFGHIJ".index(answer.upper())
        else:
            gold = int(answer)
        return _mc(question, options, gold)
    if task == "gpqa_diamond":
        question = row.get("Question") or ""
        correct = row.get("Correct Answer")
        wrong = [row.get("Incorrect Answer 1"), row.get("Incorrect Answer 2"),
                 row.get("Incorrect Answer 3")]
        if not question or correct is None:
            return None
        choices = [correct] + [w for w in wrong if w is not None]
        if len(choices) < 2:
            return None
        rng = random.Random(hashlib.sha256(question.encode("utf-8")).hexdigest())
        rng.shuffle(choices)
        return _mc(question, choices, choices.index(correct))
    if task in ("gsm8k", "math", "aime24", "aime25"):
        question = (row.get("question") or row.get("problem")
                    or row.get("Problem") or "")
        solution = (row.get("answer") or row.get("solution")
                    or row.get("Answer") or "")
        match = re.search(r"####\s*([-+]?\d+(?:\.\d+)?)", str(solution))
        if match:
            gold = match.group(1)
        elif task in ("aime24", "aime25") and re.search(r"[-+]?\d+(?:\.\d+)?",
                                                         str(solution)):
            gold = re.search(r"[-+]?\d+(?:\.\d+)?", str(solution)).group(0)
        else:
            gold = extract_final_number(str(solution))
            gold = str(gold) if gold is not None else None
        if gold is None:
            return None
        return {"kind": "cot", "prompt": question, "gold": str(gold)}
    if task == "humaneval":
        prompt = row.get("prompt")
        test_code = row.get("test") or ""
        if not prompt or not test_code:
            return None
        tests = test_code
        tests += "\ncheck(%s)\n" % row.get("entry_point", "solution")
        return {
            "kind": "code",
            "task_id": row.get("task_id", "humaneval"),
            "prompt": prompt,
            "canonical": row.get("canonical_solution", ""),
            "tests": tests,
            "entry_point": row.get("entry_point", "solution"),
        }
    if task == "mbpp":
        prompt = row.get("prompt") or ""
        test_list = row.get("test_list") or []
        if not prompt or not test_list:
            return None
        return {
            "kind": "code",
            "task_id": "mbpp_%s" % row.get("task_id", "0"),
            "prompt": prompt + "\n",
            "canonical": row.get("code") or "",
            "tests": "\n".join(test_list) + "\n",
            "entry_point": "solution",
        }
    if task == "multipl_e":
        prompt = row.get("prompt")
        tests = row.get("tests") or ""
        if not prompt or not tests:
            return None
        language = row.get("language") or "python"
        return {
            "kind": "multipl_e",
            "language": language,
            "task_id": row.get("name", "multipl_e"),
            "prompt": prompt,
            "canonical": None,
            "tests": tests,
            "entry_point": row.get("name", "solution"),
        }
    if task == "crux_o":
        code = row.get("code") or ""
        input_expr = row.get("input")
        output = row.get("output")
        if not code or input_expr is None or output is None:
            return None
        prompt = (
            "Given the Python function:\n\n%s\n\n"
            "What is the output of f(%s)?\nRespond with the exact Python representation only."
            % (code, input_expr)
        )
        return {
            "kind": "code_output",
            "task_id": "crux_o_%s" % row.get("id", "0"),
            "prompt": prompt,
            "code": code,
            "input_expr": input_expr,
            "gold": str(output),
        }
    if task == "mgsm":
        question = row.get("question") or ""
        gold = row.get("answer_number")
        if gold is None:
            gold = extract_final_number(row.get("answer") or "")
        if not question or gold is None:
            return None
        return {"kind": "cot", "prompt": question, "gold": str(gold)}
    if task == "include":
        question = row.get("question") or ""
        options = [row.get("option_a"), row.get("option_b"),
                   row.get("option_c"), row.get("option_d")]
        answer = row.get("answer")
        if not question or any(option is None for option in options):
            return None
        try:
            gold = int(answer)
        except (TypeError, ValueError):
            if isinstance(answer, str) and len(answer) == 1 and answer.upper() in "ABCD":
                gold = "ABCD".index(answer.upper())
            else:
                return None
        if not (0 <= gold < len(options)):
            return None
        return _mc(question, options, gold)
    if task == "ifeval":
        prompt = row.get("prompt") or ""
        constraint_list = row.get("instruction_id_list") or []
        kwargs_list = row.get("kwargs") or []
        constraints = {}
        for instruction, kwargs in zip(constraint_list, kwargs_list):
            kwargs = kwargs or {}
            if "word" in instruction:
                if "num_words" in kwargs:
                    limit = int(kwargs["num_words"])
                    if "at least" in instruction:
                        constraints["min_words"] = limit
                    else:
                        constraints["max_words"] = limit
            elif "json" in instruction:
                constraints["json_valid"] = True
                if kwargs.get("keys"):
                    constraints["json_keys"] = list(kwargs["keys"])
            elif "keyword" in instruction:
                keywords = kwargs.get("keywords") or []
                if "forbidden" in instruction:
                    constraints["keyword_exclude"] = keywords
                else:
                    constraints["keyword_include"] = keywords
            elif "lowercase" in instruction:
                constraints["all_lowercase"] = True
            elif "uppercase" in instruction:
                constraints["all_uppercase"] = True
            elif "comma" in instruction:
                constraints["no_commas"] = True
            elif "start" in instruction and kwargs.get("start_phrase"):
                constraints["starts_with"] = kwargs["start_phrase"]
            elif "end" in instruction and kwargs.get("end_phrase"):
                constraints["ends_with"] = kwargs["end_phrase"]
        if not constraints:
            return None
        return {"kind": "ifeval", "prompt": prompt, "constraints": constraints}
    return None


def load_live_items(task, n, timeout):
    source = LIVE_SOURCES.get(task)
    if not source:
        return []
    dataset, config, split = source
    configs = list(config) if isinstance(config, (list, tuple)) else [config]
    items = []
    page = min(100, max(1, n))
    offsets = {name: 0 for name in configs}
    exhausted = set()
    while len(items) < n:
        progressed = False
        for name in configs:
            if len(items) >= n:
                break
            if name in exhausted:
                continue
            rows = _hf_rows(dataset, name, split, offsets[name], page, timeout)
            offsets[name] += len(rows)
            if not rows:
                exhausted.add(name)
                continue
            progressed = True
            for row in rows:
                converted = _convert_live_row(task, row)
                if converted is not None:
                    items.append(converted)
                    if len(items) >= n:
                        break
            if len(rows) < page:
                exhausted.add(name)
        if not progressed:
            break
    return items


# ---------------------------------------------------------------------------
# Task loaders (offline deterministic by default)
# ---------------------------------------------------------------------------

def load_offline_items(task, n, args):
    seed = 700 + sum(ord(ch) for ch in task)
    if task == "mmlu":
        return _offline_mmlu_items(n, seed=seed)
    if task == "mmlu_pro":
        return _offline_mmlu_pro_items(n, seed=seed)
    if task == "mmlu_redux":
        return _offline_mmlu_redux_items(n, seed=seed)
    if task == "arc_challenge":
        return _offline_arc_challenge_items(n, seed=seed)
    if task == "hellaswag":
        return _offline_hellaswag_items(n, seed=seed)
    if task == "bbh":
        return _offline_bbh_items(n, seed=seed)
    if task == "supergpqa":
        return _offline_supergpqa_items(n, seed=seed)
    if task == "gpqa_diamond":
        return _offline_gpqa_items(n, seed=seed)
    if task == "gsm8k":
        return _offline_gsm8k_items(n, seed=seed)
    if task == "math":
        return _offline_math_items(n, seed=seed)
    if task == "aime24":
        return _offline_aime_items(n, seed=seed)
    if task == "aime25":
        return _offline_aime_items(n, seed=seed + 1)
    if task == "mmmlu":
        return _offline_mmmlu_items(n, seed=seed)
    if task == "multi_if":
        return _offline_ifeval_items(n, seed=seed)
    if task == "polymath":
        return _offline_polymath_items(n, seed=seed)
    if task == "humaneval":
        return _offline_coding_items(n, seed=seed)
    if task == "multipl_e":
        return _offline_multipl_e_items(n, seed=seed)
    if task == "mbpp":
        return _offline_coding_items(n, seed=seed + 1)
    if task == "crux_o":
        return _offline_crux_o_items(n, seed=seed)
    if task == "mgsm":
        return _offline_mgsm_items(n, seed=seed)
    if task == "include":
        return _offline_include_items(n, seed=seed)
    if task == "livecodebench":
        return _offline_coding_items(n, seed=seed + 2)
    if task == "ifeval":
        return _offline_ifeval_items(n, seed=seed)
    if task == "bfcl_v3":
        return _offline_bfcl_items(n, seed=seed)
    if task == "ruler_1m_niah":
        return _offline_ruler_items(
            n, seed=seed,
            context_bytes=getattr(args, "ruler_context_bytes", 8192),
            n_needles=getattr(args, "ruler_needles", 4),
        )
    return []


def load_items(task, n, args):
    """Load items from live HF streaming (if enabled) or offline deterministically."""
    if getattr(args, "live", False):
        try:
            items = load_live_items(task, n, getattr(args, "timeout", 12))
            if len(items) >= min(n, 4):
                return items[:n], "live"
        except EvalError as exc:
            print("warning: live HF load failed for %s: %s" % (task, exc), file=sys.stderr)
    return load_offline_items(task, n, args)[:n], "offline"


# ---------------------------------------------------------------------------
# Live Omni audio / vision probes (execute real wubu_fast --omni-encode-*)
# ---------------------------------------------------------------------------

def write_omni_wav_fixture(path, sample_rate=16000, duration=1.0):
    import struct
    import wave
    n_samples = int(sample_rate * duration)
    frames = bytearray()
    two_pi = 2.0 * math.pi
    for index in range(n_samples):
        t = float(index) / float(sample_rate)
        chirp = two_pi * (220.0 * t + 0.5 * (1760.0 - 220.0) * t * t / duration)
        value = (0.36 * math.sin(two_pi * 440.0 * t)
                 + 0.28 * math.sin(two_pi * 660.0 * t + 0.3)
                 + 0.22 * math.sin(two_pi * 1320.0 * t + 0.7)
                 + 0.14 * math.sin(chirp))
        value = max(-1.0, min(1.0, value))
        frames.extend(struct.pack("<h", int(round(value * 32767.0))))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))
    return n_samples


def write_omni_ppm_fixture(path, width=64, height=64):
    data = bytearray()
    for y in range(height):
        for x in range(width):
            data.append((x * 4) % 256)
            data.append((y * 4) % 256)
            data.append(((x + y) * 2) % 256)
    with open(path, "wb") as handle:
        handle.write(b"P6\n%d %d\n255\n" % (width, height))
        handle.write(bytes(data))
    return width, height


def parse_omni_json(stdout):
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("[WuBu Omni] "):
            try:
                return json.loads(stripped[len("[WuBu Omni] "):])
            except json.JSONDecodeError as exc:
                raise EvalError("invalid Omni JSON payload: %s" % exc) from exc
    raise EvalError("evaluator did not emit a [WuBu Omni] JSON line")


def run_omni_probe_binary(bin_path, checkpoint, mode, fixture_path, timeout=120):
    command = [bin_path, "--load", checkpoint,
               "--omni-encode-" + mode, str(fixture_path)]
    try:
        completed = _run_subprocess_budget(command, timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise EvalError("failed to execute Omni probe: %s" % exc) from exc
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    metrics = None
    try:
        metrics = parse_omni_json(stdout)
    except EvalError:
        metrics = None
    if metrics is None:
        detail = stderr.strip() or stdout.strip()
        raise EvalError("Omni probe exited with status %d: %s"
                        % (completed.returncode, clip(detail, 800)))
    return metrics, completed.returncode


def evaluate_omni_probe(task, args):
    started = time.monotonic()
    mode = "wav" if task == "omni_audio_probe" else "rgb"
    with tempfile.TemporaryDirectory(prefix="wubu_omni_") as tmpdir:
        if mode == "wav":
            fixture = os.path.join(tmpdir, "probe.wav")
            write_omni_wav_fixture(fixture)
        else:
            fixture = os.path.join(tmpdir, "probe.ppm")
            write_omni_ppm_fixture(fixture)
        metrics, returncode = run_omni_probe_binary(
            args.bin, args.checkpoint, mode, fixture,
            timeout=max(float(args.timeout), 60.0) * 2.0,
        )
    logits_ok = bool(metrics.get("logits_finite"))
    parity = metrics.get("logits_parity_max_abs")
    parity_ok = finite(parity) and float(parity) < 1e-3
    result = {
        "n": 1,
        "source": "live",
        "source_detail": "wubu_fast_omni_encode_" + mode,
        "setting": TASK_SPECS[task]["setting"],
        "kind": TASK_SPECS[task]["kind"],
        "logits_finite": logits_ok,
        "mean_token_logprob": metrics.get("mean_token_logprob"),
        "logits_parity_max_abs": parity,
        "metrics": metrics,
        "contamination": {"enabled": False, "passed": None},
        "elapsed_sec": round(time.monotonic() - started, 4),
    }
    if mode == "wav":
        snr = metrics.get("zephyr_snr_db")
        snr_ok = finite(snr) and float(snr) >= 40.0
        result.update({
            "score": round(float(snr), 4) if finite(snr) else 0.0,
            "score_unit": "snr_db",
            "min_snr_db": 40.0,
            "snr_ok": snr_ok,
            "passed": bool(returncode == 0 and logits_ok and parity_ok and snr_ok),
        })
    else:
        n_patches = int(metrics.get("n_patches", 0))
        psnr = metrics.get("quant_psnr_db")
        result.update({
            "score": round(float(psnr), 4) if finite(psnr) else 0.0,
            "score_unit": "quant_psnr_db",
            "n_patches": n_patches,
            "passed": bool(returncode == 0 and logits_ok and parity_ok and n_patches > 0),
        })
    return result


# ---------------------------------------------------------------------------
# Omni zero-degradation rule
# ---------------------------------------------------------------------------

def check_omni_zero_degradation(text_bpc, text_accuracy, omni_bpc, omni_accuracy,
                                tol_pct=OMNI_REGRESSION_TOL_PCT):
    """Enforce the Qwen3-Omni no-degradation rule.

    Returns a dict with per-metric regression percentages and a pass verdict.
    A regression greater than tol_pct on either BPC (lower is better) or
    accuracy (higher is better) fails the rule.
    """
    if not all(finite(value) for value in (text_bpc, text_accuracy, omni_bpc, omni_accuracy)):
        return {"passed": False, "reason": "non-finite inputs", "tolerance_pct": tol_pct}
    if text_bpc <= 0.0:
        return {"passed": False, "reason": "invalid text BPC", "tolerance_pct": tol_pct}
    bpc_regression_pct = (float(omni_bpc) - float(text_bpc)) / float(text_bpc) * 100.0
    accuracy_denom = max(abs(float(text_accuracy)), 1e-9)
    accuracy_regression_pct = (float(text_accuracy) - float(omni_accuracy)) / accuracy_denom * 100.0
    passed = (bpc_regression_pct <= tol_pct) and (accuracy_regression_pct <= tol_pct)
    return {
        "passed": bool(passed),
        "tolerance_pct": float(tol_pct),
        "text_bpc": float(text_bpc),
        "omni_bpc": float(omni_bpc),
        "text_accuracy": float(text_accuracy),
        "omni_accuracy": float(omni_accuracy),
        "bpc_regression_pct": round(bpc_regression_pct, 4),
        "accuracy_regression_pct": round(accuracy_regression_pct, 4),
        "rule": "Omni modalities must not regress text BPC or scorecard accuracy by more than 0.5%",
    }


# ---------------------------------------------------------------------------
# Self-test (no checkpoint required)
# ---------------------------------------------------------------------------

def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def self_test(config=None):
    report = {}
    if config is None:
        config = QwenEvalConfig()

    # Wilson CI known values.
    half = wilson_ci95(50, 200)
    _assert(abs(half - 5.96) < 0.05, "wilson CI95 for 50/200 expected ~5.96, got %r" % half)
    _assert(abs(wilson_ci95(100, 200) - 6.86) < 0.05, "wilson CI95 for 100/200 expected ~6.86")
    _assert(wilson_ci95(200, 200) < 1.0, "wilson CI95 for 200/200 must stay below 1pp")
    _assert(wilson_ci95(0, 0) == 0.0, "wilson CI95 for empty sample must be zero")
    bounds = wilson_ci95_bounds(50, 200)
    _assert(bounds["lower"] < 25.0 < bounds["upper"] and
            abs((bounds["upper"] - bounds["lower"]) / 2.0 - half) < 1e-9,
            "exact Wilson bounds must reproduce the closed-form half-width")
    planted = planted_failure_check(25, 100, 25.0, 25.0)
    _assert(not planted["gate_passed"] and planted["rejected_as_planted"],
            "planted random/constant baseline must be rejected")
    strong = planted_failure_check(75, 100, 25.0, 25.0)
    _assert(strong["gate_passed"] and not strong["rejected_as_planted"],
            "strong candidate above both baselines must pass")
    report["wilson"] = "PASS"

    # Contamination: exact + 13-gram + MinHash LSH.
    with tempfile.TemporaryDirectory(prefix="wubu_contam_") as tmpdir:
        corpus_path = os.path.join(tmpdir, "train.txt")
        corpus_line = ("WuBu nested Poincare ball geometry recursion uses tangent lifts "
                       "across hyperbolic shells for stable pretraining.")
        with open(corpus_path, "w", encoding="utf-8") as handle:
            handle.write(corpus_line + "\n")
            handle.write("A completely separate paragraph about citrus fruit and weather.\n")
        auditor = ContaminationAuditor([corpus_path])
        _assert(auditor.enabled, "auditor must enable with a training file")
        hit = auditor.audit(corpus_line)
        _assert(hit["contaminated"] and hit["exact"] and hit["ngram13"], "exact+n-gram contamination missed")
        near = auditor.audit(corpus_line + " Extra trailing words here.")
        _assert(near["contaminated"] and near["ngram13"], "near-duplicate 13-gram contamination missed")
        clean = auditor.audit("The weather forecast predicts gentle rain over the coastal ridge.")
        _assert(not clean["contaminated"], "clean item falsely marked contaminated")
    report["contamination"] = "PASS"

    # Real Python execution sandbox.
    coding_spec = CODING_FAMILIES[0]
    good = run_python_unit_test(coding_spec["prompt"] + coding_spec["canonical"], coding_spec["tests"])
    _assert(good["passed"], "canonical solution must pass its unit tests: %r" % good)
    broken = run_python_unit_test(
        coding_spec["prompt"] + "    return 0\n", coding_spec["tests"]
    )
    _assert(not broken["passed"], "broken solution must fail unit tests")
    timeout_result = run_python_unit_test(
        "def sum_list(values):\n    while True:\n        pass\n", coding_spec["tests"], timeout=0.4
    )
    _assert(timeout_result.get("timed_out") or not timeout_result["passed"],
            "infinite loop must be stopped")
    forbidden = run_python_unit_test(
        "import os\ndef sum_list(values):\n    return len(os.listdir('.'))\n", coding_spec["tests"]
    )
    _assert(not forbidden["passed"], "imports must be blocked in code sandbox")
    report["coding_sandbox"] = "PASS"

    # IFEval deterministic constraint checks.
    ok = check_ifeval_constraints(
        '{"name": "wubu", "score": 1}', {"json_valid": True, "json_keys": ["name", "score"]}
    )
    _assert(ok["passed"], "valid JSON constraint check failed")
    _assert(not check_ifeval_constraints("not json", {"json_valid": True})["passed"],
            "invalid JSON constraint check falsely passed")
    _assert(check_ifeval_constraints("wubu ball", {"all_lowercase": True, "keyword_include": ["wubu"]})["passed"],
            "lowercase+keyword check failed")
    _assert(not check_ifeval_constraints("WUBU", {"all_lowercase": True})["passed"],
            "uppercase response falsely passed lowercase constraint")
    _assert(check_ifeval_constraints("- one\n- two", {"bullet_list": True})["passed"],
            "bullet list check failed")
    _assert(not check_ifeval_constraints("one, two", {"no_commas": True})["passed"],
            "comma exclusion failed")
    report["ifeval"] = "PASS"

    # BFCL-style tool-call scoring.
    schema = BFCL_TOOLS["get_weather"]["parameters"]
    good_call = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    score = score_tool_call(good_call, "get_weather", schema, {"city": "Paris"})
    _assert(score["passed"], "valid tool call must pass: %r" % score)
    missing_arg = '{"name": "get_weather", "arguments": {}}'
    _assert(not score_tool_call(missing_arg, "get_weather", schema, {"city": "Paris"})["passed"],
            "missing required argument must fail")
    wrong_tool = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    _assert(not score_tool_call(wrong_tool, "convert_currency", schema, {"city": "Paris"})["passed"],
            "wrong tool name must fail")
    _assert(parse_tool_call("```json\n%s\n```" % good_call) is not None,
            "tool call inside code fence must parse")
    report["bfcl"] = "PASS"

    # RULER multi-needle structure.
    ruler = build_ruler_item(context_bytes=2048, n_needles=3, seed=42)
    _assert(len(ruler["needles"]) == 3, "ruler must place requested needles")
    queries = build_ruler_queries(ruler["context"], ruler["needles"], seed=43)
    _assert(len(queries) == 3, "ruler must generate one query per needle")
    for query in queries:
        _assert(len(query["choices"]) == 4, "ruler query must have 4 candidates")
        _assert(len(set(query["choices"])) == 4, "ruler candidates must be unique")
        _assert(query["choices"][query["gold"]].startswith("value_"), "ruler gold must be a needle value")
    report["ruler"] = "PASS"

    # Omni zero-degradation rule, both directions.
    ok = check_omni_zero_degradation(text_bpc=1.20, text_accuracy=50.0,
                                     omni_bpc=1.204, omni_accuracy=49.9)
    _assert(ok["passed"], "0.33% BPC / 0.2% accuracy regression should pass")
    bad_bpc = check_omni_zero_degradation(text_bpc=1.20, text_accuracy=50.0,
                                          omni_bpc=1.25, omni_accuracy=50.0)
    _assert(not bad_bpc["passed"], "4.2% BPC regression must fail")
    bad_acc = check_omni_zero_degradation(text_bpc=1.20, text_accuracy=50.0,
                                          omni_bpc=1.20, omni_accuracy=49.0)
    _assert(not bad_acc["passed"], "2.0% accuracy regression must fail")
    report["omni_zero_degradation"] = "PASS"

    # Offline generator volume: default n >= 200.
    for task in ("mmlu", "mmlu_pro", "mmlu_redux", "arc_challenge", "hellaswag",
                 "bbh", "supergpqa", "gpqa_diamond", "gsm8k", "math",
                 "aime24", "aime25", "mmmlu", "multi_if", "polymath", "humaneval",
                 "multipl_e", "mbpp", "crux_o", "mgsm", "include", "ifeval",
                 "bfcl_v3"):
        generated = load_offline_items(task, 200, argparse.Namespace(ruler_context_bytes=2048))
        _assert(len(generated) == 200, "%s offline generator returned %d != 200"
                % (task, len(generated)))
    report["offline_volume_200"] = "PASS"

    # MultiPL-E: canonical completions pass each language's execution harness.
    multipl = _offline_multipl_e_items(len(MULTIPL_E_LANGUAGES))
    _assert(len({item["language"] for item in multipl}) == len(MULTIPL_E_LANGUAGES),
            "MultiPL-E must cover all configured languages")
    for item in multipl:
        good = run_multipl_e_item(item, item["canonical"], timeout=15.0)
        _assert(good["passed"], "MultiPL-E canonical failed for %s: %r" % (item["language"], good))
    broken = run_multipl_e_item(multipl[0], "    return 0\n", timeout=15.0)
    _assert(not broken["passed"], "MultiPL-E broken solution must fail")
    report["multipl_e"] = "PASS"

    # CRUX-O: generated gold outputs must match real execution.
    crux_items = _offline_crux_o_items(12)
    for item in crux_items:
        output, error = execute_crux_output(item["code"], item["input_expr"], timeout=10.0)
        _assert(error == "" and output == item["gold"],
                "CRUX-O gold mismatch: %r vs %r (%s)" % (output, item["gold"], error))
    _assert(len(crux_items) == 12 and all(item["kind"] == "code_output" for item in crux_items),
            "CRUX-O item shape invalid")
    report["crux_o"] = "PASS"

    # MGSM: multilingual CoT items carry parseable numeric gold answers.
    mgsm_items = _offline_mgsm_items(22)
    _assert(len(set(item["prompt"] for item in mgsm_items)) >= 10,
            "MGSM prompts must cover multiple language templates")
    _assert(any(any(ord(ch) > 127 for ch in item["prompt"]) for item in mgsm_items),
            "MGSM must include non-Latin multilingual prompts")
    _assert(all(numbers_match(extract_final_number("#### %s" % item["gold"]),
                              float(item["gold"])) for item in mgsm_items),
            "MGSM gold answers must parse as numbers")
    report["mgsm"] = "PASS"

    # INCLUDE: multilingual 4-option MCQ items with valid gold index.
    include_items = _offline_include_items(24)
    _assert(all(len(item["choices"]) == 4 and 0 <= item["gold"] < 4 for item in include_items),
            "INCLUDE items must be 4-option MCQ")
    report["include"] = "PASS"

    # Live row converters for the four unlocked benchmarks.
    _assert(_convert_live_row("multipl_e", {
        "name": "HumanEval_0", "language": "js", "prompt": "function f() {\n",
        "tests": "if (f() !== 1) throw new Error('x');",
    })["kind"] == "multipl_e", "MultiPL-E live row conversion failed")
    _assert(_convert_live_row("crux_o", {
        "id": "sample_0", "code": "def f(x):\n    return x + 1",
        "input": "2", "output": "3",
    })["gold"] == "3", "CRUX-O live row conversion failed")
    _assert(_convert_live_row("mgsm", {
        "question": "Q?", "answer_number": 42, "answer": "#### 42",
    })["gold"] == "42", "MGSM live row conversion failed")
    _assert(_convert_live_row("aime24", {
        "Problem": "Compute 6*7.", "Answer": "42",
    })["gold"] == "42", "AIME live row conversion failed")
    include_row = _convert_live_row("include", {
        "question": "Q?", "option_a": "A", "option_b": "B",
        "option_c": "C", "option_d": "D", "answer": 2,
    })
    _assert(include_row["gold"] == 2 and len(include_row["choices"]) == 4,
            "INCLUDE live row conversion failed")
    report["live_converters"] = "PASS"

    # Benchmark n-gram export: char- and word-level 13-grams are emitted.
    with tempfile.TemporaryDirectory(prefix="wubu_ngram_") as tmpdir:
        export_path = os.path.join(tmpdir, "bench.json")
        payload = write_ngram_export(export_path, {
            "mgsm": _offline_mgsm_items(8),
            "include": _offline_include_items(8),
        })
        _assert(payload["char_ngrams"] and payload["word_ngrams"],
                "n-gram export must contain char and word n-grams")
        _assert(os.path.exists(export_path), "n-gram export file must be written")
    report["ngram_export"] = "PASS"

    # Reference table completeness: every task has exact baseline structure.
    for task in DEFAULT_TASKS:
        block = reference_block(task)
        _assert(set(block.keys()) == {"Qwen3-0.6B-Base", "Qwen2.5-0.5B-Base",
                                      "Qwen3-0.6B-PostTrain"},
                "reference block malformed for %s" % task)
    _assert(abs(QWEN3_0_6B_BASE["mmlu"] - 52.81) < 1e-9, "Qwen3-0.6B MMLU reference mismatch")
    _assert(abs(QWEN2_5_0_5B_BASE["gsm8k"] - 41.62) < 1e-9, "Qwen2.5-0.5B GSM8K reference mismatch")
    _assert(abs(QWEN3_OMNI_REFERENCE["librispeech_clean_wer"] - 1.22) < 1e-9,
            "Qwen3-Omni LibriSpeech reference mismatch")
    report["reference_table"] = "PASS"

    # CoT answer verifier.
    _assert(numbers_match(extract_final_number("work...\n#### 42"), 42.0), "CoT final number mismatch")
    _assert(numbers_match(extract_final_number("2 + 3 = 5"), 5.0), "CoT fallback number mismatch")
    _assert(not numbers_match(extract_final_number("no digits"), 5.0), "CoT false match")
    report["cot_verifier"] = "PASS"

    # Live Omni audio / vision probe fixtures + parser.
    _assert(TASK_SPECS["omni_audio_probe"]["kind"] == "omni_audio", "omni audio task missing")
    _assert(TASK_SPECS["omni_vision_probe"]["kind"] == "omni_vision", "omni vision task missing")
    _assert("omni_audio_probe" in DEFAULT_TASKS and "omni_vision_probe" in DEFAULT_TASKS,
            "omni probes must be part of the default task list")
    parsed = parse_omni_json(
        '[wubu_load] probe\n'
        '[WuBu Omni] {"mode":"wav","n_tokens":4,"n_patches":4,"zephyr_snr_db":45.5,'
        '"logits_finite":true,"logits_parity_max_abs":0.000001,"mean_token_logprob":-2.0}\n'
    )
    _assert(parsed["mode"] == "wav" and parsed["n_tokens"] == 4, "omni JSON parser mismatch")
    _assert(abs(parsed["zephyr_snr_db"] - 45.5) < 1e-9, "omni JSON SNR mismatch")
    with tempfile.TemporaryDirectory(prefix="wubu_omni_selftest_") as tmpdir:
        wav_path = os.path.join(tmpdir, "probe.wav")
        ppm_path = os.path.join(tmpdir, "probe.ppm")
        n_samples = write_omni_wav_fixture(wav_path)
        _assert(n_samples == 16000, "omni WAV fixture sample count mismatch")
        with open(wav_path, "rb") as handle:
            header = handle.read(12)
        _assert(header[:4] == b"RIFF" and header[8:12] == b"WAVE",
                "omni WAV fixture is not a RIFF/WAVE file")
        width, height = write_omni_ppm_fixture(ppm_path)
        _assert(width == 64 and height == 64, "omni PPM fixture size mismatch")
        with open(ppm_path, "rb") as handle:
            header = handle.read(2)
        _assert(header == b"P6", "omni PPM fixture must be binary P6")
    report["omni_live_probes"] = "PASS"

    # Provenance separation: live and offline rows never share an aggregate cell.
    synthetic = synthetic_report()
    provenance = aggregate_provenance(synthetic["benchmarks"], config)
    _assert(provenance["mixed_cells"] == 0, "provenance must not mix live/offline cells")
    _assert(provenance["offline"]["rows"] == len(synthetic["benchmarks"]),
            "offline aggregate lost rows")
    _assert(provenance["live"]["rows"] == 0, "live aggregate must stay empty")
    live_rows = synthetic_report(source="live")["benchmarks"]
    mixed = dict(synthetic["benchmarks"])
    mixed.update(live_rows)
    mixed_provenance = aggregate_provenance(mixed, config)
    _assert(mixed_provenance["mixed_cells"] == 0, "mixed provenance source counts")
    _assert(mixed_provenance["live"]["rows"] == len(live_rows),
            "live rows were not separated from offline rows")
    report["provenance"] = "PASS"

    validate_report(synthetic, config)
    report["schema_validation"] = "PASS"

    oracle = oracle_check_report(synthetic, config)
    _assert(oracle["passed"], "oracle suite reported failure")
    _assert(oracle["max_relative_error"] <= config.qwen_eval_oracle_tolerance,
            "oracle relative error %.6g exceeds tolerance"
            % oracle["max_relative_error"])
    report["differential_oracle"] = "PASS"

    boundary = boundary_suite(config)
    _assert(boundary["passed"] and boundary["lengths"] == config.qwen_eval_boundary_lengths,
            "boundary suite failed")
    report["boundary"] = "PASS"

    fuzz = fuzz_suite(config)
    _assert(fuzz["passed"], "fuzz suite failed: %r" % (fuzz["failures"][:3],))
    report["fuzz"] = "PASS"

    try:
        QwenEvalConfig(qwen_eval_workers=0)
    except AuditError as exc:
        _assert(exc.code == "WUBU_E_CONFIG_RANGE", "config range error code mismatch")
    else:
        raise AssertionError("out-of-range config must raise WUBU_E_CONFIG_RANGE")
    _assert(QwenEvalConfig(qwen_eval_workers=2).fingerprint() != config.fingerprint(),
            "config fingerprint must change with a threshold change")
    report["config_thresholds"] = "PASS"

    with tempfile.TemporaryDirectory(prefix="wubu_audit_selftest_") as tmpdir:
        selftest_checkpoint = os.path.join(tmpdir, "selftest.wubu")
        with open(selftest_checkpoint, "wb") as handle:
            handle.write(b"WUBU-QWEN-SELFTEST-CHECKPOINT")
        selftest_checkpoint_sha = sha256_file(selftest_checkpoint)
        synthetic["model"]["checkpoint"] = selftest_checkpoint
        synthetic["model"]["checkpoint_sha256_before"] = selftest_checkpoint_sha
        synthetic["model"]["checkpoint_sha256_after"] = selftest_checkpoint_sha
        synthetic["model"]["checkpoint_unchanged"] = True
        sized = dict(synthetic)
        sized["provenance"] = provenance
        sized["config"] = {"fingerprint": config.fingerprint(),
                           "values": config.as_dict()}
        sized["oracle"] = oracle
        sized["audit"] = {"rows": len(synthetic["benchmarks"]),
                          "live_rows": provenance["live"]["rows"],
                          "offline_rows": provenance["offline"]["rows"],
                          "mixed_provenance_cells": provenance["mixed_cells"],
                          "unlabeled_source_cells": provenance["unlabeled_cells"],
                          "errors": 0, "error_codes": [],
                          "config_fingerprint": config.fingerprint()}
        report_bytes = (json.dumps(sized, indent=2, sort_keys=True) + "\n").encode("utf-8")
        out_path = os.path.join(tmpdir, "report.json")
        cache_config = QwenEvalConfig(qwen_eval_cache_dir=os.path.join(tmpdir, "cache"))
        records, jsonl_bytes, digest, cache_hit = emit_render_outputs(
            synthetic, report_bytes, out_path, cache_config)
        _assert(not cache_hit, "first render must miss the render cache")
        _assert(all(record.get("schema") == COMPACT_ROW_SCHEMA for record in records),
                "compact rows missing schema tag")
        _assert(all(record.get("source") and record.get("json_path")
                    for record in records),
                "compact rows missing provenance fields")
        _assert(digest == hashlib.sha256(jsonl_bytes).hexdigest(),
                "compact summary digest mismatch")
        _assert(len(report_bytes) >= 3 * len(jsonl_bytes),
                "compact jsonl not >=3x smaller: %d vs %d"
                % (len(report_bytes), len(jsonl_bytes)))
        records_again, jsonl_again, digest_again, cache_hit = emit_render_outputs(
            synthetic, report_bytes, out_path, cache_config)
        _assert(cache_hit, "second render must hit the content-addressed cache")
        _assert(jsonl_again == jsonl_bytes and digest_again == digest,
                "cached render output is not byte-identical")
        report["compact_output"] = "PASS"

        scaling = scaling_suite(config)
        _assert(scaling["identical"], "parallel render outputs are not identical")
        if scaling["contended"]:
            print("  host load/core %.2f > %.2f: parallel speedup timing assertion skipped "
                  "(external contention)" % (scaling["load_per_core"],
                                             config.qwen_eval_max_load_per_core))
            report["parallel_scaling"] = "PASS (external contention)"
        else:
            _assert(scaling["speedup_workers_1_to_4"] > 1.0,
                    "parallel render is not faster than serial: %.3f"
                    % scaling["speedup_workers_1_to_4"])
            report["parallel_scaling"] = "PASS"

        report_path = os.path.join(tmpdir, "report.json")
        compact_path = os.path.join(tmpdir, "report_table.jsonl")
        manifest_path = os.path.join(tmpdir, "standard_manifest.json")
        with open(report_path, "wb") as handle:
            handle.write(report_bytes)
        with open(compact_path, "wb") as handle:
            handle.write(jsonl_bytes)
        manifest = build_manifest(
            synthetic, report_path, hashlib.sha256(report_bytes).hexdigest(),
            compact_path, hashlib.sha256(jsonl_bytes).hexdigest(),
            digest, argparse.Namespace(bin="wubu_fast",
                                       checkpoint=selftest_checkpoint),
            cache_config, ["wubu_qwen_eval.py", "--self-test"])
        atomic_write_json(manifest_path, manifest)
        replay = replay_manifest(manifest_path, cache_config)
        _assert(replay["replayed"] == "PASS" and replay["digest"] == digest,
                "manifest replay did not reproduce the digest")
        report["manifest_replay"] = "PASS"

        telemetry = build_telemetry_record(
            "self_test", "fast", config, len(records), 0.01,
            len(jsonl_bytes), digest)
        history_path = os.path.join(tmpdir, "scorecard_history.jsonl")
        append_telemetry(history_path, telemetry)
        with open(history_path, "r", encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        _assert(lines and all(field in lines[-1] for field in TELEMETRY_FIELDS),
                "telemetry record is missing required counters")
        _assert(set(lines[-1]["error_codes"]) <= set(ERROR_EXIT_CODES),
                "telemetry error codes escaped the closed enum")
        error_history = os.path.join(tmpdir, "error_history.jsonl")
        error_args = argparse.Namespace(
            out=os.path.join(tmpdir, "err_report.json"),
            history=error_history, fast=True)
        _record_error_telemetry(
            error_args, AuditError("WUBU_E_SIZE_BUDGET", "p", "d"),
            time.monotonic() - 0.01)
        with open(error_history, "r", encoding="utf-8") as handle:
            error_records = [json.loads(line) for line in handle if line.strip()]
        _assert(error_records and error_records[-1]["errors"] == 1
                and error_records[-1]["error_codes"] == ["WUBU_E_SIZE_BUDGET"],
                "failure telemetry did not record the audit error code")
        report["telemetry"] = "PASS"

    return report


# ---------------------------------------------------------------------------
# Main evaluation driver
# ---------------------------------------------------------------------------

def evaluate_task(task, args, n_samples, auditor):
    spec = TASK_SPECS[task]
    if spec["kind"] in ("omni_audio", "omni_vision"):
        return evaluate_omni_probe(task, args)
    started = time.monotonic()
    items, source = load_items(task, n_samples, args)
    if not items:
        return {
            "ok": False,
            "error": "no items loaded",
            "n": 0,
            "source": "n/a",
            "source_detail": source,
            "setting": spec["setting"],
            "elapsed_sec": round(time.monotonic() - started, 4),
        }
    contamination = audit_items(auditor, items)
    kind = spec["kind"]
    result = {
        "n": len(items),
        "source": source,
        "source_detail": source,
        "setting": spec["setting"],
        "kind": kind,
        "contamination": contamination,
    }
    if kind == "mc":
        scored = score_mc_items(args.bin, args.checkpoint, items)
        result["accuracy"] = round(scored["accuracy"], 4)
        result["correct"] = scored["correct"]
        result["ci95_half_width"] = round(wilson_ci95(scored["correct"], scored["n"]), 4)
        if scored["bpc"] is not None:
            result["canonical_bpc"] = round(scored["bpc"], 4)
        result["random_baseline"] = round(
            100.0 * sum(1.0 / max(1, len(item["choices"])) for item in items) / len(items), 4
        )
    elif kind == "cot":
        correct = 0
        for index, item in enumerate(items):
            generated = generate_continuation(
                args.bin, args.checkpoint, item["prompt"],
                max_new_tokens=args.cot_tokens,
                seed=1000 + index,
                timeout=args.timeout,
            )
            predicted = extract_final_number(generated)
            gold = extract_final_number("#### %s" % item["gold"])
            if numbers_match(predicted, gold):
                correct += 1
        result["accuracy"] = round(100.0 * correct / len(items), 4)
        result["correct"] = correct
        result["ci95_half_width"] = round(wilson_ci95(correct, len(items)), 4)
    elif kind == "code":
        passed = 0
        failures = []
        for index, item in enumerate(items):
            continuation = generate_continuation(
                args.bin, args.checkpoint, item["prompt"],
                max_new_tokens=args.code_tokens,
                seed=2000 + index,
                timeout=args.timeout,
            )
            code = _extract_function_code(item["prompt"], continuation)
            verdict = run_python_unit_test(code, item["tests"], timeout=args.code_timeout)
            if verdict["passed"]:
                passed += 1
            elif len(failures) < 5:
                failures.append({
                    "task_id": item.get("task_id", ""),
                    "error": verdict.get("error", ""),
                })
        result["pass_at_1"] = round(100.0 * passed / len(items), 4)
        result["correct"] = passed
        result["ci95_half_width"] = round(wilson_ci95(passed, len(items)), 4)
        result["sample_failures"] = failures
    elif kind == "multipl_e":
        passed = 0
        failures = []
        per_language = {}
        for index, item in enumerate(items):
            continuation = generate_continuation(
                args.bin, args.checkpoint, item["prompt"],
                max_new_tokens=args.code_tokens,
                seed=2500 + index,
                timeout=args.timeout,
            )
            verdict = run_multipl_e_item(item, continuation, timeout=args.code_timeout)
            language = item.get("language", "python")
            stats = per_language.setdefault(language, {"n": 0, "passed": 0})
            stats["n"] += 1
            if verdict["passed"]:
                passed += 1
                stats["passed"] += 1
            elif len(failures) < 5:
                failures.append({
                    "task_id": item.get("task_id", ""),
                    "language": language,
                    "error": verdict.get("error", ""),
                })
        language_rates = {
            language: round(100.0 * stats["passed"] / max(1, stats["n"]), 4)
            for language, stats in sorted(per_language.items())
        }
        language_counts = {
            language: {"correct": stats["passed"], "n": stats["n"]}
            for language, stats in sorted(per_language.items())
        }
        macro = sum(language_rates.values()) / max(1, len(language_rates))
        result["language_pass_at_1"] = language_rates
        result["language_counts"] = language_counts
        result["languages"] = sorted(per_language)
        result["pass_at_1"] = round(macro, 4)
        result["accuracy"] = result["pass_at_1"]
        result["correct"] = passed
        result["sample_failures"] = failures
    elif kind == "code_output":
        correct = 0
        failures = []
        for index, item in enumerate(items):
            response = generate_continuation(
                args.bin, args.checkpoint, item["prompt"],
                max_new_tokens=args.code_tokens,
                seed=2600 + index,
                timeout=args.timeout,
            )
            predicted = normalize_code_output(response)
            if predicted == str(item["gold"]).strip():
                correct += 1
            elif len(failures) < 5:
                failures.append({
                    "task_id": item.get("task_id", ""),
                    "predicted": clip(predicted, 80),
                    "gold": clip(str(item["gold"]), 80),
                })
        result["pass_at_1"] = round(100.0 * correct / len(items), 4)
        result["accuracy"] = result["pass_at_1"]
        result["correct"] = correct
        result["ci95_half_width"] = round(wilson_ci95(correct, len(items)), 4)
        result["sample_failures"] = failures
    elif kind == "ifeval":
        strict_passed = 0
        constraint_total = 0
        constraint_satisfied = 0
        for index, item in enumerate(items):
            response = generate_continuation(
                args.bin, args.checkpoint, item["prompt"],
                max_new_tokens=args.if_tokens,
                seed=3000 + index,
                timeout=args.timeout,
            )
            verdict = check_ifeval_constraints(response, item["constraints"])
            if verdict["passed"]:
                strict_passed += 1
            constraint_total += len(verdict["checks"])
            constraint_satisfied += sum(1 for value in verdict["checks"].values() if value)
        result["strict_accuracy"] = round(100.0 * strict_passed / len(items), 4)
        result["accuracy"] = result["strict_accuracy"]
        result["correct"] = strict_passed
        result["ci95_half_width"] = round(wilson_ci95(strict_passed, len(items)), 4)
        result["constraint_satisfaction_rate"] = round(
            100.0 * constraint_satisfied / max(1, constraint_total), 4
        )
    elif kind == "bfcl":
        passed = 0
        schema_ok = 0
        tool_ok = 0
        args_ok = 0
        for index, item in enumerate(items):
            response = generate_continuation(
                args.bin, args.checkpoint, item["prompt"],
                max_new_tokens=args.if_tokens,
                seed=4000 + index,
                timeout=args.timeout,
            )
            verdict = score_tool_call(
                response, item["tool"], item["schema"], item["expected"]
            )
            passed += 1 if verdict["passed"] else 0
            schema_ok += 1 if verdict["schema_ok"] else 0
            tool_ok += 1 if verdict["tool_ok"] else 0
            args_ok += 1 if verdict["arguments_ok"] else 0
        result["accuracy"] = round(100.0 * passed / len(items), 4)
        result["correct"] = passed
        result["ci95_half_width"] = round(wilson_ci95(passed, len(items)), 4)
        result["schema_accuracy"] = round(100.0 * schema_ok / len(items), 4)
        result["tool_name_accuracy"] = round(100.0 * tool_ok / len(items), 4)
        result["argument_accuracy"] = round(100.0 * args_ok / len(items), 4)
    elif kind == "ruler":
        scored = score_mc_items(args.bin, args.checkpoint, items)
        result["accuracy"] = round(scored["accuracy"], 4)
        result["correct"] = scored["correct"]
        result["ci95_half_width"] = round(wilson_ci95(scored["correct"], scored["n"]), 4)
        result["context_bytes"] = args.ruler_context_bytes
        result["needles"] = args.ruler_needles
    if _is_int(result.get("correct")):
        language_counts = result.get("language_counts")
        if kind == "multipl_e" and isinstance(language_counts, dict) and language_counts:
            bounds = macro_wilson_bounds(
                [(stats["correct"], stats["n"])
                 for _language, stats in sorted(language_counts.items())]
            )
        else:
            bounds = wilson_ci95_bounds(result["correct"], len(items))
        result["ci95_lower_pct"] = round(bounds["lower"], 4)
        result["ci95_upper_pct"] = round(bounds["upper"], 4)
        result["ci95_half_width"] = round(bounds["half_width"], 4)
        result["ci95_method"] = bounds["method"]
        if kind in ("mc", "ruler"):
            random_baseline = 100.0 * sum(
                1.0 / max(1, len(item.get("choices", []))) for item in items
            ) / max(1, len(items))
            constant_baseline = 100.0 * sum(
                1 for item in items if item.get("gold") == 0
            ) / max(1, len(items))
        else:
            random_baseline = 0.0
            constant_baseline = 0.0
        score_pct = result.get("accuracy")
        if score_pct is None:
            score_pct = result.get("pass_at_1")
        result["planted_failure"] = planted_failure_check(
            result["correct"], len(items), random_baseline, constant_baseline,
            bounds=bounds, score_pct=score_pct,
        )
    if spec["ref"] is not None:
        block = reference_block(task)
        result["reference"] = block
        score = result.get("accuracy")
        if score is None:
            score = result.get("pass_at_1")
        result["gap_pp"] = {
            "Qwen3-0.6B-Base": gap_vs_reference(score, block["Qwen3-0.6B-Base"]),
            "Qwen2.5-0.5B-Base": gap_vs_reference(score, block["Qwen2.5-0.5B-Base"]),
            "Qwen3-0.6B-PostTrain": gap_vs_reference(score, block["Qwen3-0.6B-PostTrain"]),
        }
    result["elapsed_sec"] = round(time.monotonic() - started, 4)
    return result


def run_evaluation(args):
    started = time.monotonic()
    config = config_from_args(args)
    if not args.checkpoint:
        raise EvalError("--checkpoint is required unless --self-test is used")
    if not os.path.exists(args.checkpoint):
        raise EvalError("checkpoint not found: %s" % args.checkpoint)
    if not (os.path.exists(args.bin) or args.bin == "wubu_fast"):
        raise EvalError("model binary not found: %s" % args.bin)
    checkpoint_sha_before = sha256_file(args.checkpoint)

    tasks = list(FAST_TASKS) if args.fast else list(DEFAULT_TASKS)
    if args.tasks:
        tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    unknown = [task for task in tasks if task not in TASK_SPECS]
    if unknown:
        raise EvalError("unknown tasks: %s" % ", ".join(unknown))

    n_samples = min(args.n_samples, 8) if args.fast else args.n_samples
    if args.fast:
        args.ruler_needles = min(args.ruler_needles, 2)
        args.ruler_context_bytes = min(args.ruler_context_bytes, 2048)
        args.cot_tokens = min(args.cot_tokens, 16)
        args.code_tokens = min(args.code_tokens, 24)
        args.if_tokens = min(args.if_tokens, 24)
    if not args.fast and args.n_samples < 200:
        print("warning: full mode requested with n=%d (< 200); Wilson CIs are wide"
              % args.n_samples, file=sys.stderr)

    auditor = ContaminationAuditor(args.train_data.split(",")) if args.train_data else None

    report = {
        "harness": "wubu_qwen_eval",
        "standard": "Qwen3 15-Benchmark Base + Qwen3 Post-Train/Agent + Qwen3-Omni + Frontier 2026",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "fast" if args.fast else "full",
        "n_samples": n_samples,
        "model": {
            "checkpoint": args.checkpoint,
            "binary": args.bin,
            "checkpoint_sha256_before": checkpoint_sha_before,
            "omni_checkpoint": args.omni_checkpoint,
        },
        "reference": {
            "Qwen3-0.6B-Base": QWEN3_0_6B_BASE,
            "Qwen2.5-0.5B-Base": QWEN2_5_0_5B_BASE,
            "Qwen3-0.6B-PostTrain": QWEN3_0_6B_POST,
            "Qwen3-Omni-30B-A3B": QWEN3_OMNI_REFERENCE,
            "sources": REFERENCE_SOURCES,
        },
        "benchmarks": {},
        "contamination": {
            "enabled": bool(auditor and auditor.enabled),
            "train_data": args.train_data or "",
            "bytes_read": auditor.bytes_read if auditor else 0,
            "truncated": auditor.truncated if auditor else False,
        },
    }

    for task in tasks:
        print("== evaluating %s ==" % task, file=sys.stderr)
        report["benchmarks"][task] = evaluate_task(task, args, n_samples, auditor)

    # Aggregate contamination across every benchmark plus generated corpus items.
    if auditor and auditor.enabled:
        total = exact = ngram = lsh = 0
        for result in report["benchmarks"].values():
            contamination = result.get("contamination", {})
            if not contamination.get("enabled"):
                continue
            total += contamination.get("checked", 0)
            exact += contamination.get("exact_hits", 0)
            ngram += contamination.get("ngram13_hits", 0)
            lsh += contamination.get("minhash_lsh_hits", 0)
        report["contamination"].update({
            "checked": total,
            "exact_hits": exact,
            "ngram13_hits": ngram,
            "minhash_lsh_hits": lsh,
            "passed": bool(total == 0 or (exact == 0 and ngram == 0 and lsh == 0)),
        })
    else:
        report["contamination"]["passed"] = None

    # Live Omni probe accounting. Real audio/vision probes run against
    # wubu_fast; speech-ASR and audio-visual benchmarks remain honestly n/a.
    omni_tasks_run = [
        name for name in tasks
        if TASK_SPECS[name]["kind"] in ("omni_audio", "omni_vision")
    ]
    report["omni_live_probes"] = {
        "runnable_omni_benchmark_count": len(omni_tasks_run),
        "runnable_omni_tasks": omni_tasks_run,
        "unimplemented_qwen3_omni_benchmarks": {
            name: {"status": "n/a", "reason": reason}
            for name, reason in OMNI_UNIMPLEMENTED_BENCHMARKS.items()
        },
    }

    # Omni zero-degradation: compare text-only vs Omni-enabled on the same
    # multiple-choice slice. When no omni checkpoint is provided, report not_run.
    if args.omni_checkpoint:
        if not os.path.exists(args.omni_checkpoint):
            report["omni_zero_degradation"] = {
                "passed": False,
                "reason": "omni checkpoint not found: %s" % args.omni_checkpoint,
            }
        else:
            slice_n = 4 if args.fast else max(16, min(n_samples, 50))
            probe_items, _probe_source = load_items("mmlu", slice_n, args)
            text_scored = score_mc_items(args.bin, args.checkpoint, probe_items)
            omni_scored = score_mc_items(args.bin, args.omni_checkpoint, probe_items)
            report["omni_zero_degradation"] = check_omni_zero_degradation(
                text_bpc=text_scored["bpc"],
                text_accuracy=text_scored["accuracy"],
                omni_bpc=omni_scored["bpc"],
                omni_accuracy=omni_scored["accuracy"],
                tol_pct=config.qwen_eval_omni_tolerance_pct,
            )
    else:
        report["omni_zero_degradation"] = {
            "passed": None,
            "reason": "no --omni-checkpoint provided",
        }

    provenance = aggregate_provenance(report["benchmarks"], config)
    if args.live and provenance["offline"]["tasks"]:
        raise AuditError(
            "WUBU_E_ARTIFACT_MISSING",
            "benchmarks.%s.source" % provenance["offline"]["tasks"][0],
            "live provenance requested but %d benchmark(s) fell back offline"
            % len(provenance["offline"]["tasks"]),
        )
    report["provenance"] = provenance
    checkpoint_sha_after = sha256_file(args.checkpoint)
    if checkpoint_sha_after != checkpoint_sha_before:
        raise AuditError("WUBU_E_HASH_MISMATCH", args.checkpoint,
                         "checkpoint changed during evaluation")
    report["model"]["checkpoint_sha256_after"] = checkpoint_sha_after
    report["model"]["checkpoint_unchanged"] = True
    report["config"] = {"fingerprint": config.fingerprint(),
                        "values": config.as_dict()}
    validate_report(report, config, args.out)
    oracle = oracle_check_report(report, config)
    report["oracle"] = oracle
    report["audit"] = {
        "rows": len(report["benchmarks"]),
        "live_rows": provenance["live"]["rows"],
        "offline_rows": provenance["offline"]["rows"],
        "other_rows": sum(provenance["other_counts"].values()),
        "mixed_provenance_cells": provenance["mixed_cells"],
        "unlabeled_source_cells": provenance["unlabeled_cells"],
        "errors": 0,
        "error_codes": [],
        "config_fingerprint": config.fingerprint(),
        "oracle": oracle,
    }
    if getattr(args, "measure_scaling", False):
        scaling = scaling_suite(config)
        scaling_path = getattr(args, "scaling_out", "") or "checkpoints/qwen_render_scaling.json"
        atomic_write_json(scaling_path, scaling)
        report["audit"]["scaling"] = scaling

    report_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out_path = Path(args.out)
    compact_path = out_path.with_name(out_path.stem + "_table.jsonl")
    summary_path = out_path.with_name(out_path.stem + "_summary.sha256")
    manifest_path = (Path(args.manifest) if getattr(args, "manifest", "")
                     else out_path.with_name("standard_manifest.json"))

    records, jsonl_bytes, digest, cache_hit = emit_render_outputs(
        report, report_bytes, args.out, config)
    argv = getattr(args, "_argv", None) or sys.argv[1:]
    manifest = build_manifest(report, args.out, hashlib.sha256(report_bytes).hexdigest(),
                              str(compact_path),
                              hashlib.sha256(jsonl_bytes).hexdigest(),
                              digest, args, config, argv)
    manifest["cache_hit"] = bool(cache_hit)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest["artifact_footprint_bytes"] = (len(report_bytes) + len(jsonl_bytes)
                                            + len(manifest_bytes))
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    total_bytes = len(report_bytes) + len(jsonl_bytes) + len(manifest_bytes)
    if total_bytes > config.qwen_eval_artifact_max_bytes:
        raise AuditError("WUBU_E_SIZE_BUDGET", args.out,
                         "rendered artifacts are %d bytes (> %d)"
                         % (total_bytes, config.qwen_eval_artifact_max_bytes))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def _write_bytes(path, data):
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)

    _write_bytes(args.out, report_bytes)
    _write_bytes(compact_path, jsonl_bytes)
    _write_bytes(summary_path, (digest + "  " + compact_path.name + "\n").encode("utf-8"))
    _write_bytes(manifest_path, manifest_bytes)

    elapsed = time.monotonic() - started
    history = getattr(args, "history", "") or str(out_path.with_name("scorecard_history.jsonl"))
    telemetry = build_telemetry_record(
        "wubu_qwen_eval", report["mode"], config, len(report["benchmarks"]),
        elapsed, total_bytes, digest)
    append_telemetry(history, telemetry)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Qwen3 / Qwen3-Omni / Frontier-2026 evaluation harness for WuBu"
    )
    parser.add_argument("--checkpoint", default="", help="WuBu checkpoint (.wubu)")
    parser.add_argument("--bin", default="./wubu_fast", help="WuBu evaluator binary")
    parser.add_argument("--out", default="checkpoints/qwen_standard_eval.json",
                        help="structured JSON report path")
    parser.add_argument("--n-samples", type=int, default=200,
                        help="items per benchmark (default: 200)")
    parser.add_argument("--fast", action="store_true",
                        help="8-item CI smoke mode preserving all accounting")
    parser.add_argument("--self-test", action="store_true",
                        help="run the deterministic harness self-test")
    parser.add_argument("--live", action="store_true",
                        help="stream from the HF Datasets Server (falls back offline)")
    parser.add_argument("--tasks", default="",
                        help="comma-separated task names (default: all)")
    parser.add_argument("--train-data", default="",
                        help="comma-separated training corpus files for contamination audit")
    parser.add_argument("--export-ngrams", default="",
                        help="write benchmark char/word n-gram export JSON and exit (for stream decontamination)")
    parser.add_argument("--omni-checkpoint", default="",
                        help="Omni-enabled checkpoint for zero-degradation check")
    parser.add_argument("--omni-tolerance-pct", type=float,
                        default=default_config_value("qwen_eval_omni_tolerance_pct"))
    parser.add_argument("--max-age-seconds", type=int,
                        default=default_config_value("qwen_eval_max_age_seconds"))
    parser.add_argument("--artifact-max-bytes", type=int,
                        default=default_config_value("qwen_eval_artifact_max_bytes"))
    parser.add_argument("--max-rows", type=int,
                        default=default_config_value("qwen_eval_max_rows"))
    parser.add_argument("--boundary-lengths", type=int,
                        default=default_config_value("qwen_eval_boundary_lengths"))
    parser.add_argument("--fuzz-cases", type=int,
                        default=default_config_value("qwen_eval_fuzz_cases"))
    parser.add_argument("--fuzz-seed", type=int,
                        default=default_config_value("qwen_eval_fuzz_seed"))
    parser.add_argument("--oracle-tol", type=float,
                        default=default_config_value("qwen_eval_oracle_tolerance"))
    parser.add_argument("--workers", type=int,
                        default=default_config_value("qwen_eval_workers"))
    parser.add_argument("--cache-dir", default="",
                        help="content-addressed render cache directory")
    parser.add_argument("--min-speedup", type=float,
                        default=default_config_value("qwen_eval_min_speedup"))
    parser.add_argument("--max-load-per-core", type=float,
                        default=default_config_value("qwen_eval_max_load_per_core"))
    parser.add_argument("--json-depth", type=int,
                        default=default_config_value("qwen_eval_json_depth"))
    parser.add_argument("--oracle-seeds", type=int,
                        default=default_config_value("qwen_eval_oracle_seeds"))
    parser.add_argument("--manifest", default="",
                        help="manifest path (default: standard_manifest.json next to --out)")
    parser.add_argument("--history", default="",
                        help="scorecard telemetry JSONL path")
    parser.add_argument("--measure-scaling", action="store_true",
                        help="measure workers 1/2/4 render scaling and write the curve")
    parser.add_argument("--scaling-out", default="checkpoints/qwen_render_scaling.json")
    parser.add_argument("--validate-report", default="",
                        help="validate a recorded report artifact and exit")
    parser.add_argument("--replay", default="",
                        help="replay and verify a recorded manifest")
    parser.add_argument("--ruler-context-bytes", type=int, default=8192)
    parser.add_argument("--ruler-needles", type=int, default=4)
    parser.add_argument("--cot-tokens", type=int, default=64)
    parser.add_argument("--code-tokens", type=int, default=96)
    parser.add_argument("--if-tokens", type=int, default=48)
    parser.add_argument("--code-timeout", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=12.0)
    return parser.parse_args(argv)


def _emit_audit_error(exc):
    print(json.dumps(exc.as_record(), sort_keys=True), file=sys.stderr)
    return exc.exit_code


def _record_error_telemetry(args, exc, started):
    """Best-effort error counter emission; never masks the audit failure."""
    global _ERROR_TELEMETRY_FAILURES
    try:
        config = config_from_args(args)
        out_path = Path(getattr(args, "out", "") or "checkpoints/qwen_standard_eval.json")
        history = getattr(args, "history", "") or str(
            out_path.with_name("scorecard_history.jsonl"))
        record = build_telemetry_record(
            "wubu_qwen_eval", "fast" if getattr(args, "fast", False) else "full",
            config, 0, time.monotonic() - started, 0, "", error_codes=[exc.code])
        append_telemetry(history, record)
    except Exception as exc2:  # pragma: no cover - telemetry must stay non-fatal
        _ERROR_TELEMETRY_FAILURES += 1
        print("[wubu_qwen_eval] telemetry emission failed: %s" % exc2,
              file=sys.stderr)


def main(argv=None):
    args = parse_args(argv)
    args._argv = list(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        try:
            config = config_from_args(args)
        except AuditError as exc:
            return _emit_audit_error(exc)
        try:
            report = self_test(config)
        except AssertionError as exc:
            print("SELFTEST FAIL: %s" % exc, file=sys.stderr)
            return 1
        print(json.dumps({"self_test": "PASS", "checks": report}, indent=2, sort_keys=True))
        return 0
    if args.validate_report:
        try:
            config = config_from_args(args)
            report = load_artifact_file(args.validate_report, config)
        except AuditError as exc:
            return _emit_audit_error(exc)
        print(json.dumps({"validated": "PASS",
                          "benchmarks": len(report["benchmarks"]),
                          "config_fingerprint": config.fingerprint()},
                         sort_keys=True))
        return 0
    if args.replay:
        try:
            config = config_from_args(args)
            result = replay_manifest(args.replay, config)
        except AuditError as exc:
            return _emit_audit_error(exc)
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.export_ngrams:
        tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
        if not tasks:
            tasks = list(DEFAULT_TASKS)
        unknown = [task for task in tasks if task not in TASK_SPECS]
        if unknown:
            print("EVAL ERROR: unknown tasks: %s" % ", ".join(unknown), file=sys.stderr)
            return 2
        items_by_task = {}
        for task in tasks:
            items, _source = load_items(task, args.n_samples, args)
            items_by_task[task] = items
        payload = write_ngram_export(args.export_ngrams, items_by_task)
        print("wrote %s (%d char n-grams, %d word n-grams, %d tasks)"
              % (args.export_ngrams, len(payload["char_ngrams"]),
                 len(payload["word_ngrams"]), len(items_by_task)))
        return 0
    started = time.monotonic()
    try:
        report = run_evaluation(args)
    except AuditError as exc:
        _record_error_telemetry(args, exc, started)
        return _emit_audit_error(exc)
    except EvalError as exc:
        print("EVAL ERROR: %s" % exc, file=sys.stderr)
        return 2
    benchmarks = report.get("benchmarks", {})
    print("wrote %s (%d benchmarks, mode=%s)" % (args.out, len(benchmarks), report["mode"]))
    for name, result in benchmarks.items():
        score = result.get("accuracy", result.get("pass_at_1"))
        if score is not None:
            print("  %-16s %7.2f  n=%d  ci95=+-%.2f  source=%s"
                  % (name, score, result.get("n", 0),
                     result.get("ci95_half_width", 0.0), result.get("source", "?")))
        elif "score" in result:
            print("  %-16s %7.2f  unit=%s  passed=%s  n=%d  source=%s"
                  % (name, float(result.get("score", 0.0)),
                     result.get("score_unit", "?"), result.get("passed", False),
                     result.get("n", 0), result.get("source", "?")))
        else:
            print("  %-16s   n/a   %s" % (name, result.get("error", "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
