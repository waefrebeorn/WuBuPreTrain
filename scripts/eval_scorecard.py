#!/usr/bin/env python3
"""Live, deterministic benchmark scorecard for WuBu.

The script streams small held-out slices from the Hugging Face Datasets Server,
scores candidate continuations with the model binary's byte-normalized
log-likelihood interface, and falls back to built-in realistic mini-probes when
the network is disabled or unavailable.
"""

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
import resource
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


TITLE = "WuBu -- Live 2026 Intelligence Standard Scorecard"
HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "WuBu-WuBu-Scorecard/1.0"
DEFAULT_BENCHMARKS = (
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "mmlu_redux",
    "gsm8k",
    "humaneval",
)
LONG_CONTEXT_BENCHMARKS = (
    "niah_single",
    "niah_multi",
    "ruler_reasoning",
    "longbench_code_math",
)
ALL_BENCHMARKS = DEFAULT_BENCHMARKS + LONG_CONTEXT_BENCHMARKS
REFERENCE_MODELS = (
    "Qwen2.5-0.5B",
    "Qwen3-0.6B",
    "Gemma 3n E4B",
    "Gemma 4 E4B",
)
MMLU_CONFIGS = (
    "college_computer_science",
    "high_school_physics",
    "elementary_mathematics",
    "world_religions",
)

# Published reference scores only. None means the benchmark was not officially
# reported for that model (shown as "-" in the table).
REFERENCE_BASELINES = {
    "Qwen2.5-0.5B": {
        "arc_easy": None,
        "arc_challenge": 35.6,
        "hellaswag": 52.1,
        "piqa": None,
        "mmlu_redux": 45.1,
        "gsm8k": 41.6,
        "humaneval": 30.5,
    },
    "Qwen3-0.6B": {
        "arc_easy": None,
        "arc_challenge": None,
        "hellaswag": None,
        "piqa": None,
        "mmlu_redux": 51.26,
        "gsm8k": 59.59,
        "humaneval": None,
    },
    "Gemma 3n E4B": {
        "arc_easy": 81.6,
        "arc_challenge": 61.6,
        "hellaswag": 78.6,
        "piqa": 81.0,
        "mmlu_redux": None,
        "gsm8k": None,
        "humaneval": 75.0,
    },
    "Gemma 4 E4B": {
        "arc_easy": None,
        "arc_challenge": None,
        "hellaswag": None,
        "piqa": None,
        "mmlu_redux": None,
        "gsm8k": None,
        "humaneval": None,
    },
}

REFERENCE_SOURCES = {
    "Qwen2.5-0.5B": {
        "url": "https://arxiv.org/abs/2412.15115",
        "setting": "pre-trained/base row in the technical report",
    },
    "Qwen3-0.6B": {
        "url": "https://arxiv.org/abs/2505.09388",
        "setting": "pre-trained/base row in the technical report",
    },
    "Gemma 3n E4B": {
        "url": "https://huggingface.co/google/gemma-3n-E4B",
        "setting": "pre-trained rows for ARC/HellaSwag/PIQA and instruct row for HumanEval",
    },
    "Gemma 4 E4B": {
        "url": "https://ai.google.dev/gemma/docs/core/model_card_4",
        "setting": "official model card; the listed benchmarks were not reported",
    },
}

MAX_PROMPT_CHARS = 6000
MAX_CHOICE_SPREAD_BYTES = 64
MAX_CONTINUATION_CHARS = 4000
SCORE_BATCH_ITEMS = 8
SCORE_BATCH_REQUESTS = 64
MAX_HTTP_BYTES = 8 * 1024 * 1024

ERROR_OK = 0
ERROR_RUNTIME = 1
ERROR_INPUT = 2
ERROR_GATE = 3
ERROR_BUDGET = 4
ERROR_MALFORMED = 5

BENCHMARK_DOMAIN_DEFAULTS = {
    "arc_easy": "knowledge",
    "arc_challenge": "knowledge",
    "hellaswag": "language",
    "piqa": "commonsense",
    "mmlu_redux": "knowledge",
    "gsm8k": "math",
    "humaneval": "code",
    "niah_single": "long_context",
    "niah_multi": "long_context",
    "ruler_reasoning": "long_context",
    "longbench_code_math": "long_context",
}

VALID_COMPARISON_METHODS = ("holm", "bonferroni", "none")
VALID_DOMAIN_WEIGHT_MODES = ("equal_domain", "sample")
VALID_CONTAMINATION_STATUSES = ("clean", "contaminated", "unknown")


class HfLoadError(RuntimeError):
    pass


class EvalError(RuntimeError):
    pass


class ScorecardError(EvalError):
    """Structured scorecard failure carrying a deterministic exit code."""

    def __init__(self, code, message, detail=None):
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.detail = dict(detail or {})

    def to_dict(self):
        return {
            "ok": False,
            "error_code": self.code,
            "error": self.message,
            "detail": self.detail,
        }


def _parse_domain_weights(spec):
    if spec is None or spec == "":
        return {}
    if isinstance(spec, dict):
        raw = dict(spec)
    else:
        raw = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ScorecardError(
                    ERROR_INPUT,
                    "invalid domain weight entry: %r" % (part,),
                    {"entry": part},
                )
            name, value = part.split("=", 1)
            name = name.strip()
            if not name:
                raise ScorecardError(ERROR_INPUT, "empty domain weight name")
            raw[name] = value.strip()
    weights = {}
    for name, value in raw.items():
        try:
            weight = float(value)
        except (TypeError, ValueError) as exc:
            raise ScorecardError(
                ERROR_INPUT, "domain weight is not numeric: %s" % name
            ) from exc
        if not math.isfinite(weight) or weight < 0.0:
            raise ScorecardError(
                ERROR_INPUT, "domain weight must be finite and non-negative: %s" % name
            )
        weights[str(name)] = weight
    if weights and sum(weights.values()) <= 0.0:
        raise ScorecardError(ERROR_INPUT, "domain weights must have a positive sum")
    return weights


@dataclass
class WuBuConfig:
    """Scorecard thresholds and runtime knobs (all config/CLI driven)."""

    confidence_level: float = 0.95
    family_alpha: float = 0.05
    multiple_comparison_method: str = "holm"
    contamination_ngram: int = 13
    max_contamination: float = 0.05
    max_contamination_ngrams: int = 200000
    domain_weights: dict = field(default_factory=dict)
    domain_weight_mode: str = "equal_domain"
    regression_tol: float = 2.0
    domain_regression_tol: float = 0.0
    budget_mb: float | None = None
    target_bpc: float | None = None
    max_artifact_mb: float = 50.0
    artifact_stream_threshold_mb: float = 4.0
    max_items: int = 100000
    min_niah_acc: float | None = None
    min_ruler_acc: float | None = None
    min_code_math_acc: float | None = None
    max_paged_recall_gap_pp: float = 50.0
    workers: int = 1
    cache_dir: str = ""
    compact_output: bool = False
    coherence_min_distinct2: float = 0.60
    coherence_min_distinct3: float = 0.75
    coherence_max_loop_rate: float = 0.10
    coherence_min_word_ratio: float = 0.60
    coherence_seed: int = 42
    niah_probe_bytes: int = 512
    niah_depths: tuple = (0.1, 0.5, 0.9)
    niah_needles: int = 4

    def validate(self):
        def _bad(message):
            raise ScorecardError(ERROR_INPUT, "invalid config: " + message)

        def _finite(name, value):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                _bad("%s must be numeric" % name)
            if not math.isfinite(float(value)):
                _bad("%s must be finite" % name)
            return float(value)

        confidence = _finite("confidence_level", self.confidence_level)
        if not 0.0 < confidence < 1.0:
            _bad("confidence_level must lie strictly inside (0, 1)")
        family_alpha = _finite("family_alpha", self.family_alpha)
        if not 0.0 < family_alpha <= 1.0:
            _bad("family_alpha must lie inside (0, 1]")
        if self.multiple_comparison_method not in VALID_COMPARISON_METHODS:
            _bad("multiple_comparison_method must be one of %s" % (VALID_COMPARISON_METHODS,))
        if not isinstance(self.contamination_ngram, int) or self.contamination_ngram < 1:
            _bad("contamination_ngram must be a positive integer")
        max_contam = _finite("max_contamination", self.max_contamination)
        if not 0.0 <= max_contam <= 1.0:
            _bad("max_contamination must lie inside [0, 1]")
        if not isinstance(self.max_contamination_ngrams, int) or self.max_contamination_ngrams < 1:
            _bad("max_contamination_ngrams must be a positive integer")
        if self.domain_weight_mode not in VALID_DOMAIN_WEIGHT_MODES:
            _bad("domain_weight_mode must be one of %s" % (VALID_DOMAIN_WEIGHT_MODES,))
        for name, value in (self.domain_weights or {}).items():
            numeric = _finite("domain_weights.%s" % name, value)
            if numeric < 0.0:
                _bad("domain_weights.%s must be non-negative" % name)
        if self.domain_weights and sum(float(v) for v in self.domain_weights.values()) <= 0.0:
            _bad("domain_weights must have a positive sum")
        if _finite("regression_tol", self.regression_tol) < 0.0:
            _bad("regression_tol must be non-negative")
        if _finite("domain_regression_tol", self.domain_regression_tol) < 0.0:
            _bad("domain_regression_tol must be non-negative")
        if self.budget_mb is not None and _finite("budget_mb", self.budget_mb) <= 0.0:
            _bad("budget_mb must be positive when set")
        if self.target_bpc is not None and _finite("target_bpc", self.target_bpc) < 0.0:
            _bad("target_bpc must be non-negative when set")
        if _finite("max_artifact_mb", self.max_artifact_mb) <= 0.0:
            _bad("max_artifact_mb must be positive")
        if _finite("artifact_stream_threshold_mb", self.artifact_stream_threshold_mb) < 0.0:
            _bad("artifact_stream_threshold_mb must be non-negative")
        if not isinstance(self.max_items, int) or self.max_items < 1:
            _bad("max_items must be a positive integer")
        for name in ("min_niah_acc", "min_ruler_acc", "min_code_math_acc"):
            value = getattr(self, name)
            if value is not None:
                numeric = _finite(name, value)
                if not 0.0 <= numeric <= 100.0:
                    _bad("%s must lie inside [0, 100]" % name)
        if _finite("max_paged_recall_gap_pp", self.max_paged_recall_gap_pp) < 0.0:
            _bad("max_paged_recall_gap_pp must be non-negative")
        if not isinstance(self.workers, int) or self.workers < 1:
            _bad("workers must be a positive integer")
        for name in (
            "coherence_min_distinct2",
            "coherence_min_distinct3",
            "coherence_max_loop_rate",
            "coherence_min_word_ratio",
        ):
            numeric = _finite(name, getattr(self, name))
            if not 0.0 <= numeric <= 1.0:
                _bad("%s must lie inside [0, 1]" % name)
        if not isinstance(self.coherence_seed, int):
            _bad("coherence_seed must be an integer")
        if not isinstance(self.niah_probe_bytes, int) or self.niah_probe_bytes < 1:
            _bad("niah_probe_bytes must be a positive integer")
        if not self.niah_depths:
            _bad("niah_depths must not be empty")
        for depth in self.niah_depths:
            numeric = _finite("niah_depths", depth)
            if not 0.0 <= numeric <= 1.0:
                _bad("niah_depths entries must lie inside [0, 1]")
        if not isinstance(self.niah_needles, int) or not 2 <= self.niah_needles <= 8:
            _bad("niah_needles must lie inside [2, 8]")
        return self

    def resolve_workers(self):
        if self.workers <= 1:
            return 1
        available = os.cpu_count() or 1
        return max(1, min(int(self.workers), available))

    def to_dict(self):
        return {
            "confidence_level": float(self.confidence_level),
            "family_alpha": float(self.family_alpha),
            "multiple_comparison_method": self.multiple_comparison_method,
            "contamination_ngram": int(self.contamination_ngram),
            "max_contamination": float(self.max_contamination),
            "max_contamination_ngrams": int(self.max_contamination_ngrams),
            "domain_weights": {str(k): float(v) for k, v in sorted((self.domain_weights or {}).items())},
            "domain_weight_mode": self.domain_weight_mode,
            "regression_tol": float(self.regression_tol),
            "domain_regression_tol": float(self.domain_regression_tol),
            "budget_mb": None if self.budget_mb is None else float(self.budget_mb),
            "target_bpc": None if self.target_bpc is None else float(self.target_bpc),
            "max_artifact_mb": float(self.max_artifact_mb),
            "artifact_stream_threshold_mb": float(self.artifact_stream_threshold_mb),
            "max_items": int(self.max_items),
            "min_niah_acc": None if self.min_niah_acc is None else float(self.min_niah_acc),
            "min_ruler_acc": None if self.min_ruler_acc is None else float(self.min_ruler_acc),
            "min_code_math_acc": None if self.min_code_math_acc is None else float(self.min_code_math_acc),
            "max_paged_recall_gap_pp": float(self.max_paged_recall_gap_pp),
            "workers": int(self.workers),
            "cache_dir": str(self.cache_dir),
            "compact_output": bool(self.compact_output),
            "coherence_min_distinct2": float(self.coherence_min_distinct2),
            "coherence_min_distinct3": float(self.coherence_min_distinct3),
            "coherence_max_loop_rate": float(self.coherence_max_loop_rate),
            "coherence_min_word_ratio": float(self.coherence_min_word_ratio),
            "coherence_seed": int(self.coherence_seed),
            "niah_probe_bytes": int(self.niah_probe_bytes),
            "niah_depths": [float(v) for v in self.niah_depths],
            "niah_needles": int(self.niah_needles),
        }

    def fingerprint(self):
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_args(cls, args):
        workers = int(getattr(args, "workers", 1))
        if workers == 0:
            workers = min(4, os.cpu_count() or 1)
        try:
            depths = _parse_niah_depths(getattr(args, "niah_depths", "0.1,0.5,0.9"))
        except (TypeError, ValueError) as exc:
            raise ScorecardError(ERROR_INPUT, str(exc)) from exc
        config = cls(
            confidence_level=float(getattr(args, "confidence_level", 0.95)),
            family_alpha=float(getattr(args, "family_alpha", 0.05)),
            multiple_comparison_method=str(getattr(args, "multiple_comparison", "holm")),
            contamination_ngram=int(getattr(args, "contamination_ngram", 13)),
            max_contamination=float(getattr(args, "max_contamination", 0.05)),
            max_contamination_ngrams=int(getattr(args, "max_contamination_ngrams", 200000)),
            domain_weights=_parse_domain_weights(getattr(args, "domain_weights", "")),
            domain_weight_mode=str(getattr(args, "domain_weight_mode", "equal_domain")),
            regression_tol=float(getattr(args, "regression_tol", 2.0)),
            domain_regression_tol=float(getattr(args, "domain_regression_tol", 0.0)),
            budget_mb=getattr(args, "budget_mb", None),
            target_bpc=getattr(args, "target_bpc", None),
            max_artifact_mb=float(getattr(args, "max_artifact_mb", 50.0)),
            artifact_stream_threshold_mb=float(
                getattr(args, "artifact_stream_threshold_mb", 4.0)
            ),
            max_items=int(getattr(args, "max_items", 100000)),
            min_niah_acc=getattr(args, "min_niah_acc", None),
            min_ruler_acc=getattr(args, "min_ruler_acc", None),
            min_code_math_acc=getattr(args, "min_code_math_acc", None),
            max_paged_recall_gap_pp=float(
                getattr(args, "max_paged_recall_gap_pp", 50.0)
            ),
            workers=workers,
            cache_dir=str(getattr(args, "cache_dir", "") or ""),
            compact_output=bool(getattr(args, "compact_output", False)),
            coherence_min_distinct2=float(getattr(args, "coherence_min_distinct2", 0.60)),
            coherence_min_distinct3=float(getattr(args, "coherence_min_distinct3", 0.75)),
            coherence_max_loop_rate=float(getattr(args, "coherence_max_loop_rate", 0.10)),
            coherence_min_word_ratio=float(getattr(args, "coherence_min_word_ratio", 0.60)),
            coherence_seed=int(getattr(args, "coherence_seed", 42)),
            niah_probe_bytes=int(getattr(args, "niah_probe_bytes", 512)),
            niah_depths=depths,
            niah_needles=int(getattr(args, "niah_needles", 4)),
        )
        if config.budget_mb is None and os.environ.get("WUBU_BUDGET_MB"):
            try:
                config.budget_mb = float(os.environ["WUBU_BUDGET_MB"])
            except ValueError as exc:
                raise ScorecardError(ERROR_INPUT, "WUBU_BUDGET_MB must be numeric") from exc
        if config.target_bpc is None and os.environ.get("WUBU_TARGET_BPC"):
            try:
                config.target_bpc = float(os.environ["WUBU_TARGET_BPC"])
            except ValueError as exc:
                raise ScorecardError(ERROR_INPUT, "WUBU_TARGET_BPC must be numeric") from exc
        return config.validate()


class ScorecardTelemetry:
    """Bounded-cardinality counters, timing and error totals for scorecard runs."""

    def __init__(self, max_keys=256):
        self.max_keys = int(max_keys)
        self._lock = threading.Lock()
        self._counters = collections.Counter()
        self._timings = collections.Counter()
        self._errors = collections.Counter()

    def reset(self):
        with self._lock:
            self._counters.clear()
            self._timings.clear()
            self._errors.clear()

    def bump(self, key, amount=1):
        with self._lock:
            if key not in self._counters and len(self._counters) >= self.max_keys:
                key = "other"
            self._counters[key] += int(amount)

    def observe_ms(self, key, elapsed_ms):
        with self._lock:
            if key not in self._timings and len(self._timings) >= self.max_keys:
                key = "other"
            self._timings[key] += float(elapsed_ms)
            self._counters["timing_calls"] += 1

    def record_error(self, key):
        with self._lock:
            if key not in self._errors and len(self._errors) >= self.max_keys:
                key = "other"
            self._errors[key] += 1

    def snapshot(self):
        with self._lock:
            counters = dict(sorted(self._counters.items()))
            timings = {k: round(v, 4) for k, v in sorted(self._timings.items())}
            errors = dict(sorted(self._errors.items()))
        return {
            "bounded": True,
            "max_keys": self.max_keys,
            "counters": counters,
            "timings_ms": timings,
            "error_totals": errors,
            "total_calls": sum(counters.values()),
            "total_errors": sum(errors.values()),
        }


_TELEMETRY = ScorecardTelemetry()


def _clip(text, limit):
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit]


def _format_number(value):
    rounded = round(value)
    if abs(value - rounded) < 1e-9:
        return str(int(rounded))
    return ("%.2f" % value).rstrip("0").rstrip(".")


def _finite_number(text):
    cleaned = str(text).rsplit("####", 1)[-1].strip().replace(",", "")
    for token in cleaned.replace("$", " ").replace("%", " ").split():
        stripped = token.strip("()[]{}:;")
        if stripped.endswith("."):
            stripped = stripped[:-1]
        try:
            value = float(stripped)
        except ValueError:
            continue
        if math.isfinite(value):
            return value
    return None


def _mc_item(prompt, choices, gold):
    return {
        "prompt": prompt,
        "choices": list(choices),
        "gold": int(gold),
        "continuation_prefix": " ",
    }


def _parse_answer_index(answer, labels=None):
    if isinstance(answer, bool):
        raise ValueError("boolean is not a valid answer index")
    if isinstance(answer, int):
        return answer
    text = str(answer).strip()
    if labels:
        label_texts = [str(label).strip() for label in labels]
        if text in label_texts:
            return label_texts.index(text)
        upper_labels = [label.upper() for label in label_texts]
        if text.upper() in upper_labels:
            return upper_labels.index(text.upper())
    if text.isdigit():
        return int(text)
    if len(text) == 1 and text.upper().isalpha():
        return ord(text.upper()) - ord("A")
    raise ValueError("Cannot interpret answer %r" % (answer,))


def _numeric_distractor_choices(gold, item_index):
    candidates = [
        gold + 1.0,
        gold - 1.0,
        gold * 2.0,
        gold + 10.0,
        max(1.0, round(gold * 0.5)),
        round(gold * 1.1),
    ]
    selected = []
    for value in candidates:
        if not math.isfinite(value):
            continue
        if any(abs(value - existing) < 1e-9 for existing in [gold] + selected):
            continue
        selected.append(value)
        if len(selected) == 3:
            break
    offset = 2
    while len(selected) < 3:
        value = gold + float(offset)
        if not any(abs(value - existing) < 1e-9 for existing in [gold] + selected):
            selected.append(value)
        offset += 1

    options = [gold] + selected
    rng = random.Random(2026000 + item_index * 1009)
    rng.shuffle(options)
    gold_index = next(i for i, value in enumerate(options) if abs(value - gold) < 1e-9)
    return [_format_number(value) for value in options], gold_index


def _make_gsm8k_item(question, answer_value, item_index):
    choices, gold_index = _numeric_distractor_choices(answer_value, item_index)
    option_lines = "\n".join(
        "%s. %s" % (chr(ord("A") + i), choice)
        for i, choice in enumerate(choices)
    )
    prompt = (
        "Question: %s\n\nChoices:\n%s\nAnswer:"
        % (str(question).strip(), option_lines)
    )
    return _mc_item(prompt, choices, gold_index)


# Operator/structure mutations used to build length-matched HumanEval
# distractors.  A one-line stub ("pass" / "raise NotImplementedError") or a
# superset of the gold (canonical + unreachable ``return None``) is either far
# outside the gold's byte-length bucket or still a correct solution, so
# byte-normalised ``mean_logp`` cannot rank those options fairly.
_HUMANEVAL_MUTATION_RULES = (
    ("<=", ">="), (">=", "<="), ("==", "!="), ("!=", "=="),
    (" + ", " - "), (" - ", " + "), (" * ", " / "), (" // ", " / "),
    (" % ", " // "), (" > ", " < "), (" < ", " > "),
    ("True", "False"), ("False", "True"),
    (" and ", " or "), (" or ", " and "),
    ("return True", "return False"), ("return False", "return True"),
    ("range(", "reversed(range("), (" +=", " -="), (" -= ", " += "),
    ("if ", "if not "), (" in ", " not in "),
    ("[:-1]", "[:-2]"), ("[-1]", "[-2]"),
    ("max(", "min("), ("min(", "max("), ("sorted(", "reversed("),
    ("None", "False"),
)

_HUMANEVAL_EARLY_EXITS = (
    "    return None\n",
    "    return 0\n",
    "    return False\n",
    "    raise NotImplementedError\n",
)


def _humaneval_distractors(canonical, item_index):
    """Return three wrong, same-structure mutations of a canonical solution.

    Distractors stay within the gold's byte-length bucket so the primary
    ``acc_norm`` score (mean log-probability per byte) compares comparable
    continuations.  A distractor is never a functionally-equivalent superset
    of the gold: ``canonical + "\\n    return None"`` is still a correct
    solution and is never emitted.
    """
    body = canonical.rstrip("\n")
    mutants = []

    def _add(candidate):
        if candidate != canonical and candidate not in mutants:
            mutants.append(candidate)

    rules = _HUMANEVAL_MUTATION_RULES
    shift = (item_index * 7) % len(rules)
    rules = rules[shift:] + rules[:shift]

    def _normalize(text):
        return text if text.endswith("\n") else text + "\n"

    for old, new in rules:
        if old in body:
            _add(_normalize(body.replace(old, new, 1)))
        if len(mutants) >= 3:
            return mutants[:3]

    # Compose two mutations for short bodies with fewer single-rule hits.
    for old, new in rules:
        if old not in body:
            continue
        once = body.replace(old, new, 1)
        for old2, new2 in rules:
            if old2 in once:
                _add(_normalize(once.replace(old2, new2, 1)))
                break
        if len(mutants) >= 3:
            return mutants[:3]

    # Degenerate bodies: prepend an early wrong exit to the canonical body so
    # every option still carries the full function body instead of a stub.
    for early in _HUMANEVAL_EARLY_EXITS:
        _add(early + body + "\n")
        if len(mutants) >= 3:
            break
    return mutants[:3]


def _convert_arc_row(row):
    choices_obj = row["choices"]
    texts = choices_obj["text"]
    labels = choices_obj.get("label", [])
    gold = _parse_answer_index(row["answerKey"], labels)
    if gold < 0 or gold >= len(texts):
        raise ValueError("ARC answer index out of range")
    prompt = "Question: %s\nAnswer:" % str(row["question"]).strip()
    return _mc_item(prompt, [str(text).strip() for text in texts], gold)


def _convert_hellaswag_row(row):
    endings = [str(ending).strip() for ending in row["endings"]]
    gold = _parse_answer_index(row["label"])
    if gold < 0 or gold >= len(endings):
        raise ValueError("HellaSwag label out of range")
    prompt = "%s\nMost plausible continuation:" % str(row["ctx"]).strip()
    return _mc_item(prompt, endings, gold)


def _convert_piqa_row(row):
    choices = [str(row["sol1"]).strip(), str(row["sol2"]).strip()]
    gold = _parse_answer_index(row["label"])
    if gold not in (0, 1):
        raise ValueError("PIQA label out of range")
    prompt = "Goal: %s\nBest solution:" % str(row["goal"]).strip()
    return _mc_item(prompt, choices, gold)


def _convert_mmlu_row(row):
    choices = [str(choice).strip() for choice in row["choices"]]
    gold = _parse_answer_index(row["answer"])
    if gold < 0 or gold >= len(choices):
        raise ValueError("MMLU answer index out of range")
    prompt = "Question: %s\nAnswer:" % str(row["question"]).strip()
    return _mc_item(prompt, choices, gold)


def _convert_gsm8k_row(row, item_index):
    answer_value = _finite_number(row["answer"])
    if answer_value is None:
        raise ValueError("GSM8K final answer is not numeric")
    return _make_gsm8k_item(row["question"], answer_value, item_index)


def _build_humaneval_items(rows):
    """Build length-matched multiple-choice items with cross-item distractors.

    The gold continuation is the canonical solution; the three distractors are
    other items' canonical solutions picked from the closest byte-length
    bucket.  Cross-item distractors do not carry the lexical prior of a
    mutated sibling (``==`` is more frequent than ``!=`` in code), so a model
    without function-specific knowledge lands near the 25% chance baseline
    instead of being biased away from the gold.
    """
    if not rows:
        return []
    golds = [str(row["canonical_solution"]) for row in rows]
    n = len(rows)
    items = []
    for index, row in enumerate(rows):
        gold = golds[index]
        pool = sorted(
            (abs(len(golds[j]) - len(gold)), j)
            for j in range(n)
            if j != index and abs(len(golds[j]) - len(gold)) <= MAX_CHOICE_SPREAD_BYTES
        )
        distractors = []
        low = high = len(gold)
        for _delta, j in pool:
            candidate = golds[j]
            if candidate == gold or candidate in distractors:
                continue
            candidate_low = min(low, len(candidate))
            candidate_high = max(high, len(candidate))
            if candidate_high - candidate_low > MAX_CHOICE_SPREAD_BYTES:
                continue
            distractors.append(candidate)
            low, high = candidate_low, candidate_high
            if len(distractors) == 3:
                break
        for fallback in _humaneval_distractors(gold, index):
            if len(distractors) >= 3:
                break
            if fallback == gold or fallback in distractors:
                continue
            candidate_low = min(low, len(fallback))
            candidate_high = max(high, len(fallback))
            if candidate_high - candidate_low > MAX_CHOICE_SPREAD_BYTES:
                continue
            distractors.append(fallback)
            low, high = candidate_low, candidate_high
        choices = [gold] + distractors[:3]
        rng = random.Random(2026123 + index * 3571)
        rng.shuffle(choices)
        gold_index = choices.index(gold)
        items.append({
            "prompt": _clip(str(row["prompt"]), MAX_PROMPT_CHARS),
            "choices": choices,
            "gold": gold_index,
            "canonical_index": gold_index,
            "continuation_prefix": "",
        })
    return items


def _convert_humaneval_row(row, item_index):
    return {
        "prompt": str(row["prompt"]).rstrip() + "\n",
        "canonical_solution": str(row["canonical_solution"]),
        "item_index": item_index,
    }


def _read_json_url(url, timeout):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_HTTP_BYTES + 1)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HfLoadError(str(exc)) from exc
    if len(raw) > MAX_HTTP_BYTES:
        raise HfLoadError("HF response exceeded the bounded memory limit")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HfLoadError("HF returned invalid JSON") from exc


def _fetch_hf_page(dataset, config, split, offset, length, timeout):
    query = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": min(max(length, 1), 100),
        }
    )
    payload = _read_json_url("%s?%s" % (HF_ROWS_ENDPOINT, query), timeout)
    if not isinstance(payload, dict):
        raise HfLoadError("HF response was not an object")
    if payload.get("error"):
        raise HfLoadError(str(payload["error"]))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise HfLoadError("HF response did not contain a rows list")
    return rows


def _collect_hf_items(dataset, config, split, target, timeout, converter):
    items = []
    offset = 0
    while len(items) < target:
        length = min(100, max(8, target - len(items)))
        rows = _fetch_hf_page(dataset, config, split, offset, length, timeout)
        if not rows:
            break
        for local_index, wrapped in enumerate(rows):
            row = wrapped.get("row", wrapped) if isinstance(wrapped, dict) else None
            if not isinstance(row, dict):
                continue
            try:
                items.append(converter(row, offset + local_index))
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if len(items) >= target:
                break
        offset += len(rows)
        if len(rows) < length:
            break
    return items[:target]


def _load_live_mmlu(n_samples, timeout):
    per_config = max(4, int(math.ceil(n_samples / float(len(MMLU_CONFIGS)))))
    buckets = []
    for config in MMLU_CONFIGS:
        bucket = _collect_hf_items(
            "edinburgh-dawg/mmlu-redux-2.0",
            config,
            "test",
            per_config,
            timeout,
            lambda row, _index: _convert_mmlu_row(row),
        )
        if not bucket:
            raise HfLoadError("MMLU-redux config %s returned no rows" % config)
        buckets.append(bucket)
    items = []
    cursor = 0
    while len(items) < n_samples:
        added = False
        for bucket in buckets:
            if cursor < len(bucket):
                items.append(bucket[cursor])
                added = True
                if len(items) >= n_samples:
                    break
        if not added:
            break
        cursor += 1
    return items


def _load_live_items(name, n_samples, timeout):
    if name in ("arc_easy", "arc_challenge"):
        config = "ARC-Easy" if name == "arc_easy" else "ARC-Challenge"
        return _collect_hf_items(
            "allenai/ai2_arc",
            config,
            "test",
            n_samples,
            timeout,
            lambda row, _index: _convert_arc_row(row),
        )
    if name == "hellaswag":
        return _collect_hf_items(
            "Rowan/hellaswag",
            "default",
            "validation",
            n_samples,
            timeout,
            lambda row, _index: _convert_hellaswag_row(row),
        )
    if name == "piqa":
        return _collect_hf_items(
            "baber/piqa",
            "default",
            "validation",
            n_samples,
            timeout,
            lambda row, _index: _convert_piqa_row(row),
        )
    if name == "mmlu_redux":
        return _load_live_mmlu(n_samples, timeout)
    if name == "gsm8k":
        return _collect_hf_items(
            "openai/gsm8k",
            "main",
            "test",
            n_samples,
            timeout,
            _convert_gsm8k_row,
        )
    if name == "humaneval":
        raw_items = _collect_hf_items(
            "openai/openai_humaneval",
            "openai_humaneval",
            "test",
            n_samples,
            timeout,
            _convert_humaneval_row,
        )
        return _build_humaneval_items(raw_items)
    if name == "niah_single":
        return _offline_niah_single_items()
    if name == "niah_multi":
        return _offline_niah_multi_items()
    if name == "ruler_reasoning":
        return _offline_ruler_reasoning_items()
    if name == "longbench_code_math":
        return _offline_longbench_code_math_items()
    raise ValueError("unknown benchmark %s" % name)


def _offline_mc_rows():
    return {
        "arc_easy": [
            ("Which planet is known as the Red Planet?", ["Venus", "Mars", "Jupiter", "Mercury"], 1),
            ("What is the chemical symbol for water?", ["H2O", "CO2", "O2", "NaCl"], 0),
            ("Which organ pumps blood through the human body?", ["Heart", "Liver", "Lungs", "Kidney"], 0),
            ("What force keeps planets in orbit around the Sun?", ["Gravity", "Magnetism", "Friction", "Electric force"], 0),
            ("Which gas do plants absorb from the air for photosynthesis?", ["Carbon dioxide", "Oxygen", "Nitrogen", "Helium"], 0),
            ("What is the largest ocean on Earth?", ["Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Arctic Ocean"], 0),
            ("Which solid becomes liquid water at 0 degrees Celsius under standard pressure?", ["Ice", "Salt", "Iron", "Glass"], 0),
            ("Which unit measures electric current?", ["Ampere", "Volt", "Ohm", "Watt"], 0),
        ],
        "arc_challenge": [
            ("A sealed balloon expands when warmed. Which statement best explains the expansion?", ["The gas particles move faster and exert greater pressure.", "The balloon material gains mass.", "The gas particles disappear.", "The outside air pushes the balloon inward."], 0),
            ("Why does salt lower the freezing point of water?", ["Salt ions interfere with the organized ice crystal structure.", "Salt raises the temperature of the water.", "Salt removes heat from the water.", "Salt turns water into a gas."], 0),
            ("Why does a metal spoon feel colder than a wooden spoon at room temperature?", ["Metal conducts heat away from the hand more quickly.", "Metal has a lower temperature than wood.", "Wood generates heat.", "Metal contains more air."], 0),
            ("Why does the Moon always show roughly the same face to Earth?", ["Its rotation period equals its orbital period.", "It does not rotate.", "Earth rotates around the Moon.", "The Moon has no gravity."], 0),
            ("A bacterial population becomes resistant after repeated antibiotic use. Which explanation is best?", ["Resistant individuals survive and reproduce more often.", "Bacteria learn to avoid the drug during their lifetime.", "Antibiotics make bacteria stronger by design.", "All bacteria become resistant at the same instant."], 0),
            ("Two sound waves arrive in phase and produce a louder sound. This is an example of:", ["constructive interference", "destructive interference", "refraction", "polarization"], 0),
            ("Why are fossil fuels classified as nonrenewable?", ["They form over millions of years and are consumed faster than they are replaced.", "They cannot be burned.", "They are made from living plants each year.", "They exist only in the atmosphere."], 0),
            ("A passenger lurches forward when a bus stops suddenly. Which principle explains this?", ["inertia", "gravity", "buoyancy", "diffraction"], 0),
        ],
        "hellaswag": [
            ("A woman places a pot of water on the stove and turns on the burner. After a few minutes, she", ["adds pasta to the boiling water.", "puts the pot in the refrigerator.", "turns off the lights and leaves.", "paints the stove blue."], 0),
            ("A gardener plants tomato seeds in small pots and waters them daily. A week later, the gardener", ["sees tiny green seedlings emerge.", "finds a bicycle in the pots.", "freezes the seeds in a block of ice.", "replaces the soil with sand."], 0),
            ("A cyclist approaches a red traffic light and squeezes the brakes. The bicycle", ["slows to a stop before the intersection.", "accelerates into the intersection.", "turns into a boat.", "rolls backward up a hill."], 0),
            ("A man picks up a guitar, tunes the strings, and places his fingers on the frets. He then", ["strums a chord.", "waters the guitar.", "puts it in the dishwasher.", "cuts the strings with scissors."], 0),
            ("A dog hears the doorbell and runs toward the hallway. When the owner opens the door, the dog", ["wags its tail and greets them.", "hides under the stove.", "starts reading a book.", "turns off the porch light."], 0),
            ("A student sharpens a pencil and opens a notebook to the homework page. The student", ["begins writing down the answers.", "puts the pencil in the freezer.", "closes the notebook and starts cooking.", "throws the notebook outside."], 0),
            ("A cook cracks an egg into a hot frying pan. The egg white", ["begins to set around the yolk.", "freezes into ice cubes.", "turns into flour.", "jumps out of the pan."], 0),
            ("A librarian slides a returned book onto the shelf and turns to the cart. She", ["pushes the cart down the aisle.", "puts the cart in the swimming pool.", "climbs the bookshelf.", "turns the book into a computer."], 0),
        ],
        "piqa": [
            ("How do you keep a pot from boiling over on a stove?", ["Reduce the heat and stir the liquid.", "Seal the pot and shake it."], 0),
            ("How should you safely remove a hot baking tray from an oven?", ["Use dry oven mitts and pull the rack out slowly.", "Grab the tray with a wet dish towel."], 0),
            ("What is a good way to store leftover soup?", ["Cool it and place it in a sealed container in the refrigerator.", "Leave it uncovered on the counter overnight."], 0),
            ("How can you prevent a bicycle chain from rusting?", ["Keep it clean and lightly oiled.", "Cover it with table salt."], 0),
            ("How do you remove a red wine stain from a washable shirt?", ["Blot it and wash it promptly with suitable detergent.", "Rub it with melted butter and leave it in sunlight."], 0),
            ("What should you do before drilling a hole in a wall?", ["Check for hidden pipes and wires with a suitable detector.", "Fill the drill with water and run it continuously."], 0),
            ("How do you make a paper airplane fly farther?", ["Fold it symmetrically and throw it level in still air.", "Crumple it into a ball and throw it downward."], 0),
            ("What is the safest way to cross a busy street?", ["Use a crosswalk after checking that traffic has stopped.", "Run between moving cars without looking."], 0),
        ],
        "mmlu_redux": [
            ("Which data structure stores elements in first-in, first-out order?", ["Queue", "Stack", "Heap", "Trie"], 0),
            ("What is the average-case time complexity of binary search on a sorted array?", ["O(log n)", "O(n)", "O(n log n)", "O(1)"], 0),
            ("A net force of 10 N acts on a 2 kg object. What is its acceleration?", ["5 m/s^2", "20 m/s^2", "0.2 m/s^2", "12 m/s^2"], 0),
            ("Which quantity is measured in joules?", ["Energy", "Power", "Force", "Current"], 0),
            ("What is 3/4 + 1/4?", ["1", "4/8", "3/8", "2"], 0),
            ("A rectangle is 6 cm long and 4 cm wide. What is its perimeter?", ["20 cm", "24 cm", "10 cm", "12 cm"], 0),
            ("Which religion traces its origins to the teachings of Siddhartha Gautama?", ["Buddhism", "Hinduism", "Judaism", "Sikhism"], 0),
            ("What is the primary scripture of Islam called?", ["The Quran", "The Torah", "The Tripitaka", "The Bhagavad Gita"], 0),
        ],
    }


def _offline_gsm8k_rows():
    return [
        ("A bakery sells 12 cupcakes in the morning and 18 in the afternoon. How many cupcakes does it sell in total?", 30.0),
        ("Tom has 45 marbles and gives 17 to his sister. How many marbles remain?", 28.0),
        ("A box holds 6 pencils. How many pencils are in 8 boxes?", 48.0),
        ("Maya reads 15 pages per day for 7 days. How many pages does she read?", 105.0),
        ("A train travels 60 miles per hour for 3 hours. How far does it travel?", 180.0),
        ("There are 72 cookies shared equally among 9 friends. How many cookies does each friend get?", 8.0),
        ("A shirt costs 25 dollars and a hat costs 12 dollars. What is the total cost?", 37.0),
        ("A tank has 120 liters of water and 35 liters are used. How many liters remain?", 85.0),
    ]


def _offline_humaneval_rows():
    return [
        ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"", "    return a + b\n"),
        ("def is_even(n):\n    \"\"\"Return True when n is even.\"\"\"", "    return n % 2 == 0\n"),
        ("def square(n):\n    \"\"\"Return n squared.\"\"\"", "    return n * n\n"),
        ("def max_of_two(a, b):\n    \"\"\"Return the larger of a and b.\"\"\"", "    return a if a >= b else b\n"),
        ("def count_vowels(text):\n    \"\"\"Return the number of vowel characters in text.\"\"\"", "    return sum(1 for ch in text.lower() if ch in \"aeiou\")\n"),
        ("def reverse_string(text):\n    \"\"\"Return text reversed.\"\"\"", "    return text[::-1]\n"),
        ("def fahrenheit_to_celsius(f):\n    \"\"\"Convert Fahrenheit to Celsius.\"\"\"", "    return (f - 32.0) * 5.0 / 9.0\n"),
        ("def sum_list(values):\n    \"\"\"Return the sum of all values.\"\"\"", "    total = 0\n    for value in values:\n        total += value\n    return total\n"),
    ]



_HAYSTACK_VOCAB: tuple[str, ...] | None = None


def _haystack_vocabulary():
    """Return the seeded haystack word pool (never a tiny fixed sentence bank)."""
    global _HAYSTACK_VOCAB
    if _HAYSTACK_VOCAB is None:
        words = sorted(set(COMMON_ENGLISH_WORDS.split()))
        _HAYSTACK_VOCAB = tuple(w for w in words if w.isalpha() and len(w) >= 3)
    return _HAYSTACK_VOCAB


def _make_haystack_text(target_bytes, seed):
    """Seeded high-entropy haystack.

    It draws from the embedded English lexicon with per-sentence length,
    punctuation and numeric-code variation.  Gate S audits the produced text
    and requires unique-5-gram >= 0.30 and gzip ratio >= 0.25 before a haystack
    is allowed to back a reported NIAH score.
    """
    rng = random.Random(seed)
    vocab = _haystack_vocabulary()
    if not vocab:
        raise EvalError("haystack vocabulary is empty")
    parts = []
    size = 0
    while size < target_bytes:
        count = rng.randint(7, 16)
        words = [vocab[rng.randrange(len(vocab))] for _ in range(count)]
        sentence = " ".join(words).capitalize()
        if rng.random() < 0.35:
            sentence += " (%d)" % rng.randint(10, 99999)
        sentence += rng.choice((".", ".", ".", "?", "!"))
        parts.append(sentence)
        size += len(sentence) + 1
    return " ".join(parts)[:target_bytes]


def _offline_niah_single_items(probe_bytes=512, depths=(0.1, 0.5, 0.9)):
    needles = [
        ("ALPHA-7391", "BETA-2048", "GAMMA-5519", "DELTA-9920"),
        ("ORION-4102", "LYRA-8831", "DRACO-1190", "VEGA-6642"),
        ("KESTREL-308", "FALCON-912", "OSPREY-445", "MERLIN-771"),
    ]
    items = []
    for idx, (gold_code, d1, d2, d3) in enumerate(needles):
        depth = depths[idx % len(depths)]
        hay = _make_haystack_text(max(128, int(probe_bytes)), 1000 + idx)
        pos = max(0, min(len(hay), int(len(hay) * depth)))
        needle = " [PASSKEY: The secret launch code for sector %d is %s.] " % (idx + 1, gold_code)
        doc = hay[:pos] + needle + hay[pos:]
        prompt = doc + "\nQuestion: What is the secret launch code for sector %d?\nAnswer:" % (idx + 1)
        item = _mc_item(prompt, [gold_code, d1, d2, d3], 0)
        item["depth"] = float(depth)
        # This probe feeds the full document to wubu_fast --eval-logprobs and
        # never evicts or reloads a page, so it carries no paged bucket.  Real
        # resident-vs-evicted recall is measured by the paged NIAH harness in
        # scripts/wubu_longctx_1m_live.py.
        items.append(item)
    return items


def _offline_niah_multi_items(probe_bytes=512, n_needles=4):
    k = max(2, min(8, int(n_needles)))
    items = []
    for trial in range(3):
        rng = random.Random(2000 + trial)
        hay = _make_haystack_text(max(160, int(probe_bytes)), 2100 + trial)
        vals = [rng.randint(10, 49) for _ in range(k)]
        total = sum(vals)
        chunks = []
        seg = max(1, len(hay) // (k + 1))
        for i, v in enumerate(vals):
            chunks.append(hay[i * seg:(i + 1) * seg])
            chunks.append(" [NEEDLE %d: key_%d = %d] " % (i + 1, i + 1, v))
        chunks.append(hay[k * seg:])
        doc = "".join(chunks)
        prompt = doc + "\nQuestion: What is the sum of all %d needle key values?\nAnswer:" % k
        choices, gold_idx = _numeric_distractor_choices(total, trial)
        items.append(_mc_item(prompt, choices, gold_idx))
    return items


def _offline_ruler_reasoning_items(probe_bytes=512):
    # RULER-style multi-hop variable tracking & aggregation over distractor context
    cases = [
        ([("x0", 14), ("x1", "x0 + 9"), ("x2", "x1 * 2")], 46),
        ([("a0", 25), ("a1", "a0 - 7"), ("a2", "a1 + 12")], 30),
        ([("v0", 8), ("v1", "v0 * 3"), ("v2", "v1 - 5")], 19),
        ([("m0", 11), ("m1", "m0 + 13"), ("m2", "m1 // 2")], 12),
    ]
    items = []
    for idx, (hops, ans) in enumerate(cases):
        hay = _make_haystack_text(max(128, int(probe_bytes)), 3000 + idx)
        seg = max(1, len(hay) // (len(hops) + 1))
        parts = []
        for i, (var, expr) in enumerate(hops):
            parts.append(hay[i * seg:(i + 1) * seg])
            parts.append(" SET %s = %s; " % (var, expr))
        parts.append(hay[len(hops) * seg:])
        prompt = "".join(parts) + "\nQuestion: After evaluating all assignments, what is the final value of %s?\nAnswer:" % hops[-1][0]
        choices, gold_idx = _numeric_distractor_choices(ans, idx + 10)
        items.append(_mc_item(prompt, choices, gold_idx))
    return items


def _offline_longbench_code_math_items(probe_bytes=512):
    # Long-context code comprehension + multi-step math synthesis
    cases = [
        (
            "def ball_norm2(xs):\n    return sum(x * x for x in xs)\n# Evaluate ball_norm2([0.5, 0.5, 0.5])",
            ["0.75", "1.50", "0.25", "1.00"],
            0,
        ),
        (
            "def basin_steps(tokens, batch, ctx):\n    return tokens // (batch * ctx)\n# Evaluate basin_steps(4096, 8, 64)",
            ["8", "16", "4", "32"],
            0,
        ),
        (
            "A model processes 3 basins: 40% web, 35% code, 25% math over 2000 steps. How many math steps?",
            ["500", "700", "800", "250"],
            0,
        ),
        (
            "def fnv_mix(a, b):\n    return (a ^ b) + 1\n# Evaluate fnv_mix(6, 3)",
            ["6", "5", "9", "4"],
            0,
        ),
    ]
    items = []
    for idx, (snippet, choices, gold) in enumerate(cases):
        hay = _make_haystack_text(max(128, int(probe_bytes)), 4000 + idx)
        prompt = hay[:len(hay) // 2] + "\n" + snippet + "\n" + hay[len(hay) // 2:] + "\nAnswer:"
        items.append(_mc_item(prompt, choices, gold))
    return items


def _offline_items(name):
    if name in _offline_mc_rows():
        rows = _offline_mc_rows()[name]
        result = []
        for question, choices, gold in rows:
            if name == "hellaswag":
                prompt = question + "\nMost plausible continuation:"
            elif name == "piqa":
                prompt = "Goal: " + question + "\nBest solution:"
            else:
                prompt = "Question: " + question + "\nAnswer:"
            result.append(_mc_item(prompt, choices, gold))
        return result
    if name == "gsm8k":
        return [
            _make_gsm8k_item(question, answer, index)
            for index, (question, answer) in enumerate(_offline_gsm8k_rows())
        ]
    if name == "humaneval":
        return _build_humaneval_items([
            {"prompt": prompt + "\n", "canonical_solution": solution}
            for prompt, solution in _offline_humaneval_rows()
        ])
    raise ValueError("unknown benchmark %s" % name)


def _load_items(name, n_samples, timeout, offline, niah_probe_bytes=512, niah_depths=(0.1, 0.5, 0.9), niah_needles=4):
    if name == "niah_single":
        return _offline_niah_single_items(probe_bytes=niah_probe_bytes, depths=niah_depths)[:n_samples], "synthetic_2026"
    if name == "niah_multi":
        return _offline_niah_multi_items(probe_bytes=niah_probe_bytes, n_needles=niah_needles)[:n_samples], "synthetic_2026"
    if name == "ruler_reasoning":
        return _offline_ruler_reasoning_items(probe_bytes=niah_probe_bytes)[:n_samples], "synthetic_2026"
    if name == "longbench_code_math":
        return _offline_longbench_code_math_items(probe_bytes=niah_probe_bytes)[:n_samples], "synthetic_2026"
    if offline:
        return _offline_items(name)[:n_samples], "offline_probe"
    try:
        items = _load_live_items(name, n_samples, timeout)
        if not items:
            raise HfLoadError("HF returned no usable rows")
        return items[:n_samples], "hf_live"
    except HfLoadError as exc:
        sys.stderr.write(
            "[scorecard] %s: HF unavailable (%s); using offline_probe\n"
            % (name, exc)
        )
        return _offline_items(name)[:n_samples], "offline_probe"


def _invoke_logprobs(bin_path, checkpoint, requests):
    payload = "".join(
        json.dumps(request, ensure_ascii=False) + "\n" for request in requests
    )
    command = [bin_path, "--eval-logprobs", checkpoint, "--stdin-jsonl"]
    process_timeout = max(180, 12 * 10)
    try:
        completed = subprocess.run(
            command,
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=process_timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvalError("failed to execute evaluator: %s" % exc) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise EvalError(
            "evaluator exited with status %d: %s"
            % (completed.returncode, _clip(detail, 1000))
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != len(requests):
        raise EvalError(
            "evaluator returned %d lines for %d requests"
            % (len(lines), len(requests))
        )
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
        records.append(
            {
                "sum_logp": sum_logp,
                "mean_logp": mean_logp,
                "n_bytes": max(n_bytes, 0),
            }
        )
    return records


def _evaluate_items(bin_path, checkpoint, items, contamination_flags=None, config=None):
    started = time.monotonic()
    _TELEMETRY.bump("evaluate_items_calls")
    if config is not None:
        _enforce_capacity(len(items), config)
    if not items:
        raise ScorecardError(ERROR_INPUT, "cannot score an empty benchmark slice")
    if contamination_flags is not None and len(contamination_flags) != len(items):
        raise ScorecardError(
            ERROR_INPUT,
            "contamination flags are unaligned with benchmark items",
            {"flags": len(contamination_flags), "items": len(items)},
        )

    outcomes = []
    for chunk_index, chunk in enumerate(_chunk_sequence(items, SCORE_BATCH_ITEMS)):
        requests = []
        owners = []
        for local_index, item in enumerate(chunk):
            prefix = item.get("continuation_prefix", " ")
            for choice_index, choice in enumerate(item["choices"]):
                requests.append(
                    {
                        "prompt": _clip(item["prompt"], MAX_PROMPT_CHARS),
                        "continuation": _clip(
                            prefix + str(choice), MAX_CONTINUATION_CHARS
                        ),
                    }
                )
                owners.append((local_index, choice_index))

        records = []
        for request_start in range(0, len(requests), SCORE_BATCH_REQUESTS):
            request_end = min(
                len(requests), request_start + SCORE_BATCH_REQUESTS
            )
            records.extend(
                _invoke_logprobs(
                    bin_path,
                    checkpoint,
                    requests[request_start:request_end],
                )
            )

        by_item = {}
        for owner, record in zip(owners, records):
            by_item.setdefault(owner[0], []).append((owner[1], record))

        for local_index, item in enumerate(chunk):
            choice_records = by_item[local_index]
            if len(choice_records) != len(item["choices"]):
                raise ScorecardError(
                    ERROR_RUNTIME,
                    "internal choice count mismatch in batch %d" % chunk_index,
                )
            choice_records.sort(key=lambda pair: pair[0])
            raw_records = [record for _choice_index, record in choice_records]
            best_norm = max(
                range(len(raw_records)),
                key=lambda index: (
                    raw_records[index]["mean_logp"],
                    raw_records[index]["sum_logp"],
                ),
            )
            best_raw = max(
                range(len(raw_records)),
                key=lambda index: raw_records[index]["sum_logp"],
            )
            canonical_value = None
            if "canonical_index" in item:
                canonical_record = raw_records[item["canonical_index"]]
                n_bytes = canonical_record["n_bytes"]
                if n_bytes > 0:
                    canonical_value = (
                        -canonical_record["sum_logp"]
                        / (float(n_bytes) * math.log(2.0))
                    )
            outcomes.append(
                {
                    "correct_norm": best_norm == item["gold"],
                    "correct_raw": best_raw == item["gold"],
                    "random_baseline": 100.0 / float(len(item["choices"])),
                    "bucket": item.get("bucket"),
                    "canonical_bpc": canonical_value,
                }
            )

    result = _aggregate_outcomes(outcomes, contamination_flags=contamination_flags)
    _TELEMETRY.observe_ms("evaluate_items_ms", (time.monotonic() - started) * 1000.0)
    return result


def _parse_niah_depths(value):
    """Parse --niah-depths (comma string or iterable) into a validated tuple."""
    if isinstance(value, (tuple, list)):
        raw = list(value)
    else:
        raw = [part.strip() for part in str(value).split(",") if part.strip()]
    if not raw:
        raise ValueError("--niah-depths must list at least one depth in [0, 1]")
    depths = []
    for part in raw:
        depth = float(part)
        if not 0.0 <= depth <= 1.0:
            raise ValueError("--niah-depths entries must lie within [0, 1]")
        depths.append(depth)
    return tuple(depths)


def _evaluate_benchmark(name, args, config=None, train_ngram_set=None):
    started = time.monotonic()
    _TELEMETRY.bump("benchmark_eval_calls")
    if config is None:
        config = WuBuConfig.from_args(args)
    items, source = _load_items(
        name,
        args.n_samples,
        args.timeout,
        args.offline,
        niah_probe_bytes=args.niah_probe_bytes,
        niah_depths=_parse_niah_depths(args.niah_depths),
        niah_needles=args.niah_needles,
    )
    _enforce_capacity(len(items), config)
    contamination_flags = None
    if train_ngram_set is not None:
        contamination_flags = _item_contamination_flags(
            items, train_ngram_set, config.contamination_ngram
        )
    metrics = _evaluate_items(
        args.bin,
        args.checkpoint,
        items,
        contamination_flags=contamination_flags,
        config=config,
    )
    metrics.update(
        {
            "n_samples": len(items),
            "n": len(items),
            "source": source,
            "domain": _benchmark_domain(name),
            "elapsed_sec": round(time.monotonic() - started, 4),
        }
    )
    interval = _wilson_interval(
        metrics["acc_norm"],
        metrics["n_samples"],
        confidence_level=config.confidence_level,
    )
    if not interval["ok"]:
        raise ScorecardError(interval["error_code"], interval["error"])
    metrics["ci95_low"] = interval["low"]
    metrics["ci95_high"] = interval["high"]
    metrics["ci95_half_width"] = interval["half_width"]
    metrics["ci95_alpha"] = interval["alpha"]
    metrics["ci95_method"] = "unadjusted"
    metrics["ci95_family_size"] = 1
    metrics["ci95_confidence"] = interval["confidence"]
    _TELEMETRY.observe_ms("benchmark_eval_ms", (time.monotonic() - started) * 1000.0)
    return metrics


def _peak_rss_mb():
    """Current process peak RSS in MiB (VmHWM when available, else getrusage)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 4)
    except (OSError, ValueError, IndexError):
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 4)


def _child_peak_rss_mb():
    """Peak RSS of reaped evaluator children in MiB."""
    return round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 4)


def _checkpoint_kv_budget(checkpoint):
    """Measure the retained KV cache budget from the checkpoint's self-describing config."""
    budget = {
        "source": None,
        "retained_kv_bytes": None,
        "retained_kv_mb": None,
        "ctx_len": None,
        "n_layers": None,
        "d_model": None,
        "error": None,
    }
    tool = Path(__file__).resolve().parent / "wubu_ckpt_tool.py"
    if not tool.is_file():
        budget["error"] = "wubu_ckpt_tool.py not found"
        return budget
    try:
        completed = subprocess.run(
            [sys.executable, str(tool), "inspect", str(checkpoint), "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        budget["error"] = "inspect failed: %s" % exc
        return budget
    if completed.returncode != 0:
        budget["error"] = "inspect rc=%d" % completed.returncode
        return budget
    try:
        info = json.loads(completed.stdout)
        cfg = info["kv"]
        n_layers = int(cfg["n_layers"])
        d_model = int(cfg["d_model"])
        ctx_len = int(cfg["ctx_len"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        budget["error"] = "inspect payload unusable: %s" % exc
        return budget
    if n_layers <= 0 or d_model <= 0 or ctx_len <= 0:
        budget["error"] = "checkpoint geometry is non-positive"
        return budget
    retained_bytes = 2 * n_layers * ctx_len * d_model * 4
    budget.update({
        "source": "wubu_ckpt_tool.py inspect",
        "retained_kv_bytes": retained_bytes,
        "retained_kv_mb": round(retained_bytes / (1024.0 * 1024.0), 6),
        "ctx_len": ctx_len,
        "n_layers": n_layers,
        "d_model": d_model,
    })
    return budget


def _find_non_finite_paths(value, prefix=""):
    bad = []
    if isinstance(value, dict):
        for key in sorted(value):
            child = "%s.%s" % (prefix, key) if prefix else str(key)
            bad.extend(_find_non_finite_paths(value[key], child))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            bad.extend(_find_non_finite_paths(item, "%s[%d]" % (prefix, index)))
    elif isinstance(value, float) and not math.isfinite(value):
        bad.append(prefix)
    return bad


def _validate_benchmark_row(name, row):
    errors = []
    if not isinstance(row, dict):
        return ["benchmarks.%s must be an object" % name]
    required = (
        "n_samples",
        "acc_norm",
        "acc_raw",
        "random_baseline",
        "ci95_low",
        "ci95_high",
        "ci95_half_width",
        "source",
        "contamination_status",
        "composition",
        "domain",
        "domain_weight",
    )
    for key in required:
        if key not in row:
            errors.append("benchmarks.%s.%s missing" % (name, key))
    if errors:
        return errors
    if not isinstance(row["n_samples"], int) or row["n_samples"] <= 0:
        errors.append("benchmarks.%s.n_samples must be a positive integer" % name)
    for key in (
        "acc_norm",
        "acc_raw",
        "random_baseline",
        "ci95_low",
        "ci95_high",
        "ci95_half_width",
        "domain_weight",
    ):
        value = row.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            errors.append("benchmarks.%s.%s must be finite numeric" % (name, key))
    if not errors:
        if not 0.0 <= row["acc_norm"] <= 100.0:
            errors.append("benchmarks.%s.acc_norm outside [0, 100]" % name)
        if not 0.0 <= row["ci95_low"] <= row["ci95_high"] <= 100.0:
            errors.append("benchmarks.%s CI bounds are invalid" % name)
        if row["ci95_low"] - 0.05 > row["acc_norm"] or row["acc_norm"] > row["ci95_high"] + 0.05:
            errors.append("benchmarks.%s accuracy lies outside its CI" % name)
        if row["ci95_half_width"] < 0.0:
            errors.append("benchmarks.%s negative CI half width" % name)
        if not 0.0 <= row["domain_weight"] <= 1.0:
            errors.append("benchmarks.%s.domain_weight outside [0, 1]" % name)
    if not isinstance(row["source"], str) or not row["source"]:
        errors.append("benchmarks.%s.source must be a non-empty string" % name)
    if row["contamination_status"] not in VALID_CONTAMINATION_STATUSES:
        errors.append("benchmarks.%s.contamination_status invalid" % name)
    composition = row["composition"]
    if not isinstance(composition, dict):
        errors.append("benchmarks.%s.composition must be an object" % name)
    else:
        for key in ("domain_share", "benchmark_share"):
            value = composition.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                errors.append("benchmarks.%s.composition.%s invalid" % (name, key))
    return errors


def _validate_scorecard_schema(scorecard, require_digest=False):
    if not isinstance(scorecard, dict):
        return False, ["scorecard must be a JSON object"], ERROR_MALFORMED
    errors = []
    for key in ("title", "benchmarks", "macro_average"):
        if key not in scorecard:
            errors.append("top-level key missing: %s" % key)
    benchmarks = scorecard.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        errors.append("benchmarks must be a non-empty object")
    else:
        shares = []
        for name in sorted(benchmarks):
            row = benchmarks[name]
            errors.extend(_validate_benchmark_row(name, row))
            if isinstance(row, dict):
                comp = row.get("composition")
                if isinstance(comp, dict) and isinstance(comp.get("benchmark_share"), (int, float)):
                    shares.append(float(comp["benchmark_share"]))
        if shares and abs(sum(shares) - 1.0) > 0.01:
            errors.append("benchmark composition shares sum to %.6f" % sum(shares))
    macro = scorecard.get("macro_average")
    if not isinstance(macro, dict):
        errors.append("macro_average must be an object")
    else:
        for key in ("acc_norm", "acc_raw", "random_baseline"):
            value = macro.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                errors.append("macro_average.%s must be finite numeric" % key)
    if errors:
        return False, errors, ERROR_MALFORMED
    non_finite = _find_non_finite_paths(scorecard)
    if non_finite:
        return (
            False,
            ["non-finite values at %s" % path for path in non_finite[:20]],
            ERROR_MALFORMED,
        )
    if require_digest:
        digest = scorecard.get("summary_digest")
        if not isinstance(digest, str) or len(digest) != 64:
            return False, ["summary_digest missing or malformed"], ERROR_MALFORMED
        expected = _compute_summary_digest(scorecard)
        if digest != expected:
            return (
                False,
                ["summary_digest mismatch: %s != %s" % (digest, expected)],
                ERROR_MALFORMED,
            )
    return True, [], ERROR_OK


def _load_json_strict(path):
    target = Path(path)
    if not target.is_file():
        raise ScorecardError(ERROR_INPUT, "artifact not found: %s" % path)
    try:
        with target.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ScorecardError(
            ERROR_MALFORMED,
            "corrupted JSON artifact: %s" % path,
            {"error": str(exc)},
        ) from exc
    if not isinstance(data, dict):
        raise ScorecardError(
            ERROR_MALFORMED, "artifact must contain a JSON object: %s" % path
        )
    return data


def _canonical_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _deterministic_scorecard_core(scorecard):
    benchmarks = {}
    for name in sorted(scorecard.get("benchmarks") or {}):
        row = scorecard["benchmarks"][name]
        if not isinstance(row, dict):
            continue
        benchmarks[name] = {
            "acc_norm": round(float(row.get("acc_norm", 0.0)), 6),
            "acc_raw": round(float(row.get("acc_raw", 0.0)), 6),
            "random_baseline": round(float(row.get("random_baseline", 0.0)), 6),
            "n_samples": int(row.get("n_samples", row.get("n", 0))),
            "source": row.get("source"),
            "ci95_low": round(float(row.get("ci95_low", 0.0)), 6),
            "ci95_high": round(float(row.get("ci95_high", 0.0)), 6),
            "ci95_half_width": round(float(row.get("ci95_half_width", 0.0)), 6),
            "ci95_alpha": row.get("ci95_alpha"),
            "ci95_method": row.get("ci95_method"),
            "contamination_status": row.get("contamination_status"),
            "n_contaminated": int(row.get("n_contaminated", 0)),
            "domain": row.get("domain"),
            "domain_weight": row.get("domain_weight"),
            "composition": row.get("composition"),
            "clean_acc_norm": row.get("clean_acc_norm"),
        }
    macro = scorecard.get("macro_average") or {}
    return {
        "title": scorecard.get("title"),
        "config_fingerprint": scorecard.get("config_fingerprint"),
        "benchmarks": benchmarks,
        "macro_average": {
            "acc_norm": round(float(macro.get("acc_norm", 0.0)), 6),
            "acc_raw": round(float(macro.get("acc_raw", 0.0)), 6),
            "random_baseline": round(float(macro.get("random_baseline", 0.0)), 6),
            "weighting": macro.get("weighting"),
            "domain_composition": macro.get("domain_composition"),
        },
        "domain_bpc": scorecard.get("domain_bpc"),
        "domain_bpc_summary": scorecard.get("domain_bpc_summary"),
        "long_context_gate": scorecard.get("long_context_gate"),
        "budget_gate": scorecard.get("budget_gate"),
        "domain_regression_gate": scorecard.get("domain_regression_gate"),
        "contamination": scorecard.get("contamination"),
        "coherence_summary": (
            _compact_coherence(scorecard.get("coherence"))
            if isinstance(scorecard.get("coherence"), dict)
            else None
        ),
    }


def _compute_summary_digest(scorecard):
    payload = _canonical_json(_deterministic_scorecard_core(scorecard))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _CountingWriter:
    def __init__(self):
        self.size = 0

    def write(self, text):
        self.size += len(text.encode("utf-8"))
        return len(text)


def _serialized_json_size(data, compact=False):
    writer = _CountingWriter()
    if compact:
        json.dump(data, writer, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    else:
        json.dump(data, writer, sort_keys=True, indent=2, ensure_ascii=False)
    return writer.size + 1


def _hash_file_stream(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def _fast_file_fingerprint(path):
    target = Path(path)
    if not target.is_file():
        return {"path": str(path), "exists": False, "bytes": None, "mtime_ns": None}
    stat = target.stat()
    digest = hashlib.sha256()
    sample = 1 << 20
    with target.open("rb") as handle:
        digest.update(handle.read(sample))
        if stat.st_size > sample:
            handle.seek(max(0, stat.st_size - sample))
            digest.update(handle.read(sample))
    return {
        "path": str(path),
        "exists": True,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sample_sha256": digest.hexdigest(),
    }


def _environment_metadata():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
    }


def _collect_gate_results(scorecard):
    gates = {}
    long_context = scorecard.get("long_context_gate")
    if isinstance(long_context, dict):
        gates["long_context"] = {
            "passed": bool(long_context.get("passed")),
            "failures": list(long_context.get("failures") or []),
        }
    budget = scorecard.get("budget_gate")
    if isinstance(budget, dict):
        gates["budget"] = {
            "passed": bool(budget.get("passed")),
            "failures": list(budget.get("failures") or []),
        }
    domain_reg = scorecard.get("domain_regression_gate")
    if isinstance(domain_reg, dict):
        gates["domain_regression"] = {
            "passed": bool(domain_reg.get("passed")),
            "failures": list(domain_reg.get("failures") or []),
        }
    contamination = scorecard.get("contamination")
    if isinstance(contamination, dict):
        gates["contamination"] = {
            "passed": bool(contamination.get("passed", True)),
            "overlap_ratio": contamination.get("overlap_ratio"),
        }
    coherence = scorecard.get("coherence")
    if isinstance(coherence, dict) and isinstance(coherence.get("gate"), dict):
        gates["coherence"] = {
            "passed": bool(coherence["gate"].get("passed")),
            "failures": list(coherence["gate"].get("failures") or []),
        }
    return gates


def _build_manifest(args, config, scorecard, include_snapshot=False, hashes=None):
    source_path = Path(__file__).resolve()
    source_hash = _hash_file_stream(source_path)
    if hashes is None:
        hashes = {}
        hashes["bin"] = (
            _hash_file_stream(args.bin)
            if getattr(args, "bin", "") and os.path.isfile(args.bin)
            else {"sha256": None, "bytes": None}
        )
        hashes["checkpoint"] = _fast_file_fingerprint(getattr(args, "checkpoint", ""))
    manifest = {
        "schema": "wubu_scorecard_manifest",
        "source_hash": source_hash,
        "source_path": str(source_path),
        "binary_hash": hashes["bin"],
        "checkpoint_hash": hashes["checkpoint"],
        "seeds": {
            "coherence": getattr(args, "coherence_seed", config.coherence_seed),
            "niah_depths": [float(v) for v in config.niah_depths],
            "niah_needles": config.niah_needles,
            "fuzz": 2026000,
        },
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint(),
        "environment": _environment_metadata(),
        "gate_results": _collect_gate_results(scorecard),
        "summary_digest": scorecard.get("summary_digest")
        or _compute_summary_digest(scorecard),
        "run_timestamp": scorecard.get("timestamp"),
        "output_compact": bool(
            (scorecard.get("artifact") or {}).get("compact", config.compact_output)
        ),
    }
    if include_snapshot:
        manifest["scorecard"] = scorecard
    return manifest


def _replay_from_manifest(args, config, quiet=False):
    manifest = _load_json_strict(args.replay_manifest)
    if manifest.get("schema") != "wubu_scorecard_manifest":
        raise ScorecardError(ERROR_MALFORMED, "manifest schema is not supported")
    scorecard = manifest.get("scorecard")
    if not isinstance(scorecard, dict):
        raise ScorecardError(ERROR_MALFORMED, "manifest lacks a replayable scorecard")
    ok, errors, code = _validate_scorecard_schema(scorecard, require_digest=True)
    if not ok:
        raise ScorecardError(code, "manifest scorecard schema invalid: %s" % "; ".join(errors[:5]))
    if manifest.get("summary_digest") != scorecard.get("summary_digest"):
        raise ScorecardError(ERROR_MALFORMED, "manifest summary digest mismatch")
    if args.out:
        replay_compact = bool(
            manifest.get("output_compact", config.compact_output)
        )
        _atomic_write_json(
            args.out,
            scorecard,
            compact=replay_compact,
            max_bytes=int(config.max_artifact_mb * 1024 * 1024),
        )
    gate_code = _gate_exit_code(scorecard)
    if not quiet:
        print(json.dumps({
            "replay": "PASS",
            "summary_digest": scorecard.get("summary_digest"),
            "gate_exit_code": gate_code,
        }, sort_keys=True))
    return gate_code


def _gate_exit_code(scorecard):
    gates = _collect_gate_results(scorecard)
    for gate in gates.values():
        if not gate.get("passed", True):
            return ERROR_GATE
    return ERROR_OK


def _benchmark_cache_key(name, args, config):
    checkpoint_meta = _fast_file_fingerprint(args.checkpoint)
    binary_meta = _fast_file_fingerprint(args.bin)
    payload = {
        "name": name,
        "n_samples": int(args.n_samples),
        "offline": bool(args.offline),
        "niah_probe_bytes": int(config.niah_probe_bytes),
        "niah_depths": [float(v) for v in config.niah_depths],
        "niah_needles": int(config.niah_needles),
        "checkpoint": checkpoint_meta,
        "binary": binary_meta,
        "config_fingerprint": config.fingerprint(),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _cache_file_path(config, name, key):
    if not config.cache_dir:
        return None
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return Path(config.cache_dir) / ("%s-%s.json" % (safe_name, key[:16]))


def _load_cached_metrics(path, name):
    if path is None or not Path(path).is_file():
        return None
    data = _load_json_strict(path)
    required = (
        "acc_norm",
        "acc_raw",
        "random_baseline",
        "n_samples",
        "source",
        "ci95_low",
        "ci95_high",
        "ci95_half_width",
        "contamination_status",
    )
    for key in required:
        if key not in data:
            raise ScorecardError(
                ERROR_MALFORMED,
                "cached metrics for %s miss key %s" % (name, key),
            )
    non_finite = _find_non_finite_paths(data)
    if non_finite:
        raise ScorecardError(
            ERROR_MALFORMED,
            "cached metrics for %s contain non-finite values" % name,
        )
    if data["contamination_status"] not in VALID_CONTAMINATION_STATUSES:
        raise ScorecardError(
            ERROR_MALFORMED,
            "cached metrics for %s have invalid contamination status" % name,
        )
    data["cache_hit"] = True
    return data


def _run_benchmark_task(name, args, config, train_ngram_set):
    started = time.monotonic()
    key = _benchmark_cache_key(name, args, config) if config.cache_dir else None
    cache_path = _cache_file_path(config, name, key) if key else None
    cached = _load_cached_metrics(cache_path, name)
    if cached is not None:
        _TELEMETRY.bump("cache_hits")
        _TELEMETRY.observe_ms("benchmark_wall_ms", (time.monotonic() - started) * 1000.0)
        return cached
    if config.cache_dir:
        _TELEMETRY.bump("cache_misses")
    metrics = _evaluate_benchmark(
        name, args, config=config, train_ngram_set=train_ngram_set
    )
    metrics["cache_hit"] = False
    if cache_path is not None:
        _atomic_write_json(
            cache_path,
            metrics,
            compact=True,
            max_bytes=int(config.max_artifact_mb * 1024 * 1024),
        )
    _TELEMETRY.observe_ms("benchmark_wall_ms", (time.monotonic() - started) * 1000.0)
    return metrics


def _evaluate_benchmark_family(benchmark_names, args, config, train_ngram_set=None):
    workers = config.resolve_workers()
    _TELEMETRY.bump("benchmark_family_calls")
    _TELEMETRY.bump("worker_threads", workers)
    if workers <= 1 or len(benchmark_names) <= 1:
        return {
            name: _run_benchmark_task(name, args, config, train_ngram_set)
            for name in benchmark_names
        }
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _run_benchmark_task, name, args, config, train_ngram_set
            ): name
            for name in benchmark_names
        }
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            results[name] = future.result()
    return {name: results[name] for name in benchmark_names}


def _atomic_write_json(path, data, compact=False, max_bytes=None):
    target = Path(path)
    if target.parent != Path("."):
        target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            if compact:
                json.dump(
                    data,
                    handle,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            else:
                json.dump(data, handle, sort_keys=True, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if max_bytes is not None and temporary.stat().st_size > int(max_bytes):
            raise ScorecardError(
                ERROR_BUDGET,
                "artifact size %d exceeds budget %d"
                % (temporary.stat().st_size, int(max_bytes)),
                {"bytes": temporary.stat().st_size, "budget_bytes": int(max_bytes)},
            )
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _atomic_write_jsonl(path, rows, max_bytes=None):
    target = Path(path)
    if target.parent != Path("."):
        target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    total = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                line = json.dumps(
                    row, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ) + "\n"
                total += len(line.encode("utf-8"))
                if max_bytes is not None and total > int(max_bytes):
                    raise ScorecardError(
                        ERROR_BUDGET,
                        "JSONL output exceeds artifact budget",
                        {"bytes": total, "budget_bytes": int(max_bytes)},
                    )
                handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _update_sitrep(path, scorecard):
    target = Path(path)
    if target.exists():
        merged = _load_json_strict(target)
    else:
        merged = {}
    merged["scorecard"] = {
        "timestamp": scorecard["timestamp"],
        "checkpoint": scorecard["checkpoint"],
        "macro_average": scorecard["macro_average"],
        "domain_bpc": scorecard.get("domain_bpc", {}),
        "domain_bpc_summary": scorecard.get("domain_bpc_summary", {}),
        "delta_vs_prev": scorecard.get("delta_vs_prev"),
        "peak_rss_mb": (scorecard.get("memory") or {}).get("peak_rss_mb"),
        "retained_kv_budget": (scorecard.get("memory") or {}).get("retained_kv_budget"),
        "summary_digest": scorecard.get("summary_digest"),
        "benchmarks": {
            name: {
                "acc_norm": value["acc_norm"],
                "acc_raw": value["acc_raw"],
                "n_samples": value["n_samples"],
                "source": value["source"],
                "random_baseline": value["random_baseline"],
                "ci95_low": value.get("ci95_low"),
                "ci95_high": value.get("ci95_high"),
                "ci95_half_width": value.get("ci95_half_width"),
                "contamination_status": value.get("contamination_status"),
                "composition": value.get("composition"),
                "domain": value.get("domain"),
            }
            for name, value in scorecard["benchmarks"].items()
        },
    }
    if scorecard.get("coherence"):
        merged["coherence"] = _compact_coherence(scorecard["coherence"])
    _atomic_write_json(target, merged)


def _update_sitrep_coherence(path, coherence):
    target = Path(path)
    merged = {}
    if target.exists():
        merged = _load_json_strict(target)
    merged["coherence"] = _compact_coherence(coherence)
    _atomic_write_json(target, merged)


def _display_value(value):
    if value is None:
        return "-"
    return "%.1f" % value


def _print_scorecard(scorecard):
    benchmarks = scorecard["benchmarks"]
    headers = [
        "Benchmark",
        "WuBu (acc_norm %)",
        "Source",
        "N",
        "Random",
    ] + list(REFERENCE_MODELS)
    rows = []
    for name, metrics in benchmarks.items():
        row = [
            name,
            _display_value(metrics["acc_norm"]),
            metrics["source"],
            str(metrics["n_samples"]),
            _display_value(metrics["random_baseline"]),
        ]
        for model in REFERENCE_MODELS:
            row.append(
                _display_value(REFERENCE_BASELINES[model].get(name))
            )
        rows.append(row)

    macro = scorecard["macro_average"]
    macro_row = [
        "MACRO AVERAGE",
        _display_value(macro["acc_norm"]),
        (next(iter({v["source"] for v in benchmarks.values()})) if len({v["source"] for v in benchmarks.values()}) == 1 else "mixed"),
        str(sum(value["n_samples"] for value in benchmarks.values())),
        _display_value(macro["random_baseline"]),
    ] + ["-"] * len(REFERENCE_MODELS)
    rows.append(macro_row)
    widths = [
        max([len(headers[index])] + [len(row[index]) for row in rows])
        for index in range(len(headers))
    ]

    def render(row):
        return "  ".join(
            cell.ljust(widths[index]) if index < 3 else cell.rjust(widths[index])
            for index, cell in enumerate(row)
        )

    print(TITLE)
    print("")
    print(render(headers))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(render(row))
    print("")
    print(
        "Published references use official model cards/reports; '-' means "
        "the benchmark was not officially reported."
    )
    print(
        "Qwen references are base/pre-trained rows; Gemma 3n uses its "
        "official PT/IT rows as reported."
    )
    if "canonical_bpc" in benchmarks.get("humaneval", {}):
        print(
            "HumanEval canonical-solution BPC: %.4f"
            % benchmarks["humaneval"]["canonical_bpc"]
        )



def _normal_ppf(probability):
    if not 0.0 < float(probability) < 1.0:
        raise ScorecardError(
            ERROR_INPUT, "normal probability must lie strictly inside (0, 1)"
        )
    return statistics.NormalDist().inv_cdf(float(probability))


def _wilson_interval(acc_pct, n_samples, confidence_level=0.95, alpha=None,
                     z=None, method="none", family_size=1):
    """Return a structured Wilson score interval with explicit fallbacks."""
    _TELEMETRY.bump("wilson_interval_calls")
    try:
        acc_value = float(acc_pct)
        n_value = int(n_samples)
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error_code": ERROR_MALFORMED,
            "error": "invalid accuracy or sample count",
            "low": 0.0,
            "high": 0.0,
            "half_width": 0.0,
            "scalar_fallback": True,
        }
    if not math.isfinite(acc_value):
        return {
            "ok": False,
            "error_code": ERROR_MALFORMED,
            "error": "non-finite accuracy metric",
            "low": 0.0,
            "high": 0.0,
            "half_width": 0.0,
            "scalar_fallback": True,
        }
    if n_value <= 0:
        return {
            "ok": True,
            "error_code": ERROR_OK,
            "low": 0.0,
            "high": 0.0,
            "half_width": 0.0,
            "n": 0,
            "confidence": float(confidence_level),
            "alpha": 1.0,
            "z": 0.0,
            "method": method,
            "family_size": int(family_size),
            "scalar_fallback": True,
        }
    alpha_value = (1.0 - float(confidence_level)) if alpha is None else float(alpha)
    if not 0.0 < alpha_value < 1.0:
        return {
            "ok": False,
            "error_code": ERROR_INPUT,
            "error": "alpha must lie strictly inside (0, 1)",
            "low": 0.0,
            "high": 0.0,
            "half_width": 0.0,
            "scalar_fallback": True,
        }
    try:
        z_value = float(z) if z is not None else _normal_ppf(1.0 - alpha_value / 2.0)
    except ScorecardError:
        return {
            "ok": False,
            "error_code": ERROR_INPUT,
            "error": "invalid confidence level",
            "low": 0.0,
            "high": 0.0,
            "half_width": 0.0,
            "scalar_fallback": True,
        }
    p = max(0.0, min(1.0, acc_value / 100.0))
    n = float(n_value)
    z2 = z_value * z_value
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    radicand = max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n)
    half = (z_value * math.sqrt(radicand)) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    lo = round(lo, 4)
    hi = round(hi, 4)
    if lo > hi:
        lo, hi = hi, lo
    return {
        "ok": True,
        "error_code": ERROR_OK,
        "low": lo,
        "high": hi,
        "half_width": round(max(0.0, half) * 100.0, 4),
        "n": n_value,
        "confidence": round(1.0 - alpha_value, 6),
        "alpha": round(alpha_value, 8),
        "z": round(z_value, 6),
        "method": method,
        "family_size": int(family_size),
        "scalar_fallback": False,
    }


def _wilson_ci95(acc_pct, n_samples, confidence_level=0.95):
    """Return (low_pct, high_pct, half_width_pct) 95% Wilson score CI."""
    interval = _wilson_interval(
        acc_pct, n_samples, confidence_level=confidence_level
    )
    return (
        round(float(interval["low"]), 2),
        round(float(interval["high"]), 2),
        round(float(interval["half_width"]), 2),
    )


def _wilson_score_p_value(acc_pct, n_samples, null_pct=50.0):
    try:
        acc_value = float(acc_pct)
        n_value = int(n_samples)
        null_value = float(null_pct)
    except (TypeError, ValueError):
        return 1.0
    if n_value <= 0 or not math.isfinite(acc_value) or not math.isfinite(null_value):
        return 1.0
    p_hat = max(0.0, min(1.0, acc_value / 100.0))
    p0 = max(0.0, min(1.0, null_value / 100.0))
    if p0 <= 0.0 or p0 >= 1.0:
        return 1.0
    standard_error = math.sqrt(p0 * (1.0 - p0) / float(n_value))
    if standard_error <= 0.0:
        return 1.0
    z_value = abs((p_hat - p0) / standard_error)
    cdf = statistics.NormalDist().cdf(z_value)
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))


def _apply_multiple_comparison(metrics, config):
    """Adjust Wilson intervals for the benchmark family (Holm/Bonferroni/none)."""
    names = [
        name
        for name in sorted(metrics)
        if int(metrics[name].get("n_samples", 0)) > 0
        and math.isfinite(float(metrics[name].get("acc_norm", 0.0)))
    ]
    family_size = len(names)
    method = config.multiple_comparison_method
    if family_size == 0:
        return {
            "method": method,
            "family_size": 0,
            "family_alpha": config.family_alpha,
            "alphas": {},
        }
    alphas = {}
    if method == "none":
        for name in names:
            alphas[name] = max(1.0e-12, 1.0 - config.confidence_level)
    elif method == "bonferroni":
        adjusted = config.family_alpha / float(family_size)
        for name in names:
            alphas[name] = max(1.0e-12, min(1.0 - 1.0e-12, adjusted))
    elif method == "holm":
        pvalues = {
            name: _wilson_score_p_value(
                metrics[name]["acc_norm"],
                metrics[name]["n_samples"],
                metrics[name].get("random_baseline", 50.0),
            )
            for name in names
        }
        ordered = sorted(names, key=lambda name: (pvalues[name], name))
        for rank, name in enumerate(ordered):
            adjusted = config.family_alpha / float(max(1, family_size - rank))
            alphas[name] = max(1.0e-12, min(1.0 - 1.0e-12, adjusted))
    else:
        raise ScorecardError(
            ERROR_INPUT, "unknown multiple comparison method: %s" % method
        )
    for name in names:
        metric = metrics[name]
        interval = _wilson_interval(
            metric["acc_norm"],
            metric["n_samples"],
            alpha=alphas[name],
            method=method,
            family_size=family_size,
        )
        if not interval["ok"]:
            raise ScorecardError(interval["error_code"], interval["error"])
        unadjusted = _wilson_interval(
            metric["acc_norm"],
            metric["n_samples"],
            confidence_level=config.confidence_level,
            method="unadjusted",
            family_size=1,
        )
        metric["ci95_low"] = interval["low"]
        metric["ci95_high"] = interval["high"]
        metric["ci95_half_width"] = interval["half_width"]
        metric["ci95_alpha"] = interval["alpha"]
        metric["ci95_z"] = interval["z"]
        metric["ci95_method"] = method
        metric["ci95_family_size"] = family_size
        metric["ci95_confidence"] = interval["confidence"]
        metric["ci95_unadjusted_low"] = unadjusted["low"]
        metric["ci95_unadjusted_high"] = unadjusted["high"]
        metric["ci95_unadjusted_half_width"] = unadjusted["half_width"]
    _TELEMETRY.bump("multiple_comparison_calls")
    return {
        "method": method,
        "family_size": family_size,
        "family_alpha": config.family_alpha,
        "alphas": {k: round(v, 8) for k, v in sorted(alphas.items())},
    }


def _benchmark_domain(name):
    if name in BENCHMARK_DOMAIN_DEFAULTS:
        return BENCHMARK_DOMAIN_DEFAULTS[name]
    if any(prefix in name for prefix in ("niah", "ruler", "longbench")):
        return "long_context"
    return "other"


def _domain_composition(metrics, config):
    by_domain = {}
    for name in sorted(metrics):
        domain = _benchmark_domain(name)
        by_domain.setdefault(domain, []).append(name)
    raw_weights = {}
    for domain, names in by_domain.items():
        if config.domain_weights and domain in config.domain_weights:
            raw_weights[domain] = float(config.domain_weights[domain])
        elif config.domain_weight_mode == "sample":
            raw_weights[domain] = float(
                sum(max(1, int(metrics[name].get("n_samples", 0))) for name in names)
            )
        else:
            raw_weights[domain] = 1.0
    total = sum(raw_weights.values())
    if total <= 0.0:
        raise ScorecardError(ERROR_INPUT, "domain weights sum to zero")
    domains = {}
    for domain in sorted(by_domain):
        names = sorted(by_domain[domain])
        share = raw_weights[domain] / total
        per_benchmark = share / float(len(names))
        samples_in_domain = sum(
            max(0, int(metrics[name].get("n_samples", 0))) for name in names
        )
        for name in names:
            metrics[name]["domain"] = domain
            metrics[name]["domain_weight"] = round(share, 8)
            metrics[name]["composition"] = {
                "domain": domain,
                "domain_share": round(share, 8),
                "benchmark_share": round(per_benchmark, 8),
                "benchmarks_in_domain": len(names),
                "samples_in_domain": samples_in_domain,
            }
        domains[domain] = {
            "benchmarks": names,
            "n_benchmarks": len(names),
            "n_samples": samples_in_domain,
            "weight": round(raw_weights[domain], 8),
            "share": round(share, 8),
        }
    return {
        "mode": config.domain_weight_mode,
        "domains": domains,
        "total_weight": round(total, 8),
    }


def _stratified_macro(metrics, composition):
    totals = {"acc_norm": 0.0, "acc_raw": 0.0, "random_baseline": 0.0, "ci95_half_width": 0.0}
    for name in sorted(metrics):
        metric = metrics[name]
        weight = float(
            (metric.get("composition") or {}).get("benchmark_share", 0.0)
        )
        for key in totals:
            value = metric.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                totals[key] += weight * float(value)
    _TELEMETRY.bump("stratified_macro_calls")
    return {
        "acc_norm": round(totals["acc_norm"], 6),
        "acc_raw": round(totals["acc_raw"], 6),
        "random_baseline": round(totals["random_baseline"], 6),
        "ci95_half_width": round(totals["ci95_half_width"], 6),
        "n_benchmarks": len(metrics),
        "weighting": "stratified_%s" % composition["mode"],
        "domain_composition": composition["domains"],
    }


def _stratified_domain_bpc(domain_bpc, config):
    if not domain_bpc:
        return {
            "overall_bpc": None,
            "overall_ppl": None,
            "weighting": "stratified_%s" % config.domain_weight_mode,
            "domains": {},
        }
    domains = {}
    for name in sorted(domain_bpc):
        info = domain_bpc[name]
        if not isinstance(info, dict):
            raise ScorecardError(
                ERROR_MALFORMED, "domain BPC entry is not an object: %s" % name
            )
        bpc = info.get("val_bpc")
        if not isinstance(bpc, (int, float)) or not math.isfinite(float(bpc)):
            raise ScorecardError(
                ERROR_MALFORMED, "non-finite domain BPC for %s" % name
            )
        if config.domain_weights and name in config.domain_weights:
            weight = float(config.domain_weights[name])
        elif config.domain_weight_mode == "sample":
            samples = info.get("n_samples")
            if (
                isinstance(samples, (int, float))
                and not isinstance(samples, bool)
                and math.isfinite(float(samples))
                and float(samples) > 0.0
            ):
                weight = float(samples)
            else:
                weight = 1.0
        else:
            weight = 1.0
        domains[name] = {
            "val_bpc": float(bpc),
            "ppl": info.get("ppl"),
            "weight": weight,
            "samples": info.get("n_samples"),
        }
    total = sum(entry["weight"] for entry in domains.values())
    if total <= 0.0:
        raise ScorecardError(ERROR_INPUT, "domain BPC weights sum to zero")
    weighted_bpc = 0.0
    weighted_ppl = 0.0
    for name, entry in domains.items():
        share = entry["weight"] / total
        entry["share"] = round(share, 8)
        weighted_bpc += share * entry["val_bpc"]
        ppl_value = entry["ppl"]
        if ppl_value is None or not math.isfinite(float(ppl_value)):
            ppl_value = 2.0 ** entry["val_bpc"]
        weighted_ppl += share * float(ppl_value)
    _TELEMETRY.bump("stratified_domain_bpc_calls")
    return {
        "overall_bpc": round(weighted_bpc, 6),
        "overall_ppl": round(weighted_ppl, 6),
        "weighting": "stratified_%s" % config.domain_weight_mode,
        "domains": {
            name: {
                "val_bpc": round(entry["val_bpc"], 6),
                "ppl": entry["ppl"],
                "share": entry["share"],
                "samples": entry["samples"],
            }
            for name, entry in sorted(domains.items())
        },
    }


def _aggregate_outcomes(outcomes, contamination_flags=None):
    """Pure aggregation core used by _evaluate_items and oracle tests."""
    if not outcomes:
        raise ScorecardError(ERROR_INPUT, "cannot score an empty benchmark slice")
    if contamination_flags is not None:
        flags = [1 if flag else 0 for flag in contamination_flags]
        if len(flags) != len(outcomes):
            raise ScorecardError(
                ERROR_INPUT,
                "contamination flags are unaligned with benchmark outcomes",
                {"flags": len(flags), "outcomes": len(outcomes)},
            )
    else:
        flags = None
    count = len(outcomes)
    correct_norm = sum(1 for outcome in outcomes if outcome.get("correct_norm"))
    correct_raw = sum(1 for outcome in outcomes if outcome.get("correct_raw"))
    random_total = sum(float(outcome.get("random_baseline", 0.0)) for outcome in outcomes)
    canonical_bpc = [
        float(outcome["canonical_bpc"])
        for outcome in outcomes
        if outcome.get("canonical_bpc") is not None
        and math.isfinite(float(outcome["canonical_bpc"]))
    ]
    bucket_flags = {}
    for outcome in outcomes:
        bucket = outcome.get("bucket")
        if bucket:
            bucket_flags.setdefault(bucket, []).append(bool(outcome.get("correct_norm")))
    result = {
        "acc_norm": 100.0 * correct_norm / float(count),
        "acc_raw": 100.0 * correct_raw / float(count),
        "random_baseline": random_total / float(count),
        "n": count,
        "n_samples": count,
    }
    if canonical_bpc:
        result["canonical_bpc"] = sum(canonical_bpc) / float(len(canonical_bpc))
    if bucket_flags:
        def _bucket_pct(name):
            bucket = bucket_flags.get(name)
            if not bucket:
                return None
            return round(100.0 * sum(bucket) / float(len(bucket)), 4)

        result["resident_recall"] = _bucket_pct("resident")
        result["evicted_paged_recall"] = _bucket_pct("evicted_paged")
        if result["resident_recall"] is not None and result["evicted_paged_recall"] is not None:
            result["paged_recall_gap_pp"] = round(
                result["resident_recall"] - result["evicted_paged_recall"], 4
            )
    if flags is None:
        result["contamination_status"] = "unknown"
        result["n_contaminated"] = 0
        result["contamination_flags"] = []
        result["clean_acc_norm"] = None
    else:
        contaminated = sum(flags)
        result["contamination_status"] = "contaminated" if contaminated else "clean"
        result["n_contaminated"] = contaminated
        result["contamination_flags"] = flags
        clean_outcomes = [
            outcome for outcome, flag in zip(outcomes, flags) if not flag
        ]
        if clean_outcomes:
            clean_correct = sum(
                1 for outcome in clean_outcomes if outcome.get("correct_norm")
            )
            result["clean_acc_norm"] = round(
                100.0 * clean_correct / float(len(clean_outcomes)), 6
            )
        else:
            result["clean_acc_norm"] = None
    _TELEMETRY.bump("aggregate_outcomes_calls")
    return result


def _chunk_sequence(sequence, width):
    if width <= 0:
        raise ScorecardError(ERROR_INPUT, "chunk width must be positive")
    items = list(sequence)
    return [items[start:start + width] for start in range(0, len(items), width)]


def _enforce_capacity(count, config):
    if int(count) > int(config.max_items):
        raise ScorecardError(
            ERROR_BUDGET,
            "item count %d exceeds configured capacity %d"
            % (int(count), int(config.max_items)),
            {"count": int(count), "max_items": int(config.max_items)},
        )
    return int(count)


# ---------------------------------------------------------------------------
# Generation coherence & repetition regression suite
# ---------------------------------------------------------------------------

COHERENCE_PROMPTS = (
    "The capital of France is",
    "The history of the Roman Empire begins with",
    "Once upon a time, in a small village,",
    "In a shocking finding, scientists discovered that",
    "def fibonacci(n):\n",
    "Write a Python function that reverses a string:\n",
    "The quadratic formula states that x =",
    "If a train travels 60 miles in 1.5 hours, its speed is",
    "What is the derivative of x^2? The answer is",
    "The three laws of thermodynamics are",
    "The water cycle describes how",
    "A healthy breakfast typically includes",
    "In 1969, the Apollo 11 mission",
    "The Pythagorean theorem says that",
    "Photosynthesis is the process by which",
    "The largest planet in the solar system is",
    "To sort a list in Python, you can use",
    "The Declaration of Independence was signed in",
    "A binary search algorithm works by",
    "The theory of evolution by natural selection explains",
    "The chemical symbol for gold is",
    "William Shakespeare wrote many plays, including",
    "The speed of light in a vacuum is approximately",
    "In mathematics, a prime number is",
    "The Amazon rainforest is located in",
    "To calculate the area of a circle, you multiply",
    "The Great Wall of China was built to",
    "A queue is a data structure that",
    "The novel 1984 was written by",
    "DNA is structured as a",
    "The first president of the United States was",
    "An algorithm has two main complexity measures:",
    "The moon orbits the Earth once every",
    "In economics, supply and demand determine",
    "The human heart has four chambers:",
    "The factorial of 5 is",
    "A compiler translates source code into",
    "The Pacific Ocean is the largest",
    "Newton's first law of motion states that",
    "The text of the Gettysburg Address begins",
    "SQL stands for Structured Query Language and is used to",
    "The mitochondrion is often called the",
    "A neural network is a model that",
    "The French Revolution began in",
    "To convert Celsius to Fahrenheit, you",
    "The game of chess is played on a board with",
    "A haiku is a poem with",
    "The periodic table is organized by",
    "The speed limit on most US highways is",
    "The main character in Hamlet is",
)

assert len(COHERENCE_PROMPTS) == 50

# Real English lexicon for coherence scoring.  Checking ASCII letters alone
# scored gibberish like "cholesterolic metoring" as 97.8% English; scoring
# against an actual high-frequency word list makes that output score near 0.
# /usr/share/dict/words is folded in lazily when available on the host.
COMMON_ENGLISH_WORDS = """
a able about above accept according account across act action active activity actually add address administration admit adult affect after
again against age agency agent ago agree agreement ahead air all allow almost alone along already also although always among
amount analysis and animal another answer any anyone anything appear apply approach area argue arm around arrive art article as
ask assume at attack attention attorney audience author authority available avoid away baby back bad bag ball bank bar base
be beat beautiful because become bed before begin behavior behind believe benefit best better between beyond big bill billion bit
black blood blue board body book born both box boy break bring brother budget build building business but buy by
call camera campaign can cancer candidate capital car card care career carry case catch cause cell center central century certain
certainly chair challenge chance change character charge check child choice choose church citizen city civil claim class clear clearly close
coach cold collection college color come commercial common community company compare computer concern condition conference congress consider consumer contain continue
control cost could country couple course court cover create crime cultural culture cup current customer cut dark data daughter day
dead deal death debate decade decide decision deep defense degree democratic describe design despite detail determine develop development die difference
different difficult dinner direction director discover discuss disease do doctor dog door down draw dream drive drop drug during each
early east easy eat economic economy edge education effect effort eight either election else employee end energy enjoy enough enter
entire environment environmental especially establish even evening event ever every everybody everyone everything evidence exactly example executive exist expect experience
expert explain eye face fact factor fail fall family far fast father fear federal feel feeling few field fight figure
fill film final finally financial find fine finger finish fire firm first fish five floor fly focus follow food foot
for force foreign forget form former forward four free friend from front full fund future game garden gas general generation
get girl give glass go goal good government great green ground group grow growth guess gun guy hair half hand
hang happen happy hard have he head health hear heart heat heavy help her here herself high him himself his
history hit hold home hope hospital hot hotel hour house how however huge human hundred husband idea identify if image
imagine impact important improve in include including increase indeed indicate individual industry information inside instead institution interest interesting international interview
into investment involve issue it item its itself job join just keep key kid kill kind kitchen know knowledge land
language large last late later laugh law lawyer lay lead leader learn least leave left leg legal less let letter
level lie life light like likely line list little live local long look lose loss lot love low machine magazine
main maintain major make man manage management manager many market marriage material matter may maybe me mean measure media medical
meet meeting member memory mention message method middle might military million mind minute miss mission model modern moment money month
more morning most mother mouth move movement movie much music must my myself name nation national natural nature near nearly
necessary need network never new news newspaper next nice night no none nor north not note nothing notice now number
occur of off offer office officer official often oh oil ok old on once one only onto open operation opportunity
option or order organization other others our out outside over own owner page pain painting paper parent part participant particular
particularly partner party pass past patient pattern pay peace people per perform performance perhaps period person personal phone physical pick
picture piece place plan plant play player point police policy political politics popular population position positive possible power practice prepare
present president pressure pretty prevent price private probably problem process produce product production professional professor program project property protect prove
provide public pull purpose push put quality question quickly quite race radio raise range rate rather reach read ready real
reality realize really reason receive recent recently recognize record red reduce reflect region relate relationship religious remain remember remove report
represent republican require research resource respond response responsibility rest result return reveal rich right rise risk road rock role room
rule run safe same save say scene school science scientist score sea season seat second section security see seek seem
sell send senior sense series serious serve service set seven several sex sexual shake share she shoot short should shoulder
show side sign significant similar simple simply since sing single sister sit site situation six size skill skin small smile
so social society soldier some somebody someone something sometimes son song soon sort sound source south southern space speak special
specific speech spend sport spring staff stage stand standard star start state statement station stay step still stock stop store
story strategy street strong structure student study stuff style subject success successful such suddenly suffer suggest summer support sure surface
system table take talk task tax teach teacher team technology television tell ten tend term test than thank that the
their them themselves then theory there these they thing think third this those though thought thousand threat three through throughout
throw thus time to today together tonight too top total tough toward town trade traditional training travel treat treatment tree
trial trip trouble true truth try turn tv two type under understand unit until up upon us use usually value
various very victim view violence visit voice vote wait walk wall want war watch water way we weapon wear week
weight well west western what whatever when where whether which while white who whole whom whose why wide wife will
win wind window wish with within without woman wonder word work worker world worry would write writer wrong yard yeah
year yes yet you young your yourself ability absolute academic access accident accompany accomplish accurate achieve acquire additional adequate adjust
advance advantage adventure advertise advice afford afraid afternoon agenda aggressive agriculture aid aim aircraft airline airport alarm album alcohol alive
alliance allocate alter alternative amazing ambition amend ancient anger angle angry announce annual anxiety apart apartment apology apparent appeal appearance
apple appoint appreciate appropriate approval approximate architecture archive arise arrange array arrest arrival arrow aspect assembly assess assign assistance associate
association assure atmosphere attach attempt attend attitude attract attribute auction audit aunt autumn average awake award aware awful background balance
ban band bare barely barrier battery battle beach bear bearing beauty beer beginning belief belong below bent beside besides bet
bind biology birth bite bitter blanket blind block blow boat bond bone border bore borrow boss bottom bounce boundary bowl
brain branch brand brave bread breath breathe breed brief bright brilliant broad broken brown brush bubble bucket bullet bunch burden
burn burst bury bus busy butter button cabin cabinet cable cake calculate calendar camp campus cancel candle candy cap capable
capacity capture carbon careful carefully cargo carpet cast castle casual catalog category cattle ceiling celebrate ceremony chain chairman chamber champion
channel chapter characteristic charity chart chase cheap cheat cheek cheese chest chicken chip chocolate circle circuit circumstance cite classic classroom
clean clerk click client cliff climate climb clinic clock cloth clothes clothing cloud club clue cluster coal coast coat coffee
coin collapse colleague collect column combination combine comfort comfortable command comment commission commit committee commodity communicate communication compact companion comparison
compete competition complain complaint complete completely complex complicated component compose composition compound comprehensive compromise compute concept conception concert conclude conclusion
concrete conduct confidence confident confirm conflict confuse confusion connect connection conscious consensus consequence conservation conservative considerable consist consistent constant constitute
constraint construct construction consult consume contact container contemporary content contest context contract contrast contribute contribution controversy convenient convention conversation convert
convince cook cookie cool cooperate coordination cop cope copy core corner corporate corporation correct correspond corridor cottage cotton council counsel
count counter county courage cousin cow crack craft crash crazy cream creation creative creature credit crew cricket criminal crisis criteria
critic critical criticism criticize crop cross crowd crucial cruel crush cry crystal cube cure curious curriculum custom cycle dad daily
damage dance danger dangerous dare database date dawn daylight deadline deadly deaf dealer dear debt decay deck declare decline decrease
dedicate deed deeply deer defeat defend defendant defensive define definition delay deliberate delicate delicious deliver delivery democracy democrat demonstrate density
deny depart department depend dependent deposit depression derive descend description desert deserve designer desire desk desperate destroy destruction detect detective
developer device devote diabetes diagnose dialogue diamond diary dictionary diet differ difficulty dig digital dimension dining dip direct directly dirty
disability disagree disappear disappoint disaster discipline disclose discount discourse discovery discrimination dish dismiss disorder display dispute distance distant distinct distinguish
distribute distribution district disturb dive diverse diversity divide division divorce document documentary dollar domestic dominant dominate donate dose dot double
doubt dough downtown dozen draft drag drain drama dramatic drawer drawing dress drift drill drink driver drought drown drum drunk
dry due dull dumb dump dust duty dwell dynamic eager eagle ear earn earth earthquake ease easily eastern echo ecology
economist edit edition editor educate educational effective effectively efficiency efficient egg elder elderly elect electric electrical electricity electronic elegant element
elementary elephant elevator eliminate elite elsewhere email embrace emerge emergency emission emotion emotional emphasis emphasize employ employer employment empty enable
encounter encourage enemy enforce engage engine engineer engineering english enhance enormous ensure enterprise entertain enthusiasm entirely entitle entrance entry envelope
episode equal equally equation equip equipment equivalent era error escape essay essential estate estimate ethnic evaluate evaluation eventually everyday everywhere
evident evil evolution evolve exact exam examine exceed excellent except exception excess exchange excite exciting exclude exclusive excuse execute execution
exercise exhaust exhibit exhibition existence exit expand expansion expectation expense expensive experiment expertise explanation explode explore explosion export expose exposure
express expression extend extension extensive extent external extra extraordinary extreme extremely fabric facility factory faculty fade failure fair fairly faith
faithful false familiar famous fan fancy fantasy farm farmer fashion fat fatal fate fault favor favorite feasible feast feature fee
feed feedback fellow female fence festival fetch fever fiber fiction fierce fifteen fifth fifty fighter file filter finance finding fingerprint
fishing fit fitness fix flag flame flash flat flavor flee flesh flight float flood flour flow flower fluid fog fold
folk following fool football forecast forest forever forgive fork formal format formation formula fortune forty foundation founder fourth frame framework
freedom freeze frequency frequent frequently fresh friendly friendship fruit fuel fully fun fundamental funding funeral funny furniture further gain galaxy
gallery gang gap garage garlic gate gather gauge gear gender gene generally generate generator generous genetic genius genre gentle gentleman
genuine geography gesture ghost giant gift given glad glance global glove glow goat god golden golf goods govern governor grab
grace grade gradually graduate grain grand grandfather grandmother grant grass grateful grave gravity gray greatest greet grey grid grief grocery
gross guarantee guard guest guide guideline guilt guilty guitar habit habitat hall handful handle harbor hardly harm harmony harsh harvest
hat hate headache headline headquarters heal hearing heaven heel height hell hello helmet helpful herb heritage hero hers hesitate hey
hide highlight highly highway hill hint hip hire historian historic historical hole holiday hollow holy homeless honest honey honor hook
horizon horn horror horse host hostile household housing humor hunger hungry hunt hunter hurry hurt hybrid hypothesis ice icon ideal
identical identity ideology ignore ill illegal illness illustrate imagination immediate immediately immigrant immigration implement implication imply import importance impose impossible
impress impression impressive improvement impulse incentive incident income increasingly incredible independence independent index indication indicator indoor industrial inevitable infant infection
inflation influence inform informal infrastructure ingredient inhabitant inherit initial initially initiate initiative injury inner innocent innovation input inquiry insect insert
insight insist inspect inspiration inspire install instance instant institute instruction instrument insurance intact integrate integration integrity intellectual intelligence intelligent intend
intense intensity intention interaction interested internal internet interpret interpretation interrupt interval intervention intimate introduce introduction invade invasion invent invention inventory
invest investigate investigation investor invisible invite involvement iron island isolate jacket jail jar jaw jazz jeans jet jewel joint joke
journal journalist journey joy judge judgment juice jump junction junior jury justice justify keen keyboard kick killer kilometer kingdom kiss
kit knee knife knock label labor laboratory lack ladder lady lake lamp landscape lane lap largely laser latter lawn lawsuit
lazy layer leadership leaf league lean leap leather lecture legacy legend legislation legitimate lemon length lens lesson liberal liberty library
license lid lifestyle lifetime lift limb limited link lion lip liquid listen literally literary literature lively living load loan lobby
locate location lock logical lonely loop loose lord lost loud lovely lower loyal luck lucky lunch lung machinery mad magic
magnet mail mainly maintenance majority male mall mandate manner manufacturer margin marketing married marry mask massive master mate math maximum
mayor meal meaning meaningful meanwhile measurement meat mechanism medium melody melt membership mental menu merchant mercy mere merely merge merit
mess metal meter midnight mild mile milk mill mineral minimal minimum minister minor minority miracle mirror missile missing mistake mixture
mobile mode moderate modest modify module monitor mood moral moreover mortgage mostly motivate motivation motor mount mountain mouse mud multiple
multiply murder muscle museum musical musician mutual mystery myth nail naked narrative narrow native naturally navy nearby neat necessarily neck
negative negotiate negotiation neighbor neighborhood neither nerve nervous net neutral nevertheless newly nobody nod noise nonetheless normal normally northern nose
notebook notion nowhere nuclear numerous nurse nut object objective obligation observation observe obtain obvious obviously occasion occupy ocean odd offense
offensive operator opponent oppose opposite opposition orange ordinary organic organize origin original originally otherwise ought ours ourselves outcome outdoor outer
outfit output outstanding oven overall overcome overlook owe ownership pace pack package painful painter pair pale palm pan panel panic
parade parking partly passage passenger passion path pause payment peak peanut pear peasant peculiar peer penalty pencil pepper percent percentage
perception perfectly permanent permission permit personality personally perspective persuade phase phenomenon philosophy photograph photographer phrase physically physician piano pie pile
pilot pin pink pipe pitch plain plane planning plastic plate platform please pleasure plenty plot plug plus pocket poet poetry
pole polish polite politically politician poll pollution pool poor pop porch port portion portrait portray pose possess possession possibility possibly
post potato potential pound pour poverty powder powerful practical praise pray prayer precisely predict prediction prefer preference pregnancy pregnant preparation
presence presentation preserve press pretend previous previously pride priest primary principal principle print prior priority prison prisoner privacy privilege prize
procedure proceed producer productive profession profile profit progress promise promote prompt proof proper properly proportion proposal propose prospect protection protein
protest proud provider province provision psychological psychology publication publicly publish publisher punishment purchase pure pursue qualify quarter queen query quiet
quietly quit quote racial radical rail rapidly rarely rating ratio raw react reaction reader realistic rear reasonable rebel recall receipt
recipe recognition recommend recommendation recording recover recovery recruit reference reform refugee refuse regard regarding regime regional register regular regularly regulate
regulation reinforce reject relation relative relatively relax release relevant reliable relief rely remaining remark remarkable remind remote render rent repair
repeat replace reply reporter representation representative reproduce republic reputation request requirement researcher resemble reservation reserve resident resist resistance resolution resolve
resort respect respondent responsible restaurant restore restriction retain retire retirement retreat revenue reverse revise revolution reward rhythm rice rid ride
rifle ring riot ritual rival river rocket roll romantic roof root rope rose rough roughly route routine row royal rub
rural rush sacred sad safety sail sake salary sale salt sample sanction sand satellite satisfaction satisfy sauce saving scale scan
scandal scare scatter schedule scheme scholar scholarship scientific scope scream screen script secret secretary sector secure seed segment seize selection
senate senator sensitive sentence separate sequence session setting settle settlement severe shade shadow shall sharp shed sheep sheet shelf shell
shelter shift shine shirt shock shoe shopping shore shortly shot shout shower shrug shut shy sick sigh sight signal signature
significance silence silent silver similarly sin singer sink sir ski skilled skirt slave sleep slice slide slight slightly slip slope
slow smoothly snake snap soap soft software soil sole solid solution solve somehow somewhat somewhere sophisticated sorry soul soup spare
speaker specialist species specifically spell spending spin spirit spiritual split spoke sponsor spot spread square squeeze stability stable stair stake
standing statistics status steady steal steel stick stir stomach stone storage storm straight strain stranger strategic stream strength stress stretch
strike strip stroke struggle studio stupid submit subsequent substance substantial succeed successfully sudden sue sufficient sugar suggestion suit summit sun
super supporter suppose supreme surely surgery surprise surprised surround survey survival survive suspect sustain swallow swear sweep sweet swim swing
switch sympathy symptom tablespoon tactic tail tale talent tank tap tape target taste taxpayer teaching tear technical technique teen teenager
telescope temporary tendency tennis tension tent terms terrible territory terror terrorist testify testimony testing theater theme therapy therefore thick thin
thinking thirty throat ticket tide tie tight tiny tip tire tired tissue tobacco toe tomato tone tongue tool tooth topic
toss totally touch tourist tournament tower toy trace track trainer trait transfer transform transformation transition translate transportation tremendous trend tribe
trick troop truck tube tune tunnel twelve twenty twice twin typical typically ugly ultimate ultimately unable uncle undergo underground understanding
undertake unemployment unexpected unfortunately uniform union unique unite unity universal universe university unknown unless unlike unlikely unusual upcoming update upgrade
upper upset urban urge urgent usage useful user usual utility vacant vacation valley valuable van variable variety vast vegetable vehicle
venture version versus vessel veteran via victory viewer village violate violation violent virtual virtually virtue visible vision visitor visual vital
vitamin volume volunteer voter voting wage wager wagon wake wander warm warn warning wash waste wave weak weakness wealth wealthy
weather web wedding weekend weekly weigh welcome welfare wet wheel whenever whereas wherever whisper widely widespread wild willing wine wing
winner winter wipe wire wisdom wise withdraw witness wonderful wooden wool working workshop worried worth wound wrap writing yellow yesterday
yield youth zone are is was were am has had been being does did done goes went gone comes came
sees saw seen says said gets got gives gave makes made takes took taken knows knew known thinks finds found
tells told becomes became leaves felt brings brought keeps kept begins began begun runs ran writes wrote written reads speaks
spends spent sends sent builds built buys bought catches caught teaches taught understands understood wins won loses sits sat stands
stood sleeps slept wakes woke drives drove flies flew eats ate drinks drank sings sang rings rang grows grew throws
threw draws drew falls fell feels hears heard holds held hurts lets puts sets shuts cuts hits costs means meant
meets met pays paid sells sold shows showed shown steals stole sticks stuck strikes struck swears swore tears tore wears
wore algorithm amazon apollo approximately binary breakfast celsius chambers chemical chess china code compiler complexity declaration def demand derivative describes
discovered dna economics empire explains factorial fahrenheit fibonacci france french function gettysburg gold haiku hamlet healthy highways includes largest laws
limit located mathematics measures miles mitochondrion moon motion neural newton novel orbits organized pacific periodic photosynthesis planet played plays poem
prime pythagorean python quadratic queue rainforest reverses roman scientists search shakespeare shocking signed solar speed sql states string structured supply
symbol text theorem thermodynamics train translates travels united used vacuum william works x n s
quick fox cat bird actor artist banana berry bridge burger calm carrot cherry don eleven grape i lightning nine onion park pasta peach pen pizza purple rain salad sandwich silly sky smart snow subtract tall tea thirsty thunder tomorrow website
"""

_LEXICON_CACHE = None


def _load_english_lexicon():
    """Lazily build the English lexicon (embedded list + optional system dict)."""
    global _LEXICON_CACHE
    if _LEXICON_CACHE is not None:
        return _LEXICON_CACHE
    words = COMMON_ENGLISH_WORDS.split()
    lexicon = {word: rank for rank, word in enumerate(words)}
    system_words = 0
    try:
        with open("/usr/share/dict/words", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                word = line.strip().lower()
                if len(word) >= 2 and word.isalpha() and word not in lexicon:
                    lexicon[word] = len(words) + system_words
                    system_words += 1
    except OSError:
        pass
    _LEXICON_CACHE = lexicon
    return lexicon


def _english_inflection_lemma(word, lexicon):
    """Return the known lemma for a simple English inflection, else None."""
    if len(word) < 3:
        return None
    candidates = []
    if word.endswith("ies") and len(word) > 4:
        candidates.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 3:
        candidates.append(word[:-2])
    if word.endswith("s") and len(word) > 3:
        candidates.append(word[:-1])
    if word.endswith("ed") and len(word) > 3:
        candidates.append(word[:-2])
        candidates.append(word[:-1])
    if word.endswith("ing") and len(word) > 4:
        candidates.append(word[:-3])
        candidates.append(word[:-3] + "e")
    if word.endswith("ly") and len(word) > 3:
        candidates.append(word[:-2])
    if word.endswith("est") and len(word) > 4:
        candidates.append(word[:-3])
    if word.endswith("er") and len(word) > 3:
        candidates.append(word[:-2])
    for candidate in candidates:
        if candidate in lexicon:
            return candidate
    return None


_CONTRACTION_BASE = {"ca": "can", "wo": "will", "sha": "shall"}


def _english_lemma(word, lexicon):
    """Return the lexicon lemma for a word (or contraction/inflection)."""
    if word in lexicon:
        return word
    normalized = word.replace("\u2019", "'")
    if normalized.endswith("n't"):
        base = normalized[:-3]
        base = _CONTRACTION_BASE.get(base, base)
        return _english_lemma(base, lexicon)
    for suffix in ("'s", "'re", "'ve", "'ll", "'d", "'m"):
        if normalized.endswith(suffix):
            base = normalized[:-len(suffix)]
            if base:
                return _english_lemma(base, lexicon)
    return _english_inflection_lemma(normalized, lexicon)


def _lexical_analysis(text):
    """Return (english_word_ratio, printable_char_ratio, lexical_perplexity).

    The word ratio is checked against a real English lexicon (not merely an
    ASCII-letter regex), so lexical gibberish scores near zero.  Perplexity is
    a genuine unigram lexical perplexity under a Zipf distribution over that
    lexicon; invalid words hit a floor and therefore produce huge perplexity.
    """
    lexicon = _load_english_lexicon()
    words = _coherence_words(text)
    if not words:
        return 0.0, 0.0, 0.0
    harmonic = sum(1.0 / float(i + 1) for i in range(len(lexicon)))
    invalid_p = 1.0e-7
    valid = 0
    logp = 0.0
    for word in words:
        lemma = _english_lemma(word, lexicon)
        if lemma is not None:
            valid += 1
            rank = lexicon[lemma]
            p = (1.0 / float(rank + 1)) / harmonic
        else:
            p = invalid_p
        logp -= math.log(max(p, invalid_p))
    perplexity = math.exp(min(logp / float(len(words)), 50.0))
    chars = [ch for ch in text if not ch.isspace()]
    printable_chars = sum(1 for ch in chars if ch.isascii() and ch.isprintable())
    char_ratio = printable_chars / float(len(chars)) if chars else 0.0
    return valid / float(len(words)), char_ratio, perplexity


def _english_word_ratio(text):
    ratio, char_ratio, _perplexity = _lexical_analysis(text)
    return ratio, char_ratio


def _coherence_words(text):
    return re.findall(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?", text.lower())


def _ngram_distinct(words, n):
    if len(words) < n:
        return 0.0, 0, 0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / float(len(grams)), len(grams), len(set(grams))


def _fourgram_repeat_rate(words):
    if len(words) < 4:
        return 0.0, 0, 0
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    repeats = len(grams) - len(set(grams))
    return repeats / float(len(grams)), len(grams), repeats


def _sample_continuation(bin_path, checkpoint, prompt, tokens, temp, top_p, seed, timeout):
    command = [
        bin_path, "--load", checkpoint,
        "--prompt", prompt,
        "--tokens", str(tokens),
        "--temp", str(temp),
        "--top-p", str(top_p),
        "--seed", str(seed),
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=max(30, int(timeout) * 3),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvalError("coherence generation failed: %s" % exc) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise EvalError(
            "coherence generation exited %d: %s"
            % (completed.returncode, _clip(detail, 400))
        )
    text = completed.stdout
    if text.startswith(prompt):
        text = text[len(prompt):]
    return text.strip()


def run_coherence_suite(args, config=None):
    """W2500 coherence regression: 50 deterministic prompted generations."""
    if config is None:
        config = WuBuConfig.from_args(args)
    prompts = list(COHERENCE_PROMPTS[:max(1, min(len(COHERENCE_PROMPTS), args.coherence_prompts))])
    min_distinct2 = config.coherence_min_distinct2
    min_distinct3 = config.coherence_min_distinct3
    max_loop_rate = config.coherence_max_loop_rate
    min_word_ratio = config.coherence_min_word_ratio
    total_bigrams = 0
    unique_bigrams = 0
    total_trigrams = 0
    unique_trigrams = 0
    total_fourgrams = 0
    repeated_fourgrams = 0
    word_sum = 0.0
    printable_char_sum = 0.0
    perplexity_sum = 0.0
    chars = []
    samples = []
    generation_failures = 0
    failure_details = []
    started = time.monotonic()
    for idx, prompt in enumerate(prompts):
        seed = args.coherence_seed + idx
        continuation = None
        last_error = None
        for _attempt in range(3):
            try:
                continuation = _sample_continuation(
                    args.bin,
                    args.checkpoint,
                    prompt,
                    args.coherence_tokens,
                    args.coherence_temp,
                    args.coherence_top_p,
                    seed,
                    args.timeout,
                )
                break
            except EvalError as exc:
                last_error = exc
        if continuation is None:
            generation_failures += 1
            if len(failure_details) < 5:
                failure_details.append("seed=%d: %s" % (seed, _clip(str(last_error), 160)))
            continuation = ""
        words = _coherence_words(continuation)
        _d2, b_total, b_unique = _ngram_distinct(words, 2)
        _d3, t_total, t_unique = _ngram_distinct(words, 3)
        _loop, f_total, f_repeat = _fourgram_repeat_rate(words)
        word_ratio, char_ratio, lex_ppl = _lexical_analysis(continuation)
        total_bigrams += b_total
        unique_bigrams += b_unique
        total_trigrams += t_total
        unique_trigrams += t_unique
        total_fourgrams += f_total
        repeated_fourgrams += f_repeat
        word_sum += word_ratio
        printable_char_sum += char_ratio
        perplexity_sum += lex_ppl
        chars.append(len(continuation))
        if len(samples) < 8:
            samples.append({
                "prompt": prompt,
                "seed": seed,
                "continuation": _clip(continuation, 200),
            })
    n = len(prompts)
    distinct2 = unique_bigrams / float(total_bigrams) if total_bigrams else 0.0
    distinct3 = unique_trigrams / float(total_trigrams) if total_trigrams else 0.0
    loop_rate = repeated_fourgrams / float(total_fourgrams) if total_fourgrams else 0.0
    word_ratio = word_sum / n if n else 0.0
    char_ratio = printable_char_sum / n if n else 0.0
    lexicon_perplexity = perplexity_sum / n if n else 0.0
    failures = []
    if distinct2 < min_distinct2:
        failures.append("distinct_2 %.4f < %.4f" % (distinct2, min_distinct2))
    if distinct3 < min_distinct3:
        failures.append("distinct_3 %.4f < %.4f" % (distinct3, min_distinct3))
    if loop_rate > max_loop_rate:
        failures.append("fourgram_loop_rate %.4f > %.4f" % (loop_rate, max_loop_rate))
    if word_ratio < min_word_ratio:
        failures.append("english_word_ratio %.4f < %.4f" % (word_ratio, min_word_ratio))
    if generation_failures > 0:
        failures.append("generation_failures %d/%d" % (generation_failures, n))
    return {
        "suite": "coherence_%d" % n,
        "n_prompts": n,
        "tokens_per_prompt": args.coherence_tokens,
        "temperature": args.coherence_temp,
        "top_p": args.coherence_top_p,
        "generation_failures": generation_failures,
        "generation_failure_details": failure_details,
        "distinct_2": round(distinct2, 4),
        "distinct_3": round(distinct3, 4),
        "fourgram_loop_rate": round(loop_rate, 4),
        "printable_english_word_ratio": round(word_ratio, 4),
        "lexicon_word_validity": round(word_ratio, 4),
        "lexicon_perplexity": round(lexicon_perplexity, 2),
        "printable_char_ratio": round(char_ratio, 4),
        "mean_chars": round(sum(chars) / n, 1) if n else 0.0,
        "elapsed_sec": round(time.monotonic() - started, 3),
        "total_bigrams": total_bigrams,
        "total_trigrams": total_trigrams,
        "total_fourgrams": total_fourgrams,
        "thresholds": {
            "min_distinct_2": min_distinct2,
            "min_distinct_3": min_distinct3,
            "max_fourgram_loop_rate": max_loop_rate,
            "min_word_ratio": min_word_ratio,
        },
        "gate": {"passed": not failures, "failures": failures},
        "samples": samples,
    }


def _eval_domain_bpc(bin_path, ckpt_path, domain_spec, timeout):
    """W2500-2256: Evaluate per-domain val BPC/PPL via --val-domains name=path,..."""
    _TELEMETRY.bump("domain_bpc_calls")
    out = {}
    if not domain_spec:
        return out
    for part in str(domain_spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ScorecardError(
                ERROR_INPUT, "invalid --val-domains entry: %r" % (part,)
            )
        dname, dpath = part.split("=", 1)
        dname, dpath = dname.strip(), dpath.strip()
        if not dname or not dpath:
            raise ScorecardError(
                ERROR_INPUT, "invalid --val-domains entry: %r" % (part,)
            )
        if dname in out:
            raise ScorecardError(
                ERROR_INPUT, "duplicate --val-domains entry: %s" % dname
            )
        if not os.path.isfile(dpath):
            raise ScorecardError(
                ERROR_INPUT,
                "domain validation file not found: %s" % dpath,
                {"domain": dname, "path": dpath},
            )
        started = time.monotonic()
        try:
            proc = subprocess.run(
                [bin_path, "--eval", ckpt_path, "--val", dpath],
                capture_output=True,
                text=True,
                timeout=max(30, int(timeout) * 3),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ScorecardError(
                ERROR_RUNTIME,
                "domain BPC evaluation failed for %s: %s" % (dname, exc),
                {"domain": dname, "path": dpath},
            ) from exc
        txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        mb = re.search(r"BPC=(-?[0-9]+(?:\.[0-9]+)?)", txt)
        mp = re.search(r"PPL=([0-9]+(?:\.[0-9]+)?)", txt)
        if proc.returncode != 0 or not mb:
            raise ScorecardError(
                ERROR_MALFORMED,
                "domain BPC output malformed for %s (rc=%d)"
                % (dname, proc.returncode),
                {"domain": dname, "path": dpath, "rc": proc.returncode},
            )
        bpc = float(mb.group(1))
        if not math.isfinite(bpc) or bpc < 0.0:
            raise ScorecardError(
                ERROR_MALFORMED,
                "non-finite or negative domain BPC for %s" % dname,
            )
        ppl = float(mp.group(1)) if mp else None
        if ppl is not None and (not math.isfinite(ppl) or ppl < 0.0):
            raise ScorecardError(
                ERROR_MALFORMED,
                "non-finite or negative domain PPL for %s" % dname,
            )
        out[dname] = {
            "val_bpc": round(bpc, 4),
            "ppl": round(ppl, 4) if ppl is not None else None,
            "path": dpath,
            "elapsed_sec": round(time.monotonic() - started, 4),
        }
    return out


def _compute_prev_delta(prev_path, metrics, macro_average, regression_tol):
    """W2500-2255 & W2500-2377: Compare current scorecard vs previous scorecard."""
    if not prev_path or not os.path.isfile(prev_path):
        return None
    prev = _load_json_strict(prev_path)
    prev_b = prev.get("benchmarks")
    if prev_b is None:
        prev_b = {}
    if not isinstance(prev_b, dict):
        raise ScorecardError(
            ERROR_MALFORMED, "previous scorecard benchmarks must be an object"
        )
    prev_macro = (prev.get("macro_average") or {}).get("acc_norm")
    if prev_macro is not None and (
        not isinstance(prev_macro, (int, float))
        or not math.isfinite(float(prev_macro))
    ):
        raise ScorecardError(
            ERROR_MALFORMED, "previous scorecard macro accuracy is non-finite"
        )
    per_bench = {}
    for name, cur in metrics.items():
        if name in prev_b and isinstance(prev_b[name], dict):
            previous_acc = prev_b[name].get("acc_norm")
            if previous_acc is None:
                continue
            if (
                not isinstance(previous_acc, (int, float))
                or not math.isfinite(float(previous_acc))
            ):
                raise ScorecardError(
                    ERROR_MALFORMED,
                    "previous scorecard accuracy is non-finite for %s" % name,
                )
            per_bench[name] = round(cur["acc_norm"] - float(previous_acc), 2)
    delta_macro = (
        round(macro_average["acc_norm"] - float(prev_macro), 2)
        if prev_macro is not None
        else None
    )
    regressed = bool(delta_macro is not None and delta_macro < -abs(float(regression_tol)))
    return {
        "prev_checkpoint": prev.get("checkpoint"),
        "prev_timestamp": prev.get("timestamp"),
        "delta_macro_acc_norm": delta_macro,
        "per_benchmark_delta": per_bench,
        "regression_tol": float(regression_tol),
        "regressed": regressed,
    }


def _append_history_jsonl(path, scorecard):
    """W2500-2376: Append machine-readable eval history record."""
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    domain_bpc = scorecard.get("domain_bpc") or {}
    domain_summary = scorecard.get("domain_bpc_summary") or {}
    domain_vals = [
        v["val_bpc"] for v in domain_bpc.values()
        if isinstance(v, dict) and v.get("val_bpc") is not None
    ]
    if domain_summary.get("overall_bpc") is not None:
        val_bpc = domain_summary["overall_bpc"]
    else:
        val_bpc = round(sum(domain_vals) / len(domain_vals), 4) if domain_vals else _last_history_val_bpc(path)
    rec = {
        "timestamp": scorecard["timestamp"],
        "checkpoint": scorecard["checkpoint"],
        "macro_acc_norm": round(scorecard["macro_average"]["acc_norm"], 3),
        "macro_acc_raw": round(scorecard["macro_average"]["acc_raw"], 3),
        "val_bpc": val_bpc,
        "summary_digest": scorecard.get("summary_digest"),
        "config_fingerprint": scorecard.get("config_fingerprint"),
        "benchmarks": {
            k: {
                "acc_norm": round(v["acc_norm"], 2),
                "ci95_hw": v.get("ci95_half_width"),
                "ci95_low": v.get("ci95_low"),
                "ci95_high": v.get("ci95_high"),
                "n": v["n_samples"],
                "source": v.get("source"),
                "contamination_status": v.get("contamination_status"),
                "composition": v.get("composition"),
            }
            for k, v in sorted(scorecard["benchmarks"].items())
        },
        "domain_bpc": {
            k: v["val_bpc"] for k, v in sorted(domain_bpc.items())
        },
        "delta_macro": (scorecard.get("delta_vs_prev") or {}).get("delta_macro_acc_norm"),
        "telemetry": scorecard.get("telemetry") or _TELEMETRY.snapshot(),
    }
    coherence = scorecard.get("coherence")
    if coherence:
        rec["coherence"] = _compact_coherence(coherence)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def _compact_coherence(coherence):
    return {
        "suite": coherence.get("suite"),
        "n_prompts": coherence.get("n_prompts"),
        "distinct_2": coherence.get("distinct_2"),
        "distinct_3": coherence.get("distinct_3"),
        "fourgram_loop_rate": coherence.get("fourgram_loop_rate"),
        "printable_english_word_ratio": coherence.get("printable_english_word_ratio"),
        "lexicon_word_validity": coherence.get("lexicon_word_validity"),
        "lexicon_perplexity": coherence.get("lexicon_perplexity"),
        "printable_char_ratio": coherence.get("printable_char_ratio"),
        "generation_failures": coherence.get("generation_failures"),
        "gate_passed": bool((coherence.get("gate") or {}).get("passed")),
    }


def _last_history_val_bpc(path):
    """Carry forward the last healthy val_bpc so history never records null."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = [line for line in handle.read().splitlines() if line.strip()]
    except OSError:
        return None
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        value = rec.get("val_bpc")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def _append_coherence_history(path, coherence):
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": coherence.get("checkpoint"),
        "status": "coherence",
        "val_bpc": _last_history_val_bpc(path),
        "coherence": _compact_coherence(coherence),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def _positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Score a WuBu checkpoint on live and offline probes."
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--bin", default="./wubu_fast")
    parser.add_argument("--n-samples", type=_positive_int, default=None,
                        help="Samples per benchmark (default 200; --fast uses 20)")
    parser.add_argument("--fast", action="store_true",
                        help="Low-power smoke mode: n=20 per benchmark")
    parser.add_argument("--benchmarks", default="all")
    parser.add_argument("--out", default="",
                        help="Output JSON path (default checkpoints/scorecard.json)")
    parser.add_argument("--update-sitrep", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--timeout", type=_positive_int, default=12)
    parser.add_argument("--val-domains", default=None,
                        help="Comma-separated name=path validation files for per-domain BPC breakdown")
    parser.add_argument("--prev-scorecard", default=None,
                        help="Optional previous scorecard.json for regression delta (defaults to existing --out)")
    parser.add_argument("--regression-tol", type=float, default=2.0,
                        help="Macro acc_norm drop threshold (percentage points) to flag regression")
    parser.add_argument("--history-jsonl", default=None,
                        help="Append compact eval record to JSONL history file")
    parser.add_argument("--budget-mb", type=float, default=None,
                        help="W2500-2280: Max checkpoint footprint in MB (defaults to env WUBU_BUDGET_MB)")
    parser.add_argument("--target-bpc", type=float, default=None,
                        help="W2500-2280: Max allowed BPC gate (defaults to env WUBU_TARGET_BPC)")
    parser.add_argument("--domain-regression-tol", type=float, default=0.0,
                        help="W2500-2394: Max allowed relative BPC increase per domain vs prev scorecard (0 disables)")
    parser.add_argument("--check-contamination", default=None, metavar="TRAIN:VAL",
                        help="W2500-2467: Check 13-gram train/val contamination overlap fraction")
    parser.add_argument("--niah-ctx-bytes", type=int, default=1048576,
                        help="Target 2026 long-context standard in bytes (default 1M)")
    parser.add_argument("--niah-probe-bytes", type=int, default=512,
                        help="Active haystack bytes per probe item for fast eval/CI")
    parser.add_argument("--niah-depths", default="0.1,0.5,0.9",
                        help="Comma-separated needle placement depths (0..1)")
    parser.add_argument("--niah-needles", type=int, default=4,
                        help="Number of needles for niah_multi suite (2..8)")
    parser.add_argument("--max-output-budget", type=int, default=524288,
                        help="Target 2026 max output length standard (default 512K)")
    parser.add_argument("--min-niah-acc", type=float, default=None,
                        help="Optional minimum accuracy gate (%%) for niah_single/niah_multi")
    parser.add_argument("--min-ruler-acc", type=float, default=None,
                        help="Optional minimum accuracy gate (%%) for ruler_reasoning")
    parser.add_argument("--min-code-math-acc", type=float, default=None,
                        help="Optional minimum accuracy gate (%%) for longbench_code_math")
    parser.add_argument("--scorecard-md", action="store_true",
                        help="W2500-2294: emit pipe-delimited markdown scorecard table to stdout")
    parser.add_argument("--self-test", action="store_true",
                        help="Run offline self-test of 2026 NIAH/RULER/Code-Math suites and gates")
    parser.add_argument("--omni-scorecard", action="store_true",
                        help="OMNI-121: Evaluate MMMU, MathVista, Video-MME, AudioBench & DocVQA offline probes")
    parser.add_argument("--omni-self-test", action="store_true",
                        help="OMNI-121: Run the pure-stdlib Omni Intelligence Scorecard self-test")
    parser.add_argument("--max-contamination", type=float, default=0.05,
                        help="W2500-2467: Max allowed 13-gram overlap ratio before failing")
    parser.add_argument("--coherence-check", action="store_true",
                        help="Run the 50-prompt generation coherence & repetition regression suite")
    parser.add_argument("--coherence-only", action="store_true",
                        help="Run only the coherence suite (implies --coherence-check)")
    parser.add_argument("--coherence-prompts", type=int, default=len(COHERENCE_PROMPTS),
                        help="Number of deterministic coherence prompts (default 50)")
    parser.add_argument("--coherence-tokens", type=int, default=64,
                        help="Tokens generated per coherence prompt")
    parser.add_argument("--coherence-temp", type=float, default=0.8)
    parser.add_argument("--coherence-top-p", type=float, default=0.9)
    parser.add_argument("--coherence-seed", type=int, default=42)
    parser.add_argument("--coherence-min-distinct2", type=float, default=0.60)
    parser.add_argument("--coherence-min-distinct3", type=float, default=0.75)
    parser.add_argument("--coherence-max-loop-rate", type=float, default=0.10)
    parser.add_argument("--coherence-min-word-ratio", type=float, default=0.60)
    parser.add_argument("--confidence-level", type=float, default=0.95,
                        help="Nominal Wilson interval confidence level")
    parser.add_argument("--family-alpha", type=float, default=0.05,
                        help="Family-wise alpha for multiple comparison correction")
    parser.add_argument("--multiple-comparison", choices=VALID_COMPARISON_METHODS,
                        default="holm",
                        help="Multiple comparison correction method for benchmark CIs")
    parser.add_argument("--contamination-ngram", type=int, default=13,
                        help="N-gram width for contamination checks")
    parser.add_argument("--max-contamination-ngrams", type=int, default=200000,
                        help="Bounded number of n-grams scanned per artifact")
    parser.add_argument("--domain-weights", default="",
                        help="Optional domain=weight,... overrides for stratified aggregation")
    parser.add_argument("--domain-weight-mode", choices=VALID_DOMAIN_WEIGHT_MODES,
                        default="equal_domain",
                        help="Stratified domain weighting mode")
    parser.add_argument("--max-artifact-mb", type=float, default=50.0,
                        help="Maximum allowed scorecard artifact footprint in MB")
    parser.add_argument("--artifact-stream-threshold-mb", type=float, default=4.0,
                        help="Artifact size threshold above which compact streaming writes are used")
    parser.add_argument("--max-items", type=int, default=100000,
                        help="Maximum number of items accepted for a benchmark slice")
    parser.add_argument("--max-paged-recall-gap-pp", type=float, default=50.0,
                        help="Maximum allowed resident-vs-paged NIAH recall gap in percentage points")
    parser.add_argument("--workers", type=int, default=1,
                        help="Benchmark worker count (0 selects up to four local workers)")
    parser.add_argument("--cache-dir", default="",
                        help="Optional directory for content-addressed benchmark result caching")
    parser.add_argument("--compact-output", action="store_true",
                        help="Emit compact machine-readable scorecard JSON")
    parser.add_argument("--jsonl-output", default="",
                        help="Write schema-validated compact JSONL scorecard rows")
    parser.add_argument("--manifest-out", default="",
                        help="Write a replayable manifest with hashes, seeds and gate results")
    parser.add_argument("--replay-manifest", default="",
                        help="Replay a validated scorecard from an archived manifest")
    parser.add_argument("--fuzz-test", action="store_true",
                        help="Run the deterministic boundary and malformed-input fuzz corpus")
    args = parser.parse_args(argv)
    if args.n_samples is None:
        args.n_samples = 20 if args.fast else 200
    if args.coherence_only:
        args.coherence_check = True
    return args


def _iter_byte_ngrams(path, ngram, max_ngrams=None, chunk_size=1 << 20):
    if ngram <= 0:
        raise ScorecardError(ERROR_INPUT, "ngram must be positive")
    if not os.path.isfile(path):
        raise ScorecardError(ERROR_INPUT, "contamination file not found: %s" % path)
    overlap = b""
    total = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(max(chunk_size, ngram))
            if not chunk:
                break
            buffer = overlap + chunk
            limit = len(buffer) - ngram + 1
            for start in range(max(0, limit)):
                yield buffer[start:start + ngram]
                total += 1
                if max_ngrams is not None and total >= max_ngrams:
                    return
            overlap = buffer[-(ngram - 1):] if ngram > 1 else b""


def _build_ngram_set(path, ngram, max_ngrams=200000):
    grams = set()
    scanned = 0
    for gram in _iter_byte_ngrams(path, ngram, max_ngrams):
        grams.add(gram)
        scanned += 1
    return grams, scanned


def _item_contamination_flags(items, train_ngrams, ngram, max_bytes=1 << 15):
    if not train_ngrams:
        return [0 for _ in items]
    flags = []
    for item in items:
        text = str(item.get("prompt", ""))
        choices = item.get("choices") or []
        if choices:
            text += "\n" + "\n".join(str(choice) for choice in choices)
        raw = text.encode("utf-8", "ignore")[:max_bytes]
        contaminated = 0
        if len(raw) >= ngram:
            for start in range(len(raw) - ngram + 1):
                if raw[start:start + ngram] in train_ngrams:
                    contaminated = 1
                    break
        flags.append(contaminated)
    return flags


def _check_13gram_contamination(train_path, val_path, ngram=13, max_hashes=200000,
                                train_ngrams=None):
    """W2500-2467: Stream val n-grams against the bounded train n-gram set."""
    _TELEMETRY.bump("contamination_checks")
    if not os.path.isfile(train_path):
        raise ScorecardError(
            ERROR_INPUT, "train contamination file not found: %s" % train_path
        )
    if not os.path.isfile(val_path):
        raise ScorecardError(
            ERROR_INPUT, "val contamination file not found: %s" % val_path
        )
    if train_ngrams is None:
        train_grams, train_scanned = _build_ngram_set(train_path, ngram, max_hashes)
    else:
        train_grams = train_ngrams
        train_scanned = len(train_grams)
    va_total = 0
    va_hits = 0
    for gram in _iter_byte_ngrams(val_path, ngram, max_hashes):
        va_total += 1
        if gram in train_grams:
            va_hits += 1
    ratio = (va_hits / float(va_total)) if va_total > 0 else 0.0
    return {
        "train": train_path,
        "val": val_path,
        "ngram": ngram,
        "train_ngrams": train_scanned,
        "val_ngrams": va_total,
        "overlap_hits": va_hits,
        "overlap_ratio": round(ratio, 6),
        "max_ngrams": max_hashes,
        "streamed": True,
    }


def _check_domain_regression(prev_path, domain_bpc, tau):
    """W2500-2394: Per-domain regression gate against previous scorecard domain_bpc."""
    res = {"enabled": bool(tau and tau > 0.0), "tau": tau, "passed": True, "failures": []}
    if not res["enabled"] or not prev_path or not domain_bpc:
        return res
    if not os.path.isfile(prev_path):
        raise ScorecardError(
            ERROR_INPUT, "previous scorecard not found: %s" % prev_path
        )
    prev = _load_json_strict(prev_path)
    prev_dom = prev.get("domain_bpc") or {}
    if not isinstance(prev_dom, dict):
        raise ScorecardError(
            ERROR_MALFORMED, "previous scorecard domain_bpc must be an object"
        )
    for dom, cur_info in sorted(domain_bpc.items()):
        p_info = prev_dom.get(dom)
        if not isinstance(p_info, dict) or "val_bpc" not in p_info:
            continue
        best_value = p_info["val_bpc"]
        cur_value = cur_info.get("val_bpc")
        if (
            not isinstance(best_value, (int, float))
            or not math.isfinite(float(best_value))
            or not isinstance(cur_value, (int, float))
            or not math.isfinite(float(cur_value))
        ):
            raise ScorecardError(
                ERROR_MALFORMED,
                "non-finite domain BPC while checking regression for %s" % dom,
            )
        best_d = float(best_value)
        cur_d = float(cur_value)
        if cur_d > best_d * (1.0 + tau):
            res["passed"] = False
            res["failures"].append("%s: %.4f > %.4f*(1+%.3f)" % (dom, cur_d, best_d, tau))
    return res


def _selected_benchmarks(value):
    requested = [part.strip() for part in value.split(",") if part.strip()]
    if not requested or "all" in requested:
        return list(DEFAULT_BENCHMARKS)
    if "all_2026" in requested:
        return list(ALL_BENCHMARKS)
    expanded = []
    for part in requested:
        if part == "long_context":
            expanded.extend(LONG_CONTEXT_BENCHMARKS)
        else:
            expanded.append(part)
    unknown = [name for name in expanded if name not in ALL_BENCHMARKS]
    if unknown:
        raise ValueError("unknown benchmark(s): %s" % ", ".join(unknown))
    requested_set = set(expanded)
    return [name for name in ALL_BENCHMARKS if name in requested_set]


def _evaluate_long_context_gates(metrics, min_niah=None, min_ruler=None,
                                 min_code_math=None, max_paged_gap_pp=None):
    gate = {"passed": True, "failures": []}
    if min_niah is not None:
        for k in ("niah_single", "niah_multi"):
            if k in metrics and metrics[k]["acc_norm"] < min_niah:
                gate["passed"] = False
                gate["failures"].append("%s %.2f%% < %.2f%%" % (k, metrics[k]["acc_norm"], min_niah))
    if min_ruler is not None and "ruler_reasoning" in metrics:
        if metrics["ruler_reasoning"]["acc_norm"] < min_ruler:
            gate["passed"] = False
            gate["failures"].append("ruler_reasoning %.2f%% < %.2f%%" % (metrics["ruler_reasoning"]["acc_norm"], min_ruler))
    if min_code_math is not None and "longbench_code_math" in metrics:
        if metrics["longbench_code_math"]["acc_norm"] < min_code_math:
            gate["passed"] = False
            gate["failures"].append("longbench_code_math %.2f%% < %.2f%%" % (metrics["longbench_code_math"]["acc_norm"], min_code_math))
    if max_paged_gap_pp is not None:
        for name, metric in sorted(metrics.items()):
            gap = metric.get("paged_recall_gap_pp")
            if gap is not None and float(gap) > float(max_paged_gap_pp):
                gate["passed"] = False
                gate["failures"].append(
                    "%s paged recall gap %.2fpp > %.2fpp"
                    % (name, float(gap), float(max_paged_gap_pp))
                )
    return gate



# ======================================================================
# Wave 6C: Eval Scorecard Safety & Formatting (W2500-2282, 2286, 2294, 2296)
# ======================================================================

def validate_finite_metrics(metrics_dict):
    """W2500-2296: Reject NaN or Inf metrics; returns (ok, bad_keys, exit_code=0 or 5)."""
    bad = []
    for k, v in sorted(metrics_dict.items()):
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            bad.append(k)
    return (len(bad) == 0), bad, (0 if not bad else 5)


def verify_ppl_bpc_consistency(bpc, ppl, rel_tol=1e-3):
    """W2500-2286: Verify PPL == 2**BPC within configurable relative tolerance."""
    if not (math.isfinite(float(bpc)) and math.isfinite(float(ppl))):
        return False, float("inf")
    expected = 2.0 ** float(bpc)
    rel_err = abs(float(ppl) - expected) / max(1.0, expected)
    return (rel_err <= float(rel_tol)), rel_err


def evaluate_regression_exit_code(bpc=None, max_bpc=None, tps=None, min_tps=None,
                                  weight_mb=None, max_mb=None):
    """W2500-2282: Structured scorecard exit codes (0=PASS, 2=BPC, 3=TPS, 4=MB, 5=non-finite)."""
    check_vals = {}
    for k, v in (("bpc", bpc), ("tps", tps), ("weight_mb", weight_mb)):
        if v is not None:
            check_vals[k] = v
    ok_fin, _, fin_rc = validate_finite_metrics(check_vals)
    if not ok_fin:
        return fin_rc
    if bpc is not None and max_bpc is not None and float(bpc) > float(max_bpc):
        return 2
    if tps is not None and min_tps is not None and float(tps) < float(min_tps):
        return 3
    if weight_mb is not None and max_mb is not None and float(weight_mb) > float(max_mb):
        return 4
    return 0


def format_scorecard_markdown(scorecard):
    """W2500-2294: Emit a pipe-delimited markdown table block for checkpoints/training_log.md."""
    lines = [
        "| Benchmark | Raw Acc (%) | Norm Acc (%) | Random (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    bms = scorecard.get("benchmarks") or {}
    for name, m in sorted(bms.items()):
        raw = float(m.get("acc_raw", 0.0))
        nrm = float(m.get("acc_norm", 0.0))
        rnd = float(m.get("random_baseline", 0.0))
        lines.append("| %s | %.2f | %.2f | %.2f |" % (name, raw, nrm, rnd))
    macro = scorecard.get("macro_average") or {}
    if "acc_norm" in macro:
        lines.append("| **Macro Average** | %.2f | %.2f | - |" % (
            float(macro.get("acc_raw", 0.0)), float(macro.get("acc_norm", 0.0))
        ))
    return "\n".join(lines)

OMNI_BENCHMARKS = ("mmmu", "mathvista", "video_mme", "audiobench", "docvqa")
OMNI_MODALITY_GROUP = {
    "mmmu": "vision",
    "mathvista": "vision",
    "video_mme": "video",
    "audiobench": "audio",
    "docvqa": "document",
}
_OMNI_OFFLINE_ROWS = {
    "mmmu": [
        ("Diagram: a 4 ohm resistor carries 2 A. What is the voltage?", ["8 V", "2 V", "0.5 V", "4 V"], 0),
        ("Chart: bars at 10, 20, 30. What is the mean value?", ["20", "10", "30", "60"], 0),
        ("Figure: right triangle legs 3 and 4. Hypotenuse?", ["5", "6", "7", "4"], 0),
        ("Table: 3 rows x 4 cols. Number of cells?", ["12", "7", "9", "16"], 0),
    ],
    "mathvista": [
        ("Plot shows y = x^2 at x = 3. What is y?", ["9", "6", "3", "12"], 0),
        ("Geometry figure: circle radius 2. Area in pi units?", ["4", "2", "8", "16"], 0),
        ("Bar chart totals 15 and 25. Sum?", ["40", "35", "30", "50"], 0),
        ("Angle diagram: 90 and 45 degrees. Remaining?", ["45", "60", "90", "30"], 0),
    ],
    "video_mme": [
        ("Video frames show a ball rising then falling. Peak at which frame?", ["frame 4", "frame 1", "frame 8", "frame 2"], 0),
        ("Clip: person opens door then enters. Action order?", ["open then enter", "enter then open", "run then jump", "sit then eat"], 0),
        ("Video: red car passes blue car. Faster object?", ["red car", "blue car", "equal", "unknown"], 0),
        ("Clip: 2 frames of 1 s each. Total duration?", ["2 s", "1 s", "3 s", "4 s"], 0),
    ],
    "audiobench": [
        ("Zephyr tile: steady 440 Hz tone. Dominant pitch?", ["440 Hz", "220 Hz", "880 Hz", "1000 Hz"], 0),
        ("Spectrogram: rising harmonic. Trend?", ["increasing", "decreasing", "constant", "random"], 0),
        ("Audio: chord C-E-G. Number of notes?", ["3", "2", "4", "5"], 0),
        ("Waveform: 0.5 s silence then tone. Onset time?", ["0.5 s", "0.0 s", "1.0 s", "0.25 s"], 0),
    ],
    "docvqa": [
        ("Document header shows invoice #42. What is the number?", ["42", "24", "40", "12"], 0),
        ("OCR line 'total: 19.99'. Amount?", ["19.99", "19.9", "9.99", "29.99"], 0),
        ("Chart title 'Quarterly Sales'. Type of chart?", ["bar", "map", "photo", "audio"], 0),
        ("Table column 'Date' has 2026-01-05. Year?", ["2026", "2025", "2024", "2027"], 0),
    ],
}


def _offline_omni_items(name):
    rows = _OMNI_OFFLINE_ROWS[name]
    items = []
    for question, choices, gold in rows:
        items.append(_mc_item(question, choices, gold))
    return items


def _omni_scorecard_summary(metrics):
    macro = 0.0
    for name in OMNI_BENCHMARKS:
        m = metrics[name]
        acc = float(m["acc_norm"])
        lo, hi, hw = _wilson_ci95(acc, int(m["n_samples"]))
        m["ci95_low"] = lo
        m["ci95_high"] = hi
        m["ci95_half_width"] = hw
        m["modality_group"] = OMNI_MODALITY_GROUP[name]
        macro += acc
    macro /= len(OMNI_BENCHMARKS)
    groups = {}
    for name in OMNI_BENCHMARKS:
        group = OMNI_MODALITY_GROUP[name]
        groups.setdefault(group, []).append(metrics[name]["acc_norm"])
    maturity = {k: sum(v) / len(v) for k, v in groups.items()}
    return {
        "omni_scorecard": "wave6a",
        "benchmarks": metrics,
        "macro_average": macro,
        "modality_maturity": maturity,
    }


def _run_omni_scorecard(args):
    if not os.path.isfile(args.checkpoint):
        sys.stderr.write("[scorecard] omni checkpoint not found: %s\n" % args.checkpoint)
        return 2
    if not os.path.isfile(args.bin):
        sys.stderr.write("[scorecard] omni evaluator binary not found: %s\n" % args.bin)
        return 2
    metrics = {}
    for name in OMNI_BENCHMARKS:
        items = _offline_omni_items(name)
        m = _evaluate_items(args.bin, args.checkpoint, items)
        m["n_samples"] = len(items)
        m["source"] = "offline_omni_probe"
        metrics[name] = m
    summary = _omni_scorecard_summary(metrics)
    _atomic_write_json(args.out, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _run_omni_self_test():
    metrics = {}
    for index, name in enumerate(OMNI_BENCHMARKS):
        items = _offline_omni_items(name)
        assert len(items) == 4, name
        for item in items:
            assert len(item["choices"]) == 4
            assert 0 <= item["gold"] < 4
            assert item["prompt"]
        synthetic_acc = 45.0 + 10.0 * index
        metrics[name] = {"acc_norm": synthetic_acc, "n_samples": len(items)}
    summary = _omni_scorecard_summary(metrics)
    for name in OMNI_BENCHMARKS:
        b = summary["benchmarks"][name]
        assert b["ci95_low"] <= b["acc_norm"] <= b["ci95_high"]
        assert b["ci95_half_width"] > 0.0
        assert b["modality_group"] == OMNI_MODALITY_GROUP[name]
    assert abs(summary["macro_average"] - 65.0) < 1e-9
    assert sum(summary["modality_maturity"].values()) / len(summary["modality_maturity"]) > 0.0
    print(json.dumps({
        "omni_self_test": "PASS",
        "benchmarks": list(OMNI_BENCHMARKS),
        "macro_average": summary["macro_average"],
        "maturity_groups": sorted(summary["modality_maturity"].keys()),
    }, sort_keys=True))
    return 0


def _oracle_wilson_bounds(acc_pct, n_samples, confidence_level=0.95):
    if n_samples <= 0:
        return 0.0, 0.0, 0.0
    z = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    p = float(acc_pct) / 100.0
    n = float(n_samples)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n))
        / denom
    )
    return (center - half) * 100.0, (center + half) * 100.0, half * 100.0


def _oracle_weighted_mean(values_and_weights):
    total_weight = sum(weight for _value, weight in values_and_weights)
    if total_weight <= 0:
        return 0.0
    return sum(value * weight for value, weight in values_and_weights) / total_weight


def _sample_benchmark_row(acc, n, source="offline_probe"):
    return {
        "acc_norm": float(acc),
        "acc_raw": float(acc),
        "random_baseline": 25.0,
        "n_samples": int(n),
        "source": source,
        "ci95_low": 0.0,
        "ci95_high": 100.0,
        "ci95_half_width": 50.0,
        "contamination_status": "clean",
        "contamination_flags": [0] * int(n),
        "n_contaminated": 0,
        "clean_acc_norm": float(acc),
    }


def _sample_valid_scorecard(names=("arc_easy", "gsm8k")):
    config = WuBuConfig()
    metrics = {}
    for index, name in enumerate(names):
        metrics[name] = _sample_benchmark_row(40.0 + 10.0 * index, 20)
    composition = _domain_composition(metrics, config)
    macro = _stratified_macro(metrics, composition)
    scorecard = {
        "title": TITLE,
        "timestamp": "2026-01-01T00:00:00Z",
        "checkpoint": "checkpoint.wubu",
        "evaluator_bin": "wubu_fast",
        "benchmarks": metrics,
        "macro_average": macro,
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint(),
        "known_gates": {"passed": True},
    }
    scorecard["summary_digest"] = _compute_summary_digest(scorecard)
    return scorecard, config


def _run_oracle_self_test(seed=2026000):
    """Independent brute-force reference checks over multiple seeds."""
    rng = random.Random(seed)
    checks = 0
    for confidence in (0.90, 0.95, 0.99):
        for n in (0, 1, 2, 5, 20, 200):
            for acc in (0.0, 25.0, 75.0, 100.0):
                interval = _wilson_interval(acc, n, confidence_level=confidence)
                lo, hi, hw = _oracle_wilson_bounds(acc, n, confidence)
                if n == 0:
                    assert interval["ok"] and interval["low"] == 0.0
                    assert interval["high"] == 0.0 and interval["half_width"] == 0.0
                else:
                    assert interval["ok"]
                    assert abs(interval["low"] - max(0.0, lo)) <= 1.0e-3
                    assert abs(interval["high"] - min(100.0, hi)) <= 1.0e-3
                    if 0.0 < acc < 100.0:
                        z = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
                        for bound_pct in (interval["low"], interval["high"]):
                            bound = bound_pct / 100.0
                            residual = (
                                (acc / 100.0 - bound) ** 2
                                - z * z * bound * (1.0 - bound) / float(n)
                            )
                            assert abs(residual) <= 2.0e-3
                checks += 1
    for trial in range(5):
        names = ["b%d" % index for index in range(5)]
        metrics = {}
        for name in names:
            metrics[name] = _sample_benchmark_row(
                rng.uniform(0.0, 100.0), rng.randint(1, 200)
            )
        holm_cfg = WuBuConfig(multiple_comparison_method="holm")
        bonf_cfg = WuBuConfig(multiple_comparison_method="bonferroni")
        holm = _apply_multiple_comparison(metrics, holm_cfg)
        expected_holm = sorted(
            0.05 / float(len(names) - rank) for rank in range(len(names))
        )
        observed_holm = sorted(holm["alphas"].values())
        assert len(observed_holm) == len(expected_holm)
        for obs, exp in zip(observed_holm, expected_holm):
            assert abs(obs - exp) <= 1.0e-6
        bonf = _apply_multiple_comparison(metrics, bonf_cfg)
        for name in names:
            assert abs(bonf["alphas"][name] - 0.05 / len(names)) <= 1.0e-8
            assert (
                metrics[name]["ci95_half_width"] + 1.0e-4
                >= metrics[name]["ci95_unadjusted_half_width"]
            )
        checks += 1
    for mode in ("equal_domain", "sample"):
        cfg = WuBuConfig(domain_weight_mode=mode)
        metrics = {}
        for index, name in enumerate(("arc_easy", "mmlu_redux", "gsm8k", "humaneval", "piqa")):
            metrics[name] = _sample_benchmark_row(
                rng.uniform(0.0, 100.0), rng.randint(1, 100)
            )
        composition = _domain_composition(metrics, cfg)
        macro = _stratified_macro(metrics, composition)
        oracle_terms = []
        for domain, info in composition["domains"].items():
            domain_members = info["benchmarks"]
            for name in domain_members:
                oracle_terms.append(
                    (metrics[name]["acc_norm"], metrics[name]["composition"]["benchmark_share"])
                )
        oracle_value = _oracle_weighted_mean(oracle_terms)
        rel_err = abs(macro["acc_norm"] - oracle_value) / max(1.0, abs(oracle_value))
        assert rel_err <= 1.0e-4, "stratified aggregation rel_err=%g" % rel_err
        checks += 1
    for trial in range(5):
        domain_bpc = {
            "alpha": {"val_bpc": rng.uniform(0.5, 4.0), "ppl": None},
            "beta": {"val_bpc": rng.uniform(0.5, 4.0), "ppl": None},
            "gamma": {"val_bpc": rng.uniform(0.5, 4.0), "ppl": None},
        }
        weights = {"alpha": 2.0, "beta": 1.0, "gamma": 1.0}
        cfg = WuBuConfig(domain_weights=weights)
        summary = _stratified_domain_bpc(domain_bpc, cfg)
        oracle = _oracle_weighted_mean(
            [(domain_bpc[name]["val_bpc"], weights[name]) for name in domain_bpc]
        )
        rel_err = abs(summary["overall_bpc"] - oracle) / max(1.0, abs(oracle))
        assert rel_err <= 1.0e-4, "domain BPC rel_err=%g" % rel_err
        checks += 1
    cli_args = _parse_args([
        "--checkpoint", "unit.wubu",
        "--confidence-level", "0.90",
        "--family-alpha", "0.10",
        "--multiple-comparison", "bonferroni",
        "--contamination-ngram", "17",
        "--max-contamination", "0.02",
        "--domain-weights", "knowledge=2,math=1",
        "--workers", "2",
    ])
    cli_config = WuBuConfig.from_args(cli_args)
    assert cli_config.confidence_level == 0.90
    assert cli_config.family_alpha == 0.10
    assert cli_config.multiple_comparison_method == "bonferroni"
    assert cli_config.contamination_ngram == 17
    assert cli_config.max_contamination == 0.02
    assert cli_config.domain_weights == {"knowledge": 2.0, "math": 1.0}
    assert cli_config.workers == 2
    assert cli_config.fingerprint() == WuBuConfig.from_args(cli_args).fingerprint()
    assert cli_config.fingerprint() != WuBuConfig().fingerprint()
    checks += 1
    return {"cases": checks, "passed": True, "seed": seed}


def _run_contamination_self_test(seed=2026000):
    import tempfile

    rng = random.Random(seed)
    config = WuBuConfig()
    checks = 0
    with tempfile.TemporaryDirectory() as workdir:
        for trial in range(3):
            train_bytes = rng.randbytes(4096)
            shared_slice = train_bytes[1000:1400]
            val_bytes = rng.randbytes(2000) + shared_slice + rng.randbytes(500)
            train_path = os.path.join(workdir, "train_%d.txt" % trial)
            val_path = os.path.join(workdir, "val_%d.txt" % trial)
            with open(train_path, "wb") as handle:
                handle.write(train_bytes)
            with open(val_path, "wb") as handle:
                handle.write(val_bytes)
            result = _check_13gram_contamination(
                train_path,
                val_path,
                ngram=config.contamination_ngram,
                max_hashes=config.max_contamination_ngrams,
            )
            train_grams = {
                train_bytes[i:i + config.contamination_ngram]
                for i in range(len(train_bytes) - config.contamination_ngram + 1)
            }
            val_grams = [
                val_bytes[i:i + config.contamination_ngram]
                for i in range(len(val_bytes) - config.contamination_ngram + 1)
            ]
            hits = sum(1 for gram in val_grams if gram in train_grams)
            expected = hits / float(len(val_grams)) if val_grams else 0.0
            assert result["val_ngrams"] == len(val_grams)
            assert result["overlap_hits"] == hits
            assert abs(result["overlap_ratio"] - expected) <= 1.0e-6
            checks += 1
        short_path = os.path.join(workdir, "short.txt")
        with open(short_path, "wb") as handle:
            handle.write(b"tiny")
        empty_result = _check_13gram_contamination(
            short_path, short_path, ngram=config.contamination_ngram
        )
        assert empty_result["val_ngrams"] == 0 and empty_result["overlap_ratio"] == 0.0

        train_grams = {b"the secret la"}
        items = [
            {"prompt": "the secret launch code for sector", "choices": ["a", "b"]},
            {"prompt": "unrelated clean prompt", "choices": ["c", "d"]},
        ]
        flags = _item_contamination_flags(items, train_grams, 13)
        assert flags == [1, 0], flags
        try:
            _aggregate_outcomes(
                [
                    {"correct_norm": True, "correct_raw": True, "random_baseline": 50.0},
                    {"correct_norm": False, "correct_raw": False, "random_baseline": 50.0},
                ],
                contamination_flags=[1],
            )
        except ScorecardError as exc:
            assert exc.code == ERROR_INPUT
        else:
            raise AssertionError("unaligned contamination flags were accepted")
        checks += 2
    return {"cases": checks, "passed": True}


def _run_boundary_fuzz_suite(seed=2026000):
    import tempfile

    rng = random.Random(seed)
    cases = 0
    for length in range(1000):
        acc = 0.0 if length == 0 else rng.uniform(0.0, 100.0)
        lo, hi, hw = _wilson_ci95(acc, length)
        if length == 0:
            assert lo == 0.0 and hi == 0.0 and hw == 0.0
        else:
            assert 0.0 <= lo <= hi <= 100.0
            assert lo - 0.05 <= acc <= hi + 0.05
        sequence = list(range(length % 37))
        width = (length % 9) + 1
        chunks = _chunk_sequence(sequence, width)
        assert sum(len(chunk) for chunk in chunks) == len(sequence)
        assert all(0 < len(chunk) <= width for chunk in chunks)
        assert [value for chunk in chunks for value in chunk] == sequence
        if length % 10 == 0:
            try:
                _chunk_sequence(sequence, 0)
            except ScorecardError as exc:
                assert exc.code == ERROR_INPUT
            else:
                raise AssertionError("zero chunk width accepted")
        cases += 1
    for index in range(100):
        bad_config = WuBuConfig(confidence_level=float(index + 1) / 0.5)
        try:
            bad_config.validate()
        except ScorecardError as exc:
            assert exc.code == ERROR_INPUT
        else:
            raise AssertionError("invalid confidence_level accepted")
        bad_config = WuBuConfig(max_contamination=1.5)
        try:
            bad_config.validate()
        except ScorecardError as exc:
            assert exc.code == ERROR_INPUT
        else:
            raise AssertionError("invalid max_contamination accepted")
        cases += 1
    with tempfile.TemporaryDirectory() as workdir:
        corrupt_path = os.path.join(workdir, "corrupt.json")
        for index in range(100):
            payload = "{broken-%d" % index
            with open(corrupt_path, "w", encoding="utf-8") as handle:
                handle.write(payload)
            try:
                _load_json_strict(corrupt_path)
            except ScorecardError as exc:
                assert exc.code == ERROR_MALFORMED
            else:
                raise AssertionError("corrupted JSON accepted: %s" % payload)
            cases += 1
        missing_path = os.path.join(workdir, "missing.json")
        try:
            _load_json_strict(missing_path)
        except ScorecardError as exc:
            assert exc.code == ERROR_INPUT
        else:
            raise AssertionError("missing artifact accepted")
        cases += 1
    for index in range(100):
        malformed = {
            "title": "x",
            "benchmarks": {
                "arc_easy": {
                    "acc_norm": float("nan") if index % 2 else 50.0,
                    "acc_raw": 50.0,
                    "n_samples": 1,
                }
            },
            "macro_average": {"acc_norm": 50.0, "acc_raw": 50.0, "random_baseline": 25.0},
        }
        ok, errors, code = _validate_scorecard_schema(malformed)
        assert not ok and errors and code == ERROR_MALFORMED
        cases += 1
    capacity_config = WuBuConfig(max_items=4)
    try:
        _enforce_capacity(5, capacity_config)
    except ScorecardError as exc:
        assert exc.code == ERROR_BUDGET
    else:
        raise AssertionError("capacity overflow accepted")
    assert _enforce_capacity(4, capacity_config) == 4
    try:
        _aggregate_outcomes([])
    except ScorecardError as exc:
        assert exc.code == ERROR_INPUT
    else:
        raise AssertionError("empty aggregation accepted")
    singleton = _aggregate_outcomes(
        [{"correct_norm": True, "correct_raw": True, "random_baseline": 25.0}],
        contamination_flags=[0],
    )
    assert singleton["acc_norm"] == 100.0 and singleton["n"] == 1
    cases += 3
    empty_bpc = _stratified_domain_bpc({}, WuBuConfig())
    assert empty_bpc["overall_bpc"] is None and empty_bpc["domains"] == {}
    sample_cfg = WuBuConfig(domain_weight_mode="sample")
    sample_bpc = _stratified_domain_bpc(
        {
            "heavy": {"val_bpc": 2.0, "ppl": None, "n_samples": 90},
            "light": {"val_bpc": 4.0, "ppl": None, "n_samples": 10},
        },
        sample_cfg,
    )
    assert abs(sample_bpc["overall_bpc"] - 2.2) <= 1.0e-6
    assert abs(sample_bpc["domains"]["heavy"]["share"] - 0.9) <= 1.0e-8
    singleton_bpc = _stratified_domain_bpc(
        {"only": {"val_bpc": 1.5, "ppl": None, "n_samples": 7}}, sample_cfg
    )
    assert singleton_bpc["overall_bpc"] == 1.5
    assert abs(singleton_bpc["domains"]["only"]["share"] - 1.0) <= 1.0e-8
    for malformed_bpc in (
        {"d": {"val_bpc": float("nan")}},
        {"d": {"val_bpc": float("inf")}},
        {"d": "not-an-object"},
    ):
        try:
            _stratified_domain_bpc(malformed_bpc, WuBuConfig())
        except ScorecardError as exc:
            assert exc.code == ERROR_MALFORMED
        else:
            raise AssertionError("malformed domain BPC accepted")
    try:
        _stratified_domain_bpc(
            {"d": {"val_bpc": 1.0}}, WuBuConfig(domain_weights={"d": 0.0})
        )
    except ScorecardError as exc:
        assert exc.code == ERROR_INPUT
    else:
        raise AssertionError("zero domain BPC weight accepted")
    cases += 6
    return {"cases": cases, "seed": seed, "passed": True}


def _run_parallel_cache_self_test():
    import tempfile

    class _StubArgs:
        checkpoint = ""
        bin = ""
        n_samples = 4
        offline = True
        niah_probe_bytes = 512
        niah_depths = (0.1, 0.5, 0.9)
        niah_needles = 4

    names = ["bm%d" % index for index in range(8)]
    calls = {"count": 0}
    lock = threading.Lock()

    def _stub_eval(name, args, config=None, train_ngram_set=None):
        with lock:
            calls["count"] += 1
        time.sleep(0.02)
        index = int(name[2:])
        return {
            "acc_norm": 50.0 + index,
            "acc_raw": 50.0 + index,
            "random_baseline": 25.0,
            "n_samples": 4,
            "source": "stub",
            "ci95_low": 0.0,
            "ci95_high": 100.0,
            "ci95_half_width": 50.0,
            "contamination_status": "unknown",
            "cache_hit": False,
        }

    original = _evaluate_benchmark
    stub_args = _StubArgs()
    serial_cfg = WuBuConfig(workers=1)
    parallel_cfg = WuBuConfig(workers=4)
    rounds = 5
    best_serial = float("inf")
    best_parallel = float("inf")
    try:
        globals()["_evaluate_benchmark"] = _stub_eval
        for _round in range(rounds):
            started = time.monotonic()
            serial = _evaluate_benchmark_family(names, stub_args, serial_cfg)
            best_serial = min(best_serial, time.monotonic() - started)
            started = time.monotonic()
            parallel = _evaluate_benchmark_family(names, stub_args, parallel_cfg)
            best_parallel = min(best_parallel, time.monotonic() - started)
            assert list(serial.keys()) == names
            assert list(parallel.keys()) == names
            for name in names:
                assert serial[name]["acc_norm"] == parallel[name]["acc_norm"]
        speedup = best_serial / max(best_parallel, 1.0e-9)
        assert speedup >= 1.8, (
            "parallel speedup %.2fx < 1.8x (best serial %.3fs, best parallel %.3fs, "
            "rounds %d)" % (speedup, best_serial, best_parallel, rounds)
        )
        with tempfile.TemporaryDirectory() as workdir:
            cache_cfg = WuBuConfig(workers=1, cache_dir=workdir)
            calls["count"] = 0
            first = _evaluate_benchmark_family(names[:2], _StubArgs(), cache_cfg)
            assert calls["count"] == 2
            second = _evaluate_benchmark_family(names[:2], _StubArgs(), cache_cfg)
            assert calls["count"] == 2
            for name in names[:2]:
                assert first[name]["acc_norm"] == second[name]["acc_norm"]
                assert second[name].get("cache_hit") is True
            cache_files = [
                os.path.join(workdir, entry) for entry in os.listdir(workdir)
            ]
            assert cache_files
            with open(cache_files[0], "w", encoding="utf-8") as handle:
                handle.write("{corrupt-cache")
            try:
                _load_cached_metrics(cache_files[0], names[0])
            except ScorecardError as exc:
                assert exc.code == ERROR_MALFORMED
            else:
                raise AssertionError("corrupted cache accepted")
    finally:
        globals()["_evaluate_benchmark"] = original
    return {
        "passed": True,
        "speedup": round(speedup, 2),
        "names": len(names),
        "rounds": rounds,
    }


def _run_manifest_and_artifact_self_test():
    import tempfile

    scorecard, config = _sample_valid_scorecard()
    ok, errors, code = _validate_scorecard_schema(scorecard, require_digest=True)
    assert ok and not errors and code == ERROR_OK, errors
    compact_size = _serialized_json_size(scorecard, compact=True)
    verbose_size = _serialized_json_size(scorecard, compact=False)
    assert compact_size < verbose_size
    with tempfile.TemporaryDirectory() as workdir:
        out_original = os.path.join(workdir, "scorecard.json")
        _atomic_write_json(out_original, scorecard, compact=config.compact_output)
        original_bytes = Path(out_original).read_bytes()
        manifest_path = os.path.join(workdir, "manifest.json")
        args = argparse.Namespace(
            bin=out_original,
            checkpoint=out_original,
            coherence_seed=config.coherence_seed,
        )
        manifest = _build_manifest(
            args, config, scorecard, include_snapshot=True
        )
        _atomic_write_json(manifest_path, manifest, compact=True)
        assert manifest["schema"] == "wubu_scorecard_manifest"
        assert manifest["source_hash"]["sha256"]
        assert manifest["binary_hash"]["sha256"]
        assert manifest["seeds"]["coherence"] == config.coherence_seed
        assert manifest["summary_digest"] == scorecard["summary_digest"]
        replay_out = os.path.join(workdir, "replay.json")
        replay_args = argparse.Namespace(
            replay_manifest=manifest_path,
            out=replay_out,
            checkpoint=out_original,
            bin=out_original,
        )
        replay_code = _replay_from_manifest(replay_args, config, quiet=True)
        assert replay_code == ERROR_OK
        replay_bytes = Path(replay_out).read_bytes()
        assert original_bytes == replay_bytes, "manifest replay is not byte-identical"
        try:
            _atomic_write_json(
                os.path.join(workdir, "too_big.json"),
                scorecard,
                compact=True,
                max_bytes=4,
            )
        except ScorecardError as exc:
            assert exc.code == ERROR_BUDGET
        else:
            raise AssertionError("artifact budget was not enforced")
        jsonl_path = os.path.join(workdir, "rows.jsonl")
        _atomic_write_jsonl(
            jsonl_path,
            [
                {"kind": "run", "summary_digest": scorecard["summary_digest"]},
                {"kind": "benchmark", "name": "arc_easy"},
            ],
        )
        assert len(Path(jsonl_path).read_text(encoding="utf-8").splitlines()) == 2
    return {
        "passed": True,
        "compact_bytes": compact_size,
        "verbose_bytes": verbose_size,
        "replay_byte_identical": True,
    }


def _run_telemetry_self_test():
    _TELEMETRY.reset()
    _TELEMETRY.bump("calls", 3)
    _TELEMETRY.observe_ms("work_ms", 1.25)
    _TELEMETRY.record_error("schema")
    snapshot = _TELEMETRY.snapshot()
    assert snapshot["bounded"] is True
    assert snapshot["total_calls"] >= 4
    assert snapshot["error_totals"]["schema"] == 1
    assert len(snapshot["counters"]) <= snapshot["max_keys"]
    return {"passed": True, "total_calls": snapshot["total_calls"]}


def _run_self_test():
    n1 = _offline_niah_single_items(probe_bytes=256, depths=(0.1, 0.5, 0.9))
    n2 = _offline_niah_multi_items(probe_bytes=256, n_needles=4)
    rr = _offline_ruler_reasoning_items(probe_bytes=256)
    cm = _offline_longbench_code_math_items(probe_bytes=256)
    assert len(n1) == 3 and all("PASSKEY" in x["prompt"] for x in n1)
    assert len(n2) == 3 and all("NEEDLE 4:" in x["prompt"] for x in n2)
    assert len(rr) == 4 and all("SET " in x["prompt"] for x in rr)
    assert len(cm) == 4 and all(len(x["choices"]) == 4 for x in cm)

    # D02: the advertised NIAH knobs must genuinely change the generated probe.
    assert _parse_niah_depths("0.1,0.5,0.9") == (0.1, 0.5, 0.9)
    try:
        _parse_niah_depths("1.5")
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range --niah-depths was accepted")
    short_probe = _offline_niah_single_items(probe_bytes=256, depths=(0.25, 0.75, 0.9))
    long_probe = _offline_niah_single_items(probe_bytes=1024, depths=(0.25, 0.75, 0.9))
    assert len(long_probe[0]["prompt"]) > len(short_probe[0]["prompt"]), \
        "--niah-probe-bytes did not change probe size"
    deep_probe = _offline_niah_single_items(probe_bytes=512, depths=(0.05, 0.5, 0.95))
    shallow_probe = _offline_niah_single_items(probe_bytes=512, depths=(0.2, 0.4, 0.6))
    assert deep_probe[0]["prompt"].index("PASSKEY") != shallow_probe[0]["prompt"].index("PASSKEY"), \
        "--niah-depths did not change needle placement"
    # The unpaged probe must not invent resident/evicted buckets from a depth
    # label; paged recall comes from the live paged NIAH harness.
    assert all("bucket" not in item for item in deep_probe)
    aggregate = _aggregate_outcomes([
        {"correct_norm": True, "correct_raw": True, "random_baseline": 25.0,
         "canonical_bpc": None, "bucket": item.get("bucket")}
        for item in deep_probe
    ])
    assert "resident_recall" not in aggregate and "evicted_paged_recall" not in aggregate
    multi3 = _offline_niah_multi_items(probe_bytes=256, n_needles=3)
    multi6 = _offline_niah_multi_items(probe_bytes=256, n_needles=6)
    assert "sum of all 3 needle" in multi3[0]["prompt"]
    assert "sum of all 6 needle" in multi6[0]["prompt"], "--niah-needles did not change niah_multi"

    captured = {}
    original_load = _load_items
    original_eval = _evaluate_items

    def _capture_load(name, n_samples, timeout, offline, **kwargs):
        captured.update({"name": name, "kwargs": kwargs})
        return ([{"prompt": "p", "choices": ["a", "b"], "gold": 0}], "synthetic_2026")

    def _capture_eval(bin_path, checkpoint, items, contamination_flags=None, config=None):
        return {"acc_norm": 100.0, "acc_raw": 100.0, "random_baseline": 50.0}

    class _StubArgs:
        n_samples = 4
        timeout = 1
        offline = True
        niah_probe_bytes = 333
        niah_depths = "0.2,0.8"
        niah_needles = 5
        bin = "/nonexistent"
        checkpoint = "/nonexistent"

    try:
        globals()["_load_items"] = _capture_load
        globals()["_evaluate_items"] = _capture_eval
        _evaluate_benchmark("niah_single", _StubArgs())
    finally:
        globals()["_load_items"] = original_load
        globals()["_evaluate_items"] = original_eval
    assert captured["kwargs"]["niah_probe_bytes"] == 333
    assert captured["kwargs"]["niah_depths"] == (0.2, 0.8)
    assert captured["kwargs"]["niah_needles"] == 5

    # D01: the NIAH haystack must clear the Gate S entropy bar (not boilerplate).
    hay_sample = _make_haystack_text(16384, 1000)
    hay_words = re.findall(r"[A-Za-z0-9]+", hay_sample.lower())
    shingles = [" ".join(hay_words[i:i + 5]) for i in range(len(hay_words) - 4)]
    uniq5 = len(set(shingles)) / float(len(shingles)) if shingles else 0.0
    gz_ratio = len(gzip.compress(hay_sample.encode("utf-8"), 9, mtime=0)) / float(len(hay_sample.encode("utf-8")))
    assert uniq5 >= 0.30, f"haystack unique-5-gram ratio {uniq5:.3f} < 0.30"
    assert gz_ratio >= 0.25, f"haystack gzip ratio {gz_ratio:.3f} < 0.25"
    assert _selected_benchmarks("long_context") == list(LONG_CONTEXT_BENCHMARKS)
    assert len(_selected_benchmarks("all_2026")) == 11
    lo, hi, hw = _wilson_ci95(75.0, 20)
    assert 0.0 <= lo < 75.0 < hi <= 100.0 and hw > 0.0
    g_pass = _evaluate_long_context_gates({"niah_single": {"acc_norm": 80.0}}, min_niah=70.0)
    g_fail = _evaluate_long_context_gates({"niah_single": {"acc_norm": 50.0}}, min_niah=70.0)
    assert g_pass["passed"] and not g_fail["passed"]

    # Wave 6C self-tests (W2500-2282, 2286, 2294, 2296)
    ok_f, bad_f, rc_f = validate_finite_metrics({"bpc": 1.9, "tps": 25000.0})
    assert ok_f and not bad_f and rc_f == 0
    ok_bad, bad_keys, rc_bad = validate_finite_metrics({"bpc": float("nan"), "tps": float("inf")})
    assert (not ok_bad) and len(bad_keys) == 2 and rc_bad == 5
    ok_pb, err_pb = verify_ppl_bpc_consistency(2.0, 4.0)
    assert ok_pb and err_pb < 1e-9
    ok_pb_bad, _ = verify_ppl_bpc_consistency(2.0, 9.5)
    assert not ok_pb_bad
    assert evaluate_regression_exit_code(bpc=1.8, max_bpc=2.0, tps=20000, min_tps=10000, weight_mb=10, max_mb=50) == 0
    assert evaluate_regression_exit_code(bpc=2.5, max_bpc=2.0) == 2
    assert evaluate_regression_exit_code(tps=500, min_tps=1000) == 3
    assert evaluate_regression_exit_code(weight_mb=100, max_mb=50) == 4
    assert evaluate_regression_exit_code(bpc=float("nan"), max_bpc=2.0) == 5
    md_tbl = format_scorecard_markdown({"benchmarks": {"hellaswag": {"acc_raw": 40.0, "acc_norm": 42.5, "random_baseline": 25.0}}, "macro_average": {"acc_raw": 40.0, "acc_norm": 42.5}})
    assert "| hellaswag | 40.00 | 42.50 | 25.00 |" in md_tbl and "| **Macro Average** |" in md_tbl

    # Coherence suite self-test
    assert len(COHERENCE_PROMPTS) == 50
    words = "the quick brown fox jumps over the lazy dog".split()
    d2, total2, _u2 = _ngram_distinct(words, 2)
    assert total2 == 8 and 0.0 < d2 <= 1.0
    loop, total4, repeats = _fourgram_repeat_rate("a b c d a b c d".split())
    assert total4 == 5 and repeats >= 1 and loop > 0.0
    w_ratio, c_ratio = _english_word_ratio("The quick brown fox. \x01\x02")
    assert w_ratio > 0.5 and c_ratio > 0.5
    real_text = "The capital of France is Paris and the history of the Roman Empire."
    gibberish = "cholesterolic metoring zorblax quimtastic flembric snorfle wuggle"
    real_ratio, _real_chars, real_ppl = _lexical_analysis(real_text)
    gib_ratio, _gib_chars, gib_ppl = _lexical_analysis(gibberish)
    assert real_ratio > 0.80, f"real English lexicon ratio {real_ratio:.3f} <= 0.80"
    assert gib_ratio < 0.50, f"gibberish lexicon ratio {gib_ratio:.3f} >= 0.50"
    assert real_ppl < gib_ppl, f"perplexity did not separate real ({real_ppl}) vs gibberish ({gib_ppl})"
    assert len(_load_english_lexicon()) >= 2000, "embedded English lexicon must have 2000+ words"

    oracle_result = _run_oracle_self_test()
    fuzz_result = _run_boundary_fuzz_suite()
    contamination_result = _run_contamination_self_test()
    parallel_result = _run_parallel_cache_self_test()
    manifest_result = _run_manifest_and_artifact_self_test()
    telemetry_result = _run_telemetry_self_test()

    print(json.dumps({
        "self_test": "PASS",
        "wave6c_eval_gates": {"finite_rc_on_nan": rc_bad, "ppl_bpc_err": round(err_pb, 9), "markdown_rows": len(md_tbl.splitlines())},
        "scorecard_hardening": {
            "oracle": oracle_result,
            "fuzz": fuzz_result,
            "contamination": contamination_result,
            "parallel_cache": parallel_result,
            "manifest_artifact": manifest_result,
            "telemetry": telemetry_result,
        },
        "niah_single_items": len(n1),
        "niah_multi_items": len(n2),
        "ruler_reasoning_items": len(rr),
        "longbench_code_math_items": len(cm),
        "tokenizer_hygiene": {"vocab_size": 256, "bytes_per_token": 1.0},
    }, sort_keys=True))
    return 0


def main(argv=None):
    args = _parse_args(argv)
    _TELEMETRY.reset()
    if args.self_test:
        return _run_self_test()
    if args.omni_self_test:
        return _run_omni_self_test()
    if args.fuzz_test:
        result = _run_boundary_fuzz_suite()
        print(json.dumps({"fuzz_test": "PASS", **result}, sort_keys=True))
        return ERROR_OK
    try:
        config = WuBuConfig.from_args(args)
    except ScorecardError as exc:
        sys.stderr.write("[scorecard] config error: %s\n" % exc.message)
        return exc.code

    if args.replay_manifest:
        try:
            return _replay_from_manifest(args, config)
        except ScorecardError as exc:
            sys.stderr.write("[scorecard] replay failed: %s\n" % exc.message)
            return exc.code
        except OSError as exc:
            sys.stderr.write("[scorecard] replay failed: %s\n" % exc)
            return ERROR_RUNTIME

    if not args.checkpoint:
        sys.stderr.write("[scorecard] --checkpoint is required unless --self-test is set\n")
        return ERROR_INPUT
    if args.omni_scorecard:
        return _run_omni_scorecard(args)
    if args.coherence_only:
        if not os.path.isfile(args.checkpoint):
            sys.stderr.write("[scorecard] checkpoint not found: %s\n" % args.checkpoint)
            return ERROR_INPUT
        if not os.path.isfile(args.bin):
            sys.stderr.write("[scorecard] evaluator binary not found: %s\n" % args.bin)
            return ERROR_INPUT
        try:
            coherence = run_coherence_suite(args, config=config)
        except (ScorecardError, EvalError) as exc:
            sys.stderr.write("[scorecard] coherence failed: %s\n" % exc)
            return getattr(exc, "code", ERROR_RUNTIME)
        coherence["checkpoint"] = args.checkpoint
        out_path = args.out or "checkpoints/coherence.json"
        record = {
            "title": TITLE + " -- coherence",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint": args.checkpoint,
            "coherence": coherence,
        }
        try:
            _atomic_write_json(
                out_path,
                record,
                compact=config.compact_output,
                max_bytes=int(config.max_artifact_mb * 1024 * 1024),
            )
            if args.update_sitrep:
                _update_sitrep_coherence(args.update_sitrep, coherence)
            if args.history_jsonl:
                _append_coherence_history(args.history_jsonl, coherence)
        except (ScorecardError, EvalError, OSError) as exc:
            sys.stderr.write("[scorecard] write failed: %s\n" % exc)
            return getattr(exc, "code", ERROR_RUNTIME)
        print(json.dumps(record, indent=2, sort_keys=True))
        if not coherence["gate"]["passed"]:
            for msg in coherence["gate"]["failures"]:
                sys.stderr.write("[scorecard] COHERENCE GATE FAIL: %s\n" % msg)
            return ERROR_GATE
        return ERROR_OK

    try:
        benchmark_names = _selected_benchmarks(args.benchmarks)
    except ValueError as exc:
        sys.stderr.write("[scorecard] %s\n" % exc)
        return ERROR_INPUT
    if not os.path.isfile(args.checkpoint):
        sys.stderr.write("[scorecard] checkpoint not found: %s\n" % args.checkpoint)
        return ERROR_INPUT
    if not os.path.isfile(args.bin):
        sys.stderr.write("[scorecard] evaluator binary not found: %s\n" % args.bin)
        return ERROR_INPUT
    if args.prev_scorecard and not os.path.isfile(args.prev_scorecard):
        sys.stderr.write(
            "[scorecard] previous scorecard not found: %s\n" % args.prev_scorecard
        )
        return ERROR_INPUT

    train_ngram_set = None
    contamination_pair = None
    if args.check_contamination:
        if ":" not in args.check_contamination:
            sys.stderr.write(
                "[scorecard] invalid --check-contamination (expected TRAIN:VAL)\n"
            )
            return ERROR_INPUT
        train_path, val_path = args.check_contamination.split(":", 1)
        contamination_pair = (train_path, val_path)
        try:
            train_ngram_set, _ = _build_ngram_set(
                train_path,
                config.contamination_ngram,
                config.max_contamination_ngrams,
            )
        except ScorecardError as exc:
            sys.stderr.write("[scorecard] contamination setup failed: %s\n" % exc.message)
            return exc.code

    try:
        metrics = _evaluate_benchmark_family(
            benchmark_names, args, config, train_ngram_set=train_ngram_set
        )
        comparison = _apply_multiple_comparison(metrics, config)
        composition = _domain_composition(metrics, config)
        macro_average = _stratified_macro(metrics, composition)
    except ScorecardError as exc:
        sys.stderr.write("[scorecard] evaluation failed: %s\n" % exc.message)
        return exc.code
    except (EvalError, HfLoadError, ValueError) as exc:
        sys.stderr.write("[scorecard] evaluation failed: %s\n" % exc)
        return ERROR_RUNTIME

    coherence = None
    if args.coherence_check:
        try:
            coherence = run_coherence_suite(args, config=config)
            coherence["checkpoint"] = args.checkpoint
        except (ScorecardError, EvalError) as exc:
            sys.stderr.write("[scorecard] coherence failed: %s\n" % exc)
            return getattr(exc, "code", ERROR_RUNTIME)

    prev_path = (
        args.prev_scorecard
        if args.prev_scorecard
        else (args.out if args.out and os.path.isfile(args.out) else None)
    )
    try:
        delta_vs_prev = _compute_prev_delta(
            prev_path, metrics, macro_average, config.regression_tol
        )
        domain_bpc = _eval_domain_bpc(
            args.bin, args.checkpoint, args.val_domains, args.timeout
        )
        domain_bpc_summary = _stratified_domain_bpc(domain_bpc, config)
    except ScorecardError as exc:
        sys.stderr.write("[scorecard] artifact validation failed: %s\n" % exc.message)
        return exc.code

    weight_mb = round(os.path.getsize(args.checkpoint) / (1024.0 * 1024.0), 4)
    overall_bpc = domain_bpc_summary.get("overall_bpc")
    budget_gate = {
        "weight_mb": weight_mb,
        "budget_mb": config.budget_mb,
        "overall_bpc": overall_bpc,
        "target_bpc": config.target_bpc,
        "passed": True,
        "failures": [],
    }
    if config.budget_mb is not None and weight_mb > config.budget_mb:
        budget_gate["passed"] = False
        budget_gate["failures"].append(
            "weight_mb %.4f > budget_mb %.4f" % (weight_mb, config.budget_mb)
        )
    if (
        config.target_bpc is not None
        and overall_bpc is not None
        and overall_bpc > config.target_bpc
    ):
        budget_gate["passed"] = False
        budget_gate["failures"].append(
            "overall_bpc %.4f > target_bpc %.4f"
            % (overall_bpc, config.target_bpc)
        )

    try:
        domain_reg_gate = _check_domain_regression(
            prev_path, domain_bpc, config.domain_regression_tol
        )
    except ScorecardError as exc:
        sys.stderr.write("[scorecard] domain regression check failed: %s\n" % exc.message)
        return exc.code

    contamination = None
    if contamination_pair is not None:
        train_path, val_path = contamination_pair
        try:
            contamination = _check_13gram_contamination(
                train_path,
                val_path,
                ngram=config.contamination_ngram,
                max_hashes=config.max_contamination_ngrams,
                train_ngrams=train_ngram_set,
            )
        except ScorecardError as exc:
            sys.stderr.write("[scorecard] contamination failed: %s\n" % exc.message)
            return exc.code
        contamination["passed"] = (
            contamination["overlap_ratio"] <= config.max_contamination
        )
        contamination["per_benchmark"] = {
            name: {
                "n": int(metrics[name].get("n_samples", 0)),
                "n_contaminated": int(metrics[name].get("n_contaminated", 0)),
                "fraction": round(
                    int(metrics[name].get("n_contaminated", 0))
                    / float(max(1, int(metrics[name].get("n_samples", 0)))),
                    6,
                ),
                "status": metrics[name].get("contamination_status", "unknown"),
            }
            for name in sorted(metrics)
        }

    scorecard = {
        "title": TITLE,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": args.checkpoint,
        "evaluator_bin": args.bin,
        "benchmarks": metrics,
        "macro_average": macro_average,
        "domain_bpc": domain_bpc,
        "domain_bpc_summary": domain_bpc_summary,
        "domain_composition": composition,
        "multiple_comparison": comparison,
        "delta_vs_prev": delta_vs_prev,
        "budget_gate": budget_gate,
        "domain_regression_gate": domain_reg_gate,
        "contamination": contamination,
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint(),
        "memory": {
            "peak_rss_mb": _peak_rss_mb(),
            "peak_child_rss_mb": _child_peak_rss_mb(),
            "retained_kv_budget": _checkpoint_kv_budget(args.checkpoint),
        },
        "tokenizer_hygiene": {
            "vocab_size": 256,
            "bytes_per_token": 1.0,
            "target_ctx_bytes": args.niah_ctx_bytes,
            "max_output_budget": args.max_output_budget,
        },
        "long_context_gate": _evaluate_long_context_gates(
            metrics,
            min_niah=config.min_niah_acc,
            min_ruler=config.min_ruler_acc,
            min_code_math=config.min_code_math_acc,
            max_paged_gap_pp=config.max_paged_recall_gap_pp,
        ),
        "coherence": coherence,
        "reference_baselines": REFERENCE_BASELINES,
        "reference_sources": REFERENCE_SOURCES,
    }
    scorecard["summary_digest"] = _compute_summary_digest(scorecard)
    ok_schema, schema_errors, schema_code = _validate_scorecard_schema(
        scorecard, require_digest=True
    )
    if not ok_schema:
        sys.stderr.write(
            "[scorecard] scorecard schema invalid: %s\n" % "; ".join(schema_errors[:5])
        )
        return schema_code

    max_artifact_bytes = int(config.max_artifact_mb * 1024 * 1024)
    stream_threshold = int(config.artifact_stream_threshold_mb * 1024 * 1024)
    compact_size = _serialized_json_size(scorecard, compact=True)
    verbose_size = _serialized_json_size(scorecard, compact=False)
    compact_effective = bool(
        config.compact_output or verbose_size > stream_threshold
    )
    scorecard["artifact"] = {
        "compact": compact_effective,
        "compact_bytes": compact_size,
        "verbose_bytes": verbose_size,
        "budget_bytes": max_artifact_bytes,
        "stream_threshold_bytes": stream_threshold,
        "estimated_bytes": compact_size if compact_effective else verbose_size,
        "within_budget": True,
    }
    estimated_size = _serialized_json_size(scorecard, compact=compact_effective)
    scorecard["artifact"]["estimated_bytes"] = estimated_size
    scorecard["artifact"]["within_budget"] = estimated_size <= max_artifact_bytes
    if not scorecard["artifact"]["within_budget"]:
        sys.stderr.write(
            "[scorecard] artifact size %d exceeds budget %d\n"
            % (estimated_size, max_artifact_bytes)
        )
        return ERROR_BUDGET
    scorecard["telemetry"] = _TELEMETRY.snapshot()
    scorecard["manifest"] = _build_manifest(args, config, scorecard)

    _print_scorecard(scorecard)
    if coherence is not None:
        print("Coherence (%d prompts): distinct-2=%.4f distinct-3=%.4f "
              "4-gram loop=%.4f english-word-ratio=%.4f gate=%s" % (
                  coherence["n_prompts"],
                  coherence["distinct_2"],
                  coherence["distinct_3"],
                  coherence["fourgram_loop_rate"],
                  coherence["printable_english_word_ratio"],
                  "PASS" if coherence["gate"]["passed"] else "FAIL",
              ))
    if getattr(args, "scorecard_md", False):
        print(format_scorecard_markdown(scorecard))
    if domain_bpc:
        print("Per-domain Val BPC:", ", ".join("%s=%.4f" % (k, v["val_bpc"]) for k, v in sorted(domain_bpc.items())))
    if delta_vs_prev and delta_vs_prev.get("delta_macro_acc_norm") is not None:
        print("Delta vs previous scorecard: %+.2f pp (regressed=%s)" % (
            delta_vs_prev["delta_macro_acc_norm"], delta_vs_prev["regressed"]
        ))
    try:
        out_path = args.out or "checkpoints/scorecard.json"
        _atomic_write_json(
            out_path,
            scorecard,
            compact=compact_effective,
            max_bytes=max_artifact_bytes,
        )
        if args.jsonl_output:
            jsonl_rows = [{
                "kind": "run",
                "schema": "wubu_scorecard_jsonl",
                "timestamp": scorecard["timestamp"],
                "summary_digest": scorecard["summary_digest"],
                "config_fingerprint": scorecard["config_fingerprint"],
                "macro_average": macro_average,
                "gate_results": _collect_gate_results(scorecard),
            }]
            for name in sorted(metrics):
                metric = metrics[name]
                jsonl_rows.append({
                    "kind": "benchmark",
                    "schema": "wubu_scorecard_jsonl",
                    "name": name,
                    "summary_digest": scorecard["summary_digest"],
                    "n": metric["n_samples"],
                    "acc_norm": metric["acc_norm"],
                    "acc_raw": metric["acc_raw"],
                    "ci95_low": metric["ci95_low"],
                    "ci95_high": metric["ci95_high"],
                    "ci95_half_width": metric["ci95_half_width"],
                    "source": metric["source"],
                    "contamination_status": metric["contamination_status"],
                    "composition": metric["composition"],
                })
            _atomic_write_jsonl(
                args.jsonl_output, jsonl_rows, max_bytes=max_artifact_bytes
            )
        if args.manifest_out:
            full_manifest = _build_manifest(
                args, config, scorecard, include_snapshot=True
            )
            _atomic_write_json(
                args.manifest_out,
                full_manifest,
                compact=True,
                max_bytes=max_artifact_bytes,
            )
        if args.update_sitrep:
            _update_sitrep(args.update_sitrep, scorecard)
        if args.history_jsonl:
            _append_history_jsonl(args.history_jsonl, scorecard)
    except ScorecardError as exc:
        sys.stderr.write("[scorecard] write failed: %s\n" % exc.message)
        return exc.code
    except (EvalError, OSError) as exc:
        sys.stderr.write("[scorecard] write failed: %s\n" % exc)
        return ERROR_RUNTIME
    if config.budget_mb is not None or config.target_bpc is not None:
        status = "PASS" if budget_gate["passed"] else "FAIL"
        print("Budget gate: %s (weight_mb=%.4f, overall_bpc=%s)" % (
            status, weight_mb, str(overall_bpc)
        ))
        if not budget_gate["passed"]:
            for msg in budget_gate["failures"]:
                sys.stderr.write("[scorecard] BUDGET GATE FAIL: %s\n" % msg)
            return ERROR_GATE
    if not domain_reg_gate["passed"]:
        for msg in domain_reg_gate["failures"]:
            sys.stderr.write("[scorecard] DOMAIN REGRESSION FAIL: %s\n" % msg)
        return ERROR_GATE
    if contamination is not None and not contamination["passed"]:
        sys.stderr.write("[scorecard] CONTAMINATION FAIL: %s-gram overlap %.4f > %.4f\n" % (
            config.contamination_ngram,
            contamination["overlap_ratio"],
            config.max_contamination,
        ))
        return ERROR_GATE
    if not scorecard["long_context_gate"]["passed"]:
        for msg in scorecard["long_context_gate"]["failures"]:
            sys.stderr.write("[scorecard] LONG-CONTEXT GATE FAIL: %s\n" % msg)
        return ERROR_GATE
    if coherence is not None and not coherence["gate"]["passed"]:
        for msg in coherence["gate"]["failures"]:
            sys.stderr.write("[scorecard] COHERENCE GATE FAIL: %s\n" % msg)
        return ERROR_GATE
    return ERROR_OK


if __name__ == "__main__":
    raise SystemExit(main())
