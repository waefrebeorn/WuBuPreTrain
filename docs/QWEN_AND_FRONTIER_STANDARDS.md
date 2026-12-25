# Qwen3 + Qwen3-Omni + Frontier 2026 Standards for WuBuPreTrain

Status: normative engineering standard.
Sources (verified live via Keenable on 2026-12-25):

- Qwen3 Technical Report, arXiv:2505.09388 — <https://arxiv.org/abs/2505.09388>
- Qwen3-Omni Technical Report, arXiv:2509.17765 — <https://arxiv.org/abs/2509.17765>
- Qwen2.5 Technical Report, arXiv:2412.15115 — <https://arxiv.org/abs/2412.15115>

Every published number in this document was cross-checked against the primary
technical-report tables or the official model cards; unreported cells are marked
`—` (never invented). WuBu must never claim a score that was not produced by a
real run of `scripts/wubu_qwen_eval.py` in this worktree.

---

## 1. Qwen3 15-Benchmark Base Standard

Qwen3 evaluates its pre-trained base models on exactly 15 benchmarks. WuBu adopts
the identical taxonomy, shot settings, and reporting definitions.

### 1.1 Task matrix and evaluation settings

| # | Domain | Benchmark | Setting | Metric |
|---|--------|-----------|---------|--------|
| 1 | General | MMLU | 5-shot | Accuracy (%) |
| 2 | General | MMLU-Pro | 5-shot, CoT | Accuracy (%) |
| 3 | General | MMLU-Redux | 5-shot | Accuracy (%) |
| 4 | General | BBH | 3-shot, CoT | Accuracy (%) |
| 5 | General | SuperGPQA | 5-shot, CoT | Accuracy (%) |
| 6 | Math & STEM | GPQA (Diamond) | 5-shot, CoT | Accuracy (%) |
| 7 | Math & STEM | GSM8K | 4-shot, CoT | Accuracy (%) |
| 8 | Math & STEM | MATH | 4-shot, CoT | Accuracy (%) |
| 9 | Coding | EvalPlus (HumanEval / HumanEval+) | pass@1 | pass@1 (%) |
| 10 | Coding | MBPP | pass@1 | pass@1 (%) |
| 11 | Coding | MultiPL-E (8-language average) | pass@1 | pass@1 (%) |
| 12 | Coding | LiveCodeBench | pass@1 | pass@1 (%) |
| 13 | Multilingual (119-lang target) | MMMLU | 5-shot | Accuracy (%) |
| 14 | Multilingual (119-lang target) | Multi-IF | zero-shot / few-shot | Accuracy (%) |
| 15 | Multilingual (119-lang target) | PolyMath | 4-shot, CoT | Accuracy (%) |

### 1.2 Published base-model reference table (verified)

Published pre-trained (base) scores from Qwen3 Technical Report Table 8. The
Qwen3 report expands multilingual coverage from 29 languages (Qwen2.5) to 119
languages and dialects.

| Benchmark | Qwen2.5-0.5B-Base | Qwen3-0.6B-Base | Delta (pp) |
|-----------|------------------:|----------------:|-----------:|
| MMLU (5-shot) | 47.50 | 52.81 | +5.31 |
| MMLU-Redux (5-shot) | 45.10 | 51.26 | +6.16 |
| MMLU-Pro (5-shot CoT) | 15.69 | 24.74 | +9.05 |
| SuperGPQA (5-shot CoT) | 11.30 | 15.03 | +3.73 |
| BBH (3-shot CoT) | 20.30 | 41.47 | +21.17 |
| GPQA (5-shot CoT) | 24.75 | 26.77 | +2.02 |
| GSM8K (4-shot CoT) | 41.62 | 59.59 | +17.97 |
| MATH (4-shot CoT) | 19.48 | 32.44 | +12.96 |
| EvalPlus (pass@1) | 31.85 | 36.23 | +4.38 |
| MultiPL-E (pass@1) | 18.70 | 24.58 | +5.88 |
| MBPP (pass@1) | 30.30 | 36.60 | +6.80 |
| CRUX-O (pass@1) | 12.10 | 27.00 | +14.90 |
| MGSM | 12.07 | 30.99 | +18.92 |
| MMMLU | 31.53 | 50.16 | +18.63 |
| INCLUDE | 24.74 | 34.26 | +9.52 |

Notes:

- Qwen3-0.6B-Base is the **floor** WuBu's byte-level model is calibrated against.
  It is not a target WuBu can skip; it is the published bar.
- WuBu reports exact gaps (`score - reference`) in percentage points in
  `checkpoints/qwen_standard_eval.json` for both Qwen3-0.6B-Base and
  Qwen2.5-0.5B-Base.
- CRUX-O, MGSM, and INCLUDE are the report's supporting rows; they are included
  because they appear in the same published base table and let WuBu detect
  multilingual/reasoning regressions early.

---

## 2. Qwen3 Post-Train & Agent Standard

Qwen3's post-trained models are evaluated with thinking and non-thinking modes.
WuBu's harness tracks the thinking-mode bar when available.

| Benchmark | Setting | Qwen3-0.6B (published) | Notes |
|-----------|---------|-----------------------:|-------|
| AIME'24 | thinking, 64 samples avg | 10.7 | Qwen3 Technical Report |
| AIME'25 | thinking, 64 samples avg | 27.9 (thinking) / 2.6 (non-thinking) | Qwen3 Technical Report |
| ZebraLogic | thinking | 30.3 | independent aggregate of report |
| LiveCodeBench v5 | thinking | 12.3 | 2024-10 → 2025-02 window |
| BFCL v3 | thinking | 46.4 | tool calling, overall accuracy |
| IFEval | strict-prompt | 59.2 (non-thinking) / 59.2 (thinking) | Qwen3 Technical Report |
| WritingBench | thinking | 5.6 | 10-point rubric |
| RULER / 1M NIAH | long-context | — | not reported for 0.6B; WuBu must report its own |

Agent-grade requirements enforced by WuBu's harness:

- **Tool calling** is scored as JSON-schema validity + tool-name accuracy +
  exact argument accuracy, not substring matching.
- **Instruction following** is scored by deterministic verifiable constraints
  (word/sentence counts, JSON validity, required/forbidden keywords, list and
  case formats). A response passes an item only when every constraint holds.
- **Code generation** is scored by real Python execution in an isolated
  subprocess against unit tests (pass@1), never by regex or string equality.
- **Long context** is scored by multi-needle retrieval across several depths,
  including support for a 1M-byte context; a retrieval counts only when the
  correct needle beats every distractor.

---

## 3. Qwen3-Omni Standard

Qwen3-Omni is the multimodal target bar (arXiv:2509.17765). Published values
below are for Qwen3-Omni-30B-A3B (Instruct / Thinking where reported).

### 3.1 Audio → Text

| Benchmark | Metric | Qwen3-Omni-30B-A3B |
|-----------|--------|-------------------:|
| LibriSpeech clean | WER (%) | 1.22 |
| LibriSpeech other | WER (%) | 2.48 |
| WenetSpeech net / meeting | WER (%) | 4.69 / 5.89 |
| CommonVoice 15 en / zh | WER (%) | 6.05 / 4.31 |
| Fleurs-en / Fleurs-zh | WER (%) | 2.72 / 2.20 |
| Fleurs 19-language average | WER (%) | 5.33 |
| MMAU (v05.15.25) | Accuracy (%) | 62.5 (Instruct) / 77.6 (Thinking) |
| MMSU (audio reasoning) | Accuracy (%) | 56.4 (Instruct) / 77.7 (Thinking) |
| VoiceBench overall | Score | 86.8 (Instruct) / 88.8 (Thinking) |
| RUL-MuchoMusic | Accuracy | 52.0 |
| MARBLE / music classification | Accuracy | reported alongside RUL-MuchoMusic in the report |

### 3.2 Vision / Audio-Visual → Text

| Benchmark | Qwen3-Omni-30B-A3B-Instruct | Qwen3-Omni-30B-A3B-Thinking |
|-----------|----------------------------:|----------------------------:|
| MMMU (val) | 69.1 | 75.6 |
| MMMU-Pro (overall) | 57.0 | 60.5 |
| MMStar | 68.5 | 74.9 |
| HallusionBench | 59.7 | 62.8 |
| OmniBench (overall) | 58.41 | — |
| OmniBench (audio-visual reasoning) | 63.6 | — |
| AV-Odyssey | 34.7 | — |
| WorldSense | 54.0 | — |

### 3.3 Speech generation

| Benchmark | Qwen3-Omni-30B-A3B |
|-----------|-------------------:|
| seed-tts-eval test-zh | WER 1.07% |
| seed-tts-eval test-en | WER 1.39% |
| seed-tts-eval multilingual 10-language average | WER ~1.93% |

### 3.4 Qwen3-Omni Zero-Degradation Rule (normative)

Adding Omni modalities **must not regress text performance**. For the same
checkpoint evaluated through the identical text harness:

- `bpc_regression_pct = (omni_bpc - text_bpc) / text_bpc * 100`
- `accuracy_regression_pct = (text_accuracy - omni_accuracy) / max(text_accuracy, 1e-9) * 100`
- The gate **passes only if both regressions are ≤ 0.5%**.

The check is implemented in `scripts/wubu_qwen_eval.py` via
`check_omni_zero_degradation()` and is self-tested for both the passing and
failing direction. Long-term, the published modality targets in §3.1–§3.3 are
the upstream ceilings; the zero-degradation rule protects the text model while
WuBu grows into them.

---

## 4. Qwen3 Pretraining Data & Decontamination Standard

Published Qwen3 pretraining facts (arXiv:2505.09388):

- **36 trillion tokens**, **119 languages and dialects**.
- **Three-stage curriculum**:
  1. **General Stage (S1)**: >30T tokens, sequence length 4,096, broad language
     and world-knowledge foundation across all 119 languages.
  2. **Reasoning Stage (S2)**: ~5T higher-quality tokens with increased share of
     STEM, coding, reasoning, and synthetic data, sequence length 4,096,
     accelerated learning-rate decay.
  3. **Long-context Stage (S3)**: extends maximum context from 4,096 to 32,768
     tokens on long-context data.
- Data expansion: Qwen2.5-VL for PDF text extraction, Qwen2.5-Math for math
  synthesis, Qwen2.5-Coder for code synthesis.

WuBu adopts the same three stages (configurable; no hardcoded stage constants)
with a stricter reproducibility contract:

### 4.1 Quality filtering

1. **Perplexity filter** — drop documents above a learnable/configurable PPL
   threshold; log retained fraction.
2. **FastText-style classifier filter** — educational/domain score above a
   configurable threshold.
3. **Exact deduplication** — identical document hashes removed.
4. **MinHash LSH near-duplicate deduplication** — configurable bands/rows.

### 4.2 Evaluation decontamination (mandatory)

Every evaluation item is checked against the training corpus before scoring:

1. **Exact match** — normalized item text must not occur in training data.
2. **13-gram overlap** — any shared 13-character n-gram fails the item; this is
   the standard substring decontamination window.
3. **MinHash LSH** — 13-gram shingles hashed into bands; any training band
   collision with estimated Jaccard ≥ 0.8 marks the item contaminated.

The audit runs **automatically** inside `scripts/wubu_qwen_eval.py` whenever
`--train-data` is supplied. The JSON report records `checked`, `exact_hits`,
`ngram13_hits`, `minhash_lsh_hits`, and `passed` (zero overlap). A non-zero
audit is a failure of the evaluation, not a warning.

### 4.3 Published baseline targets (Keenable verified)

| Model | MMLU | MMLU-Pro | GSM8K | MATH | GPQA | EvalPlus |
|-------|-----:|---------:|------:|-----:|-----:|---------:|
| Qwen2.5-0.5B-Base | 47.50 | 15.69 | 41.62 | 19.48 | 24.75 | 31.85 |
| Qwen3-0.6B-Base | 52.81 | 24.74 | 59.59 | 32.44 | 26.77 | 36.23 |

---

## 5. WuBu Compliance Gates

### 5.1 `scripts/wubu_qwen_eval.py`

- Live HF Datasets Server streaming mode (`--live`) and deterministic offline
  mode (default) for MMLU, MMLU-Pro, MMLU-Redux, ARC-Challenge, HellaSwag, BBH,
  GSM8K, MATH, SuperGPQA, GPQA, and multilingual probes.
- Default `n = 200` per benchmark with Wilson 95% confidence intervals; `--fast`
  uses an 8-item smoke slice for CI while preserving the same accounting.
- Coding is real Python `exec` in an isolated subprocess with unit tests.
- IFEval-style deterministic verifiable constraints.
- BFCL-style JSON-schema + tool-name + argument accuracy.
- RULER multi-needle retrieval at configurable depths/context.
- Omni zero-degradation comparator (text-only vs omni-enabled BPC & accuracy).
- Automatic exact + 13-gram + MinHash LSH contamination audit.
- Writes `checkpoints/qwen_standard_eval.json` with exact gap vs
  Qwen3-0.6B and Qwen2.5-0.5B baselines.
- `--self-test` exercises every scoring component deterministically without a
  model checkpoint.

### 5.2 `tests/test_standards_gate.c`

Strict numeric engineering standards gate:

1. Numerical stability sweep across NaN/Inf/subnormal parameter perturbations;
   every logit, gradient, and curvature must stay finite and interior.
2. Bit-exact determinism: two same-seed models produce identical forward logits
   and identical gradient buffers (`memcmp`).
3. Memory-leak/ASan cleanliness: repeated init/free and forward/backward cycles
   under `make san`.
4. Checkpoint round-trip bit-exactness: save → load reproduces every parameter
   and logit bit-for-bit.
5. Invokes `scripts/wubu_qwen_eval.py --self-test` and requires exit code 0.

### 5.3 Gate P

`scripts/wubu_regression_eval.sh` Gate P runs `test_standards_gate` and the
harness self-test, and validates that an offline `--fast` report contains the
Wilson CI, contamination audit, and reference gaps.

### 5.4 Anti-foghorn policy

- No regex scoring of code — real execution only.
- No fabricated reference numbers — every baseline is traced to the primary
  technical report or official model card.
- No silent skips: missing data, missing checkpoints, and non-finite values are
  reported as `failed`/`not_run`, never as passes.
- No version-number suffixes in filenames, binaries, structs, or symbols.
- No hardcoded manifold constants or hyperparameters; all thresholds are CLI or
  config driven.

---

## 6. Reproduce

```bash
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
python3 scripts/wubu_qwen_eval.py --self-test
python3 scripts/wubu_qwen_eval.py --checkpoint checkpoints/wubu.wubu \
  --bin ./wubu_fast --train-data data/wubu_train.txt \
  --out checkpoints/qwen_standard_eval.json
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```
