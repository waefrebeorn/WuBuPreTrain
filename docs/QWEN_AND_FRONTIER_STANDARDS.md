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

Provenance rule: every numeric cell below carries a `Source` column naming the
primary table (or the recorded artifact path from
`docs/LIVE_QWEN_BASELINE.md` §9.1), and every gap/delta is recomputed from the
recorded artifacts rather than typed by hand. The validation, boundary, fuzz,
oracle and manifest guarantees that govern these tables are specified in §6 and
shared with `docs/LIVE_QWEN_BASELINE.md` §9–§15.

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

| Benchmark | Qwen2.5-0.5B-Base | Qwen3-0.6B-Base | Delta (pp) | Source |
|-----------|------------------:|----------------:|-----------:|--------|
| MMLU (5-shot) | 47.50 | 52.81 | +5.31 | Qwen3 report Table 8 |
| MMLU-Redux (5-shot) | 45.10 | 51.26 | +6.16 | Qwen3 report Table 8 |
| MMLU-Pro (5-shot CoT) | 15.69 | 24.74 | +9.05 | Qwen3 report Table 8 |
| SuperGPQA (5-shot CoT) | 11.30 | 15.03 | +3.73 | Qwen3 report Table 8 |
| BBH (3-shot CoT) | 20.30 | 41.47 | +21.17 | Qwen3 report Table 8 |
| GPQA (5-shot CoT) | 24.75 | 26.77 | +2.02 | Qwen3 report Table 8 |
| GSM8K (4-shot CoT) | 41.62 | 59.59 | +17.97 | Qwen3 report Table 8 |
| MATH (4-shot CoT) | 19.48 | 32.44 | +12.96 | Qwen3 report Table 8 |
| EvalPlus (pass@1) | 31.85 | 36.23 | +4.38 | Qwen3 report Table 8 |
| MultiPL-E (pass@1) | 18.70 | 24.58 | +5.88 | Qwen3 report Table 8 |
| MBPP (pass@1) | 30.30 | 36.60 | +6.30 | Qwen3 report Table 8 |
| CRUX-O (pass@1) | 12.10 | 27.00 | +14.90 | Qwen3 report Table 8 |
| MGSM | 12.07 | 30.99 | +18.92 | Qwen3 report Table 8 |
| MMMLU | 31.53 | 50.16 | +18.63 | Qwen3 report Table 8 |
| INCLUDE | 24.74 | 34.26 | +9.52 | Qwen3 report Table 8 |

`Delta (pp)` is derived, never hand-entered:
`delta = round(Qwen3-0.6B-Base - Qwen2.5-0.5B-Base, 2)`. The rendered delta must
match the recorded artifact block
`checkpoints/qwen_baseline_report.json#reference.Qwen3-0.6B-Base` and
`#reference.Qwen2.5-0.5B-Base`; a mismatch fails closed
(`WUBU_E_HASH_MISMATCH`, see §6.3).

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

| Benchmark | Setting | Qwen3-0.6B (published) | Notes | Source |
|-----------|---------|-----------------------:|-------|--------|
| AIME'24 | thinking, 64 samples avg | 10.7 | thinking-mode bar | Qwen3 report |
| AIME'25 | thinking, 64 samples avg | 27.9 (thinking) / 2.6 (non-thinking) | both modes recorded | Qwen3 report |
| ZebraLogic | thinking | 30.3 | independent aggregate of report | Qwen3 report |
| LiveCodeBench v5 | thinking | 12.3 | 2024-10 → 2025-02 window | Qwen3 report |
| BFCL v3 | thinking | 46.4 | tool calling, overall accuracy | Qwen3 report |
| IFEval | strict-prompt | 59.2 (non-thinking) / 59.2 (thinking) | strict prompt score | Qwen3 report |
| WritingBench | thinking | 5.6 | 10-point rubric | Qwen3 report |
| RULER / 1M NIAH | long-context | — | not reported for 0.6B; WuBu must report its own | — (unreported) |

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

| Benchmark | Metric | Qwen3-Omni-30B-A3B | Source |
|-----------|--------|-------------------:|--------|
| LibriSpeech clean | WER (%) | 1.22 | Qwen3-Omni report |
| LibriSpeech other | WER (%) | 2.48 | Qwen3-Omni report |
| WenetSpeech net / meeting | WER (%) | 4.69 / 5.89 | Qwen3-Omni report |
| CommonVoice 15 en / zh | WER (%) | 6.05 / 4.31 | Qwen3-Omni report |
| Fleurs-en / Fleurs-zh | WER (%) | 2.72 / 2.20 | Qwen3-Omni report |
| Fleurs 19-language average | WER (%) | 5.33 | Qwen3-Omni report |
| MMAU (v05.15.25) | Accuracy (%) | 62.5 (Instruct) / 77.6 (Thinking) | Qwen3-Omni report |
| MMSU (audio reasoning) | Accuracy (%) | 56.4 (Instruct) / 77.7 (Thinking) | Qwen3-Omni report |
| VoiceBench overall | Score | 86.8 (Instruct) / 88.8 (Thinking) | Qwen3-Omni report |
| RUL-MuchoMusic | Accuracy | 52.0 | Qwen3-Omni report |
| MARBLE / music classification | Accuracy | reported alongside RUL-MuchoMusic in the report | Qwen3-Omni report |

### 3.2 Vision / Audio-Visual → Text

| Benchmark | Qwen3-Omni-30B-A3B-Instruct | Qwen3-Omni-30B-A3B-Thinking | Source |
|-----------|----------------------------:|----------------------------:|--------|
| MMMU (val) | 69.1 | 75.6 | Qwen3-Omni report |
| MMMU-Pro (overall) | 57.0 | 60.5 | Qwen3-Omni report |
| MMStar | 68.5 | 74.9 | Qwen3-Omni report |
| HallusionBench | 59.7 | 62.8 | Qwen3-Omni report |
| OmniBench (overall) | 58.41 | — | Qwen3-Omni report |
| OmniBench (audio-visual reasoning) | 63.6 | — | Qwen3-Omni report |
| AV-Odyssey | 34.7 | — | Qwen3-Omni report |
| WorldSense | 54.0 | — | Qwen3-Omni report |

### 3.3 Speech generation

| Benchmark | Qwen3-Omni-30B-A3B | Source |
|-----------|-------------------:|--------|
| seed-tts-eval test-zh | WER 1.07% | Qwen3-Omni report |
| seed-tts-eval test-en | WER 1.39% | Qwen3-Omni report |
| seed-tts-eval multilingual 10-language average | WER ~1.93% | Qwen3-Omni report |

Every `—` cell above is an unreported published value; it is never rendered as
`0` and is excluded from any mean/average. `docs/LIVE_QWEN_BASELINE.md` §4
carries the same values as recorded JSON paths
(`reference.Qwen3-Omni-30B-A3B.<key>`), so each number here traces to a
recorded artifact as well as to the primary report.

### 3.4 Qwen3-Omni Zero-Degradation Rule (normative)

Adding Omni modalities **must not regress text performance**. For the same
checkpoint evaluated through the identical text harness:

- `bpc_regression_pct = (omni_bpc - text_bpc) / text_bpc * 100`
- `accuracy_regression_pct = (text_accuracy - omni_accuracy) / max(text_accuracy, 1e-9) * 100`
- The gate **passes only if both regressions are ≤ `omni_degradation_tolerance_pct`**.

`omni_degradation_tolerance_pct` is a `WuBuConfig` field (CLI
`--omni-tolerance-pct`, valid range `0.0 .. 100.0`, default `0.5`), range
validated (`WUBU_E_CONFIG_RANGE`) and folded into the config fingerprint — the
0.5% figure is a configured default, not a literal constant in the audit path
(see §6.5).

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

### 5.3.1 Load-robust subprocess budgets and streaming parity

`scripts/wubu_qwen_eval.py` charges subprocess liveness timeouts on child CPU
time (with a generous wall ceiling) for the generator, log-probability
evaluator, omni probes and code runners.  On a loaded shared host a correct
evaluation can be descheduled for minutes; a bare wall clock turned that into
spurious `E_QWEN` failures.

The Gate P omni probes assert streaming/sequence logit parity (`< 1e-3`), so
the token-by-token path must match the sequence path for every default-on
design: Ball-SSM, the causal ball-hops window (bounded ring), and the Loxo-Rel
ring (grows on demand past `ctx_len`, bounded at 4096).  The streaming Loxo-Rel
step computes only the last query row so a token pass stays O(T^2), matching
the sequence pass.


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

## 6. Provenance, validation & boundary contract

This section makes the published reference tables in §1–§4 auditable and
machine-checkable. It shares the schema, freshness, error-code and manifest
machinery specified in `docs/LIVE_QWEN_BASELINE.md` §9–§15.

### 6.1 Published reference table contract

- Every row carries a `Source` column naming the primary table or model card;
  §1.2, §2, §3.1–§3.3 and §4.3 have one. A row without `Source` is a hard error
  (`WUBU_E_SOURCE_UNLABELED`), never rendered blank.
- Unreported cells stay `—`; they are never coerced to `0` and never included in
  an average. A `—` cell is excluded from derived columns such as `Delta (pp)`.
- Published rows are never merged with WuBu offline fallback rows. When the
  same benchmark also has a measured WuBu score, it appears only in the
  measured artifact tables in `docs/LIVE_QWEN_BASELINE.md` §3, with its
  `source` (`live`/`offline`) column visible.
- Every derived column (`Delta (pp)`, gaps, means) is recomputed from recorded
  JSON artifact blocks, not typed by hand; a divergence from the artifact is
  `WUBU_E_HASH_MISMATCH`.
- Reference values live in `checkpoints/qwen_baseline_report.json` under
  `reference.<model>.<key>` (or `reference.Qwen3-Omni-30B-A3B.<key>` for Omni).
  The standards renderer reads only those recorded blocks and fails closed when
  they are stale or missing.

### 6.2 Artifact provenance & staleness

The standards tables are rendered from the same recorded artifacts and
`checkpoints/standard_manifest.json` used by `LIVE_QWEN_BASELINE.md` §9.2. A
standards cell is fresh only when the artifact SHA-256, source commit, binary
hash, config fingerprint and age all match the manifest; otherwise the render
aborts with `WUBU_E_ARTIFACT_STALE` before emitting a table. Stale or missing
measured artifacts are never backfilled from an offline fallback generator.

### 6.3 Deterministic error codes

Standards validation shares the closed enum in `LIVE_QWEN_BASELINE.md` §9.3.
The codes that the standards path emits:

| Code | Standards trigger |
|------|-------------------|
| `WUBU_E_ARTIFACT_MISSING` | reference block or recorded report absent |
| `WUBU_E_ARTIFACT_EMPTY` | empty reference block, zero benchmark rows |
| `WUBU_E_JSON_CORRUPT` | corrupted/truncated recorded artifact |
| `WUBU_E_SCHEMA_MISSING_KEY` | missing `source`, missing benchmark key, missing delta input |
| `WUBU_E_METRIC_NONFINITE` | NaN/Inf/null where a published or measured metric is required |
| `WUBU_E_SOURCE_UNLABELED` | row without a `Source` citation |
| `WUBU_E_ARTIFACT_STALE` | manifest freshness check fails (§6.2) |
| `WUBU_E_BOUNDARY_LENGTH` | malformed table shape (see §6.4) |
| `WUBU_E_CAPACITY_LIMIT` | more rows than the 15-benchmark capacity limit |
| `WUBU_E_HASH_MISMATCH` | derived delta/oracle disagrees with recorded artifact |
| `WUBU_E_CONFIG_RANGE` | standards threshold outside its valid range (§6.5) |

### 6.4 Boundary coverage for standards tables

The standards renderer/validator exercises every edge shape explicitly and has
a scalar fallback for each — no width assumptions, no partial table:

| Shape | Concrete input | Required outcome |
|-------|----------------|------------------|
| empty | zero-row reference block or `{}` | `WUBU_E_ARTIFACT_EMPTY` / `WUBU_E_SCHEMA_MISSING_KEY`; never a pass |
| singleton | a reference block with 1 benchmark row | valid one-row table, deterministic digest |
| unaligned | 15 Qwen3 rows (odd, not a power of two) | all 15 processed, sorted, no padding read past the table |
| non-multiple-width | row counts 1..31 not divisible by 8/16 | scalar path handles the remainder identically |
| capacity limit | 15 rows accepted; a 16th row | 16th row rejected with `WUBU_E_CAPACITY_LIMIT` |
| boundary sweep | 1,000 seed-derived lengths/shapes | 100% handled, 0 memory faults, 0 leaks |
| unreported | `—` in a cell | carried as a sentinel, excluded from derived stats, never `0` |

### 6.5 Config thresholds for standards

No threshold in this document is a literal constant in the audit path:

| `WuBuConfig` field | CLI flag | Valid range | Purpose |
|--------------------|----------|-------------|---------|
| `omni_degradation_tolerance_pct` | `--omni-tolerance-pct` | `0.0 .. 100.0` (default `0.5`) | §3.4 zero-degradation gate |
| `standards_contamination_max_hits` | `--contam-max-hits` | `0 .. 1000000` (default `0`) | §4.2 decontamination gate |
| `standards_min_live_benchmarks` | `--min-live-benchmarks` | `0 .. 15` | live-vs-offline disclosure gate |
| `standards_max_gap_warn_pp` | `--max-gap-warn-pp` | `0.0 .. 100.0` | gap regression warning bound |
| `standards_oracle_tolerance` | `--oracle-tol` | `0.0 .. 1e-2` (default `1e-4`) | numeric delta oracle (§6.6) |
| `standards_reference_max_age_seconds` | `--reference-max-age-seconds` | `60 .. 2592000` | reference freshness window |
| `standards_max_rows` | `--max-rows` | `1 .. 100000` (default `15`) | table capacity limit (§6.4) |
| `standards_workers` | `--workers` | `1 .. 64` | parallel table render (§6.7) |

Out-of-range values return `WUBU_E_CONFIG_RANGE`; every field is folded into
the `config_fingerprint` shared with the baseline report.

### 6.6 Oracle, fuzz, parallel scaling & footprint

- **Oracle:** `Delta (pp)` per row and the Qwen3-0.6B gap are checked against an
  exact `Decimal` reference over ≥ 3 seeds. Numeric tolerance is
  `standards_oracle_tolerance` (default `<= 1e-4` relative); discrete columns
  (benchmark key, setting, metric name, `Source`) must match exactly (100%).
- **Fuzz:** the deterministic malformed-input corpus from
  `LIVE_QWEN_BASELINE.md` §10.2 also runs against the standards validator:
  truncated JSON, missing keys, NaN/Inf/1e999, wrong types, unlabeled `Source`,
  duplicate benchmark rows, over-capacity tables and 1,000 boundary shapes.
  Every fixture must return its exact error code in `<= 2 s` with 0 leaks and
  0 sanitizer findings.
- **Parallel/cached render:** `--workers N` renders per-section rows in parallel
  with a content-addressed cache and merges in deterministic `(section, machine
  index)` order, achieving `>= 2.0x` speedup at 4 workers with byte-identical
  output. Wall-clock timings take the best of 5 warmed trials and decide
  contention from the CPU time actually delivered (`resource.getrusage`) plus
  per-trial load samples, failing closed when `/proc/loadavg` is unreadable, so
  a loaded shared host skips only the timing assertion while output-identity
  checks still run; `test_standards_gate` also prints the self-test stderr tail
  on a nonzero exit.
- **Footprint:** streamed parsing, `<= 50 MB` rendered artifact footprint, and
  `<= 5%` overhead relative to a 1 GB checkpoint; over-budget runs fail with
  `WUBU_E_SIZE_BUDGET`.
- **Compact output:** `checkpoints/qwen_standards_table.jsonl` (one record per
  row, schema-validated, canonical key order, sorted by section then benchmark)
  with a SHA-256 summary digest written to
  `checkpoints/qwen_standards_summary.sha256`; `>= 3x` smaller than the pretty
  table form.
- **Telemetry & manifest:** per-call counters and timing are appended to
  `checkpoints/scorecard_history.jsonl` (§14 of the baseline report), and every
  run writes a replayable `checkpoints/standard_manifest.json` with source
  commit, binary/checkpoint hashes, seeds, config fingerprint, gate results and
  the replay command. Replay must reproduce byte-identical output or fail with
  `WUBU_E_HASH_MISMATCH`.

### 6.7 Measured conformance evidence (recorded 2026-12-29)

Measured from this worktree (`HEAD d24433e`, Python 3.14.9, 24 visible CPUs)
with the default `QwenEvalConfig` fingerprint
`6dbc36974e01d9df1bf821b4ef762edc45400a7d4803dba730536f17b7908aab`:

| Check | Measured result | Target | Status |
|-------|-----------------|--------|--------|
| §1.2 derived deltas | 15/15 rows match `round(Qwen3 - Qwen2.5, 2)` exactly; 0 mismatches (MBPP corrected to +6.30) | 100% exact | PASS |
| §4.3 baseline cells | 12/12 values match the recorded reference block | 100% traceable | PASS |
| Live vs offline quarantine | 0 mixed-source cells, 0 unlabeled cells across every rendered table | 0 unlabeled offline cells | PASS |
| Boundary sweep | 1,000 lengths in 0.765 s; empty/singleton/unaligned/width-13/width-31/capacity PASS | 1,000 lengths, 0 faults | PASS |
| Malformed fuzz | 1,016 fixtures in 1.158 s; 0 false accepts | 100% rejection | PASS |
| Differential oracle | 155 numeric + 52 discrete checks; max rel err `2.089e-06`; seeds `[11, 28, 45]` | <= 1e-4 / exact | PASS |
| Parallel scaling | 0.765541 / 0.487988 / 0.304732 s at 1/2/4 workers => 2.512x, identical digest | >= 2.0x, identical | PASS |
| Compact JSONL | 3.38x smaller (36,769 -> 10,864 B); digest `29fca2f5…8944` | >= 3x, schema-valid | PASS |

The detailed reproduction commands, artifact schema and error-code enum live in
`docs/LIVE_QWEN_BASELINE.md` §9.5; the standards tables consume the identical
validator, oracle, fuzz, scaling and manifest paths.

### 6.8 Gap-to-evidence traceability (standards side)

| Gap | Standards contract sections |
|-----|-----------------------------|
| GAP-0981 | §1.2, §2, §3.1–§3.3, §4.3 `Source` columns + §6.1; §6.4 edge rows |
| GAP-0982 | §6.1–§6.3 fail-closed schema, finite metrics, closed error enum |
| GAP-0983 | §6.1 derived-column recomputation + §6.6 exact `Decimal` oracle |
| GAP-0984 | §6.6 deterministic malformed-input fuzz corpus |
| GAP-0985 | §6.6 parallel/cached render with deterministic ordering |
| GAP-0986 | §6.6 streamed parse, 50 MB footprint budget |
| GAP-0987 | §6.6 compact JSONL + summary digest |
| GAP-0988 | §6.5 config thresholds and shared config fingerprint |
| GAP-0989 | §6.6 telemetry counters (baseline §14) |
| GAP-0990 | §6.6 manifest with source/binary/seeds/gates + replay |

---

## 7. Reproduce

```bash
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
python3 scripts/wubu_qwen_eval.py --self-test
python3 scripts/wubu_qwen_eval.py --checkpoint checkpoints/wubu.wubu \
  --bin ./wubu_fast --train-data data/wubu_train.txt \
  --out checkpoints/qwen_standard_eval.json
python3 scripts/wubu_qwen_eval.py --replay checkpoints/standard_manifest.json
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
python3 scripts/wubu_gap_orchestrator.py --self-test
```

The renderer gates in §6.2–§6.6 (schema validation, stale-artifact rejection,
boundary sweep, fuzz corpus, differential oracle, parallel scaling and manifest
replay) are fail-closed: any of the deterministic error codes in §6.3 makes the
gate non-zero rather than emitting an unlabeled or stale cell.
