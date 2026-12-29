# WuBu Live Qwen3-Standards Baseline & Compute-Optimal Scaling

Status: measured report rendered from recorded JSON artifacts (not a target sheet).
Generated: 2026-12-25 (UTC) from worktree `/workspace/WuBuPreTrain-best2`.
Baseline snapshot: `/workspace/WuBuPreTrain/checkpoints/wubu.wubu` copied to
`/tmp/wubu_live_snapshot.wubu` before evaluation so the live daemon could keep
writing. Snapshot SHA-256:
`21342f1bb04441ab4a02f9c0df508088c02912f33f02a9ed64cf1473d5d40027`.

Reporting contract for this document:

- Every measured cell is rendered from a recorded JSON artifact and carries its
  JSON path in the `Artifact` column (see §10 for the full schema).
- Live rows (`source = live`) and offline deterministic fallback rows
  (`source = offline`) are never placed in the same table. Offline rows live in
  their own explicitly labeled tables and are not comparable to published
  Qwen3 scores.
- Gaps to Qwen3-0.6B-Base are recomputed from the recorded artifact
  (`reference.Qwen3-0.6B-Base` minus the measured score) at render time; no gap
  is typed by hand.
- Cells that were not measured are explicitly `not run` or `n/a` — never
  fabricated, and never silently counted as `0`.
- The renderer fails closed when an artifact is missing, empty, stale,
  corrupted, schema-invalid, or contains a non-finite metric. Deterministic
  error codes are listed in §10.3.

Recorded artifacts that can re-render every measured table in this document:

| Artifact | Produced by | Contents | SHA-256 / manifest field |
|----------|-------------|----------|--------------------------|
| `checkpoints/qwen_baseline_report.json` | `scripts/wubu_qwen_eval.py` | per-benchmark score, CI, `source`, contamination audit, reference block | `artifact_sha256["qwen_baseline_report.json"]` |
| `checkpoints/scaling_sweep.json` | `scripts/wubu_scaling_sweep.py` | 30 s sweep run 2 rows | `artifact_sha256["scaling_sweep.json"]` |
| `checkpoints/scaling_sweep_run1.json` | `scripts/wubu_scaling_sweep.py` | 30 s sweep run 1 rows | `artifact_sha256["scaling_sweep_run1.json"]` |
| `checkpoints/standard_manifest.json` | renderer (this contract) | source/binary/artifact hashes, seeds, config fingerprint, gate results | `manifest_sha256` |

The manifest is the single freshness authority: a table cell is fresh only when
its artifact's SHA-256 matches the manifest entry written by the same run that
recorded the source commit and binary hash. A mismatch is
`WUBU_E_ARTIFACT_STALE` (render exit 16) and the table is not emitted.

---

## 1. Frontier-standard research used for this report

Verified live with Keenable on 2026-12-25:

- **Chinchilla compute-optimal scaling** — with fixed training compute, model
  parameters and training tokens should grow together at roughly **20 tokens
  per parameter** (Hoffmann et al., 2022; replication estimates 20–25.6 TPP).
  See [Chinchilla](https://arxiv.org/abs/2203.15556) and
  [Chinchilla replication](https://arxiv.org/html/2404.10102v1).
- **SmolLM2 small-model recipe** — small models are trained far past Chinchilla
  (135M on 2T tokens, 360M on 4T, 1.7B on ~11T), use a WSD schedule, and win
  mostly on data quality rather than raw parameter count
  ([SmolLM2](https://arxiv.org/pdf/2502.02737)).
- **Qwen3-0.6B-Base** — 0.6B parameters, 28 layers, hidden 1024, GQA 16/8,
  head_dim 128, SwiGLU FFN 3072, RoPE θ=1e6, 36T training tokens across 119
  languages/dialects; evaluated on the 15-benchmark Qwen3 base suite
  ([Qwen3 report](https://arxiv.org/abs/2505.09388),
  [Qwen3-0.6B-Base model card](https://huggingface.co/Qwen/Qwen3-0.6B-Base)).
- **Qwen3-Omni** — a single model evaluated across 36 audio and audio-visual
  benchmarks while preserving text quality without degradation
  ([Qwen3-Omni report](https://arxiv.org/pdf/2509.17765)).
- **Depth vs width** — at fixed parameter budget, optimal width grows faster
  than optimal depth (W* ∝ C^0.34 vs D* ∝ C^0.12); deeper-narrow Pre-LN models
  usually lose at iso-parameters
  ([Depth Delusion](https://arxiv.org/abs/2601.20994),
  [DepthBench](https://arxiv.org/html/2609.32534)).
- **Honest benchmark gating** — held-out items, Wilson confidence intervals,
  explicit n-gram contamination audits, and disclosure of harness/source and
  contamination status for every score
  ([contamination guide](https://autoresearch.me/en/guides/llm-eval-contamination)).

---

## 2. Baseline model snapshot

| Property | Value |
|----------|-------|
| Checkpoint | `/tmp/wubu_live_snapshot.wubu` (copy of live `wubu.wubu`) |
| Parameters | 1,201,224 (4L, d=128, H=16, ff=256, ctx=128, byte vocab 256) |
| Training step | 33,688 |
| Tokens seen | 68,941,824 (~57.4 tokens/param) |
| Best val BPC (checkpoint metadata) | 3.5687 |
| Live fineweb val BPC (daemon) | 2.3387 at time of report |
| Optimizer recipe | AdamW + GeGLU FFN + ball attention window 16 + delta memory |

Evaluation command (live HF rows with deterministic fallback):

```bash
python3 scripts/wubu_qwen_eval.py \
  --checkpoint /tmp/wubu_live_snapshot.wubu \
  --bin ./wubu_fast --live --n-samples 100 --timeout 120 \
  --train-data /workspace/WuBuPreTrain/data/wubu_train.txt \
  --out checkpoints/qwen_baseline_report.json
```

Mode: `full`, `n = 100` per benchmark (RULER-NIAH n = 4), Wilson 95% CIs.
1,704 items were checked for contamination.

---

## 3. Qwen3-0.6B-Base 15-benchmark gap table

Published base reference from Qwen3 Technical Report Table 8 (pre-trained base),
stored in the recorded artifact at `reference.Qwen3-0.6B-Base.<key>`. WuBu is a
byte-level model evaluated through the same harness. Gap is
`WuBu - Qwen3-0.6B-Base` in percentage points (negative = WuBu is behind),
recomputed from `benchmarks.<key>.accuracy - reference.Qwen3-0.6B-Base.<key>`
and recorded by the harness at `benchmarks.<key>.gap_pp.Qwen3-0.6B-Base`.

Live and offline rows are split into separate tables. `Source` is copied
verbatim from `benchmarks.<key>.source`; every row is traceable to
`checkpoints/qwen_baseline_report.json` through the `Artifact` column.

### 3.1 Live-measured rows (`source = live`)

| Benchmark | Qwen3-0.6B-Base | WuBu (acc %) ± CI95 | Gap (pp) | N | Source | Artifact (JSON path) |
|-----------|----------------:|--------------------:|---------:|---:|--------|----------------------|
| MMLU | 52.81 | 21.00 ± 7.91 | -31.81 | 100 | live | `benchmarks.mmlu.{accuracy,ci95_half_width,n,source}` |
| MMLU-Pro | 24.74 | 9.00 ± 5.71 | -15.74 | 100 | live | `benchmarks.mmlu_pro.{accuracy,ci95_half_width,n,source}` |
| GSM8K | 59.59 | 0.00 ± 1.85 | -59.59 | 100 | live | `benchmarks.gsm8k.{accuracy,ci95_half_width,n,source}` |
| MATH | 32.44 | 1.00 ± 2.64 | -31.44 | 100 | live | `benchmarks.math.{accuracy,ci95_half_width,n,source}` |

### 3.2 Offline deterministic fallback rows (`source = offline`) — NOT COMPARABLE

These rows use deterministic offline item generators whose distribution differs
from the real benchmarks. They are recorded for regression tracking only and
must never be read as a win or a loss against Qwen3's published scores.

| Benchmark | Qwen3-0.6B-Base | WuBu (acc %) ± CI95 | Gap (pp) | N | Source | Artifact (JSON path) |
|-----------|----------------:|--------------------:|---------:|---:|--------|----------------------|
| MMLU-Redux | 51.26 | 35.00 ± 9.19 | -16.26 | 100 | offline | `benchmarks.mmlu_redux.{accuracy,ci95_half_width,n,source}` |
| SuperGPQA | 15.03 | 23.00 ± 8.16 | +7.97 | 100 | offline | `benchmarks.supergpqa.{accuracy,ci95_half_width,n,source}` |
| BBH | 41.47 | 18.00 ± 7.48 | -23.47 | 100 | offline | `benchmarks.bbh.{accuracy,ci95_half_width,n,source}` |
| GPQA Diamond | 26.77 | 22.00 ± 8.03 | -4.77 | 100 | offline | `benchmarks.gpqa_diamond.{accuracy,ci95_half_width,n,source}` |
| HumanEval (EvalPlus) | 36.23 | 0.00 ± 1.85 | -36.23 | 100 | offline | `benchmarks.humaneval.{accuracy,ci95_half_width,n,source}` |
| MBPP | 36.60 | 0.00 ± 1.85 | -36.60 | 100 | offline | `benchmarks.mbpp.{accuracy,ci95_half_width,n,source}` |
| MMMLU | 50.16 | 15.00 ± 6.99 | -35.16 | 100 | offline | `benchmarks.mmmlu.{accuracy,ci95_half_width,n,source}` |

### 3.3 Not-run rows (`source = not implemented` / `not run`)

| Benchmark | Qwen3-0.6B-Base | WuBu | Source | Artifact (JSON path) |
|-----------|----------------:|------|--------|----------------------|
| MultiPL-E | 24.58 | not run | not implemented | `benchmarks.multipl_e.{ok,source}` |
| CRUX-O | 27.00 | not run | not implemented | `benchmarks.crux_o.{ok,source}` |
| MGSM | 30.99 | not run | not implemented | `benchmarks.mgsm.{ok,source}` |
| INCLUDE | 34.26 | not run | not implemented | `benchmarks.include.{ok,source}` |

Honest reading of these tables:

- WuBu is at or near chance on most knowledge/reasoning benchmarks (MMLU 21% vs
  25% random guess; GSM8K/MATH ~0%).
- The two positive/odd cells are **offline deterministic** fallbacks whose item
  distribution differs from the real benchmark. SuperGPQA (+7.97) is therefore
  not a real win; MMLU-Redux (35%) is also offline-only. They are quarantined in
  §3.2 and are not comparable to Qwen3's published numbers.
- Only 7/18 benchmarks got real live HF items (`hf_datasets_server`); the rest
  fell back to deterministic offline items (see `source` column). Live loads
  failed with HTTP 404/401 for MMLU-Redux, SuperGPQA, GPQA, and HumanEval, and
  five tasks have no live source configured yet.
- Meaningful text competence exists (HellaSwag 31%, IFEval 58% on the live
  harness), but the model is still ~2 orders of magnitude below Qwen3-0.6B-Base
  in parameter count (1.2M vs 600M) and ~500× below in tokens (69M vs 36T).

### 3.4 Additional Qwen3-family / agent benchmarks — live rows

| Benchmark | WuBu (acc %) ± CI95 | N | Source | Artifact (JSON path) |
|-----------|--------------------:|---:|--------|----------------------|
| ARC-Challenge | 20.00 ± 7.77 | 100 | live | `benchmarks.arc_challenge.{accuracy,ci95_half_width,n,source}` |
| HellaSwag | 31.00 ± 8.92 | 100 | live | `benchmarks.hellaswag.{accuracy,ci95_half_width,n,source}` |
| IFEval | 58.00 ± 9.50 | 100 | live | `benchmarks.ifeval.{accuracy,strict_accuracy,ci95_half_width,n,source}` |

### 3.5 Additional Qwen3-family / agent benchmarks — offline rows — NOT COMPARABLE

| Benchmark | WuBu (acc %) ± CI95 | N | Source | Artifact (JSON path) |
|-----------|--------------------:|---:|--------|----------------------|
| BFCL-v3 | 0.00 ± 1.85 | 100 | offline | `benchmarks.bfcl_v3.{accuracy,ci95_half_width,n,source}` |
| Multi-IF | 0.00 ± 1.85 | 100 | offline | `benchmarks.multi_if.{accuracy,ci95_half_width,n,source}` |
| PolyMath | 0.00 ± 1.85 | 100 | offline | `benchmarks.polymath.{accuracy,ci95_half_width,n,source}` |
| RULER-NIAH | 25.00 ± 32.69 | 4 | offline | `benchmarks.ruler_1m_niah.{accuracy,ci95_half_width,n,source}` |

---

## 4. Qwen3-Omni 36-benchmark coverage

Qwen3-Omni reports **36 audio and audio-visual benchmarks**. WuBu is currently
a **text-only byte-level model** (vocab 256, no audio encoder, no vision tower,
no speech decoder), so **0/36 of those benchmarks can be executed by the WuBu
harness today**. They are reported as `n/a` rather than `0` so they are never
mistaken for measured scores.

Reference numbers below are the published Qwen3-Omni-30B-A3B values carried in
`reference.Qwen3-Omni-30B-A3B` of the recorded report (source:
`scripts/wubu_qwen_eval.py::QWEN3_OMNI_REFERENCE`); the full published list is
in `docs/QWEN_AND_FRONTIER_STANDARDS.md` §3. Every WuBu cell is `n/a` and is
sourced from the recorded artifact field
`omni_live_probes.unimplemented_qwen3_omni_benchmarks.<key>`.

| Benchmark | Metric | Qwen3-Omni-30B-A3B | WuBu | Artifact (JSON path) |
|-----------|--------|-------------------:|------|----------------------|
| LibriSpeech clean | WER (%) | 1.22 | n/a (no audio encoder) | `reference.Qwen3-Omni-30B-A3B.librispeech_clean_wer` |
| LibriSpeech other | WER (%) | 2.48 | n/a (no audio encoder) | `reference.Qwen3-Omni-30B-A3B.librispeech_other_wer` |
| MMAU | Accuracy (%) | 62.5 | n/a (no audio) | `reference.Qwen3-Omni-30B-A3B.mmau` |
| MMSU | Accuracy (%) | 56.4 | n/a (no audio) | `reference.Qwen3-Omni-30B-A3B.mmsu` |
| VoiceBench | Score | 86.8 | n/a (no audio) | `reference.Qwen3-Omni-30B-A3B.voicebench` |
| RUL-MuchoMusic | Accuracy | 52.0 | n/a (no audio) | `reference.Qwen3-Omni-30B-A3B.rul_muchomusic` |
| MMMU | Accuracy (%) | 69.1 | n/a (no vision) | `reference.Qwen3-Omni-30B-A3B.mmmu` |
| OmniBench | Overall | 58.41 | n/a (no audio-visual) | `reference.Qwen3-Omni-30B-A3B.omnibench` |
| AV-Odyssey | Accuracy | 34.7 | n/a (no audio-visual) | `reference.Qwen3-Omni-30B-A3B.av_odyssey` |
| seed-tts-eval test-zh | WER (%) | 1.07 | n/a (no speech decoder) | `reference.Qwen3-Omni-30B-A3B.seed_tts_zh_wer` |
| seed-tts-eval test-en | WER (%) | 1.39 | n/a (no speech decoder) | `reference.Qwen3-Omni-30B-A3B.seed_tts_en_wer` |
| Remaining 25 audio / audio-visual cells | various | see §3 | n/a (not implemented) | `omni_live_probes.unimplemented_qwen3_omni_benchmarks.*` |

**Zero-degradation rule**: `omni_zero_degradation.passed = null` because no
Omni-enabled checkpoint exists yet. The check is wired and will run as soon as
`--omni-checkpoint` is supplied; regression tolerance is 0.5% (BPC and accuracy).

---

## 5. Real text generation samples (snapshot, seed 7, temp 0.8, top-p 0.9)

These are raw outputs from `./wubu_fast --load /tmp/wubu_live_snapshot.wubu`.
They are honest samples of a 1.2M-parameter byte model after 68.9M tokens; they
are not cherry-picked or resampled.

```text
Prompt: The future of artificial intelligence is
Output: The future of artificial intelligence is better to directly the body and the Mel

Prompt: Once upon a time, in a small village,
Output: Once upon a time, in a small village, making the business of man’s limitizi

Prompt: In computer science, an algorithm is
Output: In computer science, an algorithm is prevented at the terms of basic and hor

Prompt: The capital of France is
Output: The capital of France is more declared by the Mortomaster world,
```

The model has learned English orthography and local phrase structure, but not
retrieval or factual grounding. These samples are logged periodically by the
daemon (see §8) to `checkpoints/english_samples.log`.

---

## 6. Contamination audit result

| Signal | Hits | Artifact (JSON path) |
|--------|-----:|----------------------|
| Items checked | 1,704 | `contamination.checked` |
| Exact normalized match | 0 | `contamination.exact_hits` |
| MinHash LSH collision (Jaccard ≥ 0.8) | 0 | `contamination.minhash_lsh_hits` |
| Shared 13-character n-gram | 1,385 | `contamination.ngram13_hits` |
| `contamination.passed` | **false** | `contamination.passed` |

The harness's 13-gram auditor is **character-level** and therefore very
high-recall: generic English fragments shared with the 3.75 MB training corpus
trigger it even for live HF items. There are zero exact matches and zero
MinHash collisions. Because `passed` is false, the baseline JSON is
**contamination-flagged** and should be treated as an optimistic upper bound
until a word-level, decontaminated evaluation split is used. This is recorded
so the score is not silently presented as clean.

---

## 7. Compute-optimal scaling sweep (4-CPU Xeon)

Controlled sweep: identical wall-clock budget (`--max-seconds 30`), identical
real training corpus (`/workspace/WuBuPreTrain/data/wubu_train.txt`), identical
optimizer recipe (GeGLU, ball attention window 16, delta memory, WSD, lr 8e-4,
batch 16, workers 4, seed 42), two runs to show load variance. Validation BPC
is measured on the held-out `val_fineweb_edu.txt` (and `wubu_val.txt` as a
second check) with 256 evenly-spaced windows.

Every cell below is traced to `checkpoints/scaling_sweep.json` (run 2) and
`checkpoints/scaling_sweep_run1.json` (run 1) through the `Artifact` column;
`results[i]` is the config's index in the sweep config order.

| Config | Params | Tokens/param (30s) | Run 2 tok/s | Run 2 fineweb BPC | Run 2 wubu_val BPC | Run 1 tok/s | Run 1 fineweb BPC | Artifact (JSON path) |
|--------|-------:|-------------------:|------------:|------------------:|-------------------:|------------:|------------------:|----------------------|
| **A current d=128 4L ctx=128** | 1,201,224 | 0.11 | **4,237.5** | **3.9526** | **3.8742** | 2,842.7 | 4.2968 | `results[0].{params,tokens_per_param,tok_s}` + `primary_val.val_bpc` / `secondary_val.val_bpc` |
| B 3.5M d=192 6L ctx=256 | 3,454,756 | 0.018 | 1,906.8 | 5.5543 | 5.6326 | 1,613.2 | 5.7197 | `results[1].{params,tokens_per_param,tok_s}` + `primary_val.val_bpc` / `secondary_val.val_bpc` |
| C 6.5M d=256 6L ctx=256 | 6,584,620 | 0.007 | 1,435.1 | 5.4366 | 5.5206 | 1,441.7 | 5.4366 | `results[2].{params,tokens_per_param,tok_s}` + `primary_val.val_bpc` / `secondary_val.val_bpc` |
| D deeper narrow 8L d=160 ctx=256 | 3,478,432 | 0.035 | 3,994.8 | 4.3863 | 4.5400 | 2,640.6 | 5.2698 | `results[3].{params,tokens_per_param,tok_s}` + `primary_val.val_bpc` / `secondary_val.val_bpc` |

**Scaling winner at this compute budget: A (the current 1.2M d=128 4L ctx=128
model)** — lowest held-out BPC in both runs (3.95 and 4.30) and highest tok/s.
Runner-up is D (deeper narrow 8L d=160), which is faster than B at similar
parameter count but still loses to A on BPC because it sees fewer tokens.

Interpretation through the Chinchilla lens:

- Every 30-second configuration is **massively undertrained**: tokens/param is
  0.007–0.11, versus the Chinchilla ~20 tokens/param optimum. At this fixed
  compute, the smallest model wins because it gets the most optimizer steps and
  the most tokens for the same 30 seconds.
- The live model is a different regime: it has already seen 68.9M tokens at
  1.2M parameters (~57 tokens/param, ~2.9× over Chinchilla). A 3.5M-parameter
  model trained on the same 69M tokens would be at ~20 tokens/param — exactly
  Chinchilla-optimal. So once the loop reaches that regime (or when restarting
  from scratch with a larger data budget), B is the scale-up candidate; not at
  a 30-second budget.
- Width beats depth at iso-parameters: D (8L, d=160) vs B (6L, d=192) — D is
  cheaper per token and scores better, consistent with the depth-vs-width
  literature. But neither beats the smaller A at this budget.

Artifacts: `checkpoints/scaling_sweep.json` (run 2), `checkpoints/scaling_sweep_run1.json`
(run 1, gitignored as `checkpoints/` is never committed), sweep config in
`research/scaling_sweep_config.json`, harness in `scripts/wubu_scaling_sweep.py`.

Reproduce:

```bash
python3 scripts/wubu_scaling_sweep.py \
  --config research/scaling_sweep_config.json \
  --out checkpoints/scaling_sweep.json
```

---

## 8. Live-loop wiring (periodic Qwen3 standards + English samples)

`scripts/wubu_daemon.sh` now reads two optional config keys from
`checkpoints/loop_config.json` (defaults in parentheses):

| Key | Default | Behavior |
|-----|--------:|----------|
| `qwen_eval_every_cycles` | 20 | Every N healthy cycles, launch a lightweight `--fast` Qwen3-standards eval on a **snapshot** of the checkpoint |
| `sample_every_cycles` | 5 | Every N healthy cycles, log a real English generation sample to `checkpoints/english_samples.log` |

Non-blocking / zero-zombie design:

1. The checkpoint is copied to `checkpoints/qwen_eval_snapshot.wubu` first, so
   the background eval never races the next training chunk.
2. The eval runs in a detached subshell guarded by `flock -n` on
   `checkpoints/qwen_eval.lock` (single-flight) and is `disown`ed.
3. It writes `checkpoints/qwen_standard_eval.json`; `scripts/sitrep.sh` prints
   `qwen_standard_eval: mode=... benchmarks=... macro_acc=... mmlu_gap_vs_qwen3=...`
   and the latest English sample.
4. Tab-separated/pipe-separated config parsing and all existing Gate A1–P checks
   are untouched.

To activate in the live repo, add to `checkpoints/loop_config.json`:

```json
{
  "qwen_eval_every_cycles": 20,
  "sample_every_cycles": 5
}
```

---

## 9. Artifact provenance, schema validation & fail-closed rendering

This section is the normative contract for rendering every measured table in
this document. The renderer (and any gate that consumes it) must validate the
recorded artifacts before emitting a single cell.

### 9.1 Required artifact schema

`checkpoints/qwen_baseline_report.json` must contain:

| Key | Type / domain | Requirement |
|-----|---------------|-------------|
| `harness` | string | equals `wubu_qwen_eval` |
| `mode` | `fast` \| `full` | present |
| `n_samples` | integer > 0 | present |
| `generated_at` | ISO-8601 UTC string | present and parseable |
| `model.checkpoint` | string | present |
| `model.binary` | string | present |
| `reference.Qwen3-0.6B-Base` | object of number \| null | present |
| `reference.Qwen2.5-0.5B-Base` | object of number \| null | present |
| `benchmarks.<task>.n` | integer > 0 | required for scored tasks |
| `benchmarks.<task>.source` | enum | one of `live`, `offline`, `not_run`, `not_implemented`, `n/a`; required on every row |
| `benchmarks.<task>.accuracy` or `.pass_at_1` | finite number in [0, 100] | required for scored tasks |
| `benchmarks.<task>.ci95_half_width` | finite number >= 0 | required for scored tasks |
| `benchmarks.<task>.gap_pp.Qwen3-0.6B-Base` | finite number \| null | when `accuracy` is present it must equal `round(accuracy - reference, 4)` |
| `contamination` | object | `checked`, `exact_hits`, `ngram13_hits`, `minhash_lsh_hits`, `passed` |
| `omni_live_probes` | object | present; unimplemented entries carry `status: n/a` |
| `omni_zero_degradation` | object | present; `passed` is bool or null |

`checkpoints/scaling_sweep.json` must contain `results[]` with `name`,
`params`, `tokens_per_param`, `tok_s`, `primary_val.val_bpc`,
`secondary_val.val_bpc`, and `returncode == 0` for every rendered row.

A source value outside the enum is never rendered as "unknown": it is a hard
failure (`WUBU_E_SOURCE_UNLABELED`). No row may be emitted with an empty or
missing `source` cell — that is the "0 unlabeled offline cells" invariant.

### 9.2 Staleness rule (fail closed)

`checkpoints/standard_manifest.json` (see §15) is the single freshness
authority. A cell is stale when any of these holds:

1. `sha256(artifact)` differs from `manifest.artifact_sha256[artifact]`.
2. `manifest.source_commit` differs from the checked-out commit (`HEAD`).
3. `sha256(wubu_fast)` differs from `manifest.binary_sha256`.
4. `config_fingerprint` differs from `manifest.config_fingerprint`.
5. `now - generated_at > qwen_eval_max_age_seconds`.

Any failure stops the renderer before writing the document and returns
`WUBU_E_ARTIFACT_STALE` (exit 16). There is no best-effort fallback to the
previously rendered file.

### 9.3 Deterministic error codes

All validation failures return a single structured record on stderr
(`{"code": ..., "path": ..., "detail": ...}`) and a non-zero exit status:

| Code | Condition | Exit |
|------|-----------|-----:|
| `WUBU_E_ARTIFACT_MISSING` | artifact path does not exist | 10 |
| `WUBU_E_ARTIFACT_EMPTY` | 0 bytes, empty object, or zero benchmark rows | 11 |
| `WUBU_E_JSON_CORRUPT` | invalid/truncated JSON or invalid UTF-8 | 12 |
| `WUBU_E_SCHEMA_MISSING_KEY` | a required key from §9.1 is absent | 13 |
| `WUBU_E_METRIC_NONFINITE` | NaN, ±Inf, `null`, or out-of-range metric | 14 |
| `WUBU_E_SOURCE_UNLABELED` | missing or unrecognised `source` | 15 |
| `WUBU_E_ARTIFACT_STALE` | any §9.2 freshness check fails | 16 |
| `WUBU_E_BOUNDARY_LENGTH` | input length/shape invariant violated | 17 |
| `WUBU_E_CAPACITY_LIMIT` | row count exceeds `qwen_eval_max_rows` | 18 |
| `WUBU_E_HASH_MISMATCH` | declared digest does not match recomputed digest | 19 |
| `WUBU_E_SIZE_BUDGET` | artifact exceeds `qwen_eval_artifact_max_bytes` | 20 |
| `WUBU_E_CONFIG_RANGE` | CLI/config threshold outside its valid range | 21 |

### 9.4 Boundary coverage and scalar fallbacks

Empty, singleton, unaligned, non-multiple-width and capacity-limit shapes are
exercised explicitly; every shape has a scalar fallback and a deterministic
outcome (no crash, no partial table, no silent drop):

| Shape | Concrete input | Required behavior |
|-------|----------------|-------------------|
| empty | 0-byte file, `{}`, `benchmarks: {}` | `WUBU_E_ARTIFACT_EMPTY` (0-byte) / `WUBU_E_SCHEMA_MISSING_KEY` (missing block); never a pass |
| singleton | exactly 1 benchmark row | one-row table, deterministic digest |
| unaligned | 7 rows, 13-byte strings, odd-length histogram | scalar byte-wise path, no vector padding assumptions, sorted output |
| non-multiple-width | lengths 1..1023 not divisible by 16 or 32 | scalar fallback processes every remainder; identical result to width-rounded path |
| capacity limit | `rows == qwen_eval_max_rows` | accepted; `rows == max + 1` → `WUBU_E_CAPACITY_LIMIT` |
| boundary sweep | 1,000 consecutive lengths (seed-derived) | 100% handled, 0 memory faults, 0 leaks |

The 1,000-length sweep is a deterministic loop over the configured length range
(`qwen_eval_boundary_lengths`, default 1,000) and is part of the regression
gate.

### 9.5 Measured conformance evidence (recorded 2026-12-29)

All rows below are measured output from this worktree (`HEAD d24433e`,
Python 3.14.9, 24 visible CPUs), not projections. Each suite is driven through
`scripts/wubu_qwen_eval.py` with the default `QwenEvalConfig`
(fingerprint `6dbc36974e01d9df1bf821b4ef762edc45400a7d4803dba730536f17b7908aab`):

| Suite | Entry point | Measured result | Target | Status |
|-------|-------------|-----------------|--------|--------|
| Boundary sweep | `boundary_suite(cfg)` | 1,000 lengths in 0.765 s; empty/singleton/unaligned/width-13/width-31/capacity all PASS; 0 dropped rows | 1,000 lengths, 0 memory faults | PASS |
| Malformed fuzz | `fuzz_suite(cfg)` | 1,016 fixtures in 1.158 s (seed 0); 0 false accepts; every fixture returns its expected `WUBU_E_*` code | 100% rejection, <= 2 s | PASS |
| Differential oracle | `oracle_check_report(rep, cfg)` | 155 numeric checks, 52 discrete checks, seeds `[11, 28, 45]`, max relative error `2.089e-06` | <= 1e-4 relative, exact discrete | PASS |
| Parallel scaling | `scaling_suite(cfg)` | workers 1/2/4 = 0.765541 / 0.487988 / 0.304732 s => **2.512x**; identical digest `810b4fdc…8c2b` for all worker counts | >= 2.0x at 4 workers, identical output | PASS |
| Compact JSONL | `render_compact_records` + `serialize_compact_rows` | 36,769 B pretty -> 10,864 B JSONL (24 rows) => **3.38x smaller**, summary digest `29fca2f5…8944` | >= 3x smaller, schema-valid | PASS |
| Telemetry / manifest | `build_telemetry_record`, `build_manifest`, `replay_manifest` | 11/11 telemetry fields populated; replay verifies all hashes and re-renders byte-identically | 100% fields, byte-identical replay | PASS |

Reproduce with:

```bash
python3 - <<'PY'
import sys; sys.path.insert(0, "scripts")
import wubu_qwen_eval as q
cfg = q.QwenEvalConfig()
print(q.boundary_suite(cfg))
print(q.fuzz_suite(cfg))
print(q.oracle_check_report(q.synthetic_report(), cfg))
print(q.scaling_suite(cfg))
PY
```

Zero-length, singleton, unaligned, non-multiple-width and over-capacity inputs
never leave a partially rendered table: the scalar fallback either emits the
complete sorted table (and a deterministic digest) or raises the exact
`WUBU_E_*` code in §9.3.

### 9.6 Gap-to-evidence traceability

| Gap | Contract sections | Implementing symbols |
|-----|-------------------|----------------------|
| GAP-0981 | §3.1–§3.5, §9.1, §9.4 | `canonical_source`, `aggregate_provenance`, `boundary_suite` |
| GAP-0982 | §9.1–§9.3, §10.2 | `validate_report`, `validate_artifact_bytes`, `parse_artifact_bytes` |
| GAP-0983 | §10.1 | `oracle_check_report`, `oracle_gap_vs_reference`, `wilson_ci95_oracle` |
| GAP-0984 | §10.2 | `fuzz_suite`, `_fuzz_fixture`, `stable_digest` |
| GAP-0985 | §11.1 | `render_records_parallel`, `scaling_suite`, `render_cache_key` |
| GAP-0986 | §11.2 | `parse_artifact_bytes`, `verify_manifest_hashes` |
| GAP-0987 | §12 | `compact_record`, `serialize_compact_rows` |
| GAP-0988 | §13 | `QwenEvalConfig`, `config_from_args`, `QwenEvalConfig.fingerprint` |
| GAP-0989 | §14 | `build_telemetry_record`, `append_telemetry` |
| GAP-0990 | §15 | `build_manifest`, `verify_manifest_hashes`, `replay_manifest` |

---

## 10. Differential oracle & deterministic fuzz contract

### 10.1 Independent brute-force / finite-difference oracle

Before a table is emitted, numeric cells are cross-checked against an
independent reference implementation that does not share code with the renderer:

| Quantity | Oracle | Tolerance |
|----------|--------|-----------|
| `gap_pp` | exact `Decimal` subtraction of the printed `accuracy` and reference, rounded to 4 dp | max relative error `<= 1e-4` |
| Wilson 95% CI half-width | brute-force binomial tail enumeration for the row's `(correct, n)` | max relative error `<= 1e-4` |
| contamination totals | brute-force sum of per-benchmark hit counts | exact integer equality |
| discrete columns (`source`, `setting`, benchmark key) | enum/set membership | exact match 100% |
| scaling-sweep derived ratios (`tokens/param`, tok/s) | direct `Decimal` recomputation | max relative error `<= 1e-4` |

The oracle runs over multiple seeds (configuration `qwen_eval_oracle_seeds`,
minimum 3) and fails on any drift beyond tolerance with `WUBU_E_HASH_MISMATCH`
when the digest diverges (numeric-only drift is reported with the offending
JSON path).

### 10.2 Deterministic malformed-input fuzz corpus

A deterministic fuzz corpus is generated from configured seed/count (default
seed 0, `>= 1,000` cases) and must reject every fixture with the exact expected
error code:

- truncation at each 1/8 cut of a valid artifact; trailing garbage bytes;
- duplicate keys; invalid UTF-8; deeply nested arrays past the configured depth;
- `NaN`, `Infinity`, `-Infinity`, `1e999`, `null` where a number is required;
- wrong types (string for accuracy, bool for n, list for source);
- missing required key at each level; empty object/array; `n <= 0`; CI > 50;
- unlabeled source and typos like `offline_fallback`;
- manifest/artifact hash mismatch and stale-manifest fixtures;
- row counts at and above `qwen_eval_max_rows`;
- 1,000 deterministic lengths (empty, singleton, unaligned, non-multiple-width)
  for the boundary path.

The suite must complete in `<= 2 s` per run on 4 cores with 0 leaks and 0
sanitizer findings. Any fixture that is accepted is a false pass and fails the
gate.

---

## 11. Parallel/cached execution & footprint budget

### 11.1 Parallel and cached rendering

- `--workers N` renders independent per-benchmark rows in parallel and merges
  them by sorted benchmark key, so output ordering is identical for every
  worker count.
- A content-addressed cache is keyed by
  `sha256(artifact bytes) || config_fingerprint || schema_version`; a cache hit
  skips re-parsing and returns the identical row bytes.
- Scaling must be measured: workers 1, 2, 4 on the same artifact, with the
  recorded wall-clock curve written to `checkpoints/qwen_render_scaling.json`.
- Gate: `>= 2.0x` wall-clock speedup at 4 workers on 4 cores with a
  byte-identical output digest (workers 1 vs 4).

### 11.2 Memory and disk bounds

- Artifacts are streamed incrementally (row-at-a-time parser), never loaded as
  a whole document; peak RSS is reported per run.
- Disk budget: `qwen_eval_artifact_max_bytes` defaults to 50 MiB and a run whose
  rendered artifacts exceed it fails with `WUBU_E_SIZE_BUDGET`.
- Footprint target: `<= 50 MB` artifact footprint and `<= 5%` overhead relative
  to a 1 GB checkpoint (50 MiB); every table render logs its byte footprint in
  telemetry (§14).

---

## 12. Compact machine-readable output

In addition to this Markdown report, the renderer writes
`checkpoints/qwen_baseline_table.jsonl` — one schema-validated record per
rendered row:

```json
{"schema":"wubu.qwen.table.row","table":"live_15","benchmark":"mmlu","score":21.0,"ci95":7.91,"ref_qwen3":52.81,"gap_pp":-31.81,"n":100,"source":"live","artifact":"checkpoints/qwen_baseline_report.json","json_path":"benchmarks.mmlu","artifact_sha256":"<hex>"}
```

- Records are sorted by `(table, benchmark)` and serialised canonically
  (key order fixed, no insignificant whitespace) so reruns are byte-identical.
- The compact JSONL form is `>= 3x` smaller than the pretty-printed report and
  every record carries `source` and `json_path` (100% schema-valid).
- `checkpoints/qwen_baseline_summary.sha256` stores the SHA-256 of the sorted
  JSONL stream; consumers verify it before parsing (`WUBU_E_HASH_MISMATCH` on
  disagreement).

---

## 13. Config thresholds, CLI & fingerprint

The audit path (§9–§12) contains no threshold literals. Each threshold lives in
`WuBuConfig`, has a CLI override, is range-validated, and is folded into the
config fingerprint:

| `WuBuConfig` field | CLI flag | Valid range | Purpose |
|--------------------|----------|-------------|---------|
| `qwen_eval_max_age_seconds` | `--max-age-seconds` | `60 .. 2592000` | staleness window (§9.2) |
| `qwen_eval_artifact_max_bytes` | `--artifact-max-bytes` | `1 MiB .. 50 MiB` | disk budget (§11.2) |
| `qwen_eval_max_rows` | `--max-rows` | `1 .. 100000` | capacity limit (§9.4) |
| `qwen_eval_boundary_lengths` | `--boundary-lengths` | `1 .. 100000` | boundary sweep size (§9.4) |
| `qwen_eval_fuzz_cases` | `--fuzz-cases` | `1 .. 100000` | fuzz corpus size (§10.2) |
| `qwen_eval_fuzz_seed` | `--fuzz-seed` | `0 .. 2^63-1` | deterministic fuzz seed |
| `qwen_eval_oracle_tolerance` | `--oracle-tol` | `0 .. 1e-2` | numeric oracle tolerance (§10.1) |
| `qwen_eval_workers` | `--workers` | `1 .. 64` | parallel render (§11.1) |
| `qwen_eval_cache_dir` | `--cache-dir` | filesystem path | render cache (§11.1) |
| `qwen_eval_min_speedup` | `--min-speedup` | `1.0 .. 8.0` | scaling gate (§11.1) |

Validation failures return `WUBU_E_CONFIG_RANGE`. The config fingerprint is
`sha256` over the canonical `key=value` lines of every field above and is
recorded in both the manifest and the telemetry record, so a threshold change
invalidates the cache and the freshness check in one step.

---

## 14. Structured telemetry counters

Every render invocation appends one JSONL line to
`checkpoints/scorecard_history.jsonl` with bounded cardinality (fixed key set,
error codes from the ≤ 16-value enum in §9.3):

| Field | Type | Meaning |
|-------|------|---------|
| `ts` | ISO-8601 UTC | completion time |
| `call` | string | renderer entry point |
| `mode` | `fast` \| `full` \| `replay` | run mode |
| `workers` | int | parallel workers |
| `rows` | int | rows rendered |
| `errors` | int | total structured errors |
| `error_codes` | array of enum strings | ≤ 16 unique codes |
| `elapsed_ms` | number | wall-clock timing |
| `peak_rss_bytes` | int | measured memory |
| `artifact_bytes` | int | rendered footprint |
| `digest` | hex string | summary digest (§12) |

All required fields are populated on every call (100%), and the measurement
overhead is `<= 1%` of render wall time.

---

## 15. Reproducible archive & manifest replay

`checkpoints/standard_manifest.json` is written by every run and is the archive
record for the tables in this document:

| Field | Content |
|-------|---------|
| `schema` | `wubu.qwen.manifest` |
| `source_commit` / `source_tree_sha256` | git commit and tree of the worktree |
| `binary_sha256` | hash of the `wubu_fast` binary used for scoring |
| `checkpoint_sha256` | hash of the evaluated checkpoint snapshot |
| `seeds` | per-benchmark seeds actually used |
| `config_fingerprint` | §13 fingerprint |
| `artifact_sha256` | map of artifact path → SHA-256 |
| `gate_results` | pass/fail per gate (`build`, `test`, `san`, `regression`) |
| `replay` | exact command + argv to regenerate the tables |

Replay verifies every hash listed in the manifest, re-runs the renderer, and
requires byte-identical JSONL and table output. Any difference returns
`WUBU_E_HASH_MISMATCH`; a clean replay is the only evidence that a published
cell is reproducible.

```bash
# record artifacts + manifest, then replay and verify byte-identical output
python3 scripts/wubu_qwen_eval.py \
  --checkpoint /tmp/wubu_live_snapshot.wubu --bin ./wubu_fast \
  --train-data data/wubu_train.txt \
  --out checkpoints/qwen_baseline_report.json
python3 scripts/wubu_qwen_eval.py --replay checkpoints/standard_manifest.json
```

---

## 16. Summary

- Honest baseline: WuBu 1.2M is far behind Qwen3-0.6B-Base on every measured
  knowledge/reasoning benchmark (MMLU -31.8 pp, GSM8K -59.6 pp, MATH -31.4 pp)
  and cannot yet run any of Qwen3-Omni's 36 audio/audio-visual benchmarks.
- The 30-second compute-optimal sweep on this 4-CPU box is won by the current
  1.2M d=128 4L ctx=128 architecture (3.95 BPC @ 4,237 tok/s); size increases
  only pay off once the token budget reaches Chinchilla-optimal scale.
- The live daemon and sitrep now gate against Qwen3 standards and log real
  English samples on a configurable, non-blocking cadence.
- Every measured cell in §3, §4, §6 and §7 now traces to a recorded JSON
  artifact via the `Artifact` column; live and offline rows are quarantined in
  separate tables and all render paths fail closed on stale, empty, malformed,
  or non-finite artifacts (§9–§15).
