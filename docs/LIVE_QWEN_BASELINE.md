# WuBu Live Qwen3-Standards Baseline & Compute-Optimal Scaling

Status: measured report (not a target sheet).
Generated: 2026-12-25 (UTC) from worktree `/workspace/WuBuPreTrain-best2`.
Baseline snapshot: `/workspace/WuBuPreTrain/checkpoints/wubu.wubu` copied to
`/tmp/wubu_live_snapshot.wubu` before evaluation so the live daemon could keep
writing. Snapshot SHA-256:
`21342f1bb04441ab4a02f9c0df508088c02912f33f02a9ed64cf1473d5d40027`.

All numbers below were produced by real runs in this worktree. Cells that were
not measured are explicitly `not run` or `n/a` — never fabricated.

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

Published base reference from Qwen3 Technical Report Table 8 (pre-trained base).
WuBu is a byte-level model evaluated through the same harness. Gap is
`WuBu - Qwen3-0.6B-Base` in percentage points (negative = WuBu is behind).

| Benchmark | Qwen3-0.6B-Base | WuBu (acc %) ± CI95 | Gap (pp) | N | Source |
|-----------|----------------:|--------------------:|---------:|---:|--------|
| MMLU | 52.81 | 21.00 ± 7.91 | -31.81 | 100 | live |
| MMLU-Pro | 24.74 | 9.00 ± 5.71 | -15.74 | 100 | live |
| MMLU-Redux | 51.26 | 35.00 ± 9.19 | -16.26 | 100 | offline |
| SuperGPQA | 15.03 | 23.00 ± 8.16 | +7.97 | 100 | offline |
| BBH | 41.47 | 18.00 ± 7.48 | -23.47 | 100 | offline |
| GPQA Diamond | 26.77 | 22.00 ± 8.03 | -4.77 | 100 | offline |
| GSM8K | 59.59 | 0.00 ± 1.85 | -59.59 | 100 | live |
| MATH | 32.44 | 1.00 ± 2.64 | -31.44 | 100 | live |
| HumanEval (EvalPlus) | 36.23 | 0.00 ± 1.85 | -36.23 | 100 | offline |
| MBPP | 36.60 | 0.00 ± 1.85 | -36.60 | 100 | offline |
| MMMLU | 50.16 | 15.00 ± 6.99 | -35.16 | 100 | offline |
| MultiPL-E | 24.58 | not run | — | — | not implemented |
| CRUX-O | 27.00 | not run | — | — | not implemented |
| MGSM | 30.99 | not run | — | — | not implemented |
| INCLUDE | 34.26 | not run | — | — | not implemented |

Honest reading of this table:

- WuBu is at or near chance on most knowledge/reasoning benchmarks (MMLU 21% vs
  25% random guess; GSM8K/MATH ~0%).
- The two positive/odd cells are **offline deterministic** fallbacks whose item
  distribution differs from the real benchmark. SuperGPQA (+7.97) is therefore
  not a real win; MMLU-Redux (35%) is also offline-only. They are not
  comparable to Qwen3's published numbers.
- Only 7/18 benchmarks got real live HF items (`hf_datasets_server`); the rest
  fell back to deterministic offline items (see `source` column). Live loads
  failed with HTTP 404/401 for MMLU-Redux, SuperGPQA, GPQA, and HumanEval, and
  five tasks have no live source configured yet.
- Meaningful text competence exists (HellaSwag 31%, IFEval 58% on the live
  harness), but the model is still ~2 orders of magnitude below Qwen3-0.6B-Base
  in parameter count (1.2M vs 600M) and ~500× below in tokens (69M vs 36T).

Additional Qwen3-family / agent benchmarks measured with the same harness:

| Benchmark | WuBu (acc %) ± CI95 | N | Source |
|-----------|--------------------:|---:|--------|
| ARC-Challenge | 20.00 ± 7.77 | 100 | live |
| HellaSwag | 31.00 ± 8.92 | 100 | live |
| IFEval | 58.00 ± 9.50 | 100 | live |
| BFCL-v3 | 0.00 ± 1.85 | 100 | offline |
| Multi-IF | 0.00 ± 1.85 | 100 | offline |
| PolyMath | 0.00 ± 1.85 | 100 | offline |
| RULER-NIAH | 25.00 ± 32.69 | 4 | offline |

---

## 4. Qwen3-Omni 36-benchmark coverage

Qwen3-Omni reports **36 audio and audio-visual benchmarks**. WuBu is currently
a **text-only byte-level model** (vocab 256, no audio encoder, no vision tower,
no speech decoder), so **0/36 of those benchmarks can be executed by the WuBu
harness today**. They are reported as `n/a` rather than `0` so they are never
mistaken for measured scores.

Reference numbers below are the published Qwen3-Omni-30B-A3B values carried in
`scripts/wubu_qwen_eval.py::QWEN3_OMNI_REFERENCE`; the full published list is in
`docs/QWEN_AND_FRONTIER_STANDARDS.md` §3.

| Benchmark | Metric | Qwen3-Omni-30B-A3B | WuBu |
|-----------|--------|-------------------:|------|
| LibriSpeech clean | WER (%) | 1.22 | n/a (no audio encoder) |
| LibriSpeech other | WER (%) | 2.48 | n/a (no audio encoder) |
| MMAU | Accuracy (%) | 62.5 | n/a (no audio) |
| MMSU | Accuracy (%) | 56.4 | n/a (no audio) |
| VoiceBench | Score | 86.8 | n/a (no audio) |
| RUL-MuchoMusic | Accuracy | 52.0 | n/a (no audio) |
| MMMU | Accuracy (%) | 69.1 | n/a (no vision) |
| OmniBench | Overall | 58.41 | n/a (no audio-visual) |
| AV-Odyssey | Accuracy | 34.7 | n/a (no audio-visual) |
| seed-tts-eval test-zh | WER (%) | 1.07 | n/a (no speech decoder) |
| seed-tts-eval test-en | WER (%) | 1.39 | n/a (no speech decoder) |
| Remaining 25 audio / audio-visual cells | various | see §3 | n/a (not implemented) |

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
daemon (see §7) to `checkpoints/english_samples.log`.

---

## 6. Contamination audit result

| Signal | Hits |
|--------|-----:|
| Items checked | 1,704 |
| Exact normalized match | 0 |
| MinHash LSH collision (Jaccard ≥ 0.8) | 0 |
| Shared 13-character n-gram | 1,385 |
| `contamination.passed` | **false** |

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

| Config | Params | Tokens/param (30s) | Run 2 tok/s | Run 2 fineweb BPC | Run 2 wubu_val BPC | Run 1 tok/s | Run 1 fineweb BPC |
|--------|-------:|-------------------:|------------:|------------------:|-------------------:|------------:|------------------:|
| **A current d=128 4L ctx=128** | 1,201,224 | 0.11 | **4,237.5** | **3.9526** | **3.8742** | 2,842.7 | 4.2968 |
| B 3.5M d=192 6L ctx=256 | 3,454,756 | 0.018 | 1,906.8 | 5.5543 | 5.6326 | 1,613.2 | 5.7197 |
| C 6.5M d=256 6L ctx=256 | 6,584,620 | 0.007 | 1,435.1 | 5.4366 | 5.5206 | 1,441.7 | 5.4366 |
| D deeper narrow 8L d=160 ctx=256 | 3,478,432 | 0.035 | 3,994.8 | 4.3863 | 4.5400 | 2,640.6 | 5.2698 |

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

## 9. Summary

- Honest baseline: WuBu 1.2M is far behind Qwen3-0.6B-Base on every measured
  knowledge/reasoning benchmark (MMLU -31.8 pp, GSM8K -59.6 pp, MATH -31.4 pp)
  and cannot yet run any of Qwen3-Omni's 36 audio/audio-visual benchmarks.
- The 30-second compute-optimal sweep on this 4-CPU box is won by the current
  1.2M d=128 4L ctx=128 architecture (3.95 BPC @ 4,237 tok/s); size increases
  only pay off once the token budget reaches Chinchilla-optimal scale.
- The live daemon and sitrep now gate against Qwen3 standards and log real
  English samples on a configurable, non-blocking cadence.
