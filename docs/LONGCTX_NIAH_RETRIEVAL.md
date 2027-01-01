# Long-Context NIAH Retrieval: Paged-KV Retention + Hyperbolic YaRN/NTK Scaling

This lane audits the paged-KV / attention / positional-encoding retrieval path
for 1M-context needle-in-a-haystack (NIAH) and implements real C11 fixes in
`wubu_kv_recall` and the `wubu_fast --eval-logprobs` long-context path.

Everything below is config/CLI driven. No version suffix, manifold constant or
hyperparameter is baked into a symbol, file or format.

## 1. Audit findings (bugs fixed)

| # | Location | Finding | Fix |
| --- | --- | --- | --- |
| 1 | `src/wubu_main.c` (`--eval-logprobs`) | The branch loaded the checkpoint with `wubu_load` and silently ignored `--rope-base`, `--rope-scale`, `--rope-yarn-scale`, `--rope-yarn-orig-ctx`, `--ctx-len`, `--max-ctx` and `--attn-window`. The live NIAH measurement therefore could never exercise hyperbolic YaRN/NTK scaling. | The branch now uses `load_model_with_attn(&m, ..., &ao)` and applies the pretrain/rope/context overrides before `run_eval_logprobs_stdin`. Verified: the same prompt changes log-probability when the YaRN flags are supplied. |
| 2 | `scripts/wubu_longctx_1m_live.py` | The runner never passed any positional-scaling or context override to `wubu_fast`, and needle depths were fixed to `(i+1)/(n+1)` (no explicit 10 % / 50 % / 90 % placement). | Added `--needle-depths`, `--ctx-len`, `--max-ctx`, `--attn-window`, `--rope-base`, `--rope-scale`, `--rope-yarn-scale`, `--rope-yarn-orig-ctx`. They are forwarded to `--eval-logprobs` and recorded under `config.model_overrides`. |
| 3 | `src/wubu_kv_recall.c` (`wubu_kv_recall_read_page`) | Read bytes were computed as `tokens * d * 2 * sizeof(float)` (FP32) for every quant mode, over-counting INT4/INT8/FP16 pages by 2–8x and making bytes/token metrics wrong. | Byte accounting now reads the exact per-page header (`data_bytes` minus the landmark) through `wubu_kvfs_pager_page_info`. Tests assert equality with the analytic quantization size for INT4/INT8/FP16. |
| 4 | `src/wubu_kv_recall.c` (attention) | Attention had no positional term at all; at 1M context identical K directions at different depths were indistinguishable. | Added hyperbolic YaRN/NTK-aware rotary frequencies and Poincare geodesic phase (`wubu_kv_recall_rope_frequency`, `wubu_kv_recall_hyperbolic_phase`, `wubu_kv_recall_position_score`) plus a configurable `pos_phase_weight` logit bias. |
| 5 | `src/wubu_kv_recall.c` (retrieval) | Top-k landmark retrieval alone can miss a high-surprise needle page at depth; the RAM slot cache has no salience preference. | Added salience-preserving retention: high-surprise evicted pages (`salient_pages`) are pinned into the retrieval candidate set, and a per-page `salient_tokens` budget keeps the highest-surprise tokens (plus recency) while reporting exact retained KB/token. |
| 6 | Tiny checkpoint NIAH structure | `--scale tiny` trains with `ctx_len = 64` and `attn_window = 64`; the live runner probes 2 KiB / 8 KiB haystacks. Without a context override the model can only attend to the last 64 bytes, so distant needles are structurally unreachable. | The runner now exposes the override; the honest result below is still reported as `CONFIRMED_WEAKNESS`. |

## 2. Implementation

### Hyperbolic YaRN / NTK-aware positional scaling

`include/wubu_kv_recall.h` adds config fields `rope_base`, `ntk_scale`,
`yarn_scale`, `yarn_extrapolation`, `yarn_beta_fast`, `yarn_beta_slow`,
`yarn_orig_ctx` and `pos_phase_weight` (all validated by
`wubu_kv_recall_validate_config`).

* The NTK-aware base frequency multiplies each rotary pair by
  `ntk_scale ** (-2*pair/(dim-2))`.
* The YaRN ramp uses the caller-supplied fast/slow beta edges: long wavelengths
  (small `orig_ctx / wavelength`) are interpolated by `yarn_scale`, short
  wavelengths are extrapolated.
* Positions are mapped monotonically into the Poincare ball; the radial
  geodesic coordinate is `atanh(max_bn2 * pos/(pos+orig_ctx)) / sqrt(curvature)`,
  so the phase stays bounded at 1M context instead of aliasing.

### Salience-preserving paged-KV retention

* `wubu_kv_recall_token_salience` measures per-token surprise as the L2
  deviation of K from the page centroid plus the V norm.
* `wubu_kv_recall_retain_tokens` selects the top-`budget` highest-surprise
  tokens plus `recent` trailing tokens, preserves ascending positional order,
  and bounds retained bytes.
* `salient_pages` pins the top-`salient_pages` evicted pages (peak surprise,
  normalised by the global peak and filtered by `salience_floor`) into the
  retrieval candidate set. `salient_tokens` bounds the per-page token budget
  (0 = keep every token).

### CLI wiring

`wubu_fast --kv-recall-bench` accepts
`--kv-recall-salient-pages`, `--kv-recall-salient-tokens`,
`--kv-recall-salience-floor`, `--kv-recall-rope-base`,
`--kv-recall-ntk-scale`, `--kv-recall-yarn-scale`,
`--kv-recall-yarn-orig-ctx` and `--kv-recall-pos-phase-weight`.

## 3. Tests

`tests/test_kv_recall.c` adds:

* `[Test 2b]` hyperbolic YaRN/NTK scaling: frequency monotonicity, NTK stretch,
  YaRN interpolation, bounded 1M phase, curvature compression, config rejection.
* `[Test 2c]` salience retention and exact KV bytes/token: needle selection,
  sorted order, and exact byte equality with the quantized page header for
  INT4 / INT8 / FP16.
* `[Test 2d]` multi-depth needle placement at **10 %, 50 %, 90 %** context with
  **distractor needles**: target pages retrieved, salient span retained, and
  attention lands in the target span (never the distractor).

`./test_kv_recall` passes `149` checks and `./test_kv_recall_san` is clean under
ASan + UBSan + LSan.

## 4. Exact measured metrics

### Gate AG (`./test_kv_recall`, default config: 1 MiB probe, 9 needles)

| Metric | Measured |
| --- | --- |
| `evicted_paged_recall` | `1.000` |
| `resident_recall` | `1.000` |
| `depth_gap_pp` | `0.00` |
| `disk_reads` | `22` |
| `page_read_bytes` / `full_kv_bytes` | `315392` / `1048576` |
| `kv_bytes_ratio` | `0.30078125` |
| `paged_kv_bytes_per_token` | `38.5` |
| `salient_pages_retained` | `1` |
| `salient_tokens_retained` / `tokens_read` | `5376` / `5376` |
| `heldout_bpc_resident` -> `heldout_bpc_paged` | `1.09316` -> `1.09679` (`+0.00363`) |
| `max_bn2` / `nan_inf` | `0.02886` / `0` |
| fixtures | corrupt/truncated rejected, head split OK, cheat rejected, finite |

Retention ablation (`./wubu_fast --kv-recall-bench --kv-recall-salient-tokens 32`
with `--kv-recall-pos-phase-weight 0.05 --kv-recall-yarn-scale 4
--kv-recall-yarn-orig-ctx 256 --kv-recall-ntk-scale 2`):

| Metric | Default | Salience token budget 32 |
| --- | --- | --- |
| `evicted_paged_recall` | `1.000` | `1.000` |
| `paged_kv_bytes_per_token` | `38.5` | `38.5` (pages read) |
| `retained_kv_bytes_per_token` | `38.5` | **`9.625`** (4x less) |
| `salient_tokens_retained` | `5376` | `1344` |
| `positional_scale` | `1` | `4` |

### Live checkpoint NIAH (`scripts/wubu_longctx_1m_live.py`, unpaged probe)

Checkpoint: `/tmp/lc_ckpt.wubu` (20-step `--scale tiny` fixture, sha256
prefix `1a7c845b21482bc7`), CPU only.

Default multi-needle NIAH / RULER:

| Context bytes | Needles | Correct / queries | Accuracy | Chance | p (one-sided) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2,146 | 2 | 1 / 2 | 50.0% | 25.0% | 0.4375 | CONFIRMED_WEAKNESS |
| 8,290 | 2 | 1 / 2 | 50.0% | 25.0% | 0.4375 | CONFIRMED_WEAKNESS |
| **aggregate** | 4 | 2 / 4 | **50.0%** | 25.0% | **0.2617** | **CONFIRMED_WEAKNESS** |

Explicit 10 % / 50 % / 90 % depths (`--needles 3 --needle-depths 0.1,0.5,0.9`):

| Metric | Measured |
| --- | --- |
| aggregate | `2 / 6` (`33.33%`), `p = 0.46606445` |
| status | `CONFIRMED_WEAKNESS` |

With the YaRN/context override on the 2,048-byte probe
(`--ctx-len 2048 --max-ctx 2048 --rope-yarn-scale 32 --rope-yarn-orig-ctx 64`):

| Metric | Measured |
| --- | --- |
| accuracy | `1 / 3` (`33.33%`), `p = 0.578125` |
| mean margin | `+0.228499` |
| elapsed | `50.70 s` |
| status | `CONFIRMED_WEAKNESS` |

KV bytes/token vs. recall curve (1,048,576-token window, 16 needles):

| Quant | Page tokens | Bytes/token | top-1 recall | top-k recall | Payload verified |
| --- | --- | --- | --- | --- | --- |
| int4 | 256 | 8.46875 | 1.0 | 1.0 | true |
| int8 | 256 | 8.50000 | 1.0 | 1.0 | true |
| fp16 | 256 | 16.53125 | 1.0 | 1.0 | true |

Live Gate AG inside the runner (1 MiB probe):

| Metric | Measured |
| --- | --- |
| `evicted_paged_recall` / `resident_recall` | `1.000` / `1.000` |
| `depth_gap_pp` | `0.00` |
| `disk_reads` / `kv_bytes_ratio` | `3` / `0.3203125` |
| `page_read_bytes` | `335872` |
| `paged_kv_bytes_per_token` | `41.0` |
| `heldout_bpc_delta` | `-0.00161131` |
| `max_bn2` | `0.03760` |
| `salient_pages_retained` | `1` |

## 5. Real paged NIAH execution harness (devil's-advocacy audit item 2)

The audit (`0a63690`, `docs/FULL_DEVILS_ADVOCACY_AUDIT.md`) found that the
"evicted / disk-paged recall" claim was a depth label rather than a paged
execution:

* `scripts/eval_scorecard.py::_niah_bucket` returned `evicted_paged` whenever
  `depth >= 0.75`; no page was ever evicted or reloaded.
* `scripts/wubu_sniff_tests.py::run_needle_recall_with_model` set `paged` to
  `index == n_needles - 1` (a position, not a residency state).
* `scripts/wubu_longctx_1m_live.py::run_checkpoint_niah_ruler` streams the full
  prompt into `wubu_fast --eval-logprobs`, which runs `wubu_step_token`'s
  in-RAM sliding window — there is no pager on that path.

Both depth-label proxies are removed (`_niah_bucket` is gone; the offline NIAH
probe carries no `bucket`; the sniff helper sets `paged = False` and reports
`paged_bucket_supported = false`).

### Paged harness

`PagedTextStore` + `run_checkpoint_niah_paged` in
`scripts/wubu_longctx_1m_live.py`:

1. Split the haystack document into `--paged-page-bytes` pages and write each
   page to its own file with a length + CRC32 header.
2. Keep only `ceil(pages * --paged-resident-frac)` tail pages pinned in RAM;
   every other page is evicted (`evictions`).
3. A needle whose page is in the resident tail is scored from the resident
   working set.  An evicted needle is retrieved from the page token index, its
   page is re-read from disk (`reloads`, `disk_reads`, `bytes_read`) and the
   model sees the resident pages plus the reloaded page.
4. The checkpoint is scored through `wubu_fast --eval-logprobs` on that paged
   working set; `--ctx-len`, `--max-ctx` and `--attn-window` are sized to the
   working set (caller overrides win).
5. The report splits `resident` and `evicted` buckets, each with count,
   accuracy, one-sided binomial `p` and `above_chance`.  A run that never
   evicts or reloads is marked `NOT_PAGED` and fails the report.

CLI flags: `--paged-page-bytes`, `--paged-resident-frac`, `--paged-top-k`,
`--paged-needle-depths`.  The strict regression in `tests/test_longctx_live.py`
(run by Gate AG) injects a stub scorer and fails if the harness only checks a
depth label or never evicts/reloads.

### Measured paged NIAH (`/tmp/lc_ckpt.wubu`, 20-step tiny fixture)

Config: `--context-bytes 2048,8192 --needles 2 --paged-needle-depths 0.1,0.9
--paged-page-bytes 512 --paged-resident-frac 0.25 --paged-top-k 1`,
working-set override `--ctx-len 3840 --max-ctx 3840 --attn-window 3840`.

| Metric | Measured |
| --- | --- |
| pages written | 22 |
| evictions | 15 |
| reloads / disk_reads | 2 / 2 |
| bytes written / read | 10,612 / 1,040 |
| retrieval_hits / evicted | 2 / 2 |
| evicted_reload_confirmed | 2 / 2 |
| `resident_recall` | 0 / 2 (`0.0%`, `p = 1.0`) |
| `evicted_paged_recall` | 0 / 2 (`0.0%`, `p = 1.0`) |
| overall | 0 / 4 (`0.0%`, `p = 1.0`) |
| `paging_executed` | true |
| status | `CONFIRMED_WEAKNESS` |

Before/after summary:

| Probe | Correct / queries | p | Status |
| --- | --- | --- | --- |
| unpaged NIAH (before and after, reproduced) | 2 / 4 (`50.0%`) | 0.2617 | `CONFIRMED_WEAKNESS` |
| paged resident (after) | 0 / 2 (`0.0%`) | 1.0 | `CONFIRMED_WEAKNESS` |
| paged evicted reload (after) | 0 / 2 (`0.0%`) | 1.0 | `CONFIRMED_WEAKNESS` |

## 6. Synthetic long-context retrieval training (`Gate EB`)

Synthetic context extension is the standard recipe for installing a retrieval
circuit before real long-context use: fine-tuning on templated key/value
retrieval (From Artificial Needles to Real Haystacks,
<https://arxiv.org/html/2406.19292v2>) transfers a retrieval-head circuit whose
recall correlates with downstream long-context performance (Understanding
Synthetic Context Extension via Retrieval Heads,
<https://arxiv.org/abs/2410.22316>).

### Generator and daemon wiring

* `scripts/wubu_longctx_train.py` emits deterministic multi-needle key/value
  corpora in the exact format scored by
  `scripts/wubu_longctx_1m_live.py::build_niah_ruler`
  (`The archive key_XXXXXX holds secret val_YYYYYY.` /
  `Question: What is the secret for archive key_XXXXXX?` / `Answer: val_YYYYYY`).
  `--questions N` asks about `N` distinct needles per haystack (more retrieval
  signal per byte); `--window-bytes` fails closed unless every example fits in
  the training window, so a truncated needle/query pair can never be trained.
* `scripts/wubu_daemon.sh` gains `run_longctx_retrieval_training`: it generates
  a fresh corpus (`--questions` included), resumes `checkpoints/wubu.wubu` with
  `--ctx-len/--attn-window` = `longctx_window_bytes`, verifies the temporary
  checkpoint with `wubu_ckpt_tool.py verify`, and then promotes it **only on a
  matched before/after win**: strictly lower held-out NIAH val BPC and strictly
  higher same-seed NIAH accuracy than the incumbent, both measured in the same
  cycle. Otherwise the temporary checkpoint is deleted and the live checkpoint
  is left untouched (`status=longctx_rejected`). A config with
  `longctx_window_bytes < longctx_document_bytes` is rejected loudly
  (`status=longctx_invalid_config`) instead of failing inside the generator
  every cycle. The stage is driven by `loop_config.json`, with defaults that
  match the measured protocol below: `longctx_every_cycles=20`,
  `longctx_steps=1000`, `longctx_examples=600`, `longctx_val_examples=24`,
  `longctx_document_bytes=64`, `longctx_needles=2`, `longctx_questions=2`,
  `longctx_lr=0.001`, `longctx_batch=4`, `longctx_window_bytes=384`.
* `src/wubu_main.c` now applies `--ctx-len` and `--max-ctx` on the resume
  branch too (they were only applied when starting from scratch), so the
  daemon actually trains at the requested window instead of silently inheriting
  the checkpoint's original `ctx_len`.
* `scripts/wubu_niah_gate.py` is the strict numeric gate for NIAH reports: it
  re-derives the one-sided binomial p-value at the 25% four-choice chance
  rate and fails closed unless `n_queries >= 12`, `accuracy_pct >= 50` and
  `p < 0.05` (rejecting forged p-values).
* Gate **EB** (`scripts/wubu_regression_eval.sh`) runs
  `tests/test_longctx_train.py` and then drives `scripts/wubu_niah_gate.py` as
  a CLI (`--report`/`--out`) on a measured-baseline fixture, which must exit
  non-zero; the test itself also checks the CLI exit codes (0 accept / 1
  reject / 2 unreadable) and that the `--out` verdict file is written. The test
  covers generator determinism, the window guard, own-haystack needle
  placement (removing a needle from its own document must break the check),
  the numeric gate's reject/accept cases, the daemon config field wiring, the
  exact 10-argument call order of `run_longctx_retrieval_training` (exercised
  with stub binaries), the promotion gate (a 5/16→5/16 accuracy tie with
  better BPC must not replace the checkpoint), and the invalid
  `doc > window` config rejection.

### Measured before/after on a copy of `wubu.best.wubu`

Protocol: `scripts/wubu_longctx_1m_live.py::run_checkpoint_niah_ruler`, requested
context sizes `512,1024,2048,4096` bytes (actual prompt bytes after inserting
needles: `708,1220,2244,4292`), 4 needles per haystack (16 four-way queries),
seed `20261227`, no context override; training protocol: 1000 steps, 600
examples, `document_bytes=64`, 2 needles, 2 questions per haystack,
`ctx_len=384`, `attn_window=512`, batch 4. Baseline checkpoint sha256 prefix
`c1f0461ff21d0900` (params `1,201,224`, disk `16,796,610` bytes). Training ran
on CPU from that copy: 600 steps at `lr=2e-3` then 400 steps at `lr=3e-3`
(1000 steps, 1,536 tokens/step = 1,536,000 tokens) on a 600-example corpus
(`document_bytes=64`, 2 needles, 2 questions, `ctx_len=384`, `attn_window=512`,
batch 4), NIAH val loss `0.8398 BPC`.

| Probe | Correct / queries | Accuracy | p (one-sided) | Status |
| --- | --- | --- | --- | --- |
| before (baseline copy) | 5 / 16 | 31.25% | 0.3698 | `CONFIRMED_WEAKNESS` |
| after (1000-step NIAH fine-tune) | 5 / 16 | 31.25% | 0.3698 | `CONFIRMED_WEAKNESS` |

Per-context (before → after): `708 B` 1/4 → 1/4, `1220 B` 1/4 → 1/4,
`2244 B` 2/4 → 2/4, `4292 B` 1/4 → 1/4. A 48-query diagnostic at the training
document length (64 bytes, 2 needles, 2 questions per haystack) went from
10/48 (20.8%) to 16/48 (33.3%, `p = 0.13`) after training; the model still
predicts the answer digits at roughly uniform probability, so no reliable
retrieval circuit was installed within this compute budget.

Efficiency (same checkpoint shape before/after, CPU only): parameters
`1,201,224`; checkpoint disk footprint `16,796,610` → `4,814,600` bytes (the
fine-tune was saved without optimizer state); `--eval-logprobs` resident set
≈ `13.4 MiB` RSS; wall time for the 16-query probe `162.6 s` → `534.4 s`
(slower because the fine-tuned config activates a 512-slot attention window);
energy per token is not measurable on this host (no `/sys/class/powercap`
interface). Synthetic-corpus val BPC is single-domain (NIAH); the general
per-domain BPC table was not re-measured for this lane.

NIAH therefore stays honestly **`CONFIRMED_WEAKNESS`**: the training stage,
strict numeric gate CLI (invoked from Gate EB) and regression gate are wired
into the live path and tested, but the trained checkpoint does not clear
chance at `p < 0.05`. The measured run did not improve accuracy, so the
daemon promotion gate now rejects such a candidate instead of overwriting the
best checkpoint; the real training rerun is queued for Hermes in
`docs/NOW.md` (`## needs-gpu`).

### Caveats (honest)

The live checkpoint is a 20-step tiny fixture trained with `ctx_len = 64`,
not a trained long-context model. Its unpaged NIAH accuracy of `50%`
(`p = 0.2617`, 2/4) remains `CONFIRMED_WEAKNESS`; the 10/50/90 probe (`33.3%`,
`p = 0.466`) and the YaRN override probe (`33.3%`, `p = 0.578`) do not clear
chance. The paged harness actually evicts and reloads pages, but its resident
(`0/2`) and evicted (`0/2`, `p = 1.0`) recall do not clear chance either, so
NIAH remains `CONFIRMED_WEAKNESS` until a real paged checkpoint does. The
paged-KV recall and KV bytes/token numbers come from deterministic synthetic
fixtures and validate the mechanism, not trained-checkpoint long-context
quality.
