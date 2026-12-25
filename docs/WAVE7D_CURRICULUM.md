# Wave 7D — Zero-Download Streaming Curriculum & Data Quality Engine

Self-contained C11 module implementing 35 W2500 data-curriculum improvements. It is
designed to sit alongside the Python Parquet streamer (`scripts/stream_parquet.py`)
and the C training loop without modifying any shared file: all new code lives in
three new files plus this document.

| File | Purpose |
| --- | --- |
| `include/wubu_curriculum.h` | Public C11 API and config structs (all tunables live here) |
| `src/wubu_curriculum.c` | Engine implementation (hashing, bandit, dedup, curriculum, quarantine, cursor, self-play) |
| `tests/test_curriculum.c` | Deterministic unit + integration suite (438 assertions) |
| `docs/WAVE7D_CURRICULUM.md` | This design and measurement record |

## Invariants

- **Pure C11**, zero warnings under `-std=c11 -O2 -Wall -Wextra -Werror` and
  `-fsanitize=address,undefined,leak -g -Wall -Wextra -Werror`.
- **Zero hardcoded hyperparameters or manifold constants**: every capacity,
  threshold, learning rate, temperature bound and schedule rate is a field in a
  config struct initialized by a `*_config_default()` helper. No algorithm-level
  manifold constants are compiled in.
- **Zero version coding**: no numeric version suffixes in filenames, structs,
  functions, macros or serialized formats.
- **Deterministic**: fixed seeds, deterministic SplitMix64 RNG, checksummed
  serialization, byte-for-byte reproducible state hashes.

## Architecture

1. **Streaming xxHash64 + SplitMix64 RNG** (`WuBuXxHash64`, `WuBuRng`).
   Verified against the standard xxHash64 vectors (`""`, `"a"`, `"abc"`, `"abcd"`)
   and streamed-vs-one-shot equality at every chunk size 1..37.
2. **Streaming near-duplicate filter** (`WuBuDedupFilter`).
   Normalizes text, computes an exact document hash, runs block-level Bloom /
   Count-Min / open-addressing checks over 64-byte blocks, and verifies MinHash
   banded LSH signatures against bounded bucket stores.
3. **EXP3 basin bandit with dynamic temperature** (`WuBuBasinBandit`).
   Maintains log-weight EXP3 updates, entropy-targeted adaptive temperature,
   per-basin dynamic temperatures, exploration floor, UCB bonus, epoch penalty,
   reward clipping, Lagrangian worst-basin boosting and a frozen control arm.
4. **Difficulty-aware curriculum** (`WuBuDifficultyCurriculum`).
   Welford loss/gradient statistics drive difficulty `d in (0,1)`. Sample weights
   interpolate from easy-first to hard-first with `progress`, anneal scaling,
   loss-band gating, plateau detection and length/perplexity bucket ordering.
5. **Perplexity/entropy quarantine** (`WuBuQuarantine`).
   Absolute anomaly bands plus rolling z-score detection with hysteresis, basin
   blocking, a bounded quarantine ring, and healthy-streak release.
6. **Deterministic resumable cursor** (`WuBuStreamCursor`).
   Checksummed field serialization, atomic file write, plus bandit/dedup/meta
   sidecars restored by `wubu_curriculum_save_cursor` / `_load_cursor`.
7. **Synthetic self-play verification buffer** (`WuBuSelfPlayBuffer`).
   Length, entropy, bigram-perplexity, quality, exact-hash and shingle-overlap
   gates; deterministic without-replacement epoch sampling; compaction pass.
8. **Unified engine** (`WuBuCurriculumEngine`).
   Pipeline: quality gate -> dedup -> anomaly quarantine -> difficulty weighting.

## Mapping to 35 W2500 improvements

| # | W2500 ID | Improvement | Implementation |
| --- | --- | --- | --- |
| 1 | W2500-0811 | Softmax temperature on domain weights | `bandit_recompute`: `softmax(log(w)/T)` with adaptive `temperature` |
| 2 | W2500-0812 | Multi-epoch domain weight penalty | `cfg.epoch_penalty` subtracts from basin score as pulls exceed average |
| 3 | W2500-0813 | Domain weight schedule interpolation | `cfg.ramp_steps`: interpolates uniform shares into bandit shares over `t` |
| 4 | W2500-0816 | Online batch-level reweighting via EMA loss | `ema_loss`, `ema_alpha`, `WUBU_REWARD_INVERSE/IMPROVEMENT/ZSCORE` |
| 5 | W2500-0817 | UCB exploration bonus on domain weights | `cfg.ucb_scale * sqrt(log(t+2)/(pulls+1))` in `bandit_recompute` |
| 6 | W2500-0818 | Lagrangian worst-domain constraint | `worst_loss_gap`, `worst_boost`, `lagrange_boosts` in `wubu_bandit_update` |
| 7 | W2500-0820 | Persist domain weights | `wubu_bandit_serialize` / `_save` / `_load`, cursor `.bandit` sidecar |
| 8 | W2500-0823 | Loss-clipping for stable domain loss estimates | `loss_clip_lo/hi` clamp before EMA update |
| 9 | W2500-0825 | Fixed-weight A/B control arm | `cfg.frozen` pins probabilities to uniform |
| 10 | W2500-0826 | MinHash LSH paragraph dedup | `wubu_dedup_minhash`, `dedup_lsh_find`, `dedup_lsh_insert` |
| 11 | W2500-0827 | Exact paragraph hash LRU set | Bounded exact open-addressing table (`exact_capacity_log2`), evict-on-full |
| 12 | W2500-0829 | Bloom filter for 64-bit block hashes | `bloom_test_bit` / `bloom_set_bit` on 64-byte xxHash64 blocks |
| 13 | W2500-0830 | Jaccard threshold configuration knob | `cfg.jaccard_threshold`, `cfg.shingle_bytes`, `cfg.minhash_rows/bands` |
| 14 | W2500-0831 | Cross-page dedup state serialization | `wubu_dedup_save` / `_load` with state checksum and counter persistence |
| 15 | W2500-0833 | Duplicate-rate counters in stream stats | `WuBuDedupFilter`: `reject_exact/bloom/minhash/countmin/fraction/page_skips` |
| 16 | W2500-0835 | Intra-document paragraph dedup | `wubu_line_repeat_ratio` + `WUBU_QUALITY_REPETITIVE_LINES` |
| 17 | W2500-0837 | Banded LSH with bounded bucket count | `lsh_buckets_log2`, `lsh_bucket_cap` fixed-size bucket table |
| 18 | W2500-0838 | Open-addressing C11 hash table for chunk hashes | `oa_alloc/oa_contains/oa_insert` with linear probing + eviction |
| 19 | W2500-0839 | Whitespace normalization before hashing | `wubu_text_normalize_whitespace` (case-fold + collapse + trim) |
| 20 | W2500-0841 | Page-level duplicate skip threshold | `wubu_dedup_check_page` over normalized blocks |
| 21 | W2500-0843 | Replay buffer self-dedup pass | `wubu_selfplay_compact` rebuilds seen set and removes duplicate slots |
| 22 | W2500-0848 | Deterministic dedup hash seed across workers | All hashes derive from `cfg.seed` (Scan/Worker reproducible) |
| 23 | W2500-0849 | Count-min sketch duplicate estimator | `countmin_estimate` / `countmin_increment`, `countmin_depth/width` |
| 24 | W2500-0851 | Byte-level n-gram perplexity band filter | `WuBuByteBigramModel`, `wubu_bigram_cross_entropy`, quality bounds |
| 25 | W2500-0853 | Perplexity-threshold filter with adaptive percentile | Rolling Welford bands in `wubu_difficulty_accept_loss` and quarantine |
| 26 | W2500-0856 | Line-level repetition ratio filter | `wubu_line_repeat_ratio`, `cfg.max_line_repeat_ratio` |
| 27 | W2500-0864 | Rolling-mean adaptive quality threshold | Welford `mean_loss`/`var_loss` drives `band_low_z`/`band_high_z` |
| 28 | W2500-0865 | Minimum unique-token count filter | `count_unique_tokens`, `cfg.min_unique_tokens` |
| 29 | W2500-0873 | Stricter quality bar during annealing | `cfg.anneal_strictness` applied by `wubu_quality_evaluate` when annealing |
| 30 | W2500-0928 | Difficulty staging via bigram perplexity | Bigram perplexity + loss/gradient difficulty -> `wubu_difficulty_bucket` |
| 31 | W2500-0885 | Length and novelty filter on synthetic text | `wubu_selfplay_add`: min/max bytes + `shingle_overlap` |
| 32 | W2500-0898 | Synthetic exact-hash dedup collection | Open-addressing seen set in `WuBuSelfPlayBuffer` |
| 33 | W2500-0899 | Synthetic perplexity sanity gate | Bigram perplexity bounds in `wubu_selfplay_add` |
| 34 | W2500-0958 | Ring content checksum for resume | `wubu_cursor_checksum` (xxHash64 over all cursor fields) |
| 35 | W2500-0959 | Ring read cursor persistence | `wubu_cursor_serialize` / `_save` / `_load`, engine cursor + sidecars |

## API overview

```c
WuBuCurriculumConfig cfg;
wubu_curriculum_config_default(&cfg);
cfg.n_basins = 4;
cfg.dedup.jaccard_threshold = 0.82;
cfg.quality.anneal_strictness = 1.2;
cfg.quarantine.max_perplexity = 2500.0;

WuBuCurriculumEngine eng;
wubu_curriculum_init(&eng, &cfg);

uint32_t basin;
double basin_temp;
wubu_curriculum_select_basin(&eng, &basin, &basin_temp);

WuBuCurriculumDecision dec;
wubu_curriculum_admit(&eng, basin, bytes, len, loss, grad_norm, &dec);
if (dec.accepted) {
    /* train on bytes with dec.weight and basin_temp */
    wubu_curriculum_observe(&eng, basin, loss, grad_norm, samples);
}

wubu_curriculum_set_progress(&eng, tokens_seen / token_budget);
wubu_curriculum_set_anneal(&eng, tokens_seen > anneal_start);

wubu_curriculum_save_cursor(&eng, "checkpoints/stream.cursor");
/* later: */
wubu_curriculum_load_cursor(&eng, "checkpoints/stream.cursor");
wubu_curriculum_destroy(&eng);
```

### Configuration families

- `WuBuBanditConfig`: `eta`, `gamma_init/min/decay`, `temp_init/min/max/lr`,
  `target_entropy_frac`, `min_prob`, `weight_min/max`, `reward_clip_lo/hi`,
  `loss_clip_lo/hi`, `ema_alpha`, `ucb_scale`, `ramp_steps`, `worst_loss_gap`,
  `worst_boost`, `epoch_penalty`, `reward_mode`, `frozen`.
- `WuBuDedupConfig`: `seed`, `shingle_bytes`, `minhash_rows/bands`,
  `jaccard_threshold`, `bloom_bits_log2`, `bloom_hashes`, `exact_window_log2`,
  `lsh_buckets_log2`, `lsh_bucket_cap`, `open_table_log2`, `countmin_depth`,
  `countmin_width_log2`, `chunk_bytes`, `max_dup_fraction`, `countmin_max_count`.
- `WuBuQualityConfig`: document byte bounds, entropy bounds, unique-byte and
  unique-token floors, line repeat ceiling, bigram perplexity band, smoothing,
  anneal strictness and bigram warmup bytes.
- `WuBuDifficultyConfig`: loss/gradient/entropy weights, clip bounds, easy/hard
  bias, anneal scale, weight floor/ceiling, band z-scores, plateau epsilon and
  patience, bucket count and length mix.
- `WuBuQuarantineConfig`: z threshold, hysteresis, absolute perplexity/entropy
  bounds, EMA alpha, warmup samples, ring capacity, release streak, max loss.
- `WuBuSelfPlayConfig`: capacity, byte bounds, entropy/perplexity bounds, shingle
  size, max n-gram overlap, quality floor, self-play share, seen-table size.

## Verification and measurements

### Test gates

| Gate | Result |
| --- | --- |
| `gcc -std=c11 -O2 -Wall -Wextra -Werror tests/test_curriculum.c src/wubu_curriculum.c -lm` | 0 warnings, 438 assertions passed, 0 failed |
| `gcc -std=c11 -O1 -g -fsanitize=address,undefined,leak -fno-omit-frame-pointer -Wall -Wextra -Werror ...` | 438 assertions passed, 0 leaks, 0 UB, 0 ASan errors |

Test coverage includes: xxHash64 standard vectors + streaming equivalence, RNG
determinism/permutations, entropy/normalization, bigram model, quality gates and
anneal strictness, bandit learning + entropy/temperature + masking + frozen arm
+ UCB/Lagrangian + serialization, exact/Bloom/Count-Min/MinHash/page dedup +
persistence, difficulty weighting/plateau/buckets, quarantine anomaly classes +
release, cursor corruption/round-trip, self-play gates/sampling/determinism,
and full engine pipeline + save/load resume.

### Performance measurements

Measured on the build host (single process, `-O2`, 64 MiB hash buffer, 5,000
1 KiB documents, 2,000 1 KiB engine admissions; three runs shown as range):

| Operation | Measured |
| --- | --- |
| xxHash64 one-shot 64 MiB | 648 – 1,638 MB/s |
| xxHash64 streaming (4 KiB chunks) | 837 – 1,155 MB/s |
| Dedup filter, default config | 6,377 – 8,095 docs/s (6.2 – 7.8 MB/s), 5,000/5,000 accepted |
| EXP3 bandit update (8 basins) | 1.39M – 2.38M updates/s |
| Difficulty weighting | 9.1M – 19.9M ops/s |
| Quarantine check | 34.7M – 71.7M checks/s |
| Cursor serialize + deserialize round-trip | 219k – 393k round-trips/s (200k/200k ok) |
| Self-play without-replacement sampling | ~189M samples/s |
| Full engine admission (quality + dedup + quarantine + weighting) | 5.2k – 10.6k docs/s, 2,000/2,000 admitted |

Memory footprint: `sizeof(WuBuCurriculumEngine) = 2,376` bytes of scalar state;
dynamic allocations sized from config (default dedup tables ≈ 3.3 MiB, two
byte-bigram models ≈ 1.0 MiB). No leaks under LSan.

## Notes on integration

- The module is intentionally not wired into `Makefile` to keep this branch
  conflict-free for merges. Compile it as an additional translation unit or link
  it from a build rule.
- `wubu_curriculum_save_cursor` writes the cursor plus `.bandit`, `.dedup` and
  `.meta` sidecars atomically; `wubu_curriculum_load_cursor` validates the cursor
  checksum and the bandit/dedup state hashes before reporting a clean resume.
- The Python streamer/daemon can pass basin indices, loss and gradient-norm
  telemetry into the C engine through a thin wrapper or a future CLI binding;
  every control is already config- or state-driven.
