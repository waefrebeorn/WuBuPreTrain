# Wave 10B Dynamic Byte-Latent Patching (BLT-on-Ball)

Self-contained C11 byte-latent patching engine for WuBu. The delivery adds only
new files and leaves the shared build graph, existing sources, and API surface
untouched:

- `include/wubu_byte_patch.h` -- public C11 configuration, entropy, boundary,
  patch-plan, embedding, pooling, attention, controller, roundtrip, and
  benchmark APIs
- `src/wubu_byte_patch.c` -- implementation using libc and libm only
- `tests/test_byte_patch.c` -- deterministic 35-upgrade regression suite
  (689 assertions)
- `docs/WAVE10B_BYTE_PATCH.md` -- this measurement and upgrade record

Every tunable value -- embedding dimension, n-gram order, hash buckets/salt,
patch min/target/max, curvature, interior radius bound, entropy smoothing and
jump thresholds, classification ratios, attention/pooling temperatures,
attention window, controller rate, class flags, binary alignment, RGB channel
count, init scale, and seed -- is supplied by `WuBuBytePatchCfg` or
caller-owned tensors. No versioned filenames or symbols and no global manifold
constants or hyperparameters are introduced.

## Exact 35 W2500 upgrades

| W2500 ID | Upgrade | Public API | Regression test |
|---|---|---|---|
| W2500-2701 | Configurable byte-patch policy with defaults | `wubu_byte_patch_default_cfg` | `test_cfg_defaults` |
| W2500-2702 | Finite/range configuration validation | `wubu_byte_patch_cfg_validate` | `test_cfg_validation` |
| W2500-2703 | Streaming entropy model lifecycle | `wubu_byte_patch_entropy_init`, `wubu_byte_patch_entropy_reset` | `test_entropy_init_reset` |
| W2500-2704 | Streaming surprise and smoothed entropy | `wubu_byte_patch_entropy_observe`, `wubu_byte_patch_entropy_ema` | `test_entropy_observe` |
| W2500-2705 | Per-byte entropy and surprise series | `wubu_byte_patch_entropy_series` | `test_entropy_series` |
| W2500-2706 | Global entropy-jump boundary detection | `wubu_byte_patch_entropy_global_boundaries` | `test_global_boundaries` |
| W2500-2707 | Monotonic boundary filtering and spacing | `wubu_byte_patch_entropy_monotonic_boundaries` | `test_monotonic_boundaries` |
| W2500-2708 | UTF-8/code/binary/Pixel-RGB region classification | `wubu_byte_patch_classify` | `test_classify` |
| W2500-2709 | UTF-8 codepoint boundary preservation | `wubu_byte_patch_utf8_boundary` | `test_utf8_boundary` |
| W2500-2710 | Source-code token boundary preservation | `wubu_byte_patch_code_boundary` | `test_code_boundary` |
| W2500-2711 | Binary alignment boundary preservation | `wubu_byte_patch_binary_boundary` | `test_binary_boundary` |
| W2500-2712 | Pixel-RGB channel boundary preservation | `wubu_byte_patch_rgb_boundary` | `test_rgb_boundary` |
| W2500-2713 | Unified class boundary policy dispatch | `wubu_byte_patch_boundary_allowed` | `test_boundary_allowed` |
| W2500-2714 | Boundary snapping to nearest legal position | `wubu_byte_patch_snap_boundary` | `test_snap_boundary` |
| W2500-2715 | Patch plan allocation and lifecycle | `wubu_byte_patch_plan_init`, `wubu_byte_patch_plan_free` | `test_plan_lifecycle` |
| W2500-2716 | Adaptive patch planning with boundary preservation | `wubu_byte_patch_plan_build` | `test_plan_build` |
| W2500-2717 | Patch plan structural validation | `wubu_byte_patch_plan_validate` | `test_plan_validate` |
| W2500-2718 | Patch plan monotonic ordering guarantee | `wubu_byte_patch_plan_is_monotonic` | `test_plan_monotonic` |
| W2500-2719 | Patch plan class/length statistics | `wubu_byte_patch_plan_stats` | `test_plan_stats` |
| W2500-2720 | Seeded n-gram hash indexing | `wubu_byte_patch_hash_index` | `test_hash_index` |
| W2500-2721 | Deterministic hash embedder allocation | `wubu_byte_patch_embedder_init`, `wubu_byte_patch_embedder_free` | `test_embedder_lifecycle` |
| W2500-2722 | N-gram hash byte embeddings on the ball | `wubu_byte_patch_hash_embedding` | `test_hash_embedding` |
| W2500-2723 | Curvature-safe Poincare ball projection | `wubu_byte_patch_embed_to_ball` | `test_embed_to_ball` |
| W2500-2724 | Alias-safe Mobius gyro-addition | `wubu_byte_patch_mobius_add` | `test_mobius_add` |
| W2500-2725 | Variable-length Einstein midpoint pooling | `wubu_byte_patch_einstein_midpoint` | `test_einstein_midpoint` |
| W2500-2726 | Per-patch variable-length pooling | `wubu_byte_patch_pool_patches` | `test_pool_patches` |
| W2500-2727 | Byte-to-patch cross-attention encoder | `wubu_byte_patch_cross_attention_bytes_to_patches` | `test_attention_encoder` |
| W2500-2728 | Patch-to-byte cross-attention decoder | `wubu_byte_patch_cross_attention_patches_to_bytes` | `test_attention_decoder` |
| W2500-2729 | Adaptive patch-size controller lifecycle | `wubu_byte_patch_controller_init`, `wubu_byte_patch_controller_reset` | `test_controller_init` |
| W2500-2730 | Entropy/jump-driven patch-size adaptation | `wubu_byte_patch_controller_observe` | `test_controller_update` |
| W2500-2731 | Controller min/max bound clamping | `wubu_byte_patch_controller_size` | `test_controller_bounds` |
| W2500-2732 | Lossless patch reconstruction | `wubu_byte_patch_reconstruct` | `test_reconstruct` |
| W2500-2733 | Lossless roundtrip verification report | `wubu_byte_patch_roundtrip_verify` | `test_roundtrip_verify` |
| W2500-2734 | Planner/pooling throughput benchmark | `wubu_byte_patch_benchmark` | `test_benchmark` |
| W2500-2735 | Null/NaN/infinity/alias safety across the API | All entry points | `test_invalid_inputs` |

All 35 upgrades are implemented and covered: **35/35**.

## Algorithmic structure

The streaming entropy model maintains a 256-symbol count distribution. For each
byte it reports the negative log-likelihood surprise, the current Shannon
entropy, an exponentially smoothed entropy, and the last entropy jump. Global
boundary detection computes the per-byte entropy series, derives the jump mean
and standard deviation, and selects positions whose jump exceeds the configured
sigma/threshold floor. The monotonic filter sorts, deduplicates, enforces the
configured minimum spacing, and guarantees increasing boundary positions.

Patch planning classifies the buffer, combines global entropy-jump candidates
with the adaptive target size, snaps each candidate to a class-legal boundary
(UTF-8, code, binary alignment, or RGB channel), and updates the controller
after every patch. The controller shrinks the target under high relative
entropy or jump density and grows it under low entropy, always clamped to the
configured minimum and maximum.

N-gram trigram-or-configured-order hashes select seeded embedding rows that are
projected from tangent space into the Poincare ball with
`exp_0(v) = tanh(sqrt(c) ||v|| / 2) * v / (sqrt(c) ||v||)`, bounded by
`max_norm_ratio`. Patch pooling is the weighted Einstein midpoint

```text
gamma_i = 1 / sqrt(1 - c ||x_i||^2)
EinMid  = (sum gamma_i^T w_i x_i) / (sum gamma_i^T w_i)
```

Byte-to-patch cross-attention lets each patch query attend over the bytes of
that patch; patch-to-byte cross-attention lets each byte query attend over its
containing patch neighborhood, sized by `attention_window` (zero means all
patches). Softmax uses a split max-subtraction pass with the configured
temperature.

Partitioning is lossless by construction: reconstruction copies every patch
range in monotonic order and the roundtrip verifier compares byte mismatches
and FNV-1a hashes of the source and rebuilt buffers.

## Measured throughput

Benchmark configuration: `dim=8`, `hash_buckets=64`, `min_patch_bytes=8`,
`target_patch_bytes=32`, `max_patch_bytes=64`, `ngram_order=3`, 512-byte
pseudo-random binary input, 8 repeats (plan build plus pooling per repeat).

Representative optimized run:

```text
METRIC benchmark_bytes=4096 benchmark_patches=120 elapsed_s=0.007351000 bytes_per_sec=557203.102 patches_per_sec=16324.310
```

Three consecutive runs measured `517K`-`557K bytes/s` and `15.1K`-`16.3K
patches/s on this container.

## Gate R wall-clock comparison (strict)

`scripts/wubu_cli_integration_test.sh` (Gate R) requires entropy-patched
training to run at **strictly greater bytes/sec than the raw byte baseline**
(`entropy_bps > raw_bps`). The throughput check has **no tolerance, no
environment override, and no skip path**. To keep the comparison from flipping
on a shared CPU box, the gate alternates raw and entropy timed runs three times
(same `--max-seconds` window, same seed and batch) and compares the median
bytes/sec of each mode — the strict `>` comparison itself is unchanged. The
raw control runs with the same effective byte window as the entropy path
(`--ctx-len` derived from the entropy training log), so the throughput
comparison is not inflated by a smaller raw context.

### Compute-matched BLT quality comparison (budget-aware)

Throughput alone is not enough: entropy patching trades held-out byte quality
against speed. Phase 21 Lane 10's quality companion compared a raw control at
the tiny preset's 64-byte window (`ctx=64`) against an entropy run at
`ctx_len * patch_ctx_scale = 256` (`ctx=256`) with separate `--max-seconds`
budgets. That is not a fair quality comparison: the entropy run both saw a 4x
larger context and consumed a different number of optimizer steps/bytes before
the held-out BPC evaluation, and `Done! steps=... tokens=...` logs prove it.

`scripts/wubu_blt_budget_gate.py` parses both training logs (`Done!
steps=... tokens=...`, `ctx=`, `tok/step`) and eval logs. The `ctx=` parser
tolerates extra header fields after the window (for example `win=16`) so log
format growth cannot silently break Gate R. Gate R now:

- derives the effective byte window from the entropy training log (no
  hardcoded 256 or 64) and gives the raw control `--ctx-len "$BLT_EFF_CTX"`;
- keeps the strict throughput check unchanged: median of three alternating
  10 s runs with `entropy_bps > raw_bps` and the cost-adjusted ratio check;
- reports `raw_steps`, `entropy_steps`, `steps_ratio`, `raw_tokens`,
  `entropy_tokens`, `tokens_ratio`, `raw_ctx`, `entropy_ctx`, `raw_bpc`,
  `entropy_bpc`, `bpc_delta`, `raw_bps`, `entropy_bps`,
  `cost_adjusted_ratio`, and `quality` on one `BLT_REPORT` line;
- marks any comparison whose effective windows, steps, or tokens differ beyond
  the configured tolerances (`WUBU_BLT_CTX_TOLERANCE`,
  `WUBU_BLT_STEP_TOLERANCE`, `WUBU_BLT_TOKEN_TOLERANCE`) as
  `BLT_QUALITY=UNMATCHED` and never lets it claim `BPC_WIN`; the matched rerun
  fails closed (`--require-budget-match`) if parity is violated;
- keeps `BLT_QUALITY=CONFIRMED_WEAKNESS` for a measured BPC regression
  (`WUBU_BLT_MAX_BPC_REGRESSION`, default `0.0`);
- validates `WUBU_BLT_MAX_BPC_REGRESSION` (and the CLI value) fail-closed:
  NaN, Inf, and negative values are rejected as `BLT_BUDGET_ERROR` with exit
  code `4` instead of silently disabling the regression threshold;
- adds an explicit `--strict-quality` flag for enforcement runs. In default
  mode (Gate R) the helper still reports `CONFIRMED_WEAKNESS` as a companion
  verdict and exits `0`, so strict throughput + quality reporting stay
  compatible. With `--strict-quality` any matched-budget BPC regression
  (`CONFIRMED_WEAKNESS` or `BPC_REGRESSION_WITHIN_TOLERANCE`) or an
  unmatched budget exits `5`.

Exit-code contract for `wubu_blt_budget_gate.py compare`:

| Code | Meaning |
| --- | --- |
| `0` | pass (default mode reports `CONFIRMED_WEAKNESS` without failing) |
| `2` | budget `UNMATCHED` with `--require-budget-match` |
| `3` | throughput failure with `--enforce-throughput` |
| `4` | input/parse/validation error (includes NaN/Inf/negative thresholds) |
| `5` | `--strict-quality`: measured BPC regression or `UNMATCHED` budget |

#### Measured before (28829d6, old Gate R BLT section)

Minimal equivalent probe of the old Gate R fixture (3 alternating 10 s runs,
raw `ctx=64`, entropy `ctx=256` with `--patch-ctx-scale 4`):

```text
raw runs:     steps=1565 tokens=400640 10.12s (39603.9 tok/s)
              steps=1567 tokens=401152 10.11s (39673.9 tok/s)
              steps=813  tokens=208128 10.14s (20531.7 tok/s)
entropy runs: steps=713  tokens=730112 10.18s (71730.9 tok/s)
              steps=642  tokens=657408 10.20s (64432.7 tok/s)
              steps=315  tokens=322560 10.26s (31449.2 tok/s)
held-out:     raw_bpc=5.5351 (ctx=64)  entropy_bpc=5.5128 (ctx=256)
totals:       raw 3945 steps / 1009920 tokens vs entropy 1670 steps / 1710080 tokens
              tokens_ratio=1.6933  budget=UNMATCHED
```

The old gate read `bpc_delta=-0.0223` as a `BPC_WIN`, but the entropy side
trained on 1.69x the bytes with a 4x larger effective window. Under the
budget-aware helper this comparison is `UNMATCHED`. The same confound explains
the previously recorded lane-10 `BPC_WIN` (`raw_bpc=6.4518 entropy_bpc=5.0967
bpc_delta=-1.3551`), which was produced by the mismatched 64-vs-256 comparison
and is superseded.

#### Measured after (this worktree)

Gate R BLT section (raw `--ctx-len` derived from the entropy log = 256):

```text
timed (3 alternating 10 s runs, same effective window):
  raw     steps=209/199/168 (576)  tokens=214016/203776/172032 (589824)
  entropy steps=316/249/253 (818)  tokens=323584/254976/259072 (837632)
  tokens_ratio=1.4201  raw_bps=19194.6  entropy_bps=24973.7
  cost_adjusted_ratio=1.4768  raw_bpc=6.7893  entropy_bpc=5.9816
  quality=UNMATCHED (wall-clock budgets still differ; throughput gate passed)

matched-budget quality rerun (fixed 100 steps, seeds 42/43/44, same fixture):
  raw     steps=100/100/100  tokens=102400/102400/102400  bpcs=5.3646/5.0087/5.0362
  entropy steps=100/100/100  tokens=102400/102400/102400  bpcs=4.7056/4.8303/4.8281
  totals  steps 300 vs 300, tokens 307200 vs 307200, tokens_ratio=1.0000
  effective windows 256 vs 256  budget=MATCHED
  mean raw_bpc=5.1365  entropy_bpc=4.7880  bpc_delta=-0.3485
  raw_bps=10186.9  entropy_bps=14069.1  cost_adjusted_ratio=1.4816
  quality=BPC_WIN
```

At matched budgets (equal effective byte window, equal steps, equal trained
bytes) the entropy path measured lower held-out BPC on this host. `BPC_WIN` is
claimed only because the matched-budget rerun measured it; the timed
wall-clock comparison is `UNMATCHED` for quality and is used only for the
strict throughput check, which stays `entropy_bps > raw_bps` with no tolerance.
Bytes/sec and held-out BPC are different axes: the throughput gain is measured
with 10 s wall-clock runs while the quality claim requires matched
steps/tokens/window.

#### Lane 25b host re-measurement (exact)

Independent rerun on this 4-core host after `make -j4 fast`, same Gate R
fixture and parameters (`--scale tiny --n-layers 4 --batch 4 --workers 2`,
raw `--ctx-len 256`; entropy `--patch-mode entropy --patch-max-bytes 16
--patch-entropy-thresh 3.5 --patch-ctx-scale 4`, effective window 256 on both
sides):

```text
timed (3 alternating 10 s runs, ctx=256 both, throughput gate):
  raw     steps=117/125/123 (365)  tokens=119808/128000/125952 (373760)
          bps=10993.2/11707.3/11967.3 (median 11707.3)
  entropy steps=161/181/226 (568)  tokens=164864/185344/231424 (581632)
          bps=15392.5/17776.3/22069.8 (median 17776.3)
  tokens_ratio=1.5562  raw_bpc=7.3435  entropy_bpc=6.1989  bpc_delta=-1.1446
  cost_adjusted_ratio=1.7988  quality=UNMATCHED (wall-clock budgets differ)

matched-budget quality rerun (fixed 100 steps, seeds 42/43/44, ctx=256 both):
  raw     steps=100/100/100  tokens=102400/102400/102400  bpcs=5.3646/5.0087/5.0362
          tps=7848.2/6616.3/10316.5 (median 7848.2)
  entropy steps=100/100/100  tokens=102400/102400/102400  bpcs=4.7056/4.8303/4.8281
          tps=9980.7/11313.7/11701.6 (median 11313.7)
  totals  steps 300 vs 300, tokens 307200 vs 307200, tokens_ratio=1.0000
  effective windows 256 vs 256  budget=MATCHED
  mean raw_bpc=5.1365  entropy_bpc=4.7880  bpc_delta=-0.3485
  cost_adjusted_ratio=1.5465  quality=BPC_WIN (passes --strict-quality)
```

Honest verdict on this host: the strict throughput gate passes
(`entropy_bps=17776.3 > raw_bps=11707.3`) while the wall-clock quality
verdict is `UNMATCHED` (the entropy run consumed `1.5562x` the bytes in the
same wall-clock window). At matched budgets (equal window, 100 steps, 3 seeds)
the entropy path measured `-0.3485` BPC, so `BPC_WIN` is measured, not
assumed. The same matched comparison also passes `--strict-quality` (exit 0).

The C unit benchmark (`test_byte_patch` Test 39) is also budget-matched: the
raw control derives its window from the entropy config and both modes run the
same fixed step count. Current tiny-config run:

```text
raw_steps=60 entropy_steps=60 raw_tokens=61440 entropy_tokens=61440
raw_effective_ctx=256 entropy_effective_ctx=256 budget_matched=1
raw_bpc=4.2754 entropy_bpc=5.0585 raw_bytes_per_sec=9921.1 entropy_bytes_per_sec=20440.9
blt_quality_verdict=CONFIRMED_WEAKNESS
```

The 60-step C run is a short smoke measurement and honestly reports the BPC
regression; the 100-step matched Gate R rerun is the authoritative quality
claim. The `--self-test` regression proves the old 64-vs-256 window mismatch
is detected, a matched raw control passes, and a lower entropy BPC cannot
bypass byte/step parity to claim `BPC_WIN`.

### Boundary-byte causal-context mechanism

The entropy patch decoder previously used the *previous* patch's backbone
state `O[mm-1]` for every byte of patch `mm`, including its last byte, and the
patch backbone only ran over the first `M-1` patches (`TB = M-1`). The label for
the last byte of patch `mm` is the first byte of patch `mm+1`, so that boundary
byte was denied the current patch's causal backbone state. The backward pass
also routed all decoder gradients through `O[mm-1]`.

This mechanism is scoped to the dynamic entropy patch plan (`patch_mode == 1`
with a planned patch length). It routes the last byte of each planned patch to
that patch's backbone state `O[mm]` (its pooled encoder sees only tokens up to
that byte), runs the backbone over all `M` planned patches, and routes the
boundary gradient to `dC[mm+1]` -> `dO[mm]` in both the mean-pool and
causal-local-recurrent decoder paths. Fixed-size `patch_size > 1` behavior is
unchanged. A single-patch regression check in `test_byte_patch` asserts that
the patch encoder receives gradient when the window holds exactly one planned
patch.

Before/after on the same host (interleaved median of three alternating 10 s
runs, strict Gate R fixture; the raw control in those runs still used the old
64-byte window, so the BPC deltas are not compute-matched):

```text
before (438a7cd): raw_bpc=6.0778 entropy_bpc=5.0784 raw_bps=23817.0 entropy_bps=55846.8
after  (28829d6): raw_bpc=5.9735 entropy_bpc=5.0171 raw_bps=23370.6 entropy_bps=56681.3
```

The mechanism reduced held-out entropy-patch BPC by `0.0613` on that
interleaved rerun. The lane-10 final Gate R rerun (`raw_bpc=6.4518
entropy_bpc=5.0967 quality=BPC_WIN`) and its loaded-host counterpart
(`bpc_delta=+1.5119 quality=CONFIRMED_WEAKNESS`) were both budget-unmatched
(64 vs 256 window, arbitrary wall-clock steps) and are superseded by the
compute-matched numbers above. The strict median-of-3 `entropy_bps > raw_bps`
throughput comparison is unchanged.

## Build, test, and sanitizer results

Optimized command:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_byte_patch.c tests/test_byte_patch.c -lm -o /tmp/test_byte_patch
/tmp/test_byte_patch
```

Result: `RESULT pass=689 fail=0 total=689`, zero warnings.

Sanitizer command:

```bash
gcc -std=c11 -O1 -g -fsanitize=address,undefined,leak \
  -fno-omit-frame-pointer -Wall -Wextra -Werror -Iinclude \
  src/wubu_byte_patch.c tests/test_byte_patch.c -lm \
  -o /tmp/test_byte_patch_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_byte_patch_san
```

Result: `RESULT pass=687 fail=0 total=687` (two wall-clock throughput checks skip under sanitizers), 0 ASan findings, 0 UBSan findings,
0 leaks.

Repository-wide gates:

```text
make clean && make -j4 all && make -j4 fast   PASS (0 warnings under -Werror)
make -j4 test                                 PASS (1389 + 281 + 246 assertions)
make -j4 san                                  PASS (ASan + UBSan clean)
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
                                               PASS (15/15 gates)
```

## Before / after

- Before: the byte-latent patching module, its dedicated tests, and its
  documentation did not exist; there were 0 dedicated assertions for streaming
  byte entropy, global/monotonic entropy-jump boundaries, class-preserving
  boundaries, n-gram hash embeddings on the Poincare ball, Einstein midpoint
  pooling, byte<->patch cross-attention, adaptive patch-size control, lossless
  roundtrip verification, or planner/pooling throughput.
- After: all 35 upgrades are implemented in new self-contained files and
  covered by 689 passing assertions in the optimized build (687 under sanitizers),
  with all 15 strict timeless regression gates passing.
