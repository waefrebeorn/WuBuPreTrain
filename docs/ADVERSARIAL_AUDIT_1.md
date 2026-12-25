# Adversarial Red-Team & Vision Audit #1

- **Branch:** `feat/adversarial-vision-audit`
- **Audit date:** 2026-12-25
- **Role:** Independent adversarial red-team (did not write Wave 6–12).
- **Scope:** `wubu_omni_unify.c`, `wubu_omni_systems.c`, `wubu_ball_moe.c`,
  `wubu_ball_ssm.c`, `wubu_kernels.c`, `wubu_kvfs_pager.c`, `wubu_curriculum.c`,
  `wubu_hive_mesh.c`, `scripts/hf_omni_catalog.py`, and the live `src/wubu_model.c`.
- **Verdict in one line:** The SIMD kernel benchmarks and the live HF Parquet catalog
  are real; the marquee "headline" numbers from Wave 6–12 are largely **foghorns**
  (tautological or toy tests), and **none** of the Wave 6–12 modules are wired into
  the actual `wubu_fast` model. The real model still produces incoherent text at
  ~2.0 BPC.

---

## 1. Executive summary (brutally honest)

1. **OMNI-135 93.63 dB SNR is a tautology.** `wubu_omni_audio_rgb_encode()` is a raw
   16-bit PCM packer (header + 2 bytes/sample + peak normalisation), not WuBuZephyr.
   It bypasses `wubu_zephyr_encode_rgb()` (the STFT/spectral codec) completely. On the
   exact same 4000-sample clip, the real `wubu_zephyr_encode_rgb()` round-trip gets
   **13.61 dB** — failing the 40 dB gate that the test claims.
2. **OMNI-124 52.4 dB PSNR is a near-lossless format that EXPANDS data 2.00×.**
   The "codec" stores every 8×8 DCT coefficient as a signed 16-bit integer with a fixed
   quant step. Size is fixed at `2 bytes × coefs` regardless of `quant_step`, so it can
   never compress: 64×64 raw = 12,288 B → packed = 24,612 B (2.003×), 256×256 raw =
   196,608 B → 393,252 B (2.000×). The 52.4 dB headline is measured on a synthetic
   gradient/checkerboard frame; `wubu_sys_ssim_gray()` is a **global** SSIM (not local
   windowed SSIM) and is inflated by construction.
3. **Ball-MoE `cv=0.0000` is a static-batch toy loop.** The test runs 600 bias updates
   on the *same* 256-token synthetic batch with `capacity_factor = 10.0` (effectively
   infinite capacity). Re-running that setup is fine, but after a distribution shift
   the CV snaps back to **1.0000** (max/mean = 2.0). Capacity overflow also silently
   falls back to the same expert instead of dropping (`dropped = 0` even at
   `capacity_factor = 0.80`).
4. **Ball-SSM "100% 1024-token recall" is an identity passthrough.** The test sets
   `decay_min = decay_max = 1.0`, `contraction_min = contraction_max = 1.0`,
   `gate_b = 60` (sigmoid ≈ 1), feeds a single one-hot token followed by 1023 zero
   tokens, and checks that the final argmax equals the one-hot index. No distractors,
   no query, no decay. It proves the state is a bit-bucket, not recall.
5. **Kernels are real but dead code.** `test_kernels` measures genuine SIMD speedups
   (e.g. 8.95× `dot_f32` L1, 20× Q8 dot, 27× RMSNorm+SwiGLU), but `nm wubu_fast`
   shows **zero** `wubu_k*` symbols. `wubu_model.c` never includes `wubu_kernels.h`.
   The model's own `matvec_f32` remains scalar/compiler-autovectorised.
6. **KVFS pager, Curriculum, Hive Mesh are test-only.** None are referenced from
   `wubu_model.c`, `wubu_pretrain.c`, or `wubu_main.c`. They are linked into
   `wubu_fast` only for `wubu_kvfs_pager.c` (via `SRCS`) and are unlinked/unused; the
   other ten Wave 6–12 modules are in `TEST_EXTRA_SRCS` only and are not in the
   production binary at all. The live data pipeline uses Python
   `scripts/stream_parquet.py`, which has its own duplicate dedup/curriculum code.
7. **`wubu_omni_systems.h` and `wubu_omni.h` cannot be included in the same
   translation unit.** They both define `WUBU_MEDIA_PNG`, `WUBU_MEDIA_WAV` and
   `WUBU_MEDIA_ZEPHYR_TILE` with *different* values (compiler: redeclaration of
   enumerator). The "unified" Omni layer therefore cannot actually be unified in one
   C file.
8. **The real model is not coherent yet.** `wubu_fast` loaded
   `/workspace/WuBuPreTrain/checkpoints/wubu.wubu` (1.20M params, ctx 128, byte vocab
   256, step 20088, 41.1M tokens) and produced word-salad on all prompts (even greedy
   decoding degenerates to `"of the courses of the courses of the"`). Real held-out
   BPC is 2.063 (Shakespeare), 2.119 (FineWeb-Edu), 2.409 (code). The scorecard
   `macro_acc_norm` oscillates 21–34% with `n=20` per benchmark and ±16–20 point
   Wilson CIs — statistically indistinguishable from the 28.57% random baseline.
9. **What is genuinely real:** the 50-basin Hugging Face Parquet catalog
   (`--verify-basins` was re-run live: 50/50 verified, 11 domains, 100 rows decoded,
   6.39 MB of range reads, 0 failures), the SIMD kernel microbenchmarks, the
   mathematical unit tests (finite differences, parallel/recurrent scan parity, the
   core attention/model sanity tests), and the checkpoint/journal integrity machinery.

---

## 2. Method & evidence

Commands run on this worktree (`/workspace/WuBuPreTrain-audit1`):

```bash
make clean && make -j4 all && make -j4 fast     # pass, 0 warnings (-Werror)
make -j4 test                                   # pass (only 3 of 13 suites — see §3.8)
make -j4 test-all                               # pass (all 13 suites)
make -j4 san                                    # pass (ASan+UBSan+LSan, 0 leaks, 0 UB)
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh   # 17 passed, 0 failed
python3 scripts/hf_omni_catalog.py --verify-basins    # 50/50 live verified
```

Custom adversarial harnesses (compiled against the worktree objects) are under
`/tmp/wubu_audit/`. Generated artifacts:

- `/tmp/wubu_audit/omni_before_after.png`
- `/tmp/wubu_audit/zephyr_spectrogram.png`
- `/tmp/wubu_audit/live_training_curves.png`

### 2.1 Stress results

| Stress test | Result | Interpretation |
|---|---|---|
| Visual codec, 256×256 photo-like image, q=3 | PSNR 48.91 dB, SSIM 0.9999, **393,252 B vs 196,608 B raw = 2.000× EXPANSION** | No compression at any quant step |
| Visual codec, 256×256 photo-like image, q=30 | PSNR 33.47 dB, SSIM 0.9959, **same 393,252 B (2.00×)** | Size is fixed by format |
| Visual codec, random RGB noise, q=3 | PSNR 48.97 dB, SSIM 0.9999 | Near-lossless 16-bit DCT storage, not a codec |
| Audio: PCM-pack path (OMNI-135 test) | **93.63 dB** | Tautological raw 16-bit PCM |
| Audio: real `wubu_zephyr_encode_rgb`, OMNI-135 cfg (res=64, 0.25 s) | **13.61 dB** | Fails its own 40 dB gate |
| Audio: real `wubu_zephyr_encode_rgb`, default cfg (res=256, 1 s) tones / chirp | 34.81 / 43.75 dB | Real codec only works at 256×256 / 1 s |
| Ball-MoE static toy batch (test cfg, cf=10) | cv 1.7321 → **0.0000** | Matches test |
| Ball-MoE after distribution shift (cf=1.25) | cv **1.0000**, maxvio 2.000 | Bias is overfit to the static batch |
| Ball-MoE capacity overflow (cf=0.80) | dropped = 0 | Capacity is not enforced (fallback to full expert) |
| `nm wubu_fast \| grep -c wubu_k*` | **0** | Kernels not linked into the model |
| `nm wubu_fast \| grep -c wubu_ball_moe_*` etc. | **0** | Wave 6–12 modules absent from model binary |
| `wubu_fast` greedy generation | `"The capital of France is a concern of the course of the courses of the courses of the co"` | Coherent text not achieved |
| HF catalog live verify | 50/50 basins OK, 11 domains | **Real** |

### 2.2 Real model samples (`wubu_fast`, checkpoint `wubu.wubu`)

```
$ ./wubu_fast --load /workspace/WuBuPreTrain/checkpoints/wubu.wubu \
    --prompt "The history of the Roman Empire begins with" --tokens 96 --temp 0.8 --top-p 0.9 --seed 42
The history of the Roman Empire begins with cholesterolic metoring on the corn that counters for financial goats to be under the rocher of
[WuBu inference: 1936.3 tok/s]

$ ... --prompt "def fibonacci(n):\n" --tokens 96 --temp 0.8 --top-p 0.9 --seed 43
def fibonacci(n):
 *   1. point of the norm: = i end =============================================================
[WuBu inference: 848.0 tok/s]

$ ... --prompt "In a shocking finding, scientists discovered that" --tokens 96 --temp 0.8 --top-p 0.9 --seed 44
In a shocking finding, scientists discovered that the previous component in the ears of the world. In the art are regionally moved about homes an
[WuBu inference: 719.3 tok/s]

$ ... --prompt "The capital of France is" --tokens 64 --temp 0.0 --top-p 1.0 --seed 7
The capital of France is a concern of the course of the courses of the courses of the co
[WuBu inference: 1088.1 tok/s]
```

Held-out BPC measured on the same checkpoint:

| Corpus | BPC | PPL | max_bn2 |
|---|---|---|---|
| `val_shakespeare.txt` | 2.0628 | 4.18 | 0.76305 |
| `val_fineweb_edu.txt` | 2.1192 | 4.34 | 0.76298 |
| `val_code.txt` | 2.4088 | 5.31 | 0.76313 |

These are byte-level BPC numbers for a 1.2M-parameter, 128-token-context, 4-layer
model. `max_bn2` sits flat at ~0.763 across the whole run (below the 0.80 gate, but
not moving). The live daemon's `sitrep.json` shows `rollback_count: 4` and a best
FineWeb BPC of 2.2966.

---

## 3. Module-by-module red-team findings

### 3.1 `wubu_omni_unify.c` — OMNI-135 audio round-trip (FOGHORN)

- The 93.63 dB claim comes from `wubu_omni_audio_rgb_encode()` at
  `src/wubu_omni_unify.c:1634`, which writes a 24-byte header followed by
  `int16` PCM samples (`round(norm * 32767)`), then a hash. It never calls
  `wubu_zephyr_encode_rgb()`. There is no STFT, no spectral coding, no neural path.
- The same function is used by `wubu_omni_unify_smoke()` (OMNI-135) and by
  `test_omni_135_smoke_and_live()` at `tests/test_omni_unify.c:842–880`.
- With `zephyr_min_snr_db = 40.0` (`src/wubu_omni_unify.c:236`), the test passes
  because raw PCM gives ~90+ dB for any bounded signal.
- Same worktree, same config, actual `wubu_zephyr_encode_rgb()`: **13.61 dB**.
- Also: tile usage is 8024 bytes for 8000 bytes of raw float→int16 payload — another
  2× expansion behind the "audio in RGB" claim.
- The live harness (OMNI-135) likewise only pushes raw PCM tiles; it does not run the
  spectral codec.

### 3.2 `wubu_omni_systems.c` — OMNI-124 visual codec (FOGHORN)

- `wubu_sys_visual_encode_rgb()` uses a real 8×8 DCT (`vc_dct_forward`), but stores
  every coefficient as `int16` with a fixed `quant_step` (default 3.0) at
  `src/wubu_omni_systems.c:2719–2728`.
- `wubu_sys_visual_encoded_size()` is `blocks × coefs × 3 × 2 + 36` — completely
  independent of quant step. It is therefore always ~2× raw RGB, never compression.
- `wubu_sys_ssim_gray()` (`src/wubu_omni_systems.c:2433`) computes a single global
  SSIM over the whole image (one mean, one variance, one covariance), not the standard
  local-window SSIM. Global SSIM saturates near 1.0 and cannot detect local block
  artifacts well.
- The test frame `omni124_make_structured_frame()` is a synthetic gradient plus
  checkerboard plus a few rectangles; the 52.4 dB headline is not a natural-image
  result.
- Stress on a photo-like 256×256 image gives 48.9 dB / 0.9999 and **2.00× expansion**;
  noise gives 48.97 dB / 0.9999 — confirming "near-lossless storage", not a codec.
- The "codec" does detect bitstream corruption via FNV hash (that part is real).

### 3.3 `wubu_ball_moe.c` — `cv=0.0000` (FOGHORN)

- Test setup (`tests/test_ball_moe.c:398–462`): T=256, 4 experts, `top_k=1`,
  `capacity_factor=10.0`, 600 iterations of forward + `update_router_bias` on the
  **same** synthetic token batch, then asserts `cv < 0.05`.
- My adversarial run: same toy gives cv 1.7321 → 0.0000 (honest reproduction).
  With the real default `capacity_factor=1.25`, static batch still reaches 0.0000,
  **but a distribution shift gives cv 1.0000 and maxvio 2.000**.
- Capacity accounting has a hole: when an expert is at capacity the token falls back
  to `top_idx[0]` (`src/wubu_ball_moe.c:1135–1143`), so `tokens - total_assignments`
  stays 0 even at `capacity_factor=0.80`.
- Not referenced by `wubu_model.c`, `wubu_pretrain.c`, or `wubu_main.c`. Not linked into
  `wubu_fast`. It is a standalone engine with a toy drop-in test.

### 3.4 `wubu_ball_ssm.c` — 100% 1024-token recall (FOGHORN)

- `tests/test_ball_ssm.c:496–577` sets `contraction_min = contraction_max = 1.0`,
  `decay_min = decay_max = 1.0`, `gate_b = 60.0`, `in_w = 1.0`.
- Sequence: one one-hot token at position 0, then 1023 zero tokens. Checks the final
  state and argmax equal the original one-hot index. There is no distractor stream,
  no query token, no gate competition, and no decay.
- This tests the identity/passthrough path only. It is not long-range recall.
- The scan-vs-recurrent parity test is genuine and valuable; the "recall" claim is not.

### 3.5 `wubu_kernels.c` — real SIMD, zero wiring

- The kernel tests are real: finite-difference gradient checks, quantization error
  bounds, and a measured table (`test_kernels`): e.g. `dot_f32` 8.95×, `norm2_f32`
  19.55×, `mobius_add` 55.75×, `q8_0_dot` 20.51×, `rmsnorm_swiglu` 27.57× (AVX-512F
  on this host).
- **None of it touches the model.** `grep -rn wubu_kernels src include` shows only
  `src/wubu_kernels.c`, `include/wubu_kernels.h`, and `tests/test_kernels.c`. `nm
  wubu_fast` contains no `wubu_k*` symbols. `wubu_model.c` implements its own
  `matvec_f32` and inline AVX fast-exp/sigmoid only.
- So the W2500 "SIMD upgrades" contribute **0 tok/s** to `wubu_fast`.

### 3.6 `wubu_kvfs_pager.c` — synthetic vector retrieval, unused

- The 1M/16-needle benchmark builds random near-orthogonal "needle direction" vectors
  and queries them with the exact same direction. It is a pager/page-index stress
  test, not a language-model KV-cache retrieval benchmark (no transformer K/V
  tensors, no attention query).
- `wubu_kvfs_pager.c` is in `SRCS`, so symbols are linked into `wubu_fast`, but there
  are **0 call sites** in `wubu_model.c`, `wubu_pretrain.c`, `wubu_main.c`, or
  `main.c`. It is dead weight in the binary.
- The 1M-resident-RAM bound (~<=1MB) and hierarchical leaf-eval reduction are real
  engineering properties of the pager itself.

### 3.7 `wubu_curriculum.c` and `wubu_hive_mesh.c` — test-only, duplicate pipelines

- Both are in `TEST_EXTRA_SRCS` only; not linked into `wubu_fast`.
- The live streaming path uses `scripts/stream_parquet.py`, which has its own
  `QualityFilter`, `RollingDedup` (MinHash LSH), DoReMi, annealing, and DRR classes.
  The C curriculum engine is an unused parallel implementation.
- Hive mesh DiLoCo and speculative decoding are validated only with in-process toy
  tests; there is no real multi-host network path exercised by the model.

### 3.8 `scripts/hf_omni_catalog.py` — REAL

- Ran `python3 scripts/hf_omni_catalog.py --verify-basins` immediately before writing
  this report: **50/50 basins verified, 0 failed, 11 domains, 100 rows decoded,
  6,385,404 bytes of Parquet range reads, 88.6 KB/s**. The catalog is real and live.
- Caveat: it is a *data catalog / streaming helper*, not part of the model. Whether
  the daemon actually consumes these basins (rather than FineWeb-Edu only) was not
  established here.

### 3.9 `src/wubu_model.c` / `wubu_fast` — the real model

- Real architecture, real training loop, real checkpoint load (112/112 tensors), real
  `val_bpc` telemetry, but the quality claims are far ahead of the evidence:
  - 1.20M params, 4 layers, d=128, H=16, ff=256, **ctx=128**, byte vocab 256.
  - `eval_history.jsonl`: 126 eval cycles from step 5250 → 19688. `val_bpc` moves
    ~2.15 → ~2.02 (best 1.98), then plateaus; 33 of the cycles have `None` for
    `val_bpc` / `fineweb_val_bpc` (incomplete telemetry).
  - 9 scorecards: `macro_acc_norm` 21.4% → 34.3% → 21.4% → 27.9%; n=20 per benchmark;
    CI half-widths 11–20 points; random baseline 28.57%. This is noise.
  - Even greedy decoding repeats tokens (`"of the courses of the courses of the"`).
- `make test` runs only `test_wubu_pretrain`, `test_kvfs_pager`, `test_plato_absorb`.
  The 10 newer suites are only run by `make test-all` / Gate N. Gate N does compile
  and run all 15 suites, so the regression gate covers them; `make test` alone does
  not.
- Gate N compiles each `tests/test_*.c` separately, which hides the header enum clash
  described below.

### 3.10 Header/unification bug

`include/wubu_omni_systems.h:537–542` and `include/wubu_omni.h:777–786` define the
same enum names with different values:

| Enumerator | `wubu_omni_systems.h` | `wubu_omni.h` |
|---|---|---|
| `WUBU_MEDIA_PNG` | 0 | 2 |
| `WUBU_MEDIA_WAV` | 1 | 4 |
| `WUBU_MEDIA_ZEPHYR_TILE` | 2 | 6 |

Including both headers in one `.c` file fails with `redeclaration of enumerator`.
That means the "unified Omni" system is not actually composable in a single
translation unit. Any future integration will have to fix this first.

### 3.11 Tautological regression gate: Gate O

`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` reports:

```
Gate O: 200-step training: BPC 8.1733 -> 0.6210 (drop 7.5523 >= 0.15),
        max_bn2=0.4858 < 0.80, throughput=40528.7 tok/s
```

That "training quality" gate runs on a single sentence of text repeated 500×, so
dropping BPC to 0.62 is memorisation of a constant string, not learning. It gives a
false sense of model improvement.

---

## 4. Exact Agentastic Vision verdict

Command run:

```bash
/home/box/.agentastic/bin/agentastic exec \
  --dangerously-bypass-approvals-and-sandbox --ephemeral \
  -i /tmp/wubu_audit/omni_before_after.png \
  -i /tmp/wubu_audit/zephyr_spectrogram.png \
  -i /tmp/wubu_audit/live_training_curves.png \
  -o /tmp/wubu_audit/vision_verdict.md -
```

Verbatim verdict from `/tmp/wubu_audit/vision_verdict.md`:

```markdown
The red audit captions are largely **correct**. The "foghorn" claims are the original
codec/training headlines they are debunking, not the captions themselves.

## 1. `omni_before_after.png`

**Visually observed**
- Reconstruction is nearly indistinguishable from the input at full size. The
  checker/gradient pattern, black L-shaped strokes, and color balance are preserved.
- In the 2× zoom, there is no visible 8×8 blockiness, ringing, ghosting, color bleed,
  or obvious blur. Any softening is extremely subtle.
- The amplified error map is essentially black and speckled. Pixel statistics confirm
  this is not a blank fake: mean absolute error is about **0.65/255**, maximum
  **4/255**; after ×8 amplification, most values are still only ~5/255.
- Residual statistics are noise-like and show no concentration on 8×8 block edges. So
  the near-black error map is **consistent with 48.9 dB**, not suspicious by itself.

**Problems / limitations**
- The error map is a poor diagnostic. ×8 amplification is still too dark and lacks a
  colorbar, auto-normalization, or separate luminance/chroma residuals. It cannot
  convincingly prove the absence of structured artifacts.
- The input is a highly regular synthetic checker/gradient pattern, not evidence of
  natural-image performance.
- Most important: **196,608 B → 393,252 B is 2.00× expansion**, not compression. Any
  near-lossless result is bought by storing 16-bit DCT coefficients—2 bytes per
  coefficient versus 1 byte per raw RGB sample. The 52.4 dB headline is therefore not
  a compression achievement.
- The image is honest about this, but any presentation of it as a strong visual codec
  is misleading.

**Verdict:** Near-lossless reconstruction on this synthetic frame: **REAL**.
Compression claim/52.4 dB headline: **FOGHORN**. Error map: numerically valid but
visually uninformative.

## 2. `zephyr_spectrogram.png`

**Visually observed**
- Input and PCM-pack waveforms match; PCM is a bypass, exactly as labeled.
- The actual Zephyr waveform is visibly altered: lower amplitude, changed envelope,
  and different local oscillations. It still tracks the general chirp pattern, but
  with substantial error.
- The PCM spectrogram is visually identical to the input.
- The Zephyr spectrogram shows genuine damage:
  - The lower spectral band is largely lost or suppressed.
  - The remaining bright band is broken, wavy, and smeared.
  - There are low-frequency plumes/time-smearing near the beginning and end edges.
  - There is visible frame-level blotchiness and loss of clean harmonic structure.
- SNR numbers agree with the visual: actual Zephyr is about **13.6 dB**, far below the
  40 dB gate, and not merely a plotting artifact.

**Problems / limitations**
- Spectrogram axes have no time labels, frequency labels, amplitude scale, or dB
  colorbar. The viewer cannot tell absolute frequency ranges or how severe the damage
  is quantitatively.
- White text overlays the bright spectral band, obscuring part of the data.
- The 93.63 dB figure is not a codec result at all: it is raw 16-bit PCM packing and is
  approximately tautological. Using it as an audio-codec headline is **FOGHORN**.
- No compressed bitrate is shown, so this proves quality failure but not the full
  rate-distortion picture.

**Verdict:** Real spectral damage, time-smearing, and waveform corruption: **REAL**.
"93.63 dB audio codec" claim: **FOGHORN**.

## 3. `live_training_curves.png`

**Visually observed**
- `val_bpc` improves from roughly 2.15 to 2.02 over the run, but the improvement is
  modest and oscillatory. The last ~60 cycles are essentially a noisy plateau around
  2.0–2.05 BPC.
- A single late blue spike to about 2.22 BPC appears as an obvious outlier and is not
  annotated or investigated.
- `fineweb_val_bpc` fluctuates around 2.3–2.4 BPC without a convincing sustained recent
  decline.
- `max_bn2` is completely flat at about 0.763, far below the 0.80 gate. That means no
  movement or closure progress, but being below the gate may itself be acceptable;
  "never approached" is an editorial framing, not proof of failure.
- Scorecard accuracy ranges roughly **21–34%**, with enormous error bars (about 15–20
  points). The first point is an outlier; afterward there is no meaningful trend and
  no evidence of learning above noise.
- The bottom panel shows oscillation with no clear long-term improvement, apart from
  the early baseline shift already present.

**Problems / limitations**
- Y-axis labels overlap axis text and tick labels in several panels; numeric x-axis
  tick labels are absent entirely, so the time/step scale cannot be verified from the
  image.
- The "no long-term improvement" caption is slightly overstrong: there is an early
  val-BPC improvement of about 0.1 BPC, followed by a plateau. "No recent improvement"
  would be more precise.
- The plot has one obvious unflagged outlier spike that weakens the visual narrative.
- Small scorecard sample sizes make the accuracy curve underpowered; the image
  correctly says the deltas are statistically indistinguishable from noise.

**Verdict:** Noisy plateau, no convincing recent learning, and flat closure metric:
**REAL**. Any claim that this run demonstrates strong live training progress:
**FOGHORN**.

## Real vs. foghorn ranking

**Most real**
1. Zephyr STFT codec causes real spectral damage and fails its gate.
2. OMNI visual "codec" is a 2× expansion, not compression.
3. PCM-pack 93.63 dB is a tautological bypass, not a codec result.
4. Training curves show noise, plateau, and no measurable scorecard learning.
5. The OMNI reconstruction really is near-lossless on this synthetic frame.

**Most foghorn / misleading**
1. Presenting OMNI's 52.4 dB or 2×-expansion format as compression.
2. Presenting OMNI-135's PCM-pack 93.63 dB as WuBuZephyr codec quality.
3. Claiming meaningful live training progress from the displayed curves.
4. Treating the near-black residual map as proof of no artifacts without scaling it
   usefully.
5. Overstating "no long-term improvement" across the entire training run.

**Confidence in these audit verdicts**
- OMNI visual artifact: **8/10**
- Zephyr audio artifact: **9/10**
- Live training curves: **8/10**
```

---

## 5. Ranked REAL vs FOGHORN

### REAL (verified)
1. **Hugging Face Parquet catalog** — 50/50 basins live-verified, 11 domains, real
   rows decoded over the wire with zero full downloads.
2. **SIMD kernel microbenchmarks** — real AVX2/AVX-512 dispatch, real speedups
   (up to ~55× on `mobius_add`, ~20× on Q8 dot, ~27× on RMSNorm+SwiGLU).
3. **Core mathematical correctness tests** — FD gradient checks, scan parity,
   checkpoint integrity/CRC/journal, finite-difference Riemannian checks.
4. **The OMNI video/image DCT reconstruction itself** is near-lossless *as a raw
   16-bit coefficient store* (48.9–52.4 dB on synthetic frames), and corruption is
   detected by hash.
5. **Live training telemetry** — the BPC curves and rollback journal are real; the run
   really does show early improvement then plateau.
6. **The actual model architecture/checkpoint pipeline** — loads 112/112 tensors,
   inference works, throughput 719–1936 tok/s on CPU.

### FOGHORN / TAUTOLOGY (misleading as claimed)
1. **OMNI-135 93.63 dB "Zephyr codec" SNR** — raw 16-bit PCM packing; actual Zephyr
   codec is 13.61 dB at that configuration.
2. **OMNI-124 52.4 dB PSNR as a "codec"** — 2.00× data expansion at every quant step,
   global SSIM, synthetic gradient frame.
3. **Ball-MoE `cv=0.0000`** — 600 bias updates on one static 256-token toy batch with
   capacity_factor=10; after distribution shift CV is 1.0; capacity overflow is not
   enforced; module not wired into the model.
4. **Ball-SSM "100% 1024-token recall"** — identity passthrough with decay=1,
   contraction=1, gate_b=60, one-hot marker, no distractors or query.
5. **"All 13 suites wired into Makefile"** — true for `make test-all` and Gate N, but
   `make test` still runs only 3 suites; Wave 6–12 modules are in `TEST_EXTRA_SRCS`
   and absent from `wubu_fast`.
6. **Kernels "speed up the model"** — no call sites, no symbols in `wubu_fast`;
   measured speedup is microbenchmark-only.
7. **KVFS 1M 16-needle recall** — synthetic orthogonal vectors, exact-copy queries, no
   transformer K/V, no call sites in the model.
8. **Gate O "BPC 8.17 → 0.62"** — memorises one repeated sentence.
9. **Scorecard macro_acc_norm (21–34%)** — n=20, CI ±16–20, random baseline 28.57%;
   not statistically distinguishable from chance.
10. **"Omni-unified" system** — headers cannot be compiled together (enum redefinition).

---

## 6. Top 5 highest-leverage fixes (make REAL `wubu_fast` smarter & faster)

1. **Wire `wubu_kernels` into `wubu_model.c` and verify the end-to-end gain.**
   Replace the scalar `matvec_f32`/dot/RMSNorm+SwiGLU hot paths with
   `wubu_kdot_f32`/`wubu_kmatvec_*`/`wubu_kfused_rmsnorm_swiglu_f32` (or the
   quantized matvecs), add `wubu_kernels.c` to `SRCS`, and measure `tok/s` before/after
   on the 1.2M checkpoint. Today the 20–55× microbenchmark speedups deliver **0** to
   the real model.
2. **Break the 2.0 BPC / 128-token context ceiling with real data and scale.**
   The model (1.2M params, 4 layers, d=128, ctx=128, byte vocab) is still word-salad.
   Increase context beyond 128 bytes, train on far more real FineWeb-Edu (the daemon
   has seen only ~41M tokens and 4 rollbacks), and add a subword/BPE tokenizer or
   larger model so attention has enough context and vocabulary to form syntax.
   Evaluate on a disjoint real corpus and on a generation coherence suite, not just BPC.
3. **Stop tautological metrics; make the gates measure what they claim.**
   - Replace the OMNI-135 PCM pass-through with `wubu_zephyr_encode_rgb` (or rename it
     explicitly as a lossless PCM fallback and report the real 13.6 dB STFT result).
   - Report compression ratio in OMNI-124 and replace global SSIM with windowed SSIM;
     fail any test whose output is larger than raw.
   - Replace the static-batch MoE CV test with a stream that shifts distribution and
     enforce real capacity (or document dropless semantics).
   - Rewrite the Ball-SSM recall test with a distractor stream + random query and
     decay < 1.
   - Make `make test` run `test-all` and add a compile check that includes all public
     headers in one TU (this catches the `WUBU_MEDIA_*` enum collision).
4. **Make the model actually use the data pipeline it claims.**
   Wire the real curriculum/dedup/streaming path (or delete the unused duplicate C
   implementation) and feed the daemon from multiple basins rather than only
   FineWeb-Edu. Rebuild the 13-gram contamination and domain-BPC checks on real
   validation sets, and fix the 33 missing BPC telemetry entries.
5. **Raise scorecard power and add a coherence regression.**
   Current scorecards are n=20 per benchmark with ±17-point Wilson intervals, so they
   cannot detect learning; increase to n≥200 (or report CIs and refuse to claim a
   delta unless non-overlapping). Add a deterministic 50-prompt generation suite
   scoring n-gram diversity / repetition / perplexity so regressions like the greedy
   `"of the courses of the courses of the"` collapse are caught automatically.

---

## 7. Gate results (all green)

| Gate | Command | Result |
|---|---|---|
| Build | `make clean && make -j4 all && make -j4 fast` | PASS, 0 warnings under `-Werror` |
| Unit | `make -j4 test` | PASS (3 suites; use `test-all` for all 13) |
| Sanitizers | `make -j4 san` | PASS (ASan + UBSan + LSan, 0 leaks, 0 UB) |
| Regression | `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` | **17 passed, 0 failed** |
| HF catalog | `python3 scripts/hf_omni_catalog.py --verify-basins` | 50/50 live verified, 0 failed |

**Bottom line:** The worktree builds cleanly and all gates pass, but passing the gates
is not evidence of the advertised capabilities. The real `wubu_fast` model is still a
1.2M-param byte-level prototype that generates incoherent text at ~2.0 BPC and does
not use the Wave 6–12 engines. The genuine wins are the SIMD kernels (unused), the
live HF catalog (real), and the core math/infra tests. Fix the top five items above
before making any headline capability or quality claim.
