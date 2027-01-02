# G6 HPQ latent codec (staged geodesic residual VQ + CABAC)

Status: WIRED (default ON), gate GL. Card `hyperbolic-residual-vq`
(`research/math_cards_signal.json`), from the signal-codec gap row in
[`docs/MATH_GAP_MAP.md`](MATH_GAP_MAP.md).

## What landed

- `include/wubu_hpq.h` / `src/wubu_hpq.c` — port of
  `WuBuMath/src/audio/wubu_hpq.c`: `L`-stage residual VQ on the Poincaré ball,
  acosh geodesic nearest-codeword assignment, per-stage residual subtraction
  and ball projection (`wubu_hpq_build`, `wubu_hpq_encode`, `wubu_hpq_decode`,
  `wubu_hpq_geodesic`, `wubu_hpq_distortion`, `wubu_hpq_bits_per_vector`).
  Curvature, ball cap fraction, stage count, codeword count and k-means
  iterations are all caller-supplied arguments (no baked constants).
- `include/wubu_cabac.h` / `src/wubu_cabac.c` — CABAC binary arithmetic coder
  ported from `WuBuMath/src/math/wubu_cabac.c`, with the coder state inside
  the encoder/decoder structs (reentrant). `wubu_hpq_stream_encode/decode`
  frame the codebooks plus a CABAC-coded stage index stream (per-stage,
  per-bit contexts, fixed-length binary tree over `[0, K)`).
  - Untrusted stream bounds: the decoder enforces `L <= 64`, `K <= 4096`,
    `D <= 256` (`WUBU_HPQ_MAX_*`), multiplies `L*K*D` with explicit
    overflow checks, and rejects any payload shorter than the declared
    codebook. `wubu_omni_tile_hpq_decode` reads the header dimension and
    rejects `D != 3` BEFORE decoding into its `3 * max_vecs` destination.
  - A failed/clipped CABAC encode fails `omni_tile_hpq_emit` (returns -1);
    the report never falls back to nominal `L*log2(K)` bits.
- Live Omni latent path (`src/wubu_omni.c`): `WuBuOmniBridgeCfg` gains
  `hpq_stages`, `hpq_codewords`, `hpq_iters`, `hpq_curvature`, `hpq_cap_frac`.
  `wubu_omni_tile_to_tokens` branches to `omni_tile_hpq_emit` when
  `hpq_stages > 0` (the legacy mean-RGB `quant_levels` path is
  `--hpq-stages 0`). Audio goes through the same path via the WuBuZephyr
  STFT-to-RGB tile (`wubu_omni_wav_to_tokens`).
  - `omni_tile_hpq_emit` calls `wubu_gpu_hpq_encode_f32` /
    `wubu_gpu_hpq_decode_f32`, so the live path dispatches to the CUDA
    kernels when the active backend is CUDA and falls back to CPU otherwise.
  - Held-out split: the codebook is built on a deterministic training split
    (indices `i % 4 != 3`) and the reported `hpq_distortion`, `hpq_geodesic`
    and `quant_psnr_db` are computed only on the held-out vectors
    (`i % 4 == 3`, `hpq_eval_vectors` in the report, `hpq_heldout=true`).
    Tiles with fewer than 4 vectors set `hpq_heldout=false` (codebook-leak
    in-sample fit).
  - `wubu_omni_tile_hpq_encode` emits tokens + the CABAC stream;
    `wubu_omni_tile_hpq_decode` reconstructs the RGB tile.
  - `WuBuOmniBridgeReport` now carries `hpq_distortion`, `hpq_geodesic`,
    `hpq_bits_per_vector`, `hpq_stream_bytes`, `hpq_stages`, `hpq_codewords`,
    `hpq_eval_vectors`, `hpq_heldout`.
    The `--omni-encode-rgb/--omni-encode-wav` JSON report prints them.
- CLI: `--hpq-stages L` and `--hpq-codewords K` (`src/wubu_main.c`).
- Defaults (ALL-DESIGNS-ON): `hpq_stages=4`, `hpq_codewords=16`,
  `hpq_iters=6`, `hpq_curvature=0.1`, `hpq_cap_frac=0.999`. Curvature `0.1`
  puts the `[0,1]^3` mean-RGB cube inside the ball radius (`1/sqrt(c) ≈ 3.16`)
  so the ball projection does not eat the latent.
- CUDA: `wubu_hpq_encode_kernel` / `wubu_hpq_decode_kernel` in
  `src/wubu_gpu_kernels.cu`, backed by the shared device math
  (`wubu_kmath_hpq_geodesic/project/encode/decode` in
  `src/wubu_gpu_kernel_math.h`) and dispatched through
  `wubu_gpu_hpq_encode_f32` / `wubu_gpu_hpq_decode_f32`
  (`src/wubu_gpu_backend.c`). CABAC stays on the host (sequential stream).
  `tests/test_wubu_gpu_kernel_parity.c` compares the shared device-math
  (`wubu_kmath_hpq_encode/decode`) with the CPU reference on every host, and
  only asserts the public backend parity when `wubu_gpu_active_kind()` is
  CUDA (on a CPU-only build the backend call is the CPU fallback and is
  reported as skipped, not as a parity pass).

## Measured (CPU, gate GL; no training)

Command: `make -j2 test_wubu_hpq && ./test_wubu_hpq` (58 checks, 0 failures).

| Measurement | Value |
|---|---|
| HPQ core stream (128 random 3-D points, L=2 K=8) | 19.375 bits/vector (incl. 192 B codebook + 28 B header) vs fp32 96 bits |
| HPQ distortion | MSE 0.021098, mean geodesic 9.79 |
| Monotone refinement (L=1,2,3) | MSE 0.0577 > 0.0196 > 0.0105 |
| Per-tile 64x64 PPM frame (16 patch latents, L=4 K=16) | held-out (4 vectors) MSE 0.000112 vs mean-RGB `quant_levels` held-out 0.003093 |
| Per-tile held-out PSNR | 39.50 dB (HPQ) vs 25.10 dB (legacy control) |
| Per-tile CABAC round-trip PSNR | 21.99 dB (patch-mean reconstruction, all 16 vectors) |
| Per-tile stream bytes/vector | 409.5 bits (codebook-dominated: 768 B codebook for 16 vectors) |
| Audio 1 s chirp WAV -> WuBuZephyr tile | zephyr SNR 45.99 dB, HPQ tile PSNR 17.27 dB, 30.03 bits/vector over 256 vectors |
| Corpus codec (32 procedural `gen_train_ppm`-style frames -> 512 patch latents, codebook trained on 256, held-out stream 256) | 41.0 bits/vector vs fp32 96 (2.34x lower); MSE 0.001869 vs legacy `quant_levels` 0.003002 |
| G6 motion-category recognition (5-way nearest-centroid, centroids fitted on train split, held-out 256 patch latents, chance 0.20) | fp32 control 0.7148, HPQ 0.7109 (drop 0.39 pp <= 5 pp) |

Win-threshold check (corpus codec, shared codebook): >=2x lower latent bytes
(41.0 vs 96 bits/vector), reconstruction distortion no worse than the
`quant_levels` control (0.00187 <= 0.00300), recognition accuracy drop 0.39 pp
(<= 5 pp from the measured fp32 control).
Per-tile self-contained coding is **not** a win: the codebook is re-sent with
every tile (409.5 bits/vector at 16 patches); amortizing one codebook across a
tile corpus (or larger tiles) is required. Reported as measured.

Caveats:

- No real held-out audio corpus is tracked in this tree (`data/` holds only
  `atlas.json`); the audio fixture is a deterministic multi-tone chirp WAV.
  The PPM frames follow the `WuBuMath/tools/gen_train_ppm.c` procedural
  generator (5 motion classes). The gate keeps the numeric thresholds strict.
- No GPU is available in this worktree (no nvcc, no device), so the CUDA
  kernel TU is not compiled here; the live path is wired through the
  `wubu_gpu_hpq_*` dispatch and the shared device math is host-parity tested.
  The matched-token GPU A/B is queued in `docs/NOW.md` under `## needs-gpu`.

## Verification

- `make -j2 wubu-fast` — links with the new files.
- `./scripts/check_all_headers.sh` — headers (incl. `wubu_cabac.h`,
  `wubu_hpq.h`) compile standalone and together; regression gate manifest
  verified.
- `make -j2 test_wubu_hpq && ./test_wubu_hpq` — PASS 58/0.
- `make -j2 test_omni_bridge && ./test_omni_bridge` — PASS 30/0 with HPQ on.
- `make -j2 test_wubu_gpu_kernel_parity && ./test_wubu_gpu_kernel_parity` —
  PASS (CPU box: device-math hpq parity only; backend parity reported skipped).
