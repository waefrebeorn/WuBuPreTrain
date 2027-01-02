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
- Live Omni latent path (`src/wubu_omni.c`): `WuBuOmniBridgeCfg` gains
  `hpq_stages`, `hpq_codewords`, `hpq_iters`, `hpq_curvature`, `hpq_cap_frac`.
  `wubu_omni_tile_to_tokens` branches to `omni_tile_hpq_emit` when
  `hpq_stages > 0` (the legacy mean-RGB `quant_levels` path is
  `--hpq-stages 0`). Audio goes through the same path via the WuBuZephyr
  STFT-to-RGB tile (`wubu_omni_wav_to_tokens`).
  - `wubu_omni_tile_hpq_encode` emits tokens + the CABAC stream;
    `wubu_omni_tile_hpq_decode` reconstructs the RGB tile.
  - `WuBuOmniBridgeReport` now carries `hpq_distortion`, `hpq_geodesic`,
    `hpq_bits_per_vector`, `hpq_stream_bytes`, `hpq_stages`, `hpq_codewords`.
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
  `tests/test_wubu_gpu_kernel_parity.c` checks the device math against the
  CPU reference (`hpq_decode`, `hpq_kmath_decode`, max_abs 0, SNR inf on the
  CPU box; no GPU device here).

## Measured (CPU, gate GL; no training)

Command: `make -j2 test_wubu_hpq && ./test_wubu_hpq` (47 checks, 0 failures).

| Measurement | Value |
|---|---|
| HPQ core stream (128 random 3-D points, L=2 K=8) | 19.375 bits/vector (incl. 192 B codebook + 28 B header) vs fp32 96 bits |
| HPQ distortion | MSE 0.021098, mean geodesic 9.79 |
| Monotone refinement (L=1,2,3) | MSE 0.0577 > 0.0196 > 0.0105 |
| Per-tile 64x64 PPM frame (16 patch latents, L=4 K=16) | distortion 1.6e-7 (0.0000 MSE) vs mean-RGB `quant_levels` 0.002989 |
| Per-tile CABAC round-trip PSNR | 22.01 dB (patch-mean reconstruction) |
| Per-tile stream bytes/vector | 410 bits (codebook-dominated: 768 B codebook for 16 vectors) |
| Audio 1 s chirp WAV -> WuBuZephyr tile | zephyr SNR 45.99 dB, HPQ tile PSNR 17.33 dB, 30.03 bits/vector over 256 vectors |
| Corpus codec (32 procedural `gen_train_ppm`-style frames -> 512 patch latents, codebook trained on 256, held-out stream 256) | 41.0 bits/vector vs fp32 96 (2.34x lower); MSE 0.001869 vs legacy `quant_levels` 0.003002 |
| G6 latent luminance recognition accuracy (held-out, fp32 control = 1.0000) | 1.0000 (drop 0.0 pp <= 0.5 pp) |

Win-threshold check (corpus codec, shared codebook): >=2x lower latent bytes
(41.0 vs 96 bits/vector), reconstruction distortion no worse than the
`quant_levels` control (0.00187 <= 0.00300), recognition accuracy drop 0.0 pp.
Per-tile self-contained coding is **not** a win: the codebook is re-sent with
every tile (410 bits/vector at 16 patches); amortizing one codebook across a
tile corpus (or larger tiles) is required. Reported as measured.

Caveats:

- No real held-out audio corpus is tracked in this tree (`data/` holds only
  `atlas.json`); the audio fixture is a deterministic multi-tone chirp WAV.
  The PPM frames follow the `WuBuMath/tools/gen_train_ppm.c` procedural
  generator (5 motion classes). The gate keeps the numeric thresholds strict.
- No GPU is available in this worktree (no nvcc, no device), so the CUDA
  kernels are compiled-off here; the shared device math is host-parity tested.
  The matched-token GPU A/B is queued in `docs/NOW.md` under `## needs-gpu`.

## Verification

- `make -j2 wubu-fast` — links with the new files.
- `./scripts/check_all_headers.sh` — 137 headers (incl. `wubu_cabac.h`,
  `wubu_hpq.h`) compile standalone and together; regression gate manifest
  (GL, and the previously missing GK entry) verified.
- `make -j2 test_wubu_hpq && ./test_wubu_hpq` — PASS 47/0.
- `make -j2 test_omni_bridge && ./test_omni_bridge` — PASS 30/0 with HPQ on.
- `make -j2 test_wubu_gpu_kernel_parity && ./test_wubu_gpu_kernel_parity` —
  PASS 102 cases incl. the two HPQ parity cases (max_abs 0).
