# WuBu signal, codec, quantum-inspired and register-stacking math inventory

Status: deep inventory of one slice; not a measured quality claim. Audit date: 2026-12-31.
Parent map: [`docs/MATH_GAP_MAP.md`](../MATH_GAP_MAP.md).

## Scope and method

Every file under `WuBuMath/src/quantum`, `WuBuMath/src/audio`, `WuBuMath/src/codec`,
`WuBuMath/tools`, `wubu-nesting-gift` and `wubu-register-stacking` was read at function/equation
granularity, then cross-checked against `WuBuPreTrain/src`, `include`, `scripts`, `Makefile` and the
CLI. Statuses use the same definitions as the parent map:

- **WIRED**: reached by the normal trainer/inference path or an explicit live CLI flag with forward and
  backward wiring.
- **PARTIAL**: a live subset exists, or the construct is reachable only in a side path (Omni bridge,
  merge, optimizer) rather than the main hidden-state transition.
- **PRESENT-UNWIRED**: source implementation exists in the six source repos but has no caller in the
  live trainer or inference path.
- **MISSING**: no equivalent implementation or live operation exists in this tree.

Table row counts: quantum 18, signal/audio 23, codec 3, tooling 4, nesting 14, register-stacking 13 (75 total). Status counts: WIRED 9, PARTIAL 13, PRESENT-UNWIRED 49, MISSING 1, contract proof 2, n/a 1.
Table row counts: quantum 18, signal/audio 23, codec 3, tooling 4, nesting 14, register-stacking 13 (75 total). Status counts: WIRED 13, PARTIAL 13, PRESENT-UNWIRED 45, MISSING 1, contract proof 2, n/a 1.

Quantum material is treated as plain real/complex linear algebra. No construct in `src/quantum` carries
a measured language-model prior; the entries below are queued because they reduce to cheap fixed
transforms or structural matrices, not because of "quantum" branding.

## A. Quantum/topological constructs as plain linear algebra

| Construct (function or equation) | Source file:line | WuBuPreTrain file:line | Status | Expected effect on BPC, speed, capacity, memory or modalities |
|---|---|---|---|---|
| Fibonacci fusion rule `tau x tau -> {1, tau}`, `1 x a = a` | `WuBuMath/src/quantum/wubu_anyon_fusion.c:3-9` | none | **PRESENT-UNWIRED** | Fixed binary branching; only a capacity-counting prior, no direct BPC. |
| Four Bell states in `C^4` | `WuBuMath/src/quantum/wubu_bell.c:5-14` | none | **PRESENT-UNWIRED** | Fixed orthonormal basis for paired 4-d channels; no measured prior. |
| Word of 2x2 complex gates applied to a `C^2` state | `WuBuMath/src/quantum/wubu_braid_apply.c:3-11` | none | **PRESENT-UNWIRED** | Block-diagonal 2x2 complex mixer; structured transform, speed only if fused. |
| CNOT (two-qubit swap) and CPhase | `WuBuMath/src/quantum/wubu_cnot.c:3-25` | none | **PRESENT-UNWIRED** | Permutation + relative phase on a 4-d block; candidate structured mixer. |
| 2x2 complex block GEMM (structured gate, half dense storage) | `WuBuMath/src/quantum/wubu_complex_matvec.c:3-11` | `include/wubu_complex_block.h`, `src/wubu_complex_block.c` | **WIRED (ALL-ON default)** | Wired as the ball-attention query projection residual behind `--complex-block` on CPU and CUDA; parity gate against the explicit real 4x4 control (Gate FP); [`docs/COMPLEX_BLOCK_GEMM.md`](../COMPLEX_BLOCK_GEMM.md). |
| `Tr(rho)` and purity `Tr(rho^2) = sum abs(rho_ij)^2` | `WuBuMath/src/quantum/wubu_density.c:3-18` | none | **PRESENT-UNWIRED** | O(n^2) representation-collapse monitor; optional regularizer, not a prior. |
| Fibonacci threshold check (`p < ~0.109`) | `WuBuMath/src/quantum/wubu_fib_error_correction.c:8-20` | none | **PRESENT-UNWIRED** | Heuristic threshold only; no model effect. |
| Golden-ratio F-matrix `[[1/phi, 1/sqrt(phi)], [1/sqrt(phi), -1/phi]]` | `WuBuMath/src/quantum/wubu_fib_fmove.c:4-17` | none | **PRESENT-UNWIRED** | Fixed 2x2 unitary mixer; same `phi` used by WuBu shell curvature, cheap fixed feature map. |
| Braid phases `exp(-4 pi i/5)`, `exp(3 pi i/5)`; quantum dimension `phi` | `WuBuMath/src/quantum/wubu_fibonacci_braid.c:8-21` | none | **PRESENT-UNWIRED** | Fixed phase rotations; learned RoPE already covers the rotation case. |
| Fusion path count `F_n` | `WuBuMath/src/quantum/wubu_fusion_tree.c:3-9` | none | **PRESENT-UNWIRED** | Capacity count for binary hierarchies; no runtime path. |
| Gate set `H, X, Z, S, T` | `WuBuMath/src/quantum/wubu_gate_set.c:11-15` | none | **PRESENT-UNWIRED** | Fixed 2x2 unitaries; `H` is the Walsh-Hadamard kernel. |
| Kauffman bracket `2^n` state sum | `WuBuMath/src/quantum/wubu_kauffman.c:17-48` | none | **PRESENT-UNWIRED** | Exponential; not a model candidate. |
| Jones polynomial evaluation | `WuBuMath/src/quantum/wubu_jones.c:5-20` | none | **PRESENT-UNWIRED** | Depends on the bracket; not a model candidate. |
| Kronecker product 2x2 complex -> 4x4 complex | `WuBuMath/src/quantum/wubu_kron.c:3-14` | none | **PRESENT-UNWIRED** | Factorized block construction; structured-matrix / speed candidate. |
| Meet-in-the-middle gate-word search | `WuBuMath/src/quantum/wubu_mitm_search.c:11-97` | none | **PRESENT-UNWIRED** | Capped 10k-word search; offline init/quantization candidate only. |
| Root-of-unity phase `exp(2 pi i k / N)` | `WuBuMath/src/quantum/wubu_phase.c:8-11` | none | **PRESENT-UNWIRED** | Same primitive as live RoPE tables; nothing new to wire. |
| Solovay-Kitaev BFS quaternion word approximation | `WuBuMath/src/quantum/wubu_solovay_kitaev.c:6-60` | none | **PRESENT-UNWIRED** | Approximates a target rotation by gate words; orthogonal-init candidate. |
| Frobenius leakage + threshold filter | `WuBuMath/src/quantum/wubu_topo_compile.c:3-8`, `WuBuMath/src/quantum/wubu_topo_leakage_filter.c:2-8` | none | **PRESENT-UNWIRED** | Diagnostic only. |

## B. Signal / audio transforms and layouts

| Construct (function or equation) | Source file:line | WuBuPreTrain file:line | Status | Expected effect |
|---|---|---|---|---|
| Radix-2 Cooley-Tukey FFT (`O(N log N)`) | `WuBuMath/src/audio/wubu_stft.c:20-49` | `src/wubu_omni.c:2379` (`wubu_zephyr_fft`) | **PARTIAL** | Live only in the Omni bridge; the G1 byte trainer never consumes audio. G6 front-end. |
| Periodic Hann window (COLA at hop `N/4`) | `WuBuMath/src/audio/wubu_stft.c:51-63` | `src/wubu_omni.c:2509` (`zephyr_hann`) | **PARTIAL** | Reconstruction-safe framing for audio-as-image. |
| Forward STFT (frames x bins complex) | `WuBuMath/src/audio/wubu_stft.c:78-102` | `src/wubu_omni.c:3032-3058` | **PARTIAL** | G6 audio tokenization. |
| Inverse STFT (weighted overlap-add, `wsum` divide) | `WuBuMath/src/audio/wubu_stft.c:106-136` | `src/wubu_omni.c:3441-3500` | **PARTIAL** | G6 audio generation. |
| 5-band perceptual split (300/4k/10k/16k Hz) | `WuBuMath/src/audio/wubu_bands.c:14-31` | `src/wubu_bands.c:11-33` (`wubu_band_split`) | **WIRED** | Per-domain audio token weighting; loudness-independent bands; live in the Zephyr audio bridge (`--audio-bands`, default ON, docs/AUDIO_BANDS_KODAK.md). |
| Per-band RMS energy | `WuBuMath/src/audio/wubu_bands.c:34-47` | `src/wubu_bands.c:35-63` (`wubu_band_energy`) | **WIRED** | Compact 5-d audio summary token; emitted as 5 auxiliary audio tokens by `wubu_omni_wav_to_tokens`. |
| Band-energy normalization (max -> 1) | `WuBuMath/src/audio/wubu_bands.c:50-54` | `src/wubu_bands.c:65-76` (`wubu_band_normalize`) | **WIRED** | Separates band texture from loudness for G6. |
| STFT -> RGB (log magnitude R, phase G) | `WuBuMath/src/audio/wubu_aud2img.c:17-56` | `src/wubu_omni.c:3223` (`wubu_zephyr_encode_rgb`) | **PARTIAL** | Audio-as-RGB tile; live layout differs (see `include/wubu_omni.h:259-334`). |
| RGB -> waveform (inverse DFT, overlap-add) | `WuBuMath/src/audio/wubu_aud2img.c:59-82` | `src/wubu_omni.c:3483-3530` | **PARTIAL** | G6 audio decode. |
| Waveform correlation / SNR gate | `WuBuMath/src/audio/wubu_aud2img.c:85-108` | `src/wubu_omni.c:3582` (`wubu_zephyr_snr_db`) | **PARTIAL** | Audio round-trip gate. |
| Kodak layout (log1p mag R, exact phase G, `mag/(1+mag)` B, sqrt compression, `mag_scale`) | `WuBuMath/src/audio/wubu_kodak.c:33-65` | `src/wubu_kodak.c:92-120` (`wubu_kodak_pack`) | **WIRED** | Phase-exact audio tile; live via `--kodak-layout` (default ON), measured 41.5-44.1 dB vs 43.5-47.7 dB bitstream, corr >= 0.9998 (docs/AUDIO_BANDS_KODAK.md). |
| Kodak unpack (inverse log1p, phase) | `WuBuMath/src/audio/wubu_kodak.c:68-83` | `src/wubu_kodak.c:122-140` (`wubu_kodak_unpack`) | **WIRED** | G6 audio decode. |
| Hz -> Bark (Zwicker) | `WuBuMath/src/audio/wubu_psychoacoustic.c:22-24` | none | **PRESENT-UNWIRED** | Perceptual frequency axis. |
| Masking threshold (spread +25 / -10 dB per Bark) | `WuBuMath/src/audio/wubu_psychoacoustic.c:46-77` | none | **PRESENT-UNWIRED** | Perceptual loss weighting for G6 audio. |
| Per-band Signal-to-Mask ratio | `WuBuMath/src/audio/wubu_psychoacoustic.c:80-102` | none | **PRESENT-UNWIRED** | Per-band fidelity budget. |
| Hyperbolic residual VQ (`L` staged geodesic k-means, acosh distance, ball projection) | `WuBuMath/src/audio/wubu_hpq.c:19-127` | `src/wubu_omni.c:9281` (`omni_tile_hpq_emit`), `src/wubu_hpq.c:59` (`wubu_hpq_build`) | **WIRED** | G6 shared-manifold latent codec on the live Omni tile/audio path (`--hpq-stages/--hpq-codewords`, CABAC stream, gate GL, docs/HPQ_LATENT_CODEC.md). |
| Hyperbolic 1D temporal convolution (tangent log at gyromidpoint, kernel mix, exp approx) | `WuBuMath/src/audio/wubu_tconv.c:19-105` | none | **PRESENT-UNWIRED** | Local-geometry temporal encoder for frame sequences. |
| Delta + zigzag + varint pipeline | `WuBuMath/src/audio/wubu_delta.c:17-89` | `src/wubu_omni_systems.c:3411` (zigzag scan only) | **PARTIAL** | Lossless index stream coding. |
| Exponential-Golomb bitstream | `WuBuMath/src/audio/wubu_expgolomb.c:25-61` | none | **PRESENT-UNWIRED** | Residual entropy coding. |
| Infrared strip payload + CRC32 | `WuBuMath/src/audio/wubu_infrared.c:16-52` | none | **PRESENT-UNWIRED** | Hidden audio/phase payload in canvas rows. |
| WUBV video container (delta, varint, CRC32) | `WuBuMath/src/audio/wubuv.c:55-244` | none | **PRESENT-UNWIRED** | Self-describing video container. |
| JPEG-LS median predictor (LOCO-I) | `WuBuMath/src/audio/wubuv2.c:85-115` | none | **PRESENT-UNWIRED** | Spatial predictor; measured residual entropy 22.7k -> 11.3k B/frame. |
| Subbotin range coder + adaptive binary model | `WuBuMath/src/audio/wubuv2.c:25-83` | none | **PRESENT-UNWIRED** | Within ~2% of arithmetic coding; entropy backend. |

## C. Codec / quantization

| Construct (function or equation) | Source file:line | WuBuPreTrain file:line | Status | Expected effect |
|---|---|---|---|---|
| Hyperbolic VQ codebook + CABAC unary index stream | `WuBuMath/src/codec/wubu_manifold_codec.c:8-72` | none | **PRESENT-UNWIRED** | Discrete ball-latent tokens; G6 shared vocabulary. |
| Manifold codec with 16-bit fixed-point residuals | `WuBuMath/src/codec/wubu_manifold_codec_v2.c:10-87` | none | **PRESENT-UNWIRED** | Refined ball-latent reconstruction. |
| Rate-distortion quantizer `argmin_k eta*d^2 + lambda*R_k` | `WuBuMath/src/codec/wubu_rd_quant.c:4-14` | none | **PRESENT-UNWIRED** | Per-tensor adaptive quant level; memory/quality trade. |

## D. Data / tooling

| Function | Source | WuBuPreTrain | Status | Expected effect |
|---|---|---|---|---|
| Procedural video generator, 5 motion classes | `WuBuMath/tools/gen_train_ppm.c:22-95` | none | **PRESENT-UNWIRED** | G6 video training data (deterministic, no download). |
| Procedural video generator, 50 classes | `WuBuMath/tools/gen_train_massive.c:25-155` | none | **PRESENT-UNWIRED** | Larger G6 video variety. |
| Grayscale procedural video generator | `WuBuMath/tools/gen_train_ppm_gray.c:12-82` | none | **PRESENT-UNWIRED** | Compact G6 video control. |
| A/B shell, status generator, Lean verify script | `WuBuMath/tools/run_ab.sh`, `gen_status.py`, `lean_verify.sh` | n/a | n/a | Repository tooling, not model math. |

## E. Nesting gift: shell transitions, nested recurrence, hyperbolic GQA, Hadamard rotation

| Construct (function or equation) | Source file:line | WuBuPreTrain file:line | Status | Expected effect |
|---|---|---|---|---|
| Hamilton quaternion multiply / normalize / SO(4) rotate | `wubu-nesting-gift/c11/src/wubu_nest.c:9-38` | none (merge uses Givens-only at `src/wubu_nest_merge.c:91-115`) | **PRESENT-UNWIRED** | Learned shell rotation that preserves norm; G2 merge / G1 transport. |
| Learned rotation axis + angle -> quaternion | `wubu-nesting-gift/c11/src/wubu_nest.c:40-52` | none | **PRESENT-UNWIRED** | Differentiable rotation parameterization. |
| `nest_transition`: rotate, then bounded `tanh(W v + b)` | `wubu-nesting-gift/c11/src/wubu_nest.c:54-75` | `src/wubu_nest_merge.c:91-115` (Givens rotation only, no rescale/affine) | **PARTIAL** | Cross-shell map; G2. |
| `nest_relative` (value minus boundary) | `wubu-nesting-gift/c11/src/wubu_nest.c:77-81` | none | **PRESENT-UNWIRED** | Boundary-relative coordinates. |
| `nest_descriptor_flow`: rotate descriptor, map, append `sigma` | `wubu-nesting-gift/c11/src/wubu_nest.c:83-104` | none | **PRESENT-UNWIRED** | Spread-context descriptor conditioning. |
| `K` nested Poincare balls (one per radius `R_k`) with per-head recurrence and softmax gating | `wubu-nesting-gift/c11/src/wubu_nested_ssm.c:46-380` | `include/wubu_ball_ssm.h:101-105` (`WuBuBallSsmNested`; `wubu_ball_ssm_nested_forward` at `src/wubu_ball_ssm.c:1829`; live call at `src/wubu_model.c:8026`; CLI `--nested-balls` at `src/wubu_main.c:7611`) | **WIRED** | Capacity scaling: `K` curvatures at matched width. |
| Nested SSM analytic backward (exp/log map, Mobius scalar mul) | `wubu-nesting-gift/c11/src/wubu_nested_ssm_backward.c:216-1754` | `src/wubu_ball_ssm.c:1983` (`wubu_ball_ssm_nested_backward_full`; live call at `src/wubu_model.c:9701`; primitives at `src/wubu_space.c:1101` (`wubu_mobius_add_bwd`)) | **WIRED** | Required for training `K > 1`. |
| Poincare GQA: `score = -d_R(q,k)/tau`, tangent-space mix, `exp(sum w log v)` | `wubu-nesting-gift/c11/src/wubu_poincare_gqa_backward.c:196-366` | `src/wubu_ball_attn.c:1854` (`wubu_ball_attn_forward`; live call at `src/wubu_model.c:7971`) | **PARTIAL** | Curvature-aware attention; G1/G6. |
| Poincare GQA analytic backward (Mobius add gradient, exp/log backward) | `wubu-nesting-gift/c11/src/wubu_poincare_gqa_backward.c:26-620` | `src/wubu_ball_attn.c:1972` (`wubu_ball_attn_backward`) | **PARTIAL** | Training path for intrinsic attention. |
| Append-only hyperbolic KV cache | `wubu-nesting-gift/c11/src/wubu_poincare_gqa_backward.c:923-967` | `src/wubu_ball_attn.c:3180` (`wubu_ball_attn_step`; serialize via `wubu_ball_attn_cache_serialize` at `src/wubu_ball_attn.c:4170`) | **PARTIAL** | Long-context ball attention memory. |
| Normalized Walsh-Hadamard `H v` and weight-fused `H_P` (`wubu_rotate_fuse_right`, `wubu_rotate_input`) | `wubu-nesting-gift/c11/src/wubu_rotate.c:10-62` | none (`flex_hadamard_fma` at `src/wubu_flex_train.c:709` is an elementwise product, not a Walsh-Hadamard transform) | **PRESENT-UNWIRED** | O(n log n) outlier suppression before quantization; folds into adjacent weights; kernel speed + low-precision stability. |
| Rescaled isometry `sqrt(c2) d_c2(R T x, R T y) = sqrt(c1) d_c1(x, y)` and conformal-factor invariance | `wubu-nesting-gift/lean/WuBuNestingGift.lean:202-241` | none | contract proof | Guarantees shell transport preserves geometry; test contract for wiring. |
| n-D Mobius ball closure and group identities | `wubu-nesting-gift/lean/BallClosureND.lean:69-119` | `src/wubu_model.c:2012` (`fast_mobius_add`; live call at `src/wubu_model.c:15231`) | contract proof | Proves ball safety for any dimension. |
| Golden nesting chain `c_i = phi^(i-2)`, `s_i = phi^(-(i-2)/2)`, `c_i s_i^2 = 1` | `wubu-nesting-gift/lean/WuBuNestingGift.lean:40-86` | none | **PRESENT-UNWIRED** | Default curvature schedule when wiring `K` shells. |

## F. Register stacking and packed-lane arithmetic

| Construct (function or equation) | Source file:line | WuBuPreTrain file:line | Status | Expected effect |
|---|---|---|---|---|
| f16 -> f32 integer bit path (subnormal via `clz`) | `wubu-register-stacking/src/wubu_f16_bits.h:30-45` | `src/wubu_register.c:195-212` | **WIRED** | Exact low-precision decode; memory/speed. |
| f32 -> f16 round-to-nearest-even | `wubu-register-stacking/src/wubu_f16_bits.h:81-118` | `src/wubu_register.c:214-253` | **WIRED** | Correctness contract for any f16 storage. |
| Branchless f32 -> f16 (arithmetic ties-to-even) | `wubu-register-stacking/src/wubu_f16_bits.h:133-143` | none (live encoder is branchy) | **PRESENT-UNWIRED** | Measured 3.33x on in-range weights; conversion hot-path speed. |
| f16 <-> f64 / f128 ladder | `wubu-register-stacking/src/wubu_f16_bits.h:146-200` | none | **PRESENT-UNWIRED** | Wide accumulation without softfloat. |
| Explicit byte-order f16 helpers | `wubu-register-stacking/src/wubu_f16_bits.h:58-62` | none | **PRESENT-UNWIRED** | Portability for on-disk checkpoint scales. |
| 4-lane f16 in `uint64_t` (`pack4`, `dot_f16`) | `wubu-register-stacking/README.md:360-385` | `src/wubu_register.c:282-350` | **WIRED** | Halves memory traffic in decode. |
| 8-lane int8 / asymmetric uint8 packing | `wubu-register-stacking/README.md:360-385` | `src/wubu_register.c:353-414` (`wubu_reg_pack8_i8`) | **WIRED** | 4x lanes/word; SIMD decode. |
| F16C 8-lane widen/pack array helper | `wubu-register-stacking/README.md:360-400` | `src/wubu_register.c:255-258` (scalar `_cvtsh_ss` only) | **PARTIAL** | 8-wide conversion speed. |
| 16-cell slot census and stacking byte cost | `wubu-register-stacking/tools/register_stack_census.c` | `src/wubu_register.c:1442` (defined, no caller in `src/`) | **PRESENT-UNWIRED** | Exact memory budget per stack. |
| Tiled register-aware f16 GEMM | `wubu-register-stacking/README.md:206-227` | `src/wubu_tiling.c:1812-1822` | **WIRED** | Packed dot tiles; speed. |
| Q4_0 / ternary / int8 SIMD matvec | `wubu-register-stacking/README.md:132-165` | `include/wubu_register.h:81-106` | **WIRED** | Packed low-bit kernels. |
| Packed group must divide row length (exact tail path) | `wubu-register-stacking/MEASURED_IN_ENGINE.md` | none | **MISSING** | A 256-wide group on a 1152-wide row left 144 values truncating (374x measured error); correctness gate needed. |
| CPU/GPU lane cycle census (HFMA2 / DP4A / WMMA) | `wubu-register-stacking/tools/f16_lane_bench.cu`, `f16_regpack_bench.cu` | none | **PRESENT-UNWIRED** | Measurement only: int8 `DP4A` 2.26x at register, 3.3x bandwidth. |

## G. What actually serves G6 and kernel speed (ranked, pre-measurement)

1. **Nested multi-ball SSM (`K` radii, gated) + its backward** — wired behind `--nested-balls K`
   on CPU and CUDA, but the tiny matched-token A/B is negative (+0.00007 BPC, latency regression),
   so it remains default `K=1`; further work must beat the `K=1` control.
2. **Walsh-Hadamard outlier rotation** — existing owner code (`wubu_rotate.c`), O(n log n), folds into
   adjacent weight matrices, and directly targets kernel speed and quantized stability.
3. **F16 register pack + branchless conversion + group-fit contract** — mostly present; the missing
   pieces (fast encoder, 8-lane helper, row/group exact tail) are small and address the measured
   374x tail error and decode bandwidth.
4. **Hyperbolic residual VQ / manifold codec + CABAC** — existing owner code; turns audio/image/video
   patches into discrete points in the same ball (G6), with rate control.
5. **Perceptual audio front-end (5 bands, Bark masking, SMR, Kodak layout)** — existing owner code;
   audio sideband quality for G6.
6. **Intrinsic Poincare GQA with analytic backward and hyperbolic KV cache** — partial live analogue
   exists; that makes wiring the full version cheaper.
7. **Quantum/F-matrix fixed mixers and complex 2x2 block kernels** — cheap only when fused; lowest
   priority until the above are measured.

## Literature anchors for concrete tricks

Cited only where a specific source trick maps to a row above; no claim relies on a paper's result:

- **Hadamard outlier rotation / weight folding** — QuaRot, [arXiv:2404.00456](https://arxiv.org/html/2404.00456)
  and SpinQuant, [arXiv:2405.16406](https://arxiv.org/html/2405.16406): compute-invariant
  randomized Hadamard rotations fused into weights remove activation outliers for low-bit
  quantization, with an online fast-Hadamard transform costing ~8% latency. Maps to
  `wubu_rotate.c` (section E).
- **Residual vector quantization** — SoundStream, [arXiv:2107.03312](https://arxiv.org/pdf/2107.03312):
  staged quantizers encode each stage's residual to trade codebook size against bitrate. Maps to
  `wubu_hpq.c` (section B) and `wubu_manifold_codec*.c` (section C).
- **Psychoacoustic masking** — [MDPI Appl. Sci. 9(14):2854](https://mdpi.com/2076-3417/9/14/2854):
  Bark-scale spreading (fixed lower/upper slopes) and SMR ~29 dB drive bit allocation and perceptual
  weighting. Maps to `wubu_psychoacoustic.c` (section B).
- **Multi-curvature hyperbolic experts** — HELM / HELM-MiCE, [arXiv:2505.24722](https://arxiv.org/pdf/2505.24722):
  distinct learned curvatures per expert for hierarchical token geometry. Maps to the nested
  multi-ball recurrence (section E).

## Non-claims

No BPC, speed or capacity delta is claimed here. Every claim in the ranking is an engineering prior and
is queued as a measurement card in [`research/math_cards_signal.json`](../../research/math_cards_signal.json);
none is adopted until its stated matched-token GPU A/B clears the stated threshold.
