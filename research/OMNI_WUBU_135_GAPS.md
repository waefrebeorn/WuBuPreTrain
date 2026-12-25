# Omni ~ WuBu ~ -- 135 Multimodal Gaps Master Catalog

> **Verification**: **135 / 135** concrete, non-redundant, WuBu-grounded multimodal gaps (`OMNI-001`..`OMNI-135`, `0` duplicates, `0` version-coded strings).
> **Machine-Readable Catalog**: [`research/OMNI_WUBU_135_GAPS.jsonl`](OMNI_WUBU_135_GAPS.jsonl)
> **Unified Audio-as-Image Bridge**: Integrates WaefreBeorn's pure-C11 **WuBuZephyr** codec (`/workspace/WuBuZephyr/c11/`) so a single Vision Poincaré Ball natively trains on and generates **both natural RGB images and 22.7–23.1 dB SNR phase-preserving audio tiles** (`R` = 140 dB log magnitude, `G` = `sin(phase)`, `B` = `cos(phase)`, 9 mel-warped frequency basins, exact 1-STFT-frame-per-column time mapping, self-describing 16px `ZS` header strip, Atmos 7.1+object grids, and GAAD golden-subdivision `phi`-spiral posters).

## Summary Statistics

- **Total Gaps**: **135** (9 domains × 15 gaps)
- **By Impact**: high = **87**, med = **45**, low = **3**
- **By Risk**: low = **97**, med = **32**, high = **6**
- **By Status**: queued = **135**

## Breakdown by Domain

| Domain | Focus | Total | High Impact | Med Impact | Low Impact | Low Risk | Med Risk | High Risk |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `01_unified_omni_tokenization_io` | Unified Omni Tokenization & I/O | 15 | 11 | 4 | 0 | 7 | 7 | 1 |
| `02_vision_image_understanding_gen` | Vision & Image Understanding / Generation | 15 | 10 | 5 | 0 | 10 | 4 | 1 |
| `03_audio_speech_music_duplex` | Audio, Speech, Music & Duplex (WuBuZephyr Bridge) | 15 | 10 | 5 | 0 | 10 | 3 | 2 |
| `04_video_spatiotemporal_world` | Video, Spatiotemporal & 3D World Modeling | 15 | 9 | 5 | 1 | 8 | 6 | 1 |
| `05_hyperbolic_cross_modal_nesting` | Hyperbolic Cross-Modal Poincaré Nesting | 15 | 9 | 6 | 0 | 9 | 5 | 1 |
| `06_omni_training_stability_balance` | Omni Training Stability & Modality Balancing | 15 | 9 | 5 | 1 | 12 | 3 | 0 |
| `07_omni_streaming_parquet_data` | Zero-Download Omni Streaming Parquet Data | 15 | 9 | 6 | 0 | 15 | 0 | 0 |
| `08_cpu_c11_omni_kernels_checkpoints` | Pure-C11 CPU/SIMD Kernels & Hot-Swap Checkpoints | 15 | 10 | 5 | 0 | 12 | 3 | 0 |
| `09_omni_evals_embodied_actions_safety` | Omni Evals, Embodied Actions & Multimodal Safety | 15 | 10 | 4 | 1 | 14 | 1 | 0 |

## Architectural Blueprint: Omni ~ WuBu ~ on Nested Poincaré Balls

Omni ~ WuBu ~ extends the existing pure-C11 4-scale Plato's Key stack (`WuBuRegister` -> `WuBuTiling` -> `WuBuSpace` -> `WuBuHive`, `WUBUWUBU` self-describing checkpoints, Byte-to-Patch nesting, Atomic Poincaré Ball Attention, and Gated DeltaNet-2) into an **any-to-any multimodal foundation model**:

```text
                      ┌───────────────────────────────────────────────┐
                      │        Shared Omni Parent Poincaré Ball       │
                      │  B_{c_omni}^D : Recursive Loops + DeltaNet-2  │
                      │  + Atomic Ball Attention (3D Geodesic TMRoPE) │
                      │  + Einstein-Midpoint Cross-Modal Fusion       │
                      └───────▲──────────────▲──────────────▲─────────┘
                              │ T_{c_m->c}   │ T_{c_m->c}   │ T_{c_m->c}
           ┌──────────────────┴──┐   ┌───────┴─────────┐   ┌┴──────────────────┐
           │  Text / Byte Ball   │   │  Unified 2D     │   │  Video / 3D /     │
           │  B_{c_txt}          │   │  Vision+Zephyr  │   │  Action Balls     │
           │  0..255 raw bytes   │   │  Ball B_{c_vis} │   │  B_{c_vid},B_{act}│
           │  + 256..319 Omni    │   │                 │   │                   │
           │    control tokens   │   │ • RGB/RGBA Imgs │   │ • 3D Tubelets     │
           │  + Byte-to-Patch    │   │ • WuBuZephyr    │   │ • Keyframe Deltas │
           │    nesting          │   │   Audio Tiles   │   │ • SE(3)/GUI Click │
           └─────────────────────┘   │   (R=mag,G=sin, │   │ • VLA Motor Chunk │
                                     │    B=cos, GAAD) │   └───────────────────┘
                                     └────────▲────────┘
                                              │ (Optional <50ms duplex fallback:
                                              │  Mimi-style causal 1D-Conv + RVQ)
```

### Key Design Pillars (Grounded in 2025–2026 Omni Research & WuBuZephyr)
1. **WuBuZephyr Unified Audio-as-Image Bridge**: Audio (speech, music, soundscapes, Dolby Atmos 7.1+objects) is encoded in pure C11 via `WuBuZephyr` into lossless RGB/RGBA spectrogram tiles (`R` = 140 dB log magnitude, `G` = `sin(phase)`, `B` = `cos(phase)`, 9 mel-warped basins, exact 1-STFT-frame-per-column mapping, 16px `ZS` header strip, GAAD `phi`-spiral posters). One Vision Poincaré Ball therefore trains on **both images and audio**, with circular unit-circle phase loss on `G/B`, column-causal attention for streaming audio, and an optional Mimi-style RVQ fallback only where sub-50ms duplex latency demands it.
2. **Active-Operating-Point Hyperbolic Hierarchy**: Guided by 2026 hyperbolic VLM operating-point audits (`arXiv:2607.05268`, `arXiv:2610.32146`), Omni WuBu enforces dimensionless operating points `sqrt(c_m) * rho > 2K` and separates angular semantic alignment from radial generality ordering so hyperbolic nesting genuinely does geometric work.
3. **Transfusion Hybrid AR + Rectified-Flow Generation**: Discrete text/FSQ/action tokens run causal cross-entropy while continuous RGB images and WuBuZephyr audio tiles support rectified-flow velocity matching with span-aware attention masks (bidirectional for images, column-causal for Zephyr audio, frame-causal for video).
4. **Zero-Download Streaming & Hot-Swap `.wubu` Modality Balls**: Multimodal Hugging Face Parquet streams (OmniCorpus-CC, FineVision, NEXUS 10 ms slices) flow through bounded-RAM C11 ring buffers into modality-namespaced `WUBUWUBU` checkpoints (`mod.text.*`, `mod.vision_zephyr.*`, `mod.video.*`, `mod.action.*`) so any modality ball can be grafted or upgraded without breaking pretrained weights.

---

## All 135 Omni ~ WuBu ~ Gaps by Domain

### `01_unified_omni_tokenization_io` — Unified Omni Tokenization & I/O (15 gaps)

#### `OMNI-001` — Modality framing control tokens beyond 256 raw bytes
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WUBU_MODEL_VOCAB is hardcoded to 256u in include/wubu_model.h with only doc_reset_byte in 1..255, leaving zero reserved out-of-band delimiters for <img_start>, <zephyr_aud_start>, <vid_start>, <act_start>, or <end_mod>.
- **Omni WuBu Solution**: Extend WuBuConfig.vocab_size with a clean reserved Omni control band (256..319) for modality-start/end, Zephyr-tile-start/end, frame-tick, speaker-turn, and stream-sync tokens while keeping 0..255 lossless UTF-8/raw-byte compatible.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`, `src/wubu_main.c`

#### `OMNI-002` — Unified typed token-stream envelope (WuBuOmniToken)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Forward and training loops in src/wubu_model.c accept only uint8_t byte arrays (tokens[T]), so continuous visual patches, WuBuZephyr audio-image tiles, and scalar action vectors cannot enter the backbone.
- **Omni WuBu Solution**: Introduce a compact WuBuOmniToken union carrying modality_id (text, image, zephyr_audio, raw_audio, video, action), discrete_id (uint32_t), continuous_ptr/dim, and (t, y, x) coordinate tuple so every layer consumes a single unified sequence representation.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_omni.c`, `src/wubu_model.c`

#### `OMNI-003` — Finite Scalar Quantization (FSQ) discrete codec for images and Zephyr audio tiles
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no discrete latent quantizer for images or WuBuZephyr audio-image tiles, making Chameleon/EMU3-style unified next-token generation over visual or acoustic tiles impossible.
- **Omni WuBu Solution**: Implement pure-C11 FSQ (bounded tanh/round levels per latent channel with straight-through estimator) in src/wubu_codec.c to map continuous visual and WuBuZephyr tile patches into codebook-collapse-free discrete tokens.
- **Target Files**: `include/wubu_codec.h`, `src/wubu_codec.c`

#### `OMNI-004` — Binary Spherical Quantization (BSQ) for compact visual & Zephyr-phase tokens
- **Modality**: `vision+audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: No unit-hypersphere binary quantizer exists to compress high-dimensional image or WuBuZephyr (sin phi, cos phi) patch latents into compact bit-packed vocabulary indices without VQEMA codebook collapse.
- **Omni WuBu Solution**: Add L2-normalized Binary Spherical Quantization with entropy regularization and bit-packed index lookup, naturally matching both WuBu's Poincare angular direction and WuBuZephyr's unit-circle phasor channels.
- **Target Files**: `include/wubu_codec.h`, `src/wubu_codec.c`

#### `OMNI-005` — Multi-stage Residual Vector Quantization (RVQ) for fallback raw-audio & multi-scale vision
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu lacks hierarchical coarse-to-fine residual quantization needed for optional sub-50ms raw-audio duplex fallback (Mimi/EnCodec style) and multi-scale visual refinement.
- **Omni WuBu Solution**: Build a pure-C11 N-level RVQ module with dead-code reset, EMA codebook tracking, and commitment loss, where coarse RVQ levels map to inner high-curvature Poincare shells and fine levels map to outer shells.
- **Target Files**: `include/wubu_codec.h`, `src/wubu_codec.c`, `include/wubu_space.h`

#### `OMNI-006` — Modality-routed input projection & output head dispatch (sharing Vision+Zephyr stem)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuModel has a single off_emb lookup table [V, D] and single off_lm_w [V, D] readout, forcing all modalities through one byte-only embedding and softmax head.
- **Omni WuBu Solution**: Add a modular WuBuModalityRouter in WuBuModel that routes raw text bytes to off_emb, routes BOTH RGB images and WuBuZephyr RGB/RGBA audio tiles through the shared Vision Poincare Ball stem (with a lightweight modality-tag bias), and dispatches per-modality readout heads cleanly.
- **Target Files**: `include/wubu_model.h`, `include/wubu_omni.h`, `src/wubu_model.c`

#### `OMNI-007` — NaViT-style sequence packing with per-item attention masks
- **Modality**: `vision+video+audio` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuBallAttnCfg assumes a single contiguous 1D causal window W per batch slot without block-diagonal sub-sequence boundaries for packed variable-resolution images, WuBuZephyr resolution-ladder tiles, or video clips.
- **Omni WuBu Solution**: Add sequence_id / item_id tags to WuBuOmniToken so NaViT-style packed multi-resolution images, mixed-size WuBuZephyr tiles (256..1024), and text docs share one fixed ctx_len buffer with zero cross-document attention leakage.
- **Target Files**: `include/wubu_ball_attn.h`, `src/wubu_ball_attn.c`, `include/wubu_omni.h`

#### `OMNI-008` — Gemma-style Per-Layer Embeddings (PLE) for modality adapters
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Input embeddings enter only at layer 0 (plus optional loop x_0 injection), forcing shallow layers to carry all fine-grained visual, Zephyr-acoustic, and byte details across deep Poincare stacks.
- **Omni WuBu Solution**: Implement lightweight Per-Layer Embeddings (PLE) inspired by Gemma 3n/4: small low-rank modality-conditioned vectors gated into each layer's tangent space before Poincare lift, keeping active FLOPs low.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-009` — Decoupled understanding vs generation tokenization (Janus-Pro/UniTok)
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: No architectural separation exists between semantic visual/Zephyr-audio encoders for understanding and reconstructive discrete/continuous decoders for generation, a known bottleneck in unified models.
- **Omni WuBu Solution**: Support dual-pathway encoders (semantic contrastive projector + reconstructive FSQ/flow projector preserving exact Zephyr R/G/B magnitude+phase) feeding the same nested Poincare backbone, toggled cleanly by task mode.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_omni.c`, `include/wubu_vision.h`

#### `OMNI-010` — Binary length-prefixed Omni framing protocol for --stream-stdin
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: The --stream-stdin ring buffer in src/wubu_main.c reads an unstructured raw byte stream, making it impossible to distinguish UTF-8 text from embedded PNG/JPEG images, WuBuZephyr audio PNG tiles, or PCM/video payloads.
- **Omni WuBu Solution**: Define a zero-copy binary chunk header (magic, modality_type, flags, timestamp_ms, payload_len, meta_w/h/sr) for --stream-stdin with automatic raw-byte fallback.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_main.c`, `scripts/stream_omni_parquet.py`

#### `OMNI-011` — Modality-aware dynamic entropy patching beyond 1D text bytes
- **Modality**: `text+omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Byte-to-Patch nesting (cfg.patch_size, cfg.patch_entropy_thresh) in src/wubu_model.c assumes uniform 1D byte patches up to WUBU_MODEL_MAX_PATCH_SIZE=16 and cannot dynamically group heterogeneous media spans.
- **Omni WuBu Solution**: Generalize patch_enc/patch_dec to support modality-specific patch boundaries (entropy-driven byte patches for text, spatial 2D patches for images, and time-column/frequency-basin patches for WuBuZephyr tiles) before lifting into the outer Poincare ball.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-012` — Hybrid discrete-AR + continuous-latent span switching (Transfusion)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `high` | **Status**: `queued`
- **Gap in Current WuBu**: The model always runs causal cross-entropy over discrete logits at every position, preventing continuous flow-matching/diffusion denoising spans for images or WuBuZephyr RGB audio tiles inside the same interleaved sequence.
- **Omni WuBu Solution**: Add per-span attention mode flags (causal for discrete text/codec tokens, bidirectional within image spans, column-causal within WuBuZephyr audio-tile spans) and a continuous velocity-prediction head alongside the discrete LM head.
- **Target Files**: `include/wubu_ball_attn.h`, `src/wubu_ball_attn.c`, `src/wubu_model.c`

#### `OMNI-013` — Per-modality vocabulary offset map & masked softmax
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Computing a single dense softmax over a combined byte + visual-FSQ + audio-RVQ + action vocabulary wastes CPU cycles and leaks probability mass across invalid modalities.
- **Omni WuBu Solution**: Maintain per-modality vocabulary slices [offset, size) and compute block-masked softmax/cross-entropy only over the active modality slice plus shared control tokens.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_model.c`

#### `OMNI-014` — Raw binary file & WuBuZephyr 'ZS' tile header auto-recognition
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Raw binary media files (PNG, JPEG, WAV, FLAC, MP4, or WuBuZephyr PNG posters carrying the 16px 'ZS' header strip) fed to WuBu are treated as noisy high-entropy UTF-8 bytes without container parsing.
- **Omni WuBu Solution**: Add a pure-C11 magic-byte sniffer in src/wubu_omni.c that detects PNG/JPEG/WAV/MP4 headers and inspects decoded PNG top-strip 'ZS' magic to distinguish WuBuZephyr audio tiles from ordinary RGB images automatically.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_omni.c`

#### `OMNI-015` — MatFormer nested elastic width sub-models per modality
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuScalePreset defines fixed static widths (d=64/128/256) with no runtime sub-network slicing for fast edge audio/vision streaming vs deep reasoning.
- **Omni WuBu Solution**: Add MatFormer-style nested Matryoshka FFN/head prefix masks (inspired by Gemma 3n) so real-time Zephyr-audio/vision perception can run on a fast inner sub-model while complex reasoning activates full width.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

### `02_vision_image_understanding_gen` — Vision & Image Understanding / Generation (15 gaps)

#### `OMNI-016` — 2D Axial / Geodesic MRoPE for spatial images and Zephyr time-frequency tiles
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuState.pos is a single 1D scalar token index driving 1D Geodesic RoPE, destroying 2D row/column locality for natural images and time-column vs frequency-basin locality for WuBuZephyr audio tiles.
- **Omni WuBu Solution**: Split head rotation channels into (t, y, x) geodesic frequency bands (Qwen-style MRoPE on the tangent space before Poincare exp_0) so natural images map (y, x) to space while WuBuZephyr tiles map x to exact STFT time column and y to mel-warped frequency basin.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`, `src/wubu_ball_attn.c`

#### `OMNI-017` — Pure-C11 Native Dynamic Resolution (NaViT/AnyRes) patchifier aligned to 16px multiples
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no 2D image-to-patch extraction kernel, nor aspect-ratio-preserving tiling logic for documents, screenshots, or WuBuZephyr's 16px-aligned resolution ladder (256..2048).
- **Omni WuBu Solution**: Implement a pure-C11 RGB/RGBA patchifier in src/wubu_vision.c supporting native 16px-aligned resolution bucketing (matching WuBuZephyr's zy_res_ladder and 16px header strip height) plus optional AnyRes thumbnail + high-res crop tiles.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`

#### `OMNI-018` — Pure-C11 lightweight ViT / ConvNeXt-stem shared Vision+Zephyr encoder
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Without a dedicated spatial front-end, raw pixel patches projected linearly lack local edge/texture and spectral-harmonic inductive bias and require excessive sequence length.
- **Omni WuBu Solution**: Build a compact pure-C11 2D depthwise-separable Conv stem + 2x2 pixel-unshuffle spatial merger (Qwen2-VL/Gemma 4 style) shared across natural images and WuBuZephyr audio tiles before Poincare lifting.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`

#### `OMNI-019` — Active-operating-point hyperbolic visual-text entailment cones
- **Modality**: `vision+text` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no cross-modal contrastive or entailment objective; moreover, 2026 operating-point audits (arXiv:2607.05268) show naive MERU/HyCoCLIP cones collapse into a near-Euclidean shortcut whenever sqrt(c)*rho <= 2K.
- **Omni WuBu Solution**: Implement Poincare entailment cone loss (text concepts entail specific image regions and Zephyr acoustic events) paired with an explicit dimensionless operating-point monitor sqrt(c)*rho > 2K and radial-depth floor so hyperbolic hierarchy stays active.
- **Target Files**: `include/wubu_space.h`, `src/wubu_space.c`, `src/wubu_vision.c`

#### `OMNI-020` — Continuous Rectified-Flow (Flow Matching) generation head for RGB images & Zephyr tiles
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `high` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu can only sample discrete next bytes and cannot generate continuous high-fidelity RGB images or phase-accurate WuBuZephyr audio tiles via straight-line ODE flow matching.
- **Omni WuBu Solution**: Add a Transfusion-compatible Rectified-Flow velocity head (predicting v = x_1 - x_0 conditioned on timestep t via AdaLN-Zero) with Euler/Heun ODE sampling in pure C11 that synthesizes both natural RGB images and decodable WuBuZephyr audio tiles.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`, `src/wubu_model.c`

#### `OMNI-021` — Pure-C11 2D pixel-space patch decoder & PNG emitter reusing WuBuZephyr's PNG codec
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Even after generating visual FSQ tokens or flow-matched patch latents, WuBu has no pure-C11 image reconstruction or PNG writer path to emit viewable RGB bitmaps or decodable Zephyr posters.
- **Omni WuBu Solution**: Implement a pure-C11 transposed-conv / pixel-shuffle patch decoder wired directly into WuBuZephyr's zero-dependency PNG RGB8 reader/writer (zephyr_png.c) so Omni WuBu reads and writes lossless PNGs natively.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`, `src/wubu_codec.c`

#### `OMNI-022` — Bidirectional intra-image attention mask inside causal backbone
- **Modality**: `vision` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: src/wubu_ball_attn.c enforces strictly causal attention (j <= i) everywhere, forcing top-left image patches to never see bottom-right context during visual encoding or flow denoising.
- **Omni WuBu Solution**: Allow bidirectional attention within contiguous <img_start>..<img_end> spans while keeping strictly causal attention across preceding text, audio, and prior turns.
- **Target Files**: `include/wubu_ball_attn.h`, `src/wubu_ball_attn.c`

#### `OMNI-023` — 2D spatial-to-1D Z-order (Morton) & GAAD phi-spiral patch serialization
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Flattening 2D image patches in row-major order breaks vertical locality for DeltaNet-2 recurrent state and 1D causal Conv1d (WUBU_MODEL_CONV_K=4), and ignores WuBuZephyr's GAAD golden-subdivision poster layout.
- **Omni WuBu Solution**: Support both WuBuTiling's Quadtree Z-order / Morton curve (WUBU_TILE_Z_ORDER) for natural images and WuBuZephyr's GAAD golden-subdivision phi-spiral scan order (largest boxes first along the phi descent) for multi-tile audio posters.
- **Target Files**: `include/wubu_tiling.h`, `src/wubu_vision.c`

#### `OMNI-024` — High-resolution OCR / document / chart sub-crop routing
- **Modality**: `vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Downsampling dense text documents, code screenshots, or scientific charts to a fixed small grid destroys small glyphs and makes OCR/chart QA fail.
- **Omni WuBu Solution**: Support dynamic aspect-ratio grid partitioning with explicit <tile_row>/<tile_col> markers and high-frequency edge-preserving bilinear/Lanczos downsampling in pure C11.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`

#### `OMNI-025` — Classifier-Free Guidance (CFG) conditioning dropout & inference
- **Modality**: `vision+audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no unconditional null-conditioning dropout during training or dual-pass CFG logit/velocity interpolation during image or Zephyr audio-tile generation.
- **Omni WuBu Solution**: Add configurable CFG prompt-dropout probability (e.g., 10%) during visual and Zephyr-tile generation training and a guided sampling helper v_cfg = v_uncond + s*(v_cond - v_uncond).
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`, `src/wubu_main.c`

#### `OMNI-026` — Spatial grounding & normalized bounding-box/point coordinate tokens
- **Modality**: `vision+text` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no canonical spatial coordinate representation for object detection, UI click localization, or region-level visual referencing.
- **Omni WuBu Solution**: Define a quantized 0..999 normalized coordinate grammar (<box_x1>, <box_y1>, <box_x2>, <box_y2>, <pt_x>, <pt_y>) and IoU-aware grounding loss for dense visual localization.
- **Target Files**: `include/wubu_vision.h`, `include/wubu_omni.h`, `src/wubu_vision.c`

#### `OMNI-027` — Perceptual & high-frequency edge loss for pixel/latent reconstruction
- **Modality**: `vision` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Pure L2/MSE reconstruction loss on image patches produces blurry textures and washes out fine text edges.
- **Omni WuBu Solution**: Combine L1/Charbonnier pixel loss with a pure-C11 multi-scale Sobel/Laplacian gradient loss and cosine feature-matching loss against the visual encoder's intermediate layers.
- **Target Files**: `src/wubu_vision.c`, `src/wubu_codec.c`

#### `OMNI-028` — Visual token compression via hyperbolic Einstein-midpoint pooling
- **Modality**: `vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Long multi-image prompts quickly exhaust ctx_len because there is no learned or geometric visual token downsampler.
- **Omni WuBu Solution**: Use WuBuSpace's exact Klein-Poincare Einstein midpoint to pool redundant background 2x2/4x4 patch clusters into compact summary balls while preserving high-entropy foreground patches at full resolution.
- **Target Files**: `src/wubu_vision.c`, `include/wubu_space.h`, `src/wubu_space.c`

#### `OMNI-029` — Multi-channel RGB/RGBA/16-bit visual input support (depth, UI alpha, Zephyr mag-residual)
- **Modality**: `vision+audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Assuming fixed 8-bit 3-channel sRGB excludes alpha-composited UI assets, RGB-D depth maps, medical grayscale scans, and WuBuZephyr's 4-channel RGBA mode (alpha = magnitude quantization residual) and 16-bit PNG depth.
- **Omni WuBu Solution**: Parameterize WuBuImageView with channel_count (1/3/4), bit_depth (8/16), and colorspace_tag (sRGB, depth, zephyr_rgb, zephyr_rgba), projecting auxiliary channels via zero-initialized residual input channels.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`

#### `OMNI-030` — Image & Zephyr-audio-tile inpainting via masked-latent conditioning
- **Modality**: `vision+audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu cannot perform localized image editing, inpainting, or audio stem/time-span inpainting because there is no binary spatial edit mask channel or source-latent conditioning.
- **Omni WuBu Solution**: Support optional binary mask channels alongside source patches so the shared Vision/Zephyr ball preserves unmasked pixels (or unmasked audio time-frequency regions) and resamples only masked regions.
- **Target Files**: `include/wubu_vision.h`, `src/wubu_vision.c`

### `03_audio_speech_music_duplex` — Audio, Speech, Music & Duplex (WuBuZephyr Bridge) (15 gaps)

#### `OMNI-031` — Native WuBuZephyr C11 audio-as-image bridge inside WuBuPreTrain
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuPreTrain has zero audio I/O or spectrogram encoding, while WaefreBeorn's pure-C11 WuBuZephyr codec (/workspace/WuBuZephyr/c11/zephyr.c) already packs 140 dB log-magnitude (R) + sin/cos phase (G/B) into 22.7–23.1 dB SNR lossless RGB tiles with zero external dependencies.
- **Omni WuBu Solution**: Vendor/link WuBuZephyr's pure-C11 library (zephyr.h, zephyr.c, zy_fft_run, zephyr_png.c) into src/wubu_audio.c as Omni WuBu's primary audio-as-image modality bridge, letting the Vision Poincare Ball train on both images and audio immediately.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`, `Makefile`

#### `OMNI-032` — Circular unit-circle (sin phi, cos phi) phase-consistent loss on Zephyr G/B channels
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Standard Euclidean RGB pixel MSE treats G=sin(phi) and B=cos(phi) independently, pushing generated pixels off the unit circle (G^2 + B^2 != 1) and collapsing phase coherence during WuBuZephyr audio decode.
- **Omni WuBu Solution**: Add a Zephyr-aware reconstruction loss combining R-channel 140 dB log-magnitude L1, magnitude-weighted circular phase cosine loss 1 - (G*G_hat + B*B_hat), and unit-norm penalty (G_hat^2 + B_hat^2 - 1)^2 (plus optional gate_mode black-floor masking).
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`, `src/wubu_vision.c`

#### `OMNI-033` — Header-strip & peak-bar protection for generated WuBuZephyr tiles
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuZephyr tiles carry a self-describing 16px top header strip ('ZS' magic, sample rate, FFT size, duration, flags), a left mean-spectrum profile bar, a right exact peak-amplitude bar, and a bottom HSV chroma bar; naive 2D image generation corrupts the 16px header and right peak bar, breaking decode.
- **Omni WuBu Solution**: Separate structured metadata channels (predicting peak amplitude & header fields via a dedicated scalar/discrete head or deterministic re-stamping) from the 9 mel-warped spectrogram basin pixels during generation, while feeding the left profile and bottom chroma bars as rich conditioning context.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`, `src/wubu_vision.c`

#### `OMNI-034` — Time-column causal attention masking over 2D-patchified WuBuZephyr tiles
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuZephyr enforces exact 1-STFT-frame-per-column time mapping along the X axis and 9 mel-warped frequency basins along the Y axis; fully bidirectional 2D image attention leaks future audio frames into past columns and prevents streaming audio synthesis.
- **Omni WuBu Solution**: Add a column-causal / frequency-bidirectional attention mask in src/wubu_ball_attn.c for WuBuZephyr tiles so every patch at time-column x attends to all 9 frequency basins at columns <= x, enabling autoregressive column-by-column audio generation.
- **Target Files**: `include/wubu_ball_attn.h`, `src/wubu_ball_attn.c`, `src/wubu_audio.c`

#### `OMNI-035` — Short-window streaming causal WuBuZephyr micro-tiles (160–500 ms)
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Default WuBuZephyr tiles span 4 s (512^2 or 1024^2), which is ideal for music/archival training but adds 4 seconds of buffering latency for interactive speech.
- **Omni WuBu Solution**: Add a streaming micro-tile mode to the WuBuZephyr bridge (e.g., 160–500 ms rectangular strips with overlap-add tail caching and causal STFT windowing) so speech streams out with sub-250ms latency through the same Vision/Zephyr ball.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

#### `OMNI-036` — Complex-domain resizing & phase-safe patch augmentation for Zephyr tiles
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Standard image augmentations (random bilinear resize, JPEG compression, horizontal flip, color jitter) destroy WuBuZephyr's exact 1-column-per-frame time mapping and decorrelate G/B phase.
- **Omni WuBu Solution**: Enforce Zephyr-safe augmentations only: time-column masking (SpecAugment), basin masking, complex-domain frequency resize (mag, mag*sin, mag*cos linear planes before dB conversion), and lossless PNG/raw-RGB transport.
- **Target Files**: `src/wubu_audio.c`, `src/wubu_vision.c`

#### `OMNI-037` — Dolby Atmos 7.1 + object grid multichannel WuBuZephyr packing
- **Modality**: `audio+vision` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Monophonic speech pipelines discard spatial audio beds and 3D sound objects, whereas WuBuZephyr already supports Atmos 7.1 + object multichannel poster grids.
- **Omni WuBu Solution**: Expose channel-role embeddings (<ch_L>, <ch_R>, <ch_C>, <ch_LFE>, <ch_LS>, <ch_RS>, <ch_LRS>, <ch_RRS>, <ch_obj_k>) and multi-tile grid attention so Omni WuBu understands and generates spatial surround/Atmos audio scenes.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

#### `OMNI-038` — Thinker-Talker dual-stream architecture with Zephyr-tile Talker (Qwen-Omni style)
- **Modality**: `audio+text` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Forcing one serial byte stream to alternate between reasoning text and dense acoustic tokens degrades both linguistic intelligence and speech responsiveness.
- **Omni WuBu Solution**: Decouple a deep Poincare Thinker backbone (producing hidden states + text/inner-monologue) from a lightweight streaming Talker ball that emits column-causal WuBuZephyr micro-tile patches (or optional RVQ codes) in real time.
- **Target Files**: `include/wubu_audio.h`, `include/wubu_model.h`, `src/wubu_audio.c`

#### `OMNI-039` — Optional sub-50ms raw-audio Mimi-style RVQ fallback for ultra-low-latency duplex
- **Modality**: `audio` | **Impact**: `high` | **Risk**: `high` | **Status**: `queued`
- **Gap in Current WuBu**: While WuBuZephyr tiles unify audio into the Vision ball for 95% of music/speech/soundscape pretraining, sub-50ms full-duplex conversational barge-in benefits from a tiny 12.5–25 Hz causal waveform codec fallback.
- **Omni WuBu Solution**: Provide an optional lightweight causal 1D-Conv + RVQ audio stream path (Moshi/Mimi style with Depth-Transformer delay pattern) selectable via cfg.audio_mode = ZEPHYR_TILE | RAW_RVQ | HYBRID.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`, `src/wubu_codec.c`

#### `OMNI-040` — Full-duplex simultaneous listen + speak streams with barge-in (Moshi style)
- **Modality**: `audio` | **Impact**: `high` | **Risk**: `high` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's --live loop is strictly half-duplex turn-based (read prompt -> generate completion), unable to hear user interruptions while speaking.
- **Omni WuBu Solution**: Model paired user-audio and agent-audio channels (dual Zephyr micro-tile strips or RVQ streams) at every tick with an Inner Monologue text-alignment stream for simultaneous listening, backchanneling, and instant barge-in.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`, `src/wubu_main.c`

#### `OMNI-041` — Pure-C11 Griffin-Lim phase-polish post-filter on decoded Zephyr tiles
- **Modality**: `audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Generated WuBuZephyr tiles from a neural flow/FSQ head can have slight STFT inconsistency between R magnitude and G/B phasor channels.
- **Omni WuBu Solution**: Wire WuBuZephyr's built-in Griffin-Lim polish (gl_iters = 4..8, initialized from predicted G/B phase, which boosts SNR to 23.1 dB) directly into the pure-C11 audio decode path.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

#### `OMNI-042` — Pure-C11 causal audio resampler, WAV/PCM loader & loudness normalizer
- **Modality**: `audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Real-world audio corpora mix 8 kHz telephony, 16 kHz speech, 24 kHz TTS, and 44.1/48 kHz music, whereas WuBuZephyr's default ladder targets 48 kHz full-band audio.
- **Omni WuBu Solution**: Add a pure-C11 polyphase windowed-sinc resampler, WAV/PCM16/F32 reader, and RMS/LUFS loudness normalizer in src/wubu_audio.c before WuBuZephyr encoding.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

#### `OMNI-043` — Voice Activity Detection (VAD), silence compression & turn-taking tokens
- **Modality**: `audio+text` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Long pauses and ambient noise waste entire WuBuZephyr tile columns and prevent clean turn-boundary prediction.
- **Omni WuBu Solution**: Add a pure-C11 energy+spectral-flux VAD front-end and explicit <silence_dur>, <turn_yield>, and <barge_in> tokens so silent spans collapse cleanly while preserving exact wall-clock timing.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

#### `OMNI-044` — Joint ASR + TTS + Music-Caption interleaved Zephyr-tile & text alignment
- **Modality**: `audio+text` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no forced-alignment or interleaved word-to-Zephyr-column training objective linking spoken words and musical chords directly to byte-level text tokens.
- **Omni WuBu Solution**: Train on interleaved <zephyr_strip><txt_word> pairs (both ASR and TTS directions, plus music/foley captioning leveraging WuBuZephyr's bottom HSV chroma field) so acoustic and textual Poincare states align tightly.
- **Target Files**: `src/wubu_audio.c`, `scripts/stream_omni_parquet.py`

#### `OMNI-045` — Prosody, speaker-identity ball & multi-speaker diarization cues
- **Modality**: `audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Plain audio-text alignment loses speaker timbre, pitch contour, and who-spoke-when in multi-person dialogues.
- **Omni WuBu Solution**: Leverage WuBuZephyr's left mean-spectrum profile bar + YIN F0 pitch cue to condition a hyperbolic speaker-identity sub-ball and explicit <spk_0>..<spk_7> diarization tags.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

### `04_video_spatiotemporal_world` — Video, Spatiotemporal & 3D World Modeling (15 gaps)

#### `OMNI-046` — 3D Time-Aligned Geodesic TMRoPE (time, height, width)
- **Modality**: `video+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's Geodesic RoPE only rotates along 1D token index pos, so video frames and synchronized WuBuZephyr audio-tile columns drift out of wall-clock alignment across variable frame rates.
- **Omni WuBu Solution**: Implement Qwen-Omni-style Time-Aligned Multimodal RoPE (TMRoPE) mapping absolute wall-clock milliseconds to temporal rotation channels and (y, x) patch coordinates to spatial/frequency channels before Poincare lifting.
- **Target Files**: `include/wubu_video.h`, `src/wubu_model.c`, `src/wubu_ball_attn.c`

#### `OMNI-047` — 3D causal spatiotemporal tubelet patching (T x H x W)
- **Modality**: `video` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Encoding every video frame independently as a 2D image wastes compute on static backgrounds and misses short-range motion velocity.
- **Omni WuBu Solution**: Add a pure-C11 causal 3D Conv tubelet stem (e.g., 2x16x16 or 4x16x16) in src/wubu_video.c that fuses adjacent frames into compact motion-aware spatiotemporal tokens.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`

#### `OMNI-048` — Adaptive frame-rate & keyframe-delta token compression
- **Modality**: `video` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Fixed-FPS sampling over-allocates tokens to static scenes while under-sampling rapid physical motion or UI transitions.
- **Omni WuBu Solution**: Compute pure-C11 inter-frame SAD/pixel-residual motion energy to emit full spatial grids on scene-cut keyframes and sparse delta-patch tokens only for changed spatial blocks between keyframes.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`

#### `OMNI-049` — Long-video hyperbolic memory folding in DeltaNet-2
- **Modality**: `video` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's DeltaNet-2 state [H, R, R] and Atomic Ball Attention window W are sized for short 1D byte sequences and lack hierarchical temporal folding for multi-minute/hour video streams.
- **Omni WuBu Solution**: Fold expired video frames from the sliding attention window into nested Poincare summary balls (10 ms slice -> 100 ms moment -> 1 s -> 10 s -> 60 s, matching NEXUS temporal hierarchy) while updating DeltaNet-2 slow associative memory.
- **Target Files**: `include/wubu_video.h`, `src/wubu_ball_attn.c`, `src/wubu_model.c`

#### `OMNI-050` — Causal next-frame / latent world-model prediction head
- **Modality**: `video` | **Impact**: `high` | **Risk**: `high` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu cannot predict future visual states conditioned on past video and actions, blocking world-modeling and physical foresight.
- **Omni WuBu Solution**: Add a causal next-tubelet latent predictor (supporting both discrete FSQ tubelet tokens and continuous rectified-flow frame deltas) conditioned on historical video and optional action tokens.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`, `src/wubu_model.c`

#### `OMNI-051` — Synchronized A/V interleaved chunking pairing video frames with WuBuZephyr strips
- **Modality**: `video+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: No mechanism enforces tight temporal interleaving between video frames and co-occurring audio, causing lip-sync and audiovisual event mismatch.
- **Omni WuBu Solution**: Interleave video keyframes/tubelets with their exact time-locked WuBuZephyr audio tile strips inside fixed wall-clock slices (e.g., 250 ms or 1 s blocks, inspired by WuBuZephyr's VHF video-canvas lineage) tagged with shared TMRoPE timestamps.
- **Target Files**: `include/wubu_video.h`, `include/wubu_audio.h`, `scripts/stream_omni_parquet.py`

#### `OMNI-052` — Streaming live-camera / screen-capture ring buffer for --live
- **Modality**: `video` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: The --live interactive mode in src/wubu_main.c only reads stdin text lines and cannot ingest continuous real-time video/screen frame streams.
- **Omni WuBu Solution**: Add a bounded-RAM circular frame ring buffer with non-blocking frame-drop policy (always keep latest keyframe + motion deltas) so Omni WuBu can watch live video or desktop feeds continuously.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`, `src/wubu_main.c`

#### `OMNI-053` — Fast/Slow dual-pathway spatial-temporal video token budgeter
- **Modality**: `video` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Allocating uniform high resolution to every frame blows up CPU FLOPs on long videos, while uniformly low resolution destroys fine OCR/object details.
- **Omni WuBu Solution**: Implement SlowFast-style video tokenization: emit full-res spatial tokens on slow anchor frames (0.5–1 FPS) and heavily pooled 4x4 motion tokens on fast intermediate frames (4–8 FPS).
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`

#### `OMNI-054` — Explicit shot-boundary & scene-cut detection for state hygiene
- **Modality**: `video` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu only resets recurrent DeltaNet-2/attention state on doc_reset_byte, so hard video scene cuts smear unrelated visual scenes into the same recurrent state.
- **Omni WuBu Solution**: Detect histogram/block-residual shot boundaries in src/wubu_video.c and inject a <scene_cut> boundary token that triggers a soft hyperbolic state decay rather than cross-scene smearing.
- **Target Files**: `src/wubu_video.c`, `src/wubu_model.c`

#### `OMNI-055` — 3D spatial / camera-pose / point-cloud coordinate encoding
- **Modality**: `video+3d` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no representation for 3D geometry (SE(3) camera extrinsics, depth back-projection, or voxel/point-cloud tokens) required for embodied 3D world understanding.
- **Omni WuBu Solution**: Add optional 3D Plucker-ray / SE(3) camera-pose conditioning and quantized (x, y, z) point-cloud/voxel token embedding that lifts 3D scenes into a dedicated spatial Poincare sub-ball.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`

#### `OMNI-056` — Temporal event localization & timestamp grounding tokens
- **Modality**: `video` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu cannot point to exact start/end timestamps in a video clip when answering temporal QA or grounding events.
- **Omni WuBu Solution**: Introduce canonical quantized timestamp tokens (<ts_0000>..<ts_9999> in 100 ms ticks) and temporal-IoU training supervision for precise event localization.
- **Target Files**: `include/wubu_video.h`, `include/wubu_omni.h`

#### `OMNI-057` — Pure-C11 lightweight optical-flow / block-motion auxiliary cue
- **Modality**: `video` | **Impact**: `low` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Small CPU-trained video models struggle to infer velocity and trajectory direction from raw RGB patches alone.
- **Omni WuBu Solution**: Compute fast pure-C11 block-matching motion vectors (dx, dy per macroblock) as a compact 2-channel auxiliary input cue alongside RGB patches.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`

#### `OMNI-058` — Causal-temporal + bidirectional-spatial hybrid video attention mask
- **Modality**: `video` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Standard 1D causal attention breaks spatial symmetry within each video frame, while full 3D bidirectional attention breaks online streaming and next-frame generation.
- **Omni WuBu Solution**: Implement frame-causal / intra-frame-bidirectional attention masking in src/wubu_ball_attn.c so every patch in frame t attends to all patches in frames <= t.
- **Target Files**: `include/wubu_ball_attn.h`, `src/wubu_ball_attn.c`

#### `OMNI-059` — Video generation temporal consistency & flicker-penalty loss
- **Modality**: `video` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Frame-by-frame image generation objectives produce severe temporal flickering and identity drift across consecutive generated video frames.
- **Omni WuBu Solution**: Add a temporal-difference L1 loss on consecutive generated frame latents plus multi-frame context conditioning (first frame + previous K frames) in the video flow/codec head.
- **Target Files**: `src/wubu_video.c`, `src/wubu_codec.c`

#### `OMNI-060` — Episodic keyframe retrieval memory for hour-long video QA
- **Modality**: `video` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Fixed sliding windows forget visual details from 10 minutes earlier even when a user asks a retrospective question.
- **Omni WuBu Solution**: Maintain a bounded hyperbolic episodic keyframe bank (pooled Poincare centroids indexed by geodesic distance) that top-k injects relevant past frame balls into Atomic Ball Attention on demand.
- **Target Files**: `include/wubu_video.h`, `src/wubu_video.c`, `src/wubu_ball_attn.c`

### `05_hyperbolic_cross_modal_nesting` — Hyperbolic Cross-Modal Poincaré Nesting (15 gaps)

#### `OMNI-061` — Modality-specific Poincare sub-balls nested inside an Omni parent ball
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuNestingChain in include/wubu_space.h is a single linear chain of shells (WUBU_MAX_SHELLS=8) for 1D text, not a tree of modality sub-balls (text, shared Vision+Zephyr-audio, video/3D, action) nested inside one shared Omni parent ball.
- **Omni WuBu Solution**: Extend WuBuNestingChain into a rooted WuBuOmniManifoldTree where each modality owns a specialized leaf Poincare ball B_{c_m}^{d_m} (with Vision and WuBuZephyr audio sharing one unified 2D sensory ball) mapped via smooth curvature-matched Mobius transport into the shared Omni reasoning ball.
- **Target Files**: `include/wubu_space.h`, `src/wubu_space.c`, `include/wubu_omni.h`

#### `OMNI-062` — Per-modality learnable curvature floors & golden-ratio shell schedules
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuConfig uses a single c_min_base and c_min_ratio across all tokens, ignoring that 2D visual/Zephyr spectral fields, temporal video, and symbolic text have different Gromov delta-hyperbolicity.
- **Omni WuBu Solution**: Assign independent learnable curvature parameters c_m and modality-specific golden-ratio floors c_min_m per modality ball (matching WuBuZephyr's GAAD phi-subdivision hierarchy) with decoupled curvature LR (curv_lr_scale).
- **Target Files**: `include/wubu_model.h`, `include/wubu_space.h`, `src/wubu_model.c`

#### `OMNI-063` — Exact cross-curvature Mobius boundary-to-parent transport map
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: wubu_space.c implements parallel transport P_{x->y} within a single curvature c, not differentiable cross-curvature isometric scaling between a child modality ball B_{c_child} and parent Omni ball B_{c_parent}.
- **Omni WuBu Solution**: Implement differentiable cross-curvature lifting T_{c_1 -> c_2}(x) = exp_0^{c_2}( R_m * log_0^{c_1}(x) ) with exact analytical backward for (dx, dR_m, dc_1, dc_2) using WuBuSpace's Cayley SO(d) rotation.
- **Target Files**: `include/wubu_space.h`, `src/wubu_space.c`

#### `OMNI-064` — Active dimensionless operating-point guard (sqrt(c)*rho telemetry)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Current WuBu telemetry tracks only max_ball_norm2 and raw curvatures, which 2026 hyperbolic VLM audits (arXiv:2607.05268) proved can hide near-Euclidean collapse where sqrt(c)*rho << 1.
- **Omni WuBu Solution**: Track per-modality dimensionless operating points chi_m = sqrt(c_m) * ||x|| and conformal factor distribution H(x), adding a smooth operating-point target regularizer so hyperbolic geometry stays genuinely active.
- **Target Files**: `include/wubu_space.h`, `src/wubu_space.c`, `src/wubu_model.c`

#### `OMNI-065` — Separating angular alignment from radial generality ordering
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Standard hyperbolic distance mixes semantic similarity (angle) and abstraction level (radius), which 2026 research (arXiv:2610.32146) shows causes cross-modal retrieval and taxonomy hierarchy to fight each other.
- **Omni WuBu Solution**: Decompose cross-modal hyperbolic alignment into an angular geodesic direction loss (semantic match across text, images, and Zephyr audio) plus an explicit radial-order margin loss (abstract concepts closer to origin, raw sensory details nearer boundary).
- **Target Files**: `include/wubu_space.h`, `src/wubu_space.c`, `src/wubu_omni.c`

#### `OMNI-066` — Multi-scale sensory-to-concept radial hierarchy loss (aligned with GAAD phi-descent)
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Nothing enforces that fine-grained raw bytes, pixels, and Zephyr micro-tiles sit at outer high-volume shells while GAAD poster summaries, objects, utterances, and high-level reasoning sit closer to the Poincare origin.
- **Omni WuBu Solution**: Add a hierarchical shell-radius prior aligning WuBu's nesting levels (raw sample -> patch/tile -> GAAD macro-box/object -> scene/concept) monotonically along radial geodesic depth.
- **Target Files**: `include/wubu_space.h`, `src/wubu_omni.c`

#### `OMNI-067` — Cross-modal hyperbolic Einstein-midpoint fusion block
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no geometric fusion primitive to combine simultaneous visual, Zephyr-audio, and text streams occurring at the same timestamp into a single unified Omni state.
- **Omni WuBu Solution**: Use weighted Klein-Poincare Einstein midpoint aggregation across co-occurring modality sub-ball embeddings (with learned per-modality confidence weights) to produce one fused Omni concept point.
- **Target Files**: `include/wubu_space.h`, `src/wubu_space.c`, `src/wubu_omni.c`

#### `OMNI-068` — Cross-modal hyperbolic SigLIP contrastive alignment head
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Pretraining solely on next-token prediction aligns modalities slowly; WuBu lacks a pairwise hyperbolic contrastive loss (image-text, Zephyr-audio-text, video-audio) with negative-pair temperature.
- **Omni WuBu Solution**: Implement a pure-C11 pairwise SigLIP-style sigmoid contrastive loss on negative Poincare geodesic distances (-d_c(u, v) / tau + b), avoiding giant batch-size requirements on CPU.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_omni.c`, `src/wubu_space.c`

#### `OMNI-069` — Modality-invariant shared routing via hyperbolic prototype anchors
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Without shared cross-modal anchors, text, natural images, and WuBuZephyr audio tiles can occupy disjoint angular cones inside the Poincare ball (the modality gap phenomenon).
- **Omni WuBu Solution**: Maintain K learnable shared hyperbolic prototype anchors on B_c^d (updated via Riemannian EMA) and add a soft assignment alignment loss pulling semantically matching text/image/audio tokens toward the same cones.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_omni.c`

#### `OMNI-070` — Gyrovector / Thomas-gyration cross-modal relational composition
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: wubu_space.c implements Thomas gyration gyr[u,v]w, but the model never uses it to compose cross-modal relations (e.g., visual object (+) audio event -> unified scene).
- **Omni WuBu Solution**: Add a differentiable gyro-composition gate combining visual-entity and acoustic/text-action sub-ball vectors via Mobius addition and gyration-corrected transport before readout.
- **Target Files**: `src/wubu_space.c`, `src/wubu_omni.c`

#### `OMNI-071` — Per-modality adaptive tangent-lift beta (preventing boundary saturation)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: adaptive_tangent_beta is per-layer only, so high-norm image or Zephyr spectrogram activations can slam into the Poincare boundary while text activations remain near the origin.
- **Omni WuBu Solution**: Parameterize tangent_beta per (layer, modality) with smooth softplus bounds so every modality enters the Poincare ball at a well-conditioned interior norm.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-072` — Product-of-Manifolds (Hyperbolic + Euclidean + Spherical) head split
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `high` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu supports all-Poincare or all-Euclidean (euclidean_mode=0|1), whereas Omni data mixes hierarchical taxonomy (hyperbolic), cyclic Zephyr G/B audio phase & 360-degree orientation (spherical S^1/S^d), and metric coordinates (Euclidean).
- **Omni WuBu Solution**: Allow per-head geometry tags inside each layer (majority Poincare heads + optional spherical heads for periodic audio phase/orientation and Euclidean heads for metric coordinates).
- **Target Files**: `include/wubu_space.h`, `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-073` — Cross-modal Atomic Ball Attention with modality-pair relative bias
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Atomic Ball Attention computes uniform geodesic distance scores regardless of whether query and key come from the same modality or across modalities (e.g., text querying image or Zephyr patches).
- **Omni WuBu Solution**: Add a compact learnable [M x M] modality-pair inverse-temperature and distance-offset bias in WuBuBallAttnCfg so cross-modal attention calibrates its sharpness independently from intra-modal attention.
- **Target Files**: `include/wubu_ball_attn.h`, `src/wubu_ball_attn.c`

#### `OMNI-074` — Hyperbolic uncertainty estimation via radial norm / conformal volume
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no native modality-confidence signal to down-weight blurry images or noisy audio in favor of cleaner co-occurring modalities.
- **Omni WuBu Solution**: Use each modality token's radial certainty (distance from origin / inverse conformal factor) as a differentiable reliability weight during cross-modal Einstein-midpoint fusion.
- **Target Files**: `src/wubu_space.c`, `src/wubu_omni.c`

#### `OMNI-075` — Recursive Omni loop refinement with cross-modal orthogonal x_0 injection
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's recursive looping (cfg.n_loops, cfg.orth_inject) only re-injects 1D byte embeddings x_0, not refreshed cross-modal visual/Zephyr-audio grounding evidence on deeper reasoning loops.
- **Omni WuBu Solution**: Allow recursive thinking loops to re-attend/orthogonally re-inject sensory sub-ball states (visual/Zephyr x_0) so deeper reasoning loops can re-inspect images or audio tiles without hallucinating.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

### `06_omni_training_stability_balance` — Omni Training Stability & Modality Balancing (15 gaps)

#### `OMNI-076` — Per-modality token-count & entropy-normalized loss weighting
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: A single flat loss average over all tokens lets dense image patches or 1024^2 WuBuZephyr audio tiles drown out sparse high-information text tokens.
- **Omni WuBu Solution**: Compute separate per-modality losses (L_text, L_vision, L_zephyr_audio, L_video, L_action) normalized by active modality token count and configurable balance weights w_m before summing gradients.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`, `src/wubu_main.c`

#### `OMNI-077` — Per-modality gradient-norm balancing & GradNorm controller
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Even with equal loss weights, continuous flow-matching / Zephyr-phase heads and discrete byte heads produce gradients differing by 10x–100x in L2 norm, destabilizing shared Poincare layers.
- **Omni WuBu Solution**: Track EMA gradient norms per modality on shared backbone parameters and dynamically rescale per-modality loss weights (GradNorm / PCGrad-lite) so no single modality hijacks shared weights.
- **Target Files**: `include/wubu_opt.h`, `src/wubu_opt.c`, `src/wubu_model.c`

#### `OMNI-078` — Position-resolved gradient conflict modulation (arXiv:2609.38485)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: 2026 unified multimodal studies show understanding and generation gradients conflict at specific sequence positions (e.g., modality transitions), not just whole layers.
- **Omni WuBu Solution**: Add lightweight per-modality RMSNorm affine modulation (Modality-AdaLN) and position-resolved gradient telemetry to isolate understanding vs generation subspaces cleanly.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-079` — Modality-specific Z-loss, logit softcap, and QK-Norm scales
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: cfg.z_loss and cfg.logit_softcap are global scalars; high-cardinality FSQ/RVQ codebooks need stronger Z-loss and distinct logit caps compared to 256-byte text.
- **Omni WuBu Solution**: Promote z_loss and logit_softcap to per-modality arrays in WuBuConfig so visual/audio codec heads never suffer softmax logit explosion while text stays sharp.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-080` — Transfusion joint AR cross-entropy + Flow-Matching loss balancer
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no scheduler to balance discrete autoregressive NLL against continuous rectified-flow velocity MSE (lambda_flow) for natural images and WuBuZephyr tiles across training stages.
- **Omni WuBu Solution**: Add logit-normal timestep sampling for flow matching and an automatic SNR/variance-normalized lambda_flow schedule so discrete AR and continuous flow gradients remain matched in scale.
- **Target Files**: `include/wubu_opt.h`, `src/wubu_model.c`, `src/wubu_vision.c`

#### `OMNI-081` — Stochastic modality dropout & missing-modality robustness
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Training only on complete paired (video+audio+text) tuples causes catastrophic degradation when a user sends audio-only or image-only queries at inference.
- **Omni WuBu Solution**: Implement configurable per-sample modality dropout (independently masking visual, Zephyr-audio, or text spans during training) so Omni WuBu stays strong on every unimodal and multimodal subset.
- **Target Files**: `src/wubu_omni.c`, `scripts/stream_omni_parquet.py`

#### `OMNI-082` — Progressive 4-stage Omni pretraining curriculum (Rosetta-style)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Current stream_parquet.py supports only text stable-then-anneal staging; jumping straight into unaligned raw video+audio+text destroys early language acquisition.
- **Omni WuBu Solution**: Support 4 composable curriculum stages in WuBuConfig and the streamer: (1) text+byte foundation + FSQ/Zephyr patch warmup, (2) shared Vision+Zephyr projector alignment (low-LR backbone), (3) full joint interleaved Omni pretraining, (4) long-video + duplex + action annealing.
- **Target Files**: `include/wubu_model.h`, `src/wubu_main.c`, `scripts/stream_omni_parquet.py`

#### `OMNI-083` — Per-modality ZClip adaptive spike detection
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's ZClip (zclip_z, zclip_ema) tracks one global gradient norm EMA; a sudden noisy audio or corrupt video batch can distort the text EMA baseline and mask real instabilities.
- **Omni WuBu Solution**: Maintain separate ZClip EMA trackers per modality stream (plus a global guard) so corrupt media spikes are clipped locally without polluting text gradient statistics.
- **Target Files**: `include/wubu_opt.h`, `src/wubu_opt.c`, `src/wubu_model.c`

#### `OMNI-084` — Modality-parameter group LR multipliers (backbone vs encoders vs codecs)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuTrainConfig only separates Muon 2D matrices, AdamW 1D params, and curv_lr_scale; newly attached Vision+Zephyr stems cannot warm up at a higher LR while protecting pretrained text weights.
- **Omni WuBu Solution**: Add per-module LR multipliers and freeze/unfreeze step schedules (backbone_lr_mult, vision_lr_mult, audio_lr_mult, codec_lr_mult) in WuBuTrainConfig.
- **Target Files**: `include/wubu_model.h`, `src/wubu_opt.c`, `src/wubu_main.c`

#### `OMNI-085` — Muon orthogonalization routing for 4D Conv2D/3D kernels & modality heads
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's Muon optimizer applies Newton-Schulz orthogonalization only to 2D hidden linear matrices, leaving 2D/3D visual/Zephyr conv stems and modality projections un-handled or mis-reshaped.
- **Omni WuBu Solution**: Define explicit Muon parameter classification rules: reshape [C_out, C_in*kH*kW] conv kernels cleanly for Muon or route small input/output stems and codebooks to AdamW with RMS-matched scaling.
- **Target Files**: `include/wubu_opt.h`, `src/wubu_opt.c`, `src/wubu_model.c`

#### `OMNI-086` — Text-forgetting anchor & replay quota during multimodal scaling
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Heavy image/audio/video batches can cause catastrophic forgetting of text BPC, coding, and math reasoning without an explicit text-preservation floor.
- **Omni WuBu Solution**: Enforce a minimum text+code replay floor (e.g., >=25% of step tokens) plus an automated val-text-BPC regression guard in the training daemon that adjusts modality mix weights via DoReMi.
- **Target Files**: `scripts/stream_omni_parquet.py`, `scripts/wubu_daemon.sh`

#### `OMNI-087` — Heterogeneous modality-aware microbatch accumulation
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Mixing a 1024-token video/Zephyr poster and a 128-token text snippet in one lockstep batch pads massively or skews gradient accumulation.
- **Omni WuBu Solution**: Run modality-homogeneous microbatches inside each grad_accum macro-step (e.g., 2 text + 1 vision + 1 Zephyr-audio/video microbatches) so SIMD tiling stays 100% dense while every optimizer step sees all modalities.
- **Target Files**: `src/wubu_model.c`, `src/wubu_hive.c`

#### `OMNI-088` — Per-modality EMA shadow decay rates
- **Modality**: `omni` | **Impact**: `low` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: A single ema_decay applies equally to fast-adapting newly grafted Vision+Zephyr adapters and slow-moving pretrained text backbone weights.
- **Omni WuBu Solution**: Support modality-group EMA decay multipliers (faster EMA warmup for newly added modality balls, slower smoothing for the core Omni backbone).
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-089` — Dead-codebook & Zephyr-phase-collapse automatic recovery probe
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: FSQ/RVQ codebooks or generated Zephyr G/B phase channels can collapse to constant mid-gray (zero phase) silently without triggering NaN aborts.
- **Omni WuBu Solution**: Log per-codebook perplexity and Zephyr G/B circular-variance R_bar every eval tick, automatically re-seeding dead RVQ centroids and alerting/rolling back if phase variance collapses.
- **Target Files**: `src/wubu_codec.c`, `src/wubu_audio.c`, `src/wubu_main.c`

#### `OMNI-090` — Per-modality conformal-aware hyperbolic gradient clipping
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: wubu_opt.c clips hyperbolic gradients using a single hclip_riem threshold across all layers, ignoring different curvatures c_m across modality sub-balls.
- **Omni WuBu Solution**: Scale Riemannian tangent clipping per modality sub-ball by its local conformal factor lambda_{c_m}(x) so high-curvature text balls and lower-curvature Vision+Zephyr balls clip consistently.
- **Target Files**: `include/wubu_opt.h`, `src/wubu_opt.c`, `src/wubu_space.c`

### `07_omni_streaming_parquet_data` — Zero-Download Omni Streaming Parquet Data (15 gaps)

#### `OMNI-091` — Zero-download multimodal HF Parquet streamer (images, audio, video)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: scripts/stream_parquet.py only extracts UTF-8 text columns from HF Datasets Server JSON rows and cannot stream embedded image bytes, audio blobs, or video keyframes.
- **Omni WuBu Solution**: Build scripts/stream_omni_parquet.py (pure stdlib + optional binary range fetch) to stream embedded image/audio/video Parquet columns (OmniCorpus-CC, FineVision, LibriHeavy, NEXUS) into the binary Omni framing protocol with zero local disk accumulation.
- **Target Files**: `scripts/stream_omni_parquet.py`, `scripts/stream_parquet.py`

#### `OMNI-092` — On-the-fly streaming WAV/FLAC/PCM -> WuBuZephyr RGB tile pipeline
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Audio datasets on Hugging Face ship as raw WAV/PCM/FLAC/Opus bytes; without an on-the-fly pure-C11 WuBuZephyr encoder stage inside the streaming pipeline, audio cannot feed the unified Vision/Zephyr Poincare ball.
- **Omni WuBu Solution**: Pipe decoded PCM audio chunks directly through WuBuZephyr's pure-C11 encoder (zephyr_encode_tile / micro-tile mode) inside the ingestion worker thread so audio arrives at the model as lossless 22.7+ dB SNR RGB/RGBA tiles without storing PNGs on disk.
- **Target Files**: `src/wubu_audio.c`, `src/wubu_main.c`, `scripts/stream_omni_parquet.py`

#### `OMNI-093` — Pure-C11 zero-bloat media decoders (PNG via zephyr_png, BMP/PPM, JPEG, WAV/PCM)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuPreTrain has no built-in C11 image or audio decoders, forcing slow Python preprocessing or heavy external library dependencies.
- **Omni WuBu Solution**: Reuse WuBuZephyr's pure-C11 PNG reader/writer (zephyr_png.c) alongside compact single-header/pure-C11 JPEG, BMP/PPM, and WAV/PCM16/F32 decoders in src/wubu_omni.c so C11 workers decode raw media bytes directly.
- **Target Files**: `include/wubu_omni.h`, `src/wubu_omni.c`, `src/wubu_vision.c`

#### `OMNI-094` — Hierarchical 10 ms temporal slice ingestion (NEXUS-style Parquet schema)
- **Modality**: `video+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Current streaming treats every sample as an opaque flat document rather than nested temporal slices (10 ms -> 100 ms -> 1 s -> 10 s -> 60 s) pairing JPEG frames and PCM16 audio.
- **Omni WuBu Solution**: Add native support for NEXUS-style hierarchical temporal Parquet rows, packing synchronized frame JPEGs and Zephyr-encoded audio slices directly into WuBu's multi-shell Poincare nesting hierarchy.
- **Target Files**: `scripts/stream_omni_parquet.py`, `src/wubu_video.c`

#### `OMNI-095` — Interleaved document-image-audio-video sequence packer
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: stream_parquet.py concatenates text documents with single separator bytes; it cannot pack interleaved web pages (text + inline figures + audio clips + captions) into dense fixed-budget Omni sequences.
- **Omni WuBu Solution**: Implement a Best-Fit-Decreasing Omni sequence packer in scripts/stream_omni_parquet.py that packs interleaved text, image, Zephyr-audio, and video segments with exact item_id boundaries and near-zero padding.
- **Target Files**: `scripts/stream_omni_parquet.py`, `include/wubu_omni.h`

#### `OMNI-096` — Cross-modal perceptual hashing & near-duplicate deduplication (pHash + acoustic fingerprint)
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: stream_parquet.py's rolling SHA-256 + MinHash LSH dedup only hashes UTF-8 text n-grams and misses resized/recompressed duplicate images, repeated stock photos, and identical audio tracks.
- **Omni WuBu Solution**: Add rolling 64-bit DCT perceptual image hashing (pHash) and Zephyr chroma/peak acoustic fingerprinting alongside text MinHash LSH to deduplicate multimodal streams in O(1) RAM.
- **Target Files**: `scripts/stream_omni_parquet.py`, `src/wubu_omni.c`

#### `OMNI-097` — Corrupt-media, blank-frame, clipped-audio & aspect-ratio hygiene filter
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Gopher heuristics in stream_parquet.py filter only text entropy/repetition; corrupt JPEGs, solid-black frames, DC-offset/clipped audio, or 1x5000 banner images can silently poison training.
- **Omni WuBu Solution**: Add fast media quality gates rejecting truncated containers, zero-variance/solid frames, extreme aspect ratios (>8:1), silent/clipped PCM (>5% clipped samples), and invalid Zephyr tile headers before enqueueing.
- **Target Files**: `scripts/stream_omni_parquet.py`, `src/wubu_omni.c`

#### `OMNI-098` — Cross-modal DoReMi & Deficit Round-Robin (DRR) modality-mix scheduler
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: stream_parquet.py's DRR scheduler and DoReMi domain weights operate purely on text byte budgets, unaware that 1 image or 1 Zephyr tile consumes hundreds of patch tokens.
- **Omni WuBu Solution**: Extend DRR and DoReMi to budget by effective Omni model tokens across modalities (text, image, Zephyr-audio, video, GUI/action) with per-modality excess-loss feedback.
- **Target Files**: `scripts/stream_omni_parquet.py`, `scripts/wubu_daemon.sh`

#### `OMNI-099` — Pure-C11/Python synthetic OCR, chart, diagram & code-screenshot generator
- **Modality**: `vision+text` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has a synthetic verified math text generator, but zero synthetic visual-text generators for crisp OCR, rendered code, mathematical plots, or geometric diagrams.
- **Omni WuBu Solution**: Add a deterministic procedural renderer emitting bitmap PNGs (via zephyr_png.c) of text, tables, bar/line charts, and geometric shapes paired with exact ground-truth text/JSON labels.
- **Target Files**: `scripts/stream_omni_parquet.py`, `src/wubu_vision.c`

#### `OMNI-100` — Procedural synthetic audio -> WuBuZephyr harmonic/chord/rhythm training generator
- **Modality**: `audio+vision` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Early audio pretraining needs clean, ground-truth labeled acoustic primitives (pure tones, harmonic stacks, chirps, chords, drum transients, speech formants) to verify phase/magnitude learning fast.
- **Omni WuBu Solution**: Expose WuBuZephyr's built-in synthetic harmonic-stack + burst generator (and extend it with labeled chords, pitch sweeps, and formant vowels) as an infinite zero-network audio-image curriculum source.
- **Target Files**: `src/wubu_audio.c`, `scripts/stream_omni_parquet.py`

#### `OMNI-101` — Deterministic multimodal shard cursor & resume bookmarking
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Multimodal streams combining multiple HF datasets (text, vision, audio, video) need exact per-modality shard/row cursors so restarts never replay the same heavy media batches.
- **Omni WuBu Solution**: Extend stream_omni_parquet.py's cursor JSON state to persist per-source (dataset, split, shard_idx, row_offset, modality_tokens_emitted) atomically via fsync.
- **Target Files**: `scripts/stream_omni_parquet.py`

#### `OMNI-102` — GAAD golden-subdivision multi-tile poster dataset ingestion
- **Modality**: `vision+audio` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Long songs, podcasts, and lectures packed as single WuBuZephyr GAAD posters (up to 5120^2 = ~3 min stereo in one PNG) cannot be parsed into their constituent ordered phi-spiral tiles during training.
- **Omni WuBu Solution**: Add a GAAD poster unpacker in src/wubu_audio.c that reads the golden-subdivision box schedule, extracts mixed-resolution self-describing tiles in phi-descent order, and feeds both thumbnail context and full-res tiles.
- **Target Files**: `include/wubu_audio.h`, `src/wubu_audio.c`

#### `OMNI-103` — Cross-modal alignment quality filter (caption-length, SNR & language-ID gates)
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Web-scraped alt-text and noisy auto-captions contain boilerplate filenames ('IMG_0421.jpg'), mismatched languages, or unintelligible audio noise that degrade cross-modal alignment.
- **Omni WuBu Solution**: Add lightweight stdlib caption-quality rules (reject filename/URL-only alt-text, require minimum informative token entropy) and audio SNR/VAD ratio thresholds before admitting paired samples.
- **Target Files**: `scripts/stream_omni_parquet.py`

#### `OMNI-104` — Bounded-RAM prefetch & backpressure pipeline for heavy media chunks
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: A single high-res video or Atmos poster can spike Python/C RAM if decoded eagerly without a strict WuBuNamedBudget byte cap.
- **Omni WuBu Solution**: Enforce WuBuNamedBudget byte caps across both the Python streamer pipe and the C11 media ring buffer, decoding media lazily right before batch assembly with strict backpressure.
- **Target Files**: `src/wubu_main.c`, `include/wubu_omni.h`, `scripts/stream_omni_parquet.py`

#### `OMNI-105` — Train/val cross-modal contamination & media-hash overlap detector
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: scripts/wubu_ckpt_tool.py only detects text n-gram hash overlap between train and val splits, leaving image/audio/video benchmark leakage unchecked.
- **Omni WuBu Solution**: Extend wubu_ckpt_tool.py to cross-check SHA-256 and perceptual pHash/chroma fingerprints of held-out Omni eval sets against streamed training manifests.
- **Target Files**: `scripts/wubu_ckpt_tool.py`, `scripts/stream_omni_parquet.py`

### `08_cpu_c11_omni_kernels_checkpoints` — Pure-C11 CPU/SIMD Kernels & Hot-Swap Checkpoints (15 gaps)

#### `OMNI-106` — AVX-512F / AVX2 2D im2col + Z-order tiled Conv2D & patchify kernel
- **Modality**: `vision+audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: wubu_tiling.c accelerates 2D linear GEMMs and 1D Conv1d (K=4), but has no SIMD-vectorized 2D patchify, depthwise Conv2D, or 2x2 pixel-unshuffle kernel for natural images and WuBuZephyr tiles.
- **Omni WuBu Solution**: Implement AVX-512F / AVX2 vectorized 2D patch extraction, depthwise-separable Conv2D, and im2col GEMM dispatch through WuBuTiling with clean scalar fallback.
- **Target Files**: `include/wubu_tiling.h`, `src/wubu_tiling.c`, `src/wubu_vision.c`

#### `OMNI-107` — SIMD-vectorized WuBuZephyr radix-2 FFT & complex-domain resize kernels
- **Modality**: `audio` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuZephyr's scalar zy_fft_run() and 3-plane complex-domain resize (mag, mag*sin, mag*cos) can become a CPU ingestion bottleneck when streaming thousands of audio tiles per minute.
- **Omni WuBu Solution**: Vectorize radix-2/radix-4 FFT butterflies, Hann windowing, and complex-domain bilinear resize with AVX2/AVX-512F FMA (preserving bit-level parity with scalar WuBuZephyr tests) and optionally bridge zephyr_vk.h when a Vulkan GPU is present.
- **Target Files**: `src/wubu_audio.c`, `src/wubu_tiling.c`

#### `OMNI-108` — AVX-512F / AVX2 3D spatiotemporal tubelet Conv3D & frame-diff SAD kernel
- **Modality**: `video` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Scalar C11 loops over 3D video tubelets and inter-frame SAD motion detection are 8x–16x slower than SIMD on x86-64 CPUs.
- **Omni WuBu Solution**: Add AVX2/AVX-512F frame-diff SAD (`_mm256_sad_epu8`) and tiled 3D tubelet projection kernels in src/wubu_tiling.c and src/wubu_video.c.
- **Target Files**: `src/wubu_tiling.c`, `src/wubu_video.c`

#### `OMNI-109` — Modality-tagged self-describing .wubu checkpoint sections (hot-swap balls)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Current WUBUWUBU checkpoints store flat named tensors for a single text model; plugging in a new Vision+Zephyr ball, Video tubelet stem, or Action head without disturbing pretrained text weights lacks explicit modality section tagging.
- **Omni WuBu Solution**: Add modality-prefixed named tensor namespaces (`mod.text.*`, `mod.vision_zephyr.*`, `mod.audio_rvq.*`, `mod.video.*`, `mod.action.*`) and KV metadata in the WUBUWUBU format so any modality ball can be grafted, hot-swapped, or pruned cleanly via partial warm-start.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`, `scripts/wubu_ckpt_tool.py`

#### `OMNI-110` — wubu_ckpt_tool.py Omni surgery: graft, extract, verify & diff modality balls
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: scripts/wubu_ckpt_tool.py inspects, verifies, and diffs whole text checkpoints, but cannot graft a separately trained Vision+Zephyr encoder or Talker head into a trained text backbone checkpoint.
- **Omni WuBu Solution**: Add `--graft-modality`, `--strip-modality`, and `--list-modalities` subcommands to wubu_ckpt_tool.py with full FNV-1a and SHA-256 manifest verification.
- **Target Files**: `scripts/wubu_ckpt_tool.py`

#### `OMNI-111` — Mixed-precision f16 / int8 WuBuRegister packing for modality encoders & adapters
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Adding Vision+Zephyr, Video, and Talker parameters increases memory bandwidth on CPU; WuBuRegister's f16/int8 packed matvec is not yet wired to modality stems or continuous flow heads.
- **Omni WuBu Solution**: Pack Vision+Zephyr conv/projection weights and frozen codec codebooks into WuBuRegister's 4x-f16 / 8x-int8 VNNI/F16C WuBuPackedMatrix layout for 2x–4x lower RAM and faster CPU inference.
- **Target Files**: `include/wubu_register.h`, `src/wubu_register.c`, `src/wubu_vision.c`

#### `OMNI-112` — Zero-copy mmap streaming media & Zephyr-tile ring buffers
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Repeated malloc/free per decoded PNG image, Zephyr audio tile, or video frame fragments the heap and triggers allocator stalls across Hive worker threads.
- **Omni WuBu Solution**: Allocate fixed-capacity, cacheline-aligned per-worker media arena slabs inside WuBuHiveStore (stable pointers, zero relocation, bounded by WuBuNamedBudget) for all decoded pixels and FFT buffers.
- **Target Files**: `include/wubu_hive.h`, `src/wubu_hive.c`, `include/wubu_omni.h`

#### `OMNI-113` — WuBuHive heterogeneous modality-parallel worker swarm
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuComputeHive assigns identical text-batch workloads to every pthread worker; mixing slow video/Zephyr FFT encoding with fast text steps causes severe barrier stragglers.
- **Omni WuBu Solution**: Support role-tagged Hive workers (dedicated async media-decode/Zephyr-encode producer cells feeding lock-free queues + compute worker cells with load-balanced token-cost scheduling).
- **Target Files**: `include/wubu_hive.h`, `src/wubu_hive.c`

#### `OMNI-114` — Activation checkpointing / rematerialization for long multimodal sequences
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Interleaved video + high-res image + Zephyr poster sequences multiply activation memory during backward pass beyond CPU L3/RAM budgets.
- **Omni WuBu Solution**: Wire WuBuTiling's memory-budgeted activation checkpointing helper to recompute Vision+Zephyr stem and layer activations per block during backward when sequence length exceeds the scratch budget.
- **Target Files**: `include/wubu_tiling.h`, `src/wubu_tiling.c`, `src/wubu_model.c`

#### `OMNI-115` — Fused SIMD tangent-lift + 3D TMRoPE + Poincare exp_0 kernel
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Running 3D TMRoPE rotation, tangent norm scaling, and double-precision Poincare exp_0 as separate passes over high-token-count visual/video sequences doubles memory traffic.
- **Omni WuBu Solution**: Fuse 3D (t, y, x) TMRoPE rotation, adaptive per-modality tangent lift, and AVX-512F/AVX2 Poincare exp_0 into a single cache-resident pass.
- **Target Files**: `src/wubu_space.c`, `src/wubu_model.c`

#### `OMNI-116` — Sparse / selective backward skip for frozen modality encoders
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: During Stage-2 projector alignment or Stage-4 Talker tuning, computing unused gradients through frozen encoders or frozen text layers wastes >50% of step time.
- **Omni WuBu Solution**: Add per-module `requires_grad` flags in WuBuModel so backward skips weight-grad GEMMs (and early-exits before frozen input stems) cleanly.
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`

#### `OMNI-117` — Streaming KV / DeltaNet-2 / Zephyr-state binary session snapshot
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Long interactive Omni sessions (watching video + conversing via Zephyr audio) cannot pause and resume their recurrent WuBuState cleanly across restarts.
- **Omni WuBu Solution**: Add FNV-1a checksummed serialization for WuBuState (DeltaNet-2 matrices, Atomic Ball Attention rings, episodic keyframe centroids, and streaming Zephyr STFT overlap-add tails).
- **Target Files**: `include/wubu_model.h`, `src/wubu_model.c`, `src/wubu_audio.c`

#### `OMNI-118` — Optional Vulkan compute offload hook reusing WuBuZephyr's zephyr_vk.h
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: WuBuPreTrain is strictly CPU-only today, while WuBuZephyr already ships lightweight pure-C11 Vulkan SPIR-V compute shaders (zephyr_vk.h, zephyr_fft_spv.h, zephyr_radial_spv.h) for FFT and radial transforms.
- **Omni WuBu Solution**: Expose an optional compile-time `WUBU_USE_VULKAN` backend hook sharing WuBuZephyr's zero-framework Vulkan compute loader so FFT, Conv2D, and tiled GEMM accelerate seamlessly when a GPU is available while keeping CPU C11 as the exact reference.
- **Target Files**: `Makefile`, `include/wubu_tiling.h`, `src/wubu_audio.c`

#### `OMNI-119` — Per-modality live telemetry in checkpoints/sitrep.json & scripts/sitrep.sh
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: scripts/sitrep.sh reports only text train/val BPC, global tok/s, and text curvatures, hiding visual/Zephyr-audio/video loss, phase coherence, and modality mix throughput.
- **Omni WuBu Solution**: Extend sitrep.json and sitrep.sh with per-modality loss/BPC, Zephyr audio SNR/phase-R_bar, modality tok/s breakdown, and per-modality operating point sqrt(c_m)*rho.
- **Target Files**: `src/wubu_main.c`, `scripts/sitrep.sh`

#### `OMNI-120` — Deterministic ASan/UBSan/TSan & fuzz suite for all Omni media decoders & kernels
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Untrusted PNG/JPEG/WAV/Parquet binary inputs are a classic source of buffer overflows, integer wraps, and UB in C11 decoders if not fuzzed under sanitizers.
- **Omni WuBu Solution**: Add deterministic malformed-media fuzz tests (corrupt PNG inflate, bad Zephyr 'ZS' headers, zero-dim images, truncated WAVs) to tests/test_wubu_pretrain.c under ASan+UBSan+LSan+TSan.
- **Target Files**: `tests/test_wubu_pretrain.c`, `scripts/wubu_regression_eval.sh`

### `09_omni_evals_embodied_actions_safety` — Omni Evals, Embodied Actions & Multimodal Safety (15 gaps)

#### `OMNI-121` — Pure-stdlib Omni Intelligence Scorecard (MMMU, MathVista, Video-MME, AudioBench, OmniBench)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: scripts/eval_scorecard.py only evaluates 7 text-only benchmarks (ARC, HellaSwag, PIQA, MMLU-Redux, GSM8K, HumanEval) and cannot score vision, audio, video, or cross-modal reasoning.
- **Omni WuBu Solution**: Create scripts/eval_omni_scorecard.py streaming held-out slices of MMMU, MathVista/ChartQA, LibriSpeech/AudioBench, Video-MME, and OmniBench with Wilson 95% CIs and offline mini-probe fallbacks.
- **Target Files**: `scripts/eval_omni_scorecard.py`, `scripts/eval_scorecard.py`

#### `OMNI-122` — Automated WuBuZephyr EBU SQAM audio fidelity & phase-coherence regression gate
- **Modality**: `audio+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: scripts/wubu_regression_eval.sh has no audio quality gate to catch regressions in generated or reconstructed WuBuZephyr tiles.
- **Omni WuBu Solution**: Port WuBuZephyr's fidelity bench (SNR, worst-second segmental SNR, spectral convergence, per-basin SNR, transient lag, HF energy preservation on synthetic + SQAM probes) into a C11/stdlib regression gate.
- **Target Files**: `scripts/eval_omni_scorecard.py`, `scripts/wubu_regression_eval.sh`

#### `OMNI-123` — Modality Maturity Index (MMI) multi-modal fusion eval (arXiv:2608.26317)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Bimodal evals (text+image or text+audio) fail to verify whether an Omni model genuinely fuses 3+ simultaneous modalities (e.g., video + Zephyr audio + text) rather than shortcutting on text alone.
- **Omni WuBu Solution**: Add paired modality-ablation probes (full A+V+T vs V+T vs A+T vs T-only) to measure true cross-modal information gain and Modality Maturity Index.
- **Target Files**: `scripts/eval_omni_scorecard.py`

#### `OMNI-124` — Pure-C11/stdlib visual generation & OCR/chart fidelity probes (PSNR, SSIM, GenEval proxy)
- **Modality**: `vision` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no quantitative visual reconstruction or text-to-image alignment metrics to verify FSQ or Rectified-Flow image generation quality.
- **Omni WuBu Solution**: Implement pure-C11 PSNR, multi-scale SSIM, color-histogram earth-mover distance, and synthetic spatial-composition accuracy probes (object count, color, left/right placement) inside eval_omni_scorecard.py.
- **Target Files**: `scripts/eval_omni_scorecard.py`, `src/wubu_vision.c`

#### `OMNI-125` — Cross-modal hyperbolic retrieval & taxonomy entailment eval (R@1/R@5 + chi audit)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Nothing verifies whether text, image, and Zephyr-audio embeddings actually align in the shared Poincare ball or whether hyperbolic radial hierarchy beats shuffled-null controls.
- **Omni WuBu Solution**: Add Recall@1/5 cross-modal retrieval (text<->image, text<->Zephyr-audio) plus the 2026 operating-point diagnostic (sqrt(c)*rho > 2K and directed radial-depth lift above shuffle-null).
- **Target Files**: `scripts/eval_omni_scorecard.py`, `src/wubu_space.c`

#### `OMNI-126` — GUI / desktop / DOM screen-understanding & click/type action token stream (OmniActor style)
- **Modality**: `action+vision` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu has no unified action vocabulary for computer use (mouse move/click/drag, scroll, keystroke, DOM accessibility tree) interleaved with screen frames.
- **Omni WuBu Solution**: Define a compact pure-C11 GUI action grammar in include/wubu_action.h (<act_click x y>, <act_type>, <act_scroll>, <act_key>, <dom_node>) aligned with normalized 0..999 screen coordinates.
- **Target Files**: `include/wubu_action.h`, `src/wubu_action.c`

#### `OMNI-127` — Embodied robotics / VLA continuous motor-action chunking head
- **Modality**: `action+3d` | **Impact**: `med` | **Risk**: `med` | **Status**: `queued`
- **Gap in Current WuBu**: Discrete byte outputs suffer quantization jitter when controlling continuous 6-DoF / 7-DoF robot end-effectors, joint velocities, or game controllers.
- **Omni WuBu Solution**: Add a pure-C11 continuous action-chunking head (predicting H-step motor trajectories via 256-bin FAST/RT-style discrete tokens or rectified-flow continuous actions) inside src/wubu_action.c.
- **Target Files**: `include/wubu_action.h`, `src/wubu_action.c`

#### `OMNI-128` — Structured tool-call, code-execution & sensor-telemetry token framing
- **Modality**: `action+omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu cannot cleanly interleave external tool calls, sandboxed code outputs, or structured IMU/GPS/time-series sensor streams with perceptual inputs.
- **Omni WuBu Solution**: Add typed <tool_call>/<tool_result> and <sensor_ts> envelope tokens with schema-constrained decoding hooks so Omni WuBu acts as a grounded agent across digital and physical sensors.
- **Target Files**: `include/wubu_action.h`, `include/wubu_omni.h`, `src/wubu_action.c`

#### `OMNI-129` — Cross-modal hallucination & visual/audio grounding regression gate (POPE/AVHBench proxy)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Multimodal models frequently hallucinate objects or spoken words from language priors while ignoring the actual image or audio tile.
- **Omni WuBu Solution**: Add counterfactual image/audio swap tests (same text prompt with swapped visual/Zephyr input) to scripts/wubu_regression_eval.sh, failing the gate if output probability doesn't track the true sensory input.
- **Target Files**: `scripts/eval_omni_scorecard.py`, `scripts/wubu_regression_eval.sh`

#### `OMNI-130` — Real-time full-duplex latency & RTF (Real-Time Factor) benchmark harness
- **Modality**: `audio+video` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: wubu_bench.c measures only offline text tok/s, not end-to-end time-to-first-audio-frame (TTFA), Zephyr encode/decode latency, or video FPS real-time factor on CPU.
- **Omni WuBu Solution**: Extend src/wubu_bench.c with a streaming Omni latency harness measuring p50/p95 TTFA, Zephyr micro-tile round-trip ms, video frame ingest FPS, and duplex barge-in reaction time.
- **Target Files**: `include/wubu_bench.h`, `src/wubu_bench.c`

#### `OMNI-131` — Multimodal prompt-injection & typographic-attack hygiene gate
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Adversarial text rendered inside images, screenshots, or spoken audio can hijack an Omni model's tool/action stream if sensory inputs share privilege with system prompts.
- **Omni WuBu Solution**: Enforce explicit untrusted-modality privilege boundary tokens (<sensory_untrusted>..</sensory_untrusted>) and add typographic/audio prompt-injection test cases to wubu_regression_eval.sh.
- **Target Files**: `include/wubu_omni.h`, `scripts/wubu_regression_eval.sh`

#### `OMNI-132` — Multimodal PII, secret-in-screenshot & voice-biometric hygiene filter
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Current hygiene checks only scan text files for secrets/PII, missing API keys in code screenshots, personal faces/plates in web images, or private voice recordings.
- **Omni WuBu Solution**: Add pre-ingestion metadata/license allowlisting, OCR-secret regex checks on rendered code images, and opt-in voice-consent tagging in stream_omni_parquet.py.
- **Target Files**: `scripts/stream_omni_parquet.py`, `scripts/wubu_regression_eval.sh`

#### `OMNI-133` — Generated media provenance & imperceptible watermark metadata strip
- **Modality**: `vision+audio` | **Impact**: `low` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: Generated images and WuBuZephyr audio posters currently carry no cryptographic provenance tag distinguishing WuBu-synthesized media from real recordings.
- **Omni WuBu Solution**: Write an optional PNG `tEXt`/provenance chunk (and a dedicated flag bit in WuBuZephyr's 16px 'ZS' header strip) marking synthetic Omni WuBu outputs cleanly.
- **Target Files**: `src/wubu_vision.c`, `src/wubu_audio.c`

#### `OMNI-134` — Multi-modal 8-gram & visual/acoustic repetition-collapse (slop) detector
- **Modality**: `omni` | **Impact**: `med` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: WuBu's 8-gram slop gate only catches text repetition loops, missing stuck image patch loops, endless identical Zephyr audio columns, or repeating GUI click cycles.
- **Omni WuBu Solution**: Extend the slop detector to track discrete FSQ/RVQ token n-gram entropy, consecutive Zephyr column cosine similarity, and repeated action-loop detection during eval and --live inference.
- **Target Files**: `scripts/wubu_regression_eval.sh`, `src/wubu_main.c`

#### `OMNI-135` — End-to-end pure-C11 Omni smoke-test suite (Text + Image + Zephyr Audio + Video + Action)
- **Modality**: `omni` | **Impact**: `high` | **Risk**: `low` | **Status**: `queued`
- **Gap in Current WuBu**: tests/test_wubu_pretrain.c verifies only 1D byte-level text forward/backward/checkpointing; there is no unified end-to-end gate proving all modalities interoperate without NaNs, leaks, or gradient mismatch.
- **Omni WuBu Solution**: Add a deterministic finite-difference + round-trip Omni integration test in tests/test_wubu_pretrain.c exercising interleaved text bytes, RGB image patches, WuBuZephyr audio tiles (encode->train->generate->decode SNR check), video tubelets, and GUI action tokens under ASan+UBSan+LSan.
- **Target Files**: `tests/test_wubu_pretrain.c`, `scripts/wubu_regression_eval.sh`
