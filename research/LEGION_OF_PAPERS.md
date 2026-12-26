# WuBu Legion of Papers

Canonical high-impact papers absorbed directly into `~ WuBu ~` C11 architecture, math, optimizers, and training curriculum (full 250-paper Q4 2026 index in `research/Q4_2026_TOP250_WUBU_CATALOG.md`).

| Paper | ID / Link | Core Mechanism | WuBu Integration |
|---|---|---|---|
| **One Model to Loop Them All: Elastic Latent Recurrence for Language Models** (Ladhak et al., NVIDIA, Oct 2026) | [`arXiv:2610.12582`](https://arxiv.org/abs/2610.12582) | Zero 1-loop tax via adaptive-delta gated update, mixed-depth microbatches with 1-loop rank overrides ($p_1 \approx 1/3$), dual $(\tau_i=i/k, \kappa=k/K)$ zero-init AdaLN/FiLM+LoRA conditioning, delayed mixed-depth switch, MoE cross-loop route replay (`-11.7%`), and last-loop-only KV cache (Koi-4B / Dory2.0-4B: AA Index `18 -> 29`). | Blueprint: `docs/WUBU_NESTED_LOOP_ATOMICS_ELR.md`; Mother Seed ripper & C11 ELR engine in `code12` (`wubu_elastic_loop.h/.c`, `wubu_wizard_shard.h/.c`); recursive WuBu-looping-WuBus nested Poincaré ball atomics. |
| **Pixel: Tokens as RGB Images** (`@summerAI_O` / `Summer110622/Pixel`) | [`github.com/waefrebeorn/pixel-ref`](https://github.com/waefrebeorn/pixel-ref) | Unified RGB pixel representation across text, audio (`WuBuZephyr`), images, and video. | `include/wubu_canvas.h`, `src/wubu_omni.c`, `src/wubu_omni_unify.c` (credited to `@summerAI_O`). |
| **Byte Latent Transformer (BLT)** (Meta) | Dynamic entropy-driven byte patching | Variable-length entropy patches replacing fixed BPE tokenizers. | Merged in `code7` (`src/wubu_blt.c`, `wubu_model.c`, `wubu_main.c`). |
| **DeepSeek-V3 / R1 (MLA + MTP + GRPO)** | Multi-Head Latent Attention, Multi-Token Prediction, R1-Zero GRPO | Compressed latent KV cache, multi-token heads, pure-RL reasoning. | `src/wubu_model.c`, `src/wubu_rl.c`, `src/wubu_infer.c`. |
| **GradMax / Spectral Fisher-SVD Bidirectional Scaling** | Function-preserving live growth + spectral folding shrink | Exact `0.0` loss perturbation on atomic grow; `99.54%` spectral energy shrink. | `src/wubu_physics_scale.c`, `docs/PHYSICS_BOUNDED_SCALING.md`. |
| **Riemannian Muon + Hybrid Ball-SSM** | Tangent-space Newton-Schulz orthogonalized updates + 3:1 SSM/Attention | Faster hyperbolic convergence + `O(N)` long-context scaling. | `src/wubu_model.c` (`--opt riemann-muon`, `--ssm-layers 3:1`). |
