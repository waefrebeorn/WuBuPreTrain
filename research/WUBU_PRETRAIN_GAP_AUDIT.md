# WuBu Pretraining & Architecture Gap Audit

> **Scope**: Engineering audit of `WuBu` (`include/wubu_model.h`, `src/wubu_model.c`, `src/wubu_main.c`, `scripts/stream_parquet.py`, `scripts/wubu_daemon.sh`) against 2026 small-LM pretraining standards (target trajectory: beat `Qwen-smallest` → `E4B`), grounded in live Keenable research and `research/Q4_2026_TOP250_WUBU_CATALOG.md`.
> **Hard Rules**: Everything remains `WuBu` (zero versioned labels), zero hardcoded manifold/optimizer/schedule constants (all configurable via CLI/config and serialized in the self-describing KV + named-tensor `.wubu` format with warm-start partial loading).

---

## 1. Current Baseline Assessment (`ae02158`)

**What `WuBu` already has:**
- Pure C11 zero-dependency nested Product-of-Poincaré-Balls Möbius SSM (`H x B_{c_l}^{d_h}`) with `K=4` causal byte Conv1d stem, SwiGLU FFN, learnable per-shell curvatures `c_l`, and looped atomic recurrence (`--loops K`, `--loop-alpha`, `--stoch-loops`, `--contrastive-loop`).
- AVX2+FMA 4x8 Z-order tiled GEMM (`WuBuTiling`) + persistent pthread worker swarm (`WuBuHive`, `9,348 tok/s` single-core CPU on `base` 660K params).
- Self-describing typed KV + named-tensor `.wubu` checkpoint format with FNV-1a integrity check and warm-start partial loading.
- Zero-download bounded-RAM streaming engine (`--stream-stdin`) + programmatic daemon (`scripts/wubu_daemon.sh`) with FineWeb-Edu Parquet streaming + local replay interleaving.
- Conformal-aware hyperbolic tangent clipping (`wubu_hclip_tangent`) + Holographic Gradient Decomposition (`WuBuHoloGrad`).

**Critical pretraining gaps discovered in the audit:**
1. **Horizon-bound LR schedule**: `wubu_train` and `wubu_train_stream` only supported fixed-horizon `Warmup + Cosine`. Every daemon chunk decayed LR to `lr_min` and reset on the next chunk, causing sawtooth oscillation and preventing true endless pretraining with a clean final annealing phase.
2. **No logit explosion guard**: Pure cross-entropy over unbounded byte logits allows logit drift and softmax saturation over millions of streaming steps (no Z-loss).
3. **Sub-optimal 2D matrix optimizer**: Uniform AdamW across all parameter tensors ignores the spectral geometry of 2D hidden projection matrices (`w_in`, `w_decay`, `w_out`, `w_gate`, `w_up`, `w_down`). 2025–2026 pretraining literature (Keller Jordan Muon, Moonlight `2502.16982`, `2604.09967`, `2610.02705`, `2611.27077`) proves Newton-Schulz polar orthogonalization converges 1.5–2× faster on 2D hidden matrices while keeping AdamW for embeddings, output heads, 1D norms, conv stems, and Riemannian curvatures.
4. **No gradient accumulation or grad-norm telemetry**: Batch size was coupled directly to per-step micro-batch memory and worker count, with no `gnorm` visibility in training logs to diagnose spikes.
5. **Single-dataset Parquet streamer**: `scripts/stream_parquet.py` streamed only one Hugging Face dataset at a time (plus one local replay file), lacking weighted multi-dataset curriculum mixing (e.g., FineWeb-Edu + code + math + local replay) with per-source rolling row offsets.

---

## 2. Built Immediately in This Commit (`feat/pretrain-core-upgrades`)

| # | Upgrade | Implementation & Configurability | Verification Gate |
|---|---------|----------------------------------|-------------------|
| **1** | **WSD (Warmup-Stable-Decay) LR Schedule** | `wubu_lr_wsd()` in `src/wubu_opt.c`; `--lr-schedule wsd\|cosine`, `--warmup-frac`, `--decay-frac`, `--min-lr-ratio`, `--anneal`. Supports endless stable LR (`--decay-frac 0`) in continuous daemon mode plus explicit release annealing (`--anneal`). | Unit tests covering warmup ramp, flat stable plateau, cosine decay tail, and `--anneal` mode. |
| **2** | **Logit Z-Loss Regularization** | `z_loss * mean(lse^2)` in `seq_forward_backward_impl` with exact analytical gradient `dL/dz_v = 2 * z_loss * lse * p_v / T`; `--z-loss <f>` serialized in `.wubu` KV metadata; strictly excluded from pure-CE `--eval`. | Central finite-difference gradient check `< 1e-4` across weights & biases; `--eval` invariance check. |
| **3** | **Hybrid Muon (Newton-Schulz 5-Step) Optimizer** | `wubu_newton_schulz5()` in `src/wubu_opt.c` with configurable `--opt adamw\|muon`, `--muon-lr`, `--muon-beta`, `--ns-steps`, `--ns-a`, `--ns-b`, `--ns-c`. Applies Nesterov + 5-step polar orthogonalization to 2D hidden matrices (`w_in`, `w_decay`, `w_out`, `w_gate`, `w_up`, `w_down`) and Riemannian AdamW to `tok_emb`, `lm_head`, norms, convs, biases, and `c_raw`. Saves `opt.muon.*` named tensors in `.wubu`. | Orthogonality test (`\|\|X X^T - I\|\|_F` check), Muon step convergence, and `.wubu` save/load bit-exact round-trip. |
| **4** | **Gradient Accumulation + Global Grad-Norm Telemetry** | `--grad-accum <N>` using `batch_offset` in `HiveTrainCtx` for deterministic micro-batch equivalence; `gnorm` logged at every eval tick and stored in `WuBuTrainStats.last_grad_norm`. | Exact equivalence test: `--batch B --grad-accum 2` matches `--batch 2B --grad-accum 1` to `< 1e-5` across weights and loss. |
| **5** | **Multi-Dataset Weighted Parquet Streaming Curriculum** | `--mix` / `--mix-spec` / `--offsets-file` in `scripts/stream_parquet.py` + weighted `datasets` array and per-source `parquet_offsets` in `scripts/wubu_daemon.sh` / `checkpoints/loop_config.json`, with clean SIGPIPE handling. | Deterministic weighted mix & offset persistence dry-run verification. |
| **6** | **Long-Context Geodesic / RoPE Phase Scaling** | Exact hyperbolic isometry 2D phase rotation in `T_0 B_{c_l}^{d_h}` (`--rope-base`, `--ctx-scale`) in `seq_forward_backward_impl` and `wubu_step_token` (`WuBuState.pos`), serialized in `.wubu` KV metadata. | Central FD gradient check `< 1e-4`, exact `seq_logits` vs `step_token` streaming parity, and `> ctx_len` extrapolation test. |
| **7** | **Distributed `WuBuHive` Multi-Node TCP AllReduce** | Pure-C11 POSIX TCP `WuBuDistHive` in `include/wubu_hive.h` / `src/wubu_hive.c` (`wubu_dist_hive_allreduce_f64`, `wubu_dist_hive_bcast_f32`) wired via `--hive-peers`, `--hive-rank`, `--hive-world`. | Multi-process loopback TCP test proving exact gradient averaging and rank-0 weight broadcast sync across processes. |

---

## 3. Next Wave Roadmap (Ranked by ROI for `Qwen-smallest` → `E4B`)

### Wave 1 — Highest ROI (Throughput, Memory Stability & Continual Learning)
1. **Entropy-Driven Byte-to-Patch / H-Net Hierarchical Nesting on Poincaré Balls** *(3–4× CPU tok/s & effective context jump)*
   - **Why**: Raw UTF-8 byte sequences spend equal compute on predictable whitespace/ASCII suffixes and high-entropy code/math tokens. Dynamic byte-to-patch pooling (BLT / H-Net style) groups low-entropy byte spans into variable-length patches, processes patches in the deep nested Poincaré shells, and decodes back to bytes via a lightweight cross-attention/conv byte decoder.
   - **Pure-C11 Spec**: Add a tiny 1-layer byte entropy router (`d_byte=64`, `~25K` params) emitting boundary probability `p_b = sigmoid(w_b^T h_t)` with straight-through threshold `--patch-thresh` (configurable in `WuBuConfig`), pooling boundary-delimited spans via Einstein midpoint onto the parent Poincaré ball. Named tensors: `patch.router.*`, `patch.down.*`, `patch.up.*`.
2. **Multi-Token Prediction (MTP) Auxiliary Heads** *(Stronger byte-level planning & speculative decoding)*
   - **Why**: Next-byte prediction alone encourages myopic local n-gram fitting. Predicting bytes `t+1, t+2, ..., t+k` (`--mtp-k 4`, `--mtp-weight 0.3`) forces the Poincaré state to encode multi-byte word/subword structure and unlocks self-speculative decoding at inference.
   - **Pure-C11 Spec**: `k-1` lightweight sequential projection heads (`MTP_j.proj`, `D x D` + shared `lm_head`) trained with configurable `--mtp-weight` and excluded from primary `--eval` BPC.
3. **Stable Gated DeltaNet-2 / Associative Hyperbolic Memory (`2611.34051`)** *(Long-context recall & `max_bn2` stability)*
   - **Why**: Pure diagonal Möbius decay cannot selectively overwrite key-value slots in recurrent state, and long streaming horizons risk `max_bn2` boundary creep.
   - **Pure-C11 Spec**: Replace diagonal decay with a low-rank Householder/delta-rule state update `S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t v_t k_t^T` in the tangent space of `B_{c_l}^{d_h}` with spectral norm clamping (`--delta-beta-max`).
4. **DLER Dual-Logit Experience Replay (`2611.04885`) + Stale-Momentum Decay for Muon (`2612.10927`)** *(Zero catastrophic forgetting in endless daemon streaming)*
   - **Why**: Our earlier 400-step FineWeb stream dropped FineWeb BPC from `2.9357 → 2.5003` while overall val BPC regressed `1.9469 → 1.9997`. Keeping a lightweight EMA anchor logit distribution on replay batches (DLER) and decaying stale Muon momentum (`--muon-switch-decay`) at dataset switches eliminates recency bias.

### Wave 2 — Intelligence & Scaling to `E4B`
5. **MuonIO Norm-Aware Embedding/Head Descent (`2610.02705`) + Adaptive Second-Moment Muon (`2604.09967`)**: Extend Muon's geometric conditioning to `tok_emb` and `lm_head` with row/column norm-aware scaling, plus optional EMA weight averaging (Anytime Pretraining `2602.03702`).
6. **Zero-Shot 2026 Scorecard Eval Harness (`scripts/eval_scorecard.py` + C11 byte-likelihood scorer)**: Automated byte-level log-likelihood & generation evaluation on ARC-Easy, ARC-Challenge, HellaSwag, GSM8K, HumanEval, and MMLU-redux so every checkpoint is tracked directly against `Qwen-smallest` → `E4B` intelligence benchmarks, not only BPC.
7. **Adaptive Loop Halting (LEV `2610.20951`)**: Per-token learned halting gate so easy bytes exit at loop 1 while hard code/math bytes spend full `K=4` loops, preserving `>10k tok/s` throughput.
