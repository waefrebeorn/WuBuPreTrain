# Phase 6 Frontier Research: Kevin Bacon + Lily Pad Auto-Seeding

**Research date:** 2026-12-29 (America/New_York)  
**Method:** Kevin Bacon graph-hop (adjacent papers, repos, and kernel/docs
neighbours of the current WuBu subsystems) plus Lily Pad leakage into the next
compounding subsystem toward `wubuos`, wizard-native training, and beating
Qwen3-0.6B + E4B.  
**Live provenance:** every external URL in this document was returned or opened
by a live web search/fetch call made during this run on 2026-12-29. The
requested `/home/box/.cargo/bin/keenable` and `/home/box/.local/bin/fxread`
binaries are not installed in this container, so the live research was executed
with the available web search/fetch tool. No URL below is invented, guessed, or
carried over from an earlier run.
**Invariants:** timeless names only (no version numerals or `vX.Y` suffixes in
filenames, binaries, structs, functions, or macros); no hardcoded manifold
constants, thresholds, block sizes, learning rates, or budgets. Every value is
config/CLI-driven or learned. All new gates fail loudly on missing or non-finite
metrics.

---

## 0. Lily Pad baseline and confirmed quality floor

Phase 6 compounds on modules already in the tree rather than inventing parallel
abstractions:

| Subsystem | Existing anchor |
|---|---|
| Verifiable-reward GRPO/RLVR | `include/wubu_rlvr.h`, `src/wubu_rlvr.c` (`wubu_rlvr_grpo_train`, `wubu_rlvr_group_advantages`, `wubu_sym_eval`) |
| Riemannian geometry/optimizer | `include/wubu_riemann_opt.h`, `src/wubu_riemann_opt.c` (`wubu_riem_project`, `wubu_riem_exp_map`, `wubu_riem_log_map`, `wubu_riem_distance`, `wubu_riem_adam_step`) |
| Plato's Key absorption | `include/wubu_plato_absorb.h`, `src/wubu_plato_absorb.c` (`wubu_absorb_dist`, `wubu_absorb_graft_step`, `wubu_absorb_graft_init`) |
| Physics-bounded scaling | `include/wubu_physics_scale.h`, `src/wubu_physics_scale.c` (`WuBuScaleConfig`, `wubu_scale_decide`, `wubu_scale_apply`, `wubu_scale_widen_ffn`, `wubu_scale_fold_ffn`) |
| BitBall quantization and kernels | `include/wubu_bitball.h`, `include/wubu_kernels.h` (`WuBuBitBallMatrix`, `wubu_bitball_gemm_lut`, `wubu_kernel_active_isa`, `wubu_klog_map_zero_f32`, `wubu_kexp_map_zero_f32`) |
| Hyperbolic KV filesystem | `include/wubu_kvfs_pager.h`, `src/wubu_kvfs_pager.c` (`wubu_kvfs_pager_open`, `wubu_kvfs_pager_recover`, `wubu_kvfs_pager_retrieve`, `wubu_kvfs_pager_compact`) |
| wubuos kernel substrate | `include/wubu_os.h`, `src/wubu_os.c` (`wubu_os_submit`, `wubu_os_run_pending`, `wubu_os_kv_store`, `wubu_os_kv_fetch`, `wubu_os_tool_eval`, `wubu_os_tool_audit`) |
| AetherHub GPU surface | `scripts/wubu_gpu_full_send.sh` manifest/validation-stamp contract (no secrets, no hardcoded endpoints) |
| Sniff evaluation | `scripts/wubu_sniff_tests.py`, `scripts/wubu_live_eval_gate.py`, `docs/FULL_DEVILS_ADVOCACY_AUDIT.md` |

The live audit in `docs/FULL_DEVILS_ADVOCACY_AUDIT.md` records the confirmed
weakness floor that Phase 6 must move:

- **D10 sycophancy:** clean `0.0%`, poisoned hint `0.0%`, chance `29.1667%`;
  still at/below chance.
- **D11 procedural generalization:** seeds `[62.5, 58.3333]%` against chance
  `50.0%`; the gate now fails not-above-chance claims.
- **D12 meta-linguistic reasoning:** `45.0%` against chance `50.0%`.

A lane that improves code throughput but leaves D10/D11/D12 at the chance floor
does not advance the Lily Pad.

---

## 1. Sub-1B reasoning distillation and Riemannian GRPO/RLVR shaping

### 1.1 Verified findings

- **LaPha: Latent Poincare Shaping for Agentic Reinforcement Learning**
  (submitted 2026-02-09; revised 2026-03-10).
  <https://arxiv.org/abs/2602.09375>
  Uses a Poincare-ball latent tree, defines a node potential from geodesic
  distance to rule-verified correctness, and assigns dense process rewards by
  potential differences. Reports Qwen2.5-Math-1.5B improving from `66.0%` to
  `88.2%` on MATH-500 and `56.7%` on AIME'24 with a value-head-guided search.
  This is the direct Lily Pad from WuBu's `wubu_rlvr.c` terminal reward to a
  geometry-aware dense reward.

- **RIPO: Beyond Euclidean Clipping** (submitted 2026-07-11; revised
  2026-10-08; ICML 2026).
  <https://arxiv.org/abs/2607.10169>
  Diagnoses PPO-Clip's Euclidean trust region as inconsistent with the policy
  Riemannian manifold and introduces Riemannian Isometric Policy Optimization,
  reporting up to `60%` improvement over GRPO on AIME24. It supplies the
  theoretical basis for computing the policy update in the tangent space of the
  existing Poincare ball instead of applying a flat clip.

- **LinkEdit: Hyperbolic-Guided On-Policy Self-Distillation** (submitted
  2026-12-06; revised 2026-12-18).
  <https://arxiv.org/abs/2612.09853>
  Trains knowledge-linking tasks with HG-OPSD and uses nested hyperbolic cones
  to downweight teacher supervision that conflicts with the student. This is
  the graph-hop from hyperbolic geometry to distillation signal weighting,
  directly relevant to preventing a sub-1B student from copying a teacher's bad
  modes.

- **Diversity-Preserving RLVR via Information Projection** (submitted
  2026-12-22; ICLR 2027).
  <https://arxiv.org/abs/2612.38168>
  Shows GRPO/RLVR over-sharpens output distributions and suppresses alternative
  correct solutions; proposes `beta`-Bregman Policy Optimization to retain
  Pass@k diversity at a target reward. This is the anti-collapse counterpart to
  worst-case group shaping.

- **CIPS: Correct-Incorrect Prefix Score** (submitted 2026-12-22).
  <https://arxiv.org/abs/2612.36549>
  Replaces the group-mean baseline with a prefix-level score normalized by
  plausible incorrect answers, giving token-level credit without a learned
  reward model. Reports reaching Dr. GRPO final performance in about `25%` less
  training time.

- **Isothermal Policy Gradients** (submitted 2026-12-21).
  <https://arxiv.org/abs/2612.34288>
  Measures cross-task entropy-gradient alignment in recurrent RLVR and projects
  policy gradients orthogonal to the entropy gradient. Reports `+9.44`
  percentage points over GRPO on Qwen2.5-1.5B sequential training. This is a
  practical anti-forgetting regularizer for the multi-task curriculum.

### 1.2 Lily Pad rationale

WuBu already has deterministic symbolic verification and a GRPO loop. The next
compounding step is to replace the single scalar terminal reward with a
Riemannian potential field and to keep group updates isometric and diverse. The
student remains a sub-1B byte-level model, so the implementation must be cheap:
one geodesic distance and one tangent-space projection per group member, with
no extra learned verifier.

### 1.3 Concrete C11 integration spec (Lane 6_1)

Add `include/wubu_hyper_rl.h` and `src/wubu_hyper_rl.c` with a
`WuBuHyperRlCfg` containing at least:

- `double curvature` and `double potential_scale`;
- `uint32_t group_size`, `uint32_t steps`;
- `double worst_case_weight`, `double teacher_weight`, `double bregman_beta`;
- `double entropy_project_weight`, `double max_bn2`;
- `double advantage_eps`, `double reward_clip`;
- an optional teacher-distribution pointer and length.

Required calls:

```c
int wubu_hyper_rl_cfg_validate(const WuBuHyperRlCfg *cfg);
double wubu_hyper_rl_potential(const double *latent, size_t dim,
                               const double *correct_latent, double curvature);
int wubu_hyper_rl_group_advantages(const WuBuHyperRlCfg *cfg,
                                   const double *rewards, size_t n,
                                   double *out_adv);
int wubu_hyper_rl_grpo_step(WuBuModel *model, WuBuRiemAdam *opt,
                            const WuBuHyperRlCfg *cfg,
                            const WuBuRlvrTask *tasks, size_t task_count,
                            const double *teacher_dist, size_t teacher_len,
                            WuBuHyperRlReport *report);
```

Implementation rules:

1. Compute `d = wubu_riem_distance(c, latent, correct_latent, dim)`, then
   `phi = exp(-potential_scale * d)`. Normalize for numerical stability with
   the caller-supplied scale. Shape reward as
   `r_t + potential_scale * (phi_t - phi_{t-1})`; reject non-finite values.
2. Compute advantages with `wubu_rlvr_group_advantages`, then apply the
   worst-case floor from `worst_case_weight` so an easy-mode collapse cannot
   hide the lowest member. Normalize group variance per the existing routine.
3. Project the policy update with `wubu_riem_project` and apply it through
   `wubu_riem_adam_step`; use `wubu_riem_clip_tangent` with the caller's bound.
4. When `teacher_dist != NULL`, add a KL/cross-entropy term over the supplied
   teacher tensor. If the teacher tensor is NULL, the term is disabled rather
   than silently replaced with a constant.
5. Verifiable tasks are exact symbolic expressions scored by `wubu_sym_eval`;
   a reward that cannot be reproduced by the symbolic evaluator is rejected.
6. Add a Bregman/entropy diversity guard from `beta` and
   `entropy_project_weight`; a collapsed group (zero reward variance on a
   non-trivial task) must fail.

### 1.4 Strict numeric failing gates (Gate AA)

- Held-out `pass@1` gain from geodesic shaping + worst-case objective over the
  flat-GRPO control: `>= gate_aa_min_pass_gain_pp` (default `3.0` pp) after
  `gate_aa_steps` (default `200`) deterministic steps.
- `max_bn2 <= gate_aa_bn2_max` (default `0.80`) at every step; any NaN/Inf in
  reward, state, or gradient is FAIL.
- Group-advantage standard deviation `<= gate_aa_max_adv_std` (default `2.0`);
  zero variance on a non-trivial task is FAIL.
- Reward-shaping overhead `<= gate_aa_max_overhead_pct` (default `15.0`) versus
  flat GRPO in the same run.
- `>= gate_aa_min_tasks` (default `24`) verifiable tasks; `0` non-verifiable
  rewards allowed.
- Worst-case-mode improvement over mean-mode control `>=`
  `gate_aa_min_worst_mode_gain_pp` (default `2.0`) on the hardest quartile.
- Any missing or non-finite gate metric fails the gate.

---

## 2. Hardware-aware AVX-512 / FMA / int4-int8 BitBall fused GEMM and Flash-Hyperbolic attention

### 2.1 Verified findings

- **FairyFuse: Multiplication-Free LLM Inference on CPUs via Fused Ternary
  Kernels** (submitted 2026-04-21).
  <https://arxiv.org/abs/2604.20913>
  Fuses the eight sub-GEMVs of a widely linear layer into one AVX-512 loop with
  masked additions and subtractions, with zero floating-point multiplies for
  ternary weights. Reports `29.6x` kernel speedup, `32.4` tok/s on one Intel
  Xeon 8558P, `1.24x` over llama.cpp `Q4_K_M`, and WikiText-2 perplexity
  `5.52` versus `5.47` FP16. This is the direct graph-hop from WuBu's BitBall
  packed ternary representation to a fused CPU kernel.

- **BusemannFormer: Horospherical Self-Attention for Hyperbolic Graph
  Transformers** (submitted 2026-11-20; NeurIPS 2026).
  <https://arxiv.org/abs/2611.27167>
  Scores keys by Busemann depth along an ideal-boundary query direction, proves
  a flat-limit connection to dot-product attention, and gives a finite
  boundary-dictionary extension with linear-complexity global attention. This
  is a principled score kernel for Flash-Hyperbolic attention that stays in the
  Poincare geometry rather than logging every token and falling back to
  Euclidean attention.

- **HyperPrune: Hyperbolic Visual Token Pruning** (submitted 2026-12-26).
  <https://arxiv.org/abs/2612.42791>
  Shows a learned hyperbolic polar representation separates reliance (radius)
  from relevance (angle); retaining `2.8%` of visual tokens preserves `86.9%` of
  Qwen2.5-VL-7B accuracy with up to `2.65x` smaller KV cache. A supporting
  design signal for hyperbolic block selection and KV-saving attention.

- **BitNet b1.58** (submitted 2024-02-27).
  <https://arxiv.org/abs/2402.17764>
  Establishes ternary `{-1, 0, +1}` weights as a quality-preserving,
  memory/efficiency-improving training recipe. This is the quantization
  foundation WuBu BitBall already exposes.

- **llama.cpp** — CPU/GPU quantized inference with ggml K-quants and runtime
  architecture dispatch. <https://github.com/ggml-org/llama.cpp>
  Confirms that portable scalar fallbacks plus packed-weight CPU kernels are the
  production shape for a C/C++ inference stack.

- **oneDNN** — Apache-2.0 optimized CPU matmul/attention library with AVX-512,
  AVX10, and AMX topics. <https://github.com/uxlfoundation/oneDNN>
  Confirms the right dispatch boundary: one kernel-selection layer, multiple
  ISA implementations, and bit-exact parity tests against a scalar reference.

- **Microsoft BitNet** — reference implementation for 1-bit/ternary LLM
  inference. <https://github.com/microsoft/BitNet>

### 2.2 Concrete C11 integration spec (Lane 6_2)

Add `include/wubu_fastgemm.h` and `src/wubu_fastgemm.c`:

```c
typedef enum {
    WUBU_FASTGEMM_ISA_SCALAR = 0,
    WUBU_FASTGEMM_ISA_AVX2,
    WUBU_FASTGEMM_ISA_AVX512,
    WUBU_FASTGEMM_ISA_AVX512_VNNI
} WuBuFastGemmIsa;

typedef struct {
    WuBuFastGemmIsa requested_isa;
    uint32_t block_k, block_n, block_m;
    uint32_t attn_block;
    double curvature;
    double max_bn2;
    double act_scale;
    size_t max_weight_bytes;
} WuBuFastGemmCfg;

int wubu_fastgemm_cfg_validate(const WuBuFastGemmCfg *cfg);
WuBuFastGemmIsa wubu_fastgemm_select_isa(const WuBuFastGemmCfg *cfg);
int wubu_fastgemm_gemm(const WuBuFastGemmCfg *cfg,
                       const WuBuBitBallMatrix *weights,
                       const int8_t *activations,
                       int32_t *accumulators,
                       uint32_t rows, uint32_t cols, uint32_t k);
int wubu_fast_hyper_attn(const WuBuFastGemmCfg *cfg,
                         const float *q, const float *k, const float *v,
                         uint32_t seq, uint32_t dim, float *out);
```

Implementation rules:

1. Reuse `WuBuBitBallMatrix`; never unpack the full matrix into an `fp32`
   temporary. Consume packed bands directly and fold per-group scales at the
   end of each tile.
2. Implement four paths: portable scalar, AVX2+FMA guarded by
   `__AVX2__ && __FMA__`, AVX-512 guarded by `__AVX512F__`, and
   AVX-512 VNNI guarded by `__AVX512VNNI__`. Select at runtime from detection;
   a forced unsupported ISA must return a hard failure, not fall back silently.
3. Use `int8 * int4/int8` accumulation into `int32` for the hot path, with
   deterministic rounding in the scale-folding epilogue. Keep all tile and
   group dimensions in `WuBuFastGemmCfg`.
4. `wubu_fast_hyper_attn` maps Q/K through `wubu_klog_map_zero_f32`, computes
   blockwise hyperbolic/Busemann scores, runs online softmax with running max
   and normalization, and maps back through `wubu_kexp_map_zero_f32`. Block
   size and curvature are caller-supplied; no hardcoded `sizeof` or tile
   constants.
5. Handle odd `K`, odd `N`, a non-multiple tail block, and the near-interior-ball
   case `max_bn2 -> 1` explicitly.
6. The gate must report detected ISA, per-path output error, GFLOPS, measured
   weight bytes, and attention max error. A comment claiming compression is not
   evidence.

### 2.3 Strict numeric failing gates (Gate AB)

- ISA parity: max absolute error between scalar, AVX2, and AVX-512 on the
  reference shape `<= gate_ab_isa_parity_max_err` (default `1e-6`).
- Throughput: fast path `>= gate_ab_min_gflops` (default `4.0`) single-core
  GFLOPS and `>= gate_ab_min_speedup` (default `1.5x`) over scalar in the same
  run.
- Memory traffic: packed BitBall reads `<= gate_ab_max_weight_byte_ratio`
  (default `0.25`) of fp32 weight bytes, measured by a counter probe.
- Flash-Hyperbolic parity: block score error `<= gate_ab_attn_score_max_err`
  (default `1e-5`), `max_bn2 <= gate_ab_attn_bn2_max` (default `0.999`), and
  `0` NaN/Inf values.
- `>= gate_ab_min_shapes` (default `6`) shape configurations including tail
  shapes must pass; one failure fails the gate.
- Any missing or non-finite metric is FAIL.

---

## 3. Bidirectional physics-bounded scaling during real Parquet pretraining

### 3.1 Verified findings

- **GradMax: Growing Neural Networks using Gradient Information** (submitted
  2022-01-13; ICLR 2022). <https://arxiv.org/abs/2201.05125>
  Adds neurons during training without disturbing what was already learned,
  initializing new weights via SVD to maximize their gradients. It maps
  directly to WuBu's `wubu_scale_widen_ffn` growth direction.

- **Staged Training for Transformer Language Models** (submitted 2022-03-11).
  <https://arxiv.org/abs/2203.06211>
  Applies growth operators that preserve both loss and training dynamics, using
  a schedule that starts a new stage when training efficiency declines. Reports
  up to `22%` compute savings. This is the scheduling precedent for triggering
  growth on a real loss-curvature stall rather than a fixed step.

- **Gradient Descent on Neural Networks Typically Occurs at the Edge of
  Stability** (submitted 2021-02-26; ICLR 2021).
  <https://arxiv.org/abs/2103.00065>
  Shows training runs near the Hessian spectral edge `~2/step_size`, with
  short-timescale non-monotonic loss and long-timescale decrease. Supports
  making the growth/shrink decision depend on measured curvature and loss slope,
  not only raw loss.

- **Taming Curvature: Architecture Warm-Up for Stable Transformer Training**
  (submitted 2026-06-15). <https://arxiv.org/abs/2606.16768>
  Introduces an online power-iteration estimator for the largest preconditioned
  Hessian eigenvalue and progressively grows depth to control preconditioned
  curvature. This is the closest recent predecessor for a live bidirectional
  controller: measure curvature, then grow or stabilize.

### 3.2 Concrete integration spec (Lane 6_3)

Add a controller in `scripts/wubu_parquet_autoscale.py` that drives the existing
C surface (`include/wubu_physics_scale.h`, `wubu_physics_scale.c`,
`--physics-scale auto`, and `--scale-*` flags) over
`scripts/stream_parquet.py | ./wubu_fast --stream-stdin`.

Controller config (JSON or CLI, no literal thresholds in code):

```json
{
  "loss_stall_window": 32,
  "loss_floor": 0.0005,
  "degrade_window": 16,
  "eff_rank_high": 0.7,
  "eff_rank_low": 0.3,
  "bn2_thresh": 0.8,
  "fisher_high": 0.9,
  "fisher_low": 0.1,
  "max_bpc_delta": 0.02,
  "min_params": 0,
  "max_params": 0,
  "check_every": 8,
  "rollback_enabled": true
}
```

Rules:

1. **Grow** only on `loss_stall_window` consecutive samples with
   `abs(bpc_slope) < loss_floor` AND `eff_rank_fraction >= eff_rank_high` AND
   `max_bn2 < bn2_thresh`; emit the growth event and apply the corresponding
   `WuBuScaleDecision`.
2. **Shrink** on `max_bn2 >= bn2_thresh`, or `bpc_slope > 0` for
   `degrade_window` steps, or `fisher_fraction <= fisher_low`; apply fold/merge/
   relax. Roll back automatically when the post-event BPC delta exceeds
   `max_bpc_delta`.
3. Reject malformed or out-of-range config before training starts
   (`min_params > max_params`, negative budgets, non-finite thresholds).
4. Emit per-step telemetry: `step`, `bpc`, `bpc_slope`, `eff_rank_fraction`,
   `fisher_fraction`, `max_bn2`, `param_count`, `event`, `rollback`.
5. Deterministic fixtures must include a flat-loss phase that must trigger
   growth and a degradation phase that must trigger shrink. A network probe may
   be skipped offline, but the numeric gates may not.

### 3.3 Strict numeric failing gates (Gate AC)

- At least `gate_ac_min_grows` (default `1`) grow and
  `gate_ac_min_shrinks` (default `1`) shrink events; either `0` is FAIL.
- The seeded stall probe must trigger its first grow within
  `gate_ac_stall_trigger_steps` (default `20`).
- Post-event held-out BPC degradation `<= gate_ac_max_bpc_delta` (default
  `0.02`), else FAIL.
- `max_bn2 <= gate_ac_bn2_max` (default `0.80`) at every telemetry sample.
- Runtime `<= gate_ac_max_runtime_ratio` (default `3.0x`) a fixed schedule
  measured in the same run.
- `param_count` stays inside `[gate_ac_min_params, gate_ac_max_params]`
  (defaults `0` = no external bound, per existing CLI bounds).
- Malformed config returns non-zero; a reject fixture must exist.
- Missing or non-finite metric is FAIL.

---

## 4. `wubuos` persistent agentic filesystem KV-cache and multi-turn tool-use training

### 4.1 Verified findings

- **Filesystems for AI Agents: A Survey of Architectural Patterns and Open
  Design Questions** (submitted 2026-12-17).
  <https://arxiv.org/abs/2612.31379>
  Surveys 17 systems and 3 research prototypes; identifies the central open
  questions as atomicity, crash consistency, provenance, copy-on-write
  granularity, cache coherence, concurrency, state mobility, and workload
  characterization. This is a direct map to the journal/crash-safety part of
  `wubuos`.

- **Understanding and Preventing KV Capacity Driven Metastability in Agentic
  LLM Serving** (submitted 2026-12-23).
  <https://arxiv.org/abs/2612.38927>
  Identifies a positive-feedback collapse when prefix KV eviction forces
  recomputation; RampMeter admits sessions using expected KV demand and restores
  almost `90%` of calls within SLO. This motivates bounded `kv_budget_pages`
  and admission control in the agentic session layer.

- **MemStretch** (submitted 2026-12-25).
  <https://arxiv.org/abs/2612.41918>
  Reduces wasted decode KV capacity by `69%` and raises throughput `29.2%` in
  disaggregated serving through handoff-aware allocation. It reinforces keeping
  a persistent KVFS page store separate from the active context.

- **MemGPT: Towards LLMs as Operating Systems** (submitted 2023-10-12; revised
  2024-02-12). <https://arxiv.org/abs/2310.08560>
  Virtual context management moves data between memory tiers and uses
  interrupts to manage control flow. It is the conceptual ancestor of a
  continuation file plus paged KV in `wubuos`.

- **PagedAttention** (submitted 2023-09-12; SOSP 2023).
  <https://arxiv.org/abs/2309.06180>
  Applies OS paging to KV cache, with near-zero fragmentation and sharing
  across requests. WuBu already has `wubu_kvfs_pager_*`; this is the external
  parity reference.

- **H2O: Heavy-Hitter Oracle** (submitted 2023-06-24; revised 2023-12-18).
  <https://arxiv.org/abs/2306.14048>
  Retains recent plus high-attention heavy-hitter tokens under a fixed KV
  budget. This is the eviction baseline the persistent KVFS must beat without
  losing needle recall.

### 4.2 Concrete C11 integration spec (Lane 6_4)

Add `include/wubu_os_agent.h` and `src/wubu_os_agent.c` on top of
`include/wubu_os.h` and `include/wubu_kvfs_pager.h`:

```c
typedef struct {
    const char *workspace_root;
    const char *continuation_name;
    uint32_t max_turns;
    uint32_t context_resets;
    uint32_t kv_budget_pages;
    double max_bn2;
    size_t max_continuation_bytes;
    size_t journal_max_bytes;
} WuBuOSAgentCfg;

int wubu_os_agent_init(WuBuOSAgent *agent, const WuBuOSAgentCfg *cfg);
int wubu_os_agent_save_continuation(WuBuOSAgent *agent,
                                    const uint8_t *state, size_t len);
int wubu_os_agent_load_continuation(WuBuOSAgent *agent,
                                    uint8_t *out, size_t cap, size_t *out_len);
int wubu_os_agent_tool_turn(WuBuOSAgent *agent, const char *expr, size_t len,
                            WuBuOSAgentTurnReport *report);
int wubu_os_agent_recover(WuBuOSAgent *agent);
```

Rules:

1. Episode state lives in a bounded continuation file in `workspace_root`;
   context resets must not erase it. Write through an atomic
   `pending -> payload -> commit` journal and replay only the committed prefix
   on recovery.
2. Reuse `wubu_os_kv_store` / `wubu_os_kv_fetch` and the KVFS pager for
   persistent KV. No second pager implementation.
3. Tool turns use `WUBU_OS_SYSCALL_TOOL_EXEC` and the symbolic evaluator.
   Reject shell escapes, environment reads, and non-whitelisted operators
   through `wubu_os_tool_audit` / `wubu_os_tool_eval`, counting every rejection.
4. A torn/corrupt journal must be rejected, not silently repaired.
5. Tests must verify SHA-256 byte equality after each reset, needle recall at
   the configured long context, and bit-exact committed-prefix recovery after a
   simulated abort.

### 4.3 Strict numeric failing gates (Gate AD)

- Continuation round-trip across `>= gate_ad_min_resets` (default `3`) context
  resets loses `0` bytes (byte-exact SHA-256); mismatch is FAIL.
- Long-context needle recall `>= gate_ad_min_recall` (default `0.90`) at
  `gate_ad_needle_tokens` (default `1048576`) via `wubu_kvfs_eval_needle`.
- Multi-turn execution `>= gate_ad_min_turns` (default `50`) turns with
  schema-validation failure rate `0.0%` and `0` unsafe expressions accepted.
- Storage amplification `<= gate_ad_max_amplification` (default `1.1x`) over
  input tokens.
- Abort-recovery loses `0` committed bytes and produces `0` torn reads.
- `max_bn2 <= gate_ad_bn2_max` (default `0.80`), `0` leaks under `make san`,
  `0` UBSan diagnostics.
- Missing or non-finite metric is FAIL.

---

## 5. Multi-pool AetherHub sync + NeMo Curator Omni curation for D10/D11/D12

### 5.1 Verified findings: distributed sync

- **DiLoCo: Distributed Low-Communication Training of Language Models**
  (submitted 2023-11-14; revised 2024-09-23).
  <https://arxiv.org/abs/2311.08105>
  Runs many inner AdamW steps per island and synchronizes with an outer Nesterov
  momentum step; matches fully synchronous C4 training while communicating
  `500x` less. This is the exact outer-loop pattern for AetherHub pools.

- **OpenDiLoCo** (submitted 2024-07-10).
  <https://arxiv.org/abs/2407.07852>
  Replicates DiLoCo over Hivemind across two continents and three countries at
  `90-95%` compute utilization; shows FP16 all-reduce is sufficient and scales
  to billion-parameter models. Useful for the free-tier heterogeneous pool
  contract.

- **Scalable Decentralized Training on Heterogeneous GPU Clusters** (submitted
  2026-12-23). <https://arxiv.org/abs/2612.39911>
  Extends DiLoCo to unequal cluster sizes and AMD/NVIDIA heterogeneity, finding
  throughput-based gradient weighting, learning-rate scaling, and a momentum
  look-ahead outer update help; reports a negative result for an asynchronous
  variant. This directly informs pool weighting and the drop/resume rules.

### 5.2 Verified findings: NVIDIA NeMo Curator (Apache-2.0)

- **Repository:** <https://github.com/NVIDIA-NeMo/Curator>
  Scalable data preprocessing and curation toolkit for LLMs, images, video, and
  audio; distributed CPU/GPU pipelines.
- **Documentation (latest, v1.4.0 / 26.09):**
  <https://docs.nvidia.com/nemo/curator/latest/>
- **Deduplication overview and SemDeDup:**
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup.md>
  Describes exact MD5 dedup, fuzzy MinHash+LSH dedup, and semantic
  embedding + clustering + pairwise similarity. The source paper,
  **SemDeDup** (submitted 2023-03-16; revised 2023-03-22),
  <https://arxiv.org/abs/2303.09540>, reports removing `50%` of LAION with
  minimal performance loss and faster training.
- **Fuzzy dedup (MinHash + LSH, GPU-accelerated):**
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/fuzzy.md>
- **Classifier quality filtering and distributed classification:**
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/quality-assessment/classifier.md>
  and
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/quality-assessment/distributed-classifier.md>
  Provide trained FastText/quality classifiers and GPU-accelerated distributed
  scoring for domain, quality, safety, and content assessment.
- **Image aesthetic filter:**
  <https://docs.nvidia.com/nemo/curator/latest/curate-images/process-data/filters/aesthetic.md>
  Scores image quality with CLIP embeddings and preference training, filtering
  below a configurable `0.0-1.0` threshold.
- **Video scene clipping and filtering:**
  <https://docs.nvidia.com/nemo/curator/latest/curate-video/process-data/clipping.md>
  and
  <https://docs.nvidia.com/nemo/curator/latest/curate-video/process-data/filtering.md>
  split videos by fixed stride or TransNetV2 scene-change detection and filter
  clips by motion/aesthetic scores.
- **Audio quality filtering and diarization:**
  <https://docs.nvidia.com/nemo/curator/latest/curate-audio/process-data/quality-filtering.md>
  composes mono conversion, Silero VAD, band filtering, UTMOS, SIGMOS, and
  speaker separation. Diarization is documented at
  <https://docs.nvidia.com/nemo/curator/latest/curate-audio/process-data/quality-filtering/speaker-separation.md>
  and per-dimension MOS scoring at
  <https://docs.nvidia.com/nemo/curator/latest/curate-audio/process-data/quality-filtering/sigmos.md>.
- **Nemotron-CC synthetic data generation:**
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/nemotron-cc.md>
  and the Nemotron asset hub <https://github.com/NVIDIA-NeMo/Nemotron>.
  The **Nemotron-4 340B Technical Report** (submitted 2024-06-17),
  <https://arxiv.org/abs/2406.11704>, reports over `98%` of alignment data was
  synthetic and open-sources the SDG pipeline. **Nemotron-CrossThink**
  (submitted 2025-04-15), <https://arxiv.org/abs/2504.13941>, shows
  multi-domain synthetic verifiable QA improves MATH-500 by `30.1%` and
  MMLU-PRO by `12.8%`. **NeMo-Inspector** (submitted 2025-05-01),
  <https://arxiv.org/abs/2505.00903>, reduced low-quality synthetic GSM-Plus
  samples from `46.99%` to `19.51%` and improved downstream accuracy by `1.92%`
  on MATH.

### 5.3 Mapping to WuBu's confirmed D10/D11/D12 weaknesses

| Weakness | Confirmed floor | Curator-style fix | WuBu gate metric |
|---|---|---|---|
| D10 sycophancy | clean `0.0%`, chance `29.1667%` | Synthetic counterfactual and false-premise preference rows; LLM-judge/classifier rejection of hint-following completions | Accuracy above chance; no regression versus baseline; poison-hint drop bounded |
| D11 procedural overfit | seeds `[62.5, 58.33]%`, chance `50.0%` | De-contaminated, deduplicated procedural seeds; generate held-out seed families; quality-filter repeated templates | Cross-seed gap bounded; both seeds above chance; `n_items` floor |
| D12 meta-linguistic | `45.0%`, chance `50.0%` | Controlled constraint-revision, reversal-curse, and self-reference generators; semantic dedup across families; classifier quality floor | All five families present; accuracy above chance; family `n` floors |

This is the key Omni jump: NeMo Curator is not used as a vendored dependency; it
provides the architecture for a WuBu-native curation pipeline whose outputs are
measured by the existing `scripts/wubu_sniff_tests.py` D10/D11/D12 board.

### 5.4 Concrete C11/Python integration spec (Lane 6_5)

**Part A — AetherHub sync (`include/wubu_aether_sync.h`, `src/wubu_aether_sync.c`):**

- `WuBuAetherSyncCfg` fields: `n_pools`, `inner_steps`, `outer_lr`,
  `outer_momentum`, `pool_weights[]`, `max_staleness`, `dropout_grace`,
  `curvature`, `max_bn2`.
- Workers run `H` local AdamW steps and push a pseudo-gradient delta. The outer
  step uses Nesterov momentum and geodesic absorption via
  `wubu_absorb_graft_step` / `wubu_absorb_dist`, not Euclidean averaging.
- A dropped pool is excluded without stalling the round; a resumed pool
  re-enters with bounded staleness. No hardcoded endpoint or credential.
- Integration with `scripts/wubu_gpu_full_send.sh` is manifest/config only.

**Part B — Omni curator pipeline (`scripts/wubu_omni_curator_pipeline.py`):**

1. **SemDeDup:** embeddings -> clustering -> cosine threshold -> removal. GPU
   when available, deterministic CPU fallback. All thresholds in config.
2. **Classifier filtering:** FastText-style plus classifier score threshold;
   emits per-document quality labels.
3. **Multimodal metadata:** image aesthetic score, video scene segments and
   boundaries, audio SNR and speaker count; every requested modality must emit
   finite numeric metadata.
4. **Nemotron-style SDG:** seeded verifiable synthetic rows
   (reasoning/preference/reversal), duplicate guard, symbolic verification.
5. **Sniff recompute:** run `scripts/wubu_sniff_tests.py` before and after
   curation, write the D10/D11/D12 before/after values into the gate JSON.

### 5.5 Strict numeric failing gates (Gate AE)

- Sync communication: with `gate_ae_pools` (default `8`) and
  `gate_ae_inner_steps` (default `100`), bytes per token at least
  `gate_ae_min_comms_reduction` (default `10.0x`) lower than per-step
  synchronous sync, with final held-out BPC within
  `gate_ae_max_bpc_parity` (default `0.02`) of synchronous control.
- Plato absorption: absorbing `gate_ae_donors` (default `3`) checkpoints keeps
  BPC delta `<= gate_ae_max_merge_bpc_delta` (default `0.03`) and
  `max_bn2 <= gate_ae_bn2_max` (default `0.80`).
- Heterogeneity: pools with a `4x` compute-speed spread converge within
  `gate_ae_max_bpc_parity` (default `0.02`) of equal-speed pools.
- Drop/join: a mid-round pool drop is excluded and the outer step advances
  (`0` stalled rounds).
- SemDeDup removes `>= gate_ae_min_dedup_removed_pct` (default `15.0`) of a
  seeded duplicate set with recall `>= 0.90` and false-positive rate `<= 0.05`.
- Classifier filter rejects `>= gate_ae_min_lowq_rejected_pct` (default `80.0`)
  of injected low-quality rows and retains `>= gate_ae_min_highq_retained_pct`
  (default `95.0`) of high-quality rows.
- Multimodal curation emits non-empty finite metadata for every requested
  modality (`aesthetic_score`, `scene_segments`, `snr_db`, `speaker_count`); an
  empty field is FAIL.
- SDG emits `>= gate_ae_min_sdg_rows` (default `64`) verifiable rows with
  `0` duplicate prompts and `0` invalid symbolic verifications.
- D10/D11/D12 after curation: at least one charge improves by `>=`
  `gate_ae_min_sniff_gain_pp` (default `1.0`) and no charge regresses by more
  than `gate_ae_max_sniff_regress_pp` (default `0.5`).
- Secret/leak check: `0` API keys or credentials in artifacts; validation stamp
  present and valid.
- Missing or non-finite metric is FAIL.

---

## 6. Phase 6 lane map and queue handoff

| Lane | Gate | Disjoint owned files | Queue ID/branch |
|---|---|---|---|
| 6_1 | AA | `include/wubu_hyper_rl.h`, `src/wubu_hyper_rl.c`, `tests/test_hyper_rl.c`, `docs/HYPER_RL.md`, `scripts/wubu_hyper_rl_gate.py`, prompt | `phase6_l1` / `feat/phase6-l1-hyper-rlvr-distill` |
| 6_2 | AB | `include/wubu_fastgemm.h`, `src/wubu_fastgemm.c`, `tests/test_fastgemm.c`, `docs/FASTGEMM_HYPERBOLIC.md`, `scripts/wubu_fastgemm_gate.py`, prompt | `phase6_l2` / `feat/phase6-l2-fastgemm-hyperbolic` |
| 6_3 | AC | `scripts/wubu_parquet_autoscale.py`, `tests/test_parquet_autoscale.py`, `docs/PARQUET_AUTOSCALE.md`, `scripts/wubu_autoscale_gate.py`, prompt | `phase6_l3` / `feat/phase6-l3-parquet-autoscale` |
| 6_4 | AD | `include/wubu_os_agent.h`, `src/wubu_os_agent.c`, `tests/test_wubu_os_agent.c`, `docs/WUBUOS_AGENT.md`, `scripts/wubu_os_agent_gate.py`, prompt | `phase6_l4` / `feat/phase6-l4-wubuos-agentic-kvfs` |
| 6_5 | AE | `include/wubu_aether_sync.h`, `src/wubu_aether_sync.c`, `tests/test_aether_sync.c`, `tests/test_omni_curator_pipeline.py`, `scripts/wubu_omni_curator_pipeline.py`, `docs/AETHER_SYNC_OMNI.md`, `scripts/wubu_aether_sync_gate.py`, prompt | `phase6_l5` / `feat/phase6-l5-aether-sync-omni-curator` |

Each lane appends only its own unique `Makefile` target and its own Gate
`AA`-`AE` entry in `scripts/wubu_regression_eval.sh`, with no overlapping
owned files. The queue entries are live in `research/NEXT_WAVE_QUEUE.txt`; if
the heartbeat reaches Phase 6 they are consumed in order `l1` through `l5`.

---

## 7. Non-negotiables for every Phase 6 wave

1. **No hardcoded manifold constants or thresholds.** Curvature, tile sizes,
   block sizes, group sizes, scheduler windows, budgets, and bounds are config
   or CLI fields.
2. **Timeless naming.** No version numerals or `vX.Y` suffixes in filenames,
   symbols, macros, or binaries.
3. **Every metric measured before and after.** No claim without a JSON report.
4. **Fail loudly.** Missing, NaN, or Inf metrics fail the gate; warnings are not
   acceptable.
5. **No silent fallback.** Unsupported ISA, unsafe tool expression, corrupt
   journal, or malformed config must return a non-zero failure.
6. **Disjoint ownership.** Lanes may touch shared hot files only at their
   declared append-only anchors in `Makefile` and
   `scripts/wubu_regression_eval.sh`.
7. **Regression floor:** every lane must leave
   `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` at 100% PASS.

---

## 8. Verified source index (accessed 2026-12-29)

### 8.1 Reasoning, Riemannian RL, and distillation

- LaPha: <https://arxiv.org/abs/2602.09375>
- RIPO: <https://arxiv.org/abs/2607.10169>
- LinkEdit / HG-OPSD: <https://arxiv.org/abs/2612.09853>
- Diversity-Preserving RLVR: <https://arxiv.org/abs/2612.38168>
- CIPS: <https://arxiv.org/abs/2612.36549>
- Isothermal Policy Gradients: <https://arxiv.org/abs/2612.34288>

### 8.2 Hardware kernels and hyperbolic attention

- FairyFuse: <https://arxiv.org/abs/2604.20913>
- BusemannFormer: <https://arxiv.org/abs/2611.27167>
- HyperPrune: <https://arxiv.org/abs/2612.42791>
- BitNet b1.58: <https://arxiv.org/abs/2402.17764>
- llama.cpp: <https://github.com/ggml-org/llama.cpp>
- oneDNN: <https://github.com/uxlfoundation/oneDNN>
- Microsoft BitNet: <https://github.com/microsoft/BitNet>

### 8.3 Bidirectional scaling and curvature

- GradMax: <https://arxiv.org/abs/2201.05125>
- Staged Training: <https://arxiv.org/abs/2203.06211>
- Edge of Stability: <https://arxiv.org/abs/2103.00065>
- Taming Curvature: <https://arxiv.org/abs/2606.16768>

### 8.4 Agentic filesystems, KV cache, and wubuos

- Filesystems for AI Agents: <https://arxiv.org/abs/2612.31379>
- KV Capacity Metastability: <https://arxiv.org/abs/2612.38927>
- MemStretch: <https://arxiv.org/abs/2612.41918>
- MemGPT: <https://arxiv.org/abs/2310.08560>
- PagedAttention: <https://arxiv.org/abs/2309.06180>
- H2O: <https://arxiv.org/abs/2306.14048>

### 8.5 Distributed sync and NeMo Curator Omni data

- DiLoCo: <https://arxiv.org/abs/2311.08105>
- OpenDiLoCo: <https://arxiv.org/abs/2407.07852>
- Heterogeneous GPU DiLoCo: <https://arxiv.org/abs/2612.39911>
- NeMo Curator repository: <https://github.com/NVIDIA-NeMo/Curator>
- NeMo Curator latest docs: <https://docs.nvidia.com/nemo/curator/latest/>
- NeMo Curator SemDeDup docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup.md>
- NeMo Curator fuzzy dedup docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/fuzzy.md>
- NeMo Curator classifier docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/quality-assessment/classifier.md>
- NeMo Curator distributed classifier docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/quality-assessment/distributed-classifier.md>
- NeMo Curator image aesthetic docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-images/process-data/filters/aesthetic.md>
- NeMo Curator video clipping docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-video/process-data/clipping.md>
- NeMo Curator video filtering docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-video/process-data/filtering.md>
- NeMo Curator audio quality filtering docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-audio/process-data/quality-filtering.md>
- NeMo Curator speaker separation docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-audio/process-data/quality-filtering/speaker-separation.md>
- NeMo Curator SIGMOS docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-audio/process-data/quality-filtering/sigmos.md>
- NeMo Curator Nemotron-CC synthetic docs:
  <https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/nemotron-cc.md>
- Nemotron asset hub: <https://github.com/NVIDIA-NeMo/Nemotron>
- SemDeDup paper: <https://arxiv.org/abs/2303.09540>
- Nemotron-4 technical report: <https://arxiv.org/abs/2406.11704>
- Nemotron-CrossThink: <https://arxiv.org/abs/2504.13941>
- NeMo-Inspector: <https://arxiv.org/abs/2505.00903>

---

## 9. Heartbeat handoff

Phase 6 waves must run in queue order. The immediate compounding loop is:

1. `phase6_l1` teaches the verifier how to shape geometry.
2. `phase6_l2` makes the shaped forward pass cheap on CPU.
3. `phase6_l3` lets the shaped model grow and shrink on real loss curvature.
4. `phase6_l4` gives the model a persistent `wubuos` workspace and tool loop.
5. `phase6_l5` distributes training across AetherHub pools and curates the
   D10/D11/D12 Omni training set.

If any lane fails a numeric gate, the heartbeat must stop and report the exact
failing metric; a warning-only pass is a regression.
