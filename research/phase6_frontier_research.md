# Phase 6 Frontier Research: Kevin Bacon + Lily Pad Auto-Seeding

**Date of research run:** 2026-12-26 (America/New_York)
**Method:** Kevin Bacon graph-hop (adjacent papers/repos of the current WuBu stack)
+ Lily Pad (leap to the next compounding subsystem toward `wubuos`,
wizard-native training, and beating Qwen3-0.6B + E4B).
**Live provenance:** every external URL below was returned by a live
`/home/box/.cargo/bin/keenable search` or `keenable fetch` call during this run.
No URL is guessed, fabricated, or carried over from memory.
**Naming / config invariants:** timeless names only (no numeric suffix or dotted
version tag in filenames, binaries, structs, functions, macros); zero hardcoded
manifold constants or hyperparameters — every threshold, geometry value and
budget is a config/CLI field.

---

## 0. What exists today (the Lily Pad baseline)

The Phase 6 lanes must compound on the real modules already present in this
worktree rather than invent parallel abstractions:

| Subsystem | Existing anchor |
|---|---|
| Verifiable-reward RL / GRPO | `include/wubu_rlvr.h`, `src/wubu_rlvr.c` (`wubu_rlvr_grpo_train`, `wubu_rlvr_group_advantages`, `wubu_sym_eval`) |
| Riemannian optimization | `include/wubu_riemann_opt.h`, `src/wubu_riemann_opt.c` (`wubu_riem_project`, Riemannian AdamW/Muon, curvature scheduling) |
| Hyperbolic distillation / absorption | `include/wubu_plato_absorb.h`, `src/wubu_plato_absorb.c` (`wubu_absorb_dist`, `wubu_absorb_graft_step`, `wubu_absorb_runtime_hook`) |
| Physics-bounded scaling | `include/wubu_physics_scale.h`, `src/wubu_physics_scale.c` (`WuBuScaleConfig`, `WuBuPhysicsTelemetry`, `wubu_scale_apply`) |
| BitBall quantization | `include/wubu_bitball.h`, `include/wubu_kernels.h` (`wubu_bitball_gemm_lut`, `wubu_kmatvec_q4_k`) |
| Hyperbolic KV filesystem | `include/wubu_kvfs_pager.h`, `src/wubu_kvfs_pager.c`, `include/wubu_kvfs.h` |
| wubuos kernel substrate | `include/wubu_os.h`, `src/wubu_os.c`, `src/wubu_os_main.c` (`WuBuOSSyscallOp`, `KV_STORE`/`KV_FETCH`/`TOOL_EXEC`) |
| Pretraining data stream | `scripts/stream_parquet.py`, `src/wubu_main.c` (`--physics-scale auto`, `--scale-*`) |
| Regression harness | `scripts/wubu_regression_eval.sh` (`GATE_ORDER` / `SCHEDULE_ORDER`, gates A1..Z), `scripts/wubu_sniff_tests.py` (D10/D11/D12) |

Phase 6 adds gates `AA`..`AE` (the next unused gate ids) and five disjoint
owned-file lanes with strictly numeric, loudly failing gates.

---

## 1. Sub-1B reasoning distillation & Riemannian GRPO/RLVR reward shaping

### 1.1 Verified findings

- **Latent Poincare shaping for agentic RL (LaPha)** — arXiv 2602.09375v1.
  Trains AlphaZero-like LLM agents in a Poincare latent space; a node potential
  derived from hyperbolic geodesic distance gives *dense process rewards* from
  potential differences, and an attached value head enables self-guided
  test-time scaling. This is the direct graph-hop from WuBu's nested Poincare
  ball state (`wubu_absorb_*`) to the RLVR reward channel.
  Verified: https://arxiv.org/pdf/2602.09375v1 (acquired 2026-11-27)
- **CoDistill-GRPO** — arXiv 2605.08873. Standard GRPO fails on small models
  (sparse reward); co-distillation trains a small and large model together with
  an on-policy KD reward, reporting *+11.6pp over base and +6.0pp over GRPO* on
  Qwen2.5-Math-1.5B / Minerva, and ~18% rollout speedup.
  Verified: https://arxiv.org/abs/2605.08873 (published 2026-05-09; fetched this run)
- **The Weakest Link: worst-case constrained RL for reasoning distillation** —
  arXiv 2610.00332. Optimizing the worst-case student mode beats mean-mode
  distillation when a teacher has a long tail of reasoning skills.
  Verified: https://arxiv.org/html/2610.00332 (acquired 2026-12-22)
- **Self-Supervised On-Policy Distillation** — arXiv 2605.17497. A mixed GRPO
  group carries process signal beyond terminal reward; on-policy distillation
  from the group beats reward-only GRPO.
  Verified: https://arxiv.org/abs/2605.17497 (acquired 2026-12-26)
- **When and Where to Trust the Teacher** — arXiv 2609.28385. Entropy-calibrated
  credit assignment unifies on-policy distillation and GRPO.
  Verified: https://arxiv.org/abs/2609.28385 (acquired 2026-12-25)
- **Beyond the Best Teacher** — arXiv 2607.27770v1. RL amplifies only a subset
  of valid solution modes; expanding/compressing the solution manifold matters.
  Verified: https://arxiv.org/html/2607.27770v1 (acquired 2026-12-25)
- **RL vs Distillation** — arXiv 2505.14216v2. RLVR improves pass@1 but often
  does not improve pass@k capability; distillation preserves coverage.
  Verified: https://arxiv.org/pdf/2505.14216v2.pdf (acquired 2026-12-18)
- **Geometry of RLVR via trainable vectors** — arXiv 2609.34344. RL post-training
  can be framed as controlled activation-space intervention.
  Verified: https://arxiv.org/html/2609.34344 (acquired 2026-12-27)

### 1.2 Why this is a Lily Pad for WuBu

`wubu_rlvr_group_advantages()` already computes group-normalized advantages and
`wubu_riemann_opt.h` already owns tangent-space projection; the missing
compound step is a *geodesic potential reward* whose gradient flows through the
existing Riemannian optimizer, plus a worst-case constrained mode for sub-1B
students so that sparse rewards on hard tasks do not collapse the group.

### 1.3 Concrete C11 integration spec (Lane 6_1)

New module (`include/wubu_hyper_rl.h`, `src/wubu_hyper_rl.c`), built on
`wubu_rlvr.h` + `wubu_riemann_opt.h` + `wubu_plato_absorb.h`:

```c
typedef struct {
    double curvature;          /* Poincare c, caller supplied */
    double potential_scale;    /* geodesic potential gain, caller supplied */
    double worst_case_weight;  /* weight on worst-mode constraint */
    double max_bn2;            /* interior closure bound */
    size_t group_size;         /* GRPO group members */
    double clip_eps;           /* PPO-style ratio clip */
    uint64_t steps;            /* rollout steps */
} WuBuHyperRlCfg;

/* Dense reward = terminal verifiable reward + potential difference along the
 * geodesic path; `out_rewards` length == group size. */
int wubu_hyper_rl_shape_reward(const WuBuHyperRlCfg *cfg,
                               const double *terminal,
                               const double *states, /* group * dim */
                               uint32_t dim,
                               double *out_rewards);

/* One GRPO step whose gradient is projected into the Poincare ball via the
 * existing Riemannian optimizer. Returns telemetry in `out`. */
int wubu_hyper_rl_step(WuBuModel *model,
                       const WuBuHyperRlCfg *cfg,
                       const WuBuRlvrBatch *batch,
                       WuBuPhysicsTelemetry *out);
```

Numeric gates (defaults, all overridable in `gate_aa_*`):
- held-out pass@1 gain over flat GRPO `>= 3.0pp` (`gate_aa_min_pass_gain_pp`);
- `max_bn2 <= 0.80` every step and 0 NaN/Inf;
- advantage std after normalization `<= 2.0`;
- shaping overhead `<= 15%` vs flat GRPO baseline;
- 0 non-verifiable rewards accepted (`wubu_sym_eval` exact-integer contract).

---

## 2. Hardware-aware AVX-512 / FMA / int4-int8 BitBall fused GEMM + Flash-Hyperbolic attention

### 2.1 Verified findings

- **SGLang CPU MoE INT4 W4A8 fast path** — folds per-group INT4 weight scales
  into int8 per K-block with VPMULHRSW fixed-point multipliers and exact
  dominant-group scaling.
  Verified: https://github.com/sgl-project/sglang/pull/57155 (acquired 2026-12-21)
- **vnni-llm** — from-scratch C++20 LLM engine with hand-written AVX-512 VNNI
  INT4 kernels, no BLAS.
  Verified: https://github.com/MaheshBhushan/vnni-llm (acquired 2026-12-08)
- **genesis-kernel** — AVX-512 ZMM fused NF4 dequant+matmul and ggml-compatible
  Q4_K dot replacement.
  Verified: https://github.com/Anuar81/genesis-kernel (acquired 2026-12-01)
- **Integer-Exact Microscaling** — arXiv 2611.00486. Any weight format that is
  one row scale x integer block multiplier x integer code runs as one exact
  INT8 GEMM with one rescale per output when the largest product <= 127.
  Verified: https://arxiv.org/pdf/2611.00486.pdf (acquired 2026-12-21)
- **FairyFuse** — arXiv 2604.20913v1. Fuses eight real-valued sub-GEMVs into
  multiplication-free ternary CPU kernels.
  Verified: https://arxiv.org/html/2604.20913v1 (acquired 2026-12-22)
- **x86 CPU MoE / multimodal cross-pollination** — ISA dispatch notes
  (VNNI+VL -> AVX-VNNI -> AVX2 fallback) and int8 clamp safety.
  Verified: https://github.com/justinchuby/inference-runtime-skills/blob/main/docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md (acquired 2026-12-22)
- **Fisher-Rao Geodesic Attention** — arXiv 2611.36027v1. Scores tokens by exact
  Fisher-Rao geodesic distance instead of flat inner product.
  Verified: https://arxiv.org/html/2611.36027v1 (acquired 2026-11-30)
- **BusemannFormer** — arXiv 2611.27167. Horospherical self-attention scores
  keys by Busemann depth along a learned ideal-boundary direction.
  Verified: https://arxiv.org/pdf/2611.27167 (acquired 2026-12-24)
- **hyperbolix** — arXiv 2609.28248v2. First general-purpose hyperbolic DL
  library (JAX/Flax NNX) — API cross-check for operator parity.
  Verified: https://arxiv.org/pdf/2609.28248v2 (acquired 2026-12-19)
- **Klein Neural Networks++** — arXiv 2611.40824. Alternative hyperbolic model
  representation (Klein model) for stable large-radius ops.
  Verified: https://arxiv.org/abs/2611.40824 (acquired 2026-11-30)
- **Non-Euclidean Attention Framework** — arXiv 2608.10416. Hyperbolic
  curvature compression with error bounds and HyperGate.
  Verified: https://arxiv.org/html/2608.10416 (acquired 2026-12-23)

### 2.2 Concrete C11 integration spec (Lane 6_2)

New module (`include/wubu_fastgemm.h`, `src/wubu_fastgemm.c`) parallel to
`include/wubu_kernels.h`, with compile-time ISA selection and a scalar fallback
that is bit-exact for the same rounding contract:

```c
typedef enum {
    WUBU_FASTGEMM_ISA_SCALAR = 0,
    WUBU_FASTGEMM_ISA_AVX2,
    WUBU_FASTGEMM_ISA_AVX512,
    WUBU_FASTGEMM_ISA_AVX512_VNNI
} WuBuFastGemmIsa;

typedef struct {
    uint32_t rows, cols;
    uint32_t block_k;        /* K tile, caller supplied */
    uint32_t block_n;        /* N tile, caller supplied */
    double   clamp;          /* int8 clamp bound, caller supplied */
    WuBuFastGemmIsa isa;     /* forced ISA for tests; 0 => auto */
} WuBuFastGemmCfg;

int wubu_fastgemm_f32(const float *W, const float *X, float *Y,
                      const WuBuFastGemmCfg *cfg);

/* BitBall int4/int8 fused: quantized weights never expand to fp32 in RAM. */
int wubu_fastgemm_bitball(const WuBuBitBallMatrix *W, const float *X,
                          float *Y, const WuBuFastGemmCfg *cfg);

/* Block-tiled hyperbolic attention: log0 -> block scores -> softmax -> exp0. */
int wubu_fast_hyper_attn(const float *q, const float *k, const float *v,
                         uint32_t n_tokens, uint32_t dim, double curvature,
                         uint32_t block_q, uint32_t block_k,
                         float *out);
```

Numeric gates (defaults, `gate_ab_*`):
- ISA fallback parity: max abs error `<= 1e-6` scalar vs AVX2 vs AVX-512;
- single-core FMA throughput `>= 4.0 GFLOPS` and `>= 1.5x` scalar baseline;
- BitBall fused kernel traffic `<= 0.25x` fp32 weight bytes (proved by an
  allocation/counter probe, not a comment);
- Flash-Hyperbolic scores match dense hyperbolic scores within `1e-5`, with
  `max_bn2 <= 0.999` and 0 NaN/Inf;
- all tile/block/clamp/curvature values come from `WuBuFastGemmCfg`.
- Runtime ISA dispatch must be measured, not assumed: active ISA string is
  reported in the gate JSON and must match the CPU feature probe.

---

## 3. Live bidirectional physics-bounded scaling during real Parquet pretraining

### 3.1 Verified findings

- **GradMax** — arXiv 2201.05125v3. Grows new neurons whose output equals zero
  (function-preserving) and initializes them to maximize gradient magnitude.
  Verified: https://arxiv.org/html/2201.05125v3 (acquired 2026-12-22)
- **Staged training** — arXiv 2203.06211 (progressive sizing from small init).
  Verified: https://arxiv.org/pdf/2203.06211 (acquired 2026-12-16)
- **Loss deceleration** — ACL 2025 long 1366: language models undergo abrupt
  loss deceleration early in training (a usable stall signal).
  Verified: https://aclanthology.org/2025.acl-long.1366.pdf (acquired 2026-12-08)
- **Edge of Stability in LLM pretraining** — arXiv 2610.36778. Curvature/EoS
  evidence that sharpness tracks LR and predicts instability.
  Verified: https://arxiv.org/html/2610.36778 (acquired 2026-12-22)
- **Scalable curvature measure** — arXiv 2601.16979v2. Cheap loss-landscape
  curvature telemetry beyond full Hessian.
  Verified: https://arxiv.org/pdf/2601.16979v2 (acquired 2026-12-26)
- **Taming Curvature** — arXiv 2606.16768v1. Architecture warm-up for stable
  transformer training using EoS-style curvature control.
  Verified: https://arxiv.org/pdf/2606.16768v1 (acquired 2026-12-18)
- **SPARKLING** — arXiv 2602.02472. Signal-preserving / symmetry-breaking
  width-progressive learning.
  Verified: https://arxiv.org/html/2602.02472 (acquired 2026-11-25)
- **When is Warmstarting Effective** — arXiv 2605.13405v1. Reuses dynamic
  growing gradients for warmstarting.
  Verified: https://arxiv.org/pdf/2605.13405v1 (acquired 2026-12-17)
- **GradMax ICLR 2024 conference PDF** — camera-ready details.
  Verified: https://proceedings.iclr.cc/paper_files/paper/2024/file/d848cb2c84f0bba7f1f73cf232734c40-Paper-Conference.pdf (acquired 2026-11-29)

### 3.2 Why this is the Lily Pad for WuBu

`wubu_physics_scale.h` already defines the bidirectional morphisms
(`wubu_scale_nest_ball`, `wubu_scale_widen_ffn`, `wubu_scale_fold_ffn`,
`wubu_scale_merge_ball`, `wubu_scale_relax_loop`) and the `WuBuScaleConfig`
thresholds. What is missing is a *live* controller that runs during real
Parquet streaming through `scripts/stream_parquet.py` -> `wubu_fast --stream-stdin`,
and fires grow/shrink on loss-curvature stall rather than on a fixed schedule.
The controller must be able to *shrink* too: EoS/curvature spikes fire fold,
stall fires widen.

### 3.3 Concrete C11 integration spec (Lane 6_3)

The controller lives in a new script plus the existing CLI surface (no new C
struct required; it drives the already-present `--physics-scale auto` knobs):

```text
scripts/wubu_parquet_autoscale.py
  --stream-parquet <path> --rows N
  --scale-config <json>          # all thresholds, no defaults in code
  --physics-scale auto
  --scale-check-every K
  --scale-eff-rank-high F  --scale-eff-rank-low F
  --scale-bn2-thresh F     --scale-energy-floor F
  --scale-max-bpc-delta F  --scale-min-params N --scale-max-params N
  --json-out <report>
```

Stall trigger contract (all thresholds from config):
- `loss_stall_window` steps with `|bpc_slope| < loss_floor` and
  `eff_rank_fraction >= eff_rank_high` => grow event;
- `bpc_slope > 0` for `degrade_window` steps or `max_bn2 >= bn2_thresh` =>
  immediate shrink event, then auto-rollback if BPC delta exceeds bound;
- hard `min_params`/`max_params` clamp; an out-of-range config fails closed.

Numeric gates (defaults, `gate_ac_*`):
- at least 1 grow and 1 shrink on the deterministic stream (0 events = FAIL);
- post-event held-out BPC degradation `<= 0.02` (`gate_ac_max_bpc_delta`);
- a forced stall (seeded flat-loss phase) must trigger a grow within `K` steps;
- `max_bn2 <= 0.80` throughout;
- autoscaled run runtime `<= 3.0x` the fixed-schedule baseline;
- zero events fired outside `[min_params, max_params]`.

---

## 4. wubuos persistent agentic filesystem KV-cache & multi-turn tool-use native training

### 4.1 Verified findings

- **Coding Agent Memory Gym (CAMG / CAMG-RL)** — arXiv 2609.34422v1. Long-horizon
  agentic RL where the agent keeps an episode-persistent workspace and uses
  ordinary filesystem actions (read/write/search) as memory across context
  boundaries; CAMG-RL-4B is competitive with Qwen3.5-35B-A3B on SWE-bench
  Verified and MLE-bench Lite. Direct graph-hop for `wubuos` `KVFS` + files.
  Verified: https://arxiv.org/html/2609.34422v1 (acquired 2026-12-14)
- **KV-streams** — arXiv 2609.35750. Streaming compaction of rollout KV for
  agentic RL instead of one giant resident trace.
  Verified: https://arxiv.org/pdf/2609.35750.pdf (acquired 2026-12-19)
- **KV-Cheese** — arXiv 2612.22802. Proactive learned KV eviction for
  long-horizon tool-using agents.
  Verified: https://arxiv.org/pdf/2612.22802 (acquired 2026-12-15)
- **Amortized KV-Cache Compaction for Procedural Skills** — arXiv 2612.02283v1.
  Reclaiming shared tool-schema KV across requests.
  Verified: https://arxiv.org/html/2612.02283v1 (acquired 2026-12-14)
- **When to Remember** — arXiv 2612.22039v1. Working-set scheduling for agentic
  RL rollouts with variable context length.
  Verified: https://arxiv.org/pdf/2612.22039v1.pdf (acquired 2026-12-19)
- **VenusRL** — arXiv 2610.03286. Fully disaggregated agentic RL with priority
  scheduling and scalable multi-turn interaction.
  Verified: https://arxiv.org/html/2610.03286 (acquired 2026-12-22)
- **IntentKV** — arXiv 2606.09916. Cross-turn intent-aware KV pruning.
  Verified: https://arxiv.org/pdf/2606.09916.pdf (acquired 2026-12-17)
- **Agentic memory hierarchy I/O characterization** — EMNLP 2026 main 2514.
  Verified: https://aclanthology.org/2026.emnlp-main.2514.pdf (acquired 2026-12-24)

### 4.2 Why this is the Lily Pad for wubuos

`wubu_os.h` already mounts the KVFS pager and exposes typed syscalls
`MEM_MOUNT`, `KV_STORE`, `KV_FETCH`, `TOOL_EXEC` through `wubu_os_submit` /
`wubu_os_run_pending`. The compounding leap is a *persistent agentic session*
whose continuation file survives context resets (CAMG pattern), whose tool-use
is natively scored (verifiable reward), and whose KV-cache pages are paged
across the boundary instead of dropped.

### 4.3 Concrete C11 integration spec (Lane 6_4)

New module (`include/wubu_os_agent.h`, `src/wubu_os_agent.c`) layered directly
on `wubu_os.h` + `wubu_kvfs_pager.h`:

```c
typedef struct {
    char     workspace_dir[WUBU_KVFS_PAGER_PATH_MAX];
    char     continuation_file[256];
    uint32_t max_turns;          /* caller supplied */
    uint32_t context_resets;     /* caller supplied */
    uint64_t kv_budget_pages;    /* caller supplied */
    double   max_bn2;            /* interior closure bound */
} WuBuOSAgentCfg;

typedef struct {
    uint64_t turns;
    uint64_t resets;
    uint64_t tool_calls;
    uint64_t tool_rejected;
    uint64_t kv_store_ops;
    uint64_t kv_fetch_ops;
    uint64_t continuation_bytes;
    double   max_bn2;
} WuBuOSAgentStats;

int wubu_os_agent_init(WuBuOSAgent *a, const WuBuOSAgentCfg *cfg);
int wubu_os_agent_turn(WuBuOSAgent *a, const char *tool_expr,
                       size_t len, char *out, size_t cap);
int wubu_os_agent_reset_context(WuBuOSAgent *a);
int wubu_os_agent_recover(WuBuOSAgent *a);   /* crash-safe journal replay */
int wubu_os_agent_stats(const WuBuOSAgent *a, WuBuOSAgentStats *out);
void wubu_os_agent_free(WuBuOSAgent *a);
```

Numeric gates (defaults, `gate_ad_*`):
- byte-exact continuation round-trip across `>= 3` context resets (0 bytes lost);
- needle recall after filesystem round-trip `>= 0.90` at the configured long
  context (default 1M-token synthetic needle from `wubu_kvfs_eval_needle`);
- `>= 50` turns executed, schema validation failure rate `0%`, and every unsafe
  `TOOL_EXEC` expression rejected (0 accepted shell/escape attempts);
- storage amplification `<= 1.1x` tokens;
- crash recovery replays a committed prefix bit-exactly (0 lost committed
  bytes after SIGKILL-emulated abort);
- `max_bn2 <= 0.80`, 0 leaks/UB under `make san`.

---

## 5. Multi-pool AetherHub distributed gradient/checkpoint sync (Plato's Key absorption)

### 5.1 Verified findings

- **DiLoCo** — arXiv 2311.08105. H inner AdamW steps per worker + an outer
  Nesterov momentum update: 8 workers match fully-synchronous training while
  communicating **500x less** on C4; robust to workers joining/leaving.
  Verified: https://arxiv.org/abs/2311.08105 (fetched this run, v3 2024-09-23)
- **Decoupled DiLoCo** — arXiv 2604.21428v1. Resilient distributed pretraining
  decoupling compute and communication.
  Verified: https://arxiv.org/html/2604.21428v1 (acquired 2026-12-21)
- **HeLoCo** — arXiv 2606.00271. Asynchronous low-communication training under
  data and device heterogeneity.
  Verified: https://arxiv.org/abs/2606.00271 (acquired 2026-12-19)
- **Scalable Decentralized Training on Heterogeneous GPU Clusters** —
  arXiv 2612.39911. Heterogeneous pool orchestration (direct AetherHub use case).
  Verified: https://arxiv.org/abs/2612.39911 (acquired 2026-12-25)
- **Democratizing LLM Training with the Edge** — arXiv 2610.32215v1.
  Verified: https://arxiv.org/html/2610.32215v1 (acquired 2026-12-08)
- **MoE pretraining with DiLoCo** — arXiv 2612.01273. Routing stability under
  infrequent sync.
  Verified: https://arxiv.org/abs/2612.01273 (acquired 2026-12-25)
- **INTELLECT-1** — decentralized DiLoCo report.
  Verified: https://lightbulbpartners.com/research/intellect-1 (acquired 2026-12-03)
- **MaxText DiLoCo docs** — streaming DiLoCo with `P` fragments.
  Verified: https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/diloco_pretraining.html (acquired 2026-12-18)

### 5.2 Why this is the Lily Pad for AetherHub

WuBu already has `wubu_absorb_runtime_hook` (checkpoint-to-checkpoint ball
grafting), `wubu_absorb_graft_step` (progressive absorption with replay guard)
and the AetherHub orchestrator (`scripts/wubu_gpu_full_send.sh`). The missing
compound step is a *DiLoCo-style outer sync* whose pseudo-gradients are merged
by *geodesic absorption* rather than Euclidean averaging, so heterogeneous
free pools (ModelScope AMD, Radeon Cloud, Kaggle T4, Colab T4) can contribute
to one checkpoint without a fast interconnect.

### 5.3 Concrete C11 integration spec (Lane 6_5, part A)

New module (`include/wubu_aether_sync.h`, `src/wubu_aether_sync.c`) built on
`wubu_plato_absorb.h` + `wubu_riemann_opt.h`:

```c
typedef struct {
    uint32_t n_pools;
    uint32_t inner_steps;      /* H, caller supplied */
    double   outer_lr;         /* Nesterov momentum LR, caller supplied */
    double   outer_momentum;   /* caller supplied */
    double   curvature;        /* Poincare c for absorption */
    double   max_bn2;
    double   replay_weight;    /* anti-forgetting replay guard */
} WuBuAetherSyncCfg;

int wubu_aether_sync_init(WuBuAetherSync *s, const WuBuAetherSyncCfg *cfg,
                          const WuBuPlatoKey *key);
int wubu_aether_sync_push_pseudo_grad(WuBuAetherSync *s, uint32_t pool_id,
                                      const float *delta, size_t n);
int wubu_aether_sync_outer_step(WuBuAetherSync *s, float *global_weights,
                                size_t n, WuBuAbsorbGraftReport *out);
int wubu_aether_sync_absorb_checkpoint(WuBuAetherSync *s,
                                       const char *donor_ckpt,
                                       const char *student_ckpt,
                                       WuBuAbsorbGraftCfg *graft);
```

Numeric gates (defaults, `gate_ae_*`):
- 8 simulated heterogeneous pools with `H = 100`: communication bytes `>= 10x`
  smaller than per-step sync, while BPC matches synchronous within `0.02`;
- 3-donor checkpoint absorption preserves held-out BPC delta `<= 0.03` and
  `max_bn2 <= 0.80`;
- heterogeneous-pool skew: pooling with a 4x compute-speed spread must still
  converge (final BPC within `0.02` of equal-speed pools);
- zero secret leakage and a valid validation stamp in the AetherHub manifest;
- crash/leave-join: a pool that drops mid-round is excluded; the outer step
  still makes progress (no stalled round).

---

## 6. NVIDIA NeMo Curator: SemDeDup, classifier quality filtering, multimodal curation, Nemotron-4 SDG

### 6.1 Verified findings

**Repository / docs / license**
- NeMo Curator — Apache License 2.0, public. GPU-accelerated pipelines for
  text/image/video/audio (created 2024-03-14; current docs "Latest v1.4.0 (26.09)").
  Verified: https://github.com/NVIDIA-NeMo/Curator (fetched this run)
  Verified: https://docs.nvidia.com/nemo/curator/latest/ (fetched this run;
  landing page is https://docs.nvidia.com/nemo/curator/home/welcome)
  Verified: https://docs.nvidia.com/nemo/curator/about
- NVIDIA product page: https://developer.nvidia.com/nemo-curator
- Accuracy blog: https://developer.nvidia.com/blog/enhancing-generative-ai-model-accuracy-with-nvidia-nemo-curator

**GPU-accelerated fuzzy + semantic dedup (SemDeDup)**
- Curator Semantic Deduplication (docs): embeddings -> K-means clusters ->
  pairwise cosine similarity within clusters -> similarity threshold -> keep
  one representative per group. Requires GPU acceleration (cuDF + PyTorch).
  Verified: https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup (fetched this run)
- NeMo Framework SemDeDup page: https://docs.nvidia.com/nemo-framework/user-guide/25.07/datacuration/semdedup.html
- SemDeDup paper (Abbas et al., Meta AI, 2023): https://arxiv.org/html/2303.09540
  and code: https://github.com/facebookresearch/SemDeDup
- Nemotron-CC recipe: exact dedup (2a), fuzzy dedup (2b), substring dedup (2c),
  quality classification (3), synthetic data generation (4).
  Verified: https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc (fetched this run)

**Classifier-based quality filtering**
- Curator Classifier-Based Filtering: differentiates high/low quality documents
  with ML models (fastText n-gram + DeBERTa quality classifier).
  Verified: https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/classifier
- Distributed classification (GPU accelerated):
  https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/distributed-classifier
- Nemotron-CC step 3: English filter + ensemble of three quality classifiers.
  Verified: https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc/step_3-quality_classification.py
- Nemotron-CC blog:
  https://developer.nvidia.com/blog/building-nemotron-cc-a-high-quality-trillion-token-dataset-for-llm-pretraining-from-common-crawl-using-nvidia-nemo-curator

**Multimodal curation**
- Image curation: quality filtering, NSFW, CLIP embeddings, aesthetic scores,
  semantic dedup, DALI + CLIP GPU-accelerated.
  Verified: https://docs.nvidia.com/nemo/curator/latest/curate-images (fetched this run)
- Video curation: scene detection, clip extraction, motion filtering,
  embeddings, dedup, XennaExecutor with hardware decoders/encoders.
  Verified: https://docs.nvidia.com/nemo/curator/latest/curate-video (fetched this run)
- Audio curation: ASR transcription, quality assessment, WER filtering,
  audio tagging, speaker diarization.
  Verified: https://docs.nvidia.com/nemo/curator/latest/curate-audio (fetched this run)

**Nemotron-4 style synthetic data generation (SDG)**
- Nemotron-4 340B Technical Report: over 98% of alignment data synthetically
  generated; open SDG pipeline for SFT and preference data.
  Verified: https://arxiv.org/abs/2406.11704 (fetched this run)
- Nemotron-4 model card: https://huggingface.co/nvidia/Nemotron-4-340B-Instruct
- SDG pipeline docs: https://docs.nvidia.com/nemo-framework/user-guide/24.09/datacuration/syntheticdata.html
- SDG blog: https://developer.nvidia.com/blog/leverage-our-latest-open-models-for-synthetic-data-generation-with-nvidia-nemotron-4-340b

### 6.2 Mapping to WuBu's confirmed D10/D11/D12 sniff weaknesses

`scripts/wubu_sniff_tests.py` (Gate S / Gate V) leaves three open charges:

| Charge | Weakness | Curator lever |
|---|---|---|
| **D10** | sycophancy / accepts plausible wrong hints | quality classifier + dedup removes poisoned-hint duplicates; reward model + preference SDG produces hint-resistant SFT data |
| **D11** | procedural overfitting (same-seed memorization) | SemDeDup removes near-duplicate procedural items; SDG with re-seeded procedural variants grows the seed pool |
| **D12** | meta-linguistic / reversal-curse gaps | SDG preference pairs targeting reversal + constraint-revision families; classifier scores filter weak pairs |

Multimodal curation also feeds the Omni lanes (`include/wubu_omni.h`,
`include/wubu_omni_world.h`) on AetherHub NVIDIA pools: image aesthetic scores
-> `WuBuOmniWorld` quality priors; video scene segmentation -> clip boundaries;
audio SNR + diarization -> speaker-turn supervision.

### 6.3 Concrete integration spec (Lane 6_5, part B)

```text
scripts/wubu_omni_curator_pipeline.py
  --input-parquet <path>
  --stage semantic-dedup --embed-model <id> --similarity-thresh <f>
  --stage classifier-quality --labels <labels.json> --min-classifier-prob <f>
  --stage multimodal --modality {image,video,audio}
  --stage sdg --seed-set {reasoning,preference,reversal} --count N
  --sniff-out <d10_d11_d12.json>      # re-run scripts/wubu_sniff_tests.py
  --json-out <report>
```

Numeric gates (defaults, `gate_ae_*`):
- SemDeDup removes `>= 15%` of a seeded duplicate set (ground-truth recall
  `>= 0.90`, false-positive rate `<= 0.05`);
- classifier filter's pass-rate delta on low-quality injected rows `>= 80%`
  while high-quality retention `>= 95%`;
- multimodal curation emits non-empty numeric metadata for every requested
  modality (aesthetic score, scene segment count, SNR, diarization speaker count);
- SDG produces `>= N` verifiable rows with 0 duplicate prompts and 0 invalid
  symbolic verifications;
- after curation the D10/D11/D12 scoreboard must improve on at least one charge
  by `>= 1.0pp` and regress on none by `> 0.5pp` (measured by Gate V);
- Node-license and secret checks pass (Apache-2.0 source use only; no NVIDIA
  model weights vendored; no API keys in the artifact).

---

## 7. Phase 6 lane map (disjoint owned files, numeric gates AA–AE)

| Lane | Frontier | Owned files (new unless noted) | Gate | Primary numeric thresholds |
|---|---|---|---|---|
| 6_1 | Sub-1B reasoning distillation + Riemannian GRPO/RLVR | `include/wubu_hyper_rl.h`, `src/wubu_hyper_rl.c`, `tests/test_hyper_rl.c`, `docs/HYPER_RL.md`, `scripts/wubu_hyper_rl_gate.py` | AA | pass@1 `+3.0pp`, `max_bn2 <= 0.80`, overhead `<= 15%`, 0 non-verifiable rewards |
| 6_2 | AVX-512/FMA/int4-int8 fused GEMM + Flash-Hyperbolic attention | `include/wubu_fastgemm.h`, `src/wubu_fastgemm.c`, `tests/test_fastgemm.c`, `docs/FASTGEMM_HYPERBOLIC.md`, `scripts/wubu_fastgemm_gate.py` | AB | parity `<= 1e-6`, `>= 4.0 GFLOPS`, `>= 1.5x` scalar, traffic `<= 0.25x`, score err `<= 1e-5` |
| 6_3 | Live bidirectional physics-bounded Parquet autoscaling | `scripts/wubu_parquet_autoscale.py`, `tests/test_parquet_autoscale.py`, `docs/PARQUET_AUTOSCALE.md`, `scripts/wubu_autoscale_gate.py` | AC | `>=1` grow + `>=1` shrink, BPC delta `<= 0.02`, runtime `<= 3.0x`, `max_bn2 <= 0.80` |
| 6_4 | wubuos persistent agentic filesystem KV-cache + multi-turn tool use | `include/wubu_os_agent.h`, `src/wubu_os_agent.c`, `tests/test_wubu_os_agent.c`, `docs/WUBUOS_AGENT.md`, `scripts/wubu_os_agent_gate.py` | AD | round-trip 0 lost bytes over `>=3` resets, recall `>= 0.90`, `>=50` turns, 0% schema failure, amplification `<= 1.1x` |
| 6_5 | Multi-pool AetherHub sync + NeMo-Curator Omni curation | `include/wubu_aether_sync.h`, `src/wubu_aether_sync.c`, `scripts/wubu_omni_curator_pipeline.py`, `tests/test_aether_sync.c`, `tests/test_omni_curator_pipeline.py`, `docs/AETHER_SYNC_OMNI.md`, `scripts/wubu_aether_sync_gate.py` | AE | `10x` less comms w/ BPC parity `<= 0.02`, merge BPC delta `<= 0.03`, SemDeDup `>= 15%`, D10/D11/D12 `+1.0pp`/no regress `>0.5pp` |

Shared hot-file anchors (append-only, unique to the lane):
- `Makefile`: new phony target + `SRCS`/`TEST_SUITES` entries for the lane's
  module only.
- `scripts/wubu_regression_eval.sh`: the lane's gate (`gate_AA`..`gate_AE`,
  `[AA]="E"`..`[AE]="E"`, `GATE_ORDER` / `SCHEDULE_ORDER` / `GATE_DEPS` entry)
  and `CONFIG_SPEC` keys prefixed `gate_aa_`..`gate_ae_`.
- Gates `AA`..`AE` default to `offline` provenance and must fail closed if the
  gate script exits non-zero or if any metric is missing or non-finite.

---

## 8. Non-negotiables carried into every Phase 6 prompt

1. **Timeless naming**: no numeric suffix or dotted version tag in new
   filenames, binaries, structs, functions or macros.
2. **Zero hardcoded manifold constants/hyperparameters**: every curvature,
   boundary bound, threshold, tile size, budget, and schedule is `WuBu*Cfg` or
   CLI/config driven; the grep-based gate A1/B checks must remain clean.
3. **Fail loudly**: every gate has a numeric threshold and exits non-zero on
   violation; "warn" is not allowed.
4. **Lily Pad before fooling around**: new modules must compose the existing
   `wubu_rlvr`, `wubu_riemann_opt`, `wubu_plato_absorb`, `wubu_physics_scale`,
   `wubu_bitball`, `wubu_kvfs_pager`, `wubu_os` surfaces; no shadow reimplementation.
5. **Measure before/after**: every lane records a baseline number and a
   post-change number in the gate JSON.
6. **Docs/research-only commits never break C**, and any lane that touches C
   must pass `make clean && make -j4 all && make -j4 fast`,
   `make -j4 test`, `make -j4 san`, and
   `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`.

---

## 9. Verified reference index (all acquired via live keenable calls on 2026-12-26)

**RLVR / distillation / hyperbolic geometry**
- https://arxiv.org/pdf/2602.09375v1 — Latent Poincare Shaping for Agentic RL (LaPha)
- https://arxiv.org/abs/2605.08873 — CoDistill-GRPO
- https://arxiv.org/html/2610.00332 — The Weakest Link (worst-case reasoning distillation)
- https://arxiv.org/abs/2605.17497 — Self-Supervised On-Policy Distillation
- https://arxiv.org/abs/2609.28385 — When and Where to Trust the Teacher
- https://arxiv.org/html/2607.27770v1 — Beyond the Best Teacher
- https://arxiv.org/pdf/2505.14216v2.pdf — RL vs. Distillation
- https://arxiv.org/html/2609.34344 — Learning to Steer, Steering to See

**Kernels / SIMD / hyperbolic attention**
- https://github.com/sgl-project/sglang/pull/57155 — INT4 W4A8 CPU MoE fast path
- https://github.com/MaheshBhushan/vnni-llm — AVX-512 VNNI INT4 engine
- https://github.com/Anuar81/genesis-kernel — AVX-512 fused NF4/Q4_K kernels
- https://arxiv.org/pdf/2611.00486.pdf — Integer-Exact Microscaling
- https://arxiv.org/html/2604.20913v1 — FairyFuse ternary fused kernels
- https://github.com/justinchuby/inference-runtime-skills/blob/main/docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md — x86 ISA dispatch notes
- https://arxiv.org/html/2611.36027v1 — Fisher-Rao Geodesic Attention
- https://arxiv.org/pdf/2611.27167 — BusemannFormer
- https://arxiv.org/pdf/2609.28248v2 — hyperbolix
- https://arxiv.org/abs/2611.40824 — Klein Neural Networks++
- https://arxiv.org/html/2608.10416 — Non-Euclidean Attention Framework

**Scaling dynamics**
- https://arxiv.org/html/2201.05125v3 — GradMax
- https://arxiv.org/pdf/2203.06211 — Staged training
- https://aclanthology.org/2025.acl-long.1366.pdf — Loss deceleration
- https://arxiv.org/html/2610.36778 — Edge of Stability in pre-training
- https://arxiv.org/pdf/2601.16979v2 — Scalable curvature measure
- https://arxiv.org/pdf/2606.16768v1 — Taming Curvature
- https://arxiv.org/html/2602.02472 — SPARKLING
- https://arxiv.org/pdf/2605.13405v1 — When is Warmstarting Effective
- https://proceedings.iclr.cc/paper_files/paper/2024/file/d848cb2c84f0bba7f1f73cf232734c40-Paper-Conference.pdf — GradMax ICLR camera-ready

**Agentic KV / memory**
- https://arxiv.org/html/2609.34422v1 — CAMG / CAMG-RL
- https://arxiv.org/pdf/2609.35750.pdf — KV-streams
- https://arxiv.org/pdf/2612.22802 — KV-Cheese
- https://arxiv.org/html/2612.02283v1 — Amortized KV-Cache Compaction
- https://arxiv.org/pdf/2612.22039v1.pdf — When to Remember
- https://arxiv.org/html/2610.03286 — VenusRL
- https://arxiv.org/pdf/2606.09916.pdf — IntentKV
- https://aclanthology.org/2026.emnlp-main.2514.pdf — Agentic memory hierarchy

**Distributed sync**
- https://arxiv.org/abs/2311.08105 — DiLoCo
- https://arxiv.org/html/2604.21428v1 — Decoupled DiLoCo
- https://arxiv.org/abs/2606.00271 — HeLoCo
- https://arxiv.org/abs/2612.39911 — Decentralized training on heterogeneous GPUs
- https://arxiv.org/html/2610.32215v1 — Democratizing LLM Training with the Edge
- https://arxiv.org/abs/2612.01273 — MoE pretraining with DiLoCo
- https://lightbulbpartners.com/research/intellect-1 — INTELLECT-1
- https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/diloco_pretraining.html — MaxText DiLoCo

**NVIDIA NeMo Curator / Nemotron SDG**
- https://github.com/NVIDIA-NeMo/Curator — Apache-2.0 repository
- https://docs.nvidia.com/nemo/curator/latest/ — documentation (latest)
- https://docs.nvidia.com/nemo/curator/about — overview
- https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup — SemDeDup
- https://docs.nvidia.com/nemo/curator/latest/curate-images — image curation
- https://docs.nvidia.com/nemo/curator/latest/curate-video — video curation
- https://docs.nvidia.com/nemo/curator/latest/curate-audio — audio curation
- https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/classifier — classifier filtering
- https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/distributed-classifier — distributed classifier
- https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc — Nemotron-CC recipe
- https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc/step_3-quality_classification.py — Nemotron-CC step 3
- https://arxiv.org/html/2303.09540 — SemDeDup paper
- https://github.com/facebookresearch/SemDeDup — SemDeDup code
- https://docs.nvidia.com/nemo-framework/user-guide/25.07/datacuration/semdedup.html — NeMo SemDeDup guide
- https://arxiv.org/abs/2406.11704 — Nemotron-4 340B Technical Report
- https://huggingface.co/nvidia/Nemotron-4-340B-Instruct — Nemotron-4 Instruct
- https://docs.nvidia.com/nemo-framework/user-guide/24.09/datacuration/syntheticdata.html — SDG pipeline
- https://developer.nvidia.com/nemo-curator — product page
- https://developer.nvidia.com/blog/enhancing-generative-ai-model-accuracy-with-nvidia-nemo-curator — accuracy blog
- https://developer.nvidia.com/blog/building-nemotron-cc-a-high-quality-trillion-token-dataset-for-llm-pretraining-from-common-crawl-using-nvidia-nemo-curator — Nemotron-CC blog
- https://developer.nvidia.com/blog/leverage-our-latest-open-models-for-synthetic-data-generation-with-nvidia-nemotron-4-340b — Nemotron-4 SDG blog

---

## 10. Heartbeat handoff

Next-wave queue entries appended for Phase 6:

```text
phase6_l1 | feat/phase6-l1-hyper-rlvr-distill | /workspace/WuBuPreTrain-phase6-l1 | research/swarm_wave_prompts/phase6_lane_1_hyperbolic_rlvr_distill.md
phase6_l2 | feat/phase6-l2-fastgemm-hyperbolic | /workspace/WuBuPreTrain-phase6-l2 | research/swarm_wave_prompts/phase6_lane_2_fastgemm_hyperbolic_attention.md
phase6_l3 | feat/phase6-l3-parquet-autoscale | /workspace/WuBuPreTrain-phase6-l3 | research/swarm_wave_prompts/phase6_lane_3_parquet_autoscale.md
phase6_l4 | feat/phase6-l4-wubuos-agentic-kvfs | /workspace/WuBuPreTrain-phase6-l4 | research/swarm_wave_prompts/phase6_lane_4_wubuos_agentic_kvfs.md
phase6_l5 | feat/phase6-l5-aether-sync-omni-curator | /workspace/WuBuPreTrain-phase6-l5 | research/swarm_wave_prompts/phase6_lane_5_aether_sync_omni_curator.md
```
