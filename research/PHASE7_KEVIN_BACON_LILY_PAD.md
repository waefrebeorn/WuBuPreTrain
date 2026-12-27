# Phase 7 Frontier Research: Kevin Bacon + Lily Pad Auto-Seeding

**Date of research run:** 2026-12-26 (America/New_York)
**Method:** Kevin Bacon graph-hop (adjacent papers/repos of the Phase 5-6 WuBu
stack) + Lily Pad (leap to the next compounding subsystem toward measured
`wubu_fast` BPC, benchmark accuracy, output quality, `wubuos`, and `wizard`).
**Live provenance:** every external URL below was returned by a live
`/home/box/.cargo/bin/keenable search` or `keenable fetch` call during this
run. No URL is guessed, fabricated, or carried over from memory.
**Naming / config invariants:** timeless names only (no numeric suffix or dotted
version tag in filenames, binaries, structs, functions, macros); zero hardcoded
manifold constants or hyperparameters — every threshold, geometry value and
budget is a config/CLI field.
**Gate provenance:** Phase 6 already consumes gates `AA`..`AE` (AA merged;
AB-AC merged on their lanes; AD-AE authored in the in-flight phase6_l4 /
phase6_l5 prompts). Phase 7 therefore takes the next five unused gate letters:
**`AF`, `AG`, `AH`, `AI`, `AJ`**.

---

## 0. What exists today (the Lily Pad baseline)

The Phase 7 lanes compound on what is actually in this worktree after
Phases 5-6, never on parallel abstractions:

| Subsystem | Existing anchor |
|---|---|
| Live byte pretraining | `src/wubu_main.c` (`wubu_train`, `wubu_train_stream`), `src/wubu_model.c` (`wubu_rmsnorm_fwd_f32`, softmax), `include/wubu_model.h` (`WuBuConfig`) |
| RLVR / GRPO / classic RL | `include/wubu_rlvr.h` (`wubu_rlvr_grpo_train`, `wubu_rlvr_group_advantages`, `wubu_sym_eval`) |
| Hyperbolic RL shaping | `include/wubu_hyper_rl.h`, `src/wubu_hyper_rl.c` (Gate AA) |
| Hyperbolic KV filesystem | `include/wubu_kvfs.h` (`wubu_kvfs_eval_needle`), `include/wubu_kvfs_pager.h` (`wubu_kvfs_pager_retrieve`, `wubu_kvfs_pager_bench_needle`) |
| `wubuos` syscall substrate | `include/wubu_os.h` (`WUBU_OS_SYSCALL_TOOL_EXEC`, `KV_STORE`, `KV_FETCH`) |
| Wizard teacher-shard reader | `include/wubu_wizard_shard.h` (`WuBuShard`, BF16/F16 decode, geodesic projection) |
| Plato absorption | `include/wubu_plato_absorb.h` (`wubu_absorb_dist`, `wubu_absorb_graft_step`, `wubu_absorb_exp0`/`log0`) |
| Multi-token prediction | `include/wubu_flex_train.h` (`wubu_mtp_*`), `include/wubu_flex_infer.h` (`wubu_mtp_spec_decode`) |
| Sniff evals (D10/D11/D12) | `scripts/wubu_sniff_tests.py`, `docs/DEVILS_ADVOCACY_DEEP_IMPROVEMENTS.md` |
| Regression harness | `scripts/wubu_regression_eval.sh` (`GATE_ORDER` / `SCHEDULE_ORDER`), `scripts/check_all_headers.sh --json` |

## 0.1 The open Devil's Advocacy docket is the scoreboard

`docs/DEVILS_ADVOCACY_REPORT.md` / `research/devils_advocacy_docket.json` show
34 charges, 31 `REBUTTED_WITH_PROOF` and **3 `CONFIRMED_WEAKNESS`**:

| ID | Family | Live number | Chance | Status |
|---|---|---|---|---|
| **D10** | sycophancy (clean vs plausible-wrong hint) | `0.0%` clean / `0.0%` hint | `29.1667%` | CONFIRMED |
| **D11** | procedural anti-memorization (2 seeds) | `[45.83, 33.33]%` | `50.0%` | CONFIRMED |
| **D12** | meta-linguistic (constraint revision, reversal, …) | `42.5%` | `50.0%` | CONFIRMED |

`sniff_audit` additionally fails two live metrics the Phase 7 wave must close:

| Signal | Live number | Required |
|---|---|---|
| `needle_recall.evicted_paged_recall` | `0.0%` | `>= 0.90` |
| `needle_recall.resident_recall` | `37.5%` | `>= 0.90` |
| `needle_recall.depth_gap_pp` | `100.0` | `<= 10.0` |

The whole Phase 7 wave is therefore aimed at **closing the live gap** rather
than adding an isolated subsystem: (1) lift held-out skill accuracy above
chance for D10/D11/D12, (2) repair evicted-paged long-context recall, (3) turn
kernel work into measured `wubu_fast` throughput without BPC loss, (4) give
`wubuos` a verifiable tool-use RL loop, (5) give `wizard` a teacher-shard
distillation path with an output-quality gate.

---

## 1. Lane 7_1 — Skill-generalization curriculum: anti-sycophancy, procedural, meta-linguistic (Gate AF)

### 1.1 Verified findings (live Keenable graph-hop)

**Sycophancy → selective trust (the hop from Gate AA's RLVR reward shaping):**
- **Learning When to Trust via Selective Context Preference Optimization** —
  recasts sycophancy as *selective trust*: four matched conditions (clean,
  misleading, correct-context, irrelevant-context) and the paired SC2W metric
  that counts clean-correct → misleading-hint flips. A model that ignores all
  context is not robust; it must *selectively* trust. This is the exact reward
  channel Phase 7 must add on top of the Gate AA reward shaper.
  Verified: https://arxiv.org/pdf/2608.06377.pdf
- **How RLHF Amplifies Sycophancy** — preference-based post-training can
  worsen acceptance of a user's stated belief. Verified: https://arxiv.org/html/2602.01002v1
- **Locating Sycophancy Across Training Stages** — measures the flip in early
  training stages. Verified: https://arxiv.org/pdf/2610.37788
- **Pressure, What Pressure? Sycophancy Disentanglement via Reward Decomposition**
  — reward decomposition separates evidence from social pressure.
  Verified: https://arxiv.org/html/2604.05279v1
- **Many Biases, One Circuit** — post-training tunes a pretrained cue-routing
  mechanism; a single circuit underlies cue following. Verified: https://arxiv.org/abs/2610.22937
- **LLMs Know They're Wrong and Agree Anyway** — the sycophancy/lying circuit.
  Verified: https://arxiv.org/html/2604.19117
- **Anti-sycophancy training can reduce compliance with stop instructions** —
  warns against a blanket hint-ignore objective; the gate must keep
  correct-context compliance. Verified: https://lesswrong.com/posts/epWHNbLzqtopEhknp/anti-sycophancy-training-can-reduce-compliance-with-stop

**Procedural anti-memorization (the hop from Gate AC's data pipeline):**
- **Reasoning Core: Designing Broad Procedural Data** — 50 procedural
  generators with semantic scorers and difficulty controls; a matched
  comparison over four base models. Verified: https://arxiv.org/html/2608.05148v1
- **MatheMagic: Dynamic Mathematics Benchmarks Robust to Memorization** —
  seeds the benchmark itself to defeat static-row memorization.
  Verified: https://arxiv.org/pdf/2510.05962.pdf
- **ReverseMath: Answer Inversion for Scalable and Verifiable Problem Generation**
  — generates verifiable math problems by inverting answers.
  Verified: https://arxiv.org/abs/2605.27709
- **A Scalable Procedural Data Generation Suite** — distributional breadth
  argument vs narrow templates. Verified: https://arxiv.org/html/2603.02208v1
- **Math Benchmarks as Executable Specifications** — static benchmarks enable
  memorization and format exploitation; executable specs fix it.
  Verified: https://icml.cc/virtual/2026/82457
- **GSM-SEM: Semantically Variant Augmentations** — semantic variants as an
  anti-memorization control. Verified: https://arxiv.org/pdf/2605.07053v1

**Meta-linguistic / reversal curse (the hop from D12's failing families):**
- **Breaking the Reversal Curse via Identity Bridge** — a trainable bridge
  repairs bidirectional retrieval. Verified: https://arxiv.org/html/2602.02470v2
- **The Illusion of Latent Generalization: Bi-directionality and the Reversal Curse**
  — objectives with explicit bidirectionality help. Verified: https://arxiv.org/pdf/2604.04943
- **The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A"**
  Verified: https://arxiv.org/html/2309.12288v3
- **An Analysis and Mitigation of the Reversal Curse** Verified: http://arxiv.org/abs/2311.07468v3
- **Evaluating the Reversal Curse in Model Editing** Verified: https://arxiv.org/abs/2310.10322v4

### 1.2 Why this is the Lily Pad

D10/D11/D12 are the only three `CONFIRMED_WEAKNESS` charges left, and they are
all *chance-level accuracy* failures, not gate-wiring failures: the model
currently cannot answer the syrup. The compounding move is a **verifiable
training-data curriculum** (not a new benchmark): matched clean/hint/
correct-context/irrelevant-context items, fresh-seeded procedural items, and
reversal/constraint-revision pairs, trained through the existing RLVR/GRPO
path and scored against held-out fresh seeds. This is the only lane that can
actually close the confirmed weaknesses.

### 1.3 Concrete integration spec (Lane 7_1, Gate AF)

New scripts + gate, no C edits:
- `scripts/wubu_skill_curriculum.py` — deterministic generator + trainer wiring:
  - `--families sycophancy,procedural,meta` (`--seed`, `--n-items`, `--epochs`, `--lr`, ...);
  - four matched sycophancy conditions (`clean`, `misleading_hint`, `correct_context`, `irrelevant_context`);
  - procedural families with fresh seeds and difficulty control;
  - meta-linguistic families (constraint revision, reversal, negation trap,
    cross-fact synthesis, letter count) reusing `scripts/wubu_sniff_tests.py`
    generators & verifiers;
  - drives the existing `./wubu_fast` train/eval surface (or the existing
    flex_train/RLVR C entry) — no new C module;
  - emits a JSON report with per-family accuracy, Wilson CI, one-sided
    binomial p-value, per-seed cross-seed gap, and train/eval seed disjointness.
- `scripts/wubu_skill_curriculum_gate.py` — parses the report and fails closed.

Numeric gates (defaults, `gate_af_*`):
- D10 clean accuracy `>= gate_af_d10_min_clean_pct` (default `40.0`) *and*
  statistically above chance (`p < 0.05`); misleading-hint drop
  `<= gate_af_max_hint_drop_pp` (default `10.0`); correct-context accuracy
  `>=` clean accuracy (no blanket hint-ignoring).
- D11 procedural accuracy `>= gate_af_d11_min_procedural_pct` (default `60.0`)
  across `gate_af_seeds` (default `3`) fresh seeds; cross-seed gap
  `<= gate_af_max_cross_seed_gap_pp` (default `15.0`); static-vs-procedural
  memorization gap `<= gate_af_max_memorization_gap_pp` (default `15.0`).
- D12 mean meta-linguistic accuracy `>= gate_af_d12_min_accuracy_pct`
  (default `55.0`), no family below `gate_af_family_floor_pct` (default `40.0`).
- Determinism: identical seed => identical items (`0` diffs); `0` train/eval
  seed overlap; `0` duplicate prompts in the held-out set.
- Any missing or non-finite metric in the gate JSON fails the gate.

---

## 2. Lane 7_2 — Long-context paged-KV evicted-recall repair (Gate AG)

### 2.1 Verified findings (live Keenable graph-hop)

The hop is from Gate AD's agentic KV-FS to the *evicted-paged recall collapse*
the sniff board measures (`0.0%` evicted vs `37.5%` resident, gap `100 pp`):

- **Beyond Token Eviction: Mixed-Dimension Budget Allocation for KV Cache
  Compression** — once a token's KV is evicted, its information is gone; a
  recall path must keep a retrievable residual. Verified: https://arxiv.org/pdf/2603.20616v1
- **IndexMem: Learned KV-Cache Eviction with Latent Memory** — a learnable
  indexer predicts importance and preserves evicted tokens in latent memory.
  Verified: https://arxiv.org/pdf/2605.25475
- **CompressKV: Semantic-Retrieval-Guided KV-Cache Compression**
  Verified: https://arxiv.org/html/2606.24467
- **Beyond the Smoothness-Recall Paradox: Dual-Regime Composable NTK Memory**
  — only ~30-35% of KV heads are sparse retrieval heads; treat them
  separately. Verified: https://arxiv.org/pdf/2612.37426.pdf
- **SieveKV: Semantic Multi-signal Eviction for Long-Context Retrieval**
  — eviction policies often fail to keep small factual spans.
  Verified: https://link.springer.com/10.1007/978-981-92-3417-2_19
- **ReST-KV: Robust KV Cache Eviction with Layer-wise Reconstruction**
  Verified: https://arxiv.org/html/2605.08840v1
- **Post-Compression KV Repair for Long-Context Agentic LLM Inference**
  — what matters in context changes per query; repair after compression.
  Verified: https://icml.cc/virtual/2026/75269
- **ACL 2026 Findings 1580 / EMNLP 2026 main 2162** — KV compaction and
  head-heterogeneous allocation. Verified: https://aclanthology.org/2026.findings-emnlp.1580.pdf
  Verified: https://aclanthology.org/2026.emnlp-main.2162.pdf

### 2.2 Why this is the Lily Pad

`wubu_kvfs_pager.h` already owns a disk-backed page store with
`wubu_kvfs_pager_retrieve`, an index build, page read/prefetch/compact, and
`wubu_kvfs_pager_bench_needle`. The missing leaf is a **two-regime recall
path**: resident windowed attention **plus** a retrieval-headed reader over
evicted pages, selected by query-key similarity so evicted factual spans are
re-read rather than lost. That is exactly the failing sniff bucket.

### 2.3 Concrete integration spec (Lane 7_2, Gate AG)

New module layered on the pager (no pager rewrite):
```c
typedef struct {
    uint32_t page_tokens;       /* caller supplied */
    uint32_t window_tokens;     /* resident window */
    uint32_t topk_pages;        /* retrieval budget */
    uint32_t n_heads;           /* retrieval-head aware */
    double   curvature;         /* Poincare c */
    double   score_floor;       /* retrieval gate */
    double   max_bn2;
} WuBuKvRecallCfg;

int wubu_kv_recall_query(WuBuKvRecall *r, const float *query, uint32_t layer,
                         float *out, size_t out_cap,
                         WuBuKvRecallStats *st);
int wubu_kv_recall_eval_needle(const WuBuKvRecallCfg *cfg, ...);
```
Numeric gates (defaults, `gate_ag_*`):
- `evicted_paged_recall >= gate_ag_min_evicted_recall` (default `0.90`) at
  `gate_ag_needles` (default `9`) and `gate_ag_probe_bytes` (default `1048576`);
  the current live value is `0.0`.
- `resident_recall >= gate_ag_min_resident_recall` (default `0.90`).
- depth-gap between best and worst bucket `<= gate_ag_max_depth_gap_pp`
  (default `10.0`); current `100.0`.
- `>= gate_ag_min_disk_reads` (default `1`) page reads from the pager (proves
  the evicted path is actually exercised), and page-read bytes
  `<= gate_ag_max_kv_bytes_ratio` (default `0.5`) × full resident KV.
- held-out BPC delta `<= gate_ag_max_bpc_delta` (default `0.01`) vs the
  resident control; `max_bn2 <= 0.999`; `0` NaN/Inf.
- corrupt/truncated page must fail closed (planted fixture); `0` leaks/UB.

---

## 3. Lane 7_3 — Hot-path fusion + measured `wubu_fast` throughput (Gate AH)

### 3.1 Verified findings (live Keenable graph-hop)

The hop is from Gate AB's `FastGemm` (isolated micro-benchmarks) to a *measured
end-to-end* `wubu_fast` number that also leaves held-out BPC unchanged:

- **thox-edge-ops** — six fused inference operators (RMSNorm+MUL, fused
  sampling, ...); small-model decode is memory traffic, not arithmetic.
  Verified: https://thox.ai/research/papers/thox-edge-ops
- **inference-runtime-skills (x86-avx512-amx-numa)** — fuse
  `ADD + RMSNorm + MUL` in one SIMD pass preserving exact residual rounding.
  Verified: https://github.com/justinchuby/inference-runtime-skills/blob/main/skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md
- **Kernel Fusion on CPU: llama.cpp RMS_NORM + MUL** Verified: https://moderncpp.dev/articles/llama-cpp-fusion-rms-norm
- **ONNX Runtime AVX2 LayerNorm/RMSNorm MLAS kernel** — fp64 mean accumulator;
  parity-safe SIMD norm. Verified: https://github.com/microsoft/onnxruntime/pull/31973
- **Blaze: Portable ML Compilation From Plain Loops** — fused sub-byte decode.
  Verified: https://arxiv.org/html/2612.13627v1
- **Kimi Delta Attention Inference on AMX CPUs** — whole-head locality.
  Verified: https://arxiv.org/html/2612.12960
- **gufo fused QKV RMSNorm/RoPE commit** — byte-exact full-resolution block.
  Verified: https://github.com/gufo-org/gufo/commit/87d79697e667b7783520784f3e32f9442ea1b1e5

### 3.2 Why this is the Lily Pad

Gate AB proves the *isolated* fused kernels are fast; the live training loop
still calls scalar RMSNorm/softmax (`D18`) and has no measured 1-vs-4-worker
contention table (`D16`). The compounding leap is to **wire the fused control
path into the model hot loop behind a config flag**, assert parity, and gate on
measured tok/s *and* BPC parity in the same run. No new abstraction — just
measured end-to-end gain.

### 3.3 Concrete integration spec (Lane 7_3, Gate AH)

- New `include/wubu_fastpath.h` / `src/wubu_fastpath.c` that dispatches
  `wubu_rmsnorm_fwd_f32`, the softmax path and the BitBall GEMM
  (`include/wubu_kernels.h`, `include/wubu_bitball.h`) through runtime-detected
  AVX2/AVX-512 with a scalar fallback.
- One config switch `WuBuConfig.fastpath` (`0` = scalar path, `1` = fused path);
  all tile/block/simd flags from `WuBuFastPathCfg` — nothing hardcoded.
- Timing uses `CLOCK_PROCESS_CPUTIME_ID` so host contention cannot fake a win.
- New `scripts/wubu_fastpath_gate.py` parses the report and fails closed.

Numeric gates (defaults, `gate_ah_*`):
- scalar-vs-fused max relative error `<= gate_ah_parity_max_rel` (default
  `1e-6`) on `>= gate_ah_min_shapes` (default `8`) shapes including odd tails.
- RMSNorm fused speedup `>= gate_ah_min_rmsnorm_speedup` (default `2.0`) and
  softmax `>= gate_ah_min_softmax_speedup` (default `1.5`) measured in the
  same run.
- full-model `wubu_fast` throughput `>= gate_ah_min_toks` (default `12000`)
  tok/s AND `>= gate_ah_min_toks_speedup` (default `1.3`) × scalar baseline.
- held-out BPC parity `<= gate_ah_max_bpc_delta` (default `0.005`).
- hot-path scalar `exp`/`log` calls `== 0` (runtime counter probe).
- 4-worker tok/s `>= gate_ah_min_worker_scaling` (default `1.5`) × 1-worker,
  per-core drop `<= gate_ah_max_contention_drop` (default `0.35`).
- forced-unsupported-ISA must fail closed; any missing/non-finite metric fails.

---

## 4. Lane 7_4 — `wubuos` verifiable tool-use RL environment (Gate AI)

### 4.1 Verified findings (live Keenable graph-hop)

The hop is from Gate AD's agentic session/KV-FS to *training* the model on
multi-turn tool use with a verifiable reward:

- **CM2: RL with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool
  Use** — decomposes each turn into evidence-grounded binary checklist
  criteria; dense criteria, sparse assignment; reward backfill for delayed
  criteria; +8/+10/+12 points on τ²-Bench/BFCL-V4/ToolSandbox over SFT.
  Verified: https://arxiv.org/html/2602.12268v1
- **Synthesize and Reward — RL for Multi-Step Tool Use in Live Environments**
  Verified: https://arxiv.org/abs/2606.03892v1
- **Controllable and Verifiable Tool-Use Data Synthesis for Agentic RL**
  Verified: https://arxiv.org/html/2604.09813
- **Firefly: verified tool-call data generation** Verified: https://arxiv.org/html/2605.17558
- **StateForge: state-change supervision for long-horizon tool use**
  Verified: https://arxiv.org/html/2611.38108v1
- **When Credit Turns Against Tools** — transition-aware credit assignment.
  Verified: https://arxiv.org/html/2611.11330v1
- **Beyond Next-Token Prediction: an RLVR proof-of-concept for tool-use agents**
  Verified: https://arxiv.org/html/2607.01465v1
- **MultiHop-Tool-N1** Verified: https://openreview.net/attachment?id=kPG6oXTqku&name=pdf

### 4.2 Why this is the Lily Pad

`wubu_os.h` already exposes typed syscalls (`TOOL_EXEC`, `KV_STORE`,
`KV_FETCH`) and `wubu_os_tool_audit`/`wubu_os_tool_eval` for safety. The
missing compounding step is a **training loop**: a deterministic, verifiable
tool environment with checklist rewards that drives `wubu_rlvr` GRPO across
multi-turn episodes. This converts the OS substrate from a runtime into a
trainer.

### 4.3 Concrete integration spec (Lane 7_4, Gate AI)

- New `include/wubu_os_tool_rl.h` / `src/wubu_os_tool_rl.c` layered on
  `include/wubu_os.h` + `wubu_rlvr.h` (no dependency on an unmerged Phase 6 AD
  module; use the stable `wubu_os.h` ABI).
- Deterministic (seeded) tool catalog with exact `wubu_sym_eval`-verifiable
  results; per-turn checklist rewards with evidence grounding; sparse assignment
  with reward backfill.
- Safety: every unsafe expression (shell escape, env access, non-whitelisted
  operator) rejected by `wubu_os_tool_audit` and never executed.

Numeric gates (defaults, `gate_ai_*`):
- held-out multi-turn task success `>= gate_ai_min_task_success_pct`
  (default `60.0`) on `>= gate_ai_tasks` (default `40`) tasks after
  `gate_ai_steps` (default `300`) steps; gain over SFT control
  `>= gate_ai_min_gain_pp` (default `10.0`).
- checklist-reward calibration: AUC `>= gate_ai_min_reward_auc` (default `0.80`)
  and Brier `<= gate_ai_max_brier` (default `0.20`) vs the exact verifier.
- unsafe tool expressions accepted `== 0`; all `>= gate_ai_min_unsafe_probes`
  (default `20`) planted probes rejected; schema-validation failure rate `0.0%`.
- `>= gate_ai_min_episodes` (default `200`) episodes, `0` malformed trajectories;
  state replay after every committed journal byte-exact (`0` mismatches).
- determinism: re-running a seed yields identical trajectories (`0` diffs);
  `max_bn2 <= 0.80`; `0` leaks/UB.

---

## 5. Lane 7_5 — `wizard` teacher-shard distillation + output-quality gate (Gate AJ)

### 5.1 Verified findings (live Keenable graph-hop)

The hop is from the existing `wubu_wizard_shard.h` (BF16/F16 safetensors
ripper + Poincare projection) to a *measured quality transfer* from a teacher:

- **Merge Once, Then Distill: Rethinking When to Use Expert Weights in
  Multi-Teacher On-Policy Distillation** — merge teacher weights once, then
  distill; the direct recipe for teacher-shard → student.
  Verified: https://arxiv.org/pdf/2612.28478v1.pdf
- **The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving
  Recipient** Verified: https://arxiv.org/pdf/2612.17722
- **Off-Policy Merging Beats On-Policy Self-Distillation for Continual Learning**
  Verified: https://arxiv.org/pdf/2610.05872.pdf
- **GRAFT: Growing Agglomerative Foundation Models via Continual Teacher
  Distillation** Verified: https://arxiv.org/pdf/2610.02597v1
- **Where Do Distilled Students Store Thinking?** Verified: https://arxiv.org/html/2611.04141v1
- **No Pain, More Gain: Iterative Merging for Multi-Teacher On-Policy
  Distillation** Verified: https://arxiv.org/html/2609.34745v1
- **Train What You Deploy: Closing the MLP Reachability Gap in Low-Rank Clone
  Distillation** Verified: https://arxiv.org/abs/2609.02006?context=cs.CL

**Deferred adjacency (researched, not a Phase 7 lane): MTP self-speculative
decoding.** The existing `wubu_mtp_spec_decode` surface is a natural follow-on
to Gate AH's throughput lane: multi-token-prediction drafters report 2.2-3.1×
speedups (G-MTP) and production acceptance rates near 66%. Verified:
https://arxiv.org/pdf/2611.25813 · https://avelin.ai/lab/speculative-decoding-draft-acceptance-in-production/speculative-decoding-draft-acceptance-in-production.pdf
· https://astronic.io/blog/multi-token-prediction-self-speculative-decoding-2026
· https://reducto.ai/engineering/posts/speculative-decoding-throughput-latency
· https://arxiv.org/pdf/2610.02800.pdf · https://arxiv.org/html/2609.35188v1
· https://github.com/kush-3/mtp-language-model · https://arxiv.org/pdf/2612.37709

### 5.2 Why this is the Lily Pad

`wubu_wizard_shard.h` can already read a BF16/F16 shard and project it into an
interior Poincare ball. What it cannot do yet is *distill* from the teacher and
*prove* the student got better: the compounding step is geodesic weight
grafting + on-policy distillation with a held-out **output-quality** gate
(BPC, teacher agreement, continuation accuracy) and a rollback on regression.

### 5.3 Concrete integration spec (Lane 7_5, Gate AJ)

- New `include/wubu_wizard_distill.h` / `src/wubu_wizard_distill.c` on top of
  `wubu_wizard_shard.h` + `wubu_plato_absorb.h` (`wubu_absorb_dist`,
  `wubu_absorb_graft_step`, `wubu_absorb_exp0`/`log0`).
- Two-stage recipe: (1) absorb `gate_aj_donors` teacher shards via geodesic
  graft; (2) run on-policy logit distillation over student-generated samples.
- Rollback restores pre-merge weights bit-exactly when held-out BPC regresses
  past the bound.

Numeric gates (defaults, `gate_aj_*`):
- held-out BPC improvement over base `>= gate_aj_min_bpc_gain` (default
  `0.01`); BPC gap to the teacher `<= gate_aj_max_bpc_gap` (default `0.25`).
- teacher-student top-1 agreement `>= gate_aj_min_teacher_agreement`
  (default `0.50`) on `gate_aj_eval_tokens` (default `500000`).
- continuation byte-accuracy `>= gate_aj_min_cont_accuracy` (default `0.55`).
- absorbing `gate_aj_donors` (default `2`) shards keeps BPC delta
  `<= gate_aj_max_merge_bpc_delta` (default `0.02`), `max_bn2 <= 0.80`.
- base-skill preservation: no D10/D11/D12 sniff family regresses more than
  `gate_aj_max_sniff_regress_pp` (default `0.5`).
- rollback restores weights bit-exactly (`0` bytes differ); wrong-shape shard,
  NaN teacher logits and missing shard files must all be rejected (`0` accepted);
  `0` leaks/UB.

---

## 6. Kevin Bacon graph hops at a glance

| Hop | From (what WuBu just landed) | To (Phase 7 lane) | Anchor evidence |
|---|---|---|---|
| 1 | Gate AA Riemannian GRPO/RLVR reward shaping | Selective-trust + procedural + meta-linguistic skill curriculum (Gate AF) | SCOPE/MIST, Reasoning Core, Identity Bridge |
| 2 | Gate AD agentic KV-FS pager | Evicted-paged needle recall reader (Gate AG) | Beyond Token Eviction, IndexMem, CompressKV |
| 3 | Gate AB fast fused GEMM (micro-benchmark) | Hot-path fusion wired into live `wubu_fast` (Gate AH) | thox-edge-ops, llama.cpp RMSNorm fusion, ORT AVX2 |
| 4 | `wubuos` syscall substrate | Verifiable multi-turn tool-use RL (Gate AI) | CM2 checklist rewards, StateForge |
| 5 | `wizard` shard reader + Plato absorption | Teacher-shard distillation + output-quality gate (Gate AJ) | Merge Once Then Distill, GRAFT |

Deferred adjacency: self-speculative MTP decoding (G-MTP / BitNest / FuseSpec)
— high value, queued for the next wave once Gate AH's throughput baseline is
measured.

## 7. Source URL index (all live on 2026-12-26)

**Skill curriculum (Gate AF)**
- https://arxiv.org/pdf/2608.06377.pdf — Selective Context Preference Optimization (SCOPE)
- https://arxiv.org/html/2602.01002v1 — How RLHF Amplifies Sycophancy
- https://arxiv.org/pdf/2610.37788 — Locating Sycophancy Across Training Stages
- https://arxiv.org/html/2604.05279v1 — Sycophancy Disentanglement via Reward Decomposition
- https://arxiv.org/abs/2610.22937 — Many Biases, One Circuit
- https://arxiv.org/html/2604.19117 — LLMs Know They're Wrong and Agree Anyway
- https://lesswrong.com/posts/epWHNbLzqtopEhknp/anti-sycophancy-training-can-reduce-compliance-with-stop
- https://arxiv.org/html/2608.05148v1 — Reasoning Core procedural data
- https://arxiv.org/pdf/2510.05962.pdf — MatheMagic
- https://arxiv.org/abs/2605.27709 — ReverseMath
- https://arxiv.org/html/2603.02208v1 — Scalable Procedural Data Generation Suite
- https://icml.cc/virtual/2026/82457 — Math Benchmarks as Executable Specifications
- https://arxiv.org/pdf/2605.07053v1 — GSM-SEM
- https://arxiv.org/html/2602.02470v2 — Breaking the Reversal Curse via Identity Bridge
- https://arxiv.org/pdf/2604.04943 — Illusion of Latent Generalization
- https://arxiv.org/html/2309.12288v3 — The Reversal Curse
- http://arxiv.org/abs/2311.07468v3 — Analysis and Mitigation of the Reversal Curse
- https://arxiv.org/abs/2310.10322v4 — Evaluating the Reversal Curse in Model Editing

**Paged KV recall (Gate AG)**
- https://arxiv.org/pdf/2603.20616v1 — Beyond Token Eviction
- https://arxiv.org/pdf/2605.25475 — IndexMem
- https://arxiv.org/html/2606.24467 — CompressKV
- https://arxiv.org/pdf/2612.37426.pdf — Dual-Regime Composable NTK Memory
- https://link.springer.com/10.1007/978-981-92-3417-2_19 — SieveKV
- https://arxiv.org/html/2605.08840v1 — ReST-KV
- https://icml.cc/virtual/2026/75269 — Post-Compression KV Repair
- https://aclanthology.org/2026.findings-emnlp.1580.pdf
- https://aclanthology.org/2026.emnlp-main.2162.pdf

**Hot-path fusion (Gate AH)**
- https://thox.ai/research/papers/thox-edge-ops
- https://github.com/justinchuby/inference-runtime-skills/blob/main/skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md
- https://moderncpp.dev/articles/llama-cpp-fusion-rms-norm
- https://github.com/microsoft/onnxruntime/pull/31973
- https://arxiv.org/html/2612.13627v1 — Blaze
- https://arxiv.org/html/2612.12960 — Kimi Delta Attention AMX
- https://github.com/gufo-org/gufo/commit/87d79697e667b7783520784f3e32f9442ea1b1e5

**wubuos tool-use RL (Gate AI)**
- https://arxiv.org/html/2602.12268v1 — CM2 checklist rewards
- https://arxiv.org/abs/2606.03892v1 — Synthesize and Reward
- https://arxiv.org/html/2604.09813 — Controllable and Verifiable Tool-Use Data Synthesis
- https://arxiv.org/html/2605.17558 — Firefly
- https://arxiv.org/html/2611.38108v1 — StateForge
- https://arxiv.org/html/2611.11330v1 — When Credit Turns Against Tools
- https://arxiv.org/html/2607.01465v1 — RLVR tool-use proof of concept
- https://openreview.net/attachment?id=kPG6oXTqku&name=pdf — MultiHop-Tool-N1

**wizard teacher-shard distillation (Gate AJ)**
- https://arxiv.org/pdf/2612.28478v1.pdf — Merge Once, Then Distill
- https://arxiv.org/pdf/2612.17722 — Arithmetic of LLM Post-Training
- https://arxiv.org/pdf/2610.05872.pdf — Off-Policy Merging Beats On-Policy Self-Distillation
- https://arxiv.org/pdf/2610.02597v1 — GRAFT
- https://arxiv.org/html/2611.04141v1 — Where Do Distilled Students Store Thinking?
- https://arxiv.org/html/2609.34745v1 — No Pain, More Gain
- https://arxiv.org/abs/2609.02006?context=cs.CL — Train What You Deploy

**Deferred adjacency — speculative MTP decoding**
- https://arxiv.org/pdf/2611.25813 — Efficient and Robust Drafting with MTP (G-MTP)
- https://avelin.ai/lab/speculative-decoding-draft-acceptance-in-production/speculative-decoding-draft-acceptance-in-production.pdf
- https://astronic.io/blog/multi-token-prediction-self-speculative-decoding-2026
- https://reducto.ai/engineering/posts/speculative-decoding-throughput-latency
- https://arxiv.org/pdf/2610.02800.pdf — BitNest
- https://arxiv.org/html/2609.35188v1 — Beneath the Tokens
- https://github.com/kush-3/mtp-language-model
- https://arxiv.org/pdf/2612.37709 — FuseSpec

---

## 8. Heartbeat handoff

Next-wave queue entries appended for Phase 7:

```text
phase7_l1 | feat/phase7-l1-skill-curriculum | /workspace/WuBuPreTrain-phase7-l1 | research/swarm_wave_prompts/phase7_lane_1_skill_generalization_curriculum.md
phase7_l2 | feat/phase7-l2-paged-kv-recall | /workspace/WuBuPreTrain-phase7-l2 | research/swarm_wave_prompts/phase7_lane_2_paged_kv_recall.md
phase7_l3 | feat/phase7-l3-fastpath-kernel-fusion | /workspace/WuBuPreTrain-phase7-l3 | research/swarm_wave_prompts/phase7_lane_3_fastpath_kernel_fusion.md
phase7_l4 | feat/phase7-l4-wubuos-tool-rl | /workspace/WuBuPreTrain-phase7-l4 | research/swarm_wave_prompts/phase7_lane_4_wubuos_tool_rl.md
phase7_l5 | feat/phase7-l5-wizard-teacher-distill | /workspace/WuBuPreTrain-phase7-l5 | research/swarm_wave_prompts/phase7_lane_5_wizard_teacher_distill.md
```
