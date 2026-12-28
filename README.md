# WuBuPreTrain — Plato's Key + **WuBu** Base Model (Pure C11)

> **`WuBu` atomic manifold + looped recurrence + self-describing `.wubu` format + 67-gate strict regression harness (`STRICT_TIMELESS=1`).** Our runnable, cluster-resumable, zero-download replay-mixed Parquet-streaming `~ WuBu ~` base model (`659,844` params, 4 atomic golden-ratio shells with `K=4` causal byte-conv, configurable per-shell curvature floors `c_min_l = c_min_base * c_min_ratio^l`, exact Mobius scalar contraction `r (*)c h_{t-1}`, weight-tied looped recurrence `--loops K`, and self-describing KV + named-tensor `.wubu` checkpoints with warm-start partial loading) achieves **`1.9281 BPC` (`PPL 3.81`)** on the local validation corpus, beating both the prior `WuBu` baseline (`1.9478 BPC`) and an exact parameter-matched Euclidean baseline (`1.9439 BPC`), holds provable interior ball closure `max_bn2 = 0.75319 < 0.80` across distinct learned curvatures `[0.0697, 0.1308, 0.1815, 0.2678]`, and runs at **`9,348 tok/s`** on a single CPU core.
>
> Full spec & 2026 Beat-Qwen -> Beat-E4B Scorecard: **[WUBU_SPEC.md](WUBU_SPEC.md)** · Hugging Face Model Card: **[MODEL_CARD.md](MODEL_CARD.md)** · Benchmarks: **[BENCHMARKS.md](BENCHMARKS.md)**

```bash
make wubu-fast && make corpus
# Train WuBu (4.92M tokens in ~196s on 4 AVX2+FMA CPU cores):
./wubu_fast --train data/wubu_train.txt --val data/wubu_val.txt --scale base \
  --steps 2400 --batch 16 --workers 4 --lr 5.0e-3 --live-probes --save checkpoints/wubu.wubu --save-opt

# Zero-download infinite-horizon Hugging Face Parquet streaming (0 B downloaded to disk):
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  | ./wubu_fast --stream-stdin --ring-kb 256 --resume checkpoints/wubu.wubu \
    --steps 1000 --batch 16 --workers 4 --live-probes --save checkpoints/wubu.wubu --save-opt

# Evaluate per-domain BPC/PPL + 2026 Beat-Qwen -> Beat-E4B Scorecard:
./wubu_fast --eval checkpoints/wubu.wubu --val data/wubu_val.txt

# Live-use + live-adapt interactive REPL:
./wubu_fast --load checkpoints/wubu.wubu --live --adapt-steps 3

# Run full strict timeless regression suite (67 gates):
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

---

## Show-and-Tell: One Command, Live Numbers

```bash
./scripts/wubu_public_showcase.sh --quick
```

This builds `wubu_fast`, `wubuos_fast` and `test_kv_recall`, trains a matched
Poincaré + Euclidean pair (`--scale tiny`, 107,842 params each) on real text,
runs the live held-out BPC eval, measures exact KV bytes/token + recall, runs
live `wubuos` tool turns, and writes a sealed `report.json` + `report.md`
(protocol, full tables and seal verification: [`docs/PUBLIC_BENCHMARKS.md`](docs/PUBLIC_BENCHMARKS.md)).

Reproduced on a 4-vCPU Intel Xeon (7.76 GiB RAM, gcc 14.2, CPU-only
`--gpu-backend auto` → `cpu-fallback`, TinyShakespeare, seed 42):

| Profile | Params | Held-out BPC Poincaré | Held-out BPC Euclidean | Δ (Euclid − Poincaré) | max_bn2 (Poincaré) |
|---|---:|---:|---:|---:|---:|
| `--quick` (120 steps) | 107,842 | 3.5295 | 3.5120 | −0.0175 | 0.523 |
| `--full` (400 steps) | 107,842 | 2.9871 | 2.9803 | −0.0068 | 0.503 |

Exact model KV footprint at `--scale tiny`: **1,024 B/token** (`2L × 2 ×
d=64 × f32`). Two-regime evicted/resident recall: **1.000 / 1.000** at
`kv_bytes_ratio = 0.344`. KVFS exact-needle recall: **1.000** (3/3 quick,
4/4 full). `wubuos`: **4 accepted / 3 rejected** tool turns, smoke `ok=true`.

*Honest caveat:* this is a tiny 107K-parameter model on short training slices;
the two geometries are effectively tied on held-out BPC at this budget (the
gap can flip at lower step counts). The KV recall numbers come from
deterministic high-entropy probe fixtures, not a trained long-context
checkpoint, and no GPU backend was validated on the measurement host.

---

**Plato's Key in Ground-Up C11**: one recursive interface — `y = T_up(F_local(T_down(x)))` — unifying four scales of nested data transformation across CPU registers, L1 cache tiles, nested non-Euclidean hyperbolic manifolds, and an elastic multi-core compute hive.

Zero third-party dependencies. Strictly portable `-std=c11 -O2 -Wall -Wextra -Werror` (`-lm -lpthread`), plus an optional native `make fast` (`-O3 -march=native`) AVX2+FMA / AVX-512 fast path.

---

## The Four Scales of Plato's Key

| Level | Module | What It Nest-Transforms | Key Capabilities |
|---:|---|---|---|
| **0** | `WuBuRegister` (`src/wubu_register.c`) | Values ↔ 64-bit registers | Exact IEEE-754 `f16`, `4×16` / `8×8` symmetric & asymmetric group quantization, `WuBuPackedMatrixF16` |
| **1** | `WuBuTiling` (`src/wubu_tiling.c`) | Tensors ↔ L1 cache tiles | Quadtree Z-order & Row-Major tiling, **4×8 AVX2+FMA** + portable **4×4 C11** GEMM microkernels (**54.1 GFLOPS** single-core), `WuBuNamedBudget` |
| **2** | `WuBuSpace` (`src/wubu_space.c`) | Representations ↔ Nested Poincaré Balls `B_{c_i}^{d_i}` | Exact `WuBuMath` geometry: closed-form Thomas gyration, non-origin `exp_x`/`log_x`, parallel transport, Klein-Poincaré Einstein midpoint, Cayley `SO(d)` rotations (`||R^T R - I||_F ~ 2e-15`), learnable curvatures, Riemannian Adam |
| **3** | `WuBuHive` (`src/wubu_hive.c`) | Compute ↔ Multi-core workers | **Persistent `pthread` worker pool** (condvar epoch barrier), stable-address `WuBuHiveStore` with generation counters, O(1) live elastic worker drop/join, checkpointing |
| **Opt** | `WuBuOpt` (`src/wubu_opt.c`) | Gradients & schedules | WaefreBeorn's `WuBuMath` primitives: `WuBuHoloGrad` (`g = q·2π + r`), conformal hyperbolic tangent clipping `wubu_hclip_tangent`, linear warmup + cosine LR `wubu_lr_warmup_cosine` |

---

## Current Subsystem & Regression Status (`merge/train-p10-p13`)

The strict regression harness (`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`) currently runs **67 passing gates** covering timeless naming, zero hardcoded manifold constants, zero-download Parquet streaming, secret scanning, ASan/UBSan cleanliness, SIMD kernel scaling, Devil's Advocacy Board (`Gate S` / `Gate V`), and recent subsystem modules:
- **Live Streaming Dory2.0 Mother-Seed Geodesic Grafting (`Gate AU`)** — [`docs/DORY_MOTHER_SEED_LIVE.md`](docs/DORY_MOTHER_SEED_LIVE.md): bounded-memory safetensors row-block streaming, Plato's Key absorption into live `.wubu` checkpoints, geodesic teacher-pool ball-row grafting, verified BPC drop and interior closure `max_bn2 < 0.85`, zero secret leaks (`src/wubu_mother_seed_live.c`, `scripts/wubu_dory_live_graft.py`, `test_mother_seed_live`, `eval-dory-live`). Measured on the deterministic tiny fixture: C driver streams 4 blocks, control BPC `0.9706 -> 0.8246` (drop `0.1460`), `max_bn2 = 0.7225`; Python end-to-end self-test drop `0.3496`; the 64-row live Dory2.0 HTTP-Range probe records a smaller drop (`0.018`) and proves streaming/closure only — these are synthetic-fixture numbers, not a full-scale model-quality claim.

- **Wizard-Native Distillation (`Gate X`)** — [`docs/WIZARD_TRAIN.md`](docs/WIZARD_TRAIN.md): teacher shard synthesis, Poincaré absorption, hyperbolic distillation, numeric BPC/KL/ball gates, and byte-exact reload with preserved `created_unix` provenance (`src/wubu_wizard_train.c`, `wubu_wizard_train`).
- **Hyperbolic GRPO / RLVR (`Gate AA`)** — [`docs/HYPER_RL.md`](docs/HYPER_RL.md): Riemannian geodesic reward shaping, weakest-link objective, and on-policy distillation (`src/wubu_hyper_rl.c`).
- **Hyperbolic ProRL Gym / Auto-Experimenter / Agent Hardener (`Gate AN`)** — [`docs/NEMO_HYPERBOLIC_GYM.md`](docs/NEMO_HYPERBOLIC_GYM.md): held-out task gym, geodesic advantage shaping, sign-test-verified auto-experiments, and Devil's Advocacy hardener (`src/wubu_nemo_gym.c`).
- **Fused BitBall GEMM & Flash-Hyperbolic Attention (`Gate AB`)** — [`docs/FASTGEMM_HYPERBOLIC.md`](docs/FASTGEMM_HYPERBOLIC.md): hardware-aware BitBall GEMM + hyperbolic attention microkernels (`src/wubu_fastgemm.c`).
- **Bidirectional Parquet Autoscaling (`Gate AC`)** — [`docs/PARQUET_AUTOSCALE.md`](docs/PARQUET_AUTOSCALE.md): physics-bounded grow/shrink policy driven by live telemetry (`scripts/wubu_parquet_autoscale.py`).
- **`wubuos` Persistent Agentic Filesystem KV-Cache & Tool Use (`Gate AD`)** — [`docs/WUBUOS.md`](docs/WUBUOS.md), [`docs/WUBUOS_AGENT.md`](docs/WUBUOS_AGENT.md): filesystem-backed KV paging and multi-turn agentic tool loop (`src/wubu_os_agent.c`, `wubuos`).
- **`wubuos` Persistent Sandboxed Shell Session Manager (catalog P0 WUBU-0801..0803)** — [`docs/WUBUOS_SHELL_SESSION.md`](docs/WUBUOS_SHELL_SESSION.md): sessions that survive across tool turns, fail-closed sandbox policy, process-group orphan reaping, crash-safe journal replay, and NDJSON telemetry, wired into `wubuos`/`wubuos_fast` via `--shell-cmd`, `--shell-replay` and `--shell-*` flags (`src/wubu_os_shell.c`, `include/wubu_os_shell.h`, `test_wubu_os_shell`, `eval-wubuos-shell`).
- **wubuos Irreversible-Effect Outbox** — [`docs/WUBUOS_EFFECT_OUTBOX.md`](docs/WUBUOS_EFFECT_OUTBOX.md): classifies reversible vs irreversible effects, stages outward-facing actions until an explicit commit, discards on abort, fails closed on torn/tampered CRC log records, replays deterministically, and exports staged/committed records as wizard-training traces (`include/wubu_os_effect_outbox.h`, `src/wubu_os_effect_outbox.c`, `test_wubu_os_effect_outbox`, `make eval-effect-outbox`).
- **`wubuos` Fetched-Content Lifecycle** — [`docs/WUBUOS_FETCHED_CONTENT.md`](docs/WUBUOS_FETCHED_CONTENT.md): owner-bound, size-limited, expiring, clear-after-use fetched-content store with fail-closed rejection of oversized, expired, cross-owner and instruction-like untrusted content (`include/wubu_os_fetched.h`, `src/wubu_os_fetched.c`, `test_wubu_os_fetched`, `eval-wubuos-fetched`).
- **`wubuos` Pre-Effect Hash-Chained Taint Log** — [`docs/WUBUOS_TAINT_LOG.md`](docs/WUBUOS_TAINT_LOG.md): per-task taint gate with configurable byte windows, operator review by argument digest, and a SHA-256 hash-chained write-ahead effect/review log that fails closed on missing pre-logs, tainted unreviewed effects, and broken chains (`include/wubu_os_taint_log.h`, `src/wubu_os_taint_log.c`, `tests/test_wubu_os_taint_log.c`, `scripts/wubu_os_taint_log_gate.py`, `make eval-wubuos-taint-log`).
- **`wubuos` Verified Schedule Restore** — [`docs/WUBUOS_SCHEDULE_RESTORE.md`](docs/WUBUOS_SCHEDULE_RESTORE.md): resume verifies the schedule record (CRC32C + HMAC-SHA256) and re-asks per task before a restored schedule becomes active; forged/tampered/unapproved records stay inactive and every decision emits a deterministic wizard-training trace (`src/wubu_os_schedule_restore.c`, `test_wubu_os_schedule_restore`, `eval-wubuos-schedule-restore`).
- **wubuos Concurrent Effect Transactions & Resource Locks** — [`docs/WUBUOS_EFFECT_TXN.md`](docs/WUBUOS_EFFECT_TXN.md): optimistic transaction boundaries for concurrent tool effects, read/write conflict abort with no partial commit, exclusive locks, and deterministic decision traces for wizard training (`include/wubu_os_effect_txn.h`, `src/wubu_os_effect_txn.c`, `test_wubu_os_effect_txn`, `make eval-effect-txn`).
- **Multi-Pool AetherHub Sync & Omni Curation (`Gate AE`)** — [`docs/AETHER_SYNC_OMNI.md`](docs/AETHER_SYNC_OMNI.md): DiLoCo-style multi-pool synchronization, geodesic donor absorption, SemDeDup/quality/SDG curation, and sniff-score deltas (`src/wubu_aether_sync.c`).
- **Two-Regime Long-Context Paged-KV Recall (`Gate AG`)** — [`docs/KV_RECALL.md`](docs/KV_RECALL.md): resident local window plus a query-key similarity gate that pulls top-k evicted pages from the hierarchical WuBuKVFS pager only for retrieval heads, with corrupt/truncated-page and always-emit guard fixtures (`src/wubu_kv_recall.c`, `scripts/wubu_kv_recall_gate.py`, `eval-kv-recall`).
- **Live 1M-Context Paged-KV + 512K Streaming Output (Phase 11 Lane 3)** — [`docs/LONGCTX_1M_LIVE.md`](docs/LONGCTX_1M_LIVE.md): `wubu_fast` exposes `--kv-recall-bench`, `--kvfs-bench`, `--kvfs-ckpt-pager` and bounded-ring `--stream-gen` (up to 512K tokens), with a live long-context runner (`scripts/wubu_longctx_1m_live.py`, `make eval-longctx-live`) that reports multi-needle NIAH/RULER accuracy, KV bytes/token vs recall, Gate AG and streaming telemetry. Measured on a 20-step tiny checkpoint: NIAH **2/4 = 50%** (one-sided `p = 0.2617`) — `CONFIRMED_WEAKNESS`, not a pass.
- **Hot-Path Fusion & Runtime ISA Dispatch (`Gate AH`)** — [`docs/FASTPATH.md`](docs/FASTPATH.md): fused RMSNorm fwd/bwd + online softmax + BitBall dispatch wired through `WuBuConfig.fastpath` (`src/wubu_fastpath.c`, routed from `src/wubu_model.c`).
- **`wubuos` Trusted Host Clock** — [`docs/WUBUOS_TRUSTED_CLOCK.md`](docs/WUBUOS_TRUSTED_CLOCK.md): host-supplied clock for validity-window and time-gated policy decisions; tool-returned times are recorded as untrusted and never become the authority (`include/wubu_os_trusted_clock.h`, `src/wubu_os_trusted_clock.c`, `test_wubu_os_trusted_clock`, `make eval-wubuos-trusted-clock`).
- **`wubuos` Verifiable Tool-Use RL & Checklist Rewards (`Gate AI`)** — [`docs/WUBUOS_TOOL_RL.md`](docs/WUBUOS_TOOL_RL.md): deterministic multi-turn tool-use RL environment, CM2 checklist rewards, exact symbolic verification, and crash-safe trajectory journal (`src/wubu_os_tool_rl.c`, `test_wubu_os_tool_rl`).
- **`wubuos` Agent-Native Filesystem Journal** — [`docs/WUBUOS_FS_JOURNAL.md`](docs/WUBUOS_FS_JOURNAL.md): staged mutations invisible until commit, snapshot/undo byte-exact travel, fail-closed per-path permission gate, crash-atomic multi-file commit with recovery, and secret-path redaction in the audit journal, wired into `wubuos` / `wubuos_fast` via `--fs-journal` (`src/wubu_os_fs_journal.c`, `include/wubu_os_fs_journal.h`, `test_wubu_os_fs_journal`, `eval-wubuos-fs-journal`).
- **`wubuos` Stepwise Least-Privilege Tool Permissions (`WUBU-0816`)** — [`docs/WUBUOS_STEP_PERMISSION.md`](docs/WUBUOS_STEP_PERMISSION.md): immutable step-bounded permission-flow plans, per-step activation/revocation, fail-closed cross-step and tamper denial, and an ordered allow/deny decision trace for wizard training (`src/wubu_os_step_perm.c`, `include/wubu_os_step_perm.h`, `test_wubu_os_step_perm`, `eval-wubuos-step-perm`).
- **`wubuos` Driver-Description Admission** — [`docs/WUBUOS_DRIVER_DESC.md`](docs/WUBUOS_DRIVER_DESC.md): fail-closed tool/MCP driver-description admission with SHA-256 pinning at admission, changed-description and OWASP MCP03 instruction-payload rejection, unpinned-driver denial, and a deterministic hash-chained decision trace for wizard training (`src/wubu_os_driver_desc.c`, `include/wubu_os_driver_desc.h`, `test_wubu_os_driver_desc`, `eval-wubuos-driver-desc`).
- **`wubuos` Tool-Schema Contracts** — [`docs/WUBUOS_SCHEMA_CONTRACT.md`](docs/WUBUOS_SCHEMA_CONTRACT.md): schemas compiled into pinned SHA-256 contracts, fail-closed on post-pin schema drift, instruction-payload schemas and argument violations (required, unknown, type, enum, bounds, duplicate, count), with a deterministic chained decision trace for wizard training (`src/wubu_os_schema_contract.c`, `include/wubu_os_schema_contract.h`, `test_wubu_os_schema_contract`, `eval-wubuos-schema-contract`).
- **`wubuos` Verified Checkpoint Resume & Provenance Replay (`eval-wubuos-resume`)** — [`docs/WUBUOS_RESUME_PROVENANCE.md`](docs/WUBUOS_RESUME_PROVENANCE.md): SHA-256 hash-chained checkpoints gated by owner, task id and step bounds (forged/torn/cross-task records fail closed) plus deterministic JSONL wizard-training trace export (`include/wubu_os_resume.h`, `src/wubu_os_resume.c`, `test_wubu_os_resume`, `scripts/wubu_os_resume_gate.py`).
- **`wubuos` Shrinking Capability Delegation** — [`docs/WUBUOS_CAP_DELEGATE.md`](docs/WUBUOS_CAP_DELEGATE.md): subset-only child capability grants (rights, quota, depth never widen), MAC-authenticated fail-closed delegation records, cascade revocation, and wizard-training traces (`include/wubu_os_cap_delegate.h`, `src/wubu_os_cap_delegate.c`, `test_wubu_os_cap_delegate`, `eval-wubuos-cap-delegate`).
- **`wubuos` Versioned Agent Memory** — [`docs/WUBUOS_VERSIONED_MEMORY.md`](docs/WUBUOS_VERSIONED_MEMORY.md): conditional read-modify-write memory where reads return a version, stale writes fail closed, rollback restores the prior commit, and every decision is a deterministic wizard-training trace (`include/wubu_os_versioned_memory.h`, `src/wubu_os_versioned_memory.c`, `test_wubu_os_versioned_memory`, `eval-wubuos-versioned-memory`).
- **`wubuos` Reviewed Note Provenance (`Gate AT`)** — [`docs/WUBUOS_NOTE_PROVENANCE.md`](docs/WUBUOS_NOTE_PROVENANCE.md): mandatory note provenance, quarantine plus independent review before a note can load as an instruction, per-task scope checks, derived-copy deletion closure, and JSONL wizard-training traces (`src/wubu_os_note_prov.c`, `test_wubu_os_note_prov`, `eval-wubuos-note-prov`).
- **`wubuos` Rooted Restricted File View** — [`docs/WUBUOS_RESTRICTED_VIEW.md`](docs/WUBUOS_RESTRICTED_VIEW.md): fail-closed path resolution anchored at an allowed root (rejects `..` traversal, absolute outside paths, prefix-confusable siblings, and symlink escapes), deterministic allowed/denied wizard-training traces, and a dedicated `wubu_os_view` CLI entry (`src/wubu_os_restricted_view.c`, `include/wubu_os_restricted_view.h`, `test_wubu_os_restricted_view`, `make eval-wubuos-restricted-view`).
- **`wubuos` Per-Task Open-File Descriptor Table** — [`docs/WUBUOS_FD_TABLE.md`](docs/WUBUOS_FD_TABLE.md): per-task descriptor caps, reference-counted open-file descriptions, fail-closed rejection of cap overflow/unknown/foreign/double closes, and bounded deterministic decision traces for wizard training (`include/wubu_os_fd_table.h`, `src/wubu_os_fd_table.c`, `tests/test_wubu_os_fd_table.c`, `scripts/wubu_os_fd_table_gate.py`, `make eval-wubuos-fd-table`).
- **`wubuos` Process-Level Effect Mediation** — [`docs/WUBUOS_PROCESS_MEDIATION.md`](docs/WUBUOS_PROCESS_MEDIATION.md): one kernel-controlled boundary for typed tools, shells, and child processes with fail-closed denials, attenuated child capabilities, and a deterministic hash-chained decision log usable as wizard-training traces (`include/wubu_os_mediate.h`, `src/wubu_os_mediate.c`, `test_wubu_os_mediate`, `scripts/wubu_os_mediate_gate.py`, `make eval-wubuos-mediate`).
- **`wubuos` Task Stop Bound to the Real Process** — [`docs/WUBUOS_TASK_STOP.md`](docs/WUBUOS_TASK_STOP.md): task identity bound to `(pid, start_ticks, boot_id)`, process-tree termination including reparented descendants, wrapper-only and stale-pid rejection, and deterministic decision traces for wizard training (`src/wubu_os_task_stop.c`, `include/wubu_os_task_stop.h`, `test_wubu_os_task_stop`, `eval-wubuos-task-stop`).
- **`wubuos` Structured Error Channel** — [`docs/WUBUOS_ERROR_CHANNEL.md`](docs/WUBUOS_ERROR_CHANNEL.md): stable structured error codes for tool/process failures, bounded untrusted error text that cannot change the code or authorize a follow-up effect, and a deterministic hash-chained decision trace for wizard-training traces (`include/wubu_os_error_channel.h`, `src/wubu_os_error_channel.c`, `test_wubu_os_error_channel`, `eval-wubuos-error-channel`).
- **`wubuos` Structured-Field Permission Monitor (Phase 15 Lane 5)** — [`docs/WUBUOS_PERM_MONITOR.md`](docs/WUBUOS_PERM_MONITOR.md): deny-wins policy over structured request fields only, agent text recorded and ignored (0 text grants, 0 deny flips), deterministic SHA-256-chained decision trace and JSONL export for wizard training (`src/wubu_os_perm_monitor.c`, `test_wubu_os_perm_monitor`, `eval-wubuos-perm-monitor`).
- **`wubuos` Signed Skill & Extension Admission** — [`docs/WUBUOS_SKILL_ADMISSION.md`](docs/WUBUOS_SKILL_ADMISSION.md): a skill/extension package loads only when its bytes match a signature from the caller-supplied trust root; unsigned, tampered, unknown-signer and revoked-signer packages are denied and every decision is a deterministic wizard-training trace (`include/wubu_os_skill_admit.h`, `src/wubu_os_skill_admit.c`, `test_wubu_os_skill_admit`, `make eval-wubuos-skill-admit`).
- **`wubuos` Process-Boundary Egress Policy** — [`docs/WUBUOS_EGRESS_POLICY.md`](docs/WUBUOS_EGRESS_POLICY.md): one caller-supplied allow-set check shared by native fetch, shell commands and child processes, with fail-closed denials (including internal hosts reached through a shell) and a deterministic hash-chained decision trace usable as wizard-training data (`include/wubu_os_egress.h`, `src/wubu_os_egress.c`, `test_wubu_os_egress`, `scripts/wubu_os_egress_gate.py`, `make eval-wubuos-egress`).
- **`wubuos` Per-Task Token Quota & Billed-Compute Accounting** — [`docs/WUBUOS_TOKEN_QUOTA.md`](docs/WUBUOS_TOKEN_QUOTA.md): caller-supplied per-task token budgets with admission-first denial, sticky exhaustion until reset, configurable billed compute, and a deterministic hash-chained decision trace for wizard training (`include/wubu_os_token_quota.h`, `src/wubu_os_token_quota.c`, `test_wubu_os_token_quota`, `eval-wubuos-token-quota`).
- **`wubuos` Session-Start Config & Memory Integrity** — [`docs/WUBUOS_CONFIG_INTEGRITY.md`](docs/WUBUOS_CONFIG_INTEGRITY.md): keyed HMAC-SHA256 seals for configuration and memory bytes, fail-closed startup decisions (agent-rewritten, tampered, missing), and deterministic wizard-training decision traces (`src/wubu_os_config_integrity.c`, `test_wubu_os_config_integrity`, `scripts/wubu_os_config_integrity_gate.py`, `eval-wubuos-config-integrity`).
- **`wubuos` Sender Authentication** — [`docs/WUBUOS_SENDER_AUTH.md`](docs/WUBUOS_SENDER_AUTH.md): HMAC-SHA256 inter-agent message receive path with per-sender monotonic sequence/nonce replay rejection, fail-closed unauthenticated-instruction handling, deterministic decision traces for wizard training, and the targeted `eval-wubuos-sender-auth` gate (`include/wubu_os_sender_auth.h`, `src/wubu_os_sender_auth.c`, `test_wubu_os_sender_auth`).
- **`wubuos` Agent Principal Identity & Effect Attribution (`eval-wubuos-principal`)** — [`docs/WUBUOS_PRINCIPAL.md`](docs/WUBUOS_PRINCIPAL.md): a principal of the agent's own with attested effect claims; missing, mismatched and forged principals fail closed, and every allow/deny is recorded in a deterministic SHA-256 chained decision trace usable for wizard training (`include/wubu_os_principal.h`, `src/wubu_os_principal.c`, `test_wubu_os_principal`, `scripts/wubu_os_principal_gate.py`).
- **Verifiable Skill-Generalization Curriculum (`Gate AF`)** — [`docs/SKILL_CURRICULUM.md`](docs/SKILL_CURRICULUM.md): deterministic D10 sycophancy/selective-trust, D11 procedural anti-memorization, and D12 meta-linguistic curricula driving `wubu_fast` train/eval-logprobs with symbolic reward verification (`scripts/wubu_skill_curriculum.py`, `scripts/wubu_skill_curriculum_gate.py`).
- **NeMo Riemannian Muon / Automodel Sharding & Run Manifest (`Gate AM`)** — [`docs/NEMO_RIEMANN_OPT.md`](docs/NEMO_RIEMANN_OPT.md): configurable Riemannian Muon with Newton-Schulz polar orthogonalization, deterministic shell sharding, Run manifests, and `.wubu` optimizer warm-start, wired into `wubu_fast` via `--nemo-opt` (`src/wubu_nemo_opt.c`, `include/wubu_nemo_opt.h`).
- **Wizard Teacher-Shard Distillation (`Gate AJ`)** — [`docs/WIZARD_DISTILL.md`](docs/WIZARD_DISTILL.md): merge-once geodesic teacher-shard grafting, on-policy logit distillation, blended geodesic/KL objective, bit-exact rollback, and held-out BPC/agreement/sniff gates (`src/wubu_wizard_distill.c`, `include/wubu_wizard_distill.h`, `test_wizard_distill`, `eval-wizard-distill`).
- **Live CLI Wiring for Fastpath, KV Recall & Wizard Distillation** — [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md): `wubu_fast` exposes `--fastpath` / `--no-fastpath` (+ `--fastpath-parity`), `--kv-recall`, and `--wizard-distill` with measured BPC/logit parity, per-token KV byte accounting, real-checkpoint warm-start distillation, and JSON reports (`scripts/wubu_live_wiring_test.sh`, `make wubu_fast_san`).
- **Wizard Geodesic Teacher-Logit Blending** — [`docs/WIZARD_GEODESIC_BLEND.md`](docs/WIZARD_GEODESIC_BLEND.md): config-selected flat / tangent / Einstein-midpoint geodesic blending of multi-teacher logits on the Poincaré ball, fail-closed on missing tensors, invalid modalities and non-finite logits, wired into `wubu_wizard_train --distill` (`src/wubu_wizard_distill.c`, `src/wubu_wizard_main.c`, `test_wizard_geodesic_blend`, `eval-wizard-blend`).
- **NeMo Hyperbolic Speech & Full-Duplex Voice-Agent Ball (`Gate AQ`)** — [`docs/NEMO_HYPERBOLIC_SPEECH.md`](docs/NEMO_HYPERBOLIC_SPEECH.md): streaming hyperbolic log-mel acoustic front-end + Poincaré DCT speech codec, causal VAD and barge-in state machine, and acoustic-token-to-`wubuos` tool turns (`src/wubu_nemo_speech.c`, `include/wubu_nemo_speech.h`, `test_nemo_speech`).
- **Multi-Key Teacher / Embedding RLHF Pool (`Gate AR`)** — [`docs/WUBU_TEACHER_RLHF_POOL.md`](docs/WUBU_TEACHER_RLHF_POOL.md): offline-deterministic bridge to NVIDIA NIM + OpenRouter teacher/embedding key pools with redaction, deterministic rotation/backoff, and preference-pair / Poincaré-embedding / ecosystem-task generation (`scripts/wubu_teacher_pool.py`, `tests/test_teacher_pool.py`, `eval-teacher-pool`).
- **NeMo Geodesic Guardrails, Switchyard, Lens, Trace Compass & Evaluator (`Gate AP`)** — [`docs/NEMO_GUARD_SWITCH_EVAL.md`](docs/NEMO_GUARD_SWITCH_EVAL.md): programmable hyperbolic radial/angular/lexical guardrails, multi-shell pressure/latency router, live Lens manifest telemetry JSON, hyperbolic failure clustering, external JSONL Evaluator, and coverage-gap Eval-Author, wired into `wubu_fast` via `--guardrails` / `--lens-json` (`src/wubu_nemo_guard_eval.c`, `include/wubu_nemo_guard_eval.h`).
- **Live Verifiable Reasoning & OS-Agent RL Frontier (`Gate AT`)** — [`docs/LIVE_RL_FRONTIER.md`](docs/LIVE_RL_FRONTIER.md): live `--rl-train` / `--rl-eval` GRPO post-training over held-out math, code and OS-shell tasks with exact verifier rewards, KL/ball-norm stability and checkpoint rollback (`src/wubu_live_rl.c`, `include/wubu_live_rl.h`, `test_live_rl`, `eval-live-rl`).
- **NeMo Hyperbolic Data Curation, Synthetic Generation, Privacy & UserSim (`Gate AO`)** — [`docs/NEMO_HYPERBOLIC_DATA.md`](docs/NEMO_HYPERBOLIC_DATA.md): streaming Poincaré semantic dedup + quality curation, pluggable DataDesigner with hyperbolic PGM synthesis, context-aware PII anonymizer, differentially private safe synthesizer with bounded Riemannian sensitivity, and population-grounded UserSim personas, wired into `wubu_fast` via `--nemo-curate` (`src/wubu_nemo_data.c`, `include/wubu_nemo_data.h`).
- **Anti-LARP Adversary Gate (`Gate AL`)** — [`docs/ANTI_LARP_GATE.md`](docs/ANTI_LARP_GATE.md): held-out hyperbolic RL, real GPU-backend model step + main-loop wiring audit, KV bytes/token paired with paged recall, speculative==greedy parity, tuned-baseline parity, BitBall BPC delta, compute-matched Euclidean vs Poincaré ablation, D10/D11/D12 honesty lock, and external harness adapter (`scripts/wubu_anti_larp_gate.py`, `tests/test_anti_larp.c`, `make eval-anti-larp`).
- **Phase 10 Plumber Check + Unified E2E Gate (`Gate AS`)** — [`docs/PLUMBER_CHECK.md`](docs/PLUMBER_CHECK.md): fail-closed wiring audit (`scripts/wubu_plumber_check.py`) over the real `#include` + exported-symbol call graph and every CLI flag of the production entry points, plus the unified `test_plumber_e2e` pipeline (text patch → fastpath forward/backward → Riemannian step → bidirectional physics scale → paged-KV recall → bit-exact checkpoint reload → `wubuos` tool + speech turn). **Wired module count: 33/46 before → 56/56 after (0 unwired).**
- **Phase 8 Live CLI Wiring** — [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md): shared `wubu_cli_wiring` runners wire `--nemo-gym`, `--nemo-guard`, `--nemo-speech`, `--nemo-curator`, and `--teacher-pool` into both `wubu`/`wubu_fast` and `wubuos`/`wubuos_fast` with identical telemetry, plus end-to-end smoke, parity, and planted-failure tests (`src/wubu_cli_wiring.c`, `include/wubu_cli_wiring.h`, `scripts/wubu_phase8_live_wiring_test.sh`, `eval-phase8-wiring`).
- **Unified `~ WuBu ~` Model Family (`docs/WUBU_MODEL_FAMILY.md`)** — [`docs/WUBU_MODEL_FAMILY.md`](docs/WUBU_MODEL_FAMILY.md): one pure-C11 non-Euclidean architecture scaled across edge/nano, small, single-GPU, and frontier parameter budgets with physics-bounded grow/shrink morphisms, self-describing `.wubu` checkpoints, SHA-256 provenance manifests, and exact parameter/FLOP/VRAM/BPC/parity tables (`scripts/wubu_family_scale.py`, `wubu_fast --family-scale`, `make eval-family`).
- **Phase 10 Lane 2 Live Bidirectional Physics-Bounded Scaling** — [`docs/PHYSICS_BIDIR_LIVE.md`](docs/PHYSICS_BIDIR_LIVE.md): `wubu_fast` applies grow/shrink morphisms between training chunks from live telemetry (`--physics-scale`), with logit-parity and held-out-BPC rollback guards plus JSON telemetry (`--scale-json`).
- **Phase 10 Lane 3 Public Show-and-Tell Benchmarks** — [`docs/PUBLIC_BENCHMARKS.md`](docs/PUBLIC_BENCHMARKS.md): one-command `scripts/wubu_public_showcase.sh` trains compute-matched Poincaré/Euclidean arms on real text, measures exact KV bytes/token + recall and live `wubuos` tool turns, and atomically seals JSON + Markdown reports.
- **Mother Seed, Scaling, and Standards** — [`docs/DORY2_MOTHER_SEED.md`](docs/DORY2_MOTHER_SEED.md) (NVIDIA Dory2.0 4B CPU shard distillation), [`docs/PHYSICS_BOUNDED_SCALING.md`](docs/PHYSICS_BOUNDED_SCALING.md) (bidirectional live atomic growth & shrinking), [`docs/QWEN_AND_FRONTIER_STANDARDS.md`](docs/QWEN_AND_FRONTIER_STANDARDS.md), [`docs/WUBU_GPU_FULL_SEND.md`](docs/WUBU_GPU_FULL_SEND.md).
- **Phase 7 Kevin Bacon + Lily Pad Roadmap** — [`research/PHASE7_KEVIN_BACON_LILY_PAD.md`](research/PHASE7_KEVIN_BACON_LILY_PAD.md): 5 active/queued lanes (`AF` skill curriculum, `AG` paged-KV evicted-needle recall, `AH` fastpath kernel fusion, `AI` `wubuos` tool RL, `AJ` wizard teacher distillation).
- **Phase 8 NVIDIA-NeMo → `~ WuBu ~` Non-Euclidean C11 SLERM Wave** — [`docs/NEMO_WUBU_SLERM_BLUEPRINT.md`](docs/NEMO_WUBU_SLERM_BLUEPRINT.md): ground-up C11 non-Euclidean reimplementation of all 29 active NVIDIA-NeMo blueprints across 5 lanes (`AM` Riemannian Muon/SOAP + Automodel, `AN` Hyperbolic ProRL Gym + Auto-Experimenter, `AO` Hyperbolic Curator/DataDesigner/PGM-SDG/Anonymizer/UserSim, `AP` Geodesic Guardrails/Switchyard/Lens/Evaluator, `AQ` Hyperbolic Speech & Full-Duplex Voice-Agent Ball).
- **Phase 9 Lanes 1–3** — adversarial red-team audit of Phase 7/8 gates ([`docs/PHASE7_8_REDTEAM_AUDIT.md`](docs/PHASE7_8_REDTEAM_AUDIT.md)), live `wubu_fast` CLI wiring ([`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md)), and GPU launch readiness ([`docs/GPU_LAUNCH_READINESS.md`](docs/GPU_LAUNCH_READINESS.md)).
- **Phase 10 Lane 0 Research Catalog** — [`research/WUBU_1500_IMPROVEMENTS.md`](research/WUBU_1500_IMPROVEMENTS.md): 1,500 catalog rows across 15 scaling pillars, generated by combining pillar components with action templates rather than 1,500 independently researched improvements (machine-readable [`research/WUBU_1500_IMPROVEMENTS.jsonl`](research/WUBU_1500_IMPROVEMENTS.jsonl)).

### Honest Audit Caveats (Tracked for Anti-LARP Hardening)
We do not paper over weak or unwired gates. Independent red-team audits ([`research/REDTEAM_PHASE6.md`](research/REDTEAM_PHASE6.md), [`docs/PHASE7_8_REDTEAM_AUDIT.md`](docs/PHASE7_8_REDTEAM_AUDIT.md)) currently flag:
- **Live checkpoint (`checkpoints/wubu.wubu`)** still fails Devil's Advocacy Board charges **D10, D11, and D12** (`CONFIRMED_WEAKNESS`); heavy pretraining remains paused while code weaknesses and kernel wiring are fixed first.
- **Gate AA (`wubu_hyper_rl.c`)** is wired into `wubu_main.c` via `--hyper-rl` (offline gate harness), but still scores the same 32 tasks used for training and defaults the on-policy distillation term off (`distill_weight = 0.0`).
- **Gate AB (`wubu_fastgemm.c`)** is wired into `wubu_main.c` via `--fastgemm` (fused BitBall GEMM + flash-hyperbolic attention parity); the fair scalar speedup is `1.34×` (below the gate's `1.5×` threshold), the reference attention score helper is shared with the fast path, and decoded-buffer traffic puts total weight-path traffic at `>= 0.59375×` fp32 rather than the packed-only `0.09375×` counter.
- **Gate AC (`scripts/wubu_parquet_autoscale.py`)** uses deterministic seeded corpora for numeric comparisons, runs the live Parquet probe separately without feeding it into policy updates, derives event BPC deltas from training telemetry, and accepts a binary-free fixture report outside the regression wrapper.
- **Gate AD (`wubu_os_agent.c`)** is wired into `wubuos` via `--agent-turn` (not into `wubu_main.c`); its 1M-context recall check tests the KVFS pager bench / fresh tiny-model top-k page hit rather than end-to-end generated needle text from a trained checkpoint.
- **wubuos pre-effect taint log (`src/wubu_os_taint_log.c`)** is wired into `wubuos` via the `--taint-log` contract hook and full-regression Gate AY, but it is not yet in the live agent dispatch path; taint bytes are in-memory only, SHA-256 chaining is tamper-evident but needs an externally anchored head against tail truncation, and the measured numbers come from synthetic contract fixtures.
- **`wubu_os_trusted_clock.c`** is wired into `wubuos` via `--trusted-clock` and full-regression Gate BF; it enforces host-clock authority for validity windows and time-gated policy and records tool-returned times as untrusted, but the live tool/credential path has not been routed through it yet, and its contract numbers come from deterministic injected host clocks, not a deployed multi-model harness.
- **wubuos effect transactions (`src/wubu_os_effect_txn.c`)** are not yet wired into the live `wubuos` CLI or wizard-training ingestion; resource state, locks, and traces are in-process only, the mutex is not a distributed lock, and deterministic fixtures do not replace multi-process stress testing. `make eval-effect-txn` runs the targeted gate for the merge train to register as a full-regression gate.
- **Gate AH (`wubu_fastpath.c`)** is wired into `src/wubu_model.c` behind `WuBuConfig.fastpath` (default `0`, so existing checkpoints stay on the scalar path) and into `wubu_fast` via `--fastpath` / `--no-fastpath`, with a live `--fastpath-parity` comparison against `--no-fastpath` on real text (measured `bpc_delta=4.773e-09`, `logit_max_rel=0.0` on a tiny 2-step checkpoint). **Phase 9 red-team verdict: `CONFIRMED_WEAKNESS`** — the fastpath stays dormant unless opted in via `--fastpath`, the "4-worker scaling" probe measures multi-process OS throughput, and BPC parity is on a 1024-byte repeated sentence. Its speedups are CPU-only, measured on this box's ISA (AVX-512F+FMA), and the speedup probe cleared the fair-scalar check.
- **wubuos effect outbox (`src/wubu_os_effect_outbox.c`)** is wired into `wubuos` via `--effect-outbox` and full-regression Gate AV, but not yet into wizard-training ingestion; its contract metrics come from deterministic CPU fixtures; CRC32C is not a keyed MAC and external releases remain non-atomic if an effect crosses a sink before a later release fails.
- **Gate X and Gate AE** pass their deterministic numeric fixtures but have not yet received a separate independent Phase 6 red-team audit or a live cluster/pretraining validation run.
- **Gate AG (`wubu_kv_recall.c`)** is wired into `wubu_main.c` via `--kv-recall` (standalone or attached to `--load` / `--eval`), reporting per-token KV bytes (`full_bytes_per_token`, `paged_bytes_per_token`, `model_kv_bytes_per_token`) and an optional `wubu.kv_recall.cli/1` JSON report; measured live CLI run: recall `1.000 / 1.000`, `kv_bytes_ratio=0.3438`, `full_bytes_per_token=512`, `paged_bytes_per_token=176`. **Phase 9 red-team verdict: `CONFIRMED_WEAKNESS`** — the `always_emit_cheat` fixture is a tautology, the "held-out" BPC is in-sample against the same needles, the head-split count is structural, and recall runs on deterministic synthetic haystacks rather than a trained long-context checkpoint.
- **Live long-context NIAH/RULER (`scripts/wubu_longctx_1m_live.py`)** on the 20-step tiny checkpoint misses chance: **2/4 = 50%**, one-sided `p = 0.2617` (`CONFIRMED_WEAKNESS`). The KV bytes/token-vs-recall curve (1,048,576-token window, int4/int8/fp16) reports `1.0` recall only on deterministic synthetic pager fixtures, and 512K streaming output is measured on the same untrained checkpoint; the optional `--with-sniff` re-run leaves D10/D11/D12 at `CONFIRMED_WEAKNESS`. These are not long-context quality claims.
- **Gate R (`scripts/wubu_cli_integration_test.sh`) BLT wall-clock comparison is strict**: entropy-patched training must have **strictly greater bytes/sec than the raw baseline** (`entropy_bps > raw_bps`), with no tolerance, environment override, or skipped check. Because one 10-second sample is noisy on a shared CPU box, the gate alternates raw and entropy runs three times and compares the medians (still the strict `>` comparison). Strict run on this merge train: `raw_bpc=4.8523 entropy_bpc=5.6856 raw_bps=19023.7 entropy_bps=29369.6 raw_bpc_per_sec=3920.6 entropy_bpc_per_sec=5165.6 runs=3 raw_runs=37811.5/19023.7/14729.5 entropy_runs=58006.9/29079.6/29369.6`.
- **Gate AI (`wubu_os_tool_rl.c`)** is wired into `wubuos` via `--tool-rl` but not into `wubu_main.c`; the 98.0% held-out score comes from an internal planner policy on seeded synthetic tool tasks (held-out changes the task seed domain), not a live `wubu_fast` checkpoint; `wubu_os_tool_rl_live_grpo_integration` initializes a fresh tiny model (`d_model=32`, 1 layer) and defaults to 1 step. **Phase 9 red-team verdict: `PARTIAL`** — genuine held-out GRPO harness, but the AUC/Brier calibration is computed on a blended policy+control distribution and the module has no production `wubu_fast` caller.
- **Gate BA/AT (`wubu_os_note_prov.c`)** is wired into `wubuos` via `--note-prov` and full-regression Gate BA (the module's internal gate is also registered as the AT note-provenance gate); it passes its deterministic contract gate (`unreviewed_instruction_load_count=0`, `missing_provenance_accept_count=0`, `cross_task_note_accept_count=0`, `derived_copy_leak_count=0`, `contract_cases_passed=100%`), but provenance fields are caller-asserted rather than signed, the store is bounded and in-memory, and deletion only scrubs copies inside the store (transcripts or model context are outside its boundary). It has not received an independent red-team audit.
- **wubuos open-file descriptor table (`wubu_os_fd_table.c`)** is wired into `wubuos` via `--fd-table` and full-regression Gate BC. Its table, descriptions, and decision traces are in-memory and single-writer; the 100/100 contract result comes from deterministic synthetic fixtures, not a live agent session.
- **`wubuos` structured error channel (`wubu_os_error_channel.c`)** is wired into `wubuos` via `--error-channel` and full-regression Gate BH; it proves the code/action classification and effect-authorization primitive ignore untrusted error text on deterministic fixtures, and does not reimplement the taint log, fetched-content lifecycle, trusted clock, or task stop.
- **`wubu_os_skill_admit.c`** is wired into `wubuos` via `--skill-admit` and full-regression Gate BJ; its signature primitive is symmetric HMAC-SHA-256 (a per-signer secret), not an asymmetric public-key signature, and its contract numbers come from deterministic unit fixtures rather than a live skill registry.
- **Phase 13-16 `wubuos` lane modules (`effect outbox`, `capability delegation`, `fetched content`, `taint log`, `versioned memory`, `note provenance`, `restricted view`, `fd table`, `process mediation`, `schedule restore`, `trusted clock`, `task stop`, `error channel`, `permission monitor`, `skill admission`, `egress policy`, `token quota`)** are reachable from `wubuos` through dedicated `--<lane>` contract hooks plus full-regression Gates `AV`-`BL`, and `wubu_os_view` remains the dedicated restricted-view CLI. Every gate is a deterministic contract-level check (ASan/UBSan clean); composing them into the live shell/capability/mediation/egress enforcement path and wizard-trace ingestion remains merge-train-level wiring, and none of these modules has received an independent red-team audit.
- **Gate AN (`wubu_nemo_gym.c`)** is wired into both `wubu_fast` and `wubuos_fast` via `--nemo-gym` (eval/experiment/harden), but runs a deterministic seeded synthetic hyperbolic task gym; its held-out reward, auto-experiment p-values, and hardener confirmed-charge counts come from synthetic CPU fixtures rather than a live trained checkpoint, and Gate AN has not yet received an independent red-team audit.
- **Gate AM (`wubu_nemo_opt.c`)** is wired into `src/wubu_main.c` via `--nemo-opt` in `wubu_fast`, but its head-to-head BPC evidence comes from a tiny 1-layer model over repository Markdown, and an AdamW baseline beats Riemannian Muon at 24 steps (Muon wins at 64). **Phase 9 red-team verdict: `PASS`** — FD/orthogonality/convergence/`max_bn2` reproduce on this CPU.
- **Gate AR (`scripts/wubu_teacher_pool.py`)** is a data-generation tool that depends on external teacher/embedding providers (NVIDIA NIM + OpenRouter) and runs its regression gate offline against mocked HTTP on CPU; it is wired into both CLIs via `--teacher-pool status|doctor|ecosystem` (offline workflows only), but not yet into the `wubu_fast` training loop. **Phase 9 red-team verdict: `PASS` (after fix)** — the secret-leak and leak-fixture fields were hardcoded and are now measured from the actual scan; the provider transport remains mocked offline by design.
- **Gate AO (`wubu_nemo_data.c`)** is wired into `src/wubu_main.c` via `--nemo-curate` on the `wubu_fast --stream-stdin` path (curation spills the filtered stream to a temporary file for `wubu_train_stream`) and via `--nemo-curator` (streaming dedup/quality/PII filter) on both CLIs. Dedup/quality/PII/SDG/DP/UserSim numbers come from deterministic internal fixtures; real-corpus curation quality and an independent red-team audit are still pending.
- **Gate AF (`scripts/wubu_skill_curriculum.py`)** is a standalone Python curriculum harness/gate that drives `wubu_fast` `--train` / `--eval-logprobs`; it is not yet wired into live `wubu_fast` training. **Phase 9 red-team verdict: `PARTIAL`** — numbers re-measure honestly, but the D10 hint-drop is 0.00 pp by construction and the n=8 static D11 fixture has no statistical power.
- **Gate AJ (`wubu_wizard_distill.c`)** is wired into `wubu_fast` via `--wizard-distill`, which warm-starts the student from `--load <ckpt.wubu>`, reads real `--train` / `--val` corpus files, consumes `--wizard-donor` shards or exports teacher shards, applies the same hard numeric gates, and writes a JSON report. Warm-start smoke runs on a tiny checkpoint confirm that the gates fail loudly when the teacher is under-trained (see [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md)). **Phase 9 red-team verdict: `PARTIAL`** — "held-out" validation is same-generator (16-word vocabulary) and the D10/D11/D12 sniff measures student/teacher argmax agreement, not skill accuracy.
- **Gate AQ (`wubu_nemo_speech.c`)** is wired into both `wubu_fast` and `wubuos_fast` via `--nemo-speech` (synthetic tone fixture, no audio file input) and into `wubuos` via `--voice-turn`, but its SNR and RTF numbers come from seeded synthetic signals on CPU, and voice turns are not yet wired into live chat. **Phase 9 red-team verdict: `CONFIRMED_WEAKNESS`** — the 281 dB reconstruction SNR is an invertible DCT round-trip with no quantisation, not a lossy codec, and the module has no validated production `wubu_fast` quality claim.
- **Gate AP (`wubu_nemo_guard_eval.c`)** is wired into `wubu_fast` via `--guardrails` / `--lens-json` on the single-prompt inference path and via `--nemo-guard` (single-text guardrail evaluation) on both CLIs (not the REPL, streaming, or speculative MTP path); its Guardrails/Evaluator/Trace tests are deterministic unit fixtures, and its live probe uses a 1-step tiny checkpoint rather than the full base model. Gate AP has not yet received an independent red-team audit.
- **Gate AL (anti-LARP adversary gate)** runs deterministic synthetic corpora and a tiny freshly trained checkpoint on CPU; its GPU-backend model step uses CPU reference kernels on GPU-less hosts, and the D10/D11/D12 honesty lock keeps all three at `CONFIRMED_WEAKNESS` until a real trained checkpoint clears chance on all three. Gate AL has not yet received an independent red-team audit.
- **GPU launch readiness ([`docs/GPU_LAUNCH_READINESS.md`](docs/GPU_LAUNCH_READINESS.md))** documents the pre-flight/launch hardening honestly: no provider credentials are configured in-repo, and there is no `Makefile` CUDA/HIP target — the GPU backend falls back to CPU reference kernels on GPU-less hosts.
- **Phase 9 red-team audit ([`docs/PHASE7_8_REDTEAM_AUDIT.md`](docs/PHASE7_8_REDTEAM_AUDIT.md))** re-measured Gates AF/AG/AH/AI/AJ/AM/AQ/AR and added fail-closed parser tests (`tests/test_redteam_gate_parsers.py`) plus a planted-config check for Gate AH; the weakness verdicts above are preserved rather than rewritten as passes.
- **Phase 8 live CLI wiring (`eval-phase8-wiring`)** — `62/62` deterministic smoke, cross-binary parity, and planted-failure checks on `wubu_fast` and `wubuos_fast`; fixtures are synthetic (no trained checkpoint, no audio corpus), so this is a wiring gate, not a quality claim (see [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md)).
- **Unified model family (`scripts/wubu_family_scale.py`)** grows/shrinks nested shells, FFN width, and loop depth, not `d_model`, vocabulary, or head count; parameter counts and checkpoint SHA-256 hashes are exact, while FLOPs and VRAM are deterministic formula estimates. The 4B-class `multi_gpu_frontier` tier is structural in `research/wubu_family_targets.json` and is not materialized or quality-validated on the CPU development box; the reproduced CPU numbers cover tiny/nano capacity mechanics and round-trip parity only.
- **Phase 10 plumber wiring (`Gate AS`)** proves 56/56 production modules are reachable from a production entry point and every CLI flag is consumed; this is a structural call-graph gate, not evidence that each path is numerically useful on a trained checkpoint. `test_plumber_e2e` runs a deterministic tiny CPU pipeline.
- **Phase 10 Lane 2 physics scaling** is validated with short deterministic CPU training runs and synthetic telemetry thresholds; long-run stability on a trained base checkpoint and per-scale hyperparameter defaults remain unverified.
- **Phase 10 Lane 3 public showcase** runs a `--scale tiny` model and short schedule on CPU. At that scale the Poincaré and matched Euclidean arms are effectively tied (`full` profile: Euclidean −0.0068 BPC ahead), so the showcase claims no Poincaré win; results are CPU-only and do not validate the full base checkpoint.
- **`wubuos` filesystem journal (`wubu_os_fs_journal.c`)** is a userspace library + `wubuos` CLI path, not a kernel/FUSE filesystem: agent tools must route operations through its API to be governed; staged state is in-memory per process; crash recovery uses a private `commit.plan`/backup set inside the journal directory for paths (the audit journal redacts secret paths/bytes); and it has not yet received an independent red-team audit; the full 67-gate regression suite passes on this merge train.
- **Gate AT (`wubu_live_rl.c`, `--rl-train` / `--rl-eval`)** is wired into `wubu_main.c` and measured on a randomly initialised 1-layer `d_model=32` tiny model with 12 held-out 1-digit-answer tasks (exact accuracy 0.0 -> 0.25/0.33 on two seeds, `rollbacks=1`); the KL gauge is the per-action k3-style estimator and the held-out suite is filtered against the train split, so the live loop is demonstrated but a pretrained-checkpoint frontier run and an independent red-team audit are still pending.
- **Gate AU (`wubu_mother_seed_live.c`, `--graft-mother-seed`)** is wired into `wubu_main.c`; its BPC drops are synthetic-fixture numbers on a tiny checkpoint (`0.9706 -> 0.8246`, drop `0.1460`, `max_bn2 = 0.7225`), the 64-row live Dory2.0 HTTP-Range probe records only a smaller `0.018` drop and proves streaming/interior closure, and no full-scale model-quality claim is made.
- **`wubuos` stepwise permissions (`wubu_os_step_perm.c`, `--step-perm`)** are a trusted-controller policy layer over generated capability plans, not a sandbox or kernel enforcement; the CLI demo exercises allow/cross-step deny + trace, and the module has not yet received an independent red-team audit.
- **`wubuos` driver-description admission (`wubu_os_driver_desc.c`)** is a deterministic lexical/UTF-8 admission filter (OWASP MCP03 static indicators) with in-memory SHA-256 pins, not a semantic prompt-injection detector or durable registry; it is not yet wired into `wubuos` (`wubu_os_main.c`), is pending independent red-team audit, and its 94/94 fixture numbers are CPU contract results rather than live MCP-server effectiveness.
- **`wubuos` tool-schema contracts (`wubu_os_schema_contract.c`)** cover a bounded schema subset (string/integer/number/boolean/enum, required, bounds, additional-properties flag) with a deterministic phrase/delimiter/control-byte instruction-payload scan; they are not a full JSON Schema engine or a semantic classifier. The module is wired into the library and documented for the merge train but has no live `wubuos` CLI hook in this lane, and it has not yet received an independent red-team audit.
- **`wubuos` resume provenance (`wubu_os_resume.c`, `--resume-demo`)** authenticates a hash chain only when the head is pinned externally (`pin_head`); the owner/task identity is exact-string, not signed, and a torn tail is rejected rather than repaired. The CLI demo runs a two-record save/verify/replay/export round-trip and the module has not yet received an independent red-team audit.
- **Wizard geodesic teacher-logit blending (`wubu_wizard_distill.c`, `wubu_wizard_train --distill`)** is validated on deterministic fixture teachers and logits; it has not been run against real multi-teacher checkpoints, and it has not yet received an independent red-team audit.
- **External frontier gauntlet (`scripts/wubu_frontier_gauntlet.py`, `make eval-frontier-gauntlet`)** is a self-testing harness that only runs the live checkpoint plan when a sealed checkpoint is present; no live frontier-model quality result is claimed in this tree.

---

## Headline CPU Benchmark Results

Full methodology and tables in [`BENCHMARKS.md`](BENCHMARKS.md).

- **Single-Core CPU GEMM (`WuBuTiling`)**: **54.10 GFLOPS** (`AVX2+FMA 4×8`, `512³` Z-order) — **8.9×** faster than portable C11 4×4 (`6.05 GFLOPS`).
- **Balanced Binary Tree Hierarchy (Nickel & Kiela 2017 / Sala 2018, 127 nodes, 8,001 pairs, `d = 4`, 508 exact params)**:
  - **WuBu Poincaré (`c = 0.543`)**: **`D_avg = 0.0263`**, **`mAP = 1.0000` (perfect)**, **`Spearman = 0.9932`** (75.4 ms on CPU)
  - Parameter-Matched Euclidean: `D_avg = 0.1428`, `mAP = 0.8386`, `Spearman = 0.8607`
  - **5.42× lower average distortion** at the exact same parameter count!
- **Canonical TinyShakespeare (Karpathy `input.txt`, 1,115,394 bytes, 90/10 split, 4-core persistent hive, 12,609 exact params)**:
  - **WuBu `16 × B_c^4` Nested Poincaré SSM**: **`val_loss = 1.9920`**, **`val_BPC = 2.8739`**, **`val_PPL = 7.33`** at **441,483 tok/s** (3.48 s for 1.536M tokens on CPU)
  - Parameter-Matched Euclidean SSM: `val_loss = 1.9972`, `val_BPC = 2.8813`, `val_PPL = 7.37`
- **Verification**: Strict portable C11 (`-std=c11 -O2 -Wall -Wextra -Werror`) + ASan/UBSan (`make san`: 0 leaks, 0 UB) + **67/67** regression gates in `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`, including Gate R's strict BLT wall-clock check (`entropy_bps > raw_bps`, median of three alternating timed runs, no tolerance).
- **Hot-Path Fusion (`Gate AH`, CPU-only, AVX-512F+FMA box)**: fused RMSNorm **10.9×** and online softmax **8.5×** over the scalar reference (max relative error `1.4e-7` across 14 shapes), **0** scalar `exp`/`log` calls on the fused softmax hot path, full-model **162,821 tok/s** vs **102,409 tok/s** scalar (**1.59×**, BPC delta `3.3e-9`), and **3.99×** aggregate 4-worker scaling (per-core drop `0.19%`). Live CLI parity via `--fastpath --fastpath-parity` on a tiny 2-step checkpoint over 135,200 bytes of real text: **8** windows, `bpc_delta=4.773e-09`, `logit_max_rel=0.0`, `ok=1`. One core of an AVX-512F+FMA CPU; results will differ on other ISAs.
- **Gate AG — Two-Regime Paged-KV Evicted Recall (synthetic CPU fixtures: `needles = 9`, `probe_bytes = 1 MiB`, `page_tokens = 128`, `window_tokens = 256`, `topk_pages = 1`, `n_heads = 4`, `retrieval_heads = 3`)**:
  - `evicted_paged_recall = 1.000`, `resident_recall = 1.000`, `depth_gap_pp = 0.00`
  - `kv_bytes_ratio = 0.344` (19 pager page reads, 352 KiB read vs 1 MiB resident KV)
  - `bpc_delta = -0.0642` (held-out `1.0508` paged vs `1.1150` resident), `max_bn2 = 0.0311`, `nan_inf = 0`
  - Live `wubu_fast --kv-recall --scale tiny --kv-recall-tokens 8192` (`d_model=64`, `n_layers=2`, `n_heads=8`): `evicted_paged_recall = 1.000`, `resident_recall = 1.000`, `disk_reads = 18`, `page_read_bytes = 1,441,792`, `full_kv_bytes = 4,194,304`, `kv_bytes_ratio = 0.3438`, `full_bytes_per_token = 512`, `paged_bytes_per_token = 176`, `model_kv_bytes_per_token = 512`, `ok = 1`
  - Caveats: synthetic fixtures only (not a trained checkpoint), CPU-only, and not yet red-team audited.
- **Gate AI — `wubuos` Verifiable Tool-Use RL (synthetic seeded tool tasks, CPU-only, not yet red-team audited)**:
  - Held-out multi-turn success **`98.0%`** vs `5.0%` uniform control (**+93.0 pp**) after 300 GRPO steps on 40 held-out tasks; checklist AUC **`1.000`**, Brier **`0.003`**
  - `unsafe_accepted = 0` (24/24 probes rejected), `malformed = 0`, `journal_mismatches = 0`, `determinism_diffs = 0`, `max_bn2 = 0.002` (2,880 episodes)
  - Caveats: internal planner policy on seeded synthetic tasks (not a live `wubu_fast` checkpoint); wired into `wubuos --tool-rl` since Phase 10.
- **Hyperbolic Speech & Voice-Agent (`Gate AQ`, CPU-only, synthetic signals, not yet red-team audited)**: streaming Poincaré speech codec reconstruction SNR **281.1 dB**, FD gradient error **`2.36e-9`**, interior closure **`max_bn2 = 0.7993 < 0.85`**, real-time factor **`0.021`** over 128 seeded synthetic frames; causal VAD trigger + barge-in at **2 frames** latency; acoustic-token → `wubuos` tool turn accepted (1/1), planted low-SNR/NaN/stall fixtures rejected.
- **Wizard Teacher-Shard Distillation (`Gate AJ`, CPU-only, synthetic shards/corpus, not yet red-team audited)**: `donors = 2`, `eval_tokens = 500000`, held-out `bpc_gain = 5.6550`, `bpc_gap = 0.2019`, teacher top-1 agreement **`0.8278`**, continuation accuracy **`0.7969`**, merge BPC delta **`-0.0020`**, `max_bn2 = 0.5418`, D10/D11/D12 sniff regression **`0.0000` pp**, bit-exact rollback verified.
- **Teacher / Embedding RLHF Pool (`Gate AR`, CPU-only, mocked HTTP offline, not yet red-team audited)**: **`11/11`** tests, rotation steps **`30`** (NVIDIA period `3`, OpenRouter period `6`), deterministic backoff `0.05s → 0.10s → 0.20s`, `max_bn2 = 0.8100`, `14` ecosystem tasks across `6` repos, `4` preference pairs, `0` secret leaks.
- **Phase 8 Live CLI Wiring (`eval-phase8-wiring`, deterministic CPU fixtures)**: **`62/62`** end-to-end smoke + cross-binary parity + planted-failure checks on `wubu_fast` and `wubuos_fast`; gym eval `32/32` solved (`max_bn2 = 0.693`), speech `64` hops `snr_db = 281.06` `max_bn2 = 0.7993` (`rtf = 0.023`), guard block exits `2`, curator redacts PII with `0` leaks, teacher-pool `status|doctor|ecosystem` emit checked schemas. Caveats: synthetic fixtures, no live trained checkpoint, see [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md).

---

## Documentation Index

| Document | Scope |
|---|---|
| [`WUBU_SPEC.md`](WUBU_SPEC.md) | Base model architecture, zero-download streaming, 2026 Beat-Qwen -> Beat-E4B scorecard |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Hugging Face model card and quickstart |
| [`BENCHMARKS.md`](BENCHMARKS.md) | CPU microkernel, hyperbolic hierarchy, and TinyShakespeare benchmark protocols |
| [`docs/PUBLIC_BENCHMARKS.md`](docs/PUBLIC_BENCHMARKS.md) | One-command public show-and-tell: compute-matched Poincaré vs Euclidean BPC, exact KV bytes/token + recall, live `wubuos` tool turns, sealed JSON + Markdown reports |
| [`GAPS_FIXED.md`](GAPS_FIXED.md) | Mathematical audit trail and closed implementation gaps |
| [`docs/DEVILS_ADVOCACY_REPORT.md`](docs/DEVILS_ADVOCACY_REPORT.md) | Automated Devil's Advocacy Board live docket & sniff-test results |
| [`docs/QWEN_AND_FRONTIER_STANDARDS.md`](docs/QWEN_AND_FRONTIER_STANDARDS.md) | Frontier evaluation standards and Qwen baseline comparison |
| [`docs/WUBUOS.md`](docs/WUBUOS.md) & [`docs/WUBUOS_AGENT.md`](docs/WUBUOS_AGENT.md) | `wubuos` filesystem-backed KV cache and persistent multi-turn agentic runtime |
| [`docs/WUBUOS_FETCHED_CONTENT.md`](docs/WUBUOS_FETCHED_CONTENT.md) | `wubuos` fetched-content lifecycle: owner, size limit, expiry, clear-after-use and fail-closed untrusted-content boundary |
| [`docs/WUBUOS_SCHEDULE_RESTORE.md`](docs/WUBUOS_SCHEDULE_RESTORE.md) | `wubuos` verified schedule restore on resume: integrity check, fresh per-task approval, deterministic decision traces |
| [`docs/WUBUOS_TOOL_RL.md`](docs/WUBUOS_TOOL_RL.md) | `wubuos` verifiable multi-turn tool-use RL environment, CM2 checklist rewards, and Gate AI |
| [`docs/WUBUOS_SHELL_SESSION.md`](docs/WUBUOS_SHELL_SESSION.md) | `wubuos` persistent sandboxed shell session manager (`--shell-cmd`, `--shell-replay`) |
| [`docs/WUBUOS_FS_JOURNAL.md`](docs/WUBUOS_FS_JOURNAL.md) | `wubuos` agent-native filesystem journal: staged mutations, snapshot/undo, fail-closed permission gate, crash-atomic commit, and secret redaction |
| [`docs/WUBUOS_STEP_PERMISSION.md`](docs/WUBUOS_STEP_PERMISSION.md) | `wubuos` stepwise least-privilege tool-permission engine, contract gate, and wizard-training decision trace |
| [`docs/WUBUOS_SCHEMA_CONTRACT.md`](docs/WUBUOS_SCHEMA_CONTRACT.md) | `wubuos` tool-schema contracts: pinned schema digests, fail-closed drift/instruction/argument checks, and deterministic decision trace |
| [`docs/WUBUOS_RESUME_PROVENANCE.md`](docs/WUBUOS_RESUME_PROVENANCE.md) | `wubuos` verified checkpoint resume (hash chain, owner, step bounds) and deterministic provenance replay export |
| [`docs/WUBUOS_CAP_DELEGATE.md`](docs/WUBUOS_CAP_DELEGATE.md) | `wubuos` shrinking capability delegation: subset-only grants, fail-closed records, cascade revocation, and wizard-training traces |
| [`docs/WUBUOS_TAINT_LOG.md`](docs/WUBUOS_TAINT_LOG.md) | `wubuos` pre-effect hash-chained taint log: per-task taint windows, operator review, write-ahead effect records, and deterministic replay |
| [`docs/WUBUOS_VERSIONED_MEMORY.md`](docs/WUBUOS_VERSIONED_MEMORY.md) | `wubuos` versioned agent memory: read-modify-write version checks, fail-closed stale writes, one-step rollback, and wizard-training traces |
| [`docs/WUBUOS_RESTRICTED_VIEW.md`](docs/WUBUOS_RESTRICTED_VIEW.md) | `wubuos` rooted restricted file view: fail-closed traversal/symlink confinement, training traces, `wubu_os_view` CLI, and measured gate results |
| [`docs/WUBUOS_FD_TABLE.md`](docs/WUBUOS_FD_TABLE.md) | `wubuos` per-task open-file descriptor table: caps, reference counts, fail-closed closes, and deterministic traces |
| [`docs/WUBUOS_PROCESS_MEDIATION.md`](docs/WUBUOS_PROCESS_MEDIATION.md) | `wubuos` process-level effect mediation: one boundary for tools, shells and child processes, fail-closed denials, and deterministic decision-log traces |
| [`docs/WUBUOS_TASK_STOP.md`](docs/WUBUOS_TASK_STOP.md) | `wubuos` task stop bound to the real process identity, process-tree termination, and wizard-training traces |
| [`docs/WUBUOS_ERROR_CHANNEL.md`](docs/WUBUOS_ERROR_CHANNEL.md) | `wubuos` structured error channel: stable error codes, untrusted error text, effect authorization, and deterministic decision traces |
| [`docs/WUBUOS_PERM_MONITOR.md`](docs/WUBUOS_PERM_MONITOR.md) | `wubuos` structured-field permission monitor: text-free deny-wins decisions, deterministic trace, and wizard-training export |
| [`docs/WUBUOS_EGRESS_POLICY.md`](docs/WUBUOS_EGRESS_POLICY.md) | `wubuos` process-boundary egress policy: one allow-set check for fetch, shell and child channels, fail-closed denials, and deterministic decision traces |
| [`docs/WUBUOS_CONFIG_INTEGRITY.md`](docs/WUBUOS_CONFIG_INTEGRITY.md) | `wubuos` session-start configuration/memory integrity seals, fail-closed decisions, and deterministic traces |
| [`docs/WUBUOS_SENDER_AUTH.md`](docs/WUBUOS_SENDER_AUTH.md) | `wubuos` sender authentication for inter-agent messages, replay rejection, and deterministic decision traces |
| [`docs/WUBUOS_PRINCIPAL.md`](docs/WUBUOS_PRINCIPAL.md) | `wubuos` agent principal identity and fail-closed effect attribution (missing/mismatched/forged denial) with wizard-training decision trace |
| [`docs/FASTGEMM_HYPERBOLIC.md`](docs/FASTGEMM_HYPERBOLIC.md) | Fused BitBall GEMM + Flash-Hyperbolic attention design and benchmarks |
| [`docs/FASTPATH.md`](docs/FASTPATH.md) | Runtime-dispatched hot-path fusion (RMSNorm/softmax/BitBall) and Gate AH benchmarks |
| [`docs/HYPER_RL.md`](docs/HYPER_RL.md) | Hyperbolic GRPO / RLVR geodesic reward shaping |
| [`docs/WIZARD_TRAIN.md`](docs/WIZARD_TRAIN.md) | Wizard-native teacher shard synthesis, Poincaré distillation, and Gate X |
| [`docs/WIZARD_DISTILL.md`](docs/WIZARD_DISTILL.md) | Wizard teacher-shard merge-once geodesic distillation, bit-exact rollback, and Gate AJ |
| [`docs/PARQUET_AUTOSCALE.md`](docs/PARQUET_AUTOSCALE.md) | Physics-bounded bidirectional Parquet autoscaling and Gate AC |
| [`docs/AETHER_SYNC_OMNI.md`](docs/AETHER_SYNC_OMNI.md) | Multi-pool AetherHub synchronization, Omni curation, and Gate AE |
| [`docs/KV_RECALL.md`](docs/KV_RECALL.md) | Two-regime long-context paged-KV evicted recall, two-regime attention composition, and Gate AG |
| [`docs/LONGCTX_1M_LIVE.md`](docs/LONGCTX_1M_LIVE.md) | Live 1M-context paged-KV, 512K streaming output, NIAH/RULER and KV bytes/token-vs-recall (honest `CONFIRMED_WEAKNESS` caveats) |
| [`docs/LIVE_RL_FRONTIER.md`](docs/LIVE_RL_FRONTIER.md) | Live verifiable reasoning & OS-agent RL frontier (`Gate AT`, `--rl-train` / `--rl-eval`) |
| [`docs/DORY_MOTHER_SEED_LIVE.md`](docs/DORY_MOTHER_SEED_LIVE.md) | Live streaming Dory2.0 mother-seed geodesic graft + teacher-pool bridge (`Gate AU`, `--graft-mother-seed`) |
| [`docs/FRONTIER_GAUNTLET.md`](docs/FRONTIER_GAUNTLET.md) | Automated unmodified external frontier benchmark gauntlet (`make eval-frontier-gauntlet`) |
| [`docs/WIZARD_GEODESIC_BLEND.md`](docs/WIZARD_GEODESIC_BLEND.md) | Geodesic multi-teacher teacher-logit blending in `wubu_wizard_train --distill` (`eval-wizard-blend`) |
| [`docs/PLUMBER_CHECK.md`](docs/PLUMBER_CHECK.md) | Fail-closed full-system plumber wiring audit and unified end-to-end gate (`Gate AS`) |
| [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md) | Live `wubu_fast` CLI wiring for `--fastpath` parity, `--kv-recall`, and `--wizard-distill` |
| [`docs/SKILL_CURRICULUM.md`](docs/SKILL_CURRICULUM.md) | Verifiable D10/D11/D12 skill-generalization curriculum harness and Gate AF |
| [`docs/NEMO_RIEMANN_OPT.md`](docs/NEMO_RIEMANN_OPT.md) | NeMo Riemannian Muon / Newton-Schulz optimizer, Automodel sharding, run manifest, `.wubu` warm-start, and Gate AM |
| [`docs/NEMO_HYPERBOLIC_SPEECH.md`](docs/NEMO_HYPERBOLIC_SPEECH.md) | NeMo hyperbolic speech/voice-agent ball: Poincaré acoustic codec, causal VAD + barge-in, `wubuos` tool turns, and Gate AQ |
| [`docs/WUBU_TEACHER_RLHF_POOL.md`](docs/WUBU_TEACHER_RLHF_POOL.md) | Multi-key teacher/embedding RLHF pool (NVIDIA NIM + OpenRouter), secret redaction, deterministic rotation/backoff, and Gate AR |
| [`docs/NEMO_GUARD_SWITCH_EVAL.md`](docs/NEMO_GUARD_SWITCH_EVAL.md) | NeMo Geodesic Guardrails, Switchyard router, Lens telemetry, Trace Compass, Evaluator/Eval-Author, and Gate AP |
| [`docs/NEMO_HYPERBOLIC_DATA.md`](docs/NEMO_HYPERBOLIC_DATA.md) | NeMo hyperbolic curator, DataDesigner/PGM synthesis, PII anonymizer, differentially private safe synthesizer, UserSim personas, and Gate AO |
| [`docs/ANTI_LARP_GATE.md`](docs/ANTI_LARP_GATE.md) | Anti-LARP adversary gate: held-out hyper-RL, GPU-backend model step, KV recall, baseline parity, ablation, D10-D12 honesty lock, and external harness adapter |
| [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md) | Phase 8 live CLI wiring: `--nemo-gym`, `--nemo-guard`, `--nemo-speech`, `--nemo-curator`, `--teacher-pool` in both CLIs, parity/planted-failure tests, and caveats |
| [`research/REDTEAM_PHASE6.md`](research/REDTEAM_PHASE6.md) | Independent Phase 6 audit of Gates AA/AB/AC and remaining caveats |
| [`docs/PHASE7_8_REDTEAM_AUDIT.md`](docs/PHASE7_8_REDTEAM_AUDIT.md) | Independent Phase 9 red-team audit of Gates AF/AG/AH/AI/AJ/AM/AQ/AR and fail-closed checks |
| [`docs/GPU_LAUNCH_READINESS.md`](docs/GPU_LAUNCH_READINESS.md) | GPU launch pre-flight, provider-auth gaps, and the absence of a CUDA/HIP Makefile target |
| [`docs/DORY2_MOTHER_SEED.md`](docs/DORY2_MOTHER_SEED.md) | NVIDIA Dory2.0 4B mother seed distillation in pure C11 CPU shards |
| [`docs/PHYSICS_BOUNDED_SCALING.md`](docs/PHYSICS_BOUNDED_SCALING.md) | Bidirectional live atomic growth and shrinking |
| [`docs/WUBU_MODEL_FAMILY.md`](docs/WUBU_MODEL_FAMILY.md) | Unified `~ WuBu ~` multi-size model family, scaling driver, manifests, and budget table |
| [`docs/MTP_MLA_SPEC.md`](docs/MTP_MLA_SPEC.md) | Multi-Token Prediction (MTP), Multi-Head Latent Attention (MLA), and CanvasGPT nested balls |
| [`docs/WUBU_GPU_FULL_SEND.md`](docs/WUBU_GPU_FULL_SEND.md) | GPU training backend and AetherHub free-pool launch plan |
| [`docs/HF_PARQUET_MEGA_2000.md`](docs/HF_PARQUET_MEGA_2000.md) | Zero-download Hugging Face Parquet dataset catalog |
| [`research/PHASE7_KEVIN_BACON_LILY_PAD.md`](research/PHASE7_KEVIN_BACON_LILY_PAD.md) | Phase 7 Kevin Bacon + Lily Pad swarm roadmap |
| [`docs/NEMO_WUBU_SLERM_BLUEPRINT.md`](docs/NEMO_WUBU_SLERM_BLUEPRINT.md) | Complete 29-repo NVIDIA-NeMo → `~ WuBu ~` non-Euclidean C11 SLERM blueprint (Phase 8 Gates `AM`–`AQ`) |
| [`docs/WUBU_ECOSYSTEM_TREASURE_TROVE.md`](docs/WUBU_ECOSYSTEM_TREASURE_TROVE.md) | Full `wubuos` AGI ecosystem (`WuBuOS`, `slermes`, `wubuwizard`, `WuBuOffice`, `WuBuPad`, `wubufw-tools`, umbrella license) + teacher/embedding RLHF pool (Gate `AR`) |
| [`research/WUBU_1500_IMPROVEMENTS.md`](research/WUBU_1500_IMPROVEMENTS.md) | Phase 10 Lane 0: 1,500 template-expanded catalog rows across 15 scaling pillars, not 1,500 independently researched improvements, with machine-readable JSONL catalog |

---

## Quick Start

```bash
make all && make test        # Strict portable C11 build + unit/gradient/benchmark tests
make san                     # AddressSanitizer + UndefinedBehaviorSanitizer
make data                    # Fetch Karpathy's canonical tinyshakespeare.txt (gitignored)
make fast && make bench      # Native AVX2+FMA build + full standard benchmark suite
./scripts/wubu_public_showcase.sh --quick  # One-command public show-and-tell (builds, trains, evals, seals reports)
make sniff                   # Live Gate S sniff gates for D10/D11/D12 (newest checkpoint, else fresh short run)
./wubu_pretrain_fast --demo  # 3 Spaces x 3 Compute Tiers (Tiny 32KB / Mid / 4-Core Hive)
```

### Live CLI switches (`wubu_fast`)

Full details and measured numbers live in [`docs/LIVE_CLI_WIRING.md`](docs/LIVE_CLI_WIRING.md).

```bash
# Fastpath (Gate AH): wire WuBuConfig.fastpath and verify BPC/logit parity on real text
./wubu_fast --eval ckpt.wubu --val text.txt --fastpath --fastpath-parity
./wubu_fast --eval ckpt.wubu --val text.txt --no-fastpath
#   flags: --fastpath, --no-fastpath, --fastpath-parity, --fastpath-parity-tol F
#   also applies to --train / --resume / --load / --rlvr-grpo / --eval-needle-len

# Paged-KV recall (Gate AG): standalone or attached to a live checkpoint
./wubu_fast --kv-recall --scale tiny --kv-recall-tokens 8192 --kv-recall-json kv.json
./wubu_fast --load ckpt.wubu --kv-recall --prompt "WuBu" --tokens 4 --fastpath
#   flags: --kv-recall, --kv-recall-dir D, --kv-recall-json F, --kv-recall-tokens N,
#          --kv-recall-bytes B, --kv-recall-needles N, --kv-recall-topk K,
#          --kv-recall-page-tokens N, --kv-recall-window N, --kv-recall-heads N,
#          --kv-recall-retrieval-heads N, --kv-recall-depth-buckets N,
#          --kv-recall-resident-needles N, --kv-recall-needle-span N,
#          --kv-recall-score-floor F, --kv-recall-seed S

# Wizard distillation (Gate AJ): real checkpoint warm-start, real corpus, donor shards
./wubu_fast --wizard-distill --load ckpt.wubu --train train.txt --val val.txt \
    --save distilled.wubu --wizard-export-donors 2 --wizard-export-dir /tmp/donors \
    --wizard-report report.json --wizard-steps 60 --wizard-teacher-steps 80
#   flags: --wizard-distill, --wizard-donor <shard> (repeatable, max 8),
#          --wizard-export-donors N, --wizard-export-dir D, --wizard-report F,
#          --wizard-steps N, --wizard-teacher-steps N, --wizard-eval-tokens N,
#          --wizard-probe-count N, --wizard-sniff-items N,
#          --wizard-min-bpc-gain F, --wizard-max-bpc-gap F,
#          --wizard-min-teacher-agreement F, --wizard-min-cont-accuracy F,
#          --wizard-max-merge-bpc-delta F, --wizard-bn2-max F,
#          --wizard-max-sniff-regress-pp F
```

Verification: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`,
`./scripts/wubu_live_wiring_test.sh ./wubu_fast`, and
`WUBU_LIVE_SAN=1 ./scripts/wubu_live_wiring_test.sh ./wubu_fast` (ASan+UBSan+LSan CLI pass).

Prior work credit: `@summerAI_O` / Summer110622 Pixel (tokens-as-RGB reference, backup fork [`waefrebeorn/pixel-ref`](https://github.com/waefrebeorn/pixel-ref)).
