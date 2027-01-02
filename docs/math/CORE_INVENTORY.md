# WuBu core inventory: governance, scoring, Merkle chain, hive and P2P design

Status: deep inventory of one area, not a measured quality claim. Audit date: 2026-12-30.
Companion to [`docs/MATH_GAP_MAP.md`](../MATH_GAP_MAP.md), which is category-level. This file audits
function/equation granularity across every file in `/workspace/wubu-sources/WuBuCore`,
`/workspace/wubu-sources/WuBuHIVE` and `/workspace/wubu-sources/WuBu`, cross-checked against the live
WuBuPreTrain trainer and inference path.

Source prefixes are relative to those repositories:

- `WuBuCore/` = `/workspace/wubu-sources/WuBuCore/`
- `WuBuHIVE/` = `/workspace/wubu-sources/WuBuHIVE/`
- `WuBu/` = `/workspace/wubu-sources/WuBu/`
- Live paths are relative to the WuBuPreTrain tree root. Live citations were verified against tree
  `1f8e48e900ffebfcdbad6f7238697248ac7705dc` and are re-checked by `tests/test_core_inventory.py`.

Status values are the same as `MATH_GAP_MAP.md`:

- **WIRED** — reached by the normal trainer/inference path or by an explicit live CLI flag.
- **PARTIAL** — a live subset exists, or it is reachable only in a side path rather than the main hidden-state
  transition.
- **PRESENT-UNWIRED** — implementation and tests exist in WuBuPreTrain, but no live caller.
- **MISSING** — no equivalent implementation or live operation exists in WuBuPreTrain.

## 1. WuBuCore — core utilities, identity, Merkle chain

| Construct / equation | Source evidence | WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| `wubu_clamp(v, lo, hi)` | `WuBuCore/src/wubucore/wubucore.c:6` | Clamp inline across `src/wubu_model.c` (`wubu_clampf`/`fminf`/`fmaxf`) | **WIRED** (equivalent) | None; primitive already live. |
| `wubu_sigmoid(x)` / `wubu_tanh(x)` | `WuBuCore/src/wubucore/wubucore.c:12,18` | Live sigmoid/tanh in model activation paths | **WIRED** (equivalent) | None; primitive already live. |
| `wubu_fnv1a(data, len)` | `WuBuCore/src/wubucore/wubucore.c:22` | `fnv1a_update` at `src/wubu_model.c:530`, `fnv1a_64` at `src/wubu_hive.c:594` | **WIRED** (equivalent) | None; used for checkpoint/embedding checksums. |
| xorshift64* `wubu_rand64(&state)` | `WuBuCore/src/wubucore/wubucore.c:31` | Deterministic xorshift64* at `src/wubu_model.c:461`; `wubu_rng_next` in `src/wubu_curriculum.c` | **WIRED** (equivalent) | None; deterministic sampling exists. |
| `wubu_sha256_hex(data, len, out)` clean-room FIPS 180-4 | `WuBuCore/src/wubucore/wubusha256.c:21,52` | A shared C11 SHA-256 helper already exists: `wubu_os_resume_sha256` at `src/wubu_os_resume.c:175` (declared at `include/wubu_os_resume.h:197`; used by `src/wubu_hebb_mem.c:352` and `src/wubu_wizard_trace_ingest.c:538,699`). A private `cap_sha256_*` copy also exists at `src/wubu_os_cap_delegate.c:82-157`. Hive-node scripts use Python `hashlib` (`scripts/wubu_hive_node.py:94`). Missing is the public model-path content-addressed corpus/checkpoint shard integration | **PARTIAL** | Enables content-addressed training corpus/checkpoint shards; no BPC change by itself. |
| `hash_row` (`id|date|sender|project|type`) and `hash_pair(a,b)` | `WuBuCore/src/pennychain/pennychain.c:26,35` | No leaf/pair hashing in live trainer | **MISSING** | Same as below; basis for Merkle leaves. |
| `merkle_root(leaves, n)` (odd node promotes) | `WuBuCore/src/pennychain/pennychain.c:42-74` | No Merkle root over training rows or checkpoint shards; hive manifest stores one whole-file SHA-256 (`scripts/wubu_hive_node.py:552-575`, `916-936`) | **MISSING** | BPC: dedup/data provenance; memory: small; federation: O(log N) shard proofs. |
| `pennychain_mint` / `pennychain_verify` / `pennychain_latest_root` (chain-of-chains seal `H(root, prev_root, mint_id)`) | `WuBuCore/src/pennychain/pennychain.c:96-169` | No ledger chain over training shards/checkpoints | **MISSING** | G2/G5 ledger integrity, tamper detection on resume; no BPC claim. |
| `wid_check_digit` (weights 7..2 mod 11), `wid_generate`, `wid_validate`, `wid_parse` | `WuBuCore/src/wid/wid.c:22,48,65,89` | Node IDs are raw SHA-256 hex (`scripts/wubu_hive_node.py:769`) | **MISSING** | G2/G5 peer identity validation; no BPC claim. |
| `w_token_stamp` / `w_token_chain` (`H(token_id|penny_key|prev_hash)`) | `WuBuCore/src/w_token/w_token.c:21,86` | No token ledger in live trainer | **MISSING** | Governance only; no model effect. |

## 2. WuBuCore — scoring, aggregation and anomaly gates

| Construct / equation | Source evidence | WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| Penny Score `200·lit + 300·punct + 200·vig + 200·cre + 100·tenure` | `WuBuCore/src/penny_score/penny_score.c:13-33` | No live composite score | **MISSING** | Governance only; no BPC claim. |
| Compass Score `500 + 500·tanh(0.4·penny + 0.3·vig + 0.2·cre + 0.1·crew)` | `WuBuCore/src/compass_score/compass_score.c:31-48` | No live trend score | **MISSING** | Governance only; no BPC claim. |
| Crew Score `300·coop + 250·rep + 200·resp + 150·mind + 100·long` | `WuBuCore/src/crew_score/crew_score.c:29-44` | No live composite score | **MISSING** | Governance only; no BPC claim. |
| `world_model_median`, `world_model_aggregate` (mean + median + `exp(2·skill)` weighted mean + recalibrated squeeze toward 0.5), `world_model_hybrid` | `WuBuCore/src/world_model/world_model.c:13,25-61,64-70` | No skill-weighted aggregation anywhere in the live trainer or decode path | **MISSING** | Can weight MTP heads / ensemble drafts by measured skill; latency/token; no BPC claim until A/B. |
| `decline_gate` / `decline_gate_batch` (`z=(signal-mean)/std`, anomaly iff `|z|>k`, default-on process gate) | `WuBuCore/src/decline_gate/decline_gate.c:5-50` | Live has a fixed-multiplier loss-spike rollback at `src/wubu_model.c:11585-11589` (`step_loss > mult·loss_ema`), not a population/std z-score gate | **PARTIAL** | G1 stability: fewer false rollbacks or better divergence detection; no BPC claim without A/B. |
| `goodhart_audit` (threshold bunching, last-digit preference, variance collapse, Benford deviation, score 0-100) | `WuBuCore/src/goodhart/goodhart.c:5-113` | No metric-integrity audit over eval/scorecard streams | **MISSING** | G5: fails closed on threshold-bunched or degenerate numeric gates; no direct BPC effect. |
| `mirror_score_compute` (reflection share with comfort penalty, 0-100) | `WuBuCore/src/mirror_score/mirror_score.c:5-33` | No output-diversity/echo audit | **MISSING** | G7 output entropy audit; no BPC change. |
| `cohesion_score` (`(given-taken)/(given+taken)`; `0.6·norm+0.4·ethos`; living outranks tools) and `cohesion_rank` | `WuBuCore/src/cohesion/cohesion.c:8-49,63-85` | No live ranking | **MISSING** | Governance only; no model effect. |
| `greed_index_compute` (clamped capture+nexus+malice, 0-300) / `greed_guard_*` | `WuBuCore/src/greed_index/greed_index.c:5-25`, `WuBuCore/src/greed_guard/greed_guard.c:17-75` | No live caller | **MISSING** | Governance only; no model effect. |
| `escalate_decide` / `vigilance_triage` (weighted severity + Fengqiao 0/1/2) | `WuBuCore/src/escalate/escalate.c:5-30`, `WuBuCore/src/vigilance/vigilance.c:23-63` | No live caller | **MISSING** | Governance only; no model effect. |
| `fc_collisions`, `fc_dangling`, `fc_amended` | `WuBuCore/src/filing_check/filing_check.c:5,19,36` | No live duplicate/dangling-reference check | **MISSING** | Could gate eval-manifest/config collisions; no BPC claim. |
| `rotation_check` / `rotation_ratchet` (term limits, age bounds, monotone run > max_one_way) | `WuBuCore/src/rotation/rotation.c:8-44,46-74` | No live caller | **MISSING** | Governance only; no model effect. |

## 3. WuBuCore — language, law and out-of-model simulations

| Construct / equation | Source evidence | WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| `plain_lang_score` (FRES, Flesch-Kincaid grade), `plain_lang_flags`, `plain_lang_ste` (STE sentence cap/passive/and-or/abbrev/perfect/noun-cluster) | `WuBuCore/src/plain_lang/plain_lang.c:249,277,371` | No readability gate on generated text or docs | **MISSING** | G7 output-quality eval (FRES/STE); no BPC change. |
| `zh_lang_score` (chars/sentence, char diversity, difficult-char ratio) | `WuBuCore/src/zh_lang/zh_lang.c:60,675-750` | No Chinese readability gate | **MISSING** | G7 Chinese output eval; no BPC change. |
| `wubu_laws_check` (5-flag compliance) | `WuBuCore/src/wubu_laws/wubu_laws.c:16-35` | No live caller | **MISSING** | G7 agent-policy gate; no BPC change. |
| `penny_weight_audit`, `penny_weight_worth`, `penny_weight_redeem`, `penny_weight_shipping` | `WuBuCore/src/penny_weight/penny_weight.c:5,14,19,30` | No live caller | **MISSING** | Governance/economic only; no model effect. |
| `status_loop_run`, `vacant_lot_*`, `lifespan_loop_report`, `numbing_run`, `better_service_run` | `WuBuCore/src/status_loop/status_loop.c:16`, `vacant_lot/vacant_lot.c:5,13,24`, `WuBuCore/src/lifespan_loop/lifespan_loop.c:12,20`, `WuBuCore/src/numbing/numbing.c:5`, `WuBuCore/src/better_service/better_service.c:5` | No live caller | **MISSING** | Civic/economic simulations; no model or training effect. |
| `wgfaa_tracker.py` bubble score | `WuBuCore/tools/wgfaa_tracker.py:1-245` | No live caller | **MISSING** | Out of model scope. |

## 4. WuBuHIVE — stable storage, allocators, concurrency, budgets, packing

| Construct / equation | Source evidence | WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| `wb_hive` linked blocks + skipfield + freelist + stable addresses | `WuBuHIVE/src/wb_hive.c:119-263` | `WuBuHiveStore` at `src/wubu_hive.c:98-330`; wired live through `wubu_compute_hive_init_ex` (`src/wubu_hive.c:538`) from both CPU and CUDA trainers (`src/wubu_model.c:13330,14069`) behind `--hive-store-fast` (default on, `--no-hive-store-fast` control) | **WIRED** | Memory/latency: base store live; optimizations below implemented (docs/HIVE_STORE_FAST.md). |
| Address-sorted block index for `O(log blocks)` drop (`wb_hive_bidx_add`, `find_block`, `wb_hive_drop`) | `WuBuHIVE/src/wb_hive.c:45-79,139-153,281-310` | `order` index + `hive_find_block_bsearch` used by `wubu_hive_drop`/`wubu_hive_slot_gen` when `fast` (`src/wubu_hive.c:70-96,191-229`); linear fallback kept for the control arm | **WIRED** | 100k-slot CPU drop 77.8 ns -> 9.65 ns (8.06x lower, `tests/test_wubu_hive_store.c`). |
| Growing blocks `wb_hive_init_growing` + doubling to `max_block_cap` | `WuBuHIVE/src/wb_hive.c:9-39,126-130` | `wubu_hive_store_init_ex(..., max_block_cap, fast)`; `wubu_hive_emit` doubles `next_cap` up to `max_block_cap` (`src/wubu_hive.c:148-189`); CLI `--hive-store-max-block-cap` | **WIRED** | Fewer blocks, faster index; defaults to auto cap (>= block_cap) in live trainers. |
| Broadword skipfield iteration in `wb_hive_foreach` | `WuBuHIVE/src/wb_hive.c:312-352` | `wubu_hive_next` scans 8 skip bytes per word via SWAR zero-byte mask + `ctz` (`src/wubu_hive.c:243-281`) | **WIRED** | Iteration over holes is 8x fewer loop steps; semantics identical. |
| `wb_hive_clear_with` (per-live-element destructor) and `wb_hive_validate` invariant codes | `WuBuHIVE/src/wb_hive.c:213-221,364-399` | `wubu_hive_clear_with` + `wubu_hive_validate` (`src/wubu_hive.c:118-146,285-355`); `wubu_compute_hive_destroy` tears down through the destructor callback | **WIRED** | G5 correctness gate; `tests/test_wubu_hive_store.c` checks invariants after every drop/reuse phase. |
| Generation handles `wb_hive_init_handles`, `wb_hive_handle_of/get/drop` | `WuBuHIVE/src/wb_hive.c:132-194` | Live has per-slot `gen` (`WuBuHiveBlock.gen` at `include/wubu_hive.h:30`) and `wubu_hive_slot_gen` (`src/wubu_hive.c:113`), but no validated handle type | **PARTIAL** | Stale-reference detection; memory +4 B/slot. |
| `wb_tagheap` tagged-lifetime bump heap (`alloc(tag)` / `reset_tag`, per-thread TLS) | `WuBuHIVE/src/wb_tagheap.c:22-191` | `_Thread_local` fixed scratch arrays exist (`src/wubu_tiling.c:1908`, `src/wubu_kernels.c:5166`), but no tag-lifetime heap or reset | **MISSING** | Memory/latency: step-scoped scratch with zero per-allocation free. |
| `wb_frame` bump allocator (`wb_frame_alloc` / `reset`) | `WuBuHIVE/src/wb_frame.c:10-32` | No live equivalent; each step uses malloc/TLS scratch ad hoc | **MISSING** | Latency/memory: O(1) reset per step. |
| `wb_pool` worker pool + deterministic `wb_pool_map` split (`int64_t` math) | `WuBuHIVE/src/wb_pool.c:56-201` | Persistent compute hive exists (`src/wubu_hive.c:228-570`); work-stealing pool exists at `src/wubu_hive_mesh.c:2004-2070`; no deterministic chunk map | **PARTIAL** | Speed and deterministic reduction; no BPC change. |
| `wb_budget` named byte budgets (`charge/refund/peak/over/any_over`) | `WuBuHIVE/src/wb_budget.c:8-80` | No budget set; efficiency measured post-hoc by `scripts/wubu_efficiency_pareto.py:442` | **MISSING** | Memory accounting and fail-closed VRAM cap; no BPC change. |
| `wb_pack` 32-bit-word width table (`f32/f16/i8/i4/i2`), `wb_pack_bytes`, `wb_pack_group_bytes`, `wb_pack_group_fits` | `WuBuHIVE/src/wb_pack.c:12-40,120-135` | `wubu_register_stacking_cost` (`src/wubu_register.c:1442-1454`) accounts f32/4x16/8x8; BitBall handles ceil groups (`src/wubu_bitball.c:1136-1137`); no generic word table or `group_fits` gate | **PARTIAL** | Memory accounting and tail-group correctness; no BPC claim without A/B. |
| `wb_atomic_*` explicit ordering wrappers | `WuBuHIVE/include/wb_atomic.h:19-30` | Live mesh uses `_Atomic`/`stdatomic` directly (`include/wubu_hive_mesh.h:45-47,366-390`) | **PARTIAL** | Portability/ordering clarity; no performance claim. |
| `wb_tls` portable TLS slot | `WuBuHIVE/src/wb_tls.c:13-90` | Live uses `_Thread_local` directly (`src/wubu_model.c:4767`, `src/wubu_kernels.c:5166`, `src/wubu_tiling.c:1908`) | **PARTIAL** | Portability only; no BPC change. |
| GPU residency LRU cache contract (identity tuple, generation counter, use-clock, owned/borrowed flag) | `WuBuHIVE/docs/HIVE_AS_GPU_RESIDENCY.md:1-27` | No paged residency cache for quantized matrices in the live trainer | **MISSING** | G2/G3: keeps large quantized slabs in 8 GB VRAM without stale-slot reads. |

## 5. WuBu — P2P distributed inference design

| Construct / equation | Source evidence | WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| Multi-token-prediction speculative decode (shared hidden state, batched verify, greedy accept) | `WuBu/ARCHITECTURE.md:17-25`; `WuBu/docs/walkway/03-kernel-layer.md:32-46` | Live MTP heads (`--mtp-steps`, `include/wubu_model.h:90-91`), self-speculative decoder `wubu_generate_speculative` (`src/wubu_model.c:14823`), flex MTP verify (`src/wubu_flex_infer.c:3944`) | **WIRED** (self-speculative); separate 2-layer draft is **MISSING** | Latency/token; already wired in the live path. |
| INT4 group-wise quantization (32-group, FP16 scales) and tensor-core INT4 matmul | `WuBu/docs/walkway/03-kernel-layer.md:9-26`; `WuBu/ARCHITECTURE.md:36-38,132` | BitBall quantizer with `group_size`/groups (`src/wubu_bitball.c:1136-1137,1178`); KVFS int4/8/fp16 pager (`src/wubu_kvfs_pager.c:2522`); no INT4 tensor-core matmul | **PARTIAL** | G3 memory/speed for large models; no G1 BPC claim. |
| Fixed 64 MB shard split + signed manifest with shard Merkle root + per-shard verify | `WuBu/ARCHITECTURE.md:45-58`; `WuBu/docs/walkway/04-p2p-layer.md:9-60` | Hive node publishes a whole checkpoint with one SHA-256 (`scripts/wubu_hive_node.py:556-575,912-936`); no shard split or Merkle proof | **MISSING** | G2 outage survival/partial resume; no BPC claim. |
| Rarest-first shard download scheduler; shard inventory / DHT peer discovery | `WuBu/ARCHITECTURE.md:47-58,104-157`; `WuBu/docs/walkway/04-p2p-layer.md:20-58` | GitHub hub pull/publish via `scripts/wubu_hive_node.py`; no DHT or rarest-first scheduler | **MISSING** | G2 distribution; no G1 effect. |
| Proof-of-seeding `H(shard_id, block_height, node_pubkey)` with validator shard-hash check | `WuBu/ARCHITECTURE.md:63-71`; `WuBu/docs/walkway/05-rtc-layer.md:9-26` | No proof path in the tree | **MISSING** | G2 incentive/federation; no model effect. |
| Proof-of-inference commitment `H(input, output, layers, timestamp)` + random-layer activation challenge / MTP draft verify | `WuBu/ARCHITECTURE.md:73-80`; `WuBu/docs/walkway/05-rtc-layer.md:28-40`; `WuBu/docs/walkway/07-verify.md:14-17` | Eval manifests include binary/checkpoint SHA-256 only (`scripts/wubu_hive_node.py:912-945`); no per-inference commitment or activation challenge | **MISSING** | G5 trust/verification; no BPC claim. |
| CUDA graph caching for inference pipeline | `WuBu/docs/walkway/06-deploy-layer.md:27-31`; `WuBu/ROADMAP.md:11` | `cudaGraph` absent across `src/` | **MISSING** | G3 launch-overhead/latency; no BPC claim. |

## 6. Owner math already present in WuBuPreTrain but unwired

| Construct / equation | Live source | Current caller | Status | Expected effect |
|---|---|---|---|---|
| `WuBuHiveStore`, `WuBuComputeHive`, distributed hive (`wubu_dist_hive_allreduce_f64`) and checkpoint helpers | `src/wubu_hive.c:41-1060`, `include/wubu_hive.h:28-185` | Compute hive is used when `workers > 1` (`src/wubu_model.c:11237`); distributed hive only with hive flags | **PARTIAL** | Worker-path speed/memory; most WuBuHIVE optimizations still missing (section 4). |
| WuBuHive P2P mesh: tangent all-reduce, Einstein-midpoint all-reduce, Krum/trimmed-mean, elastic membership, top-k compression with error feedback, spec tree verify, work-stealing pool | `src/wubu_hive_mesh.c:85-2070,3201`; `include/wubu_hive_mesh.h:6-17` | Only tests (`tests/test_hive_mesh.c`) and KVFS self-test (`tests/test_kvfs_pager.c:1028`); no trainer/decode call | **PRESENT-UNWIRED** | G2 distributed training and G3 work-stealing/speculative latency; needs matched A/B. |
| Register stacking accounting `wubu_register_stacking_cost`, packed f16/int8 matvec | `src/wubu_register.c:1442-1454`; `include/wubu_register.h:36-71` | Registered and tested; no caller in `src/` outside `wubu_register.c` | **PRESENT-UNWIRED** | G3 memory/speed; needs A/B. |
| Poincaré-cluster semantic dedup (`wubu_nemo_embed_text` + centroid distance threshold) | `src/wubu_nemo_data.c:250-290,416-470,1281` | Available via `--nemo-curate` CLI (`src/wubu_main.c:5966,8619`); default off | **PARTIAL** | G1 data efficiency; only approximate embed-neighbour dedup, no exact Merkle dedup. |
| BitBall group quantization with ceil-group tail handling | `src/wubu_bitball.c:1136-1137,1178-1310` | Quantization CLI path (`src/wubu_main.c:1963-2111`); not the default FP32 train path | **PARTIAL** | G3 memory; exact group/tail accounting gate still missing. |

## 7. Highest-value gaps from this area (ranked by expected gain per cost)

The ranked experiment cards for every item below are in
[`research/math_cards_core.json`](../../research/math_cards_core.json). Ranked by expected gain per engineering cost,
with existing owner math ahead of new inventions:

1. **Merkle corpus dedup + train/val contamination seal** — `WuBuCore` Merkle forest + SHA-256 into the data
   ingestion path; the only item in this area with a direct held-out BPC lever.
2. **WuBuHIVE sorted block index / growing blocks / broadword iteration** — port the measured 25.6x drop win (1810 ns vs 70.8 ns; the 257x in WuBuHIVE's README is `drop_at` vs bare pointer, not pre-index vs post-index) into the
   live `WuBuHiveStore`; cheap, affects every worker-mode training step.
3. **Tag-lifetime scratch (`wb_tagheap` + `wb_frame`)** — step-scoped scratch replaces ad-hoc malloc/TLS; memory and
   latency at matched tokens.
4. **Skill-weighted MTP head combination (`world_model_aggregate`)** — owner math applied to the existing MTP heads;
   latency/token at matched output.
5. **Deterministic work-stealing reduce** — wire `wubu_mesh_ws_pool` / `wb_pool_map` into the CPU reduce path.
6. **Decline-gate loss anomaly** — replace the fixed EMA multiplier with the owner z-score gate as a configurable
   alternative; cheap G1 stability experiment.
7. **Merkle-sharded checkpoint manifests** — G2 resumable transfers with per-shard proofs.
8. **GPU slab residency with generation counters** — G2/G3 memory for large quantized models.
9. **Group-fit / register-stacking accounting** — wire `wb_pack` into BitBall/register accounting.
10. **Branch speculation tree verification** — wire the existing `wubu_mesh_spec_verify_tree` into MTP decode.
11. **Goodhart eval-integrity gate** — fail closed on gamed numeric gates (G5).
12. **Plain-language / STE / Chinese readability gate** — wire `plain_lang`/`zh_lang` into the output scorecard (G7).
13. **Byzantine/elastic mesh aggregation** — wire the existing Krum/elastic code into multi-node training (G2).
14. **Proof-of-inference commitment + activation challenge** — G5 verification of remote inference.

## Non-claims

- Nothing in this file claims a measured BPC, speed, memory or capacity win. The numbers quoted for WuBuHIVE
  (70.8 ns vs 1810 ns drop; 615 vs 19,532 blocks; 23598 checks) come from the WuBuHIVE repository's own measurements
  and have not been re-measured on this tree.
- `D10`/`D11`/`D12` and `NIAH` remain **CONFIRMED_WEAKNESS**; no gate threshold was changed.
- Governance, social-simulation and token-ledger functions are inventoried for completeness and are not proposed as
  G1 model-quality levers.
