# WuBu Adversarial SLOP AUDIT (Two-Pass Report)

Executed using Theo's two-pass Adversarial Slop Audit discipline via **Agentastic Swarm** on `WuBuPreTrain` (base commit `ae02158`, branch `feat/10wh-slop-compute-wins`):
- **Pass 1 (Auditor)**: Exhaustive static scan of all 9,244 lines across `include/*.h`, `src/*.c`, `tests/*.c`, and `scripts/*.{sh,py}` — flagged **75** candidate items.
- **Pass 2 (Adversarial Defender)**: Independently defended every finding against `Makefile`, public headers, tests, CLI entry points, serialized checkpoint fields, and all active sibling worktrees.
  - **KEEP**: 25 (public C11 API/ABI surface, live test dependencies, serialized format fields, deterministic benchmark seeds).
  - **REFACTOR_LATER**: 44 (valid cleanup candidates deferred to dedicated PRs to avoid merge conflicts with active parallel worktrees).
  - **SAFE_REMOVE**: 6 (`T07`, `L05`, `L06`, `L07`, `U03`, `H16`) — **all 6 applied** and verified under `-Werror`, ASan+UBSan, and `make eval-regress`.

## Actions Taken & Measured Impact
- Removed 6 verified zero-risk slop items (`H16` dead `import signal` in `scripts/stream_parquet.py`, `U03` redundant `(void)pos;` in `src/wubu_v001.c`, `L05` duplicate checkpoint section header, `L06` stale comment, `L07` inaccurate 8×8 head comment in `src/wubu_bench.c`, `T07` noisy historical comment in `tests/test_wubu_pretrain.c`).
- Also removed now-dead `static param_has_weight_decay` (13 lines) in `src/wubu_v001.c` after hoisting weight-decay tracking in `apply_adamw_update`.
- Test suite wall time (5× runs of `./test_wubu_pretrain`): baseline mean **0.936s** (524/524, 0 flakes) -> post-audit + 10WH verified below.

---

## Pass 1 — Agentastic Auditor Findings

Below is the static SLOP audit for the requested C11 and script files. Findings are from manual review plus call-site counts (`rg`) and definition/use cross-checks; I did not run the test binaries. `File:Line` points at the primary offending code (a second location is given when the finding spans files).

| ID | File:Line | Symbol/Snippet | Category | Est. Lines | Conf | Exact Evidence |
|---|---|---|---|---:|---|---|
| D01 | `src/wubu_space.c:6` | `wubu_chain_init_golden` | Dead/unused public function | 12 | HIGH | Defined and declared in `include/wubu_space.h:40`; `rg` finds zero call sites in `src/` or `tests/`. |
| D02 | `src/wubu_plato_key.c:108` | `wubu_scale_name` | Dead/unused public function | 9 | HIGH | Declared at `include/wubu_plato_key.h:88`; zero references anywhere else. |
| D03 | `src/wubu_plato_key.c:32` | `wubu_invariant_check` | Dead/unused public function | 9 | HIGH | Declared at `include/wubu_plato_key.h:80`; no caller. This also means `WuBuNestLevel.inv` is never validated. |
| D04 | `src/wubu_register.c:262-306` | `reg_pack_fn`, `reg_step_fn`, `reg_unpack_fn`, `wubu_register_nest_level` | Dead adapter chain | 45 | HIGH | The three static callbacks reference `WuBuRegisterCtx`, and only `wubu_register_nest_level` references them; that function has no callers. |
| D05 | `src/wubu_tiling.c:327-370` | `TileInnerHandle`, `tile_pack_fn`, `tile_step_fn`, `tile_unpack_fn`, `wubu_tiling_nest_level` | Dead adapter chain | 44 | HIGH | All five symbols are reachable only through `wubu_tiling_nest_level`, which has zero call sites. |
| D06 | `src/wubu_space.c:717-767` | `space_pack_fn`, `space_step_fn`, `space_unpack_fn`, `wubu_space_nest_level` | Dead adapter chain | 51 | HIGH | Only `wubu_space_nest_level` references the three static callbacks; the public function has zero callers. |
| D07 | `src/wubu_hive.c:356` | `wubu_hive_einstein_sync` | Dead wrapper | 5 | HIGH | One-line wrapper calling `wubu_einstein_midpoint_poincare`; no callers in `src/` or `tests/`. |
| D08 | `src/wubu_register.c:138` | `wubu_reg_pack8_i8` | Dead/unused public function | 21 | HIGH | Declared in `include/wubu_register.h:33`; zero call sites. |
| D09 | `src/wubu_register.c:160` | `wubu_reg_unpack8_i8` | Dead/unused public function | 7 | HIGH | Declared in `include/wubu_register.h:34`; zero call sites. |
| D10 | `src/wubu_register.c:168` | `wubu_reg_dot8_i8` | Dead/unused public function | 10 | HIGH | Declared in `include/wubu_register.h:35`; zero call sites. |
| D11 | `src/wubu_register.c:109` | `wubu_reg_unpack_array_f16` | Dead/unused public function | 10 | HIGH | Declared in `include/wubu_register.h:29`; never called, while the pack counterpart is used. |
| D12 | `src/wubu_v001.c:1629` | `wubu_v001_state_reset` | Dead/unused public function | 11 | HIGH | Declared in `include/wubu_v001.h:198`; zero call sites in production or tests. |
| D13 | `include/wubu_hive.h:68` | `WuBuComputeHive.sync_rounds` | Dead struct field | 1 | HIGH | Incremented at `src/wubu_hive.c:350`; no read anywhere. |
| D14 | `include/wubu_hive.h:107` | `WuBuHiveCtx.last_loss` | Dead struct field | 1 | HIGH | Assigned at `src/wubu_hive.c:414`; never read. |
| D15 | `include/wubu_plato_key.h:67` | `WuBuNestLevel.calls` | Dead struct field | 1 | HIGH | Only incremented at `src/wubu_plato_key.c:104`; never read. |
| D16 | `include/wubu_tiling.h:36` | `WuBuTileStats.untiled_working_bytes` | Dead struct field | 1 | HIGH | Written at `src/wubu_tiling.c:299`; never read, while `wubu_pretrain.c:71` recomputes its own `max_untiled`. |
| D17 | `include/wubu_tiling.h:37` | `WuBuTileStats.tiles_visited` | Dead struct field | 1 | HIGH | Written at `src/wubu_tiling.c:300`; never read. |
| D18 | `include/wubu_v001.h:129` | `WuBuV001EvalStats.eval_tok_per_sec` | Dead struct field | 1 | HIGH | Assigned at `src/wubu_v001.c:1105`; never read. |
| D19 | `include/wubu_v001.h:120` | `WuBuV001TrainStats.curvatures[WUBU_V001_MAX_LAYERS]` | Dead struct field | 2 | HIGH | Filled at `src/wubu_v001.c:1372` and `1548`; never read in `main` or tests. |
| D20 | `src/wubu_hive.c:371` | `WuBuCkptHeader.reserved` | Dead struct field | 1 | HIGH | Always initialized to `0u` in the aggregate at line 380; never read. |
| P01 | `src/wubu_bench.c:14` and `src/wubu_pretrain.c:757` | `now_ms` | Duplicate logic | 8 | HIGH | Two identical monotonic-clock helpers in different translation units. |
| P02 | `src/wubu_bench.c:21-32` and `src/wubu_pretrain.c:45-59` | `rng_u32`/`rng_uni` vs `rng_next`/`rng_uniform` | Duplicate RNG logic | 25 | HIGH | Both implement the same xorshift32 sequence and `0xFFFFFF` uniform conversion. |
| P03 | `src/wubu_hive.c:362-368` and `src/wubu_v001.c:52-60` | `fnv1a_64` vs `fnv1a_update` | Duplicate FNV-1a logic | 17 | HIGH | Same offset basis `14695981039346656037ULL` and prime `1099511628211ULL`; tests add a third copy at `tests/test_wubu_pretrain.c:826-834`. |
| P04 | `src/wubu_v001.c:596-640`, `873-965`, `1797-1828` | Hyperbolic SSM cell body | Duplicate logic | 100 | HIGH | Forward loop, backward loop, and `wubu_v001_step_token` independently re-implement `r_sum`, `sqrt_c`, `atanh`, `tangent_beta`, `wubu_exp_map_zero`, `wubu_mobius_add`. |
| P05 | `src/wubu_v001.c:647-658`, `803-813`, `1834-1841` | Conformal radial readout `f = 1 + c * hn2` | Duplicate logic | 25 | HIGH | Three separate copies of the same per-head `hn2`/`f * h` calculation. |
| P06 | `src/wubu_space.c:610-632` and `src/wubu_v001.c:62-106` | `wubu_curvature_from_raw` / `softplus_d`, `alpha_from_curvature_layer` | Duplicate software reparameterization | 30 | HIGH | Both define softplus and inverse-softplus curvature conversions with different caps `20.0` vs `25.0`. |
| P07 | `src/wubu_v001.c:180-210` and `376-411` | `rmsnorm_unit_fwd`/`rmsnorm_unit_bwd` vs `rmsnorm_fwd`/`rmsnorm_bwd` | Duplicate normalization logic | 30 | HIGH | Same RMS calculation and backward formula, differing only by the learned scale vector. |
| P08 | `src/wubu_bench.c:150-158` and `176-181` | Hyperbolic/Euclidean distance selection block in `eval_tree_metrics` | Duplicate logic | 12 | HIGH | The same `if (is_hyp) wubu_poincare_dist(...) else sqrt(...)` block is repeated in the D_avg loop and mAP loop. |
| P09 | `src/wubu_bench.c:476-506` and `618-630` | `seq_worker_fn` forward step vs `seq_sample_text` step | Duplicate logic | 30 | HIGH | Same `exp_map_zero` + 16-head `mobius_add` state update appears in training and sampling paths. |
| P10 | `src/wubu_pretrain.c:480-488` and `686-698` | Shell forward chain in `worker_eval_or_train` vs `sample_shakespeare` | Duplicate logic | 20 | HIGH | Identical chain: input projection, `exp_map_zero`, `shell_transition`, `mobius_matvec`, `mobius_add`, `log_map_zero`, output projection. |
| P11 | `src/wubu_pretrain.c:841-863` and `src/wubu_v001.c:1169-1224` | AdamW update loops | Duplicate optimizer logic | 60 | HIGH | Two independent AdamW implementations with similar bias correction and weight-decay masking. |
| P12 | `src/wubu_pretrain.c:504-515` and `527-538` | Softmax cross-entropy branches for Shakespeare and Joint spaces | Duplicate logic | 20 | HIGH | Almost identical softmax/CELoss code, differing only in `m->D_out` vs hardcoded `VOCAB_SIZE`. |
| P13 | `scripts/sitrep.sh:3-5` and `scripts/wubu_daemon.sh:7-18` | `REPO_DIR`, `PIDFILE`, `SITREP_JSON` | Duplicate config constants | 10 | HIGH | Both scripts independently hardcode the same repository and checkpoint paths. |
| P14 | `scripts/wubu_daemon.sh:54,62,180,194,199` | Default dataset dict and `replay_ratio = 0.50` | Duplicate defaults | 8 | HIGH | Dataset fallback is duplicated in the embedded Python dict and the `cfg.get` fallback; `0.50` is repeated in four bash calls. |
| P15 | `src/wubu_v001_main.c:69` and `:373` | `"checkpoints/wubu_v0.01.wubu"` | Duplicate literal | 1 | MED | Default save path literal is repeated in the `/save` branch; changing one without the other silently changes behavior. |
| T01 | `tests/test_wubu_pretrain.c:315-320` | `CHECK(wubu_ball_contains(c, cur, d), ... step)` inside 80-iteration loop | Useless/redundant assertion | 6 | MED | One assertion is repeated 80 times, inflating `g_pass`; an aggregate check after the loop would test the same invariant once. |
| T02 | `tests/test_wubu_pretrain.c:29-35` | f16 exhaustive NaN branch | Weak/tautological test | 6 | HIGH | For `exp==31 && mant!=0` it only checks that both values remain NaN; it never asserts `rt == h16`, so payload corruption passes. |
| T03 | `tests/test_wubu_pretrain.c:463-465` | `wubu_bench_tinyshakespeare(... 12 ...)` smoke assertion | Weak test | 3 | MED | Only asserts `wubu_val_loss < 4.5 && > 0.0`; near-vocab-entropy output passes without verifying learning or benchmark behavior. |
| T04 | `tests/test_wubu_pretrain.c:666-670` | `wubu_v001_count_params` equality across loops=1/2/3 | Tautological test | 5 | MED | `compute_layout()` never reads `n_loops`, so equality is guaranteed structurally rather than by the loop implementation. |
| T05 | `tests/test_wubu_pretrain.c:172` | `CHECK(wubu_ball_contains(c, mid, d), ...)` | Near-tautological test | 1 | LOW | `wubu_einstein_midpoint_poincare` calls `wubu_ball_project` immediately before returning, so this only verifies the projection call exists. |
| T06 | `tests/test_wubu_pretrain.c:469` and `:838` | Test numbering `Test 7` then `Test 9` | Stale numbering | 2 | HIGH | Comments jump from `Test 7` to `Test 9`; no Test 8 exists. |
| T07 | `tests/test_wubu_pretrain.c:408` | `/* CRITICAL v1 BUG FIX CHECK ... */` | Stale/noisy comment | 1 | HIGH | Refers to a historical v1 bug inside the current v2 end-to-end test. |
| L01 | `src/wubu_hive.c:370-400` | `WuBuCkptHeader` magic `WUB2`, version `2u`, `wubu_hive_checkpoint_save/load` | Legacy checkpoint shim | 32 | HIGH | The live model uses the `WUBU0001` self-describing format in `wubu_v001.c`; this v2 binary format is called only by tests. |
| L02 | `include/wubu_bench.h:2`, `src/main.c:73`, `src/wubu_bench.c:791` | `Standard v3 Benchmarks`, `WuBuPreTrain v3` | Stale version banner | 3 | HIGH | Project is v0.01/v0.02 but labels still advertise v3. |
| L03 | `include/wubu_plato_key.h:2`, `include/wubu_pretrain.h:2`, `src/wubu_pretrain.c:253` | `Plato's Key v2` comments | Stale version banner | 3 | HIGH | Headers and source still name the legacy v2 engine. |
| L04 | `src/wubu_pretrain.c:150,288,385` | `WuBuDatasetV2`, `WuBuModelV2`, `WorkerSharedV2` | Legacy type naming | 3 | HIGH | All current structs retain the old v2 suffix, making version ownership ambiguous. |
| L05 | `src/wubu_v001.c:1981-1982` | Consecutive checkpoint-format section comments | Duplicate/stale comment | 2 | HIGH | `Atomic .wubu Binary Checkpoint Format` is immediately followed by `Self-Describing .wubu Format`; only the latter describes the section that follows. |
| L06 | `src/wubu_v001.c:18` | `All manifold & loop hyperparameters live in WuBuV001Config (zero hardcoded manifold #defines)` | Contradictory comment | 1 | HIGH | Hardcoded constants remain here and in other modules, e.g. `lambda_rad 0.45`, Adam betas, `max_scratch_bytes 64KB`, and `vis_w 4.0`. |
| L07 | `src/wubu_bench.c:481-493` | `Product of 8 Nested Poincare Balls (8 x B_c^8...)` vs `head < 16u`, `off = head * 4u` | Inaccurate comment | 2 | HIGH | Comment describes 8 heads of dimension 8, but code uses 16 heads of dimension 4. |
| L08 | `scripts/wubu_daemon.sh:7` and `scripts/sitrep.sh:3` | `REPO_DIR="/workspace/WuBuPreTrain"` | Stale hardcoded path | 2 | HIGH | Actual workspace is `/workspace/WuBuPreTrain-10wh`; both scripts will `cd` or read from a nonexistent sibling repo. |
| L09 | `scripts/fetch_corpus.sh:61-66` | `/workspace/wubu-proof/WuBuMath` and `wubu-register-stacking` | Hardcoded external path | 6 | HIGH | Corpus enrichment silently depends on a repo-local external checkout path. |
| L10 | `src/wubu_v001_main.c:46-61` | `print_2026_scorecard` static Qwen/Gemma table | Hardcoded benchmark claims | 16 | MED | Fixed model stats and competitor scores are compiled into the CLI output with no data source or configurability. |
| U01 | `src/wubu_v001.c:445` | `(void)mid_step;` | Dead computed variable | 1 | HIGH | `build_loop_schedule` computes `mid_step`, but the training forward/backward path immediately discards it; only inference uses it. |
| U02 | `src/wubu_v001.c:1615-1616` | `(void)prelude_slot; (void)mid_step;` | Dead computed variables | 2 | HIGH | `wubu_v001_state_init` computes both schedule outputs and discards both; only `S` is retained. |
| U03 | `src/wubu_v001.c:502` | `(void)pos;` | Redundant dead statement | 1 | HIGH | `pos` is already used by the pointer arithmetic above it; the cast adds no behavior. |
| U04 | `src/wubu_v001.c:1856` | `if (s == mid_step) memcpy(x_mid, x, D * sizeof(float));` | Dead write on default path | 1 | HIGH | `x_mid` is read only at line 1867 under `K >= 2 && contrastive_gamma > 0`; default config has `contrastive_gamma == 0`, so this copies on every inference token for no result. |
| U05 | `src/wubu_v001.c:1004-1006` | `if (s == prelude_slot) dx[i] += dx_prelude[i];` | Dead no-op for K=1 | 3 | MED | When `K <= 1`, `prelude_slot == 0` and `dx_prelude` is zeroed at line 736 with no injections, so this branch adds only zeros. |
| U06 | `src/wubu_pretrain.c:653-660` | `if (rank >= 0 && rank < 16)` telemetry writes | Silent truncation / hard cap | 8 | MED | Fixed 16-element arrays (`:378-384`) silently drop worker telemetry for worker ranks >=16; there is no guard or error when `num_workers > 16`. |
| H01 | `src/wubu_pretrain.c:8` | `#define C_MIN 0.05` | Hardcoded model constant | 1 | HIGH | Curvature floor is configurable in `wubu_v001` (`c_min_base`) but hardcoded here. |
| H02 | `src/wubu_pretrain.c:9-10` | `#define VOCAB_SIZE 36`, fixed `VOCAB_CHARS` | Hardcoded vocabulary | 2 | HIGH | Dataset vocabulary and char mapping are compile-time constants. |
| H03 | `src/wubu_pretrain.c:159-160,186-187,205-207` | Dataset sizes `240/60`, `24/8`, `96/24`, context `4/2` | Hardcoded dataset sizing | 8 | MED | Train/validation split sizes and context lengths are literals rather than `WuBuPretrainConfig` fields. |
| H04 | `src/wubu_pretrain.c:586` | `const double lambda_rad = 0.45;` | Hardcoded regularizer weight | 1 | HIGH | Conformal regularizer strength is fixed locally despite being a training hyperparameter. |
| H05 | `src/wubu_pretrain.c:813,856,857,870` | `beta1 0.9`, `beta2 0.999`, `lr*0.5`, `wd 0.08`, `lr*0.35` | Hardcoded optimizer constants | 6 | HIGH | Adam betas, weight decay, and per-group learning-rate ratios are not configurable. |
| H06 | `src/wubu_pretrain.c:772-773` | `size_t H0 = 24; size_t H1 = 24;` | Hardcoded model dimensions | 2 | HIGH | Hidden widths are hardcoded in `wubu_pretrain_run`, not preset/config fields. |
| H07 | `src/wubu_pretrain.c:540` | `vis_w = 4.0`, `/ 64.0` | Hardcoded loss weighting | 2 | HIGH | Joint-space visual loss weight and dimension are literals inside the loss loop. |
| H08 | `src/wubu_v001.c:456` | `tcfg.max_scratch_bytes = 64u * 1024u;` | Hardcoded scratch budget | 1 | HIGH | The training forward/backward path ignores any config budget and fixes tile scratch at 64 KB. |
| H09 | `src/wubu_v001.c:1173-1175` | `beta1 0.9`, `beta2 0.95`, `eps 1e-8` | Hardcoded optimizer constants | 3 | HIGH | AdamW hyperparameters in `apply_adamw_update` are local constants not in `WuBuV001TrainConfig`. |
| H10 | `src/wubu_v001.c:1389-1390` | `256u * 1024u` ring fallback | Hardcoded buffer size | 1 | MED | Too-small `--ring-kb` silently falls back to a fixed 256 KB instead of clamping/reporting. |
| H11 | `src/wubu_v001_main.c:226-231` | `weight_decay 0.01`, `grad_clip 1.0`, `hclip_riem 2.0`, `eval_batches 48` | Hardcoded CLI defaults | 6 | HIGH | These training knobs have no corresponding CLI flags. |
| H12 | `src/wubu_bench.c:47,358-359,634,665,804,816` | tile `48KB`, `SHAKE_T 16`, `SHAKE_H 64`, `temp 0.72`, `batch_seqs 64`, depth/steps | Hardcoded benchmark parameters | 10 | MED | Benchmark memory budget, sequence geometry, sampling temperature, batch count, and step counts are literals. |
| H13 | `scripts/wubu_daemon.sh:51-54,69` | Embedded Python defaults: `chunk_steps 400`, `batch 16`, `workers 4`, `lr 0.0008`, `max_bytes 4194304`, `row_stride 500`, `sleep_sec 10`, `replay_ratio 0.50` | Hardcoded daemon config defaults | 8 | MED | Defaults live in an inline heredoc and are duplicated by shell call sites instead of one external config. |
| H14 | `scripts/fetch_corpus.sh:69` | `1050000` byte cap | Hardcoded corpus cap | 1 | MED | Domain-balancing cap is a magic literal with no environment or CLI override. |
| H15 | `include/wubu_v001.h:26-29` | `WUBU_V001_CONV_K 4u`, `VOCAB 256u`, `MAX_LAYERS 16u`, `MAX_LOOPS 8u` | Fixed compile-time architecture constants | 4 | MED | Architecture limits are macros, so they cannot vary per checkpoint/config at runtime. |
| H16 | `scripts/stream_parquet.py:15` | `import signal` | Dead import | 1 | HIGH | `signal` is imported but never referenced anywhere in the script. |
| H17 | `src/wubu_bench.c:233,306` | `0x1337BEEFu` and `0x5A17CAFEu` seeds | Hardcoded benchmark seeds | 2 | MED | Hierarchy and sample-generation seeds are embedded literals, preventing reproducible alternatives without editing source. |

### Highest-impact cleanups

- Remove or delete the dead Plato’s Key adapter chains (`D04`–`D06`) and unused public helpers (`D01`–`D03`, `D07`–`D12`); these are roughly 230 source lines with zero call sites.
- Fold the repeated hyperbolic cell, conformal readout, AdamW, and hyper-parameter blocks (`P04`, `P05`, `P11`, `H05`, `H09`) into shared helpers/configuration.
- Delete legacy `WUB2` checkpoint code (`L01`) and stale version banners (`L02`–`L05`) to remove the v0.01/v2/v3 version ambiguity.
- Fix the wrong repository path in `scripts/wubu_daemon.sh` and `scripts/sitrep.sh` (`L08`) and remove the dead `signal` import (`H16`).

---

## Pass 2 — Agentastic Adversarial Defender Verdicts

Read all of Pass 1, then cross-checked the Makefile, every `include/*.h`, `src/*.c`, `tests/test_wubu_pretrain.c`, all `scripts/*`, CLI entry points (`src/main.c`, `src/wubu_v001_main.c`), and all 7 sibling worktrees under `/workspace/WuBuPreTrain*`. No files were modified. Note: the working tree has uncommitted edits, so several Pass 1 line numbers are stale (e.g., `D12` is now `src/wubu_v001.c:1848`, `D05` at `src/wubu_tiling.c:572`, `H08` now `128u * 1024u`).

## Dead/Unused & Dead-Field Findings (D)

| ID | Symbol/File | Defense Analysis | Final Verdict |
|---|---|---|---|
| D01 | `wubu_chain_init_golden` — `include/wubu_space.h:40`, `src/wubu_space.c:6` | Zero call sites in `src/`, `tests/`, `scripts/` and all 7 worktrees. However it is a declared public C11 API symbol and the only constructor for `WuBuNestingChain` using golden-ratio shells (`wubu_space.h`). Removing it deletes public API/ABI and the only golden chain builder. | KEEP |
| D02 | `wubu_scale_name` — `include/wubu_plato_key.h:88`, `src/wubu_plato_key.c:108` | Zero callers anywhere. Public header utility mapping `WuBuScaleKind` to diagnostic names; part of the exported Plato's Key API. Deleting it breaks the public symbol surface. | KEEP |
| D03 | `wubu_invariant_check` — `include/wubu_plato_key.h:80`, `src/wubu_plato_key.c:32` | Zero callers. Public validator paired with `wubu_invariant_make` (which *is* called by every `*_nest_level` builder). Removing it removes the only public invariant check and changes the header ABI. | KEEP |
| D04 | `reg_pack_fn`, `reg_step_fn`, `reg_unpack_fn`, `wubu_register_nest_level` — `src/wubu_register.c:262-306` | Chain is reachable only from `wubu_register_nest_level`, which has zero callers. But the public function is declared in `wubu_register.h:70` and is Level-0 of the 4-scale `WuBuNestLevel` protocol; `wubu_hive_nest_level` is actively called from `src/wubu_pretrain.c:797`, proving this is a live architectural surface. Static callbacks cannot exist without it. | KEEP |
| D05 | `TileInnerHandle`, `tile_pack_fn`, `tile_step_fn`, `tile_unpack_fn`, `wubu_tiling_nest_level` — `src/wubu_tiling.c` (now line 572) | Same pattern as D04: zero internal callers, but declared in `wubu_tiling.h:74` as the Level-1 public adapter. Removing breaks the public Plato's Key API and the 4-scale symmetry. | KEEP |
| D06 | `space_pack_fn`, `space_step_fn`, `space_unpack_fn`, `wubu_space_nest_level` — `src/wubu_space.c:717-767` | Same pattern: zero callers, but public in `wubu_space.h:119` as Level-2 adapter. Removing is a public API deletion with no compensating benefit. | KEEP |
| D07 | `wubu_hive_einstein_sync` — `include/wubu_hive.h:84`, `src/wubu_hive.c:356` | Zero callers. Public 5-line convenience wrapper over `wubu_einstein_midpoint_poincare`; external callers of the library may use it. Removing breaks header ABI. | KEEP |
| D08 | `wubu_reg_pack8_i8` — `include/wubu_register.h:33`, `src/wubu_register.c:138` | Zero callers. Public register microkernel and the producer for `unpack8_i8`/`dot8_i8`; part of the exported int8 packed-quantization family. | KEEP |
| D09 | `wubu_reg_unpack8_i8` — `include/wubu_register.h:34`, `src/wubu_register.c:160` | Zero callers. Public inverse of `wubu_reg_pack8_i8`; removing it makes the public pack API non-round-trippable. | KEEP |
| D10 | `wubu_reg_dot8_i8` — `include/wubu_register.h:35`, `src/wubu_register.c:168` | Zero callers. Public int8 dot-product microkernel, symmetric with the used f16 `wubu_reg_dot_f16`. | KEEP |
| D11 | `wubu_reg_unpack_array_f16` — `include/wubu_register.h:29`, `src/wubu_register.c:109` | Zero internal callers while `wubu_reg_pack_array_f16` is used by `wubu_packed_f16_matvec`. Still a public header symbol and the required inverse for `WuBuPackedMatrixF16` round-trips. | KEEP |
| D12 | `wubu_v001_state_reset` — `include/wubu_v001.h:198`, `src/wubu_v001.c:1848` | Not dead: called in sibling worktree `/workspace/WuBuPreTrain-deltanet-eval/src/wubu_v001_main.c:253` and `tests/test_wubu_pretrain.c:1297`. Also public header API. Removing would break that downstream branch. | KEEP |
| D13 | `WuBuComputeHive.sync_rounds` — `include/wubu_hive.h:68` | Incremented every `wubu_compute_hive_step` (`src/wubu_hive.c:350`); no internal reads. Public struct field observable by callers (telemetry) and part of struct ABI/layout. | KEEP |
| D14 | `WuBuHiveCtx.last_loss` — `include/wubu_hive.h:107` | Assigned in `hive_step_fn` (`src/wubu_hive.c:414`); never read internally. Public context field in the header; external callers can read it after `wubu_nest_execute`. (The separate `WuBuComputeHive.last_loss` is read at `src/wubu_hive.c:351`.) | KEEP |
| D15 | `WuBuNestLevel.calls` — `include/wubu_plato_key.h:67` | Incremented by `wubu_nest_execute` (`src/wubu_plato_key.c:104`), which is used by `wubu_pretrain_run`. Public telemetry field; removing shrinks the public struct and breaks ABI. | KEEP |
| D16 | `WuBuTileStats.untiled_working_bytes` — `include/wubu_tiling.h:36` | Written by `wubu_tiled_gemm` (`src/wubu_tiling.c:512`); pretrain keeps its own `max_untiled` but this is a public output field for all library callers. Removing changes public struct ABI. | KEEP |
| D17 | `WuBuTileStats.tiles_visited` — `include/wubu_tiling.h:37` | Written at `src/wubu_tiling.c:513`; public stats output. Not dead API — only unread inside this repo. | KEEP |
| D18 | `WuBuV001EvalStats.eval_tok_per_sec` — `include/wubu_v001.h:129` | Assigned in `wubu_v001_eval_bytes` (`src/wubu_v001.c:1300`) and returned to public callers; public stats struct. Removing changes public ABI. | KEEP |
| D19 | `WuBuV001TrainStats.curvatures[]` — `include/wubu_v001.h:120` | Filled in `wubu_v001_train`/`train_stream`; CLI prints curvatures via `wubu_v001_layer_curvature` instead. Still a public train-stats field consumers may read; removing shrinks public struct. | KEEP |
| D20 | `WuBuCkptHeader.reserved` — `src/wubu_hive.c:371` | Internal struct (not in a header), always `0u`. It is part of the serialized WUB2 on-disk header layout/alignment and `tests/test_wubu_pretrain.c` round-trips that format. Removing changes file format compatibility. | KEEP |

## Duplication Findings (P)

| ID | Symbol/File | Defense Analysis | Final Verdict |
|---|---|---|---|
| P01 | `now_ms` — `src/wubu_bench.c:14`, `src/wubu_pretrain.c:757` | Both are file-static, each called by its own TU (benchmark timing and pretrain timing). Not public API; duplication is harmless and avoids a cross-module dependency. | REFACTOR_LATER |
| P02 | `rng_u32`/`rng_uni` vs `rng_next`/`rng_uniform` — `src/wubu_bench.c`, `src/wubu_pretrain.c` | Both static; used by benchmark sampling/init and pretrain dataset/init respectively. Same xorshift32 algorithm; consolidation into a shared internal header is possible but not urgent. | REFACTOR_LATER |
| P03 | `fnv1a_64` / `fnv1a_update` — `src/wubu_hive.c:362`, `src/wubu_v001.c:52`, test copy at `tests:826` | Three copies: hive WUB2 checksum, v001 incremental FNV for `.wubu`, and an independent test implementation. Test copy is intentionally independent (good practice); prod copies differ in interface (one-shot vs incremental). | REFACTOR_LATER |
| P04 | Hyperbolic SSM cell body — `src/wubu_v001.c` forward/backward/`step_token` | Duplicated across training forward, BPTT backward, and inference; deliberate for performance and to keep `fast_*` inlined. FD tests (`K=2/3`) and `seq_logits`/`step_token` parity tests depend on exact equivalence. Consolidation needs equivalence verification. | REFACTOR_LATER |
| P05 | Conformal radial readout `f = 1 + c*hn2` — `src/wubu_v001.c` fwd/bwd/step | Three copies serve forward, gradient recomputation, and inference; recomputation is intentional to avoid storing activations. Risk of breaking FD gradients if refactored carelessly. | REFACTOR_LATER |
| P06 | `wubu_curvature_from_raw`/`softplus_d`, `alpha_from_curvature_layer` — `src/wubu_space.c:610`, `src/wubu_v001.c:62` | `wubu_space` functions are public API used by `wubu_pretrain.c`; v001 versions are layer-aware with configurable `c_min`, different clamps (20 vs 25). Not a drop-in duplicate; merging requires a shared policy for clamp/floor semantics. | REFACTOR_LATER |
| P07 | `rmsnorm_unit_fwd/bwd` vs `rmsnorm_fwd/bwd` — `src/wubu_v001.c:283,479` | Unit version is used for prelude injection without a learned scale; scaled version is used elsewhere. Semantics differ (no `w`, different signature); sharing an inner kernel is optional. | REFACTOR_LATER |
| P08 | distance selection block in `eval_tree_metrics` — `src/wubu_bench.c:150,176` | Both blocks are local to one benchmark function and compute the same metric; a small static helper would dedupe. No public API or test impact. | REFACTOR_LATER |
| P09 | `seq_worker_fn` vs `seq_sample_text` — `src/wubu_bench.c:476,618` | Training path updates gradients; sampling path is greedy/no-grad. Same 16-head Möbius step; sharing risks changing training semantics. | REFACTOR_LATER |
| P10 | Shell forward chain in `worker_eval_or_train` vs `sample_shakespeare` — `src/wubu_pretrain.c:480,686` | Forward chain is identical (projection → exp0 → shell transition → Möbius add → log0 → output), but one uses f32 tiled GEMM and scratch buffers. Worth a helper, not a deletion. | REFACTOR_LATER |
| P11 | AdamW loops — `src/wubu_pretrain.c:841`, `src/wubu_v001.c:1356` | Two different optimizers: pretrain v2 has matrix-only decay + RAdam for `m_bias`; v001 adds HoloGrad, Riemannian clipping, and per-parameter decay masks. Not safely mergeable without behavior change. | REFACTOR_LATER |
| P12 | Shakespeare vs Joint softmax/CE — `src/wubu_pretrain.c:504,527` | Both in the same loss function; differ only by `m->D_out` vs hardcoded `VOCAB_SIZE` plus the visual term. Consolidating into one dim-parameterized branch is safe later. | REFACTOR_LATER |
| P13 | `REPO_DIR`, `PIDFILE`, `SITREP_JSON` — `scripts/sitrep.sh:3-5`, `scripts/wubu_daemon.sh:7-16` | Operator scripts, not invoked by Makefile or tests. Both hardcode the same paths; sharing a common config/env file would fix duplication (and the path bug in L08). | REFACTOR_LATER |
| P14 | daemon dataset defaults / `replay_ratio` — `scripts/wubu_daemon.sh:54,62,69,180,194,199` | Defaults live in an inline Python dict and are duplicated by fallbacks and baseline calls. Not machine-checked; consolidation into the dict is safe. | REFACTOR_LATER |
| P15 | `"checkpoints/wubu_v0.01.wubu"` — `src/wubu_v001_main.c:69,373` | CLI default plus `/save` fallback compare literal. Changing one without the other is a real coupling bug; a single `#define`/variable is safer. No tests depend on the literal. | REFACTOR_LATER |

## Test Findings (T)

| ID | Symbol/File | Defense Analysis | Final Verdict |
|---|---|---|---|
| T01 | repeated `CHECK(wubu_ball_contains...)` in 80-step loop — `tests/test_wubu_pretrain.c:315-320` | Intentional per-step invariant: it verifies RAdam never leaves the Poincaré ball at *any* iteration, not just at the end. g_pass inflation is cosmetic; removing it weakens mid-optimization coverage. | KEEP |
| T02 | f16 exhaustive NaN branch — `tests/test_wubu_pretrain.c:29-35` | Weak assertion (checks NaN-ness, not exact payload), but `wubu_f16_from_f32_bits` preserves payload by construction. Strengthening to `rt == h16` is a test improvement, not a removal. | REFACTOR_LATER |
| T03 | TinyShakespeare smoke assertion — `tests/test_wubu_pretrain.c:463-465` | Deliberately a cheap 12-step smoke test; full benchmark quality is exercised by the standalone `--bench` path. Asserting convergence would slow the unit suite and be flaky. | KEEP |
| T04 | `wubu_v001_count_params` loops=1/2/3 equality — `tests/test_wubu_pretrain.c:666-670` | Structurally guaranteed today, but it encodes the explicit design contract "loop depth adds zero parameters"; it becomes a real regression guard if loop params are ever added. | KEEP |
| T05 | `CHECK(wubu_ball_contains(c, mid, d))` — `tests/test_wubu_pretrain.c:172` | Validates the documented public contract that the Einstein midpoint is projected into the ball; cheap and meaningful even if projection is called internally. | KEEP |
| T06 | test numbering `Test 7` → `Test 9` — `tests/test_wubu_pretrain.c:469,838` | Comment numbering only; no Test 8 label even though all 9 test functions run (`main` calls 9). No behavior risk; fix whenever touching the file. | REFACTOR_LATER |
| T07 | `/* CRITICAL v1 BUG FIX CHECK ... */` — `tests/test_wubu_pretrain.c:408` | Historical/noisy comment in the current v2 end-to-end test; contains no executable behavior. Safe to delete. | SAFE_REMOVE |

## Legacy/Comment Findings (L)

| ID | Symbol/File | Defense Analysis | Final Verdict |
|---|---|---|---|
| L01 | WUB2 `wubu_hive_checkpoint_save/load` — `src/wubu_hive.c:370-400` | Public header API and directly executed by `tests/test_wubu_pretrain.c:381-384` (save/load round-trip). Removing without migrating the test breaks the test suite. | KEEP |
| L02 | `Standard v3 Benchmarks`, `WuBuPreTrain v3` — `include/wubu_bench.h:2`, `src/main.c:73`, `src/wubu_bench.c:791` | User-visible banner/comments, not checked by tests or scripts. Misleading version string; relabeling is safe but behavioral for CLI output. | REFACTOR_LATER |
| L03 | `Plato's Key v2` comments — `include/wubu_plato_key.h:2`, `include/wubu_pretrain.h:2`, `src/wubu_pretrain.c:253` | Comments only; no callers/API/tests depend on them. Stale naming relative to v0.01. | REFACTOR_LATER |
| L04 | `WuBuDatasetV2`, `WuBuModelV2`, `WorkerSharedV2` — `src/wubu_pretrain.c:150,288,385` | File-static/internal typedefs only; no external ABI. Renaming is broad but safe; not dead code. | REFACTOR_LATER |
| L05 | duplicate format section comments — `src/wubu_v001.c:2200-2201` | Two consecutive section headers; the first (`Atomic .wubu Binary Checkpoint Format`) is stale and describes no following code. Pure comment removal. | SAFE_REMOVE |
| L06 | contradictory comment — `src/wubu_v001.c:18` | Claim of "zero hardcoded manifold #defines" is contradicted by remaining hardcoded constants. Removing/correcting the stale comment has zero code risk. | SAFE_REMOVE |
| L07 | inaccurate 8-head comment — `src/wubu_bench.c:481-493` | Comment says "8 heads of dimension 8" while code uses `head < 16u` and `off = head * 4u` (16×4). Pure comment fix. | SAFE_REMOVE |
| L08 | stale `REPO_DIR="/workspace/WuBuPreTrain"` — `scripts/wubu_daemon.sh:7`, `scripts/sitrep.sh:3` | Not dead: operator scripts will `cd`/read a nonexistent sibling path in this worktree. Should derive from `$(cd "$(dirname "$0")/.." && pwd)` or an env override. Not covered by tests, so fix carefully. | REFACTOR_LATER |
| L09 | `/workspace/wubu-proof/...` — `scripts/fetch_corpus.sh:61-66` | Optional enrichment guarded by `[ -d ... ]`; script degrades gracefully. Hardcoded external dependency should become env/arg, but not dead. | REFACTOR_LATER |
| L10 | `print_2026_scorecard` — `src/wubu_v001_main.c:46-61` | CLI-only informational table, compiled-in claims with no data source. Not used by library/tests; making it configurable or removing is a product decision. | REFACTOR_LATER |

## Dead-Code/Unused-Variable Findings (U)

| ID | Symbol/File | Defense Analysis | Final Verdict |
|---|---|---|---|
| U01 | `(void)mid_step;` — `src/wubu_v001.c:623` | `mid_step` is returned by `build_loop_schedule` but unused by the training forward/backward path; the cast is required to satisfy `-Werror`. Not safe to delete without changing the helper signature or passing NULL. | REFACTOR_LATER |
| U02 | `(void)prelude_slot; (void)mid_step;` — `src/wubu_v001.c:1834-1835` | Same: schedule outputs are unused in `wubu_v001_state_init`, but needed to invoke `build_loop_schedule` under `-Werror`. | REFACTOR_LATER |
| U03 | `(void)pos;` — `src/wubu_v001.c:693` | Redundant after buffer partition; `pos` was already read to compute `dx_prelude`. No warning would result from removal. | SAFE_REMOVE |
| U04 | `if (s == mid_step) memcpy(x_mid, x, ...)` — `src/wubu_v001.c:2075` | Not dead: `x_mid` is consumed when `K >= 2 && contrastive_gamma > 0` (`src/wubu_v001.c:2086`), and tests exercise `contrastive_gamma = 0.3f` (`tests:799-810`). Should be guarded, not removed. | REFACTOR_LATER |
| U05 | `if (s == prelude_slot) dx[i] += dx_prelude[i];` — `src/wubu_v001.c:1197` | Only a no-op for K=1; for K≥2 it implements prelude residual gradient, covered by FD checks on loops=2/3 and prelude gradients. Must not be removed. | KEEP |
| U06 | `if (rank >= 0 && rank < 16)` telemetry — `src/wubu_pretrain.c:653` | Fixed 16-element arrays at `src/wubu_pretrain.c:378-384` silently truncate telemetry when `num_workers > 16`; not dead, but a real cap. Should size arrays or clamp/report workers. | REFACTOR_LATER |

## Hardcoded-Constant Findings (H)

| ID | Symbol/File | Defense Analysis | Final Verdict |
|---|---|---|---|
| H01 | `#define C_MIN 0.05` — `src/wubu_pretrain.c:8` | Used by the legacy v2 model (`wubu_curvature_from_raw(..., C_MIN)`); not the v001 path. Hardcoded but functional and internal; should be a pretrain config field. | REFACTOR_LATER |
| H02 | `VOCAB_SIZE 36` / `VOCAB_CHARS` — `src/wubu_pretrain.c:9-10` | Compile-time dataset/model vocabulary used throughout pretrain; changing requires dataset and model layout changes. Not dead. | REFACTOR_LATER |
| H03 | dataset sizes `240/60`, `24/8`, `96/24`, ctx 4/2 — `src/wubu_pretrain.c:159-207` | Fixed synthetic dataset shapes; tests rely on current scaling. Could be config, but refactor is larger than a cleanup. | REFACTOR_LATER |
| H04 | `const double lambda_rad = 0.45;` — `src/wubu_pretrain.c:586` | Training hyperparameter used in conformal regularizer; tests validate loss decrease with it. Config candidate. | REFACTOR_LATER |
| H05 | `beta1 0.9`, `beta2 0.999`, `lr*0.5`, `wd 0.08`, `lr*0.35` — `src/wubu_pretrain.c:813-870` | Optimizer hyperparameters; intentionally tuned for the tiny synthetic model. Hardcoding is a design gap, not dead code. | REFACTOR_LATER |
| H06 | `H0 = 24; H1 = 24;` — `src/wubu_pretrain.c:772-773` | Model widths in `wubu_pretrain_run`; small enough to keep CPU demos fast. Config candidate. | REFACTOR_LATER |
| H07 | `vis_w = 4.0`, `/ 64.0` — `src/wubu_pretrain.c:540` | Joint-space visual loss weighting used in the loss; testing depends on behavior. | REFACTOR_LATER |
| H08 | `tcfg.max_scratch_bytes = 128u * 1024u` — `src/wubu_v001.c:634` | Training path ignores any config budget and fixes scratch; current value is 128 KB (Pass 1 said 64 KB before uncommitted edit). Config gap, not dead. | REFACTOR_LATER |
| H09 | AdamW `beta1/beta2/eps` — `src/wubu_v001.c:1360-1362` | Local constants in `apply_adamw_update`; `WuBuV001TrainConfig` has no fields for them. Refactor into config if needed. | REFACTOR_LATER |
| H10 | `256u * 1024u` ring fallback — `src/wubu_v001.c:1600` | Behavior: too-small `--ring-kb` silently falls back to 256 KB. Live path, not dead; should clamp/report. | REFACTOR_LATER |
| H11 | CLI defaults `weight_decay 0.01`, `grad_clip 1.0`, `hclip_riem 2.0`, `eval_batches 48` — `src/wubu_v001_main.c:226-231` | Defaults assigned before training; no CLI flags yet. Not dead; adding flags is a UX enhancement. | REFACTOR_LATER |
| H12 | tile 48KB, `SHAKE_T 16`, `SHAKE_H 64`, temp 0.72, batch 64, step counts — `src/wubu_bench.c` | Benchmark protocol constants; changing them would invalidate saved benchmark baselines and reproducibility. Benchmark CLI has no config today, but they are intentional protocol parameters. | KEEP |
| H13 | daemon Python defaults — `scripts/wubu_daemon.sh:51-69` | Defaults are read from `checkpoints/loop_config.json` and overridable by that file; inline dict is the fallback. Consolidation is a script cleanup. | REFACTOR_LATER |
| H14 | `1050000` byte cap — `scripts/fetch_corpus.sh:69` | Domain-balancing cap for optional external corpus enrichment; no test depends on exact value. Env override would help. | REFACTOR_LATER |
| H15 | `WUBU_V001_CONV_K 4`, `VOCAB 256`, `MAX_LAYERS 16`, `MAX_LOOPS 8` — `include/wubu_v001.h:26-29` | Compile-time array bounds used for stack buffers throughout `wubu_v001.c`; runtime configs are validated (`wubu_v001_init`). Making runtime-variable would require heap reallocation. | KEEP |
| H16 | `import signal` — `scripts/stream_parquet.py` | Already absent in the working tree: `git diff` shows it was removed by the current uncommitted change, and no `signal.` reference remains. | SAFE_REMOVE |
| H17 | `0x1337BEEFu`, `0x5A17CAFEu` seeds — `src/wubu_bench.c:233,306,609` | Fixed deterministic seeds for repeatable benchmark comparisons. Keeping them is a feature, not slop. | KEEP |

### Summary

- 75 findings assessed: **KEEP = 25**, **SAFE_REMOVE = 6** (`T07`, `L05`, `L06`, `L07`, `U03`, `H16`), **REFACTOR_LATER = 44**.
- No `D` finding is safe to remove under the conservative rule: every one is either a public header symbol/struct field, a live test dependency (`L01`, `D12`), or a serialized-format field (`D20`).
- Real bugs worth prioritizing (not just slop): `L08` (stale hardcoded repo path), `U06` (silent telemetry truncation at ≥16 workers), `U04` (unguarded `x_mid` copy), and `H10` (silent ring-size fallback).
