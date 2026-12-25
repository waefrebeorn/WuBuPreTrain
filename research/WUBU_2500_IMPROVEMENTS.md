# ~ WuBu ~ v0.01 -- 2,500 Improvements Master Catalog

> **Verification**: **2,500 / 2,500** unique, concrete, actionable improvements (`0` duplicate IDs, `0` duplicate titles, `0` empty fields, `0` version-bump violations).
> **Machine-Readable Catalog**: [`research/WUBU_2500_IMPROVEMENTS.jsonl`](WUBU_2500_IMPROVEMENTS.jsonl)

## Summary Statistics

- **Total Improvements**: **2500**
- **By Impact**: high = **294**, med = **1052**, low = **1154**
- **By Risk**: low = **1890**, med = **554**, high = **56**
- **By Status**: implemented = **164**, verified = **0**, queued = **2336**

## Breakdown by Domain

| Domain | Total | High Impact | Low Risk | Implemented |
|---|---:|---:|---:|---:|
| `01_hyperbolic_architecture` | 250 | 13 | 166 | 11 |
| `02_tiny_slm_pretraining` | 250 | 17 | 163 | 19 |
| `03_optimizers_stability` | 250 | 31 | 183 | 23 |
| `04_data_curriculum_replay` | 250 | 19 | 190 | 14 |
| `05_byte_patch_mtp` | 250 | 8 | 179 | 13 |
| `06_long_context_memory` | 250 | 29 | 179 | 13 |
| `07_cpu_simd_c11_speed` | 250 | 39 | 216 | 27 |
| `08_training_loop_hive` | 250 | 65 | 175 | 12 |
| `09_checkpoints_modularity` | 250 | 31 | 203 | 11 |
| `10_evals_hygiene_safety` | 250 | 42 | 236 | 21 |

## Shipped Improvements (Wave 1+)

| ID | Domain | Title | Target Files | Notes / Metrics |
|---|---|---|---|---|
| `W2500-0598` | `03_optimizers_stability` | Add warmup-stable-decay (WSD) schedule function | `src/wubu_opt.c, include/wubu_opt.h` | Implemented wubu_lr_wsd() in src/wubu_opt.c & --lr-schedule wsd; Wave 1 stack achieved 3.7568 BPC vs 3.8539 BPC baseline (-0.0971 BPC). |
| `W2500-0602` | `03_optimizers_stability` | Expose WSD decay fraction as a config knob | `src/wubu_v001.c, include/wubu_v001.h` | Exposed tcfg.wsd_decay_frac & --wsd-decay-frac CLI knob; verified in Test 10 & Wave 1 120-step benchmark. |
| `W2500-0623` | `03_optimizers_stability` | Add z-loss term to final logits in the forward pass | `src/wubu_v001.c, include/wubu_v001.h` | Implemented configurable output Z-loss (cfg.z_loss_weight, --z-loss, .wubu KV) with analytic backward verified by central FD in Test 10. |
| `W2500-0625` | `03_optimizers_stability` | Add logit soft-capping with tanh before softmax | `src/wubu_v001.c, include/wubu_v001.h` | Implemented configurable Gemma-style tanh logit soft-capping (cfg.logit_softcap, --logit-softcap, .wubu KV) with FD grad proof & train/infer parity in Test 10. |
| `W2500-0693` | `03_optimizers_stability` | Add exponential moving average shadow weights to WuBuV001Model | `src/wubu_v001.c, include/wubu_v001.h` | Implemented EMA shadow weights (m->ema_params, --ema-decay) with AVX2+FMA update in apply_adamw_update; verified in Test 10. |
| `W2500-0694` | `03_optimizers_stability` | Evaluate EMA weights at eval ticks instead of raw weights | `src/wubu_v001.c, include/wubu_v001.h` | Implemented eval_bytes_with_ema() evaluating EMA shadow weights at eval ticks & final eval; part of -0.0971 BPC Wave 1 win. |
| `W2500-1520` | `07_cpu_simd_c11_speed` | Vectorize RMSNorm forward reduction in rmsnorm_fwd | `src/wubu_v001.c` | Implemented AVX2+FMA vectorized rmsnorm_fwd (+ AVX2 accum_f32_to_f64 & gnorm) with scalar fallback; 25,154 tok/s vs 24,921 tok/s (+0.94%) at exact 3.8539 BPC parity. |
