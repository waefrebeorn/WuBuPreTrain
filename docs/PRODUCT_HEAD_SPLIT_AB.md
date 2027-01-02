# Product head split A/B (E/H heads) — measured negative (invalidated)

> **Status 2027-01-01: the reported negative is not a valid test of the E/H
> product head split.** A review found five real defects that were fixed:
> (1) the "Euclidean" heads still used the global Poincare `sqrt_c` in the
> forward/backward `s`, `sn`, `uu_`, `coef`, `dc_exp` terms (CUDA; the CPU
> batch path already used `sqrt(c_h)` but the incremental `wubu_step_token`
> readout did not), so CPU/CUDA parity was tautological; (2) the Euclidean
> curvature `1e-9` was hardcoded (CPU + CUDA) — it is now the configurable
> `WuBuConfig.product_euc_curv` (`--product-euc-curv`, checkpoint KV);
> (3) split arms accumulated `d_c_h` for Euclidean heads into the learnable
> layer curvature gradient (CUDA; the CPU path already zeroed them);
> (4) `--product-head-split 0` could not reset a checkpoint-stored non-zero
> split on resume (the override guard tested truthiness); (5) the CUDA probe
> only ran a K=2 CPU/CUDA parity case, which could not catch shared bugs.
> Regression coverage: `test_product_head_split_euclidean_geometry` in
> `tests/test_wubu_pretrain.c`, new `feature-split-euc-curv` /
> `feature-split-mixed-euc` cases in `tests/test_wubu_cuda_probe.c`, and the
> `--product-head-split 0` / `--product-euc-curv` CLI checkpoints tests.
> The A/B must be re-run on the RTX 5050 (see the `needs-gpu` entry in
> `docs/NOW.md`); the numbers below are kept only as the historical
> (invalid) run.

Experiment card: `research/math_cards.json` id `product-head-split-ab` (G1).
This benchmarks the *existing* `--product-head-split K` path: heads
`0..K-1` flat Euclidean (`c_h = product_euc_curv`, default 1e-9), heads
`K..H-1` Poincare with the layer curvature. The CUDA trainer had rejected the flag, so the path was
made runnable on device first (per-head `c_h` in the ball forward/backward
and readout-backward kernels; `feature-product-split` parity case).

## Protocol

- Warm start (same for both arms): `peers/grokbot/wubu.wubu`
  (1,201,224 params, 4L d128 16H ff256 ctx128, attn_window 16, delta_mem 1,
  GeGLU, Muon, z_loss 1e-4, softcap 30, step 50413, tokens 103,194,624).
- Arm: `--product-head-split 8` (8 Euclidean heads + 8 Poincare heads).
  Baseline: `product_head_split = 0`. Everything else identical.
- Seeds 42 / 43 / 44; 977 steps x batch 16 x ctx 128 = **2,000,896
  matched tokens** per seed per arm (same seed -> same sampled window
  stream from `peers/hermes/wubu_train.txt`, 8,420,515 bytes).
- Device: Kaggle T4, `--gpu-backend cuda --gpu-device 0`
  (`wubu_fast` built with nvcc from the worktree).
- Held-out: `data/wubu_val.txt` (197,594 B, sha256 `a455efb1...` = HF
  `val/a455efb1f118583c75fe37cdb4cb0c308c973f0758e80b685f649dd775e26ddf.txt`)
  and the fixed FineWeb slice `val_fineweb_edu.txt` (65,809 B, sha256
  `579d497c...`). `wubu_fast --eval ckpt --val-domains wubu:...,fineweb:...`
  (16,384 tok per domain).
- Efficiency: `scripts/wubu_efficiency_pareto.py measure` for every
  arm/seed checkpoint + `compare` at matched budget
  (seed=42 tokens=64 prefill=64 decode=10 warmups=50 trials,
  tokens_seen 105,195,520).
- Harness: `scripts/wubu_product_head_split_ab.py`.

## Results (lr = 1e-4, the hive default)

| arm | overall BPC (mean 3 seeds) | wubu | fineweb | max_bn2 |
|-----|---------------------------|------|---------|---------|
| baseline (split=0) | 2.4115 | 2.3325 | 2.7262 | 0.76325 |
| split (K=8) | 7.9715 | 8.0524 | 7.8549 | 0.76318 |

Paired arm-baseline delta: **+5.5600 BPC**, 95% CI [+5.4886, +5.6314]
(per-domain: wubu +5.7199, fineweb +5.1287). Gate: mean_delta_ok=0,
ci95_upper_below_zero=0, no_domain_regress=0, max_bn2_lt_0p95=1.
Pareto: split dominated by the baseline in all 3 seeds (`NOT A WIN`).
Per-seed: baseline 2.4207 / 2.4011 / 2.4127; split 7.9715 / 7.9713 /
7.9717.

Same protocol at lr = 8e-4: baseline 2.5089 / split 7.9503, delta
+5.4414, 95% CI [+5.3565, +5.5264], wubu +5.6107, fineweb +5.0269,
max_bn2 0.76325 vs 0.76318, Pareto NOT A WIN (all seeds).

Warm-start reference with the same per-domain eval: wubu 1.9011,
fineweb 2.2702 (overall 1.8881).

## Caveats

- Both arms drift away from the warm-start score over the 2,000,896-token
  continuation (baseline wubu 1.9011 -> 2.3325), so the absolute baseline
  is not the checkpoint's best score; the paired comparison is matched.
- The split is destructive immediately: the CPU path shows the same
  collapse (CPU eval of the split seed-42 checkpoint is 8.1197 BPC), so
  this is not a CUDA parity artifact.
- The CUDA probe still fails on pre-existing live-feature attention parity
  gates; the new `feature-product-split` case itself passes
  (loss rel 5.3e-9, gnorm rel 5.8e-7, param rel 1.2e-8).
- Verdict: the reported result is **invalidated** (see the status note at
  the top). `product_head_split` stays ON in the all-designs default; the
  corrected matched-token GPU rerun is queued in `docs/NOW.md`.
- Verdict: **not adopted**. `--product-head-split` stays disabled
  (default 0); the CUDA path is wired and parity-gated behind the flag.
  (Owner order 2026-12-31 later turned every design ON by default; see
  `docs/ALL_DESIGNS_ON.md`.)

## Curvature-gradient fix (2026-12-31)

With the split on, the Euclidean heads (`c_h = 1e-9`, a fixed constant) had
their `d_c_h` still summed into the learnable layer curvature, including a
`1 / (2 c_h)` term that inflated `alpha_c` gradients to ~1e9 (finite
difference showed the true derivative was ~-0.005). Global gradient clipping
then scaled every other gradient away and training stalled (Gate AJ failed).
Commit `61c60cc` zeroes those fixed-curvature split heads' `d_c_h` before alpha
propagation. Gate AJ passes again (`agreement=1.0000`, `cont=1.0000`).
