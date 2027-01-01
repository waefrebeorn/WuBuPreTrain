# Full-vector Riemannian AdamW for vocabulary embeddings and the retained ball readout

Status: implemented on the CPU and CUDA trainer paths, **enabled by default**
under the owner's ALL DESIGNS ON order (`docs/ALL_DESIGNS_ON.md`), and
**not adopted** on the matched CPU pilot (no GPU was available on this host, so
the required GPU A/B is queued in `docs/NOW.md` under `## needs-gpu`).

## What changed

- `WuBuConfig.riem_embed_adam` (preset default `1`, ALL DESIGNS ON) with CLI
  `--riem-embed-adam` / `--no-riem-embed-adam` (the latter for matched A/B controls).
- `wubu_riem_adamw_rows_step()` in `src/wubu_riemann_opt.c` treats every
  vocabulary row of `tok_emb` and the retained untied `lm_w` readout as a
  point in `B_c^d` with `c = c_min_base`:
  - Euclidean gradients are mapped into `T_x B_c^d` via the conformal factor
    (`g_R = g / lambda_x^2`) and tangent-clipped;
  - first and second moments are updated in the tangent space and parallel
    transposed to the retracted point (`P_{x -> x_new}`);
  - the parameter moves with the exact exponential-map retraction, then is
    projected strictly inside the ball;
  - decoupled geodesic weight decay toward the origin is applied to the
    readout (embeddings keep the existing no-decay policy).
- `src/wubu_gpu_kernels.cu` implements the same row update on device
  (`wubu_t_riem_adamw_rows_kernel`) so the CUDA trainer path matches.
- The flag is serialized in the `.wubu` checkpoint (`riem_embed_adam` KV) and
  the row-wise moments live in the existing `opt_m` / `opt_v` tables, so save
  and reload round-trip the optimizer state bit-exactly.
- The default path is unchanged when the flag is off (no extra buffers, no
  kernel launches).

## Review fixes

- `bigram_emb` coverage: the 1024 x D hashed bigram table sits between
  `off_emb` and `off_layers`; the Riemannian branch now steps it row-wise with
  the same `B_c^d` rule instead of silently freezing it. (The CUDA trainer
  still rejects `bigram_emb` outright, as before.)
- Error propagation: `wubu_model_adamw_update_conformal` now returns `int`
  (0 = ok, negative = `wubu_riem_adamw_rows_step` failure code) instead of
  discarding the result with `(void)`. The CPU training loops abort on a
  non-zero code (`optimizer_failed` -> `-4`) and the GPU CPU-fallback returns
  `NAN`.
- Ball containment under `muon_io_clip`: **rejected as a defect** —
  `wubu_muon_io_scale` only ever shrinks a row towards the origin, and the
  Poincare ball is convex and origin-centred, so a downscale cannot leave it.
  An interaction test (`muon_io_clip = 0.02` with `bigram_emb = 1`) now checks
  every emb/bigram/readout row stays inside the ball anyway.
- Independent test oracles: the parity/decay checks in
  `tests/test_riem_embed_adam.c` now use closed-form Poincare formulas written
  in the test (conformal factor, Mobius addition, exp map, geodesic decay)
  instead of re-calling the implementation's own helpers.
- CI wiring: `riem_embed_adam` and the new
  `wubu_riem_embed_adam_gpu_parity` are in `TEST_SUITES` (`Makefile`).
- CUDA parity: `test_wubu_riem_embed_adam_gpu_parity` drives
  `wubu_gpu_model_train_step` (device kernel when CUDA is built, CPU fallback
  otherwise) against `wubu_model_adamw_update_conformal` for params, moments
  and ball containment.

## Verification

- `make -j2 wubu-fast` passes.
- `./scripts/check_all_headers.sh` passes.
- `make test_riem_embed_adam` (own test): independent closed-form geometry +
  decay oracles, parallel-transport norm invariance, ball containment under 200
  stress steps, bigram table coverage, `muon_io_clip` interaction, error-code
  propagation, enabled-by-default flag, and exact checkpoint round-trip plus
  deterministic post-reload continuation.
- `make test_wubu_riem_embed_adam_gpu_parity` (own test): CPU/device row-step
  parity (host CPU-fallback path on this no-GPU host).

## Matched CPU pilot (no GPU on host)

Protocol: `wubu_fast --scale base --steps 977 --batch 16 --workers 4
--ctx-len 128 --lr 5.0e-3` = 2,000,896 tokens per seed, seeds 42/43/44,
`data/wubu_train.txt`; held-out `data/wubu_val.txt`,
`data/val_shakespeare.txt`, `data/val_plato.txt`, `data/val_literature.txt`,
`data/val_code.txt` and a fixed 500-row `data/fineweb_val.txt` slice; 32,768
tokens per eval.

Paired per-domain BPC (Riemannian minus baseline; negative is better):

| Domain | base mean | riem mean | mean delta | seed deltas (42/43/44) | 95% CI |
|---|---:|---:|---:|---|---|
| wubu_val | 2.5578 | 2.5714 | +0.0136 | -0.0013, +0.0370, +0.0051 | [-0.0374, +0.0646] |
| shakespeare | 2.8631 | 2.8583 | -0.0048 | -0.0061, +0.0041, -0.0124 | [-0.0255, +0.0159] |
| plato | 2.4302 | 2.4325 | +0.0024 | +0.0025, +0.0050, -0.0004 | [-0.0043, +0.0091] |
| literature | 2.6041 | 2.6074 | +0.0033 | -0.0072, +0.0001, +0.0170 | [-0.0275, +0.0341] |
| code | 2.5674 | 2.5790 | +0.0116 | +0.0014, +0.0388, -0.0054 | [-0.0475, +0.0707] |
| fineweb | 3.1467 | 3.1505 | +0.0038 | +0.0092, +0.0154, -0.0133 | [-0.0338, +0.0413] |

Win threshold (mean paired <= -0.010, CI upper < 0, no domain worse than
+0.010): **FAILED**. max_bn2 stayed below 0.95 in all runs (<= 0.7559).

Efficiency ledger from `scripts/wubu_efficiency_pareto.py measure`:

| seed | arm | params | disk bytes | resident bytes | energy/token | latency/token ms | val BPC |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | base | 659844 | 14691340 | 23171072 | 0.006331 | 0.4356 | 2.5813 |
| 42 | riem | 659844 | 14691340 | 23150592 | 0.006347 | 0.4828 | 2.5800 |
| 43 | base | 659844 | 14691340 | 23375872 | 0.006339 | 0.4538 | 2.5368 |
| 43 | riem | 659844 | 14691340 | 23232512 | 0.006321 | 0.4220 | 2.5738 |
| 44 | base | 659844 | 14691340 | 23293952 | 0.006417 | 0.4432 | 2.5554 |
| 44 | riem | 659844 | 14691340 | 23142400 | 0.006454 | 0.6293 | 2.5605 |

`compare` gives a technical Pareto win only on seed 42 (delta -0.0013) and
"efficiency-only" on seeds 43/44; the 3-seed accuracy criterion dominates and
fails, so the flag stays **off**. A qualified GPU A/B (2M tokens/seed, seeds
42/43/44, same held-out sets) still needs to be run on the RTX 5050 cluster.

## Caveats

- The pilot ran on CPU because this host has no CUDA device; the CUDA parity
  gate is a host CPU-fallback check here and must be re-run on the RTX 5050.
- `tok_emb`, the 1024 x D `bigram_emb` table and the untied `lm_w` readout rows
  are affected; factorized (`lm_rank > 0`) readouts and tied-embedding head
  paths stay Euclidean.
- The matched GPU A/B has not been run on this host (no GPU); the exact Hermes
  command is listed under `## needs-gpu` in `docs/NOW.md`. The flag stays
  enabled by default per the ALL DESIGNS ON owner order, not because of an A/B
  win.
