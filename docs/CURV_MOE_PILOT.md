# Mixture-of-curvature experts (HELM-MiCE) pilot

Status: implemented and **ON by default** (all-designs-on order 2026-12-31:
`curv_moe_experts=2`, `topk=1`); measured, **not adopted as an accuracy win**.
Lane: `swarm-l183-math-curvature-moe`. Date: 2026-12-31; updated 2027-01-02
with `--curv-moe-hidden` (lane `swarm-l589-math-curv-moe-live-ffn`).

## What landed

- [`include/wubu_curv_moe.h`](../include/wubu_curv_moe.h) /
  [`src/wubu_curv_moe.c`](../src/wubu_curv_moe.c): self-contained C11 sparse
  experts block.
  - Each expert `e` owns a learned Poincare curvature
    `c_e = softplus(curv_raw[e]) + layer_curv_floor` (config-driven floor).
  - Router logits are geometric: `logit_e = -d_{c_e}(x, proto_e)^2 / T` where
    `x` is the token's current hidden point compacted into the layer ball and
    `proto_e` is a learned Poincare centroid in the expert's curvature space
    (isometric projection `sqrt(c_l / c_e)` on the token, `sqrt(c_e / c_l)`
    on the way back).
  - Dropless top-k (every token gets exactly `top_k` distinct experts, no
    capacity truncation), softmax gate over the selected set, Switch-style
    auxiliary load-balance loss and an optional auxiliary-loss-free selection
    bias (DeepSeek-V3 style; exercised by the unit test).
  - Experts run inside their own curvature space:
    `log0_{c_e} -> RMS-normalised SwiGLU -> exp0_{c_e}` and are combined as a
    convex combination in the layer ball.
  - `cfg.euclid = 1` is the Euclidean-MoE control with identical parameter
    shapes: dot-product router on the normalised token, identity geometry.
  - Analytic backward for expert weights, router prototypes, expert curvature
    (closed-form derivatives of the distance, log0 and exp0 maps) and both
    inputs.
- Live wiring: `WuBuConfig.curv_moe_experts/topk/euclid/temp/balance/curv_init`
  (CLI `--curv-moe-experts E --curv-moe-topk K --curv-moe-euclid
  --curv-moe-temp T --curv-moe-balance A --curv-moe-curv C`), the FFN rows of
  the existing `d_ff` matrices are partitioned into `E` experts of width
  `d_ff/E` so total parameters stay identical to the dense matrix, and the
  router prototype (`E*d_model`) plus curvature (`E`) live at the end of the
  per-layer stride. The sequence forward/backward, `wubu_step_token`,
  checkpoint save/load and AdamW all reach the block. The dense path is
  unchanged byte-for-byte when `curv_moe_experts == 0`.
- CUDA: device forward/backward kernels (`wubu_t_curv_moe_fwd_kernel`,
  `wubu_t_curv_moe_bwd_kernel`) mirror the CPU block and are wired into
  `wubu_cuda_trainer_forward/backward` behind the same config; the trainer
  rejects configurations outside `E<=32`, `top_k<=4` or with `d_ff % E != 0`.
  Verified on a Kaggle T4 (`feature-curv-moe` and `feature-curv-moe-euclid`
  CPU/CUDA parity cases, 3 steps): loss rel <= 1.4e-9, gradient-norm rel <=
  3.0e-7, parameter rel-L2 <= 9.7e-7 for both arms. The rest of the CUDA
  probe currently fails on unrelated main-branch live-checkpoint / batched /
  checkpoint-load cases, so `wubu-gpu-bench` still exits non-zero overall.
- Tests: `tests/test_curv_moe.c` (Gate FD) checks central finite-difference
  gradient parity on every parameter/input for both arms (max rel error
  4.4e-3 MiCE, 1.5e-4 Euclidean), the dropless invariants and the
  `[0.5/E, 2.0/E]` load band under the bias update.

## Matched-token A/B

Arm definitions (identical `d_model=32, n_layers=1, n_heads=2, ctx_len=64,
vocab=256`, batch 16, 2 workers, AdamW, 1-sqrt schedule, seeds 42/43/44,
2,000,896 tokens per seed/arm):

| arm | config | total params | active FFN rows/token |
|---|---|---|---|
| `mice` | `--curv-moe-experts 4 --curv-moe-topk 2 --curv-moe-balance 0.01 --curv-moe-curv 0.1 --ff 128` | 32,421 | 64 |
| `euclid_moe` | same + `--curv-moe-euclid` | 32,421 | 64 |
| `dense` | `--ff 64` | 26,145 | 64 (active-matched) |
| `dense_total` | `--ff 128` | 32,289 | 128 (total-matched) |

Per-seed held-out BPC (`--eval`, per-domain files from `data/wubu_val.txt`,
`data/val_fineweb_edu.txt`, `data/val_code.txt`, `data/val_literature.txt`,
`data/val_plato.txt`, `data/val_shakespeare.txt`):

| arm | wubu_val | fineweb | code | literature | plato | shakespeare |
|---|---|---|---|---|---|---|
| mice | 2.9190 ± 0.0114 | 3.4136 ± 0.0019 | 2.9772 ± 0.0077 | 2.8595 ± 0.0169 | 2.7688 ± 0.0225 | 3.1095 ± 0.0244 |
| euclid_moe | 2.9297 ± 0.0094 | 3.4193 ± 0.0135 | 2.9938 ± 0.0195 | 2.8658 ± 0.0222 | 2.7926 ± 0.0106 | 3.1236 ± 0.0184 |
| dense | 2.9929 ± 0.0023 | 3.4555 ± 0.0043 | 3.0710 ± 0.0133 | 2.9444 ± 0.0123 | 2.8643 ± 0.0015 | 3.1593 ± 0.0087 |
| dense_total | 2.9000 ± 0.0068 | 3.3822 ± 0.0040 | 2.9529 ± 0.0133 | 2.8494 ± 0.0030 | 2.7629 ± 0.0098 | 3.1028 ± 0.0044 |

Paired deltas (3 seeds, t 95% CI):

| comparison | mean Δ BPC | 95% CI | worst domain |
|---|---|---|---|
| mice − dense | **−0.0739** | [−0.1067, −0.0411] | −0.0419 (fineweb) |
| mice − euclid_moe | −0.0107 | [−0.0253, +0.0038] | −0.0057 |
| mice − dense_total | +0.0189 | [−0.0008, +0.0387] | +0.0314 (fineweb) |

Loads (eval probe over the val file, 16 windows): MiCE per-expert shares are
inside `[0.125, 0.50]` (uniform 0.25) for all three seeds
(`[0.2998,0.2354,0.1772,0.2876]`, `[0.2739,0.2974,0.1714,0.2573]`,
`[0.2642,0.2554,0.2173,0.2632]`), Euclidean control likewise. `max_bn2` is
0.364 (mice) and 0.302 (dense) — well under 0.95.

Efficiency ledger (`scripts/wubu_efficiency_pareto.py measure` on the seed-42
checkpoints, matched `tokens_seen=2,000,896`, decode budget 64):

| arm | params | disk (ckpt) | resident bytes | latency ms/tok | energy J/tok | val BPC |
|---|---|---|---|---|---|---|
| mice | 32,421 | 397,132 | 21,725,184 | 0.010193 | 1.4316e-4 | 2.9098 |
| euclid_moe | 32,421 | 397,132 | 21,553,152 | 0.009256 | 1.3900e-4 | 2.9272 |
| dense | 26,145 | 321,511 | 21,577,728 | 0.019488 | 2.8762e-4 | 2.9931 |
| dense_total | 32,289 | 395,239 | 21,626,880 | 0.029235 | 4.3912e-4 | 2.8999 |

Pareto verdict from `wubu_efficiency_pareto.py compare --baseline dense`:
`mice` is **NOT A WIN** ("mixed tradeoff": lower BPC/latency/energy than
dense but 0.68% higher resident bytes: 21,725,184 vs 21,577,728).
`euclid_moe` Pareto-dominates `dense`.

## Verdict

Rule (from `research/math_cards.json`): mean paired Δ ≤ −0.015 vs dense,
95% CI upper < 0, no domain worse than +0.015, load in `[0.5/E, 2.0/E]`,
`max_bn2 < 0.95`, **and a Pareto win**.

- Accuracy vs active-matched dense: PASS (−0.0739, CI upper −0.0411, worst
  domain −0.0419).
- Load band, `max_bn2`: PASS.
- Pareto: FAIL (resident bytes 0.68% higher; mixed tradeoff).
- Curvature-specific claim: FAIL — the same-shape Euclidean-MoE control is
  only 0.0107 BPC behind in the same direction and the 95% CI crosses zero,
  and the total-matched dense arm is 0.0189 BPC better than MiCE.

**Outcome: negative / not adopted.** The block stays behind
`--curv-moe-experts` (default 0), so no default-model behaviour changes.

## Caveats

- No GPU was available in this worktree (`nvidia-smi`/`nvcc` absent) and the
  device trainer rejects the config; the pilot ran on CPU (4 shared cores)
  with a 32k-parameter model. Tokens and seeds are matched at the required
  2,000,896 per arm/seed, but the scale is far below the GPU-scale design
  point.
- `d_ff` is partitioned into expert blocks (same total parameter matrix as
  dense); this is a HELM-MiCE-style router/curvature study, not a deep
  hyperbolic-transformer (HMLA/HoPE/HRMSNorm) reproduction.
- Load figures come from a 16-window eval probe (not the full val file).
- The GPU-scale matched-token A/B (seeds 42/43/44, >=2M tokens) was not run:
  this worktree has no CUDA device. Only the T4 CPU/CUDA parity probe exists
  for the CUDA path; the 3-seed 2M-token BPC numbers above are CPU numbers.

## Verification on current main (2026-12-31, after later merges)

At `8b9572d` (post-fold main): `make -j2 wubu-fast` OK, `./test_curv_moe`
PASS (grad_check euclid=0 max_rel=4.43e-3, euclid=1 max_rel=1.50e-4; load
balancing 6/6/0 -> 4/3/5), `./scripts/check_all_headers.sh` PASS (126
headers, 125 gates, sha256 6aed6124...). A 32768-token smoke run of the
harness reproduces the opt-in path end to end (mice 6.3474 val BPC vs dense
6.2738; Pareto compare returns NOT A WIN), confirming the code is still
wired after the merge wave. Fixed a bug where the pilot script's final
summary print raised `KeyError` on its nested `deltas` dict.

## Reproduce

```bash
make -j2 wubu-fast
make -j2 test_curv_moe && ./test_curv_moe
python3 scripts/wubu_curv_moe_pilot.py --tokens 2000000 --seeds 42,43,44 \
  --arms mice,euclid_moe,dense,dense_total --max-val-bytes 16384 \
  --workdir /tmp/curv_moe_run2
```

## Per-expert hidden width (`--curv-moe-hidden`) — 2027-01-02

`WuBuConfig.curv_moe_hidden` (CLI `--curv-moe-hidden F`) sets the per-expert FFN
width directly, so the live layer width is `d_ff = E * F` (the `--ff` flag is
overridden to `E * F` when both are given). Validation and `wubu_init` fail
closed unless `d_ff == curv_moe_experts * curv_moe_hidden`; `0` keeps the
existing `d_ff / E` partition. The checkpoint carries a `curv_moe_hidden` KV
key (legacy checkpoints without it load with the derived partition). The
existing `w_gate`/`w_up`/`w_down` rows, `lo_moe_proto`/`lo_moe_curv` offsets,
CPU `seq_forward_backward_impl`, `wubu_step_token` and the CUDA
`wubu_t_curv_moe_*` kernels all use the same layout, so no separate parameter
block was added. `test_all_designs_on` checks the hidden/derived layout parity,
the validation failure on mismatch and that the router prototypes receive
gradients.

## GPU matched-token A/B (queued in `docs/NOW.md` `## needs-gpu`)

The RTX 5050 matched-token A/B (Poincare MiCE vs Euclidean-MoE control vs
active/total dense, seeds 42/43/44, >=2,000,000 unique tokens, per-domain
held-out BPC on `data/wubu_val.txt` and a fixed FineWeb slice, Pareto ledger
via `scripts/wubu_efficiency_pareto.py`) is queued in `docs/NOW.md` because
this worktree has no CUDA device and the bot does not train. Win threshold for
the lane: mean paired BPC delta (arm - dense) <= -0.010, 95% paired CI upper
< 0, no domain worse than +0.010, expert load in `[0.5/E, 2.0/E]`, finite
`max_bn2 < 0.95`, matched-compute Pareto win. Note the pilot script's built-in
win flag uses the stricter -0.015 threshold; report both.

## Review fixes (2027-01-02, lane `swarm-l613-math-curv-moe-live-ffn-fix`)

- `--ff` on `--resume` used to leave `curv_moe_hidden` stale, so
  `d_ff != E*hidden` failed in `wubu_validate_config`; the override now
  re-derives `curv_moe_hidden = d_ff / E` (or clears it when the new width
  does not divide by `E`, which validation then rejects).
- `wubu_config_enable_all_designs` forced `curv_moe_experts=2`/`topk=1`, which
  broke resume of any checkpoint saved with another expert count (E=4 with
  `curv_moe_hidden` could not resume at all). The migration only fills in
  `E`/`topk` when they are off, so an explicit layout survives resume.
- `wubu_validate_config` now rejects `curv_moe_experts < 2` and
  `d_ff % E != 0` for an implied-width partition (`hidden == 0`), so resize
  and resume fail closed at validation instead of later in `wubu_init`.
- Tests: `tests/test_all_designs_on.c` pins the KV round-trip, the all-designs
  resume layout, the validation divisibility check and `wubu_init` rejection;
  `tests/test_curv_moe_resume.py` (gate FD) exercises the CLI resume and
  `--ff` override paths. Both fail on the pre-fix tree.

Design note: `--curv-moe-hidden F` is strictly redundant with `--ff E*F`
(it just overwrites `d_ff`), so the queued A/B measures the same MoE layout
(`mice`, `--curv-moe-experts 4 --curv-moe-topk 2 --ff 128`) that the pilot
table above already records as not a Pareto win (`mice − dense_total`
+0.0189 BPC, 95% CI [-0.0008, +0.0387]). Per the 2026-12-31 all-designs-on
order the block stays ON by default; the A/B is reported honestly, not used
as a keep/drop gate.
