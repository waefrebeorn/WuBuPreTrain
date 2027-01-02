# Power-tower iterated-log radial positional encoding

Status: implemented (C11 + CUDA, backward, config/CLI, checkpoint
serialization) and wired into the live trainer; **default ON** as the
iterated-log feature per the 2026-12-31 all-designs-on order
([`docs/ALL_DESIGNS_ON.md`](ALL_DESIGNS_ON.md)). Matched-token GPU A/B against
the learned-embedding control is **UNMEASURED** in this lane (no GPU) and is
queued under `## needs-gpu` in [`docs/NOW.md`](NOW.md). Math gap map item 54
of [`docs/MATH_GAP_MAP.md`](MATH_GAP_MAP.md), theory card
`research/math_cards_theory.json` (task `swarm-l395`).

This is an **allegory-derived feature hypothesis** read off
`WuBuMath/docs/theory/power_tower_geometry.md`: it treats the iterated-log
nested radial coordinate as a positional feature. It is **not** an integrality
claim, **not** a proof, and no theorem from `PowerTower.lean` is cited.

## Feature definition

For token position `p` in `[0, ctx_len)` and level `k = 1..K`:

```
rho_0(p) = p / ctx_len
rho_k(p) = log(1 + rho_{k-1}(p))          (K-fold iterated log1p)
```

so `rho_1(p) = log(1 + p / ctx_len)` and every deeper level is the same map
applied again (`log1p` of `rho_{k-1}`, no extra `max`/`eps` clamp is needed since
`1 + p/ctx_len >= 1` for `p >= 0`). Positions at or beyond `ctx_len` (streaming
path) clamp to `ctx_len - 1`, matching the learned control's positional-table
row clamp, so every level stays in `[0, log 2]` for all streaming steps.
Every level is non-decreasing in `p`, finite and smooth
(`d rho_k / d p > 0`), i.e. the encoding is bounded and differentiable.
`K = cfg.radial_tower_levels` is configurable (`1..8`, default `4`).

The `K` scalars per position are concatenated into the positional input of the
nested stack through a learned `K -> D` projection:

```
x_t[j] += sum_k proj[j*K + k] * s_k(t)
```

| `radial_tower` | arm | signal `s_k(t)` | extra params (vs off) |
|---|---|---|---|
| 0 | disabled | none | 0 |
| 1 | iterated-log feature | `rho_k(t)` (parameter-free) | `D * K` (projection) |
| 2 | learned-embedding control | `pos_table[t*K + k]` learned | `D * K` projection + `ctx_len * K` table |

The control is the same architecture with an ordinary learned positional
embedding of the same dimension `K` in place of the deterministic feature, so
the two arms share the projection and differ only in whether the per-position
signal is computed (free) or learned (`ctx_len * K` extra parameters, e.g.
`256 * 4 = 1024` floats at the tiny scale). They are therefore
*same-architecture* but **not parameter-matched**; the parameter-matched
baseline is arm 0 (`radial_tower = 0`). Parameter counts, resident bytes and
latency are reported per arm in the A/B; the pre-registered Pareto check
compares arm 1 against the arm-0 baseline (no Pareto loss in params, resident
bytes, disk, energy/token, latency/token) and requires arm 1 to match or beat
arm 2 BPC.

## Wiring

- Module: `include/wubu_radial_tower.h`, `src/wubu_radial_tower.c`
  (`wubu_radial_tower_features`, `wubu_radial_tower_add_fwd/_bwd`,
  `wubu_radial_tower_param_count`).
- Config: `WuBuConfig.radial_tower`, `WuBuConfig.radial_tower_levels`
  (`include/wubu_model.h`); default `1` / `4` in `wubu_preset()`;
  fingerprint covers both when enabled.
- CLI: `--radial-tower 0|1|2` and `--radial-tower-levels K`
  (`src/wubu_main.c`, applied on the main train/eval config and the GPU-step
  config; `--radial-tower 0` disables the encoding).
- CPU live path: token input of `seq_forward_backward_impl` (feature add at
  each position, gradient accumulation into `off_radial_proj` and, for the
  control, `off_radial_pos`); streaming/inference path `wubu_step_token`
  (position = `st->pos`, clamped to `ctx_len - 1`) and
  `wubu_cuda_trainer_forward` counterpart (same clamp in the CUDA kernels).
- Checkpoint: legacy checkpoints without the `radial_tower` KV load with the
  feature OFF (no random radial params); new saves always write the KV.
- CUDA: `wubu_t_radial_add_kernel`, `wubu_t_radial_proj_bwd_kernel`,
  `wubu_t_radial_pos_bwd_kernel` in `src/wubu_gpu_kernels.cu`, launched around
  the token-embedding kernel in the live GPU trainer; degrees/offsets are set
  in `wubu_gpu_trainer_create`.
- Checkpoint: tensor names `radial_proj` (`D*K`) and `radial_pos`
  (`ctx_len*K`, control only) are serialized in `collect_model_tensors`, with
  KV keys `radial_tower`, `radial_tower_levels`; width-growth copies the block
  (`wubu_grow_width`).
- Regression gate **FN** (`scripts/wubu_regression_eval.sh`,
  `tests/test_radial_tower.c`): bounds/monotonicity, finite-difference
  backward for both arms, live-path gradient, zero-projection identity
  (feature arm with a zero projection reproduces the feature-off loss) and
  checkpoint roundtrip.

## Matched-token A/B (needs-gpu, UNMEASURED)

Protocol (pre-registered, unchanged): RTX 5050 / any CUDA device, seeds
42/43/44, `>= 2,000,000` tokens per seed (`--batch 32 --ctx-len 128 --steps 500`
= 2,048,000 tokens/seed), held-out per-domain BPC on `data/wubu_val.txt` and the
fixed FineWeb slice, plus params, resident bytes, disk footprint, energy/token
and latency/token through `scripts/wubu_efficiency_pareto.py`.

Arms differ ONLY in `--radial-tower 0` (off / parameter baseline),
`1` (feature) and `2` (learned positional-embedding control), everything else
at the all-on default.

Win threshold (unchanged):

- arm 1 vs arm 2 mean paired BPC delta `<= -0.004` BPC,
- 95% paired-CI upper bound `< 0`,
- no domain worse than `+0.008` BPC (arm 1 vs arm 2),
- no Pareto loss for arm 1 vs the arm 0 baseline (params, resident bytes,
  disk, energy/token, latency/token).

Exact command and commit are under `## needs-gpu` in [`docs/NOW.md`](NOW.md).
Until that run lands the accuracy/efficiency delta is **UNMEASURED** and no
quality claim is made. BPC is reported evidence, not a keep/drop gate: the
iterated-log feature stays enabled by default per the 2026-12-31 order.

## Verification (this lane, no GPU)

- `make -j2 wubu-fast` builds cleanly with the all-on defaults.
- `./scripts/check_all_headers.sh` passes (131 headers, 133 regression gates).
- `make -j2 test_radial_tower && ./test_radial_tower` -> `pass=2380 fail=0`
  (radial fd mode=1 worst_rel=2.799e-05, mode=2 worst_rel=5.950e-05, live fd
  analytic=5.694176e-03 fd=5.701915e-03).
- CPU smoke: `./wubu_fast --train <text> --steps 2 --scale tiny
  --radial-tower 0|1|2 --seed 42 --save /tmp/rt.wubu` completes with finite
  loss and saves a loadable checkpoint for all three modes.
