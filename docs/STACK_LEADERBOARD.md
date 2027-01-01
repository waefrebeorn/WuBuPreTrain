# Stack-winners 10M leaderboard (measured, no winner adopted)

Status: seeds 42-44 matched arms are trained and measured. No stack arm is adopted:
S1 wave1 shows point Pareto improvements on every efficiency dim and lower val surface
on all paired seeds, but the three-seed paired 95% t intervals cross zero and the
sign-flip permutation check stays above p=0.05; S2 geometry and S3 geometry-init are
worse than the S0 control. S0 recipe remains the leaderboard control. All surveyed
designs are included below as candidate rows, including layout-changing and
prior-negative flags; prior negatives are recorded with citations and not rerun.

Base: `WuBuPreTrain` main branch at proposal creation; verify the tip with `git rev-parse HEAD`.
The previous `docs/STACK_LEADERBOARD.md` was absent and no stack-winners
leaderboard exists in this tree.

## 1. Verified 10M shape

Matched shape (all arms):

```
--scale base --n-layers 8 --d-model 256 --n-heads 32 --ff 640 --ctx-len 128 \
--attn-window 16 --delta-mem
```

- This is capacity rung 1 (`10M`) from
  [`USABLE_MODEL_DESIGN.md`](USABLE_MODEL_DESIGN.md) §6.1.
- `wubu_count_params()` reports **9,981,200 params** for this shape. A direct
  `wubu_fast` 1-step smoke printed the same
  `Training 9981200 params (8L, d=256, H=32 x B_c^8, ff=640, ctx=16 win=16)`
  line. For reference, the existing cluster preset without attention/delta and
  `ff=512` is `8L d=256 H=32` = `4,866,568 params`.
- `--ff` must be a multiple of 8; `--ff 640` is valid and avoids the
  layout-changing flags listed in §2.

## 2. Flag survey

### Shared base recipe (all arms)

`--ffn-act geglu --attn-window 16 --delta-mem --logit-softcap 30 --schedule wsd
--wsd-decay-frac 0.0 --opt adamw --lr 8e-4`

This is the recipe recorded in `research/scaling_sweep_config.json` and the
current live-model recipe in [`LIVE_QWEN_BASELINE.md`](LIVE_QWEN_BASELINE.md)
§7. WSD and logit soft-cap are also Wave 1 items in
`research/WUBU_2500_IMPROVEMENTS.md`.

### Stack candidates that keep the parameter count identical

- `--z-loss 1e-4` — Wave 1 stability item; not yet measured at 10M.
- `--ema-decay 0.999` — Wave 1 EMA item (part of the recorded Wave 1
  `-0.0971 BPC` tiny-benchmark win in `research/WUBU_2500_IMPROVEMENTS.md`).
- `--tangent-beta 4.0 --curv-init-frac 0.55` — calibrated hyperbolic geometry;
  the measured tiny-scale Poincare fix in [`POINCARE_ABLATION.md`](POINCARE_ABLATION.md).
  That evidence was step/token-matched only, not a wall-clock win, so it is a
  candidate, not a settled 10M winner.
- `--zero-init-res` / `--res-init-scale` — zero/depth-scaled residual
  initialization; unit-tested in `tests/test_wubu_pretrain.c`, no matched-token
  quality A/B at 10M.

### Layout-changing flags (included as parameter-shifted rows outside the exact matrix)

- `--value-res`, `--head-gate`, `--attn-qk-norm`: at this shape they add
  `66,056` parameters (`9,981,200 -> 10,047,256`). `--ff 632` gives
  `9,998,104`, still not an exact match. These designs are included as recorded
  parameter-shifted rows with their own control group requirement; they are not
  compared against the exact-parameter S0 control.
- `--tie-embeddings`: removes `vocab*d_model = 65,536` parameters; included as a
  parameter-shifted row with its own matched control.
- `--geodesic-decode`: did not clear its matched-token win threshold
  ([`GEODESIC_SHARED_DECODING.md`](GEODESIC_SHARED_DECODING.md)).
- `--curv-moe-experts` (`docs/CURV_MOE_PILOT.md`), `--nested-balls`
  (`docs/NESTED_MULTIBALL_SSM.md`), `--hyp-rmsnorm` / `--hyp-rope`
  (`docs/MATH_HYP_GEOM.md`), `--riem-embed-adam`
  (`docs/RIEMANNIAN_READOUT_ADAM.md`), `--shell-scale`
  (`docs/SHELL_CURVATURE_LADDER.md`): measured negative or neutral; included in
  this leaderboard as recorded non-winner rows and not rerun. `--async-step` is
  negative per `docs/NOW.md` and included the same way.

## 3. Proposed matched same-seed arms

All arms use the §1 shape and shared recipe, the same corpus, the same
2,000,896-token budget per seed (`977 steps * batch 16 * ctx 128`), and seeds
`42`, `43`, `44`. No layout-changing flag is used, so every arm is exactly
`9,981,200` parameters.

| Arm | Extra flags | Purpose |
|---|---|---|
| `S0_recipe` | none | matched control: current live recipe |
| `S1_wave1` | `--z-loss 1e-4 --ema-decay 0.999` | add remaining Wave 1 stack items |
| `S2_wave1_geom` | `S1 + --tangent-beta 4.0 --curv-init-frac 0.55` | add calibrated Poincare geometry |
| `S3_wave1_geom_init` | `S2 + --zero-init-res` | add zero-init residual projection |

`--fastpath` is a speed path, not a quality flag. If a throughput arm is wanted,
run it separately and require `--fastpath-parity` before reporting it; do not
mix it into the accuracy arms.

## 4. Pinned measurement commands

These are the commands for the coordinator's heavy runs. Paths are the standard
repo dataset paths; substitute the coordinator's pinned copies if they differ.
`--fastpath` is deliberately not set.

```bash
BIN=./wubu_fast
OUT=checkpoints/stack_leaderboard
mkdir -p "$OUT"
COMMON=(
  --scale base --n-layers 8 --d-model 256 --n-heads 32 --ff 640
  --ctx-len 128 --ffn-act geglu --attn-window 16 --delta-mem
  --logit-softcap 30 --schedule wsd --wsd-decay-frac 0.0
  --opt adamw --lr 8e-4 --steps 977 --batch 16 --workers 4
)

run_arm() {
  local arm="$1"; shift
  for seed in 42 43 44; do
    "$BIN" --train data/wubu_train.txt --val data/wubu_val.txt \
      "${COMMON[@]}" "$@" --seed "$seed" \
      --save "$OUT/${arm}.s${seed}.wubu"
  done
}

run_arm S0_recipe
run_arm S1_wave1 --z-loss 1e-4 --ema-decay 0.999
run_arm S2_wave1_geom --z-loss 1e-4 --ema-decay 0.999 \
  --tangent-beta 4.0 --curv-init-frac 0.55
run_arm S3_wave1_geom_init --z-loss 1e-4 --ema-decay 0.999 \
  --tangent-beta 4.0 --curv-init-frac 0.55 --zero-init-res
```

Per checkpoint: per-domain BPC, efficiency records, and the unified live
leaderboard scorecard.

```bash
for seed in 42 43 44; do
  for arm in S0_recipe S1_wave1 S2_wave1_geom S3_wave1_geom_init; do
    ckpt="$OUT/${arm}.s${seed}.wubu"
    "$BIN" --eval "$ckpt" --val data/wubu_val.txt \
      --val-domains wubu:data/wubu_val.txt,fineweb:data/val_fineweb_edu.txt,code:data/val_code.txt,literature:data/val_literature.txt,plato:data/val_plato.txt,shakespeare:data/val_shakespeare.txt
    python3 scripts/wubu_efficiency_pareto.py measure \
      --checkpoint "$ckpt" --bin "$BIN" --val data/wubu_val.txt \
      --seed "$seed" --tokens 64 --prefill-tokens 64 --warmups 10 --trials 50 \
      --params-budget 9981200 --out "$OUT/${arm}.s${seed}.pareto.json"
    python3 scripts/wubu_leaderboard_eval.py \
      --bin "$BIN" --checkpoint "$ckpt" \
      --targets research/leaderboard_targets.json --seed 20261226 \
      --out-json "$OUT/${arm}.s${seed}.scorecard.json" \
      --out-md "$OUT/${arm}.s${seed}.scorecard.md"
  done
done
```

Per-seed Pareto comparison against `S0_recipe`:

```bash
for seed in 42 43 44; do
  for arm in S1_wave1 S2_wave1_geom S3_wave1_geom_init; do
    python3 scripts/wubu_efficiency_pareto.py compare \
      "$OUT/S0_recipe.s${seed}.pareto.json" \
      "$OUT/${arm}.s${seed}.pareto.json" \
      --baseline 0 --out "$OUT/${arm}.s${seed}.compare.json"
  done
done
```

## 5. Decision rule

- Report each arm as `mean ± sd` over the three paired seeds plus the paired
  per-seed deltas and their 95% CI. With three seeds, use the t interval
  (`df=2`) and a sign-flip permutation p-value as a conservative check; do not
  turn a single-seed or p>0.05 result into a win.
- Require the efficiency-law surface (`params`, resident bytes, disk bytes,
  energy/token, latency/token, per-domain BPC) via
  `scripts/wubu_efficiency_pareto.py`. Accuracy-only changes are not wins
  ([`EFFICIENCY_LAW.md`](EFFICIENCY_LAW.md)).
- This matches the multi-seed reporting and paired-seed comparison practice in
  the literature: [JMLR NAS best practices](https://jmlr.org/papers/volume21/20-056/20-056.pdf)
  recommend multiple seeds with mean and spread, [Colas et al.](https://inria.hal.science/hal-01890154/file/1806.08295.pdf)
  show that three seeds limit power, and [paired-seed evaluation](https://arxiv.org/html/2512.24145v1)
  and the [paired bootstrap protocol](https://arxiv.org/html/2511.19794) motivate
  within-seed differences and conservative small-n intervals.

## 6. Evidence run (measured)

- Matched shape C11 scan: `9,981,200 params`; `wubu_fast` training printed the same.
- Seeds 42/43/44 trained for S0 S1 S2 S3 at 977 steps batch16 ctx128 = 2,000,896 tokens per seed; all twelve checkpoints saved atomically.
- Pinned Pareto measurements recorded per checkpoint; paired compares against S0 per seed are in `checkpoints/stack_leaderboard/*.compare.json`.
- S1 point Pareto deltas: val surface mean −0.0109, energy/token −0.000188, latency/token −0.00584 ms, resident −24576 bytes, throughput +0.229 tok/s; paired 95% t intervals cross zero and sign-flip p>0.05, so no win.
- S2 and S3 paired val surface and efficiency deltas are worse or within noise versus control; no win.
- No stack arm is adopted; no multimodal pretrain claim is made.
