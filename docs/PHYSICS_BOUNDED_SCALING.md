# Bidirectional Physics-Bounded Atomic Scaling

`WuBu` can now grow as big **or** shrink as small as needed live, without
destroying learned ability. The implementation lives in
`include/wubu_physics_scale.h` and `src/wubu_physics_scale.c`, is driven by the
`wubu_fast` CLI, and is covered by `tests/test_physics_scale.c`.

## Theory and telemetry

The controller sits on the rank-nullity capacity phase boundary

```
P_eff(N) = d_int * M_anc
```

where `d_int` is the live interior effective dimension and `M_anc` is the
number of nested ancestor shells (physical shells times active loop depth).
`wubu_physics_telemetry()` measures, at every check tick:

| Signal | Meaning |
| --- | --- |
| `effective_rank` | spectral participation ratio `(tr C)^2 / tr(C^2)` of the live hidden-state covariance `C` |
| `effective_rank_fraction` | `effective_rank / d_model` |
| `null_space_ratio` | `1 - effective_rank_fraction` |
| `fisher_rao_trace` | empirical Fisher trace `mean_i g_i^2` from a live gradient probe |
| `max_bn2` | Riemannian boundary pressure `max c_h ||h||^2` |
| `curvature_velocity` | `max_k |c_k(t) - c_k(t_prev)| / dt` |
| `bpc` / `bpc_slope` | held-out BPC and `(bpc - bpc_prev) / dt` |
| `shell_redundancy` | `1 - min_shell_residual / max_shell_residual` |
| `effective_capacity` | `d_int * M_anc` |

All thresholds are fields of `WuBuScaleConfig` and are exposed on the CLI. No
manifold constant or hyperparameter is baked into the module.

## Growth morphisms (exact functional preservation, `delta f = 0`)

* **`wubu_scale_nest_ball`** inserts a new nested Poincare ball shell. The new
  shell inherits the previous input path, while all output projections
  (`w_out`, `w_down`, attention/delta output projections) are zero-initialized
  so the forward logits are bit-identical at insertion. Its input tangent rows
  are aligned with the top embedding-covariance direction (GradMax-style input
  alignment). The first update moves `w_out`/`w_down`; upstream rows unlock on
  the following step.
* **`wubu_scale_widen_ffn`** widens `d_ff`. Surviving rows are copied, new
  `w_gate`/`w_up` rows are GradMax-aligned against the dominant input tangent
  direction, and the new `w_down` columns start at zero, so the function is
  exactly preserved.
* **`wubu_scale_spin_loop`** increases looped atomic recurrence depth for high
  reasoning entropy. Loops share the physical shells, so depth grows with zero
  static parameter bloat (unless loop-attention mixing is enabled, in which
  case the loop residual weights are resized with the layout).

## Shrink / compress morphisms (capacity preserving)

* **`wubu_scale_fold_ffn`** performs Fisher-weighted spectral folding. Neurons
  are ranked by `(||gate||^2 + ||up||^2 + ||down||^2) * (1 + Fisher)`, and the
  trailing neurons are folded into the kept neuron basis with a ridge
  least-squares fit of the output map over live calibrated tangent inputs
  (captured from the real per-layer `rmsnorm(x1)` paths). The retained output
  spectral energy is measured on held-out calibration rows and must satisfy
  `--scale-energy-floor` (default `0.99`). `wubu_scale_prune_ffn_naive` is
  provided as the destructive magnitude-pruning baseline for comparison.
* **`wubu_scale_merge_ball`** fuses a redundant / near-identity shell into its
  parent. Shell curvatures are combined by Mobius gyro-composition through the
  ball radii (`R_fused = R_parent + R_child`), residual output projections are
  absorbed with a near-identity-bounded scale, and the parent curvature is
  clamped to keep `max_bn2 < 0.80`. `wubu_scale_merge_ball_best` trials every
  candidate shell and selects the lowest-BPC fusion.
* **`wubu_scale_relax_loop`** reduces loop depth when token entropy and Fisher
  pressure fall below the lower physics bound.

Every shrink goes through `wubu_scale_apply()`, which snapshots the model,
applies the morphism, re-evaluates held-out BPC, and rolls back automatically
if `bpc_after - bpc_before > --scale-max-bpc-delta`.

Optimizer state (`opt_m`, `opt_v`, `opt_muon`, EMA) is transferred through the
same layout-aware tensor mapping on surviving parameters, and self-describing
`.wubu` checkpoints reload with exact logits parity after both growth and
shrink. Newly created blocks (a nested shell, added FFN rows/columns) start
with zero moments and an EMA shadow equal to their fresh parameters. Blocks
whose parameters are rewritten by a morphism (the ridge-refit FFN `w_down`, or
the residual projections absorbed into a surviving shell on merge) drop their
stale moments and re-sync their EMA shadow to the new weights, so the next
evaluation cannot read a zeroed or mismatched shadow. This is pinned by
`tests/test_physics_scale_state.c` (33 checks): before the fix, `nest_ball`
zeroed the EMA shadow and Muon buffer (embedding EMA L1 `522.57 → 0`, Muon
`2048.64 → 0`) and EMA-evaluated BPC jumped `3.8956 → 8.0000`; after the fix
EMA-evaluated BPC is unchanged (`3.8956 → 3.8956`) across grow and shrink.

## Global-Attention Ball-LoRA

`WuBuBallLora` is a compact low-rank tangent adapter for attention layers:
`y = x + alpha / rank * B (A x)`. `A` is seeded, `B` is zero-initialized, and
the module exposes batch forward, analytic backward, an SGD step, and a
standalone binary checkpoint (`WUBULORA`). `--ball-lora-rank R` allocates the
adapter for every attention layer and saves it next to the model checkpoint
(or to `--ball-lora-save`).

## CLI

```
--physics-scale <off|auto|grow|shrink>
--scale-check-every N
--scale-min-params N
--scale-max-params N
--scale-eff-rank-high F
--scale-eff-rank-low F
--scale-bn2-thresh F
--scale-energy-floor F
--scale-max-bpc-delta F
--scale-entropy-high F      --scale-entropy-low F
--scale-ffn-step N          --scale-min-d-ff N
--scale-interior-bound F
--ball-lora-rank R          --ball-lora-alpha A      --ball-lora-save PATH
```

In `auto`/`grow`/`shrink` mode, `wubu_fast` trains in `--scale-check-every`
step chunks, computes live telemetry on the validation slice, consults
`wubu_scale_decide()`, applies the guarded morphism, and emits a parseable
line:

```
[WuBu physics-scale] step=.. mode=.. kind=.. params=A->B eff_rank=.. null=..
  fisher=.. bn2=.. cvel=.. bpc=.. slope=.. loops=.. floor=.. | <reason>
```

## Measured results (C11 test suite)

Measured by `./test_physics_scale` on the tiny preset (`2L, d=64, H=8,
d_ff=128` after 80 deterministic training steps):

* **Exact grow preservation**: `nest_ball` `107842 -> 145219` params, forward
  logits max abs diff `0.00e+00`, val BPC delta `0.00e+00`, new-shell live
  gradients `w_out=3.878e+01`, `w_down=1.062e+02`. `widen_ffn` `128 -> 144`
  (`145219 -> 154435`), logits diff `0.00e+00`, new FFN `w_down` gradient
  `2.226e+01`, new gate-row gradient `2.956e-02` after one step.
* **Capacity-preserving fold**: `128 -> 64` FFN width, `107842 -> 83266`
  params (-22.8%), output spectral energy retention `0.9954 >= 0.99`, val BPC
  `0.7660 -> 0.7677` (`+0.0017`), naive magnitude pruning at the same width
  `0.8335` (fold wins by `+0.0659` BPC).
* **Ball-shell fusion**: 4-shell `182596 -> 145219` params (-20.5%), val BPC
  `0.7858 -> 0.8315` (`+0.0458` inside the configured bound), `max_bn2 < 0.80`.
* **Grow -> train -> shrink -> reload**: `107842 -> 154435` grown, trained,
  folded (`energy 0.9980`) and merged back to 2 shells, saved and reloaded
  with logits parity `0.00e+00 < 1e-6` and identical BPC.
* **Ball-LoRA**: `256` adapter params, finite-difference gradient max error
  `1.90e-06 < 1e-5`, checkpoint round-trip parity `0.00e+00`.
* **Live telemetry**: effective rank participation ratio `3.8675`
  (fraction `0.0604`), null-space ratio `0.9396`, Fisher-Rao trace
  `4.248e-05`, boundary pressure `0.5370`, `P_eff = 7.73`.
