# Poincaré Ball Attention (`src/wubu_ball_attn.c`)

Modular causal Poincaré-ball attention with a matched Euclidean path, exact
Klein–Poincaré Einstein midpoint aggregation, an atomic nested summary ball,
per-head learnable curvature, GQA KV sharing, QK-Norm, score softcap,
differential paired-head attention and a learnable output mix scale. The same
block is available as a windowed forward/backward, a span-masked forward/backward
and an O(W) incremental ring-buffer step.

## Feature-parity contract

All three forward paths must honour every per-head configuration field:

| Field | windowed | span-masked | incremental step |
|---|---|---|---|
| `euclidean_mode`, `nest_decay` | yes | (no nesting) | yes |
| `kv_groups` (GQA) | yes | yes | yes |
| `qk_norm`, `qk_scale` | yes | yes | yes |
| `score_softcap` | yes | yes | yes |
| `attn_diff`, `diff_lambda` | yes | yes | yes |
| `mix_scale` | yes | yes | yes |
| `hyp_evict` | yes (nest) | (no nesting) | yes |

## Measured weakness and fix

Before: the span-masked forward/backward silently ignored `kv_groups`,
`attn_diff`/`diff_lambda` and `mix_scale`; the incremental `step` silently
ignored `mix_scale`. On a T=6, D=16, H=4, DH=4, W=6 causal fixture the masked
path diverged from the windowed path by:

| config | masked vs windowed max abs diff (before → after) |
|---|---|
| `kv_groups=2` (GQA) | `0.0566308` → `0.0` |
| `attn_diff=1` | `0.00872245` → `0.0` |
| `mix_scale=0.7` | `0.0123889` → `0.0` |
| all features | `0.0350646` → `0.0` |

Incremental step vs windowed parity at the same fixture:

| config | step vs windowed max abs diff (before → after) |
|---|---|
| `mix_scale=0.7` | `0.0123889` → `1.86e-9` |
| all features | `0.0116175` → `3.73e-9` |

Implementation:

- `wba_masked_forward_core` / `wba_backward_core` now map query heads to shared
  KV heads through `wba_kv_head`, apply paired-head differential subtraction
  (storing `cache->y_raw` for exact BPTT), and apply/accumulate `mix_scale`.
- `wba_step_core` applies `mix_scale` and validates its finiteness so the
  recurrent path matches the sequence forward exactly.
- All previously internal entry points (`slot_compact`,
  `slot_reset_schedule`, `curvature_schedule`, `step_scheduled`,
  `forward_heads`, `forward_masked_cached`, `backward_masked`,
  `wubu_ball_attn_self_test`) are now declared in `include/wubu_ball_attn.h`.

## Regression test

`tests/test_ball_attn.c` runs the in-file self-test plus:

- masked-vs-windowed parity over the full feature matrix (`threshold 1e-6`),
- step-vs-windowed parity (`threshold 2e-4`),
- central finite-difference gradient checks across all configurable features
  for both windowed and masked paths (GQA, differential attention, QK-Norm /
  `qk_scale`, softcap, `hyp_evict`, `mix_scale`), and
- an independent Euclidean GQA oracle.

The test fails on the pre-fix tree (9 failures) and passes after the fix.

```bash
make -j2 test_ball_attn && ./test_ball_attn
# test_ball_attn: 75 passed, 0 failed
```

## Caveats

- `hyp_evict` only applies where a nested summary ball exists (windowed and
  step paths); masked attention has no eviction/nesting stack.
- Finite-difference tolerances are f32-limited (`eps=2e-4`,
  `tol=1e-3*max_grad + 5e-5`); real feature drops are O(1e-2), orders of
  magnitude above the gate.
- The module remains CPU-only; the GPU backend does not call into this path.
