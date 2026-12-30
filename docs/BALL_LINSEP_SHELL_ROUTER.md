# Poincaré-ball linear separability: synthetic shells, real embeddings, optional shell router

Status: `CONFIRMED_WEAKNESS` for the real-embedding router — the fixed nonlinear
Poincaré feature map + packed linear table is exact on synthetic nested shells
but loses to the live LM head (and even to a raw nearest-centroid baseline) on
real checkpoint embeddings, so it stays **off by default**
(`--linsep-shell-router`).

Modules: `src/wubu_ball_linsep.c` (fixed curvature-aware second-derivative
feature map, DCT-II projection, packed class hyperplanes, base64-seeded int16
table) and `src/wubu_sphere_layers.c` (nested shells as layers, equivariant
Poincaré-ball particle swarm, one-step delayed async per-layer merge).
Research basis (via `keenable`): hyperbolic large-margin separability
([arXiv:2004.05465](https://arxiv.org/abs/2004.05465), Weber et al.) and
hyperbolic neural-network geometry (Ganea et al., arXiv:1805.09112).

## Measured before wiring (same tree)

Synthetic nested shells (`tests/test_ball_linsep.c`, 4 concentric shells in
`B_1^32`, 80 train / 40 test per class):

| Metric | Value |
|---|---:|
| ball-linsep overall test accuracy | 1.000000 |
| raw Euclidean nearest-centroid accuracy | 0.275000 |
| packed seed | 700 bytes |
| max_bn2 | 0.680000 |

Sphere-stack merge on the 8-shell nesting chain (same test):

| Metric | Value |
|---|---:|
| async Error-Feedback merge loss | 0.27878400 |
| sync merge loss | 0.26080981 |
| async − sync delta | +0.01797419 (async is worse) |
| one-step delayed (no EF) loss | 0.31472100 |

The live `wubu_fast` training path already exposes the optional merge behind
`--sphere-layers` / `--sphere-layers-sync` (off by default; the earlier
model-level async one-step gate measured `+0.1007 BPC` worse, commit `23dd4be`,
and the EF merge measured `0.0000` BPC delta). It is not enabled.

## Real checkpoint embeddings

Checkpoint: `/workspace/wubu-live/checkpoints/wubu.best.wubu` (read-only,
4 layers, `d_model=128`, byte256, 1,201,224 params). Hidden states come from
`WuBuState.last_hidden`; labels are the 4 byte classes (letters / digits /
punctuation / whitespace-other). Embeddings are mapped with the model's own
layer-0 curvature (`c = 0.080054`) via `wubu_exp_map_zero_bounded`.
8,192 consecutive tokens from `docs/TRAINING_DIVERSIFICATION_DESIGN.md`
(5,461 train / 2,731 test, same tokens and seed for both paths):

| Path | Class accuracy | Latency (ns/tok) | Energy (µJ/tok, 10 W est.) | Table bytes |
|---|---:|---:|---:|---:|
| live LM head (current path) | 0.729037 | 857,743 | 7,408.9 | 131,072 (lm head floats) |
| raw hidden nearest-centroid | 0.551813 | — | — | 1,024 (4×128 doubles) |
| ball-linsep (`K=64`, 4 classes) | 0.430245 | 20,979 | 99.3 | 2,080 |
| ball-linsep via packed seed | 0.433541 | — | — | 700 (seed) |
| ball-linsep (`K=64`, 4 classes, live `--eval` probe, 4096 tok) | 0.210102 | 3,587 | — | 2,080 |

The scorer's resident footprint for `d=128, K=64` is 76,928 bytes (the fixed
DCT basis + 8 landmarks dominate; the class table itself is 2,080 bytes). It is
~35× cheaper per token than a full model step but far less accurate: not a
Pareto win at matched tokens, params and seed.

**Seed-expanded table capacity.** At `K=64` features and the 1,024-byte
`WUBU_BALL_LINSEP_MAX_SEED` cap, a packed scored table can address at most
**5 classes**; 256 exact-byte classes need **44,380 base64 chars** (33,284 raw
bytes), so the seed path cannot represent real 256-class supervision. That case
must use an in-memory **static table** (133,120 bytes in `double`, 66,560 bytes
in `float`), which is what the fitted `WuBuBallLinsep` weights already are.

## Live wiring

- `--linsep-shell-router` (eval path, off by default) runs
  `wubu_cli_linsep_shell_router()` and reports current-path vs scorer accuracy,
  table/seed bytes and latency at the same tokens and seed. It never alters
  model outputs.
- `--sphere-layers` / `--sphere-layers-sync` remain optional and off by default.

## Reproduce

```bash
make -j2 test_ball_linsep && ./test_ball_linsep
./wubu_fast --eval /workspace/wubu-live/checkpoints/wubu.best.wubu \
    --val docs/TRAINING_DIVERSIFICATION_DESIGN.md --eval-stride 4 \
    --linsep-shell-router
```

## Caveats

- The live checkpoint is being trained externally and changes over time; the
  numbers above record the measured snapshot (`step >= 50,371`). Re-run the
  command to re-measure.
- Energy is a CPU-time × configurable reference power (`WUBU_ENERGY_WATTS`,
  default 10 W) estimate, not a hardware energy counter.
- Synthetic-shell separability is exact, but it does not transfer to real
  hidden states with this fixed 64-feature projection.
