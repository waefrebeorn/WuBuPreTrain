# Poincaré-ball linear separability: synthetic shells, real embeddings, optional shell router

Status: `CONFIRMED_WEAKNESS` for the real-embedding router — the fixed nonlinear
Poincaré feature map + packed linear table is exact on synthetic nested shells
but loses to the live LM head (and to a majority-class / raw nearest-centroid
baseline) on real hidden states. `WuBuConfig.shell_router` is ON (`1`) by default
per the 2026-12-31 all-on owner order ([ALL_DESIGNS_ON.md](ALL_DESIGNS_ON.md));
the result below is kept as reported evidence, not as a keep/drop gate.

Modules: `src/wubu_ball_linsep.c` (fixed curvature-aware second-derivative
feature map, DCT-II projection, packed class hyperplanes, base64-seeded int16
table) and `src/wubu_sphere_layers.c` (nested shells as layers, equivariant
Poincaré-ball particle swarm, one-step delayed async per-layer merge).
Research basis (verified via `keenable`): hyperbolic large-margin separability
([arXiv:2004.05465](https://arxiv.org/abs/2004.05465), Weber et al.),
hyperbolic neural-network geometry (Ganea et al.,
[arXiv:1805.09112](https://arxiv.org/abs/1805.09112)), and scalable
tangent-space Poincaré linear classification
([arXiv:2109.03781](https://arxiv.org/abs/2109.03781), Chien et al.).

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

The live `wubu_fast` training path exposes the optional merge behind
`--sphere-layers` / `--sphere-layers-sync` (off by default; the earlier
model-level async one-step gate measured `+0.1007 BPC` worse, commit `23dd4be`,
and the EF merge measured `0.0000` BPC delta). It is not enabled: the async
merge is a loss, not a Pareto win.

## Hermetic unit gate (always runs, no external files)

`make test_ball_linsep` exercises the full embedding path on an in-test
deterministic corpus and a tiny seeded `WuBuModel`, so `make test` / `make san`
/ Gate N / Gate DE never pass with zero embedding coverage:

| Metric | Value |
|---|---:|
| tokens (train / test) | 1536 (1024 / 512) |
| tiny-model LM-head class acc | 0.236328 |
| ball-linsep class acc | 0.294922 |
| majority-class acc | 0.728516 |
| distinct router classes | 4 |
| router full latency (exp-map + classify) | 5,007.9 ns/tok |
| router classify-only latency | 4,436.2 ns/tok |
| packed seed | 700 bytes |
| seed vs full-table accuracy delta | 0.013672 |

Guards (fail-closed): distinct predicted classes ≥ 2 (a constant-class
collapse fails), accuracy ≥ 0.20 (chance floor), full latency ≥ classify-only
(the exp-map is inside the timed region), seed round-trip within 2pp, and
`c * max_bn2 <= 1`. **No check asserts that the scorer loses to the LM head**
— the earlier `bl_correct <= correct_cls` snapshot assertion was removed
because it both baked in one measurement and let a 0%-accurate collapse pass.

## Real checkpoint embeddings (pinned benchmark, opt-in)

Checkpoint: `/workspace/wubu-live/checkpoints/wubu.best.wubu` (read-only;
4 layers, `d_model=128`, byte256, 1,201,224 params). Hidden states come from
`WuBuState.last_hidden`; labels are the 4 byte classes (letters / digits /
punctuation / whitespace-other). Embeddings are mapped with the model's own
layer-0 curvature (`c = 0.079996`) via `wubu_exp_map_zero_bounded`.

Because this checkpoint is retrained externally, it is **not** part of the
hermetic gate: run it explicitly with
`WUBU_LINSEP_CKPT=/workspace/wubu-live/checkpoints/wubu.best.wubu ./test_ball_linsep`
or the `--linsep-shell-router` probe. Snapshot step 50413, 8,192 consecutive
tokens from `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (5,461 train / 2,731
test, same tokens and seed for both paths):

| Path | Class accuracy | Latency (ns/tok) | Table/resident bytes |
|---|---:|---:|---:|
| live LM head (current path) | 0.719150 | 793,841 | 4,804,896 (model) |
| majority class | 0.756133 | — | — |
| raw hidden nearest-centroid | 0.554376 | — | 1,024 (4×128 doubles) |
| ball-linsep (`K=64`, 4 classes) | 0.446357 | 11,034 | 76,928 resident |
| ball-linsep via packed seed | within 0.0033 of full table | — | 700 (seed) |

The scorer's resident footprint for `d=128, K=64` is 76,928 bytes (the fixed
DCT basis + 8 landmarks dominate; the class table itself is 2,080 bytes). Its
full per-token latency is ~11.0 µs (exp-map + classify) versus ~0.794 ms for
the model step, so it is much cheaper but far less accurate: **not a Pareto
win** at matched tokens, params and seed.

### Strided `--eval` probe (same windows as `--eval-stride 4`)

`./wubu_fast --eval <ckpt> --val docs/TRAINING_DIVERSIFICATION_DESIGN.md
--eval-stride 4 --linsep-shell-router` walks the same stride-4 window schedule
as `wubu_eval_bytes_ex` (32 windows, 4,096 tokens, 2,688 train / 1,408 test,
seed-shuffled split), times the router through `wubu_ball_linsep_route`
(exp-map + classify), and reports a Pareto verdict only when accuracy improves
**and** latency and table bytes do not get worse:

| Metric | Value |
|---|---:|
| current-path class acc | 0.906960 |
| router class acc | 0.605114 |
| majority class acc | 0.789773 |
| router full latency | 6,915.4 ns/tok |
| router classify-only latency | 3,611.0 ns/tok |
| model latency | 1,285,360 ns/tok (loaded host) |
| Pareto win | 0 |

Enabling the live router (`--shell-router --shell-router-bias 1.0`) changes the
matched-window `wubu_step_token` BPC from `2.360531` to `2.387997`
(+0.0275 worse), so the default remains off. Per byte class the shift is
letters `2.496431 → 2.529981`, digits `4.868321 → 5.146465`, punctuation
`6.669034 → 6.715755`, whitespace/other `0.633869 → 0.597498` (one small gain
does not offset the pooled/other-class regressions).

**Seed-expanded table capacity** (measured by calling
`wubu_ball_linsep_pack_seed` for increasing class counts, not by re-deriving
the base64 formula): at `K=64` and the 1,024-byte `WUBU_BALL_LINSEP_MAX_SEED`
cap, classes 1–5 pack and unpack; 6 is rejected. A 4-class seed is exactly
700 chars plus NUL, and a 700-byte buffer (one short) is rejected. 256
exact-byte classes need 44,380 base64 chars (33,284 raw bytes), so the seed
path cannot represent real 256-class supervision; that case must use an
in-memory static table (133,120 bytes in `double`, 66,560 in `float`).

## Live wiring

- `WuBuConfig.shell_router` / `shell_router_bias` default to `1` / `1.0f` in the
  all-on preset. With `--shell-router --shell-router-bias F`, `wubu_shell_router_fit()` fits the
  4-class table on the checkpoint's hidden states, `wubu_state_install_shell_router()`
  installs it into `WuBuState`, and `wubu_step_token()` adds `F` to the logits
  of the predicted byte class (normal and patch paths) before softcap.
- `--linsep-shell-router` (off by default) runs the probe only and measures
  the live path before/after; it uses `--eval-stride`, applies the seed to the
  train/test window split, times the full router including the exp-map, and
  reports a multi-criterion Pareto verdict.
- `--sphere-layers` / `--sphere-layers-sync` remain optional and off by
  default; the async per-layer merge is not a win and is not enabled.
- **Gate DE** (`scripts/wubu_regression_eval.sh`, manifest in
  `scripts/check_all_headers.sh`) runs the hermetic `test_ball_linsep` and
  enforces the collapse/latency/seed guards numerically.

## Reproduce

```bash
make -j2 test_ball_linsep && ./test_ball_linsep
WUBU_LINSEP_CKPT=/workspace/wubu-live/checkpoints/wubu.best.wubu ./test_ball_linsep
./wubu_fast --eval /workspace/wubu-live/checkpoints/wubu.best.wubu \
    --val docs/TRAINING_DIVERSIFICATION_DESIGN.md --eval-stride 4 \
    --linsep-shell-router
./wubu_fast --eval /workspace/wubu-live/checkpoints/wubu.best.wubu \
    --val docs/TRAINING_DIVERSIFICATION_DESIGN.md --eval-stride 4 \
    --shell-router --shell-router-bias 1.0
```

## Caveats

- The live checkpoint is being trained externally and changes over time; the
  numbers above record the measured snapshot (`step 50413`; it changed from
  50371 during this lane). That mutation is why the benchmark is opt-in and
  the mandatory gate uses a hermetic fixture.
- Energy is a CPU-time × configurable reference power (`WUBU_ENERGY_WATTS`,
  default 10 W) estimate, not a hardware energy counter.
- Synthetic-shell separability is exact, but it does not transfer to real
  hidden states with this fixed 64-feature projection; the weakness is
  confirmed and the Hermes/bench probe stays opt-in, while the config flag is
  ON by default per the all-on owner order.
