# Geodesic / Einstein midpoint checkpoint averaging (G2)

Source: `docs/MATH_GAP_MAP.md` (`geodesic-checkpoint-midpoint` card) and
`docs/math/TESTS_INVENTORY.md` (item 10).
Status: implemented, wired, default ON for same-shape hive merges; the matched
RTX 5050 A/B is queued under `docs/NOW.md` `## needs-gpu`.

## Contract

`include/wubu_nest_merge.h`, `src/wubu_nest_merge.c`:

- `wubu_nest_geodesic_point(c, a, b, alpha, d, out)` — the constant-speed
  geodesic on the Poincare ball `B_c^d`:
  `gamma(alpha) = exp_a(alpha * log_a(b))`. `gamma(0) = a`,
  `gamma(1) = b`, and `d(a, gamma(t)) / d(a, b) == t`.
- `wubu_nest_midpoint_blend(parent, peer, n_params, group_dim, mode, c,
  alpha, max_bn2, out, report)` — blends two checkpoints row-group by
  row-group at peer weight `alpha` (`parent` gets `1 - alpha`):
  - `WUBU_NEST_BLEND_EINSTEIN` (mode 1, default): the alpha-weighted
    Einstein midpoint `wubu_riem_einstein_midpoint` (`src/wubu_riemann_opt.c`)
    over the group's ball points (HNN++ Theorem 1: this equals the geodesic
    midpoint at `alpha = 0.5` and is the same operator as the Mobius
    gyromidpoint);
  - `WUBU_NEST_BLEND_GEODESIC` (mode 2): constant-speed geodesic point;
  - `WUBU_NEST_BLEND_ARITHMETIC` (mode 0): `(1-alpha) a + alpha b`, the
    matched Euclidean control.
- `wubu_nest_midpoint_blend_multi(points, weights, n_points, ...)` — the
  N-checkpoint form used by `wubu_aether_outer` (Einstein uses all weights in
  one barycenter; geodesic folds the points with normalised cumulative
  weights).

Rows whose endpoint is not ball-resident (`c * ||x||^2 >= max_bn2`) fall back
to arithmetic and are counted in `report->fallback_groups` — never silently
blended off-manifold. The blended group is projected back on-ball
(`wubu_riem_project`) before it is written.

The full-vector Einstein form preserves orientation: it never folds row signs
through `fabs()` and never collapses to the origin (the old coordinate-wise
`nest_fuse_blocks` path is left untouched for shell-anchor fusion).

## Live wiring

- `tools/gpu_cluster/aether_outer.c`: new `--blend-mode
  arithmetic|einstein|geodesic` (default `arithmetic`, back-compatible for
  direct callers), `--blend-alpha` (default 0.5), `--blend-group-dim` (0 =
  base model `d_model`). In a blend mode the merged checkpoint is the
  midpoint of the parent and the accepted peers at weight `alpha`, routed
  through the same outer contract as the arithmetic `aether_sync` path:
  `--delta WEIGHT` and `--staleness-decay` set the pool weights, the
  midpoint is taken as a tangent step at the base, `--outer-lr` scales it,
  `--momentum` with `--velocity-in`/`--velocity-out` (binary velocity file,
  same format in both paths) applies Nesterov momentum, and
  `--consensus-blend` pulls toward the Einstein consensus of the peers. With
  `outer_lr` 1, momentum 0 and consensus 0 the result is the midpoint target
  itself. The existing safety checks (`max_update_ratio`, `max_abs_param`,
  fail-closed shape/config match, stale/poison delta rejection) still apply
  and the JSON metrics (`active_pools`, `effective_weight_sum`,
  `mean_geodesic_delta`, `momentum_norm`, `max_bn2`, comms bytes/token) are
  computed like-for-like in both paths (`mean_geodesic_delta` is the mean
  peer delta norm, not a max path excess). The JSON report also carries
  `blend_mode_name`, `blend_alpha`, `blend_groups`, `blend_geodesic_groups`,
  `blend_fallback_groups`, `blend_max_bn2`, `blend_max_path_excess`,
  `blend_max_step_ratio`.
- `tools/gpu_cluster/protocol.py` (`OuterSpec`): `blend_mode="einstein"`,
  `blend_alpha=0.5` — default ON, wired through `tools/gpu_cluster/outer.py`.
- `scripts/wubu_hive_node.py`: same-shape peer merge (`try_merge_same_shape`)
  passes `--merge-blend` (default `einstein`) and `--merge-alpha` (default 0.5)
  to the outer helper; `--merge-blend arithmetic` is the control arm.
- The merge is host-side over checkpoint floats, so the merged `.wubu`
  checkpoint is unchanged in layout and loads on the CPU and CUDA paths
  without any kernel change.

## Deterministic test

`tests/test_geodesic_path.c` (`make test_geodesic_path`, part of
`make test`): 94 checks, all pass.

- geodesic: endpoints exact at alpha 0/1, constant speed
  `d(a, gamma(t)) / d(a, b) = t`, every interior point on-ball, path length
  equals the direct distance;
- midpoint lies between the endpoints: `d(a,m) + d(m,b) = d(a,b)`, each leg
  strictly shorter than the direct path, equal legs at alpha 0.5;
- identical checkpoints are fixed points for all three modes (unit and float
  checkpoint blend, `< 1e-6` float round trip);
- equal-weight Einstein midpoint equals the geodesic midpoint (`< 1e-9`),
  differs from the Euclidean mean (`> 1e-6`) on curved pairs, preserves
  orientation and stays on-ball;
- row-group blend: every row blended, deterministic repeat, midpoint legs
  shorter than the direct path, alpha 0 = parent / alpha 1 = peer,
  out-of-ball row counted as arithmetic fallback (and arithmetic mode is not
  counted as fallback);
- N-peer fold (the shape `wubu_aether_outer` calls): three-point Einstein and
  geodesic folds equal the two-point geodesic midpoint for a duplicated peer,
  stay on-ball, and the Einstein fold is permutation invariant while the
  sequential geodesic fold is order dependent but stays on-ball;
- fail-closed: `wubu_riem_einstein_midpoint` returns a status (-1 on invalid
  input) instead of a silent 0.0, the row-group fold refuses (rc -1) rather
  than reusing the previous group's row, and a donor list beyond
  `WUBU_NEST_MAX_DONORS` fails closed.

`tests/test_aether_outer_blend.py` (unittest, needs `wubu_fast` and
`wubu_aether_outer`): 7 tests, all pass — the blend honours `--outer-lr`,
`--momentum` with `--velocity-in`/`--velocity-out`, `--consensus-blend`,
`--delta WEIGHT` and `--staleness-decay`, and reports `active_pools`,
`effective_weight_sum` and `mean_geodesic_delta` like-for-like with the
arithmetic path.

## A/B (queued, needs-gpu)

Not measured here (the bot does not train). Queued in `docs/NOW.md`
`## needs-gpu`: train two checkpoints from the same seed at matched tokens on
the RTX 5050, merge them with `--blend-mode einstein` and `--blend-mode
arithmetic` at alpha 0.5, then evaluate per-domain held-out BPC on
`data/wubu_val.txt` and a fixed FineWeb slice, with `scripts/wubu_efficiency_pareto.py`
for params, resident bytes, disk footprint, energy/token and latency/token.

Win threshold (pre-registered, no tuning on the eval sets): merged per-domain
BPC `<= min(parent A, parent B) + 0.005`, geometric/geodesic mean strictly
better than the Euclidean mean on `>= 2` of 3 domains, and no merge-time
regression.

## Caveats (honest)

- `curvature` defaults to `1e-8` (OuterSpec default) so the ball radius is
  `1e4`: for ordinary weight rows the Einstein midpoint is numerically almost
  the arithmetic mean. The geometric effect only becomes large when the merge
  curvature is set near `1 / ||row||^2` (e.g. `--curvature 1` with row norms
  ~0.05-0.5, as in the deterministic test).
- The N-checkpoint geodesic fold is order-dependent (no closed form); the
  Einstein form is a single weighted barycenter and is order-independent.
  Both are tested; `einstein` is the default for that reason.
- A merge that ties the parents is reported as neutral, not a win.
