# Universal WuBu Merge — Nesting Shells, Not Averaging Weights

A WuBu model is a **nesting of shells** (`H^{n_1}_{c_1,s_1} ⊃ H^{n_2}_{c_2,s_2} ⊃ ...`),
one shell per transformer layer, each carrying its own Poincaré-ball curvature
`c_l` and scale `s_l` with `c_l * s_l^2 = 1`. Merging two models means **nesting
one model's shells inside the other's shells** — never averaging their weights.
The unit of exchange is the `(shell, ball)` pair, so width and depth stop
mattering.

## 1. Grounding in the owner's sources

- `wubu-nesting-gift/README.md`, `c11/test_wubu_nesting_isometry.c`,
  `GAPS.md`, `lean/WuBuNestingGift.lean` — the `R ∘ T` inter-level transition
  (pad, rescale by `sqrt(c_i/c_j)`, orthogonal rotation `R`) and its proven
  invariants: strict ball closure `c*||x||^2 < 1`, conformal factor
  `λ_c(x) = 2/(1 - c||x||^2)`, hyperbolic distance `d_c`, and the
  scale-normalized distance `(1/s_i) d_{c_i}`.
- `WuBuMath/include/wubu_nested_encoder.h`, `docs/theory/WuBu_Nesting.md`,
  `lean/WubuProofs/NestedHyperbolicSpaces.lean` — nested hyperbolic levels with
  learnable curvature/scale and tangent-space rotations.
- `WuBuHIVE/README.md`, `WuBuHIVE/include` — Einstein-midpoint consensus on the
  manifold and stable-address merging.
- `wubu-register-stacking/README.md` — packed register arithmetic (the parameter
  blocks are treated as registers and renamed by the same rotations).
- `WuBuCore/README.md`, `JOINING.md` — structural joining; a merge is a join of
  shells, not a blob concatenation.
- This tree: `include/wubu_plato_key.h` (`c_i * s_i^2 = 1` golden invariant),
  `include/wubu_plato_absorb.h` (`wubu_absorb_dist`, `wubu_absorb_cka`,
  `wubu_absorb_log0/exp0`), `include/wubu_sphere_layers.h` (nested sphere
  layers), `include/wubu_aether_sync.h` (donor absorption through the geodesic
  manifold), `include/wubu_hive.h` (Einstein midpoint aggregation), and the
  existing `--graft-mother-seed` / `--aether-sync` paths in `src/wubu_main.c`
  and `src/wubu_aether_sync.c`.

## 2. The WuBu nesting transition `R ∘ T`

For a point `x ∈ B_{c_i}^{d_i}` and a target shell `(d_j, c_j)`:

```
T(x) = sqrt(c_i / c_j) · pad_or_truncate(x, d_j)
R(y) = R · y,   R ∈ SO(d_j)
```

`src/wubu_nest_merge.c: wubu_nest_transition()` implements this. When
`d_j >= d_i` (small into large) the scaled point is zero-padded and rotated.
When `d_i > d_j` (large into small) the point is truncated after scaling — this
is the inverse transition; the lost subspace is recovered through distillation
during fine-tuning (`scripts/wubu_universal_merge.py` / `wubu_nest_bench.sh`).

With `s_i = 1/sqrt(c_i)` the transition satisfies:

- `c_j ||R T(x)||^2 = c_i ||x||^2` (strict ball closure)
- `λ_{c_j}(R T(x)) = λ_{c_i}(x)` (conformal factor)
- `(1/s_j) d_{c_j}(R T(x), R T(y)) = (1/s_i) d_{c_i}(x, y)` (scale-normalized geodesic isometry)
- `s(c)` equals the scale realized by the transition into the unit-curvature ball (measured, not plugged back in)

Gate FA runs `wubu_nest_isometry_check()` across `d_from, d_to ∈ {4,8,16,32}`
(same width, pad `d_from < d_to`, and lossless truncate `d_from > d_to` with a
zero tail) and `c ∈ {0.05, 0.25, 1.0, 2.5}`; see §7 for the measured errors.

## 3. Shell signatures on shared anchor bytes

Anchors come from **training text only** (`--nest-anchors`); validation text is
never used as an anchor.

For each model we capture the pre-FFN shell representation at every layer on the
same anchor chunks (`wubu_probe_begin_ffn_capture`), then lift each row into its
own shell ball `B_{c_l}^{D}` by normalizing to a bounded interior radius
(`wubu_nest_merge.c: nest_capture_shells`, `nest_lift_row`). The lifted rows are
the shell signature `A_l ∈ B_{c_l}^{D}` (one matrix per shell, same anchor rows
for receiver and donor). Rows are stored with an explicit `row_stride = max_anchors`
per layer, so a short capture (`n_rows < max_anchors`) still indexes layers
correctly (checked by `wubu_nest_anchor_stats()` in Gate FA).

## 4. Matching by geodesic CKA

Donor shell `j` and receiver shell `i` are compared with the geodesic-RBF CKA of
their anchor signatures:

```
k_c(x, y) = exp(-d_c(x, y)^2 / (2 σ^2))
CKA(X, Y) = HSIC(K_X, K_Y) / sqrt(HSIC(K_X, K_X) HSIC(K_Y, K_Y))
```

using `wubu_absorb_cka(..., geodesic_gram=true)` from `wubu_plato_absorb.h`
(`wubu_nest_geodesic_cka` in `src/wubu_nest_merge.c`). Because CKA works on the
`n × n` Gram matrix, the comparison is **dimension-free**: donor and receiver
shells of different width and curvature are matched by their relational
structure on the shared anchors. `σ` is the median pairwise geodesic distance of
the receiver shell.

Every donor shell picks its best receiver shell. The threshold `--nest-match-cka`
(default `0.60`) splits the decision:

- `CKA < threshold` → **novel** donor shell, nested as a new shell with its own
  curvature;
- `CKA >= threshold` → **redundant** donor shell, fused with the matched
  receiver shell by the gyrovector Einstein midpoint.

## 5. Nesting policy (N donors, both directions)

`src/wubu_nest_merge.c: wubu_nest_merge()`:

1. Capture receiver and all `N` donor shell signatures.
2. Match every donor shell to its best receiver shell by geodesic CKA.
3. Order candidates: novel shells first (least CKA first), then redundant groups
   (strongest match first). Redundant donor shells matching the same receiver
   shell collapse into **one fused shell**.
4. `wubu_grow_depth` appends the new shells (bounded by `WUBU_MODEL_MAX_LAYERS`).
5. Each novel shell is transferred through `R ∘ T` tensor-by-tensor
   (vectors scale+rotate, square matrices conjugate `R P W P^T R^T`, gate/up
   consume `T^{-1}`, down/output emit `T`) and keeps its donor curvature.
6. Each fused shell is the **coordinate-wise Einstein midpoint** of the receiver
   shell and all redundant donor shells transferred into receiver coordinates
   (`nest_fuse_blocks`): Lorentz lift `y_0 = (1+c||x||²)/(1-c||x||²)`,
   `y_t = 2√c x/(1-c||x||²)`, weighted Lorentz mean, inverse map. The block
   list is dynamically sized for every candidate, so all redundant donor blocks
   are fused and the count is reported in `fused_donor_blocks`.
7. All inserted shells carry their own curvature (`nest_set_layer_curvature`).
8. **Function-preserving insert / gate:** the inserted shell's residual output
   projections (`w_out`, `w_down`, `w_o`, `delta_wo`) are zeroed
   (`nest_dormant_shell`). The shell is a **dormant, curvature-adaptive route**:
   the receiver's logits are exactly unchanged at insert, and the shell's own
   curvature and transition supply the route as training turns the zeroed
   projections on. Gate FA measures the logits delta at insert.
9. **Fail-closed geometry:** if receiver and donor disagree on attention
   presence or head count, the merge returns an error instead of silently
   inserting a shell with zeroed attention.

Merging works in both directions: small into large pads through `R ∘ T`; large
into small uses the inverse transition (truncate) plus distillation.

## 6. Saving, training and CLI

The result is written with `wubu_save`, i.e. a normal `.wubu` checkpoint that
reloads and trains on CPU or CUDA:

```bash
./wubu_fast --nest-into RECEIVER --nest-from DONOR [--nest-from DONOR2] \
    --nest-anchors TRAIN.txt --save OUT.wubu \
    [--nest-match-cka F] [--nest-max-anchors N] [--nest-wake SCALE] \
    [--nest-allow-partial-attn] [--nest-dry-run]
./wubu_fast --nest-merge-selftest

python3 scripts/wubu_universal_merge.py --receiver R --donor D [--donor D2] \
    --anchors TRAIN.txt [--val V] [--val V2] --out O [--gpu] \
    [--wake-scale SCALE] [--allow-partial-attn]
```

`--nest-wake SCALE` is the opt-in donor activation path: instead of zeroing the
inserted shell's output projections (`w_down`, `w_out`, `w_o`, `delta_wo`), the
transferred/fused projections are kept and scaled by `SCALE` (a small gain,
calibrated on a held-out slice of the training anchors, never on validation).
`wake_scale == 0` (the default) keeps the function-preserving dormant insert
that Gate FA checks (`logits_delta <= 1e-4`); a woken merge reports the measured
`logits_delta` and `preserved=0` honestly.

`--nest-allow-partial-attn` lets a donor shell that carries a windowed attention
block be nested into a receiver whose layer layout has no attention block. The
attention tensors cannot be laid out in the receiver and are skipped; the count
is reported as `attn_skipped=`. Without the flag the merge stays fail-closed
(the attention-presence mismatch is an error). Attention head-count mismatch
always fails closed.

`scripts/wubu_universal_merge.py` serves both callers: this `--receiver/--donor/--anchors` nest CLI, and the fail-closed `merge()` / `shape_mapping_reasons()` API used by peer sync and the outer optimizer (`docs/PEER_SYNC.md`).

The wrapper reports receiver / donor / merged per-domain held-out BPC.
`scripts/wubu_nest_bench.sh` is the full RTX 5050 experiment for the real pair
(`wubu_gpu_base50k.wubu` + `mine.wubu` in WuBuHermes' live directory): it runs
the nest merge, per-domain BPC on both validation corpora, a token-matched
control (`--resume` fine-tune of receiver vs. nested checkpoint; `--load` would
train from scratch and make the control meaningless), the efficiency Pareto
comparison, and a strict acceptance gate
(`merged_trained` must beat the control by `ACCEPT_MARGIN = 0.02` BPC on a
donor-stronger domain and regress no domain by more than the margin; the script
exits 3 on REJECT).

## 7. Gate FA (no loosening)

`tests/test_wubu_nest_merge.c`, wired into `scripts/wubu_regression_eval.sh`
(gate id `FA`) and the header manifest in `scripts/check_all_headers.sh`:

| check | threshold |
|---|---|
| transition ball-closure error (same width, pad, lossless truncate) | `< 1e-9` |
| conformal factor relative error | `< 1e-9` |
| scale-normalized distance error | `< 1e-9` |
| realized shell scale vs `1/sqrt(c)` via the transition | `< 1e-9` |
| geodesic CKA anchor-loss gradient vs finite difference | `< 1e-5` |
| geodesic CKA symmetry / rotation / transition invariance | `< 1e-9` |
| short capture `n_rows < max_anchors` uses explicit row stride | non-zero per-layer CKA |
| logits delta at insert | `<= 1e-4` |
| cross-width donor weights survive `R ∘ T` | transfer diff `< 1e-4` |
| attention head mismatch | merge fails closed (rc != 0) |
| N-donor fusion | every redundant block fused (`fused_donor_blocks`) |
| new shells inserted | `>= 1` |
| checkpoint save/load round-trip | exact params |

## 8. Honest caveats

- The merged shells start **dormant** (zero residual projections). This is the
  function-preserving insert; the merged model only uses a new shell after
  further training turns its projections on. It is not a zero-shot accuracy win.
- **Measured real pair** (`wubu_gpu_base50k.wubu` receiver + `mine.wubu` donor,
  anchors = Hermes `wubu_train.txt`, token-matched `--resume` fine-tune
  200 steps x batch 16 x 128 tok, seed 1, `--eval-stride 1`, `--wake-scale 0.1`):

  | checkpoint | hermes `wubu_val.txt` | `wubu-live/data/wubu_val.txt` | `val_fineweb_edu.txt` |
  |---|---|---|---|
  | receiver | 0.6763 | 5.6740 | 4.4663 |
  | donor | 2.8665 | 1.9809 | 2.3617 |
  | merged, dormant (wake 0) | 0.6763 | 5.6740 | 4.4663 |
  | merged, wake 0.1 (zero-shot) | 0.6763 | 5.6648 | 4.4567 |
  | token-matched control | 0.6643 | 5.6735 | 4.4834 |
  | merged wake 0.1 + matched train | 0.6637 | 5.6725 | 4.4843 |

  The dormancy makes the zero-shot merge exactly equal to the receiver. Waking
  the fused donor shell moves the donor-stronger domains by ~0.009 BPC
  zero-shot, and the matched fine-tune erases even that (best delta -0.0010
  BPC); the strict acceptance gate therefore REJECTS transfer. This pair is
  also a partial transfer: the donor's windowed attention cannot be laid out in
  the attention-less receiver (`attn_skipped=4`) and the donor's DeltaNet memory
  is not transferable at all, which is the honest limit of the nesting path for
  these two checkpoints.
- Quality is only a claim after the token-matched control in
  `scripts/wubu_nest_bench.sh` is run on the RTX 5050; this host does not run
  long training, so no BPC win is claimed here.
- Large-into-small merging truncates the donor shell's subspace; the inverse
  transition plus distillation is the documented recovery path.
- The Einstein midpoint fusion is applied coordinate-wise in the shell ball
  after a fit into `B_c^1` per parameter tensor element; it is a gyrovector
  fusion, not an average, but it is not a claim of an isometry on parameter
  space.

- Gate FB (2027-01-01): shape-agnostic width resampling infers the width-dependent shapes of the all-designs-on tensors (`geo_tau`, `lorentz_mix`, `lorentz_scale`, `flow_w`/`flow_b`/`flow_wt`, `L*.nest_rot`, `L*.moe_proto`, `L*.moe_curv`, `L*.curv_router`, `L*.ssm.nested_curv`/`nested_gate`) so width-mismatched merges of live checkpoints resample instead of failing closed as `tensor_axis_ambiguous`.

- Gate FB (2027-01-02): the live all-designs-on defaults emit four more width-dependent tensors — `mobius_proj` (d_model vector), `radial_proj`/`radial_pos` (d_model-by-levels and ctx_len-by-levels maps) and the packed per-layer `L*.tangent_flow`/`L*.nest_desc` blocks — so `infer_tensor_shape` now covers them (packed blocks stay `(1, n)` and reject counts that do not match their pack formula) and the axis unit test pins each one; Gate FB is green again (`test_universal_merge.py` 106 passed, `test_peer_sync.py` 41 passed).
- Gate FA re-verified (2027-01-02): `wubu_grow_depth` now copies every shared non-layer weight (geodesic readout, Mobius projection, radial tower, ball flow, MTP, patch weights, n-grams) by shifting the whole post-layer tail, so depth growth is function-preserving under all-on layouts. The identity fixture in `tests/test_wubu_nest_merge.c` pins the loop schedule and the boundary transforms (layer transport, nest transition, nest descriptor, tangent flow) and matches head counts across widths; thresholds were not changed. `./test_wubu_nest_merge` PASS (`function_preserved=1`, `logits_delta=0.000e+00`).
