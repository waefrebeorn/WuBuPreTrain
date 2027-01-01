# Learnable Nest Boundary Points (Eq. 2 of WuBu_Nesting.md)

Status: wired LIVE by default (owner ALL-DESIGNS-ON order, 2026-12-31) on CPU
and the CUDA trainer; matched-token GPU A/B queued in `docs/NOW.md`
`## needs-gpu`.

## What it is

Each level of the nested Poincare transition keeps `K` learnable boundary
points parameterised as origin tangent vectors `{v_b}` in `T_o(H^{n_i})`.
Following Eq. 2 of `WuBu_Nesting.md`:

1. optionally rescale `v_b` for the curvature transport `T~_i`
   (`v_b * sqrt(c_from/c_to)`); a tangent at the origin maps between
   curvatures by a pure scale,
2. map each `v_b` to the ball with the curvature-aware exp map
   `exp_0^{c}(v) = tanh(sc|v|)/(sc|v|) * v`,
3. carry the ball points through the same `R_i` (SO(d) nest rotation
   parameters, `wubu_nest_rot`) as the main hidden vector,
4. log-map them into the target tangent space and form relative vectors
   `d_b = v_main - v''_b` (both `v_main` and `v''_b` in the target tangent
   space of curvature `c_to`),
5. aggregate the relative vectors as `mean` and elementwise `max` through a
   learned 2-way softmax gate, then add `gate_scale * agg` to the hidden
   residual.

## Config and parameter layout

- `WuBuConfig.nest_boundary` (default `1`; `--nest-boundary` /
  `--no-nest-boundary`): enables the per-layer block.
- `WuBuConfig.nest_boundary_k` (default `3`; `--nest-boundary-k N`):
  number of boundary points. `N=0` is the **matched-parameter identity
  control**: the block is still allocated with
  `WUBU_NEST_BOUNDARY_CTRL_K = 3` vectors plus the 3-float gate so the
  parameter count is identical, but the forward/backward are exact identity.
- Per-layer block `lo_nest_boundary` = `K_total * D + 3` floats
  (`wubu_nest_boundary_param_count`). Initialised deterministically with
  distinct small tangent vectors (`0.05 * sin(0.7*(b+1)*(j+1))`) and gate
  `[0, 0, 0]`, so the module is an exact identity at step 0 (scale gate = 0).
- Serialized as tensor `L<n>.nest_boundary` in the checkpoint, plus KV keys
  `nest_boundary` and `nest_boundary_k`; checkpoints lacking the tensor fall
  back to `nest_boundary = 0` (legacy layout).

## Forward/backward

`include/wubu_nest_boundary.h` / `src/wubu_nest_boundary.c` implement the
forward and the exact analytic VJP (chain rule through exp/log maps, the same
`R_i`, the mean/max gate and the residual). Gradients flow into the boundary
parameters, the gate (`mean/max` softmax and scale), the shared nest-rotation
parameters (through `wubu_nest_rot_backward`), and the hidden state.
`tests/test_nest_boundary.c` checks all of these with central finite
differences (relative tolerance `5e-3`) for `d=6` (transport on/off) and
`d=8`, verifies the `K=0` identity control and the gate-0 exact identity init,
and checks the matched-parameter control block size.

Live wiring:
- CPU batched trainer / backward: per-slot transition after the nest rotation
  in `seq_forward_backward_impl`; the post-transition state is saved in
  `bn_pre` for the VJP in mirror order (boundary -> nest rot -> transport).
- Single-token `wubu_step_token` applies the same forward.
- CUDA trainer: `wubu_t_nest_boundary_fwd_kernel` /
  `wubu_t_nest_boundary_bwd_kernel` mirror the CPU math per row; params live
  in `tr->d_params` at `lo_nest_boundary`; pre-boundary state in `d_bn_pre`.

## Verification (CPU, measured on this tree)

- `make -j2 wubu-fast` — build OK (param count delta 102 for 2 layers d=16:
  12429 with K=3 vs 12327 with `--no-nest-boundary`; 12429 for `--nest-boundary-k 0`
  matched control).
- `make -j2 test_nest_boundary && ./test_nest_boundary` — `PASS`.
- `./scripts/check_all_headers.sh` — 131/131 headers compile, PASS.
- small CPU train (`--d-model 16 --n-layers 2 --ff 32 --ctx-len 64
  --vocab-size 256 --steps 3 --batch 2`): finite loss 5.6379, checkpoint
  saves and resumes (12429 params).
- finite-difference checks: 3 configs (d=6 K=2 transport off/on, d=8 K=3
  transport on); every boundary+gate param, nest-rot param and hidden dim.

## Matched-token GPU A/B (queued, not run by this bot)

Win threshold: <= -0.008 mean paired BPC vs matched `K=0` control, 95% CI
upper bound < 0, no domain worse than +0.008 BPC, `max_bn2 < 0.95`, Pareto
win. Both arms keep `--nest-transition` on; seeds 42/43/44; 1000 steps x 32
batch = 2,048,000 tokens/seed; `data/wubu_val.txt` + fixed FineWeb slice.

```bash
python3 scripts/wubu_nest_boundary_ab.py \
  --train data/wubu_train.txt --val data/wubu_val.txt \
  --fineweb data/val_fineweb_edu.txt --steps 1000 --batch 32 --workers 2 \
  --scale tiny --seeds 42,43,44 --gpu 0 \
  --workdir /tmp/wubu_nest_boundary_ab --out docs/nest_boundary_ab_report.json
```

Per-domain BPC and efficiency ledger (`scripts/wubu_efficiency_pareto.py`)
are produced from the two checkpoints per seed. Result pending — no accuracy
claim is made here.
