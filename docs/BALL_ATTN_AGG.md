# Ball attention value aggregation: exact gyromidpoint vs tangent control

Source card: `docs/MATH_GAP_MAP.md` (WuBuMath `wubu_hattention.c:19-65`,
`wubu_hmha.c:78`; Gulcehre et al., *Hyperbolic Attention Networks*,
arXiv:1805.09786).

Status: **WIRED, default ON** (`attn_agg = 1` gyromidpoint) in the CPU and CUDA
ball-attention paths. The tangent-space control stays available for matched
A/B arms.

## What changed

`WuBuBallAttnCfg::agg_gyromid` selects how an attention row aggregates its
values `v_i` (each a point in the Poincare ball `B_c^{d_h}`) with softmax
weights `w_i`:

- `gyromid` (default): the exact weighted gyromidpoint of the owner math
  (`wba_midpoint_fwd`/`wba_midpoint_bwd`, Klein-Poincare Einstein midpoint,
  algebraically identical to `wubu_hattn_aggregate`: `gamma_i = 2/(1-c||v_i||^2)`,
  `num = sum gamma_i w_i v_i`, `den = sum (gamma_i - 1) w_i`, `m = num/den`,
  then `m * 1/(1+sqrt(1-c|m|^2))`). The cached `y` is `log_0(m)`.
- `tangent` (matched control): `y = sum_i w_i log_0(v_i)`; the on-ball
  bookkeeping point is `exp_0(y)` for `max_bn2` only.

Both paths are exact in forward and analytic backward on CPU
(`src/wubu_ball_attn.c`: `wba_agg_fwd`/`wba_agg_bwd` in the windowed, masked,
step and row-backward paths) and on CUDA (`src/wubu_gpu_kernels.cu`:
`wubu_t_attn_mix_fwd_kernel` / `wubu_t_attn_row_bwd_kernel` `agg_gyromid`).

## Config, CLI, checkpoint

- `WuBuConfig::attn_agg` (0 = tangent, 1 = gyromid); `wubu_preset()` sets `1`.
- `--ball-attn-agg tangent|gyromid` (also accepts `--ball-attn-agg=gyromid`).
- Checkpoint metadata: KV `attn_agg` is saved/loaded; older checkpoints that
  lack the KV keep the gyromid default (their stored fingerprint stays valid
  because the fingerprint hashes `attn_agg` only when it is the tangent
  control `0`).

## Regression gate

`tests/test_ball_attn_agg.c` (regression gate `EJ`):
single-value aggregation identity in both modes, separation of the two modes
on mixed values, analytical-vs-central-difference gradients for both modes
(8 parameter arrays each), step-vs-windowed parity for both modes, preset
default = gyromid, fingerprint separation, and checkpoint round-trip of both
modes.

## A/B (queued for the RTX 5050, see `docs/NOW.md` `## needs-gpu`)

Matched-token A/B, seeds 42/43/44, same warm start, >= 2,000,000 unique
tokens per seed, `data/wubu_val.txt` + a fixed FineWeb validation slice,
`--ball-attn-agg tangent` (control) vs `--ball-attn-agg gyromid`, reporting
per-domain BPC and efficiency via `scripts/wubu_efficiency_pareto.py`.
Win threshold: mean paired BPC delta (gyromid - tangent) <= -0.010 with 95%
paired CI upper bound < 0, no domain worse than +0.010, `max_bn2 < 0.95`, and
no Pareto regression at matched tokens/params/seeds. BPC is reported, not a
keep/drop gate (all designs stay ON).
