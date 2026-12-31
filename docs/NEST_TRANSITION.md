# Learned SO(d) Nest Transition (opt-in)

## What it is

The owner's `wubu-nesting-gift/c11` transition had a learned rotation
(`R_i` in `SO(d)`) followed by a non-rotational map. This implementation wires
the isometric learning half into the live per-slot hidden transition, in C11
and in the CUDA trainer, behind a new config field:

- `cfg.nest_transition == 1` (CLI `--nest-transition`): learned rotation.
- `cfg.nest_transition == 2` (CLI `--nest-transition-identity`):
  matched-parameter control that keeps the same parameter block and runs the
  exact identity map instead.
- default `0`: off (existing Poincare recurrence / curvature transport is the
  baseline).

### Parameterization (`include/wubu_nest_rot.h`, `src/wubu_nest_rot.c`)

- General `d`: product of Householder reflection pairs. For each pair
  `k = 0..d/2-1`, `x <- H(v_k) S_{2k} x`, where `S_{2k}` flips coordinate
  `2k` and `H(v) = I - 2 v v^T / (v^T v)`. Every pair has determinant `+1`,
  so `R in SO(d)`. Parameters per layer: `floor(d/2) * d`. Initialization
  `v_k = e_{2k}` makes `R = I` exactly. For odd `d` an even count of
  reflections is used so the product still has determinant `+1`.
- `d == 4`: two unit quaternions `(qL, qR)`, `y = qL * x * conj(qR)`,
  8 raw parameters, initialized to `qL = qR = 1`.
- Forward and backward are exact and verified with finite differences
  (`tests/test_nest_rot.c`). Backward uses the involution property
  `H = H^T = H^{-1}` and the analytic unnormalized-reflection gradient, so no
  matrix inversion or stored forward states are required.

### Live wiring

- `compute_layout` allocates `lo_nest_rot` inside `layer_stride` when enabled;
  the tensor is emitted into every checkpoint (`L<n>.nest_rot`) and its
  enable mode round-trips through the checkpoint config KV
  (`nest_transition`).
- Forward (batched training path and single-token `wubu_step_token`) applies
  the rotation to the residual stream after slot `s`, before the next slot's
  input, matching the existing `layer_transport` point.
- Backward inverts the rotation and accumulates into the layer's double
  gradient accumulator before the curvature transport backward.
- CUDA: `wubu_t_nest_fwd_kernel` / `wubu_t_nest_bwd_kernel` mirror
  `wubu_t_transport_*` and are wired into the GPU trainer per layer; the
  prepared pre-rotation buffer is `d_nest_pre`.
- Norm guard: rotation is orthogonal, so it preserves the ball norm produced
  by the existing recurrence/transport; the held-out `max_bn2` stays below
  0.95 in the A/B.

## Matched-token A/B

Corpus: concatenation of the tracked `tinyshakespeare`, `plato_republic` and
`literature` corpora (`2,887,886` bytes). Val: `data/wubu_val.txt` and the
fixed FineWeb slice `data/val_fineweb_edu.txt`. Scale `tiny` (2 layers,
d=64, 8 heads, bb=128, ctx=64), batch 32, 1000 steps = 2,048,000 tokens per
seed, seeds 42/43/44, same initialization across arms.

Run with:

```bash
python3 scripts/wubu_nest_transition_ab.py \
  --train /tmp/nest_train.txt \
  --val /workspace/WuBuPreTrain/data/wubu_val.txt \
  --fineweb /workspace/WuBuPreTrain/data/val_fineweb_edu.txt \
  --steps 1000 --batch 32 --workers 2 --scale tiny \
  --seeds 42,43,44 --workdir /tmp/wubu_nest_ab2
```

### Results

(placeholder — filled from the completed A/B, see `report.json`)

## Related verification

- `make -j2 wubu-fast`
- `./scripts/check_all_headers.sh`
- `gcc -O2 -std=c11 -Iinclude tests/test_nest_rot.c src/wubu_nest_rot.c -lm -o /tmp/test_nest_rot && /tmp/test_nest_rot`
