# Quaternion shell interpolation (SLERP / SCLERP)

Status: wired, default ON (`--quat-shell-interp`, disable with
`--no-quat-shell-interp`).  Merge-time only; zero training-step cost; no
checkpoint format change (adds no bytes, no config fingerprint field).

## What it is

`include/wubu_quat_interp.h` / `src/wubu_quat_interp.c` reimplement the
WuBuMath `test_wubu_slerp_path.c` / `test_wubu_sclerp.c` invariants in C11
(Shoemake 1985; Kavan et al. 2008):

- `wubu_quat_slerp(a, b, t, out)`: normalized inputs, shortest arc
  (`b -> -b` when `a.b < 0`), exact endpoints, unit-norm output, constant
  angular speed, normalized-lerp fallback when the angle is tiny.  Zero-norm
  or non-finite input fails closed (`-1`), never NaN.
- `wubu_dualquat_sclerp(a, b, t, out)`: screw-linear interpolation of a
  rigid transform (unit dual quaternion, `q . d = 0`).  Pure translations
  blend linearly; a screw midpoint is not the component-wise dual lerp.
- `wubu_quat_interp_blocks(blocks, n, size, out)`: equal-weight chain SLERP
  over `n` parameter blocks; `size == 4` is one quaternion, `size == 8` is
  the pair `(qL, qR)` that `wubu_nest_rot` stores for `d == 4`.  Any other
  size, or any malformed block, returns `-1` and leaves `out` untouched so
  the caller keeps its Euclidean midpoint.

## Wiring

- `WuBuNestCfg.quat_shell_interp` defaults to **true**.
- In `nest_fuse_blocks`' caller, a fused shell at `d_model == 4` with a
  `lo_nest_rot` slice (the 8-float quaternion pair) now gets its rotation
  slice from `wubu_quat_interp_blocks` (SLERP) after the Einstein midpoint
  has written the Euclidean fallback for every other parameter.
- `nest_transfer_layer_block` copies the donor's rotation slice verbatim
  when the parameter count matches (same `d`, or the `d == 4` pair).  It is
  not a weight matrix, so the nested transition `R P . P^T R^T` must not
  touch it; previously the donor rotation slice stayed zero.
- Report counters: `quat_slerp_blocks`, `quat_sclerp_blocks`,
  `quat_fallback_blocks`; printed by the CLI as
  `[WuBu NEST] quat interp: slerp=.. sclerp=.. fallback=..` so a silent
  no-op cannot masquerade as a win.
- CPU and CUDA share the merge code (the nest merge is host-side scalar and
  the CUDA `d == 4` kernel consumes the same `(qL, qR)` raw floats), so the
  path is reachable from both backends; no CUDA kernel was changed.
- CLI: `--quat-shell-interp` / `--no-quat-shell-interp`; the python merge
  wrapper `scripts/wubu_universal_merge.py` forwards both flags.

## Honest coverage limits

- `wubu_nest_rot` stores quaternions only at `d == 4`; every wider model
  (`d = 64/128/...`) stores Householder vectors and keeps the Einstein
  midpoint for the rotation slice.  The one live quaternion layout (`d == 4`)
  is reachable (the model init guard `d_model >= 8` applies only when
  `curv_router != 0`), but the current trained checkpoints are `d >= 64`, so
  a GPU A/B on them is expected to report `slerp=0` remaining the Euclidean
  midpoint, i.e. neutral G2.  A wider G2 win needs SO(d) geodesic fusion, not
  SLERP.
- No checkpoint tensor stores a translation-bearing rigid transform, so
  `quat_sclerp_blocks` is 0 in the live merge today.  SCLERP is implemented
  and unit-tested at library level only (do not claim live SCLERP routing).

## Deterministic tests

`tests/test_wubu_quat_interp.c` (suite `wubu_quat_interp`, `make test_wubu_quat_interp`):

- SLERP endpoints exact (normalized), unit norm across a 21-point grid,
  constant angular speed (`angle(a, out(t)) == t * angle(a, b)`), shortest
  arc (`q` vs `-q`), near-identical fallback, zero-norm rejection;
- SCLERP endpoints, unit real quaternion, `r . d = 0`, rotation equals SLERP,
  pure translation midpoint linear, screw midpoint differs from the
  component-wise dual lerp, sign pure rotation, zero-norm rejection;
- block interpolator: 4-float and 8-float routing, unsupported size and
  malformed block fail closed;
- live `d == 4` nest merge: `quat_slerp_blocks >= 1`, merged `(qL, qR)` unit
  norm; `--no-quat-shell-interp` arm reports zero SLERP blocks;

Result: `quat_interp: all invariants PASS` (RC 0).

## Verification

```
make -j2 wubu-fast
make -j2 test_wubu_quat_interp && ./test_wubu_quat_interp
./scripts/check_all_headers.sh
```

Before/after numbers: no BPC or runtime change was measured on a trained
checkpoint here (bot does not train; no GPU in this container).  The merge
path adds a small host-side SLERP only when a quaternion rotation slice is
present, so merge time/params/disk are unchanged by construction; the A/B
below is the honest measurement.

## A/B pending GPU (RTX 5050)

Queued in `docs/NOW.md` under `## needs-gpu`.  Acceptance: merged per-domain
BPC <= Euclidean midpoint + 0.005, invariants pass, merge time and checkpoint
size <= 1.2x, `slerp>0` reported on the merged slices (otherwise neutral).
