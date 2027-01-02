# Fibonacci F-matrix butterfly mixer (`--fmatrix-mix`)

Status: WIRED (ALL-ON default, CPU + CUDA), numeric gate FO, matched-token GPU A/B
queued in `docs/NOW.md` `## needs-gpu`. No BPC claim until the A/B runs.
Reviewed defects fixed: CUDA gate staged D2H (no host deref of `d_params`),
uniform equal-parameter layout (both arms carry the zero gate slot), explicit
`--fmatrix-mix-power 0` support, and bit-exact zero-gate identity is now asserted.

## Construct

The fixed, symmetric, orthogonal 2x2 block

```
F = [[ 1/phi,       1/sqrt(phi) ],
     [ 1/sqrt(phi), -1/phi      ]],   phi = (1 + sqrt(5)) / 2
```

is an involution (F^2 = I, F^T = F, F^T F = I), so its integer powers alternate
between F (odd k) and the identity (even k). The block acts on adjacent channel
pairs of a `d_model` vector as a fixed butterfly (no learned matrix weights);
an odd trailing channel passes through scaled by the residual gate.

## Live wiring

`--fmatrix-mix 1` (default) replaces the output projection (`w_out`, D x D) of
one config-selectable block with the fixed butterfly applied in the residual
stream:

```
x_out = x_in + gate * F^power * dt_out
```

`gate` is a single learned scalar per layer (`L<n>.fmatrix_gate`), initialised to
0 so the block is identity-preserving at init (zero gate reproduces the
"projection removed" loss bit-for-bit; gate FO asserts exact float equality).
Power 0/2 is the identity mapping; odd powers are F. The CLI accepts
`--fmatrix-mix-power 0` (0 is a valid power, never an unset sentinel).

- CPU: `src/wubu_fmatrix_mix.c` forward/backward (`wubu_fmatrix_mix_fwd/_bwd`) and
  the streaming `wubu_step_token` path use the same helper.
- CUDA: `wubu_t_fmatrix_mix_fwd_kernel` / `wubu_t_fmatrix_mix_bwd_kernel` in
  `src/wubu_gpu_kernels.cu` (fused pair butterfly + residual add + gate grad,
  `atomicAdd` for the scalar gate). The GPU trainer skips the `w_out` GEMMs for
  the selected block. The scalar gate lives in `cudaMalloc`'d `d_params`, so the
  host stages it with a device-to-host `cudaMemcpy` before each launch (no host
  dereference of device memory).
- Config: `fmatrix_mix` (0/1), `fmatrix_mix_block` (physical block index,
  `UINT32_MAX`/default = last block), `fmatrix_mix_power` (default 1; 0 is the
  identity power and is preserved through `wubu_init`). CLI: `--fmatrix-mix N`,
  `--fmatrix-mix-block N`, `--fmatrix-mix-power K` (explicit-presence tracked
  separately from the value).
- Checkpoint KV: `fmatrix_mix`, `fmatrix_mix_block`, `fmatrix_mix_power`, and a
  `L<n>.fmatrix_gate` tensor. Checkpoints saved before this feature (no
  `fmatrix_mix` KV) load with the butterfly off so their function is unchanged.
- Parameters: one scalar gate slot per layer is allocated in **both** arms
  (uniform layout; the control carries an unused zero gate), and the replaced
  D x D `w_out` matrix stays allocated but receives no gradient for the selected
  block. Params are therefore equal by construction for the A/B; compute is
  lower on the selected block (no D x D GEMM). Legacy checkpoints without the
  gate tensor zero-init the slot on load.

## A/B protocol (matches the task card)

- Arms: control `--fmatrix-mix 0` vs fmatrix `--fmatrix-mix 1` (last block).
- Seeds 42/43/44, >= 2,000,000 tokens per seed, matched batch/ctx/tokens.
- Report per-domain held-out BPC (all val sets + fineweb) and the full
  `scripts/wubu_efficiency_pareto.py` ledger (params, resident bytes, disk,
  energy/token, latency/token) next to accuracy.
- Win threshold (as issued, reported honestly, not a keep/drop gate):
  <= -0.005 mean paired BPC, 95% CI upper bound < 0, equal or lower params and
  latency, max_bn2 < 0.95.

Script: `scripts/wubu_fmatrix_mix_ab.py` (same driver as the nest-descriptor
A/B) writes `checkpoints/fmatrix_mix_ab/results.json` with `pareto` ledgers per
(arm, seed). Exact command is in `docs/NOW.md` `## needs-gpu`.

## Gate

Gate FO (`scripts/wubu_regression_eval.sh` → `make test_fmatrix_mix &&
./test_fmatrix_mix`): F-matrix orthogonality/involution/powers, finite-difference
forward/backward for input and gate over powers 0..3, live-path gate gradient
finite-difference, exact zero-gate identity vs removed-projection control loss,
equal-parameter arm parity with the uniform gate slot, power-0 preservation,
CUDA host-gate source contract and CLI sentinel contract, and checkpoint
roundtrip plus legacy default-off. Latest run: `pass=83 fail=0`.

Note: the CUDA mirror was not compiled on this host (no nvcc/GPU); the benign
build is verified by the laptop A/B run (Hermes) before any CUDA claim.

