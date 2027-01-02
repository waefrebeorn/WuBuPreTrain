# Fused 2x2 complex block GEMM

Status: WIRED (ALL-ON default), CPU + CUDA, GPU A/B queued. Card:
`research/math_cards_signal.json` id `complex-2x2-block-gemm` (G3).

## What is wired

`include/wubu_complex_block.h` + `src/wubu_complex_block.c` implement the
2x2 complex gate structure from `WuBuMath/src/quantum/wubu_complex_matvec.c`
in a fused block GEMM.  One gate is 8 floats in the 2x2 complex order
`re00,im00,re01,im01,re10,im10,re11,im11`, and acts on a 4-real block
`[re0,im0,re1,im1]`.  `wubu_complex_block_expand_4x4` materialises the
equivalent 4x4 real control used only for the parity gate.  Structured weights
use 8 floats per 4x4 block (half of the dense 16-entry block).

The live model adds a structured query-projection residual behind
`--complex-block` (`WuBuConfig.complex_block`, default ON via `wubu_preset`,
`--complex-block 0` / `--no-complex-block` for the matched control).
`WuBuBallAttnCfg.complex_q` is consumed by `wubu_ball_attn_forward`,
`wubu_ball_attn_step` and `wubu_ball_attn_backward`; the CUDA trainer calls
the matching device kernel for forward, `dx`, and `dw` when
`tr->complex_on` is set.  The residual block is zero-initialised, so a fresh
model starts exactly on the dense control and the block learns from there.
Parameters and offsets are serialized (`L<n>.complex_q`), and the config KV
is `complex_block`; old checkpoints without that KV load with the design off
so their legacy layout stays valid.

## Numerical parity gate

`tests/test_complex_block.c` (Gate FP) checks:

- structured forward vs a hand-written independent 4x4 real control (built
  from the gate -> matrix sign/order table, not from
  `wubu_complex_block_expand_4x4`),
- `wubu_complex_block_expand_4x4` matches that independent table entrywise,
- structured `dx` and `dw` vs the independent dense control,
- a finite-difference check on a gate entry,
- live-model wiring: nonzero block weights change the forward loss (a
  residual-wire removal leaves the zero-block loss bit-identical and fails),
  and the block receives a non-zero gradient,
- the matched control arm `complex_block=0`: no block allocation and exactly
  `wubu_complex_block_weight_count(D,D)` fewer params,
- checkpoint round-trip of the flag/offset/params and the legacy checkpoint
  path where the `complex_block` KV is absent (loads with the design off),
- CLI flags `--complex-block 0`, `--no-complex-block` and `--complex-block 1`
  through a one-step `wubu_fast` train + checkpoint load.

Host measurement at `399fb5e8`-series build (no GPU on this box):

| Metric | Value |
|---|---|
| `complex_block_forward_max_abs_err` | `0.000e+00` |
| `complex_block_dx_max_abs_err` | `3.576e-07` |
| `complex_block_dw_max_abs_err` | `0.000e+00` |
| gate result | `50 passed, 0 failed` |

The gate's scalar host microbenchmark (2048 rows, 64x64, 20 repeats) measured
`complex_block_latency_complex_sec=0.0986` vs the unoptimised explicit
4x4 control `complex_block_latency_real4x4_sec=0.1172`.  That is only a
kernel-shape sanity check, not a production Pareto claim; the real comparison
is the matched-token GPU A/B below.

## Queued matched-token GPU A/B

No GPU is available in this worker.  Hermes/laptop command (2,000,896 tokens
per seed at `--steps 977 --batch 16`, seeds 42/43/44):

```bash
python3 scripts/wubu_complex_block_ab.py \
  --train-file data/wubu_train.txt \
  --domain wubu=data/wubu_val.txt \
  --domain fineweb=val_fineweb_edu.txt \
  --seeds 42,43,44 --steps 977 --batch 16 --workers 1 \
  --gpu-backend cuda --gpu-device 0 \
  --out-dir checkpoints/complex_block_ab
```

The script writes per-domain held-out BPC and `wubu_efficiency_pareto.py`
records for both `--complex-block 0` and `--complex-block 1` arms.  Win
threshold: BPC parity within +/-0.005 and >=10% lower projection latency per
token, or an exact parity tie with a measured throughput win.  Results are
reported, not used to drop the design (all-designs-on owner order).

Verification run here: `make -j2 test_complex_block wubu_fast` and
`./test_complex_block` (50/50, including the CLI control flags and legacy
checkpoint path), `make -j2 wubu-fast` (CPU green),
`./scripts/check_all_headers.sh` (PASS: 136 headers, 147 regression gates).
The CUDA build/runtime was not compiled on this CPU-only worker (no nvcc / no
GPU); the harness in `docs/NOW.md` covers that on the RTX 5050.