# WuBuTiling (Level 1) — Shape Selection and Guard Accounting

Branch: `feat/swarm-l43-wubu-tiling`
Module: `src/wubu_tiling.c`, `include/wubu_tiling.h`, `tests/test_wubu_tiling.c`

## Confirmed weakness

`wubu_tile_choose_shape` charged the caller-owned C accumulator tile to
`WuBuTileConfig.max_scratch_bytes`, even though the SIMD/scalar kernels write C
directly and never allocate a C scratch tile. With the default 48 KiB budget and
`512³`, that forced `mt=64, nt=128, kt=12` (42 KiB reported scratch, of which
32 KiB was the unused C tile). The panels were starved of budget and the
packed-panel reuse stayed low.

A second, related weakness: `wubu_tiled_gemm_impl` re-scanned every packed A/B
panel for NaN/Inf inside the inner k-loop, on every grid cell, and never checked
the accumulator `C` when `accumulate=true` (the ISA clamp epilogue masked
non-finite values differently per kernel).

## Change

- `wubu_tile_layout` now charges only buffers that are actually allocated
  (`A_tile`, `B_tile`, and the f16 register tiles; the C tile is included only on
  the f16 register path where it is a real allocation).
- `wubu_tile_choose_shape` bounds the C accumulator tile with a cache-derived
  cap (`L2 / 4`) instead of the scratch budget, so `max_scratch_bytes` governs
  the A/B panel scratch and the C tile stays cache-resident.
- Non-finite validation is hoisted once up front over the full `A`, `B` (and `C`
  when accumulating) buffers: `O(MK+KN)` instead of per-panel re-scans. A
  non-finite accumulator now returns `WUBU_TILING_ERR_NONFINITE` deterministically.
- New dedicated test `tests/test_wubu_tiling.c` (wired into `TEST_SUITES`) locks
  the shape-selection regression as a strict numeric check and covers boundary
  shapes, transposes, accumulate/bias parity, guards, budget accounting, and the
  `WuBuNestLevel` contract.

## Before / after

Measured with the `-O3 -march=native` build on this box (AVX-512F
`avx512f_12x32_fma` kernel), best of multiple single-thread runs, 48 KiB
scratch budget, Z-order:

| Shape | Before (GFLOPS) | After (GFLOPS) | Delta |
|---|---:|---:|---:|
| 512×512×512 | 101–106 | 117–118 | +11% |
| 1024×1024×1024 | 63–65 | 82–83 | +27% |
| 2048×2048×256 | 35–36 | 51–53 | +45% |
| 256×1024×768 | 80–83 | 95–109 | +18–30% |

## Verification

```
make -j2 test_wubu_tiling && ./test_wubu_tiling   # 213 checks, 0 failures
make -j2 all && make -j2 fast
./scripts/check_all_headers.sh
```
