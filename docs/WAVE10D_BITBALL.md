# Wave 10D BitBall: Byte-Indexed 256-Entry LUT Ternary GEMV

This wave replaces the per-element unpacking path in `src/wubu_bitball.c` with
a byte-indexed lookup-table GEMV/GEMM kernel over the contiguous row-major
packed ternary layout. The goal was to turn the previously rejected
`two_bit_speedup=0.024346` result into a real speedup over naive dense GEMV at
LLM layer dimensions while preserving exact ternary parity.

## Kernel design

- **Packed format unchanged**: two-bit packs 4 trits per byte (base-4 digit
  order, invalid code `3` treated as neutral); base-3 packs 5 trits per byte
  (243 valid byte values). Both stay row-major contiguous, so the packed
  matrix is scanned linearly per row.
- **Byte-indexed 256-entry LUT**: for every column block, the kernel
  precomputes `table[256]` where `table[byte]` is the dot product of the
  block's trits (decoded from that byte at the block's offset) with the
  corresponding activations. Each row is then one byte load plus one table
  load and one add per 4 or 5 weights - no per-element branch, unpack, or
  multiply in the inner loop.
- **DP table construction**: tables are filled by ternary/base-4 dynamic
  programming (3 + 9 + 27 + 81 + 243 updates for base-3, 4 + 16 + 64 + 256
  for two-bit) instead of `% 3` / `/ 3` per entry, removing the division-bound
  table build that caused the original regression.
- **Group-boundary safe**: blocks split at group boundaries and honour the
  configured `cfg.lut_trits` (1..5) width cap; the remainder of the byte is
  zero-weighted in the table. Scales are applied once per group per row.
- **Aligned fast path**: when the plan is linear (`blocks[i].byte_col == i`,
  the common single-group case), the inner loop indexes `row_packed` directly
  with 4 independent accumulators to break dependency chains.
- **Config-driven**: `lut_trits`, `group_size`, `encoding`, shape, and scales
  all come from `WuBuBitBallCfg` / the matrix. No global constants, no version
  suffixes.

## BEFORE vs AFTER

Previously rejected run (tiny 24x60 bundled microbenchmark, two-bit):
`two_bit_speedup=0.024346` (reproduced locally as `0.024848`, i.e. ~40x
slower than dense).

Measured under `gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude` with the
same `wubu_bitball_benchmark` harness (`matrix->shadow` dense baseline vs
`wubu_bitball_gemv_lut`):

| Shape | Encoding | BEFORE speedup | AFTER speedup | Parity max abs | Memory compression vs FP32 (4 B/w) | Bits/weight |
|---|---|---:|---:|---:|---:|---:|
| 1024x1024 | base-3 | 1.21x | **4.56x** | 3.20e-14 | **19.23x** | 1.602 |
| 1024x1024 | two-bit | 0.37x | **3.66x** | 3.91e-14 | **15.52x** | 2.000 |
| 2048x2048 | base-3 | - | **5.46x** | 6.75e-14 | **19.60x** | 1.602 |
| 2048x2048 | two-bit | - | **4.45x** | 7.46e-14 | **15.75x** | 2.000 |

`BEFORE speedup` at 1024x1024 is measured with the original kernel
(reconstructed from the rejected code) on the same machine and harness; the
previously reported `0.024x` figure came from the 24x60 microbenchmark where
per-call table construction dominated.

Compression (`report.compression_ratio`, which divides 8-byte double weights by
packed+scale bytes): 38.46x (base-3) and 31.03x (two-bit) at 1024x1024;
39.20x and 31.51x at 2048x2048.

Parity is measured against the scalar dense dequantized reference
(`wubu_bitball_gemv_dense(dequant, ...)`) and stays well below the `1e-5`
requirement.

## Regression coverage

`tests/test_bitball.c` adds `test_llm_layer_gemv_benchmark`, which builds a
1024x1024 layer for both encodings and asserts:

- `parity_max_abs < 1e-5` against the scalar ternary reference;
- memory compression `>= 4x` against a 4-byte FP32 footprint;
- `speedup >= 2.0x` under `#ifndef __SANITIZE_ADDRESS__` (two-bit and base-3).

The test is wired into `make test` (`test_bitball`) and `make san`
(`test_bitball_san`).

## Verification

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_bitball.c tests/test_bitball.c -lm -o /tmp/test_bitball
/tmp/test_bitball
```

Result: `BitBall tests complete: 489 passed, 0 failed` (474 original
assertions + 15 new benchmark assertions), zero warnings.

```bash
gcc -std=c11 -O1 -g -fsanitize=address,undefined,leak \
  -Wall -Wextra -Werror -Iinclude \
  src/wubu_bitball.c tests/test_bitball.c -lm -o /tmp/test_bitball_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 /tmp/test_bitball_san
```

Result: `BitBall tests complete: 487 passed, 0 failed` (the two timing
assertions are compiled out under ASan), 0 ASan findings, 0 UBSan findings,
0 leaks.

Full gates (this worktree):

- `make clean && make -j4 all && make -j4 fast` - 0 warnings
- `make -j4 test` - 100% pass (including `test_bitball`)
- `make -j4 san` - 100% pass (ASan+UBSan+LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` - 15/15 PASS
