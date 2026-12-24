# ~ WuBuPreTrain ~ v2 (Plato's Key)

**Pretraining all `~ WuBu ~` spaces under any compute budget by unifying `WuBuRegister`, `WuBuTiling`, `WuBuSpace`, and `WuBuHive` as four scales of nested data transformation — grounded directly in `WuBuMath`.**

See [GAPS_FIXED.md](GAPS_FIXED.md) for the full v1 -> v2 engineering & mathematical audit.

---

## The 4-Level Plato's Key Isomorphism (`y = T_up( F_local( T_down(x) ) )`)

| Scale | Module | Grounded Repo | Key v2 Mechanics | Verification Gate |
|---|---|---|---|---|
| **Level 0** | `WuBuRegister` | [wubu-register-stacking](https://github.com/waefrebeorn/wubu-register-stacking) | Pure-integer bit-exact f16<->f32, 4x f16 & 8x int8/uint8 in uint64_t, `WuBuPackedMatrixF16`, 16-cell slot alignment | 65,536/65,536 f16 round-trip, 2x byte savings |
| **Level 1** | `WuBuTiling` | [WuBuTiling](https://github.com/waefrebeorn/WuBuTiling) + `wb_budget.h` | Quadtree Z-order & row-major tiled GEMM, `WuBuNamedBudget`, micro-batch activation checkpointing | < 1e-5 vs untiled ref; peak working RAM strictly <= budget |
| **Level 2** | `WuBuSpace` | [WuBuMath](https://github.com/waefrebeorn/WuBuMath) | Exact non-origin exp_x/log_x, closed-form Thomas gyration, parallel transport, Einstein midpoint, Mobius matvec & bias, Cayley SO(d) rotation, learnable curvatures c_i, Riemannian Adam | All axioms < 1e-12; ALL central FD grad checks < 1e-6; ||R^T R - I||_F ~ 2e-15 |
| **Level 3** | `WuBuHive` | [WuBuHIVE](https://github.com/waefrebeorn/WuBuHIVE) | Linked block + skipfield + freelist + slot generation counters, O(1) elastic mid-training worker drop/join (W=4->3->4), Einstein sync, FNV-1a checksummed checkpoints | 0 pointer relocations; exact W=1 vs W=4 determinism |

---

## Build & Verification

```sh
make          # gcc -std=c11 -O2 -Wall -Wextra -Werror (-lm -lpthread, zero 3rd-party deps)
make test     # 443 passed, 0 failed (includes central FD gradient proofs on all hyperbolic/SO(d) ops)
make san      # 443 passed, 0 failed under -fsanitize=address,undefined (0 leaks, 0 UB)
make demo     # 3 Spaces x 3 Compute Tiers with train + held-out validation splits
```

---

## Observed v2 Results (4-CPU Linux Box)

| Space | Tier | Working RAM / Budget | Train Loss | Val Loss | Val Metric | Shell 0 / Shell 1 mean c*||x||^2 | Curvatures c0 -> c0', c1 -> c1' | ||R^T R - I||_F | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Space A: Shakespeare** | Tiny (1W, 32KB, f16-reg) | 28,800 / 32,768 B | 3.5831 -> 1.6180 | 3.5810 -> 3.3458 | PPL 35.91 -> 28.38 | 0.292 / 0.764 | 0.618->0.652, 1.000->0.876 | 2.11e-15 | 488.4 ms |
| **Space A: Shakespeare** | Mid (2W, 128KB, Z-order) | 109,344 / 131,072 B | 3.5831 -> 1.6174 | 3.5810 -> 3.3449 | PPL 35.91 -> 28.36 | 0.292 / 0.765 | 0.618->0.652, 1.000->0.876 | 2.90e-15 | 51.3 ms |
| **Space A: Shakespeare** | Hive (4W, 256KB, Elastic) | 121,344 / 262,144 B | 3.5831 -> 1.6174 | 3.5810 -> 3.3449 | PPL 35.91 -> 28.36 | 0.292 / 0.765 | 0.618->0.652, 1.000->0.876 | 2.32e-15 | 34.6 ms |
| **Space B: Goku 2D** | Tiny (1W, 32KB, f16-reg) | 26,688 / 32,768 B | 0.14095 -> 0.06679 | 0.14238 -> 0.06697 | PSNR 8.47 -> 11.74 dB | 0.002 / 0.006 | 0.618->0.564, 1.000->0.875 | 2.51e-15 | 273.4 ms |
| **Space B: Goku 2D** | Mid (2W, 128KB, Z-order) | 67,200 / 131,072 B | 0.14095 -> 0.06679 | 0.14238 -> 0.06697 | PSNR 8.47 -> 11.74 dB | 0.002 / 0.006 | 0.618->0.564, 1.000->0.875 | 3.64e-15 | 28.2 ms |
| **Space B: Goku 2D** | Hive (4W, 256KB, Elastic) | 52,992 / 262,144 B | 0.14095 -> 0.06679 | 0.14238 -> 0.06697 | PSNR 8.47 -> 11.74 dB | 0.002 / 0.006 | 0.618->0.564, 1.000->0.875 | 2.99e-15 | 26.6 ms |
| **Space C: Joint** | Tiny (1W, 32KB, f16-reg) | 31,736 / 32,768 B | 4.1151 -> 2.2429 | 4.1244 -> 3.6488 | 11.5% val drop | 0.187 / 0.531 | 0.618->0.596, 1.000->0.882 | 2.99e-15 | 321.4 ms |
| **Space C: Joint** | Mid (2W, 128KB, Z-order) | 100,608 / 131,072 B | 4.1151 -> 2.2425 | 4.1244 -> 3.6483 | 11.5% val drop | 0.188 / 0.532 | 0.618->0.596, 1.000->0.882 | 2.76e-15 | 27.6 ms |
| **Space C: Joint** | Hive (4W, 256KB, Elastic) | 71,424 / 262,144 B | 4.1151 -> 2.2425 | 4.1244 -> 3.6483 | 11.5% val drop | 0.188 / 0.532 | 0.618->0.596, 1.000->0.882 | 2.80e-15 | 21.9 ms |
