# ~ WuBuPreTrain ~ (Plato's Key)

**Pretraining all `~ WuBu ~` spaces under any compute budget by unifying `WuBuRegister`, `WuBuTiling`, `WuBuSpace`, and `WuBuHive` as four scales of the exact same mathematical analogy: nested data transformation.**

> *"if you have caught on ~ WuBu ~ is a philosophy of nested and analogous data transformation"* — WaefreBeorn

---

## The Plato's Key Thesis

Every scale of computation — from 16-bit scalar lanes packed inside a 64-bit CPU register, to cache-bounded matrix tiles, to golden-ratio nested Poincare balls, to multi-worker compute hives — obeys the **exact same structural morphism** (`include/wubu_plato_key.h`):

```
y = T_up( F_local( T_down(x) ) )
```

- **`T_down` (`pack` / `embed`)**: maps an outer representation into a bounded inner cell.
- **`F_local` (`step`)**: executes the local transformation strictly inside the inner cell's memory or geometric budget.
- **`T_up` (`unpack` / `lift`)**: lifts or accumulates the inner result back to the outer scale while preserving the scale invariant (`c_i * s_i^2 = 1` and `active_bytes <= budget_bytes`).

### The 4-Level Isomorphism

| Scale | Module | Grounded Repo | T_down (Pack / Embed) | F_local (Inner Step) | T_up (Unpack / Lift) | Budget / Invariant |
|---|---|---|---|---|---|---|
| **Level 0** | `WuBuRegister` | [wubu-register-stacking](https://github.com/waefrebeorn/wubu-register-stacking) | Pure-integer bit-exact f32 -> 4x f16 or 8x int8 into uint64_t | Zero-heap lane-wise dot / scale inside register lanes | Bit-exact 4x f16 -> f32 or dequantized f32 | 8 B/reg; 65,536/65,536 exhaustive f16 round-trip |
| **Level 1** | `WuBuTiling` | [WuBuTiling](https://github.com/waefrebeorn/WuBuTiling) | Slice (M, N, K) into (mt, nt, kt) tiles inside scratch RAM | Quadtree **Z-order** or **row-major** inner tile GEMM (optionally f16-register backed) | Exact gradient/output accumulation back to C[M x N] | scratch_bytes <= max_scratch_bytes (e.g. 16 KB) |
| **Level 2** | `WuBuSpace` | [WuBuMath](https://github.com/waefrebeorn/WuBuMath) / [wubu-nesting-gift](https://github.com/waefrebeorn/wubu-nesting-gift) | exp_0^{c_0}(v) into Poincare ball B_{c_0}^{d_0} | Golden-ratio isometric shell transitions T_{i->j} (c_i = phi^(i-2), c_i*s_i^2 = 1) + Mobius bias + Riemannian SGD | log_0^{c_K}(p) back to tangent space | Strict ball closure c*||x||^2 < 1; scaled isometry < 1e-12 |
| **Level 3** | `WuBuHive` | [WuBuHIVE](https://github.com/waefrebeorn/WuBuHIVE) | Host worker cells in stable-address block+skipfield+freelist store; shard batch across W pthreads | Parallel tiled, register-packed local forward/backward passes | Deterministic ordered 0..W-1 gradient average + hyperbolic Frechet mean + checksummed checkpoint | Reproducible across W = 1, 2, 4, ...; O(1) emit/drop |

---

## Pure Ground-Up C11

- **Standard**: `-std=c11 -O2 -Wall -Wextra -Werror`
- **Dependencies**: Zero third-party libraries — only standard C11, `-lm`, and POSIX `-lpthread`.
- **Self-contained**: Embedded public-domain Shakespeare corpus (Space A) and procedural 16x16 2D visual sprites (Space B — homage to WaefreBeorn's original Goku encoder-decoder proof).

### Build & Run

```sh
make          # builds wubu_pretrain and test_wubu_pretrain
make test     # runs 354 verification checks across all 4 levels + 3 spaces x 3 tiers
make san      # builds and runs test suite under -fsanitize=address,undefined
make demo     # runs the full 3-Space x 3-Compute-Tier pretraining benchmark
```

CLI options:

```sh
./wubu_pretrain --demo
./wubu_pretrain --space shakespeare --tier tiny
./wubu_pretrain --space goku --tier hive --workers 4 --budget-kb 64 --steps 100
./wubu_pretrain --space joint --workers 2 --budget-kb 16 --order zorder --f16
```

---

## Observed Results (4-CPU Linux Box, `gcc -std=c11 -O2`)

All 3 distinct `~ WuBu ~` spaces are pretrained by the **exact same Plato's Key engine** across 3 compute tiers:
- **Tiny-Compute**: 1 worker, **16 KB** hard tile-scratch budget, 4-lane f16 WuBuRegister inner kernels, Z-order tiling.
- **Mid-Compute**: 2 workers, **64 KB** tile-scratch budget, Z-order tiling.
- **Hive-Compute**: 4 workers, **256 KB** tile-scratch budget, full multi-worker WuBuHive synchronization.

| WuBu Space | Tier | Params | Peak Tile Scratch / Untiled | Loss (init -> final) | Space Metric | max(c*||x||^2) | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **Space A: Shakespeare Sequence** | Tiny (1W, 16KB, f16-reg) | 11,124 | **14,544 B** / 211,968 B (**14.6x**) | 3.5864 -> 1.3295 | Perplexity 36.10 -> 3.78 | 0.9980 | 1731.1 ms |
| **Space A: Shakespeare Sequence** | Mid (2W, 64KB, Z-order) | 11,124 | **55,296 B** / 119,808 B (**2.2x**) | 3.5864 -> 1.3295 | Perplexity 36.10 -> 3.78 | 0.9980 | 106.6 ms |
| **Space A: Shakespeare Sequence** | Hive (4W, 256KB, Swarm) | 11,124 | 73,728 B / 73,728 B | 3.5864 -> 1.3295 | Perplexity 36.10 -> 3.78 | 0.9980 | 55.4 ms |
| **Space B: Goku 2D Autoencoder** | Tiny (1W, 16KB, f16-reg) | 21,872 | **15,360 B** / 68,608 B (**4.5x**) | 0.13923 -> 0.02805 | PSNR 8.56 -> 15.52 dB | 0.9980 | 350.3 ms |
| **Space B: Goku 2D Autoencoder** | Mid (2W, 64KB, Z-order) | 21,872 | 58,880 B / 58,880 B | 0.13923 -> 0.02805 | PSNR 8.56 -> 15.52 dB | 0.9980 | 28.4 ms |
| **Space B: Goku 2D Autoencoder** | Hive (4W, 256KB, Swarm) | 21,872 | 54,016 B / 54,016 B | 0.13923 -> 0.02805 | PSNR 8.56 -> 15.52 dB | 0.9980 | 25.3 ms |
| **Space C: Cross-Modal Joint** | Tiny (1W, 16KB, f16-reg) | 13,876 | **15,840 B** / 96,768 B (**6.1x**) | 4.1103 -> 1.0496 | **74.5% loss drop** | 0.9980 | 960.0 ms |
| **Space C: Cross-Modal Joint** | Mid (2W, 64KB, Z-order) | 13,876 | 61,440 B / 61,440 B | 4.1103 -> 1.0496 | **74.5% loss drop** | 0.9980 | 53.1 ms |
| **Space C: Cross-Modal Joint** | Hive (4W, 256KB, Swarm) | 13,876 | 43,776 B / 43,776 B | 4.1103 -> 1.0496 | **74.5% loss drop** | 0.9980 | 32.3 ms |

- **Exact compute-tier invariance**: Tiny-Compute (16 KB scratch, 1 worker) reaches the **exact same converged loss** as Hive-Compute (4 workers), while Hive-Compute achieves up to **31.2x speedup** on Space A.
- **Verification**: `make test` passes **354/354** checks; `make san` (`-fsanitize=address,undefined`) passes **354/354** checks with 0 leaks and 0 UB.

---

## Repository Layout

```
WuBuPreTrain/
├── Makefile
├── README.md
├── include/
│   ├── wubu_plato_key.h   # Unified 4-scale nesting abstraction (T_down, F_local, T_up, invariants)
│   ├── wubu_register.h    # Level 0: pure-integer f16<->f32, 4x f16 & 8x int8 uint64_t register kernels
│   ├── wubu_tiling.h      # Level 1: quadtree Z-order & row-major memory-budgeted tiled GEMM
│   ├── wubu_space.h       # Level 2: golden-ratio nested Poincare balls, isometries, Riemannian SGD
│   ├── wubu_hive.h        # Level 3: stable-address block+skipfield hive + pthread swarm + checkpoints
│   └── wubu_pretrain.h    # Unified 3-space pretrainer (Shakespeare, Goku 2D, Cross-Modal Joint)
├── src/
│   ├── wubu_plato_key.c
│   ├── wubu_register.c
│   ├── wubu_tiling.c
│   ├── wubu_space.c
│   ├── wubu_hive.c
│   ├── wubu_pretrain.c
│   └── main.c
└── tests/
    └── test_wubu_pretrain.c
```
