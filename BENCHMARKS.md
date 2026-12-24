# WuBuPreTrain v3 — CPU Standard Benchmarks

All measurements below were directly observed on this **4-core Intel Xeon CPU** (AVX2, FMA, F16C, AVX-512F; 48 KiB L1d/core, 2 MiB L2/core, 320 MiB L3) with zero GPU and zero external dependencies beyond `-lm -lpthread`.

## Reproducing All Results

```bash
# 1. Fetch Karpathy's canonical TinyShakespeare (1,115,394 bytes, gitignored under data/)
make data

# 2. Strict portable C11 build + 452 unit/gradient/benchmark tests + ASan/UBSan
make clean && make all && make test && make san

# 3. Native AVX2+FMA build + full v3 standard benchmark suite
make fast && make bench

# 4. 3x3 Space x Compute-Tier matrix (Tiny 32 KB / Mid 128 KB / Elastic 4-Core Hive)
./wubu_pretrain_fast --demo
```

---

## 1. WaefreBeorn Primitives Integrated in v3

Every optimizer and geometric primitive in v3 is ported directly from WaefreBeorn's own `WuBuMath` repository (`/workspace/wubu-proof/WuBuMath`):

| Primitive | Source in `WuBuMath` | Role in `WuBuPreTrain v3` |
|---|---|---|
| **Holographic Gradient Decomposition** (`g = q·2π + r`, `q ∈ Z`, `r ∈ (-π, π]`) | `lean/WubuProofs/HolographicOptimizer.lean` | `WuBuHoloGrad` in `src/wubu_opt.c` — lossless gradient accumulation without catastrophic cancellation (`< 1e-11` conservation error) |
| **Conformal-Aware Hyperbolic Gradient Clipping** (`||g_R||_x = ||g_E||_E / λ_x`) | `src/math/wubu_hclip.c` | `wubu_hclip_tangent` in `src/wubu_opt.c` — prevents boundary explosion in tangent space |
| **Linear Warmup + Cosine Annealing LR** | `src/train/wubu_lr_schedule.c` | `wubu_lr_warmup_cosine` in `src/wubu_opt.c` — shared identically by both WuBu and Euclidean baselines |
| **Riemannian Adam + Parallel Transport** | `src/train/wubu_riemannian_adam.c`, `src/math/wubu_parallel_transport.c` | `wubu_radam_step` + exact closed-form Thomas gyration `gyr[y, -x]` in `src/wubu_space.c` |
| **Multi-Head Product-of-Poincaré-Balls** (`16 × B_c^4`) | `src/math/wubu_poincare_gqa.c` | Multi-scale hyperbolic state in `src/wubu_bench.c` — avoids isotropic radial collapse while preserving exact parameter parity |

---

## 2. CPU Engine Speedup (v3 Persistent Hive + AVX2+FMA 4×8 Microkernel)

- **GEMM Microkernel (`src/wubu_tiling.c`, 48 KiB L1 tile budget, single-threaded)**:
  - Portable C11 4×4 register-blocked (`-O2`): **6.00 GFLOPS** (`256³` Z-order), **6.05 GFLOPS** (`512³` Row-Major)
  - AVX2+FMA 4×8 register-blocked (`make fast`, `-O3 -march=native`): **53.16 GFLOPS** (`256³`), **54.10 GFLOPS** (`512³` Z-order) — **8.9× speedup**!
- **Persistent `pthread` Worker Pool (`src/wubu_hive.c`)**:
  - Eliminates per-step `pthread_create` / `pthread_join` overhead via a reusable condvar epoch barrier while preserving `WuBuHiveStore` stable-address slots, generation counters, and O(1) live elastic worker drop/join.
  - 4-core TinyShakespeare training throughput: **182k tok/s** (portable `-O2`) → **441k–610k tok/s** (`make fast` AVX2+FMA).

---

## 3. Standard Benchmark 1 — Balanced Binary Tree Hierarchy (Nickel & Kiela 2017 / Sala et al. 2018)

- **Task**: Embed a canonical balanced binary tree of depth 6 (**127 nodes**, 126 edges, **8,001 node pairs**, exact BFS shortest-path distances `d_T(u, v)`) minimizing average squared relative distortion `mean((d_model / d_T - 1)^2)` for 350 steps with identical Warmup-Cosine Adam.
- **Models**: WuBu Poincaré Ball `B_c^d` (exact `exp_0` tangent pullback + learnable curvature `c`) vs Parameter-Matched Euclidean `R^d` (**exact same `127 × d` coordinate parameters**).

| Dimension | Exact Params | Model | Avg Distortion `D_avg` (↓) | mAP (↑) | Spearman `ρ` (↑) | CPU Time |
|---|---:|---|---:|---:|---:|---:|
| `d = 2` | 254 | **WuBu Poincaré (`c = 1.080`)** | **0.2064** | **0.8797** | **0.6763** | 70.0 ms |
| `d = 2` | 254 | Euclidean (matched) | 0.2842 | 0.4211 | 0.4893 | 13.4 ms |
| `d = 4` | 508 | **WuBu Poincaré (`c = 0.543`)** | **0.0263** | **1.0000** | **0.9932** | 75.4 ms |
| `d = 4` | 508 | Euclidean (matched) | 0.1428 | 0.8386 | 0.8607 | 15.8 ms |

**Key takeaway**: At **508 total parameters (`d = 4`)**, WuBu Poincaré achieves **perfect `mAP = 1.0000`**, **`Spearman = 0.9932`**, and **5.42× lower average distortion** (`2.63%` vs `14.28%`) than a parameter-matched Euclidean embedding in **75.4 ms on CPU**.

---

## 4. Standard Benchmark 2 — Canonical TinyShakespeare (Karpathy `input.txt`, 90/10 Split)

- **Dataset**: Karpathy's canonical `tinyshakespeare/input.txt` (**1,115,394 bytes**, 65-character vocabulary; exact **90% train = 1,003,854 bytes / 10% held-out val = 111,540 bytes**).
- **Protocol**: Multi-step character sequence modeling (context `T = 16`, hidden `H = 64`, 1,500 steps × 64 sequences = **1.536M tokens**, 4-core persistent `WuBuComputeHive`, identical Warmup-Cosine AdamW).
- **Exact Parameter Parity**: **12,609 parameters** for both models.

| Model | Exact Params | Held-Out Val Loss (↓) | Val BPC (↓) | Val PPL (↓) | CPU Throughput | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| **WuBu `16 × B_c^4` Nested Poincaré SSM** | 12,609 | **1.9920** | **2.8739** | **7.33** | 441,483 tok/s | 3.48 s |
| Euclidean `tanh` SSM (matched) | 12,609 | 1.9972 | 2.8813 | 7.37 | 464,663 tok/s | 3.31 s |

Live sampled continuation from the 12.6K-parameter CPU-trained WuBu model (`T = 0.72`):
```text
ROMEO: I thou too them sincasious mord worthion and my dreadtes ous how the nopatile this hard to
```

---

## 5. 3×3 Space × Compute-Tier Matrix (`./wubu_pretrain_fast --demo`)

| Space | Compute Tier | Params | Working RAM / Budget | Metric (Held-Out Val) | CPU Time |
|---|---|---:|---|---|---:|
| **Space A: Shakespeare** | Tiny (1W, 32 KB, f16-reg) | 5,558 | 28,800 B / 32,768 B [OK] | Val PPL 35.91 → **28.38** | 322.8 ms |
| **Space A: Shakespeare** | Mid (2W, 128 KB, Z-order) | 5,558 | 109,344 B / 131,072 B [OK] | Val PPL 35.91 → **28.36** | 21.5 ms |
| **Space A: Shakespeare** | Hive (4W, 256 KB, Elastic) | 5,558 | 121,344 B / 262,144 B [OK] | Val PPL 35.91 → **28.36** | 22.1 ms |
| **Space B: Goku 2D AE** | Tiny (1W, 32 KB, f16-reg) | 13,746 | 26,688 B / 32,768 B [OK] | Val PSNR 8.47 → **11.74 dB** | 182.1 ms |
| **Space B: Goku 2D AE** | Mid (2W, 128 KB, Z-order) | 13,746 | 67,200 B / 131,072 B [OK] | Val PSNR 8.47 → **11.74 dB** | 13.5 ms |
| **Space B: Goku 2D AE** | Hive (4W, 256 KB, Elastic) | 13,746 | 52,992 B / 262,144 B [OK] | Val PSNR 8.47 → **11.74 dB** | 18.0 ms |
| **Space C: Cross-Modal** | Tiny (1W, 32 KB, f16-reg) | 6,966 | 31,736 B / 32,768 B [OK] | Val Loss 4.124 → **3.649** (-11.5%) | 218.6 ms |
| **Space C: Cross-Modal** | Mid (2W, 128 KB, Z-order) | 6,966 | 100,608 B / 131,072 B [OK] | Val Loss 4.124 → **3.648** (-11.5%) | 13.4 ms |
| **Space C: Cross-Modal** | Hive (4W, 256 KB, Elastic) | 6,966 | 71,424 B / 262,144 B [OK] | Val Loss 4.124 → **3.648** (-11.5%) | 12.5 ms |
