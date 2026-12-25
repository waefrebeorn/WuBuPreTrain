# WuBuPreTrain — Plato's Key + **WuBu v0.01** Base Model (Pure C11)

> **NEW — `WuBu v0.01` atomic manifold + looped recurrence + self-describing `.wubu` format is live!** Our runnable, cluster-resumable, zero-download replay-mixed Parquet-streaming `~ WuBu ~` base model (`659,844` params, 4 atomic golden-ratio shells with `K=4` causal byte-conv, configurable per-shell curvature floors `c_min_l = c_min_base * c_min_ratio^l`, exact Mobius scalar contraction `r (*)c h_{t-1}`, weight-tied looped recurrence `--loops K`, and self-describing KV + named-tensor `.wubu` checkpoints with warm-start partial loading) — achieves **`1.9281 BPC` (`PPL 3.81`)**, beating both the prior `v0.01` baseline (`1.9478 BPC`) and an exact parameter-matched Euclidean baseline (`1.9439 BPC`), holds provable interior ball closure `max_bn2 = 0.75319 < 0.80` across distinct learned curvatures `[0.0697, 0.1308, 0.1815, 0.2678]`, and runs at **`9,348 tok/s`** on a single CPU core.
>
> Full spec & 2026 Beat-Qwen -> Beat-E4B Scorecard: **[WUBU_V001_SPEC.md](WUBU_V001_SPEC.md)** · Hugging Face Model Card: **[MODEL_CARD.md](MODEL_CARD.md)**

```bash
make v001-fast && make corpus
# Train WuBu v0.01 (4.92M tokens in ~196s on 4 AVX2+FMA CPU cores):
./wubu_v001_fast --train data/wubu_v001_train.txt --val data/wubu_v001_val.txt --scale base \
  --steps 2400 --batch 16 --workers 4 --lr 5.0e-3 --live-probes --save checkpoints/wubu_v0.01.wubu --save-opt

# Zero-download infinite-horizon Hugging Face Parquet streaming (0 B downloaded to disk):
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  | ./wubu_v001_fast --stream-stdin --ring-kb 256 --resume checkpoints/wubu_v0.01.wubu \
    --steps 1000 --batch 16 --workers 4 --live-probes --save checkpoints/wubu_v0.01.wubu --save-opt

# Evaluate per-domain BPC/PPL + 2026 Beat-Qwen -> Beat-E4B Scorecard:
./wubu_v001_fast --eval checkpoints/wubu_v0.01.wubu --val data/wubu_v001_val.txt

# Live-use + live-adapt interactive REPL:
./wubu_v001_fast --load checkpoints/wubu_v0.01.wubu --live --adapt-steps 3
```

---

**Plato's Key in Ground-Up C11**: one recursive interface — `y = T_up(F_local(T_down(x)))` — unifying four scales of nested data transformation across CPU registers, L1 cache tiles, nested non-Euclidean hyperbolic manifolds, and an elastic multi-core compute hive.

Zero third-party dependencies. Strictly portable `-std=c11 -O2 -Wall -Wextra -Werror` (`-lm -lpthread`), plus an optional native `make fast` (`-O3 -march=native`) AVX2+FMA fast path.

---

## The Four Scales of Plato's Key

| Level | Module | What It Nest-Transforms | Key v3 Capabilities |
|---:|---|---|---|
| **0** | `WuBuRegister` (`src/wubu_register.c`) | Values ↔ 64-bit registers | Exact IEEE-754 `f16`, `4×16` / `8×8` symmetric & asymmetric group quantization, `WuBuPackedMatrixF16` |
| **1** | `WuBuTiling` (`src/wubu_tiling.c`) | Tensors ↔ L1 cache tiles | Quadtree Z-order & Row-Major tiling, **4×8 AVX2+FMA** + portable **4×4 C11** GEMM microkernels (**54.1 GFLOPS** single-core), `WuBuNamedBudget` |
| **2** | `WuBuSpace` (`src/wubu_space.c`) | Representations ↔ Nested Poincaré Balls `B_{c_i}^{d_i}` | Exact `WuBuMath` geometry: closed-form Thomas gyration, non-origin `exp_x`/`log_x`, parallel transport, Klein-Poincaré Einstein midpoint, Cayley `SO(d)` rotations (`||R^T R - I||_F ~ 2e-15`), learnable curvatures, Riemannian Adam |
| **3** | `WuBuHive` (`src/wubu_hive.c`) | Compute ↔ Multi-core workers | **Persistent `pthread` worker pool** (condvar epoch barrier), stable-address `WuBuHiveStore` with generation counters, O(1) live elastic worker drop/join, checkpointing |
| **Opt** | `WuBuOpt` (`src/wubu_opt.c`) | Gradients & schedules | WaefreBeorn's `WuBuMath` primitives: `WuBuHoloGrad` (`g = q·2π + r`), conformal hyperbolic tangent clipping `wubu_hclip_tangent`, linear warmup + cosine LR `wubu_lr_warmup_cosine` |

---

## Headline CPU Benchmark Results (v3)

Full methodology and tables in [`BENCHMARKS.md`](BENCHMARKS.md).

- **Single-Core CPU GEMM (`WuBuTiling`)**: **54.10 GFLOPS** (`AVX2+FMA 4×8`, `512³` Z-order) — **8.9×** faster than portable C11 4×4 (`6.05 GFLOPS`).
- **Balanced Binary Tree Hierarchy (Nickel & Kiela 2017 / Sala 2018, 127 nodes, 8,001 pairs, `d = 4`, 508 exact params)**:
  - **WuBu Poincaré (`c = 0.543`)**: **`D_avg = 0.0263`**, **`mAP = 1.0000` (perfect)**, **`Spearman = 0.9932`** (75.4 ms on CPU)
  - Parameter-Matched Euclidean: `D_avg = 0.1428`, `mAP = 0.8386`, `Spearman = 0.8607`
  - **5.42× lower average distortion** at the exact same parameter count!
- **Canonical TinyShakespeare (Karpathy `input.txt`, 1,115,394 bytes, 90/10 split, 4-core persistent hive, 12,609 exact params)**:
  - **WuBu `16 × B_c^4` Nested Poincaré SSM**: **`val_loss = 1.9920`**, **`val_BPC = 2.8739`**, **`val_PPL = 7.33`** at **441,483 tok/s** (3.48 s for 1.536M tokens on CPU)
  - Parameter-Matched Euclidean SSM: `val_loss = 1.9972`, `val_BPC = 2.8813`, `val_PPL = 7.37`
- **Verification**: **452 / 452 tests passing** under both `make test` (`-std=c11 -O2 -Wall -Wextra -Werror`) and `make san` (ASan + UBSan: 0 leaks, 0 UB), including central finite-difference gradient checks `< 1e-6`.

---

## Quick Start

```bash
make all && make test        # Strict portable C11 build + 452 tests
make san                     # AddressSanitizer + UndefinedBehaviorSanitizer
make data                    # Fetch Karpathy's canonical tinyshakespeare.txt (gitignored)
make fast && make bench      # Native AVX2+FMA build + full standard benchmark suite
./wubu_pretrain_fast --demo  # 3 Spaces x 3 Compute Tiers (Tiny 32KB / Mid / 4-Core Hive)
```

See [`GAPS_FIXED.md`](GAPS_FIXED.md) for the v1→v2 mathematical audit trail and [`BENCHMARKS.md`](BENCHMARKS.md) for all v3 benchmark protocols and observed numbers.
