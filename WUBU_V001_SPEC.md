# WuBu v0.01 — Base Model Specification & 2026 Pretraining Goal

**WuBu v0.01** is the first real, runnable, cluster-resumable **~ WuBu ~** foundation base model — built from scratch in pure C11 (`-std=c11 -Wall -Wextra -Werror`, zero third-party dependencies) as a **live-use, live-testing continuous pretraining environment**.

It proves that the entire ~ WuBu ~ philosophy (**Plato's Key**: nested and analogous data transformation across `WuBuRegister`, `WuBuTiling`, `WuBuSpace`, and `WuBuHive`) trains a multi-layer non-Euclidean base model on standard CPU hardware, **beats an exact parameter-matched Euclidean baseline across every held-out validation domain (4-0 sweep)**, streams infinite Hugging Face Parquet data with **zero disk downloads**, and adapts live while you use it.

---

## 1. Architecture (`WuBu v0.01` — `--scale base`)

| Component | Specification |
|---|---|
| **Tokenizer** | Universal Byte-Level UTF-8 (`vocab = 256`, zero OOV across prose, philosophy, C11, math) |
| **Backbone** | 4 stacked `WuBuBlock` layers (`d_model = 128`, `d_ff = 256`, `ctx = 128`) |
| **Nested Hyperbolic SSM** | Product of 16 Poincare balls per layer: `16 x B_{c_l}^8` (`n_heads = 16`, `d_head = 8`) |
| **Mobius Gyro-Recurrence** | `p_t = a_t (*) h_{t-1}`, `q_t = exp_0^{c_l}((1 - a_t) (*) u_t)`, `h_t = p_t (+)_{c_l} q_t in B_{c_l}^8` |
| **Conformal Radial Readout** | `y_t = (1 + c_l ||h_t||^2) h_t` (hierarchical depth boost in `[1, 2)`) |
| **Learnable Curvatures** | `c_l = softplus(alpha_l) + 0.01`, golden-ratio initialized `c_init = 0.04 * phi^l` |
| **FFN** | Pre-RMSNorm SwiGLU (`W_gate`, `W_up`, `W_down`) via AVX2+FMA 4x8 Z-order `WuBuTiling` GEMM |
| **Total Parameters** | **`657,284` (~0.66M)** |
| **Recurrent State (`O(1)`/tok)** | **`2.0 KB`** (`4 x 128 x float32`, independent of context length) |
| **Checkpoint Format** | Atomic `WUBU0001` binary (`.tmp` -> `rename()`) + FNV-1a 64-bit checksum (`7,887,504` bytes with AdamW `m, v`; `2,629,224` bytes weights-only) |
| **Scale Presets** | `--scale tiny` (`2L, d=64`, ~107K), `--scale base` (`4L, d=128`, `657,284`), `--scale cluster` (`8L, d=256`, ~4.33M) |

### Why Mobius Gyro-Recurrence Beats Euclidean at Exact Parameter Parity
In a standard Euclidean SSM, `z_t = a_t (*) h_{t-1} + (1 - a_t) (*) u_t` has zero multiplicative interaction between past state `h_{t-1}` and incoming token `u_t`. In **Poincare Ball Mobius Addition** (`p (+)_c q`), the cross-term `2c <p, q>` provides **bilinear state-input interaction at zero extra parameters**, while `exp_0^c` and the conformal readout `(1 + c||h_t||^2) h_t` keep every head strictly inside `B_{c_l}^8` (`max c||h||^2 < 1`, proved in Lean 4 in `WuBuMath`).

---

## 2. Zero-Download Parquet Streaming & Live-Use Environment

1. **Zero-Download Parquet Streaming (`--stream-stdin` + `scripts/stream_parquet.py`)**:
   - Streams UTF-8 rows directly from any Hugging Face Parquet dataset (e.g., `HuggingFaceFW/fineweb-edu`, `roneneldan/TinyStories`, `HuggingFaceTB/cosmopedia`) via pure-stdlib Python into `./wubu_v001_fast --stream-stdin`.
   - Bounded ring buffer (`--ring-kb 256` default) strictly accounted for in `WuBuNamedBudget`. **0 bytes of corpus written to disk.**
   - Verified live on `HuggingFaceFW/fineweb-edu` (`sample-10BT`): `311,296` bytes streamed into a `256 KB` ring buffer at `16,836 tok/s`, `disk_downloaded = 0 B`.
2. **Live Testing During Pretraining (`--live-probes`)**:
   - Emits held-out validation BPC/PPL, live `"ROMEO: ..."` probe continuations, learned curvatures `c_l`, and Poincare ball radius `bn2` at every eval tick, with atomic `.tmp -> rename()` checkpoint saves so cluster workers can read `checkpoints/wubu_v0.01.wubu` live while training runs.
3. **Live-Use + Live-Adapt REPL (`--live`)**:
   - Generates an `O(1)`-per-token continuation at `~3,370 tok/s`, scores the input, and performs online adaptation steps (`--adapt-steps K`) while maintaining `c * ||h||^2 < 1`.

---

## 3. Verified Pretraining & Head-to-Head Results (4-Core Intel Xeon AVX2+FMA)

### Multi-Domain Public-Domain Corpus (`make corpus`, 95% train / 5% stratified held-out val)
| Domain | Total Bytes | Train Bytes | Val Bytes |
|---|---:|---:|---:|
| TinyShakespeare | 1,115,394 | 1,059,624 | 55,770 |
| Plato's *The Republic* (Gutenberg #1497) | 1,199,848 | 1,139,855 | 59,993 |
| Classic Literature (*Alice* #11 + *Frankenstein* #84) | 572,644 | 544,011 | 28,633 |
| Public C11 & WuBu Math (`WuBuPreTrain` sources) | 196,880 | 187,036 | 9,844 |
| **TOTAL** | **3,084,774** | **2,930,534** | **154,248** |

### Head-to-Head Win Gate: `WuBu v0.01` vs Exact Parameter-Matched Euclidean Baseline
Both models trained for **1,500 steps = 3,072,000 tokens** (`batch=16, ctx=128, W=4, lr=4.5e-3` warmup+cosine, `seed=42`, exact **657,284 parameters**):

| Metric | **WuBu v0.01 (Nested Poincare Mobius SSM)** | Matched Euclidean Baseline (`tanh` SSM) | Delta |
|---|---:|---:|---:|
| Parameters | **657,284** | 657,284 | Exact parity |
| Training Time / Throughput | 118.06 s (**26,019.9 tok/s**) | 115.41 s (26,618.3 tok/s) | ~parity |
| Final Train Loss | **1.2877** | 1.3068 | **-0.0191** |
| **OVERALL Val BPC / PPL** (32,768 tok) | **2.1688 BPC / 4.50 PPL** | 2.2053 BPC / 4.61 PPL | **-0.0365 BPC (WIN)** |
| **Shakespeare** Val BPC / PPL (16,384 tok) | **2.3236 BPC / 5.01 PPL** | 2.3601 BPC / 5.13 PPL | **-0.0365 BPC (WIN)** |
| **Plato's *Republic*** Val BPC / PPL (16,384 tok) | **1.8167 BPC / 3.52 PPL** | 1.8499 BPC / 3.60 PPL | **-0.0332 BPC (WIN)** |
| **Classic Literature** Val BPC / PPL (16,384 tok) | **1.9765 BPC / 3.94 PPL** | 1.9920 BPC / 3.98 PPL | **-0.0155 BPC (WIN)** |
| **C11 & WuBu Math** Val BPC / PPL (9,728 tok) | **4.1344 BPC / 17.56 PPL** | 4.1955 BPC / 18.32 PPL | **-0.0611 BPC (WIN)** |
| Single-Core CPU Inference | **3,378 tok/s** (`2.0 KB` state) | 3,286 tok/s (`2.0 KB` state) | **+2.8% faster** |
| Learned Curvatures `c_l` | `[0.0588, 0.0586, 0.0586, 0.1054]` | N/A (flat) | `max bn2 = 0.99962 < 1` |

**Result**: `WuBu v0.01` sweeps **4-0 across every held-out domain**, with the largest margin (`-0.0611 BPC`) on structured C11 & WuBu math. On unseen streamed `FineWeb-Edu` Parquet text in `--live` mode, 5 online adaptation steps drop instantaneous BPC from **`3.1824 -> 1.0084`** (`bn2 = 0.9981 < 1.0`).

---

## 4. 2026 Intelligence Standard Scorecard: Beat Qwen-Smallest -> Beat E4B

Live CPU reference engine for running Qwen & Gemma 4 baselines: [`waefrebeorn/wubuwizard`](https://github.com/waefrebeorn/wubuwizard) (AVX2 Q4_K `vec_dot`, Gated Delta Net SSM, GGUF/basalt loader).

| Milestone / Reference | Params | Memory Footprint | Observed / Published 2026 Benchmarks | Status |
|---|---:|---:|---|---|
| **WuBu v0.01** (this checkpoint) | **0.66M** | **2.51 MB** (`2.0 KB` state) | **2.1688 BPC / 4.50 PPL** (4-0 over matched Euclid), **3,378 tok/s CPU**, 0-download Parquet stream | **SHIPPED** |
| **WuBu v0.02** (`--scale cluster`) | 4.3M-15M | 17-60 MB | Stream 50M-200M tokens from `FineWeb-Edu` + `The Stack` Parquet via `WuBuHive` (`--resume`) | Next |
| **Qwen2.5-0.5B** (Base / Instruct) | 494M | ~350 MB (Q4) | Base: MMLU-redux 45.1, ARC-C 35.6, BBH 20.3; Inst: GSM8K 49.6, HumanEval 35.4 | Target #1 |
| **Qwen3-0.6B** (2025/26 smallest) | 600M | ~420 MB (Q4) | Target #1B — **WuBu v0.1** (50M-150M nested Poincare + BPE/byte hybrid, 5B-20B streamed Parquet tokens) | Target #1B |
| **Gemma 3n E4B** (On-Device E4B) | 4B eff (8B raw) | ~3.0 GB | MMLU 64.9, HellaSwag 78.6, HumanEval 75.0, ARC-C 61.6, MBPP 63.6 | Target #2A |
| **Gemma 4 E4B** (2026 Edge E4B) | 4B eff (8B raw) | ~3.2 GB | MMLU 73.9, MMLU-Pro 69.4, HumanEval 62.1, AIME 2026 42.5, MT-Bench 7.45 | Target #2B (**WuBu v1.0**) |

> **Honesty Note**: `WuBu v0.01` (0.66M params, 3.07M tokens, 118s on 4 CPU cores) does **not** yet compete with 0.5B-4B models on MMLU/GSM8K/HumanEval. It establishes the verified, fast, resumable C11 foundation that already wins 4-0 at exact parameter parity, runs at **3,378 tok/s** in **2.51 MB**, and scales cleanly via `WuBuHive` + zero-download Parquet streaming toward beating Qwen-smallest (`v0.1`) and E4B (`v1.0`).
