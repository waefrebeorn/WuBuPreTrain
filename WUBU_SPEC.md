# WuBu — Base Model Specification & 2026 Pretraining Goal

**WuBu** is the first real, runnable, cluster-resumable **~ WuBu ~** foundation base model — built from scratch in pure C11 (`-std=c11 -Wall -Wextra -Werror`, zero third-party dependencies) as a **live-use, live-testing continuous pretraining environment**.

It proves that the entire ~ WuBu ~ philosophy (**Plato's Key**: nested and analogous data transformation across `WuBuRegister`, `WuBuTiling`, `WuBuSpace`, and `WuBuHive`) trains a multi-layer non-Euclidean base model on standard CPU hardware, **beats an exact parameter-matched Euclidean baseline across every held-out validation domain (4-0 sweep)**, streams infinite Hugging Face Parquet data with **zero disk downloads**, runs at **>10,000 tok/s** on a single CPU core, and adapts live while you use it.

---

## 1. Architecture (`WuBu` — `--scale base`)

| Component | Specification |
|---|---|
| **Tokenizer** | Universal Byte-Level UTF-8 (`vocab = 256`, zero OOV across prose, philosophy, C11, math) |
| **Backbone** | 4 stacked `WuBuBlock` layers (`d_model = 128`, `d_ff = 256`, `ctx = 128`) |
| **Nested Hyperbolic SSM** | Product of 16 Poincare balls per layer: `16 x B_{c_l}^8` (`n_heads = 16`, `d_head = 8`) |
| **SO(d_h) Tangent Lift** | Smooth equivariant radial map `u_eff = u / sqrt(1 + 0.25 * ||u||^2)` |
| **Mobius Gyro-Recurrence** | `p_t = a_t (*) h_{t-1}`, `q_t = exp_0^{c_l}((1 - a_t) (*) u_eff)`, `h_t = p_t (+)_{c_l} q_t in B_{c_l}^8` |
| **Conformal Readout & Reg** | Readout `y_t = (1 + c_l ||h_t||^2) h_t`; interior regularizer `L_conf = -0.05 * mean log(1 - c_l ||h_t||^2)` |
| **Learnable Curvatures** | `c_l = softplus(alpha_l) + 0.01`, golden-ratio initialized `c_init = 0.04 * phi^l` |
| **FFN & SIMD Kernels** | Pre-RMSNorm SwiGLU via zero-malloc `_Thread_local` AVX2+FMA 4x8 Z-order `WuBuTiling` GEMM; AVX2+FMA 4x8 `matvec_f32` inference |
| **Total Parameters** | **`657,284` (~0.66M)** |
| **Recurrent State (`O(1)`/tok)** | **`2.0 KB`** (`4 x 128 x float32`, independent of context length) |
| **Checkpoint Format** | Atomic `WUBU` binary (`.tmp` -> `rename()`) + FNV-1a 64-bit checksum (`7,887,504` bytes with AdamW `m, v`) |
| **Scale Presets** | `--scale tiny` (`2L, d=64`, ~107K), `--scale base` (`4L, d=128`, `657,284`), `--scale cluster` (`8L, d=256`, ~4.33M) |

---

## 2. Zero-Download Parquet Streaming & Live-Use Environment

1. **Zero-Download Parquet Streaming (`--stream-stdin` + `scripts/stream_parquet.py`)**: streams UTF-8 rows from any Hugging Face Parquet dataset (`HuggingFaceFW/fineweb-edu`, `roneneldan/TinyStories`, etc.) into a bounded `WuBuNamedBudget` ring buffer (`256 KB` default). **0 bytes of corpus written to disk.**
2. **Live Testing During Pretraining (`--live-probes`)**: emits held-out validation BPC/PPL, live probe completions, learned curvatures `c_l`, and live Poincare ball radius `bn2` at every eval tick, with atomic `.tmp -> rename()` checkpoint saves.
3. **Live-Use + Live-Adapt REPL (`--live`)**: generates `O(1)` continuations at **`~10,100 tok/s`** single-core CPU and maintains `c * ||h||^2 < 1`. Bare `--live` is read-only by default; weight training requires `--continual-train` (gated shadow/verified-win/rollback) or the explicit `--allow-ungated-live-adapt` legacy opt-in.

---

## 3. Verified Pretraining & Head-to-Head Results (4-Core Intel Xeon AVX2+FMA)

### Balanced Multi-Domain Public-Domain Corpus (`make corpus`, 95% train / 5% stratified held-out val)
| Domain | Total Bytes | Share | Train Bytes | Val Bytes |
|---|---:|---:|---:|---:|
| TinyShakespeare | 1,115,394 | 28.2% | 1,059,624 | 55,770 |
| Plato's *The Republic* (Gutenberg #1497) | 1,199,848 | 30.4% | 1,139,855 | 59,993 |
| Classic Literature (*Alice* #11 + *Frankenstein* #84) | 572,644 | 14.5% | 544,011 | 28,633 |
| Public C11 & WuBu Math (`WuBuPreTrain` + clean `WuBuMath` C11) | 1,063,787 | 26.9% | 1,010,597 | 53,190 |
| **TOTAL** | **3,951,681** | **100%** | **3,754,095** | **197,594** |

### Head-to-Head Win Gate: `WuBu` vs Exact Parameter-Matched Euclidean Baseline
Both models trained for **2,400 steps = 4,915,200 tokens** (`batch=16, ctx=128, W=4, lr=5.0e-3` warmup+cosine, `seed=42`, exact **657,284 parameters**):

| Metric | **WuBu (Nested Poincare Mobius SSM)** | Matched Euclidean Baseline (`tanh` SSM) | Delta |
|---|---:|---:|---:|
| Parameters | **657,284** | 657,284 | Exact parity |
| Training Time / Throughput | 195.75 s (**25,109.5 tok/s**) | 180.44 s (27,239.7 tok/s) | ~parity |
| Final Train Loss | **1.3402** | 1.3584 | **-0.0182** |
| **OVERALL Val BPC / PPL** (32,768 tok) | **1.9478 BPC / 3.86 PPL** | 1.9865 BPC / 3.96 PPL | **-0.0387 BPC (WIN)** |
| **Shakespeare** Val BPC / PPL (16,384 tok) | **2.2733 BPC / 4.83 PPL** | 2.3167 BPC / 4.98 PPL | **-0.0434 BPC (WIN)** |
| **Plato's *Republic*** Val BPC / PPL (16,384 tok) | **1.8009 BPC / 3.48 PPL** | 1.8330 BPC / 3.56 PPL | **-0.0321 BPC (WIN)** |
| **Classic Literature** Val BPC / PPL (16,384 tok) | **1.9566 BPC / 3.88 PPL** | 1.9707 BPC / 3.92 PPL | **-0.0141 BPC (WIN)** |
| **C11 & WuBu Math** Val BPC / PPL (16,384 tok) | **1.7047 BPC / 3.26 PPL** | 1.7322 BPC / 3.32 PPL | **-0.0275 BPC (WIN)** |
| Single-Core CPU Inference | **10,102 tok/s** (`2.0 KB` state) | 9,392 tok/s (`2.0 KB` state) | **+7.6% faster** |
| Ball Closure (`max c*||h||^2`) | **0.93498** (strictly interior) | N/A (flat) | Down from `0.99962` |

---

## 4. 2026 Intelligence Standard Scorecard: Beat Qwen-Smallest -> Beat E4B

Live CPU reference engine for running Qwen & Gemma 4 baselines: [`waefrebeorn/wubuwizard`](https://github.com/waefrebeorn/wubuwizard).

| Milestone / Reference | Params | Memory Footprint | Observed / Published 2026 Benchmarks | Status |
|---|---:|---:|---|---|
| **WuBu** (this checkpoint) | **0.66M** | **2.51 MB** (`2.0 KB` state) | **1.9478 BPC / 3.86 PPL** (4-0 over matched Euclid), **10,102 tok/s CPU**, 0-download Parquet stream | **SHIPPED** |
| **WuBu** (`--scale cluster`) | 4.3M-15M | 17-60 MB | Stream 50M-200M tokens from `FineWeb-Edu` + `The Stack` Parquet via `WuBuHive` (`--resume`) | Next |
| **Qwen2.5-0.5B** (Base / Instruct) | 494M | ~350 MB (Q4) | Base: MMLU-redux 45.1, ARC-C 35.6, BBH 20.3; Inst: GSM8K 49.6, HumanEval 35.4 | Target #1 |
| **Qwen3-0.6B** (2025/26 smallest) | 600M | ~420 MB (Q4) | Target #1B — **WuBu** (50M-150M nested Poincare + BPE/byte hybrid, 5B-20B streamed Parquet tokens) | Target #1B |
| **Gemma 3n E4B** (On-Device E4B) | 4B eff (8B raw) | ~3.0 GB | MMLU 64.9, HellaSwag 78.6, HumanEval 75.0, ARC-C 61.6, MBPP 63.6 | Target #2A |
| **Gemma 4 E4B** (2026 Edge E4B) | 4B eff (8B raw) | ~3.2 GB | MMLU 73.9, MMLU-Pro 69.4, HumanEval 62.1, AIME 2026 42.5, MT-Bench 7.45 | Target #2B (**WuBu v1.0**) |


---

## WuBu Atomic Manifold & Looped Recurrence (Verified Results)

- **Per-Shell Golden-Ratio Curvature Floors**: `c_l(alpha_l) = softplus(alpha_l) + 0.05 * phi^l`, preventing multi-layer curvature collapse and preserving distinct atomic shells (`c_l = [0.0697, 0.1308, 0.1815, 0.2678]`).
- **Exact Mobius Scalar Contraction & Interior Closure Theorem**: `p_t = r_t (*)c h_{t-1}`, `w_t = (1 - r_t) * u_t / sqrt(1 + c * 0.55 * ||u_t||^2)`, `h_t = p_t (+)_c exp_0^c(w_t)`, proving `c * ||h_t||^2 < tanh^2(1/sqrt(0.55)) = 0.763 < 0.80` for all steps (`max_bn2 = 0.75319` verified across 3,200 steps).
- **Depthwise Causal Byte-Conv (`K=4`) + Residual SiLU**: `+2,560` params total (`659,844` params), giving local 4-byte n-gram mixing before the Poincare SSM with `O(1)` ring state (`9,348 tok/s` single-core CPU).
- **Verified Metrics (Exact 659,844-Param Parity, 3,200 steps / 6.55M tokens)**:
  - Overall Val: **`1.9281 BPC / PPL 3.81`** (beats the previous baseline `1.9478` by `-0.0197 BPC` and matched Euclidean `1.9439` by `-0.0158 BPC`)
  - Shakespeare: `2.2719 BPC` (vs Euclid `2.3163`) | Plato: `1.7765 BPC` | Literature: `1.9434 BPC` | C11 & WuBu Math: `1.6511 BPC` (vs Euclid `1.6742`)
  - Tests & Sanitizers: **`470/470` passed** (`-O2 -Werror` + ASan/UBSan, central FD gradient check across all 10 parameter groups including `conv_w`, `conv_b`, and `alpha_c`).
- **Continuous Replay-Mixed Streaming Daemon**: `scripts/stream_parquet.py` (`--replay-file data/wubu_train.txt --replay-ratio 0.50`, exponential-backoff HTTP retries, clean exit `0` on pipe close) + `scripts/wubu_daemon.sh` (best-val checkpoint protection `checkpoints/wubu.best.wubu`, dual `val_bpc` + `fineweb_val_bpc` telemetry in `checkpoints/sitrep.json`).
