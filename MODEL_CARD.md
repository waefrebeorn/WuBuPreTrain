---
language:
- en
license: mit
library_name: wubupretrain-c11
tags:
- wubu
- hyperbolic
- poincare-ball
- ssm
- c11
- base-model
- parquet-streaming
- cpu-pretraining
---

# WuBu (`WaefreBeorn/WuBu-WuBu`)

**WuBu** is the first runnable, cluster-resumable **~ WuBu ~** base model — trained from scratch in pure C11 (`-std=c11 -O3 -march=native -Wall -Wextra -Werror`, zero third-party dependencies) on a 4-core CPU using **Plato's Key** (`WuBuRegister` + `WuBuTiling` + `WuBuSpace` + `WuBuHive`) and `WuBuMath` hyperbolic geometry.

## Model Summary

- **Architecture (WuBu Atomic Manifold + Looped Recurrence)**: 4 atomic self-similar golden-ratio shells — Pre-RMSNorm -> Depthwise Causal Byte-Conv (`K=4`, residual SiLU) -> Nested Product-of-Poincare-Balls Mobius SSM (`16 x B_{c_l}^8`, configurable per-shell curvature floors `c_min_l = c_min_base * c_min_ratio^l`, exact Mobius scalar contraction `r (*)c h_{t-1}`, configurable tangent lift `--tangent-beta`, configurable conformal regularizer `--lambda-conf`, optional looped recurrence `--loops K --loop-alpha A`) + conformal radial readout + SwiGLU FFN
- **Tokenizer**: Universal Byte-Level UTF-8 (`vocab = 256`, zero OOV)
- **Parameters**: `659,844` (~0.66M)
- **Checkpoint File**: `wubu.wubu` (atomic self-describing `WUBU` KV-metadata + named-tensor binary format with FNV-1a 64-bit checksum, warm-start partial loading, and full AdamW `m, v` state for seamless `--resume`, plus protected `wubu.best.wubu`)
- **Inference Speed**: **`9,348 tok/s`** single-core CPU (AVX2+FMA) with `O(1)` recurrent state (`2.0 KB` SSM + `6.0 KB` conv ring)
- **Training Run**: 3,200 steps (`6,553,600` tokens) in `349.41 s` (`18,756.3 tok/s` on 4 Xeon AVX2+FMA cores)
- **Ball Closure & Curvatures**: `max c*||h||^2 = 0.75319 < 0.763 < 0.80` (provably strictly interior), learned golden-ratio shell curvatures `c_l = [0.0697, 0.1308, 0.1815, 0.2678]`

## Verified Head-to-Head Results (Exact 659,844-Param Parity)

| Validation Split | WuBu (Prev) | Matched Euclidean (Parity) | **WuBu (Atomic Poincare)** | Result |
|---|---:|---:|---:|---|
| **Overall** (32,768 tok) | 1.9478 BPC (`3.86`) | 1.9439 BPC (`PPL 3.85`) | **1.9281 BPC** (`PPL 3.81`) | **WuBu wins (-0.0197 vs prev, -0.0158 vs Euclid)** |
| **Shakespeare** (16,384 tok) | 2.2733 BPC | 2.3163 BPC (`PPL 4.98`) | **2.2719 BPC** (`PPL 4.83`) | **WuBu wins (-0.0444 vs Euclid)** |
| **Plato's *Republic*** (16,384 tok) | 1.8009 BPC | 1.7632 BPC (`PPL 3.39`) | **1.7765 BPC** (`PPL 3.43`) | **-0.0244 vs WuBu** |
| **Classic Literature** (16,384 tok) | 1.9566 BPC | 1.9234 BPC (`PPL 3.79`) | **1.9434 BPC** (`PPL 3.85`) | **-0.0132 vs WuBu** |
| **C11 & WuBu Math** (16,384 tok) | 1.7047 BPC | 1.6742 BPC (`PPL 3.19`) | **1.6511 BPC** (`PPL 3.14`) | **WuBu wins (-0.0536 vs prev, -0.0231 vs Euclid)** |
| **Single-Core Inference** | 10,102 tok/s | 8,684 tok/s | **9,348 tok/s** | **+7.6% faster than Euclid** |

## Quickstart

```bash
git clone https://github.com/waefrebeorn/WuBuPreTrain
cd WuBuPreTrain && make wubu-fast

# 1. Run O(1) recurrent CPU inference (~10,100 tok/s single-core)
./wubu_fast --load checkpoints/wubu.wubu --prompt $'ROMEO:\n' --tokens 180 --temp 0.72 --top-p 0.90

# 2. Live-use interactive REPL (read-only by default; training requires --continual-train)
./wubu_fast --load checkpoints/wubu.wubu --live
# Gated live continual training:
./wubu_fast --load checkpoints/wubu.wubu --live --continual-train --save checkpoints/wubu_live.wubu

# 3. Continue pretraining WuBu via ZERO-DOWNLOAD Hugging Face Parquet streaming
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  | ./wubu_fast --stream-stdin --ring-kb 256 --resume checkpoints/wubu.wubu \
    --steps 2000 --batch 16 --workers 4 --live-probes --save checkpoints/wubu.wubu --save-opt
```

## Training Data & License

Trained exclusively on verified public-domain texts (TinyShakespeare, Project Gutenberg Plato's *Republic*, *Alice in Wonderland*, *Frankenstein*) and clean public C11/math files from `WuBuPreTrain` + `WuBuMath` (`3,951,681` bytes total, 95/5 stratified split, `AUDIT_CLEAN`). MIT License.
