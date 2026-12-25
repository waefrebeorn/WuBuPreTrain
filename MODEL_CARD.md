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

# WuBu v0.01 (`WaefreBeorn/WuBu-v0.01`)

**WuBu v0.01** is the first runnable, cluster-resumable **~ WuBu ~** base model — trained from scratch in pure C11 (`-std=c11 -O3 -march=native -Wall -Wextra -Werror`, zero third-party dependencies) on a 4-core CPU using **Plato's Key** (`WuBuRegister` + `WuBuTiling` + `WuBuSpace` + `WuBuHive`) and `WuBuMath` hyperbolic geometry.

## Model Summary

- **Architecture**: 4-layer Nested Product-of-Poincare-Balls Mobius SSM (`16 x B_{c_l}^8` per layer) + `SO(d_h)` tangent lift + conformal radial readout & interior regularizer + SwiGLU FFN + Pre-RMSNorm
- **Tokenizer**: Universal Byte-Level UTF-8 (`vocab = 256`, zero OOV)
- **Parameters**: `657,284` (~0.66M)
- **Checkpoint File**: `wubu_v0.01.wubu` (`7,887,504` bytes, `WUBU0001` atomic binary format with FNV-1a 64-bit checksum and full AdamW `m, v` state for seamless `--resume`)
- **Inference Speed**: **`10,102 tok/s`** single-core CPU (AVX2+FMA) with **`2.0 KB`** `O(1)` recurrent state
- **Training Run**: 2,400 steps (`4,915,200` tokens) in `195.75 s` (`25,109.5 tok/s` on 4 Xeon AVX2+FMA cores)
- **Ball Closure**: `max c*||h||^2 = 0.93498 < 1.0` (strictly interior)

## Verified Head-to-Head Results (Exact 657,284-Param Parity)

| Validation Split | **WuBu v0.01 (Nested Poincare Mobius SSM)** | Matched Euclidean Baseline | Result |
|---|---:|---:|---|
| **Overall** (32,768 tok) | **1.9478 BPC** (`PPL 3.86`) | 1.9865 BPC (`PPL 3.96`) | **WuBu wins (-0.0387 BPC)** |
| **Shakespeare** (16,384 tok) | **2.2733 BPC** (`PPL 4.83`) | 2.3167 BPC (`PPL 4.98`) | **WuBu wins (-0.0434 BPC)** |
| **Plato's *Republic*** (16,384 tok) | **1.8009 BPC** (`PPL 3.48`) | 1.8330 BPC (`PPL 3.56`) | **WuBu wins (-0.0321 BPC)** |
| **Classic Literature** (16,384 tok) | **1.9566 BPC** (`PPL 3.88`) | 1.9707 BPC (`PPL 3.92`) | **WuBu wins (-0.0141 BPC)** |
| **C11 & WuBu Math** (16,384 tok) | **1.7047 BPC** (`PPL 3.26`) | 1.7322 BPC (`PPL 3.32`) | **WuBu wins (-0.0275 BPC)** |

## Quickstart

```bash
git clone https://github.com/waefrebeorn/WuBuPreTrain
cd WuBuPreTrain && make v001-fast

# 1. Run O(1) recurrent CPU inference (~10,100 tok/s single-core)
./wubu_v001_fast --load checkpoints/wubu_v0.01.wubu --prompt $'ROMEO:\n' --tokens 180 --temp 0.72 --top-p 0.90

# 2. Live-use + live-adapt interactive REPL
./wubu_v001_fast --load checkpoints/wubu_v0.01.wubu --live --adapt-steps 3 --save checkpoints/wubu_v0.01_live.wubu

# 3. Continue pretraining to v0.02 via ZERO-DOWNLOAD Hugging Face Parquet streaming
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  | ./wubu_v001_fast --stream-stdin --ring-kb 256 --resume checkpoints/wubu_v0.01.wubu \
    --steps 2000 --batch 16 --workers 4 --live-probes --save checkpoints/wubu_v0.02.wubu --save-opt
```

## Training Data & License

Trained exclusively on verified public-domain texts (TinyShakespeare, Project Gutenberg Plato's *Republic*, *Alice in Wonderland*, *Frankenstein*) and clean public C11/math files from `WuBuPreTrain` + `WuBuMath` (`3,951,681` bytes total, 95/5 stratified split, `AUDIT_CLEAN`). MIT License.
