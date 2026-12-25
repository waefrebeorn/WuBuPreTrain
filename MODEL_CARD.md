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

- **Architecture**: 4-layer Nested Product-of-Poincare-Balls Mobius SSM (`16 x B_{c_l}^8` per layer) + SwiGLU FFN + Pre-RMSNorm
- **Tokenizer**: Universal Byte-Level UTF-8 (`vocab = 256`, zero OOV)
- **Parameters**: `657,284` (~0.66M)
- **Checkpoint File**: `wubu_v0.01.wubu` (`7,887,504` bytes, `WUBU0001` atomic binary format with FNV-1a 64-bit checksum and full AdamW `m, v` state for seamless `--resume` across the `~ WuBu ~` cluster)
- **Inference Speed**: **`3,378 tok/s`** single-core CPU with **`2.0 KB`** `O(1)` recurrent state
- **Training Run**: 1,500 steps (`3,072,000` tokens) in `118.06 s` (`26,019.9 tok/s` on 4 Xeon AVX2+FMA cores)
- **Learned Curvatures**: `c_l = [0.0588, 0.0586, 0.0586, 0.1054]` (`max c||h||^2 = 0.99962 < 1.0`)

## Verified Head-to-Head Results (Exact 657,284-Param Parity)

| Validation Split | **WuBu v0.01 (Nested Poincare Mobius SSM)** | Matched Euclidean Baseline | Result |
|---|---:|---:|---|
| **Overall** (32,768 tok) | **2.1688 BPC** (`PPL 4.50`) | 2.2053 BPC (`PPL 4.61`) | **WuBu wins (-0.0365 BPC)** |
| **Shakespeare** (16,384 tok) | **2.3236 BPC** (`PPL 5.01`) | 2.3601 BPC (`PPL 5.13`) | **WuBu wins (-0.0365 BPC)** |
| **Plato's *Republic*** (16,384 tok) | **1.8167 BPC** (`PPL 3.52`) | 1.8499 BPC (`PPL 3.60`) | **WuBu wins (-0.0332 BPC)** |
| **Classic Literature** (16,384 tok) | **1.9765 BPC** (`PPL 3.94`) | 1.9920 BPC (`PPL 3.98`) | **WuBu wins (-0.0155 BPC)** |
| **C11 & WuBu Math** (9,728 tok) | **4.1344 BPC** (`PPL 17.56`) | 4.1955 BPC (`PPL 18.32`) | **WuBu wins (-0.0611 BPC)** |

## Quickstart (Build, Run, Live-Adapt, or Resume Streaming Parquet)

```bash
git clone https://github.com/waefrebeorn/WuBuPreTrain
cd WuBuPreTrain
make v001-fast

# 1. Run O(1) recurrent CPU inference (~3,378 tok/s)
./wubu_v001_fast --load checkpoints/wubu_v0.01.wubu --prompt $'ROMEO:\n' --tokens 180 --temp 0.72 --top-p 0.90

# 2. Live-use + live-adapt interactive REPL (scores, generates, and adapts online)
./wubu_v001_fast --load checkpoints/wubu_v0.01.wubu --live --adapt-steps 3 --save checkpoints/wubu_v0.01_live.wubu

# 3. Continue pretraining to v0.02 via ZERO-DOWNLOAD Hugging Face Parquet streaming
python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  | ./wubu_v001_fast --stream-stdin --ring-kb 256 --resume checkpoints/wubu_v0.01.wubu \
    --steps 2000 --batch 16 --workers 4 --live-probes --save checkpoints/wubu_v0.02.wubu --save-opt
```

## 2026 Intelligence Standard Roadmap

`WuBu v0.01` is **Checkpoint 0.01** on the ~ WuBu ~ path from 0.66M CPU seed -> **beating Qwen2.5-0.5B / Qwen3-0.6B (`v0.1`)** -> **beating Gemma 3n E4B / Gemma 4 E4B (`v1.0`)**, benchmarked against live Qwen/Gemma 4 CPU runs in [`waefrebeorn/wubuwizard`](https://github.com/waefrebeorn/wubuwizard). See [`WUBU_V001_SPEC.md`](https://github.com/waefrebeorn/WuBuPreTrain/blob/main/WUBU_V001_SPEC.md) for the full scorecard and math.

## Training Data & Safety

Trained exclusively on verified public-domain texts (TinyShakespeare, Project Gutenberg Plato's *Republic*, *Alice in Wonderland*, *Frankenstein*) and clean public C11/math files from `WuBuPreTrain` (`3,084,774` bytes total, 95/5 stratified split). Zero secrets, zero private data.

## License

MIT — built for the `~ WuBu ~` open AGI cluster.
