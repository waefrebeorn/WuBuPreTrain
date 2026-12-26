# Wave code12: Dory2.0-4B "Mother Seed" — Pure C11 CPU Shard Ripper + Plato's Key Manifold Absorption + Elastic Latent Recurrence SLERM

**Teacher seed:** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (OpenMDW 1.1, released Dec 22, 2026, arXiv:2610.12582).
Credit to **NVIDIA Nemotron Labs** for Dory2.0 and its looped prelude / recurrent-core / coda architecture,
hybrid Gated DeltaProduct + sparse attention and `relu2` FFN.

WuBu takes Dory2.0 as a "mother seed": it never downloads the 8 GB model, never needs a GPU, and
absorbs individual BF16 tensor slices straight out of the remote safetensors shards via HTTP `Range`
requests, projecting them onto the interior of WuBu's Poincaré ball with **Plato's Key**.

## Verified live model facts

Fetched via `scripts/wubu_dory_ripper.py --live-probe` from
`https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/main/`:

| field | value |
| --- | --- |
| `model_type` | `dory2` |
| `architectures` | `["Dory2ForCausalLM"]` |
| `vocab_size` | 131072 |
| `hidden_size` | 3072 |
| `intermediate_size` | 12288 |
| `hidden_act` | `relu2` |
| `num_hidden_layers` | 52 (`n_input_layers=14`, `n_recurrent_layers=24`, `n_output_layers=14`) |
| `n_recurrent_loops` | 4 |
| `loop_conditioning_hidden_size` | 256 |
| `loop_conditioning_max_loops` | 4 |
| `loop_adapter_rank` | 256 |
| `loop_input_mixing` | true |
| shards | `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` |
| index tensor count | **774** (`model.safetensors.index.json`) |
| shard 1 safetensors JSON header | **44336 bytes**, 380 tensor entries |
| shard 2 safetensors JSON header | **46528 bytes**, 394 tensor entries |

The live probe only fetched: `config.json`, `model.safetensors.index.json`, the 8-byte header length +
JSON header of `model-00001-of-00002.safetensors`, and **393216 bytes** (the first 64 rows of
`model.embed_tokens.weight`). Total HTTP payload was **505432 bytes** across 5 Range requests.

## Deliverables

### 1. CPU shard ripper + Plato's Key projector

- `include/wubu_wizard_shard.h`, `src/wubu_wizard_shard.c`
  - Pure C11 safetensors header parser (`uint64_t header_len` + strict minimal JSON tensor table).
  - Exact BF16→F32, F16→F32 decoders and round-to-nearest-even encoders.
  - `wubu_shard_read_tensor_slice`: arbitrary N-D block reader with a bounded (≤ 16 MiB) streaming
    read buffer; works on a full local shard or on a range-fetched slice file.
  - `wubu_plato_absorb_mother_seed_slice`: deterministic randomized-SVD spectral projection
    (`seed`, `power_iters`) onto the top-`d_model` right singular subspace followed by the geodesic
    exponential map `exp_0` so every row lands strictly inside WuBu's Poincaré ball
    (`max_bn2 = c·||x||² < 0.80`; default interior ratio 0.85 → 0.7225).
  - `.wubu` provenance KV metadata: `mother_seed_repo`, `mother_seed_license`,
    `mother_seed_tensors_absorbed`, `mother_seed_spectral_energy` (saved + reloaded by
    `src/wubu_model.c`).

### 2. Elastic latent recurrence + last-loop KV + Householder GDP SLERM

- `include/wubu_elastic_loop.h`, `src/wubu_elastic_loop.c`
  - 3-stage Prelude / Recurrent-Core / Coda topology with configurable
    `n_input_layers`, `n_recurrent_layers`, `n_output_layers`, `n_loops` (1..8 elastic test-time compute).
  - Loop-step conditioning + low-rank tangent loop adapter applied only for `k > 0`, so loop=1 is
    exact even with non-zero adapters.
  - Möbius input-injection mixing `h_{k+1} = exp_0(α_k·log_0(h_k) + β_k·log_0(h_0))`.
  - Last-Loop KV Cache (`WUBU_KV_CACHE_LAST`): persistent KV storage only on the final loop; exact
    output parity vs full-loop cache (`max_diff = 0.0 < 1e-6`) with `K`× KV reduction.
  - Rank-H Householder Gated DeltaProduct (GDP) recurrence
    `S_t = α·S_{t-1}·Π_h(I − β_h k_h k_hᵀ) + v k_{H-1}ᵀ`, `H = 1..4`, with analytical backward pass
    (double-precision, verified `< 1e-6` vs central finite differences).
  - Squared-ReLU (`relu2`) FFN with exact backward pass (verified `< 1e-6` vs finite differences).

### 3. Zero-download HF HTTP-Range streamer

- `scripts/wubu_dory_ripper.py`
  - `--offline-self-test`: deterministic synthetic BF16 shard + range-slice absorption.
  - `--live-probe`: real Dory2.0 `config.json`, `model.safetensors.index.json`, real safetensors
    header, and a real BF16 slice from `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`.
  - Writes the slice to a tiny temp safetensors file, runs
    `wubu_fast --absorb-mother-seed`, and immediately deletes the temp slice.

### 4. CLI wiring + tests

- `wubu_fast --absorb-mother-seed <slice.safetensors> [--scale tiny|base|cluster] [--save out.wubu]`.
- `tests/test_dory_mother_seed.c` (in `TEST_SUITES` and `san`): 84 checks covering exact
  BF16/F16/F32 parsing/slicing, interior-ball spectral projection, pairwise cosine correlation,
  `.wubu` 0.00e+00 logits parity and KV provenance, elastic loops 1..4, last-loop KV parity/reduction,
  and GDP/relu2 finite-difference gradients.

## Live probe results (2026-12-26)

Command:

```bash
python3 scripts/wubu_dory_ripper.py --live-probe --rows 64 --out /tmp/wubu_dory_live.wubu
```

Recorded output:

```
[live-probe] repo=nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 revision=main
[live-probe] config model_type=dory2 hidden_size=3072 num_hidden_layers=52 vocab_size=131072 n_input_layers=14 n_recurrent_layers=24 n_output_layers=14 n_recurrent_loops=4
[live-probe] index tensors=774 shards=2
[live-probe] shard=model-00001-of-00002.safetensors header_bytes=44336 shard_tensors=380
[live-probe] slice tensor=model.embed_tokens.weight shape=[64, 3072] dtype=BF16 bytes=393216
[live-probe] bf16 stats count=196608 mean=-0.000054 std=0.020130 min=-0.3652 max=0.2412
[live-probe] [WuBu mother-seed] tensor=model.embed_tokens.weight rows=64 dim=3072->64 spectral=1.0000 cos_corr=1.0000 max_bn2=0.7225
[live-probe] [WuBu mother-seed] absorbed=1 rows=64 repo=nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 license=OpenMDW 1.1 spectral_energy=1.0000 cos_corr_min=1.0000 max_bn2=0.7225
[live-probe] [WuBu mother-seed] saved /tmp/wubu_dory_live.wubu
[live-probe] http_requests=5 http_bytes_fetched=505432 checkpoint_bytes=436079 peak_rss_kb=27032 delta_rss_kb=5044 elapsed_s=2.36
[live-probe] status=PASS
```

| metric | verified value |
| --- | --- |
| index tensor count | 774 |
| shard 1 header bytes | 44336 |
| slice shape / dtype | `[64, 3072]` BF16 |
| slice bytes | 393216 |
| BF16 slice count | 196608 |
| BF16 mean | -0.000054 |
| BF16 std | 0.020130 |
| BF16 min / max | -0.3652 / 0.2412 |
| HTTP requests / bytes | 5 / 505432 |
| peak RSS (Python process) | 27032 KiB (26.4 MiB) |
| delta RSS over baseline | 5044 KiB |
| checkpoint bytes | 436079 |
| spectral energy / cosine corr | 1.0000 / 1.0000 |
| max_bn2 | 0.7225 (< 0.80) |
| elapsed | 2.36 s |

The whole probe stays well inside the 64 MiB peak-RAM budget and produces a ~436 KiB `.wubu`
checkpoint. No GPU is used and no full model shard is ever downloaded.

## Gate status

All gates run from this worktree:

```bash
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

All tests pass (including `test_dory_mother_seed`), with 0 warnings under `-Werror`, 0 ASan/UBSan/LSan
findings, and 0 versioned names.