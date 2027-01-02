# WuBu Usable-Model Design (G7)

Status: **design + machine-readable targets, not a claim that a usable model
already exists.** The live model is a ~1.2M-parameter byte-level model with
`ctx_len=128` and `attn_window=16`; the 1M-context and 512K-output paths in
[`LONGCTX_1M_LIVE.md`](LONGCTX_1M_LIVE.md) are side benchmarks and a streaming
loop, not trained long-context behavior. Every target below is measured by
`scripts/wubu_usable_scorecard.py` from
[`config/usable_targets.json`](../config/usable_targets.json); an unmeasured
target is never a pass.

The scorecard prints the current value next to the target with a
`PASS` / `FAIL` / `UNMEASURED` badge:

```sh
make eval-usable-scorecard
# or
python3 scripts/wubu_usable_scorecard.py --bin ./wubu_fast \
  --json-out obj/gate/usable_scorecard.json
```

## 0. Current measured snapshot

The scorecard records the checkpoint path and provenance. When no real
checkpoint is supplied, its short smoke checkpoint is only a pipeline fixture:
checkpoint-config, eval-scorecard and stream targets derived from it stay
`UNMEASURED`. Smoke-chosen values such as `ctx_len=128` or `attn_window=16`
are never reported as the live model's capability. Compile-time limits
(`WUBU_KVFS_PAGER_MAX_GEN`, `WUBU_MODEL_MAX_LAYERS`, `WUBU_MODEL_MAX_VOCAB`
and `WUBU_CKPT_MAX_BYTES`) are read directly from the headers.

Run `make eval-usable-scorecard` against a real checkpoint for current
measured values. Until then the 1M context, 256K output, throughput, agentic,
knowledge and modality targets remain `UNMEASURED` rather than inferred from
a smoke run or a side benchmark.

The smoke fixture below is a pipeline check only (`d=128, 4 layers, byte vocab
256, ctx_len=128, attn_window=16`, 922,536 params). Its numbers are not
live-model claims:

| Metric | Smoke fixture | Target | Status |
| --- | ---: | ---: | --- |
| Native context window | 128 tokens | 1,048,576 | **FAIL** |
| Attention window | 16 tokens | 1,024 | **FAIL** |
| Streaming generation capacity | 524,288 tokens | 262,144 | PASS (capacity only) |
| Streaming throughput (this CPU host, smoke checkpoint, `--stream-gen`) | 1052.0 tok/s unguarded / 782.1 tok/s guarded over 262,144 matched tokens; 948–1177 tok/s at 512–2,048 tokens; 94k tok/s tiny-config 256K structural | >= 200 on the 5050 | pressure-dependent on this shared host; see §2.1 |
| Streaming ring bounded | 1 | 1 | PASS |
| Streaming state memory (smoke checkpoint, real decode) | 20.4 MB unguarded peak RSS at 512 and 262,144 tokens (0.0 MB growth); guarded wrapper peak 55.4 MB, ring 128 | bounded, no growth | PASS |
| `output.repetition_rate_256k` (real 262,144-token smoke run) | 0.0 repeated 10-grams (unguarded and guarded matched) | <= 0.05 | PASS on smoke checkpoint (not a live-model claim) |
| `output.early_consistency_256k` (same run, early/late 8-gram overlap proxy) | 0.000 | >= 0.80 | **FAIL** |
| KVFS pager top-k needle recall @1M (synthetic) | 1.000 | >= 0.99 | PASS (synthetic) |
| KVFS pager payload verified @1M (synthetic) | 1 | 1 | PASS (synthetic) |
| Checkpoint parameters | 922,536 | 600,000,000 | **FAIL** |
| Resident fp32 weights | 3.69 MB | <= 8 GiB | PASS |
| `WUBU_MODEL_MAX_LAYERS` | 36 | >= 36 | PASS (2027-01-01) |
| `WUBU_MODEL_MAX_VOCAB` | 32,768 | >= 32,768 | PASS (2027-01-01) |
| `WUBU_CKPT_MAX_BYTES` | 16 GiB | >= 16 GiB | PASS (2027-01-01) |
| 1M NIAH / RULER / BPC context gain | not run | see §1 | UNMEASURED |
| 256K coherence / repetition / consistency | smoke run: rep 0.0, early consistency 0.00 | see §2 | repetition PASS on smoke; consistency **FAIL**; live-model 256K unmeasured |
| Agentic / knowledge / modality targets | not run | see §3–§5 | UNMEASURED |

`D10` (sycophancy), `D11` (procedural overfitting) and `D12`
(meta-linguistic) and NIAH remain **CONFIRMED_WEAKNESS** until a real trained
checkpoint clears chance at `p < 0.05`; this design never lowers that rule.

## 1. 1M-token context

### 1.1 Token unit: state both

WuBu currently tokenizes **bytes**: 1 token = 1 UTF-8 byte. The target is
stated in the model's native unit and in the two units a reader may mean:

| Unit | Definition | 1M-token equivalence |
| --- | --- | --- |
| **Byte token (live)** | 1 token = 1 byte | 1,048,576 bytes = 1 MiB (~200k English words at 5 bytes/word) |
| **Subword token (target tokenizer)** | 1 BPE/SentencePiece merge | 1,048,576 tokens ~ 4 MiB English (~750k words at ~1.33 tokens/word) |
| **Patch token (multimodal)** | `patch_size` bytes (default 16) or one 16x16 image patch | 1,048,576 patches = 16 MiB of bytes at `patch_size=16` |

The G7 target is **1,048,576 native model tokens**, whichever unit the trained
tokenizer uses. A byte model must therefore genuinely attend to / retrieve over
1 MiB; a subword model must do the same over ~4 MiB. Reporting "1M context"
while only running a side benchmark does not count.

### 1.2 Architecture that can actually use it

Three complementary mechanisms, all already present in the code base or its
design lineage, must be trained together rather than benchmarked in isolation:

1. **Recurrent ball / delta state (O(1) memory).** The live model already has
   `--delta-mem` (Gated DeltaNet-style associative state), `--delta-rank`,
   dual fast/slow state EMA (`delta_slow_decay`, `delta_slow_mix`) and a
   surprise gate (`delta_surprise_gate`). The state is
   `O(n_layers * d_model)` regardless of context length. This alone cannot
   store 1M tokens, but it carries the running summary and document state.
   Sparse Delta Memory shows that scaling an explicit sparse state improves
   long-context recall at matched compute
   ([Sparse Delta Memory](https://arxiv.org/pdf/2607.07386v2)).
2. **Hierarchical compression.** WuBuKVFS pages tokens into curvature-aware
   quantized pages with bounded RAM (`--kvfs-page-tokens`,
   `--kvfs-ram-pages`, `--kvfs-pager-quant int4|int8|fp16`), and nested
   Poincaré shells act as hierarchical summary balls (per-shell curvature and
   attention nest decay in `WuBuConfig`). Summary pages are the "middle
   tier": cheap to scan, expanded only when a query routes to them.
3. **Retrieval over nested shells.** The two-regime paged-KV recall path
   (Gate AG, `wubu_kv_recall`) pages out old K/V, keeps a resident tail, and
   scores evicted pages only after a real disk read. A NoteBank-style sparse
   episodic memory retrieves selected evidence and replays it through the
   backbone rather than forcing the recurrent state to hold everything:
   at 1M tokens it raised Gated DeltaNet's mean RULER retrieval accuracy from
   1.7% to 70.3% with ~1/2600 of a full MHA KV cache's persistent storage
   ([NoteBank](https://arxiv.org/pdf/2610.15715v2)). WuBu's paged-KV recall
   module is the same shape already wired in `wubu_fast`.

Training must exercise all three on long inputs: recurrent state plus
retrieval at 1M, with local attention over a long-enough window to assemble
multi-hop evidence after retrieval.

### 1.3 Memory and compute budget at 8 GB VRAM / 96 GB RAM

The RTX 5050 has 8 GB VRAM; the host has 96 GB RAM. Sizing rules:

| Item | Formula | At 16 layers, d=512 | At 36 layers, d=1024 |
| --- | --- | ---: | ---: |
| Full MHA KV, fp32 | `L * 2 * d * 4` bytes/token | 64 KiB/token -> **64 GiB @1M** | 288 KiB/token -> **288 GiB @1M** |
| Local-window KV, W=1024, fp32 | `L * 2 * d * 4 * W` | 64 MiB | 288 MiB |
| Recurrent state (fast+slow) | `2 * L * d * 4` bytes | 64 KiB | 288 KiB |
| Paged KV, measured | LONGCTX measured `8.47–16.53` B/token at 1M | 8.5–16.5 MiB @1M | same per-token order |
| Weights, fp32 | `params * 4` bytes | 0.6B -> 2.4 GB | 4B -> 16 GB (> 8 GB VRAM) |
| Optimizer Adam m+v, fp32 | `2 * params * 4` bytes | 0.6B -> 4.8 GB | 4B -> 32 GB (must shard/offload/quantize) |

Budgets and constraints:

- **Never materialize full MHA KV at 1M.** Even 64 GiB at the small rung
  exceeds both the 8 GB VRAM and 96 GB RAM budgets once activations and
  optimizer state are included. Use a local attention window (`W >= 1024`)
  plus recurrent state plus the paged KV store (`~8.5–16.5 MiB` at 1M,
  measured in [`LONGCTX_1M_LIVE.md`](LONGCTX_1M_LIVE.md)).
- **8 GB VRAM training rung:** fp32/bf16 weights + optimizer + activations.
  At 600M parameters, fp32 weights alone are 2.4 GB and Adam m+v add 4.8 GB;
  training through the 5050 therefore requires bf16/fp16 weights with
  fp32 master + gradient checkpointing + 8-bit/shared optimizer state or
  host offload. 4B training is offline only: 96 GB host RAM can hold
  optimizer + activations while the GPU holds the active layers, but VRAM
  cannot hold the full model.
- **96 GB RAM** holds the pager page store (16.5 MiB at 1M), tokenized
  datasets and CPU-offloaded optimizer shards. Long-context prefill must be
  chunked (e.g. 8K-token chunks) with state carried across chunks.
- **Compute:** local-window attention is `O(N * W)`; retrieval is
  `O(N * top_k)` page reads; recurrent state is `O(N * L * d)` and constant
  memory. At a practical 2,000 tok/s prefill, a 1M prompt takes ~8.7 min on
  the 5050; that is the design budget, measured per change under the
  efficiency law (see §6).

### 1.4 Staged long-context curriculum

Train short first, then stretch the effective context while keeping each stage
gated. Gemma 3 pretrained at 32K and then rescaled RoPE up to 128K with a
scaling factor of 8, interleaving local (span 1024) and global attention
([Gemma 3 Technical Report](https://arxiv.org/html/2503.19786v1)); WuBu can
follow the same controlled staircase instead of training 1M from scratch.

| Stage | Native context | RoPE / phase | Share of long-ctx phase | Advance gate (real checkpoint, p<0.05) |
| ---: | ---: | --- | ---: | --- |
| 0 | 2K | current RoPE | 10% | NIAH >= 0.95; held-out BPC baseline recorded |
| 1 | 8K | YaRN/NTK scale on, doc-reset byte | 15% | NIAH >= 0.92; multi-hop >= 0.85 |
| 2 | 32K | RoPE scale 2x | 20% | NIAH >= 0.92; RULER avg >= 0.85 |
| 3 | 128K | RoPE scale 8x (Gemma-style rescale) | 25% | NIAH >= 0.90; RULER avg >= 0.85; BPC improves over 2K |
| 4 | 1M (1,048,576) | chunked prefill + paged retrieval | 30% | NIAH >= 0.90; multi-hop >= 0.80; RULER avg >= 0.80; BPC monotonic |

Each stage reports held-out BPC at the same evaluation slice so the
context gain is not confounded by more tokens or a new corpus. The stage
sizes are config values (`--rope-yarn-scale`, `--rope-yarn-orig-ctx`,
`--doc-reset-byte`, chunk size) and are never baked into C. The progressive
stage schedule is `--ctx-schedule L1,L2,...` over `--steps`; `attn_window`
stays fixed while `ctx_len` ramps.

### 1.5 Targets (from `config/usable_targets.json`)

- `context.native_window_tokens`: trained context length `>= 1,048,576`.
- `context.attn_window_tokens`: layer attention/streaming window `>= 1,024`.
- `context.multi_needle_niah_1m`: multi-needle NIAH accuracy `>= 0.90`
  at 1M, 4-way chance 0.25, also `p < 0.05` by one-sided binomial test.
- `context.multi_hop_ruler_1m`: multi-hop tracing / variable tracking
  accuracy `>= 0.80` at 1M ([RULER](https://github.com/NVIDIA/RULER)).
- `context.ruler_13task_avg_1m`: RULER 13-task average `>= 0.80` at 1M.
  Reference: Qwen3-4B reports 85.2 average with effective length 64K and
  Qwen3-8B 89.1 at 64K; Qwen2.5-14B-Instruct-1M reports 95.7 average up to
  128K ([RULER](https://github.com/NVIDIA/RULER)).
- `context.bpc_gain_32k_vs_2k`: held-out BPC at 2K minus BPC at 32K `>= 0.05`.
- `context.bpc_monotonic_2k_to_1m`: BPC non-increasing across
  2K/8K/32K/128K/1M for the same checkpoint.
- `context.pager_needle_topk_1m` and `context.pager_payload_verified_1m`:
  the synthetic pager path at 1M must keep working (not a trained recall
  claim; labeled synthetic).

### 1.6 First stages implemented and measured (2026-12-30)

The blocking limits and the first long-range training path are now wired in
the real `wubu_fast` binary (no GPU kernel edits):

- `wubu_effective_byte_window()` applies `--max-ctx` to every mode, not just
  patch mode; `ctx_len` validates up to `WUBU_KVFS_MAX_CTX_LIMIT`
  (1,048,576) instead of 65,536.
- Raising `--ctx-len` on load/resume no longer silently replaces a fixed
  `attn_window` with the full context (it only clamps `attn_window` down if
  it exceeds `ctx_len`).
- `--ctx-schedule 128,256,512,1024` trains on progressively longer sequences
  while `attn_window` stays fixed; every stage must fit the training buffer.
- `--eval-carry` (state carried token-by-token through `wubu_step_token`)
  now accepts `--eval-carry-tokens N`, so the carry-eval budget is no longer
  hard-coded at 2,048.
- The long-range path under test is the existing O(1) `--delta-mem` state
  (Gated DeltaNet-2); paged KV remains a side harness (not wired into the
  streaming training path yet).

The staged synthetic-retrieval recipe follows the retrieval-head synthetic
context extension study ([Understanding Synthetic Context Extension via
Retrieval Heads](https://arxiv.org/html/2410.22316v1)).

Matched pilot (CPU, 4 cores, shared load): 4L, `d_model=128`, `H=16`,
`ff=256`, byte vocab 256, `attn_window=16`, `lr=0.003`, batch 8, seed 4242,
320 steps = 1,228,800 tokens in both arms, synthetic key/value retrieval
corpus (1,200 documents x 384 B, `scripts/wubu_longctx_train.py`).
Treatment enables `--delta-mem --delta-rank 8`; control runs the identical
schedule without it.

| Arm | Params | Disk `.wubu` | Train tokens | Train tok/s | fp32 weights | O(1) state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control (`delta_mem=0`) | 922,568 | 3.70 MB | 1,228,800 | 1,646 | 3.69 MB | 85.0 KB |
| Treatment (`delta_mem=1`, R=8) | 1,201,224 | 4.82 MB | 1,228,800 | 2,312 | 4.80 MB | 99.0 KB |

Held-out carry-eval BPC (same checkpoint, same held-out stream, only the
number of context tokens varies):

| Carry tokens | Control BPC | Treatment BPC | Delta (T-C) |
| ---: | ---: | ---: | ---: |
| 128 | 0.8661 | 0.8722 | +0.0061 |
| 256 | 0.8608 | 0.8613 | +0.0005 |
| 512 | 0.8673 | 0.8670 | -0.0003 |
| 1,024 | 0.8594 | 0.8552 | -0.0042 |

Within the trained length the treatment improves by `-0.0170` BPC from
128 -> 1,024 tokens vs `-0.0067` for the control (`+0.0103` BPC context-gain
advantage). This is small and single-seed, so it is **not** a win. Beyond the
trained length the carry-eval BPC degrades sharply in both arms (treatment
0.93 nats at 2,048 and 2.91 nats at 4,096 tokens), which is recorded as an
extrapolation failure; RoPE scaling (`--max-ctx` / YaRN) still needs staged
training at those lengths.

4-way retrieval accuracy at `context = 128/256/512` bytes (12 held-out
examples each, needle 64 B before the question, chance 0.25):

| Arm | 128 | 256 | 512 |
| --- | ---: | ---: | ---: |
| Control | 3/12 | 4/12 | 2/12 |
| Treatment | 2/12 | 4/12 | 2/12 |

No arm clears chance (`p >= 0.35` everywhere); NIAH retrieval stays
**CONFIRMED_WEAKNESS**. The residual byte-model NIAH measurement is unchanged.

Memory: measured child peak RSS of the carry eval is flat over the trained
range (treatment 14.36/14.47/14.47/14.53 MB at 128/256/512/1024 tokens;
control 12.29/12.47/12.36/12.31 MB). The designed long-range state is
context-independent (`O(1)`): 16,384 B for the 4-layer R=8 delta state, plus
69,632 B of fixed-window attention slots and ~10 KB of other recurrent
buffers. Projection to 1,048,576 tokens is therefore the resident footprint
(~14.5 MB treatment, ~12.3 MB control) plus any KV pager pages if paged KV is
enabled (previously measured 8.47-16.53 B/token -> 8.9-17.3 MB at 1M).

Efficiency caveats: energy per token is **not measurable on this host**
(no `/sys/class/powercap` RAPL counter); latency is measured from carry-eval
`tok/s` (about 1.4-1.7 ms/token under shared load). Params and tokens differ
between the two arms because the delta projections are part of the treatment
under test; this is not a matched-parameter Pareto claim.

## 2. 256K-token output

Long generation must be coherent and bounded-memory. The live path already
supports `--stream-gen` with a bounded output ring and up to
`WUBU_KVFS_PAGER_MAX_GEN = 524,288` tokens; the ring stayed bounded and
throughput measured on the smoke checkpoint is in §0. What is unmeasured is
**coherence at 262,144 tokens**.

Design: decode with the recurrent ball state carrying the running context,
paged KV evicting old pages, and a fixed-size output ring (no full-output
buffer). Reference probes are scored during the run, not from a saved
262K-byte buffer.

| Target | Metric | Threshold |
| --- | --- | --- |
| `output.max_generation_tokens` | streaming capacity | >= 262,144 |
| `output.stream_ring_bounded` | `ring_count <= slots` | true |
| `output.stream_throughput_tok_s` | real `--stream-gen` throughput on the 5050 | >= 200 tok/s (256K in <= 21.8 min) |
| `output.repetition_rate_256k` | fraction of repeated 10-grams in a 256K run | <= 0.05 |
| `output.early_consistency_256k` | recall of a statement from the first 4K tokens, probed after 256K | >= 0.80 |

A coherence win also needs: no monotonic growth in resident memory beyond the
ring/page budget (documented <= 64 MiB), and the same output scored with the
same seeds and prompts as a matched shorter-context control.

### 2.1 Implemented long-output path and measured results

The real output loop is `wubu_generate_stream` -> `wubu_decode_next` ->
`wubu_step_token` with `WuBuState`: the attention ring is sized by
`attn_window`, the recurrent state by `n_layers/d_model`, and the KV/logit
scratch by `WuBuConfig`, so cost per token and resident bytes are independent
of the requested output length. `wubu_generate_stream_ex` now also exposes
`WuBuStreamGuardStats` (`steps`, `repeat_penalized`, `ngram_banned`,
`drift_clamps`, `max/mean_hidden_norm`, per-quarter `segment_tok_per_s`,
`hist_cap`, `repeat_window`), and `--stream-gen` prints `cpu_s`,
`peak_rss_mb`, `ring_count/slots` and those guard counters.

Config-gated (all default off, exact parity; checkpoint-compatible) controls:

| `WuBuConfig` field | CLI flag | Meaning |
| --- | --- | --- |
| `output_repeat_window` | `--repeat-window N` | bounded trailing-token ring (tokens) |
| `output_repeat_penalty` | `--repeat-penalty F` | CTRL-style presence penalty over that ring |
| `output_frequency_penalty` | `--frequency-penalty F` | frequency penalty over that ring |
| `output_ngram_ban` | `--ngram-ban N` | hard-ban already-emitted N-grams (direct-mapped hash set sized from the ring; never bans the whole vocab) |
| `output_drift_clip` / `output_drift_interval` | `--drift-clip F`, `--drift-interval K` | L2 ceiling on the carried `h_state`, checked every K steps and rescaled in place |

The guards are wired whenever their flags are set: a repeat/frequency penalty
requested without `--repeat-window` derives its window from `attn_window`
(falling back to `ctx_len`), and an n-gram ban sizes the ring to
`max(window, N-1)` so a ban longer than the penalty window still fires.
With all guards off (the default) the ring is not allocated and the decode
path is byte-identical to the pre-guard binary built at `a3043a7^` (verified
by a pinned SHA-256 in `tests/test_long_output.py`).

Measured on 2026-12-30, CPU host (4 cores, shared swarm load), 4-step smoke
checkpoint `d=128, 4 layers, byte vocab 256, ctx_len=128, attn_window=16`
(922,536 params, SHA-256 `7ff3cc90...`), via
`python3 scripts/wubu_long_output_eval.py --budget-cpu-seconds 480`:

| Run | tokens | tok/s | CPU s | peak RSS | repeated 10-gram | unigram entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unguarded (same prompt/seed/temp 0.7) | 262,144 | 1052.0 | 208.7 | 20.4 MB | 0.0 | 7.1697 bits |
| guarded (`--repeat-window 128 --repeat-penalty 1.3 --frequency-penalty 0.05 --ngram-ban 4 --drift-clip 16 --drift-interval 8`) | 262,144 | 782.1 | 211.7 | 55.4 MB* | 0.0 | 7.6117 bits |
| ladder 512 / 2,048 / 8,192 | 512–8,192 | 948.3 / 1177.0 / 1150.8 | — | 20.4 MB | 0.0 | — |

Both runs are token-matched: the eval control asserts equal checkpoint,
prompt, seed and generated token counts (262,144 == 262,144). The guarded run
reported `repeat_penalized=262143`, `ngram_banned=152`, `drift_clamps=0` and
`hist_cap=128`.

\*Peak RSS varies with the wrapper process; the bounded ring allocation is
`hist_cap` bytes plus a config-sized hash table, and growth from the 512 to
262,144-token unguarded run was 0.0 MB.

`early_late_8gram_overlap` (fraction of the first 1024 generated bytes whose
8-grams recur after the midpoint of the 262,144-token run) was **0.000**:
this byte-level `attn_window=16` smoke model does not retain early content
over 256K, so `output.early_consistency_256k` stays **FAIL** (honest miss, no
gate loosened). The measured artifact is fed to
`scripts/wubu_usable_scorecard.py --measurements <json>`; `--stream-gen` on
the smoke checkpoint is still reported UNMEASURED by the scorecard because
the scorecard refuses to treat the smoke fixture as the live model.

Structural 262,144-token verification (`tests/test_long_output.py`, gate FC):
a tiny config (`d=8, 1 layer, attn_window=4, vocab=256`) runs the real
`wubu_generate_stream` loop to `generated=262144` with `ring_count=4<=slots=4`,
`steps=262144`, 94,065 tok/s, 1.916 CPU s, 0.0 MB RSS growth vs a 64-token
run. This proves the 64-bit position, ring wraparound and bounded output ring
on the real loop; it is a structural check, not a trained coherence claim.

Flat-cost caveat: the per-quarter `seg_tok_per_s` of the 262,144-token
unguarded run was `[1087.9, 1237.5, 1015.1, 917.4]`
(last/first = 0.8433), dominated by the shared host's load, not by state
growth; state sizes are fixed by config. The cross-budget ladder ratio
(longest/shortest = 1.2135) is reported separately as
`ladder_longest_over_shortest_tok_s` and is not an early/late measure. A clean
flat-cost gate needs a quiet host.

## 3. Agentic usability

### 3.1 Format and contracts

One chat template with explicit roles (`system`, `user`, `assistant`, `tool`)
and a single JSON tool-call object:

```json
{"tool": "calculator", "arguments": {"expression": "2 + 3 * 4"}}
```

- Tool calls must validate against the tool schema before execution.
- A malformed call returns a structured error to the model; the next turn must
  recover (retry or repair).
- Multi-step tasks run through an environment loop that logs every call,
  result and failure.

### 3.2 Public benchmarks and targets

Competitor anchors found via Keenable:

- **Qwen3-0.6B** (smallest Qwen): BFCL v3 overall **46.4%**, IFEval
  release-reported **64.2%** ([Village LLM Atlas](https://atlas.village.dev/models/qwen3-0-6b)).
- **Gemma 3 4B** (E4B): IFEval 0-shot **90.2%**
  ([Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)),
  BFCL v4 overall **19.6%**
  ([AIMap](https://aimap.page/en/benchmarks/model/gemma-3-4b)).

| Target | Benchmark / protocol | Threshold |
| --- | --- | --- |
| `agentic.bfcl_v3_overall` | BFCL v3 overall, prompt-based, held-out | >= 50.0% (beats Qwen3-0.6B 46.4%) |
| `agentic.ifeval_strict_prompt` | IFEval strict prompt | >= 64.2% (matches Qwen3-0.6B; stretch 90.2% Gemma 3 4B) |
| `agentic.structured_call_valid_rate` | schema-valid tool calls | >= 0.99 |
| `agentic.multi_step_tool_success` | BFCL multi-turn / API-Bank-style held-out | >= 0.50 |
| `agentic.error_recovery_rate` | injected malformed result / transient error | >= 0.50 |

Every number reports n and a Wilson 95% CI; sample sizes below `min_n` in the
config stay `UNMEASURED`. Contamination-check every prompt against training
data before scoring.

## 4. Knowledge base

Two separate sources of factual recall must be measured:

1. **In weights** — closed-book public QA.
2. **WuBuMemory retrieval** — the same checkpoint with a memory store, scored
   on the same questions.

Competitor anchors:

- Qwen3-0.6B-Base: **MMLU 52.81** (5-shot), MMLU-Redux 51.26, MMLU-Pro 24.74
  ([Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)).
- Gemma 3 4B: **MMLU 59.6**, TriviaQA 65.8 (5-shot), ARC-c 56.2 (25-shot),
  ARC-e 82.4 (0-shot)
  ([Gemma 3 4B model card](https://huggingface.co/google/gemma-3-4b-it),
  [Gemma 3 4B](https://ollama.com/library/gemma3:4b)).

| Target | Benchmark | Threshold |
| --- | --- | --- |
| `knowledge.mmlu_5shot` | MMLU 5-shot | >= 52.81% (match Qwen3-0.6B-Base; stretch 59.6% Gemma 3 4B) |
| `knowledge.arc_c` | ARC-c 25-shot | >= 56.2% |
| `knowledge.arc_e` | ARC-e 0-shot | >= 82.4% |
| `knowledge.triviaqa_5shot` | TriviaQA 5-shot | >= 65.8% |
| `knowledge.calibration_ece` | expected calibration error | <= 0.05 |
| `knowledge.abstention_auroc` | unanswerable-question detection | >= 0.80 |
| `knowledge.retrieval_gain_pp` | WuBuMemory vs weights-only, same questions | >= +5.0 pp |

Calibration and abstention are mandatory: a model that hallucinates a
confident wrong answer fails even if raw accuracy is high. The abstention set
is drawn from held-out questions with the supporting evidence removed.

### 4.1 Capacity estimate

Chinchilla puts compute-optimal training at roughly **20 tokens per
parameter** ([Hoffmann et al.](https://arxiv.org/abs/2203.15556)); small
models are often trained far past that (SmolLM2: 135M on 2T, 360M on 4T,
1.7B on ~11T tokens,
[SmolLM2](https://arxiv.org/pdf/2502.02737)). Qwen3-0.6B-Base has ~0.6B
parameters and was trained on a 36T-token-scale corpus
([Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)).

An order-of-magnitude capacity estimate: facts stored in weights are
typically bounded by a few bits per parameter. At ~2 bits/parameter:

| Params | Raw bit capacity (~2 bits/param) | Reference MMLU |
| ---: | ---: | ---: |
| 1.2M (live) | ~0.3 MB | far below Qwen3-0.6B |
| 50M | ~12.5 MB | below the 0.6B reference |
| 600M | ~150 MB | Qwen3-0.6B-Base target 52.81% |
| 4B | ~1 GB | Gemma 3 4B target 59.6% |

So the **weights-only knowledge ladder needs at least a 0.6B-parameter
smallest-rung model** to match the smallest Qwen; Gemma-3-4B-class recall
needs the 4B rung. WuBuMemory can close the practical gap at lower parameter
counts, but its retrieval gain is scored separately and may not be used to
claim weights-only fact recall.

## 5. Modalities

One trained encoder-decoder: text, image, video and audio all encode into and
decode from the same shared nested Poincaré manifold, trained jointly so the
representations absorb all data and can grok together. The project's existing
`omni` modules (nested modality balls, temporal transport, fusion, prototype
heads) and the live `--omni-encode-wav` / `--omni-encode-rgb` entry points are
plumbing until a checkpoint is trained on real data. Tokens-as-RGB is credited
to **@summerAI_O**.

Joint training: modality-balanced batches, shared manifold with per-modality
adapters and a common reconstruction/contrastive objective, so a representation
learned for one modality is usable by the others. Reference: Qwen3-Omni is one
model evaluated across 36 audio and audio-visual benchmarks
([Qwen3-Omni](https://arxiv.org/pdf/2509.17765)).

| Modality | Recognition target | Generation target | Alignment target |
| --- | --- | --- | --- |
| Image | VQAv2 val >= 62.4% (Gemma 3 4B IT 62.4 ([model card](https://ai.google.dev/gemma/docs/core/model_card_3))) | CIFAR-10 FID <= 30.0 | image->text Recall@1 >= 0.50 on paired held-out data |
| Video | UCF-101 top-1 >= 70.0% | MSR-VTT caption CIDEr >= 40.0 | video->text Recall@1 >= 0.40 |
| Audio | LibriSpeech test-clean WER <= 10.0% (Mamba speech 100h 6.3%; [Mamba speech](https://arxiv.org/html/2406.16808v1)) | LJSpeech MOS >= 3.70 (Mamba-FastSpeech2 3.76) | audio->text Recall@1 >= 0.40 |
| Text | MMLU/ARC/TriviaQA targets in §4 | coherence targets in §2 | image/text/audio/video retrieval |

These are the exact targets in `config/usable_targets.json`
(`modality.*`); each reports a real dataset, metric, n and Wilson CI.

### 5.1 Grokking criterion (held-out generalization jump)

Following the standard grokking definition, record `T_train` as the first step
where training accuracy reaches 99%, and `T_grok` as the first step where
held-out accuracy reaches the target; the delay is `T_grok - T_train`
([Systematic Empirical Study of Grokking](https://arxiv.org/pdf/2603.25009)).
A joint-manifold run counts as grokking only if:

- held-out accuracy jumps by `>= 10 pp` within a bounded window after
  memorization (`modality.grokking_heldout_jump_pp`),
- the jump is sustained through the end of the run
  (`modality.grokking_sustained`), and
- held-out accuracy clears chance at `p < 0.05`.

## 6. Capacity ladder, code limits, and the CUDA trainer

### 6.1 Physics-driven ladder

The existing physics scaling module
([`PHYSICS_BOUNDED_SCALING.md`](PHYSICS_BOUNDED_SCALING.md)) grows capacity
along the rank-nullity boundary `P_eff(N) = d_int * M_anc` with
function-preserving morphisms (nest a ball shell, widen FFN, spin loop depth)
and shrink/compress morphisms, plus the `--family-scale` family controller.
Use it to climb rungs instead of training each from scratch:

| Rung | Params | Shape / growth | Resident fp32 | Context path | Purpose |
| ---: | ---: | --- | ---: | --- | --- |
| 0 (live) | ~1.2M | 4L, d=128, byte vocab | 4.8 MB | ctx 128, window 16 | current |
| 1 | 10M | grow shells + FFN | 40 MB | 8K curriculum | cheap pipeline proof |
| 2 | 50M | d=384, 8L | 200 MB | 32K | calibration/agentic pilot |
| 3 | 250M | d=768, 12L | 1 GB | 128K | knowledge-slice pilot |
| 4 | 600M | d=1024, 28L | 2.4 GB | 1M paged | beat Qwen3-0.6B |
| 5 | 4B | d=2560+, 36L | 16 GB (int8 4 GB) | 1M paged | beat Gemma 3 4B |

Every rung is gated on matched tokens, params and seed with the efficiency
measurements below; a rung does not graduate on parameter count alone.

### 6.2 Code limits blocking the ladder (file and symbol)

| Limit | Location | Current | What it blocks |
| --- | --- | ---: | --- |
| `WUBU_MODEL_MAX_VOCAB` | [`include/wubu_model.h:37`](../include/wubu_model.h) | 32768 (was 320) | subword tokenizer (32K+) is now allocatable; the on-stack `logits[WUBU_MODEL_MAX_VOCAB]` buffers are 128 KiB each and still want heap backing |
| `WUBU_MODEL_MAX_LAYERS` | [`include/wubu_model.h:38`](../include/wubu_model.h) | 36 (was 16) | 28-layer Qwen3-0.6B / 36-layer Gemma 3 4B depth now fits the ceiling |
| `WUBU_MODEL_MAX_LOOPS` | [`include/wubu_model.h:39`](../include/wubu_model.h) | 8 | deep looped recurrence |
| `WUBU_CKPT_MAX_BYTES` | [`include/wubu_model.h:43`](../include/wubu_model.h) | 16 GiB (was 2 GiB) | cap raised; a 4B fp32 checkpoint load is UNMEASURED (only the over-cap refusal is tested) |
| `curvatures[WUBU_MODEL_MAX_LAYERS]` | [`include/wubu_model.h:644`](../include/wubu_model.h) | 36 | per-layer learned curvatures scale with the layer ceiling |
| `WUBU_KVFS_MAX_CTX_LIMIT` | [`include/wubu_kvfs.h:21`](../include/wubu_kvfs.h) | 1,048,576 | config `ctx_len` now validates up to this limit (was 65,536) |
| `WUBU_KVFS_MAX_GEN_LIMIT` | [`include/wubu_kvfs.h:22`](../include/wubu_kvfs.h) | 524,288 | outputs above 512K |
| `WUBU_KVFS_PAGER_MAX_CTX` / `MAX_GEN` | [`include/wubu_kvfs_pager.h:31`](../include/wubu_kvfs_pager.h) | 1,048,576 / 524,288 | pager caps |
| Stack logits arrays `float logits[WUBU_MODEL_MAX_VOCAB]` | [`src/wubu_model.c`](../src/wubu_model.c) lines 8373, 8379-8380, 10515, 11197, 14081, 14122, 15184, 15241, 15312, 15471-15472, 15602, 21043, 21125, 21129-21130, 21192 | 32768 | still stack-backed (128 KiB float / 256 KiB double each); heap backing is a prerequisite for a real 32K-vocab run |

2027-01-01 (gap round 3): the three capacity ceilings above now meet the
usable-model targets (36 layers, 32768 vocab, 16 GiB checkpoint). That is a
compile-time config cap only: `wubu_init` now accepts any `2 <= vocab_size <=
32768` and up to 36 layers (covered by `tests/test_capacity_behavior.c`), and
`wubu_load` refuses an over-16 GiB file (also covered there). No model with
a 32K vocab, 36 layers or a 4B fp32 checkpoint has been loaded or trained, so
those remain UNMEASURED. The live usable scorecard is 6 pass / 0 fail / 34
unmeasured.

The default byte path (`wubu_main.c` bench argmax / isfinite loops) is now
bounded by `cfg->vocab_size` through `wubu_logit_argmax_vocab`, and the
per-call softmax scratch (`cap_u`) plus the per-call logits buffers in
`src/wubu_main.c` are heap-backed / stack-only for the 256-byte default.
The remaining per-function `WUBU_MODEL_MAX_VOCAB` stack arrays in
`src/wubu_model.c` (listed above) still need heap backing before a real
32K-vocab run.

Reducing these is not cosmetic: they are the reason a subword or 4B model
cannot even be allocated in the live path. Making them config-driven (and
heap-backed where size is variable) is a prerequisite for rung 4–5.

### 6.3 What the CUDA trainer must support

`src/wubu_gpu_kernels.cu` is being rewritten by another lane; this lane only
records what the rewrite must cover for the ladder:

- `vocab_size` beyond `WUBU_MODEL_MAX_VOCAB` (subword softmax, loss and
  logits without 320-wide on-stack buffers).
- `n_layers` beyond `WUBU_MODEL_MAX_LAYERS` (28–36 layers) and the matching
  per-layer curvature arrays.
- `head_dim` 128 and `attn_window > 64` (local span 1024 + global layers).
  Current guards reject `attn_window > 64` and `delta_rank > 64`; the
  kernels define `WUBU_TRAIN_MAX_DH 64`, `WUBU_TRAIN_ATTN_MAX_DH 64` and
  `WUBU_TRAIN_DELTA_MAX_R 64`.
- Paged KV / retrieval hooks for 1M context and chunked prefill with state
  carry across chunks. The CPU path now has `--ctx-schedule` plus a token-by-
  token state carry (`wubu_step_token`), so the CUDA trainer needs the same
  contract: preserve `delta_state`, `h_state`, `conv_state` and the fixed
  `attn_window` ring across chunks, pass the absolute `pos_offset` into RoPE,
  and size the device state by config (`n_layers * n_heads * delta_rank^2`),
  not a baked constant. The current kernels reject `attn_window > 64` and
  `delta_rank > 64` and still allocate the full sequence K/V for the
  attention kernel, so neither 1M local attention nor paged KV is usable on
  device yet. A CPU-only long-context claim must say so.
- Mixed precision (bf16/fp16 weights + fp32 master), gradient checkpointing,
  and optimizer state that fits 8 GB VRAM with host offload for the 4B rung.
- Checkpoints larger than 2 GiB.

### 6.4 Efficiency law

Any training or model change reports **params**, **resident bytes**, **disk
footprint**, **energy per token**, **latency per token** and **per-domain
BPC** next to accuracy, and counts as a win only at matched tokens, params
and seed via `scripts/wubu_efficiency_pareto.py`
([`EFFICIENCY_LAW.md`](EFFICIENCY_LAW.md)).

## 7. Measurement contract and artifacts

`scripts/wubu_usable_scorecard.py`:

1. reads and validates `config/usable_targets.json`;
2. resolves a checkpoint (`--checkpoint` -> newest `checkpoints/*.wubu` ->
   a 4-step smoke checkpoint used only as a pipeline fixture);
3. reads checkpoint metadata (`ctx_len`, `attn_window`, `vocab_size`,
   `n_layers`, `d_model`, ...) only when the checkpoint is a real model,
   never from the smoke fixture;
4. runs `wubu_fast --eval --scorecard-json`, `wubu_fast --stream-gen` and
   `wubu_fast --kvfs-bench` at the exact token, needle, top-k and device
   contracts declared by each target; a mismatched probe is `UNMEASURED`;
5. parses compile-time limits from the headers;
6. merges collected measurement artifacts (`--measurements FILE`, default
   `obj/gate/usable_measurements.json`) for the trained-model targets;
7. applies the exact one-sided binomial test for targets with `chance` and
   `significance` (including NIAH), and prints per-target current value,
   target and `PASS` / `FAIL` / `UNMEASURED` plus the JSON report.

Never mark an unmeasured target as passing: missing artifacts, missing JSON
fields, n below `min_n`, missing stream-device provenance, failed
significance, or mismatched probe parameters all stay `UNMEASURED` or `FAIL`.
Malformed target specs (unsupported measurement types, incomplete artifact
paths, missing files/symbols) are rejected with exit code 2 before probing.
`--check` exits 1 unless every required target is measured and passes.

Artifact schema for the real trained-model runs (keys consumed by the
`artifact` measurements in the config):

```json
{
  "context": {
    "niah_1m": {"accuracy": 0.0, "n": 0},
    "ruler_multi_hop_1m": {"accuracy": 0.0, "n": 0},
    "ruler_13task_1m": {"avg_accuracy": 0.0, "n_tasks": 13},
    "bpc_context_gain": {
      "bpc_2k_minus_bpc_32k": 0.0, "monotonic": 0, "n_points": 5
    }
  },
  "output": {"generation_256k": {"tokens": 0, "repetition_rate": 0.0,
                                  "early_consistency": 0.0}},
  "agentic": {
    "bfcl_v3": {"overall_accuracy": 0.0, "n": 0},
    "ifeval": {"strict_prompt": 0.0, "n": 0},
    "structured_calls": {"valid_rate": 0.0, "n": 0},
    "multi_step": {"success_rate": 0.0, "n": 0},
    "error_recovery": {"success_rate": 0.0, "n": 0}
  },
  "knowledge": {
    "mmlu": {"accuracy": 0.0, "n": 0},
    "arc_c": {"accuracy": 0.0, "n": 0},
    "arc_e": {"accuracy": 0.0, "n": 0},
    "triviaqa": {"accuracy": 0.0, "n": 0},
    "calibration": {"ece": 0.0, "n": 0},
    "abstention": {"auroc": 0.0, "n": 0},
    "retrieval": {"gain_pp": 0.0, "n": 0}
  },
  "modalities": {
    "image": {"recognition": {"vqav2_val": 0.0, "n": 0},
              "generation": {"fid_cifar10": 0.0, "n": 0}},
    "video": {"recognition": {"ucf101_top1": 0.0, "n": 0},
              "generation": {"cider_msrvtt": 0.0, "n": 0}},
    "audio": {"recognition": {"wer_test_clean": 0.0, "n": 0},
              "generation": {"mos_ljsspeech": 0.0, "n": 0}},
    "alignment": {"image_text_r1": 0.0, "n": 0},
    "grokking": {"heldout_jump_pp": 0.0, "sustained": 0, "n_runs": 0}
  }
}
```

## 8. Verification

```sh
make -j2 wubu-fast
./scripts/check_all_headers.sh
python3 -m unittest tests.test_usable_scorecard -v
python3 -m unittest tests.test_long_output -v      # gate FC: guards + structural 256K
python3 scripts/wubu_long_output_eval.py --checkpoint <smoke.wubu> \
  --out obj/gate/long_output_eval.json --budget-cpu-seconds 480
python3 scripts/wubu_usable_scorecard.py --bin ./wubu_fast \
  --measurements obj/gate/long_output_eval.json \
  --json-out obj/gate/usable_scorecard.json
```

### 1.7 Reviewer fixes to the staged context path (2026-12-30)

- `--ctx-schedule` is parsed and validated in `wubu_train()` before the GPU
  dispatch (`wubu_ctx_schedule_parse`/`wubu_ctx_schedule_stage`, shared with
  the CPU loop). The device loop now applies the schedule per step: the
  trainer is allocated for the largest stage (its `T` is an upper bound and
  each step passes its own `seq_len`), so no CUDA kernel edit is needed.
  A CUDA owner still needs to confirm per-step `seq_len` growth fits 8 GB VRAM
  and that `attn_nnest` scratch sized for the largest stage is acceptable.
- Stage selection uses the resumed global step (`m->step + s`) instead of the
  local loop index, so resuming mid-ramp continues at the current stage and
  never shrinks `ctx_len` back to stage 0.
- `scripts/wubu_context_gain.py`: the no-needle control now shares the RNG
  seed with the treatment (only the needle sentence is removed), retrieval
  scoring is a reusable `score_choices()`, and the 1M RSS projection is an OLS
  fit over all measured carry points that is reported only when there are
  >= 3 points, the slope is positive and `R^2 >= 0.5` (otherwise
  `measurable: false` and `projected_rss_bytes_1m: null`).
- `tests/test_longctx_gain.py` now has 24 checks: a full-window resume case
  (`attn_window == old ctx`), a mid-ramp resume case, matched-control
  construction, retrieval scoring, and the memory-projection guards. All 22
  pass on this change and the mid-ramp/control/scoring checks fail on the
  pre-fix tree.
