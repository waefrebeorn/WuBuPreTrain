# WuBu Scaling Ladder Survey

**Status:** proposal only. No scale-ladder training run or scaling-law fit was
executed for this document. Every rung beyond the existing tiny mechanics suite
is marked `UNMEASURED`; none is a scaling win.

This survey complements the capacity ladder in
[`USABLE_MODEL_DESIGN.md`](USABLE_MODEL_DESIGN.md) §6 and the bidirectional
morphism contract in [`PHYSICS_BOUNDED_SCALING.md`](PHYSICS_BOUNDED_SCALING.md).

## 1. Budget basis (online-verified)

Chinchilla trained 70M–16B parameter models on 5B–500B tokens and found that
parameters and training tokens should grow in equal proportion; its 70B model
used 1.4T tokens, or roughly 20 tokens per parameter
([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)). A replication
attempt reports that the paper's third (parametric) estimate was inconsistent
with the first two approaches and suffered from optimizer/rounding issues, while
its re-derivation is compatible with the first two methods
([Besiroglu et al., 2024](https://arxiv.org/abs/2404.10102)). A later
robustness study finds the approximately 20:1 ratio and the core scaling policy
survive several parameter-count interpretations and structured perturbations
([Miranda et al., 2025](https://arxiv.org/abs/2509.23963)).

**Use:** `D = 20N` is the planning budget for each rung, not an assumed WuBu law
and not a quality claim. WuBu's byte tokenizer, nested geometry, and tiny
training runs were not part of the Chinchilla experiments. Record the actual
tokenizer, token count, and held-out BPC at every rung; only a local fit at
matched tokens, parameters, and seed can justify changing the ratio.

## 2. Rungs and token budgets

| Rung | Params | Shape / growth | Planning tokens (`20N`) | Train state (`16 B/param`, no activations) | RTX 5050 8 GB feasibility |
| ---: | ---: | --- | ---: | ---: | --- |
| 0 (live) | ~1.2M | 4L, d=128, byte vocab | 24M | 19 MB | Fits easily |
| 1 | 10M | grow shells + FFN from rung 0 | 200M | 160 MB | Fits easily |
| 2 | 50M | d=384, 8L scaffold | 1B | 800 MB | Fits with normal activation budget |
| 3 | 150M+ (existing 250M point) | d=768, 12L scaffold | 3B at 150M; 5B at 250M | 2.4 GB; 4 GB | 150M fits; 250M requires measured activation/gradient-checkpoint fit |
| 4 | 600M | d=1024, 28L | 12B | 9.6 GB | **Does not fit** without host offload/sharding |
| 5 | 4B | d=2560+, 36L | 80B | 64 GB | **Host-structural only**; not trainable natively on 8 GB |

The `16 B/param` lower bound is weights + gradients + two AdamW moments. The
family estimator additionally charges recurrent/KV state, activations, and
runtime overhead (`4 * weights + state + 2 * activations + 32 MB`), so the real
training footprint is higher and must be measured before any rung is called
feasible. The table therefore establishes memory barriers, not throughput or
wall-clock promises.

The RTX 5050 target has 8 GB GDDR6, a 128-bit memory interface, 2560 CUDA cores,
and a 130 W board power ([NVIDIA](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5050/),
[TechPowerUp](https://www.techpowerup.com/gpu-specs/geforce-rtx-5050.c4220)).
The 96 GB host RAM is the deployment machine input, not a GPU specification; it
can hold offloaded 4B optimizer state but does not make 4B GPU training on one
8 GB card practical.

## 3. Code gates by rung

From `include/wubu_model.h` and the limits table in
[`USABLE_MODEL_DESIGN.md`](USABLE_MODEL_DESIGN.md) §6.2:

- **Vocab:** `WUBU_MODEL_MAX_VOCAB = 320` and fixed stack logits arrays block a
  32K+ subword tokenizer at every rung. Byte-token and subword-token BPC are
  not interchangeable; every rung must declare its tokenizer.
- **Depth:** `WUBU_MODEL_MAX_LAYERS = 16` allows rungs 0–3 but blocks the 28L
  rung 4 and 36L rung 5. Per-layer curvature arrays have the same limit.
- **Checkpoint:** `WUBU_CKPT_MAX_BYTES = 2 GiB` allows through rung 3; rung 4's
  fp32 checkpoint is ~2.4 GB and rung 5's is ~16 GB.
- **Context:** the CPU path supports scheduled long context and state carry,
  but the CUDA trainer still rejects `attn_window > 64` and `delta_rank > 64`
  and retains full-sequence K/V. Do not claim 1M-context GPU feasibility until
  the paged/state-carry CUDA contract lands.
- **Morphisms:** `--family-scale` grows nested shells, FFN width, and loop
  depth; it deliberately preserves `d_model`, `n_heads`, vocabulary, and
  attention geometry. A change to d=384/768/1024/2560 requires a new base
  scaffold, not a morphism from the previous rung.

## 4. Physics-morphism climb plan

1. **Pin rung 0.** Use the existing base checkpoint, seed 42, a fixed corpus
   and validation file with recorded SHA-256 hashes, and baseline BPC/`max_bn2`.
2. **Grow capacity exactly.** Apply `nest_ball` and/or `widen_ffn` through
   `wubu_fast --family-scale` with `--scale-max-bpc-delta`,
   `--scale-energy-floor`, and `--scale-interior-bound`. Accept a growth only
   when the growth logits max-abs delta is zero, reload parity is within
   tolerance, BPC is guarded, and `max_bn2` stays below the configured interior
   bound.
3. **Train the grown rung.** Continue with the same seed/data stream and the
   rung's token budget. Do not claim a win from capacity growth alone: exact
   growth preserves the old function and inherits its quality ceiling.
4. **Climb geometry seams explicitly.** Rung 2 (50M), rung 3 (150M/250M), and
   above change model geometry. Materialize the new scaffold, grow shells/FFN
   into the rung's parameter band, then verify the same equality and BPC guards.
5. **Guard and roll back.** Use `fold_ffn`/`merge_ball_best`/`relax_loop` only
   with held-out BPC retention and `max_bn2` guards. Report the measured
   post-shrink BPC delta; do not present a morphism as a free quality gain.
6. **Graduate only after measurement.** A rung graduates when its pinned
   measurement ledger has same-seed runs, matched tokenizer/tokens, and a
   documented BPC/`max_bn2`/memory result. The next rung is blocked while any
   code gate in §3 is still unmet.

## 5. Pinned measurement contract

Every rung record must include: git commit, exact command, seed, corpus and
validation SHA-256, tokenizer/vocab size, tokens seen, parameters, resident
GPU/CPU bytes, disk footprint, `max_bn2`, per-domain held-out BPC, latency per
token, energy per token, and growth/reload parity. Use seeds `42,43,44` for a
claim; a single seed is a pilot only. The existing in-tree mechanics baseline
that can be pinned is the seed-42 family test on a synthetic 14-word corpus:

| Checkpoint | Layout | Params | BPC | Status |
| --- | --- | ---: | ---: | --- |
| base | 2L, d=64, ff=128 | 107,842 | 0.8172 | Measured mechanics only |
| `edge_cpu_nano` | 3L, ff=128 | 145,219 | 0.8172 | Exact-growth mechanics |
| `edge_cpu_small` | 7L, ff=400 | 660,295 | 0.8172 | Exact-growth mechanics |

These numbers are recorded in [`WUBU_MODEL_FAMILY.md`](WUBU_MODEL_FAMILY.md) and
are not language-quality or scaling-law evidence. For new rungs, use this
command skeleton with the coordinator-approved corpus and step count:

```bash
./wubu_fast --train <train.txt> --val <val.txt> --scale <preset> \
  --steps <N> --batch <B> --ctx-len <C> --seed 42 \
  --save <checkpoints/rung.wubu>
./wubu_fast --eval <checkpoints/rung.wubu> --val <val.txt>
```

For a capacity-only checkpoint:
```bash
./wubu_fast --family-scale --load <base.wubu> --save <grown.wubu> \
  --val <val.txt> --family-target-params <N> \
  --scale-max-bpc-delta 0.05 --scale-energy-floor 0.99 \
  --scale-interior-bound 0.80 --family-report <grown.json>
```

## 6. Open blockers before a real ladder run

- Replace compile-time vocab/layer/checkpoint limits with config-driven,
  heap-backed paths.
- Add CUDA support for the target attention window, recurrent state carry, and
  paged K/V; measure activation memory at rung 2 and rung 3.
- Provide a subword tokenizer and a corpus/validation pair with stable hashes.
- Obtain the coordinator-approved exact heavy-run commands and seed set; this
  survey intentionally ran no heavy training and makes no scaling-win claim.
