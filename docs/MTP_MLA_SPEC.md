# MTP Draft + MLA Latent-KV Speculative Decode

This document describes the deepseek-style multi-token-prediction (MTP) draft
path and the multi-head latent attention (MLA) latent-KV budget path wired
into `wubu_flex_infer`.

## 1. Structures and entry points

`include/wubu_flex_infer.h` exposes:

- `WuBuMtpDraftLogitsFn` — deterministic draft callback filling `vocab`
  unnormalized logits for the next token given a context of tokens.
- `WuBuMtpSpecConfig` — `n_draft` (draft tokens per verifier pass), `greedy`
  (exact greedy verification), stop-token fields and an optional
  `mla_kv` budget pointer.
- `wubu_mtp_spec_decode()` — drafts `n_draft` tokens (via the MTP callback,
  falling back to the target when no callback is supplied), verifies them
  against the target model and emits exact target tokens.
- `wubu_speculative_verify_greedy()` — greedy-exact verifier over the same
  `draft_probs` / `target_probs` row layout used by the lossless stochastic
  `wubu_speculative_verify()`.
- `WuBuMlaKvBudgetConfig` / `WuBuMlaKvBudget` — per-token and total byte
  budgets, plus the compression ratio.
- `wubu_flex_kv_cache_init()` / `wubu_flex_kv_cache_free()` — full-KV
  (`2 * n_heads * d_head` elements per token per layer) and MLA latent-KV
  (`d_latent + d_rope` elements per token per layer) storage layouts.

Every tunable (draft length, sequence cap, model shape, thresholds) is passed
through configuration or CLI; no manifold constants or hyperparameters are
compiled in.

## 2. Greedy-exact verification

For a drafted token `d_i` and the target distribution `p_i` at the same
context:

1. If `argmax(d_i) == argmax(p_i)`, accept `d_i` and continue.
2. Otherwise emit `argmax(p_i)` (the correction token) and discard the rest of
   the draft chain.
3. If every drafted token matched, emit the target's bonus token
   `argmax(p_{n_draft})`.

This is the standard rejection-free greedy verification rule and is
token-identical to verifier-only greedy decoding on every prompt.

For the stochastic path (`greedy = 0`) the draft head draws each proposal
`x_i ~ q_i` from the draft distribution conditioned on the drafted chain it
actually rolls forward. Verification then compares those exact proposals with
the target rows conditioned on the same prefix: accept `x_i` with probability
`min(1, p_i(x_i)/q_i(x_i))`, or emit a residual sample from
`max(0, p_i - q_i)` and stop. If all proposals are accepted the bonus token is
drawn from `p_{n_draft}`. The emitted sequence is therefore distributed
exactly as the target model. `tests/test_flex_infer_mtp_exact.c` locks this in
with a closed-form 4-token Markov oracle: total-variation distance `< 0.02`
over 120,000 draws (measured `0.0025` after the fix, versus `0.1637` before
the proposal-chain repair).

Statistics tracked in `WuBuMtpSpecStats`:

- `accepted_per_pass = accepted_tokens / verifier_passes`
- `acceptance_rate = accepted_tokens / draft_tokens`
- `speedup = emitted_tokens / verifier_passes`
- `full_kv_bytes`, `latent_kv_bytes`, `kv_compression_ratio` when an MLA
  budget is attached.

## 3. MTP draft path

The draft head is a callback, so any model can be wired: the gate uses the
existing `WuBuMtp` (multi-token prediction) module from `wubu_flex_train`,
exposing its head-0 logits over the causal context window. During each
verifier pass the draft head rolls out `n_draft` tokens autoregressively on
its own chain; the target model scores the drafted prefix and provides the
bonus row. The head-0 callback mirrors `mtp_compute()` without touching
gradients.

## 4. MLA latent-KV budget path

MLA compresses the per-token KV cache from the full
`2 * n_heads * d_head` elements (K and V for every head) to the latent plus
decoupled RoPE key `d_latent + d_rope` elements. The compression ratio is

```
ratio = (2 * n_heads * d_head) / (d_latent + d_rope)
```

The speculative decoder accepts an optional `mla_kv` budget: the sequence
length is clamped to `max_seq`, and the emitted stats report the estimated
full and latent KV byte footprints together with the compression ratio. The
KV cache allocator provides matching full and latent storage layouts so the
peak-RSS gate measures the same layouts end to end.

## 5. Strict gate

`scripts/wubu_mtp_spec_gate.py` (make target `eval-mtp-spec` and regression
Gate Z) fails loudly when any bound is violated:

| Metric | Default bound |
| --- | --- |
| Accepted tokens per verifier pass | `>= gate_z_min_accept_tokens` (1.25) |
| Verifier-exact greedy prompts | `exact_match == 1.0` over `gate_z_prompt_count` (64) |
| MLA latent-KV compression | `>= gate_z_mla_kv_compress_min` (2.0) |
| Held-out BPC delta (latent vs full KV) | `<= gate_z_bpc_delta_max` (0.02) |
| Peak RSS ratio (latent vs full KV) | `<= gate_z_peak_rss_ratio_max` (0.75) |

The gate trains a tiny `WuBu` checkpoint (full-KV and MLA-rank latent-KV) on a
deterministic corpus, trains a `WuBuMtp` draft head on the same bytes, runs
the 64-prompt exact-match benchmark, compares held-out validation BPC between
full-KV attention (`--mla-rank 0`) and MLA latent-KV attention, and compares
peak RSS of both KV-cache layouts.

## 6. Latest gate verification (main)

Measured on main after the all-on backward fixes (`c95f822`, `65ae009`):

| Metric | Measured | Bound |
| --- | --- | --- |
| Accepted tokens per verifier pass | 1.675 | `>= 1.25` |
| Verifier-exact greedy prompts | 1.000 (64/64) | `== 1.0` |
| MLA latent-KV compression | 3.200 | `>= 2.0` |
| Held-out BPC delta (latent vs full KV) | -0.7497 (latent 1.2183, full 1.9680) | `<= 0.02` |
| Peak RSS ratio (latent vs full KV) | 0.132 | `<= 0.75` |

Caveat: with the all-on default `ssm_mask` covering every layer of the tiny
config, the gate's training run routes through the Ball-SSM path and the MLA
attention branch is not exercised; the latent-vs-full BPC delta is then
driven by the extra-parameter init draw. Training the same tiny config with
`--ssm-layers 0 --attn-window 64` leaves both arms at ~4.0 BPC (the attention
path does not yet learn at tiny scale).

## 7. References

- A Review of DeepSeek Models' Key Innovative Techniques (MLA, MoE, MTP,
  GRPO): https://arxiv.org/html/2503.11486
- Memory-bandwidth roofline for decode throughput (Grout/Qwen3 inference
  engine): https://arxiv.org/html/2606.15991v2
