# Wave 12C — Flexible Multi-Mode Inference & Decoding Engine

`include/wubu_flex_infer.h` + `src/wubu_flex_infer.c` provide a unified, self-contained
C11 inference and decoding engine for WuBu. It is deliberately model-agnostic: every
runtime consumes a `WuBuFlexModel` callback (`next_logits`, optional `masked_logits`)
so it can be wired to the full WuBu byte-level model or to any test oracle. The test
suite exercises both: most gates are algorithm-mechanics unit tests driven by synthetic
oracle callbacks, while `test_real_model_integration` wires a real initialized
`WuBuModel` into the engine (see "Test taxonomy" below). All curvatures, temperatures,
thresholds, and controller gains are supplied via runtime configuration structs — no
manifold constants or hyperparameters are compiled in, and no version suffixes appear
in symbols or filenames.

## Decoding modes

1. **Autoregressive sampler suite** — `wubu_sample_logits`
   - Greedy, temperature, top-k, top-p (nucleus), min-p, typical-p
   - Mirostat v2 perplexity/surprise controller (`WuBuMirostatState`)
   - Repetition, frequency, presence penalties and DRY n-gram penalty
   - Exact CFG mask (`WuBuCfgGrammar`) and byte-level JSON grammar
     (`WuBuJsonGrammar`) with schema-free object/array/string/number/literal support,
     escapes, and `\uXXXX`.
2. **Speculative / MTP parallel draft-verify** — `wubu_speculative_verify`,
   `wubu_speculative_verify_greedy`, `wubu_mtp_spec_decode`
   - Multiple draft tokens, exact rejection sampling with residual distribution
     `max(0, p - q)` normalized. The first emitted token is provably distributed as `p`.
   - `wubu_mtp_spec_decode` stochastic mode draws each draft proposal from the
     draft row conditioned on the chain it actually rolled forward and verifies
     those exact proposals against target rows sharing the same prefix, so the
     emitted sequence is distributed exactly as the target model (greedy mode
     remains token-identical to verifier-only greedy decoding).
   - Accumulating `WuBuSpecStats` reports acceptance rate and measured target-call speedup.
3. **Masked diffusion / rectified-flow canvas** — `wubu_diffusion_unmask`,
   `wubu_rectified_flow_integrate`
   - Parallel confidence-based unmasking of token grids in a fixed step budget.
   - Rectified-flow Euler integration for RGB canvases with arbitrary velocity fields.
4. **Test-time compute**
   - `wubu_beam_search` with length-normalized beam scoring and optional EOS.
   - `wubu_hyperbolic_mcts` with Poincare-ball action embeddings and hyperbolic
     exploration scaling in UCT selection.
   - `wubu_best_of_n_consensus` embeds tangent candidates into a Poincare ball, computes
     the geodesic Frechet mean, and selects the candidate nearest the consensus.
5. **Adaptive looped-ball pondering** — `wubu_ponder_decode`
   - Runs 1..N loops per token; exits early when logit entropy or hidden-state curvature
     (RMS delta) converges. Reports loop counts for compute accounting.

## Usage modes

1. **Streaming chat / completion** — `wubu_flex_generate`, `wubu_flex_engine_generate`
   with `WuBuStreamTokenFn`, stop tokens, and full sampler configuration.
2. **Fill-in-the-Middle (FIM)** — `wubu_flex_fim` uses a bidirectional masked-logits
   callback and confidence-threshold parallel filling.
3. **CanvasGPT 2D page editing** — `WuBuCanvas2D` with cursor moves, cell put/erase,
   row fill, region copy, patch get/put, and deterministic FNV-1a hashing.
4. **Structured JSON / tool calls** — `wubu_json_grammar_*`, `wubu_flex_tool_call`
   emits a validated `{"tool":...,"arguments":...}` envelope under grammar masking.
5. **Hyperbolic embedding / geodesic retrieval / reranking** — Poincare exp/log,
   Mobius addition, geodesic distance, Frechet mean, `wubu_geodesic_rerank` (MRR gate).
6. **Omni multimodal unified I/O dispatcher** — `WuBuOmniDispatcher` routes text,
   Zephyr audio, pixel RGB, and video payloads to registered handlers, with codecs and
   per-modality counters/checksums.

## Unified engine

`WuBuFlexEngine` wraps the model, sampler, ponder configuration, generation config, and
JSON grammar depth. `wubu_flex_engine_generate` dispatches `STREAM_CHAT`, `COMPLETION`,
`STRUCTURED_JSON`, `TOOL_CALL`, and `PONDER`. `wubu_flex_mode_name` names all fourteen
modes. The payload-specific modes (FIM, canvas, diffusion, speculative, beam, MCTS,
Best-of-N, reranking, Omni) expose dedicated entry points in the same header.

## Test taxonomy (honest labeling)

`tests/test_flex_infer.c` deliberately separates two kinds of evidence:

1. **Algorithm-mechanics unit tests (oracle callbacks).**
   `test_sampler_suite`, `test_cfg_and_json_gate`, `test_speculative_gate`,
   `test_diffusion_gate`, `test_pondering_gate`, `test_beam_search`,
   `test_hyperbolic_mcts`, `test_best_of_n_consensus`, `test_geodesic_reranker_mrr`,
   `test_streaming_chat_and_completion`, `test_fim_usage`, `test_canvas_ops`, and
   `test_omni_dispatcher` drive the decoders with deterministic synthetic callbacks
   (`random_logits_cb`, `beam_fn`, `fim_masked_logits_cb`, `ponder_cb`,
   `diffusion_oracle_fn`, `counting_model_cb`, ...) or hand-written arrays. They prove
   that each algorithm obeys its own contract (masking, rejection sampling, beam
   scoring, early exit, ...). They are **not** evidence that a trained WuBu model
   decodes well, because the target logits are supplied by the test itself.

2. **Real-model integration test (non-oracle).**
   `test_real_model_integration` initializes a tiny `WuBuModel` with `wubu_init()` and
   feeds its genuine byte-level logits to `wubu_flex_infer` via a `WuBuFlexModel`
   callback. Nothing is hand-crafted: greedy is checked against an independent model
   argmax rollout (6/6 match, RNG-independent), Mirostat runs 16 real-logit steps and
   reports finite surprise/entropy, beam search is checked for `beam_width=1 == greedy`
   and for direct re-scoring of its returned beam (score -16.486510, rescore
   -16.486510), and JSON-constrained decoding produces 4/4 parser-valid documents
   while the model's unmasked top-1 byte (171) is provably masked out by the JSON
   grammar.

3. **Stochastic MTP exactness gate (closed-form oracle).**
   `tests/test_flex_infer_mtp_exact.c` drives `wubu_mtp_spec_decode` with a 4-token
   Markov target and a deliberately mismatched draft model, then compares the
   empirical two-token histogram against the closed-form target joint distribution.
   Gate: total-variation distance `< 0.02` over 120,000 draws. Measured `0.00248`
   after the proposal-chain repair versus `0.16368` before it; greedy exactness
   (6/6 prompts) and self-draft exactness (TV `0.00380`) are also asserted.

All gates are wired into the repository Makefile so they always compile and run:
`make all` (builds `wubu_pretrain`/`wubu`, which now link `wubu_flex_infer.c`),
`make test`, `make test-all`, `make san`, `make san-all`, and `make clean`.

## Numeric gates (measured)

Run the repository gates:

```sh
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

The standalone (outside-Make) commands still work too:

```sh
cc -std=c11 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L -O2 \
   src/wubu_flex_infer.c src/wubu_model.c \
   src/wubu_plato_key.c src/wubu_plato_absorb.c src/wubu_register.c \
   src/wubu_tiling.c src/wubu_space.c src/wubu_hive.c src/wubu_opt.c \
   src/wubu_pretrain.c src/wubu_bench.c src/wubu_ball_attn.c src/wubu_omni.c \
   src/wubu_kvfs.c src/wubu_kvfs_pager.c \
   tests/test_flex_infer.c -o /tmp/test_flex_infer -lm -lpthread
/tmp/test_flex_infer
```

### Algorithm-mechanics unit gates (synthetic oracle callbacks)

| Gate | Target | Measured |
| --- | --- | --- |
| CFG/JSON constrained outputs | 64/64 valid | 64/64 valid |
| Speculative TV distance | < 0.02 (20,000 draws) | 0.00635 |
| Speculative acceptance speedup | >= 2.0x | 4.543x (acceptance 0.9531) |
| Stochastic MTP TV distance (`test_flex_infer_mtp_exact`) | < 0.02 (120,000 draws) | 0.00248 (was 0.16368) |
| Masked diffusion reconstruction | >= 98% in <= 8 steps | 100.0% in 6 steps |
| Rectified-flow RGB canvas error | exact reconstruction | max abs err 5.96e-08 |
| Pondering easy-token compute | >= 2.0x reduction | 2.286x (hard accuracy 100%) |
| Mirostat v2 surprise tracking | within ±15% over 500 steps | 3.0076 vs 3.00 (0.25%) |
| Geodesic reranker MRR | >= 0.95 | 1.0000 (50/50 top-1) |
| Hyperbolic MCTS | finds optimal path | reward 1.000, 12 nodes |
| Beam search | recovers optimal path | score -0.000172, 4/4 |
| FIM infill | exact middle | 3/3 in 2 steps |
| Omni Zephyr audio roundtrip | within quantization | max err 0.003922 |

### Real-model integration gate (tiny initialized `WuBuModel`, no oracle targets)

| Gate | Target | Measured |
| --- | --- | --- |
| Real-logit sanity | non-degenerate entropy in (0, 8] bits | 7.8389 bits |
| Greedy vs independent argmax rollout | exact 6/6 match, RNG-independent | 6/6 match |
| Mirostat on real logits | 16 steps, finite surprise/entropy | 16 tokens, surprise 100.7365, mean entropy 7.8294 bits |
| Beam width 1 == greedy | exact identity | exact match, score matches rescore |
| Beam width 4 rescoring | score == direct model rescore | -16.486510 == -16.486510 |
| JSON-constrained decoding | valid JSON on real logits | 4/4 valid, raw top-1 byte (171) masked out |

The full suite executes 9,812 assertions with 0 failures, 0 warnings, 0 ASan/UBSan
findings, and 0 leaks.
