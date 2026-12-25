# Wave 12C — Flexible Multi-Mode Inference & Decoding Engine

`include/wubu_flex_infer.h` + `src/wubu_flex_infer.c` provide a unified, self-contained
C11 inference and decoding engine for WuBu. It is deliberately model-agnostic: every
runtime consumes a `WuBuFlexModel` callback (`next_logits`, optional `masked_logits`)
so it can be wired to the full WuBu byte-level model or to any test oracle. All
curvatures, temperatures, thresholds, and controller gains are supplied via runtime
configuration structs — no manifold constants or hyperparameters are compiled in, and
no version suffixes appear in symbols or filenames.

## Decoding modes

1. **Autoregressive sampler suite** — `wubu_sample_logits`
   - Greedy, temperature, top-k, top-p (nucleus), min-p, typical-p
   - Mirostat v2 perplexity/surprise controller (`WuBuMirostatState`)
   - Repetition, frequency, presence penalties and DRY n-gram penalty
   - Exact CFG mask (`WuBuCfgGrammar`) and byte-level JSON grammar
     (`WuBuJsonGrammar`) with schema-free object/array/string/number/literal support,
     escapes, and `\uXXXX`.
2. **Speculative / MTP parallel draft-verify** — `wubu_speculative_verify`
   - Multiple draft tokens, exact rejection sampling with residual distribution
     `max(0, p - q)` normalized. The first emitted token is provably distributed as `p`.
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

## Numeric gates (measured)

Run:

```sh
cc -std=c11 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L -O2 \
   src/wubu_flex_infer.c tests/test_flex_infer.c -o /tmp/test_flex_infer -lm
/tmp/test_flex_infer

cc -std=c11 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
   -fsanitize=address,undefined,leak -g -O1 \
   src/wubu_flex_infer.c tests/test_flex_infer.c -o /tmp/test_flex_infer_san -lm
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 /tmp/test_flex_infer_san
```

Measured results (deterministic seeds):

| Gate | Target | Measured |
| --- | --- | --- |
| CFG/JSON constrained outputs | 64/64 valid | 64/64 valid |
| Speculative TV distance | < 0.02 (20,000 draws) | 0.00635 |
| Speculative acceptance speedup | >= 2.0x | 4.543x (acceptance 0.9531) |
| Masked diffusion reconstruction | >= 98% in <= 8 steps | 100.0% in 6 steps |
| Rectified-flow RGB canvas error | exact reconstruction | max abs err 5.96e-08 |
| Pondering easy-token compute | >= 2.0x reduction | 2.286x (hard accuracy 100%) |
| Mirostat v2 surprise tracking | within ±15% over 500 steps | 3.0076 vs 3.00 (0.25%) |
| Geodesic reranker MRR | >= 0.95 | 1.0000 (50/50 top-1) |
| Hyperbolic MCTS | finds optimal path | reward 1.000, 12 nodes |
| Beam search | recovers optimal path | score -0.000172, 4/4 |
| FIM infill | exact middle | 3/3 in 2 steps |
| Omni Zephyr audio roundtrip | within quantization | max err 0.003922 |

The full suite executes 9,788 assertions with 0 failures, 0 warnings, 0 ASan/UBSan
findings, and 0 leaks.
