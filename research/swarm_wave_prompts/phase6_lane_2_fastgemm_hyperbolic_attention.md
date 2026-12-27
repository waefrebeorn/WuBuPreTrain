# Phase 6 Lane 2: Hardware-Aware AVX-512/FMA/int4-int8 BitBall Fused GEMM + Flash-Hyperbolic Attention (Gate AB)

Owned files (disjoint): `include/wubu_fastgemm.h` (new), `src/wubu_fastgemm.c` (new), `tests/test_fastgemm.c` (new), `docs/FASTGEMM_HYPERBOLIC.md` (new), `scripts/wubu_fastgemm_gate.py` (new), `research/swarm_wave_prompts/phase6_lane_2_fastgemm_hyperbolic_attention.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-fastgemm` plus new `SRCS`/`TEST_SUITES` entries for `wubu_fastgemm` and `test_fastgemm` only (and the existing `test_bitball` fast-flag override anchor if needed); `scripts/wubu_regression_eval.sh` Gate `AB` (`gate_AB`, `[AB]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ab_*`.

Goal:
1. Add a hardware-aware fused GEMM module that composes the existing kernels in `include/wubu_kernels.h` and the quantized matrix type `WuBuBitBallMatrix` from `include/wubu_bitball.h` — do not re-implement quantization.
2. Provide **three runtime-dispatched ISA paths** with a bit-exact probabilistic-free scalar fallback:
   - `WUBU_FASTGEMM_ISA_SCALAR` (portable C11),
   - `WUBU_FASTGEMM_ISA_AVX2` + FMA (guarded by `__AVX2__ && __FMA__`),
   - `WUBU_FASTGEMM_ISA_AVX512` + `WUBU_FASTGEMM_ISA_AVX512_VNNI` (guarded by `__AVX512F__` / `__AVX512VNNI__`).
   The active ISA must be detected at runtime (CPUID or a compiler-feature probe) and reported in the gate JSON; forcing an unsupported ISA must fail closed.
3. Implement **int4/int8 BitBall fused GEMM**: quantized weights are consumed directly from their packed representation (no fp32 weight expansion), applying per-group scale folding per the INTEGER-EXACT microscaling rule; all tile sizes (`block_k`, `block_n`), clamp bounds and scale steps live in `WuBuFastGemmCfg`.
4. Implement **block-tiled Flash-Hyperbolic attention** (`wubu_fast_hyper_attn`): project Q/K to the tangent space at the origin with `wubu_klog_map_zero_f32`, compute block scores using the existing hyperbolic distance/attention primitives, softmax with online max rescaling, and map back with `wubu_kexp_map_zero_f32`. No hardcoded block size or curvature — all passed in the call.
5. `tests/test_fastgemm.c` must test: parity of all three ISA paths on the same shapes, forced-unsupported-ISA rejection, block-boundary tail handling (odd K, odd N), the maximum-interior-ball case (`max_bn2` close to 1), and reference-vs-flash score parity. `scripts/wubu_fastgemm_gate.py` enforces the numeric thresholds and exits non-zero on any violation.

Strict numeric failing gates (fail loudly, never warn):
- ISA parity: max absolute difference between scalar, AVX2 and AVX-512 outputs on the reference shape must be `<= gate_ab_isa_parity_max_err` (default `1e-6`).
- Throughput: the fast path must reach `>= gate_ab_min_gflops` (default `4.0`) single-core GFLOPS on the reference GEMM AND be `>= gate_ab_min_speedup` (default `1.5`) times the scalar baseline measured in the same run.
- Memory traffic: the BitBall fused path must read `<= gate_ab_max_weight_byte_ratio` (default `0.25`) times the fp32 weight bytes (measured by a counter probe; a claim in a comment is not sufficient).
- Flash-Hyperbolic parity: block-tiled hyperbolic attention scores must match the dense hyperbolic reference within `gate_ab_attn_score_max_err` (default `1e-5`), with `max_bn2 <= gate_ab_attn_bn2_max` (default `0.999`) and 0 NaN/Inf.
- `>= gate_ab_min_shapes` (default `6`) shape configurations including non-multiple tile tails must pass; a single failure fails the gate.
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- SGLang CPU MoE INT4 W4A8 VNNI fast path — https://github.com/sgl-project/sglang/pull/57155
- vnni-llm (hand-written AVX-512 VNNI INT4 engine) — https://github.com/MaheshBhushan/vnni-llm
- genesis-kernel (AVX-512 fused NF4 / Q4_K kernels) — https://github.com/Anuar81/genesis-kernel
- Integer-Exact Microscaling — https://arxiv.org/pdf/2611.00486.pdf
- FairyFuse (multiplication-free ternary fused CPU kernels) — https://arxiv.org/html/2604.20913v1
- x86 CPU MoE / multimodal cross-pollination (ISA dispatch notes) — https://github.com/justinchuby/inference-runtime-skills/blob/main/docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md
- Fisher-Rao Geodesic Attention — https://arxiv.org/html/2611.36027v1
- BusemannFormer (horospherical hyperbolic attention) — https://arxiv.org/pdf/2611.27167
- hyperbolix (hyperbolic DL operator parity reference) — https://arxiv.org/pdf/2609.28248v2
- Klein Neural Networks++ — https://arxiv.org/abs/2611.40824
- Non-Euclidean Attention Framework — https://arxiv.org/html/2608.10416

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AB` green; commit cleanly on branch. Do not implement anything outside the owned files and shared hot-file anchors.
