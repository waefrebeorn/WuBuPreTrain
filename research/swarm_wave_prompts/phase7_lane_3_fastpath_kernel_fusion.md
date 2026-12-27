# Phase 7 Lane 3: Hot-Path Fusion (RMSNorm / Softmax / BitBall) and Measured `wubu_fast` Throughput (Gate AH)

Owned files (disjoint): `include/wubu_fastpath.h` (new), `src/wubu_fastpath.c` (new), `tests/test_fastpath.c` (new), `docs/FASTPATH.md` (new), `scripts/wubu_fastpath_gate.py` (new), `research/swarm_wave_prompts/phase7_lane_3_fastpath_kernel_fusion.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-fastpath` plus new `SRCS`/`TEST_SUITES` entries for `wubu_fastpath` and `test_fastpath` only; `include/wubu_model.h` config field `fastpath`; `src/wubu_model.c` hot-path RMSNorm/softmax call site only; `scripts/wubu_regression_eval.sh` Gate `AH` (`gate_AH`, `[AH]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ah_*`.

Goal:
1. Add a runtime-dispatched fused control-path module that composes the existing kernels (`include/wubu_kernels.h` `wubu_krmsnorm_f32`, `include/wubu_bitball.h`, `wubu_rmsnorm_fwd_f32`/softmax) — do not re-implement quantization or a second GEMM.
2. Provide three runtime-dispatched paths with a bit-parity scalar fallback: `WUBU_FASTPATH_SCALAR`, `WUBU_FASTPATH_AVX2`, `WUBU_FASTPATH_AVX512`. The active ISA must be detected at runtime and reported in the gate JSON; forcing an unsupported ISA must fail closed.
3. Implement the fused control operations: residual-add + RMSNorm + scale, online-softmax (single pass with running max), and BitBall int4/int8 fused GEMM dispatch that consumes packed weights directly (no fp32 weight expansion). All tile sizes, clamp bounds, scale steps, ISA choice and block sizes live in `WuBuFastPathCfg`.
4. Wire the fused path into the live `wubu_model.c` forward/backward behind `WuBuConfig.fastpath` (`0` = scalar baseline, `1` = fused dispatch), preserving exact semantics at `fastpath = 0`.
5. Measure with `CLOCK_PROCESS_CPUTIME_ID` (never wall-clock) so host contention cannot fake a speedup; report per-op speedup, full-model `wubu_fast` tok/s at 1 and 4 workers, and held-out BPC in the same run.
6. `tests/test_fastpath.c` must cover odd dimension tails, forced unsupported ISA rejection, and scalar-vs-fused parity; `scripts/wubu_fastpath_gate.py` fails closed on any violation.

Strict numeric failing gates (fail loudly, never warn):
- scalar-vs-fused max relative error `<= gate_ah_parity_max_rel` (default `1e-6`) across `>= gate_ah_min_shapes` (default `8`) shapes including odd tails; `0` NaN/Inf.
- RMSNorm fused speedup `>= gate_ah_min_rmsnorm_speedup` (default `2.0`) and softmax speedup `>= gate_ah_min_softmax_speedup` (default `1.5`) vs the scalar baseline measured in the same run.
- full-model `wubu_fast` throughput `>= gate_ah_min_toks` (default `12000`) tok/s AND `>= gate_ah_min_toks_speedup` (default `1.3`) times the scalar baseline; held-out BPC delta `<= gate_ah_max_bpc_delta` (default `0.005`).
- hot-path scalar `exp`/`log` calls `== 0` (runtime counter probe); forced-unsupported ISA rejected.
- 4-worker tok/s `>= gate_ah_min_worker_scaling` (default `1.5`) times 1-worker, with per-core drop `<= gate_ah_max_contention_drop` (default `0.35`).
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- thox-edge-ops: six fused inference operators for edge small models — https://thox.ai/research/papers/thox-edge-ops
- inference-runtime-skills (x86-avx512-amx-numa; fuse ADD+RMSNorm+MUL in one SIMD pass) — https://github.com/justinchuby/inference-runtime-skills/blob/main/skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md
- Kernel Fusion on CPU: llama.cpp RMS_NORM + MUL — https://moderncpp.dev/articles/llama-cpp-fusion-rms-norm
- ONNX Runtime AVX2 LayerNorm/RMSNorm MLAS kernel — https://github.com/microsoft/onnxruntime/pull/31973
- Blaze: Portable ML Compilation From Plain Loops — https://arxiv.org/html/2612.13627v1
- Kimi Delta Attention Inference on AMX CPUs — https://arxiv.org/html/2612.12960
- gufo fused QKV RMSNorm/RoPE commit (byte-exact block) — https://github.com/gufo-org/gufo/commit/87d79697e667b7783520784f3e32f9442ea1b1e5

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), `scripts/check_all_headers.sh --json` (pass), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AH` green; commit cleanly on branch (do NOT push). Do not implement anything outside the owned files and shared hot-file anchors.
