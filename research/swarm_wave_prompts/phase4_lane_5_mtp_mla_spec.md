# Phase 4 Lane 5: DeepSeek-Style MTP Draft + MLA Latent KV Speculative Decode Gate
Owned files (disjoint): `src/wubu_flex_infer.c`, `include/wubu_flex_infer.h`, `tests/test_mtp_spec.c` (new), `docs/MTP_MLA_SPEC.md` (new), `scripts/wubu_mtp_spec_gate.py` (new).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-mtp-spec` (and the `test_mtp_spec` `TEST_SUITES` entry only); `scripts/wubu_regression_eval.sh` Gate `Z` (`gate_Z`, `[Z]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER` entry) and `CONFIG_SPEC` keys `gate_z_*`.
Goal:
1. Wire a multi-token-prediction (MTP) draft path into the `wubu_flex_infer` speculative decoder using the existing `wubu_mtp_*` and `wubu_speculative_verify` implementations, plus an MLA latent-KV budget path.
2. Guarantee verifier-exact greedy output: for every benchmark prompt, MTP speculative decode must return the same token sequence as verifier-only decode.
3. Measure the real acceptance rate and KV compression, and make the gate fail when the draft stops paying for itself.
Strict numeric failing gates (fail loudly, never warn):
- Fail if accepted tokens per verifier pass is below `gate_z_min_accept_tokens` (default `1.25`) on the benchmark prompt set.
- Fail if any of `gate_z_prompt_count` (default `64`) prompts differs from verifier-only greedy decode (`exact_match < 1.0`).
- Fail if MLA latent KV compression ratio is below `gate_z_mla_kv_compress_min` (default `2.0`).
- Fail if held-out BPC regresses by more than `gate_z_bpc_delta_max` (default `0.02`) versus full-KV attention.
- Fail if peak RSS ratio versus the full-KV baseline exceeds `gate_z_peak_rss_ratio_max` (default `0.75`).
Sources / graph-hop (real URLs found via `keenable`):
- A Review of DeepSeek Models' Key Innovative Techniques (MLA, MoE, MTP, GRPO) — https://arxiv.org/html/2503.11486
- Memory-bandwidth roofline for decode throughput (Grout/Qwen3 inference engine) — https://arxiv.org/html/2606.15991v2
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch. Do not implement anything outside the owned files.
