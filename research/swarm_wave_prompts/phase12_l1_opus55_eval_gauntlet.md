# Phase 12 Lane 1: Automated Unmodified External Frontier Benchmark Gauntlet (Qwen → E4B → Opus 5.5)

Goal: Build the automated, unmodified external benchmark gauntlet (`lm-evaluation-harness`, `EvalPlus`, `RULER 1M`, `LiveCodeBench`, `SWE-bench Verified`, `wubuos`) that evaluates any sealed `.wubu` checkpoint against published Qwen2.5-0.5B, Qwen3-0.6B, Gemma 4 E4B, and frontier Opus-class targets with SHA-256 provenance manifests and zero custom quiz wrappers.
Deliverables:
- `scripts/wubu_frontier_gauntlet.py`, `docs/FRONTIER_GAUNTLET.md`, and deterministic offline self-test + live checkpoint mode.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and gauntlet self-test.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
