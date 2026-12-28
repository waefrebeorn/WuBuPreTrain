# Phase 10 Lane 3: Reproducible 1-Command Public Show-and-Tell Benchmark & Demo Suite

Goal: Make `github.com/waefrebeorn/WuBuPreTrain` an unmistakably real, verifiable, zero-hype public show-and-tell repository that any engineer or critic can run with one command.
Deliverables:
- `scripts/wubu_public_showcase.sh`: 1-command reproducible runner (CPU or GPU) that builds `wubu_fast`, runs live training/eval BPC on real text, prints compute-matched Euclidean vs. Poincaré comparison, reports exact KV bytes/token + recall, runs live `wubuos` tool turns, and emits a sealed JSON + Markdown report.
- `docs/PUBLIC_BENCHMARKS.md` + `README.md` Quickstart/Show-and-Tell section with exact reproduced numbers, hardware specs, and honest caveats.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and `./scripts/wubu_public_showcase.sh --quick`.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
