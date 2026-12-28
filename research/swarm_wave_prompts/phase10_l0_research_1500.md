# Phase 10 Lane 0: 1,500 Grounded `~ WuBu ~` Improvements (Keenable + fxread Kevin Bacon & Lily Pad Research)

Work in `/workspace/WuBuPreTrain-phase10-research-1500` on branch `research/wubu-1500-improvements` (off `main`).
Goal: Use live web & X tools (`keenable search`, `keenable fetch`, `/home/box/.local/bin/fxread`) plus direct inspection of `/workspace/WuBuPreTrain` (`include/`, `src/`, `scripts/`, `docs/`) to produce **1,500 distinct, numbered, deduplicated, concrete engineering improvements** (`WUBU-0001` through `WUBU-1500`) for scaling `~ WuBu ~` as a standalone multi-size pure-C11 non-Euclidean base-model family toward beating Opus 5.5.

Structure: Exactly **15 pillars × 100 concrete improvements = 1,500** (zero filler, zero duplicates, zero vague buzzwords):
1. Non-Euclidean / Nested Poincaré / Lorentz / Curvature Geometry & Manifolds (`WUBU-0001`..`WUBU-0100`)
2. C11 / AVX-512 / AMX / CUDA / Triton / Metal Kernels & Memory Hierarchy (`WUBU-0101`..`WUBU-0200`)
3. Bidirectional Physics-Bounded Scaling (Atomic Growth + Spectral Shrinking Across All Sizes) (`WUBU-0201`..`WUBU-0300`)
4. MLA, BitBall Quantization, Speculative/MTP & Multi-Mode Decoding (`WUBU-0301`..`WUBU-0400`)
5. 1M+ Context, Paged-KV (`WuBuKVFS`), Evicted Recall & 512K Output (`WUBU-0401`..`WUBU-0500`)
6. Pretraining Optimizers (Riemannian Muon/SOAP), Schedules, Curriculum & Zero-Download Parquet Streaming (`WUBU-0501`..`WUBU-0600`)
7. Distillation, Mother-Seed Geodesic Grafting (Dory2.0 4B), Merging & Multi-Teacher RLHF Pools (`WUBU-0601`..`WUBU-0700`)
8. Verifiable RL (GRPO, R1-Zero, ProRL, Process Rewards, TTC & Tree Search) (`WUBU-0701`..`WUBU-0800`)
9. `wubuos` OS-Agent, Tool-Use, Shell/Desktop Control & Sandboxed Execution (`WUBU-0801`..`WUBU-0900`)
10. Vision / Omni / CanvasGPT 2D Pages / Tokens-as-RGB (`@summerAI_O` Pixel) & Multimodal Balls (`WUBU-0901`..`WUBU-1000`)
11. Full-Duplex Hyperbolic Speech, Audio Codecs, VAD/Barge-In & Voice-Agent Turns (`WUBU-1001`..`WUBU-1100`)
12. Data Curation, Synthetic Data Generation (PGM/SDG), Deduplication, Filtering & Anonymization (`WUBU-1101`..`WUBU-1200`)
13. Safety, Geodesic Guardrails, Adversarial Red-Teaming, Anti-LARP & Alignment (`WUBU-1201`..`WUBU-1300`)
14. Unmodified External Evaluation Gauntlets (Qwen/E4B/Opus 5.5, RULER, SWE-bench, LiveCodeBench) (`WUBU-1301`..`WUBU-1400`)
15. Developer Experience, `.wubu` Checkpoints, Hot-Modifiable Training, Public Show-and-Tell & Swarm Velocity (`WUBU-1401`..`WUBU-1500`)

Research protocol:
- Run targeted `keenable search` queries (and `fxread` on key X status URLs) for each pillar to ground improvements in real 2025–2026 papers, open-source kernels, and practitioner findings—never fabricate citations or URLs.
- Each entry in `research/WUBU_1500_IMPROVEMENTS.jsonl` must have fields: `id`, `pillar`, `title`, `mechanism`, `target_files`, `metric_gate`, `priority` (`P0`/`P1`/`P2`), `source` (real URL/paper/repo or `internal_code_audit`).
- Generate `research/WUBU_1500_IMPROVEMENTS.md` (with executive summary, Top-50 P0 action list, pillar breakdown, and full 1,500 table/index) and validate with a Python script that asserts: exactly 1,500 unique IDs, 0 duplicate titles, 0 empty fields, 100 per pillar, and zero secret patterns.
- Update `README.md` docs index with a link to `research/WUBU_1500_IMPROVEMENTS.md`.
- FAST VERIFICATION: run your Python validator + `./scripts/check_all_headers.sh --json` (do NOT run the 20-min C regression since this is pure research/docs).
- Commit cleanly on `research/wubu-1500-improvements`. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
