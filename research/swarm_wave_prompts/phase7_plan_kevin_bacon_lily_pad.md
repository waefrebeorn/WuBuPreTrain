# Phase 7 planning lane: Kevin Bacon + Lily Pad wave generation

You are in a fresh git worktree of ~ WuBu ~ (C11) on branch `feat/phase7-plan`, created from main (8a51424, which has Gates A1..Z, AA). The Phase 6 lanes are AA (Riemannian GRPO/RLVR distill), AB (fused BitBall GEMM + Flash-Hyperbolic attention), AC (bidirectional Parquet autoscaling), phase6_l4 (wubuos agentic KV-FS, running), and phase6_l5 (Aether sync / Omni curator, running). NEXT_WAVE_QUEUE.txt is exhausted after phase6_l5.

Goal: generate the next 5 compounding lanes (Phase 7) toward live `wubu_fast` training quality, the OS (`wubuos`), and `wizard` training.

Method:
1. Read README, docs/, research/NEXT_WAVE_QUEUE.txt, research/devils_advocacy_docket.json, docs/DEVILS_ADVOCACY_REPORT.md, and the phase5/phase6 lane prompts in research/swarm_wave_prompts/ to learn the format and what is already done.
2. Kevin Bacon: use `keenable search` / `keenable fetch` (live web; no other web tool) to graph-hop papers, repos, and techniques adjacent to what WuBu just landed (hyperbolic RL, BitNet/fused low-bit GEMM, live growth/shrink, agentic KV filesystems, omni curation). Collect real URLs.
3. Lily Pad: pick the 5 next subsystems that compound most toward real end-to-end gains: measured wubu_fast BPC, benchmark accuracy, and output quality. Prefer closing open Devil's Advocacy docket items and turning real gaps into strict numeric gates.
4. For each lane, write `research/swarm_wave_prompts/phase7_lane_<n>_<slug>.md` in the same style as the phase6 prompts. Each prompt needs disjoint file ownership; one new gate letter each (AD, AE, AF, AG, AH; AB and AC are taken); failing numeric thresholds; and the verification commands (make all/fast/test/san, STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh --json). Also include source links, the no-version-number naming rule, no hardcoded hyperparameters, no secrets, do NOT push.
5. Append 5 lines to research/NEXT_WAVE_QUEUE.txt in the existing format: `phase7_l<n> | feat/phase7-l<n>-<slug> | /workspace/WuBuPreTrain-phase7-l<n> | research/swarm_wave_prompts/phase7_lane_<n>_<slug>.md`.
6. Write research/PHASE7_KEVIN_BACON_LILY_PAD.md summarizing the graph hops with URLs and why each lane compounds.

Do not modify C sources, Makefile, or gate scripts in this lane (planning only). Commit cleanly with "Phase 7 plan: Kevin Bacon + Lily Pad wave (5 lanes queued)". Do NOT push. Final report: list the lane ids, gate letters, owned files, and source URLs.
