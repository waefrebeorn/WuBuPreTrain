# Phase 4 wave planner (Kevin Bacon + Lily Pad)

Goal: The phase2/phase3 queue in research/NEXT_WAVE_QUEUE.txt is almost empty. Write the next 5 disjoint, concrete swarm lanes for WuBu (phase4_l1..phase4_l5). Do not implement them.

Method:
1. Read README, docs/DEVILS_ADVOCACY_REPORT.md, research/devils_advocacy_docket.json (the remaining NEEDS_STRONGER_GATE / CONFIRMED_WEAKNESS charges come first), scripts/wubu_regression_eval.sh, and the existing phase3 prompts in research/swarm_wave_prompts/ to learn the format.
2. Kevin Bacon: use `keenable search` / `keenable fetch` to graph-hop papers, repos, and techniques adjacent to the remaining weaknesses (for example live wubu_fast BPC, ELR, GPU runtime, Qwen-style eval standards, DeepSeek MTP/MLA/GRPO, physics-bounded grow/shrink). Cite the real URLs you found. Do not make up sources.
3. Lily Pad: make at least one lane jump to the next compounding subsystem toward wubuos (OS) and wizard training.
4. Each lane needs disjoint file locks, strict numeric failing gates wired into Makefile and scripts/wubu_regression_eval.sh, and no version numbers in names.
5. Write research/swarm_wave_prompts/phase4_lane_N_<slug>.md for N=1..5 and append 5 lines to research/NEXT_WAVE_QUEUE.txt in the existing format: `phase4_lN | feat/phase4-lN-<slug> | /workspace/WuBuPreTrain-phase4-lN | research/swarm_wave_prompts/phase4_lane_N_<slug>.md`.
6. Commit on this branch (docs/research only). Do not push. Write a short final report listing the 5 lanes and their gates.
