# Phase 11 Lane 2: Live Verifiable Reasoning & OS-Agent RL Training Loop (GRPO / R1-Zero / ProRL / wubuos)

Goal: Connect `wubu_fast` + `wubuos` to a live verifiable RL post-training loop (GRPO / R1-Zero / Gate AN ProRL Gym / Gate AI `wubuos` tool-use RL) over real held-out math, code, and OS-shell tasks with exact verifier rewards, KL/ball-norm stability, and checkpoint rollback on regression.
Deliverables:
- Live `--rl-train` runner, held-out verifiable benchmark evaluator, and `docs/LIVE_RL_FRONTIER.md` with real before/after checkpoint accuracy.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, targeted tests + ASan/UBSan.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
