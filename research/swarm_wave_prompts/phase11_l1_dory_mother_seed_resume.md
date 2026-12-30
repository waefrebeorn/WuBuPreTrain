Resume Phase 11 Lane 1: Live Streaming Dory2.0 4B Mother-Seed Geodesic Grafting & Teacher Pool Integration.

The previous worker `phase11_l1_dory_mother_seed` died at 13:29 EST when the provider rate-limited the stream, while it was waiting on `make -j4 san`. It left uncommitted work in `/workspace/WuBuPreTrain-phase11-l1` on `feat/phase11-l1-dory-mother-seed`. Do not discard, reset, stash-drop, or checkout away those changes. Nothing has been committed on this branch since ef4d58c.

Current uncommitted state to continue from:
- Modified: Makefile, README.md, include/wubu_wizard_shard.h, scripts/check_all_headers.sh, scripts/wubu_regression_eval.sh, src/wubu_main.c, src/wubu_wizard_shard.c
- Untracked source: docs/DORY_MOTHER_SEED_LIVE.md, include/wubu_mother_seed_live.h, scripts/wubu_dory_live_graft.py, src/wubu_mother_seed_live.c, tests/test_mother_seed_live.c
- Untracked build artifacts such as wubuos and wubuos_fast: do not commit binaries.
- The previous log claimed `make -j4 test` passed after a flaky `wubu_qwen_eval.py --self-test` timeout, and that the mother-seed live test reported 46 passed, 0 failed. Re-run the checks yourself. Do not trust that log.

Original task, still unfinished:
Wire live streaming Plato's Key absorption and geodesic grafting from nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 and the rotating NVIDIA/OpenRouter teacher/embedding pool (Gate AR, reading keys strictly from /home/box/.wubu_secrets.env, never printing or committing secrets) into live .wubu checkpoint training with verified BPC drop and interior closure (max_bn2 < 0.85).
Deliverables:
- End-to-end streaming shard loader + live grafting driver + docs/DORY_MOTHER_SEED_LIVE.md.
- Finish `make -j4 san`, header check, targeted tests, secret scan, and the strict regression if it was not completed.
- Update README.md with measured output and honest caveats.
- Commit cleanly on this feature branch. Do NOT push; do NOT touch main; do NOT write directly to the -o output path.

Inspect the existing diff before editing. Finish verification, docs, and the commit. If a command fails, fix it rather than declaring the lane done.
