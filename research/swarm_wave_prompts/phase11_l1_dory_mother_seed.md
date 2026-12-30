# Phase 11 Lane 1: Live Streaming Dory2.0 4B Mother-Seed Geodesic Grafting & Teacher Pool Integration

Goal: Wire live streaming Plato's Key absorption & geodesic grafting from `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (OpenMDW 1.1) and the rotating NVIDIA/OpenRouter teacher/embedding pool (`Gate AR`, reading keys strictly from `/home/box/.wubu_secrets.env`, never printing or committing secrets) into live `.wubu` checkpoint training with verified BPC drop and interior closure (`max_bn2 < 0.85`).
Deliverables:
- End-to-end streaming shard loader + live grafting driver + `docs/DORY_MOTHER_SEED_LIVE.md`.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, targeted C/Python tests + secret-scan check.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
