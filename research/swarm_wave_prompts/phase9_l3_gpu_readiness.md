# Phase 9 Lane 3: Live GPU Pretraining & External Benchmark Launch Readiness

Work in `/workspace/WuBuPreTrain-phase9-l3-gpu` on branch `feat/phase9-l3-gpu-readiness` (off `ca71960`).
Goal: Make WuBu 100% launch-ready for live GPU pretraining (AetherHub / CUDA / Triton) and external Qwen2.5-0.5B / Qwen3-0.6B / Gemma 4 E4B comparison the moment the current code wave lands:
  1. Audit and harden `scripts/wubu_gpu_full_send.sh`, `scripts/wubu_gpu_preflight.py` (or equivalent), and the multi-dataset HF Parquet streaming pipeline (`fineweb-edu`, `PleIAs/SYNTH`, `codeparrot-clean`, `OpenR1-Math-220k`) so there are zero silent `stream_retry` stalls and clean resume from `checkpoints/wubu.wubu` on the 45-header tree.
  2. Verify warm-start checkpoint compatibility (`checkpoints/wubu.wubu` loads cleanly with zero NaNs and exact step/tokens/BPC continuity on the current `wubu_fast` binary, WITHOUT mutating `checkpoints/wubu.wubu` in place—copy to `/tmp` for testing).
  3. Add a deterministic, one-command pre-flight check (`scripts/wubu_launch_preflight.sh`) that validates: `wubu_fast` build, warm-start load, 10-step smoke train on CPU with BPC drop, Parquet stream connectivity, and AetherHub CLI readiness (`/workspace/.venvs/wubu-gpu`).
  4. Document the exact launch checklist and honest status in `docs/GPU_LAUNCH_READINESS.md`.

FAST FEATURE VERIFICATION (do NOT burn 20 min running all 43 unrelated gates):
- Run `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and `./scripts/wubu_launch_preflight.sh`.
- Commit cleanly on `feat/phase9-l3-gpu-readiness`. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output file.
