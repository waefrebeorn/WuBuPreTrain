# Phase 21 Lane 23: Close Live Exit Save Bug & Build Unified Training-Resume Bridge

You are working in an isolated worktree branched from Lane 20 (`7adb300`).

## Goals (ALL required, no partial work)

### 1. Fix live exit `wubu_save` false-success bug (fail-closed)
- In `src/wubu_main.c` (around lines 8490-8510 in the `--live` exit save path, and any other `--save` call site in `wubu_main.c`), inspect every `wubu_save(...)` call.
- Currently, after a committed `--live --continual-train` turn, exit calls `wubu_save(&m, save_path, save_opt);` and unconditionally prints `"Saved adapted checkpoint atomically to ..."` even when `wubu_save` fails (e.g. missing parent directory).
- Fix every live/chat `--save` exit path so it checks the return value of `wubu_save`:
  - On success: print the saved message and verify the file exists.
  - On failure: print a clear error to `stderr` (`ERROR: failed to save adapted checkpoint to ...`), never print `"Saved adapted checkpoint..."`, and return non-zero exit status.
- Add a focused automated test (in `tests/` and wired into `Makefile` / `scripts/wubu_cli_integration_test.sh` or the live-barrier test) that reproduces `--live --continual-train` with `/accept 1.0` and `--save /tmp/.../missing_parent/out.wubu`, asserting non-zero exit, error on stderr, no `"Saved adapted checkpoint"` on stdout, and no file created.

### 2. Verify & wire the Unified Training-Resume Bridge (CPU + AetherHub GPU)
- Copy `checkpoints/wubu.best.wubu` to `/tmp/wubu_train_bridge_smoke.wubu` (NEVER modify `checkpoints/wubu.best.wubu` or `checkpoints/wubu.wubu` in place!).
- Verify `wubu_fast` builds cleanly with `-Werror` and warm-starts from `/tmp/wubu_train_bridge_smoke.wubu` for a short 5-step smoke run (e.g., on `data/val_fineweb_edu.txt` or existing local corpus) with:
  - telemetry (BPC, `max_bn2`, param count, tok/s),
  - checkpoint save + reload round-trip verification (SHA-256 changes, reload succeeds, BPC finite).
- Audit `scripts/wubu_daemon.sh` and `scripts/wubu_gpu_full_send.sh`:
  - Verify whether `scripts/wubu_daemon.sh` works with the current `wubu_fast` CLI flags (fix any stale/broken flags if found).
  - Run `bash scripts/wubu_gpu_full_send.sh --dry-run` and document the exact command/prereqs to generate `/workspace/WuBuPreTrain/checkpoints/gpu_full_send/validated.stamp` and launch on AetherHub GPU pools once the merge train lands.
- Write `docs/TRAINING_RESUME_BRIDGE.md` with exact measured smoke-test numbers, exact commands, and honest caveats (no overclaiming; state clearly what is CPU-verified vs awaiting GPU). Update `README.md` to link it.

### 3. Verification & Clean Commit
- Run `make wubu_fast` (clean `-Werror`), targeted C tests (`test_continual_train`, live save failure test, warm-start smoke test).
- Do NOT run the full 15-minute `wubu_regression_eval.sh` (the merge train runs that).
- Leave the worktree clean with all changes committed on branch `feat/phase21-l23-save-train-bridge`.
