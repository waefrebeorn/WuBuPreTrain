# Phase 10 Lane 1: Full Live CLI Wiring of Phase 8 Modules into `wubu_fast` and `wubuos`

Goal: Eliminate all library-only Phase 8 modules by wiring `--nemo-gym`, `--nemo-guard`, `--nemo-speech`, `--nemo-curator`, and `--teacher-pool` into live `wubu_main.c` / `wubu_os_main.c` with real end-to-end execution, telemetry, and tests.
Rules:
- Timeless naming, zero warnings under `-Werror`, zero secrets.
- Add end-to-end CLI smoke + parity + planted-failure tests covering every new flag.
- Update `docs/LIVE_CLI_WIRING.md` and `README.md` with exact measured output and honest caveats.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and ONLY your new/modified tests + ASan/UBSan on modified binaries (full 46+ gate regression runs on the Merge Train).
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
