# Phase 8 Lane 6: `wubuos` AGI Ecosystem Bridge + Multi-Key Teacher/Embedding RLHF Pool (Gate AR)

Owned files (disjoint): `scripts/wubu_teacher_pool.py` (new), `tests/test_teacher_pool.py` (new), `docs/WUBU_TEACHER_RLHF_POOL.md` (new), `research/swarm_wave_prompts/phase8_lane_6_wubuos_ecosystem_teacher_rlhf.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-teacher-pool`; `scripts/wubu_regression_eval.sh` Gate `AR` (`gate_AR`, `[AR]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry), `CONFIG_SPEC` keys `gate_ar_*`, and add `nvapi-` to Gate `D`'s secret-prefix regex.

Goal:
1. Build `scripts/wubu_teacher_pool.py`: a zero-leak, round-robin rotating API pool reading `NVIDIA_API_KEY_1..3` and `OPENROUTER_API_KEY_1..6` strictly from `/home/box/.wubu_secrets.env` or process environment (NEVER printing, logging, or echoing any key value; redacting any accidental key substring in errors/tracebacks).
2. Support three real workflows feeding `wubu_fast` and `wubuos`:
   - **RLHF / GRPO Preference & Critique Generation** (OpenRouter free-tier models + NVIDIA NIM) emitting JSONL preference pairs for D10/D11/D12 and `wubuos` tool-use tasks.
   - **Hyperbolic Teacher Embedding Extraction** (NVIDIA NIM embedding endpoint -> projected onto Poincaré ball `B_c^d` via exact `exp_0` with verified `max_bn2 < 0.85`).
   - **Ecosystem Corpus & Contract Bridge** referencing `waefrebeorn/WuBuOS` (`.wubu` container + VSL + HolyC), `slermes` (C11 agent protocol), `wubuwizard` (`20_PILLARS.md`), `WuBuOffice`, `WuBuPad`, and `wubufw-tools` for real C11 agentic tasks.
3. Add `nvapi-` to Gate `D` secret scanning in `scripts/wubu_regression_eval.sh`.
4. `tests/test_teacher_pool.py` must run cleanly offline (mocked HTTP transport + deterministic rotation/backoff/redaction tests + planted-failing secret-leak fixture) AND optionally verify live pool reachability when `--live` is passed, with zero leaked secrets in stdout/stderr/artifacts.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, `scripts/check_all_headers.sh --json`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AR` green; commit cleanly on branch (do NOT push).
