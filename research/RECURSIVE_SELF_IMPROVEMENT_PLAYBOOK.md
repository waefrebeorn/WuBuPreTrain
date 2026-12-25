# WuBu v0.01 Recursive Self-Improvement Playbook

Adapted from Theo's 10-prompt recursive self-improvement workflow (`https://x.com/theo/status/2136193752117252340`) for **WuBu v0.01** (C11 nested hyperbolic base model) and our **Grok Wubu + Agentastic Swarm + Keenable** toolchain.

---

## Core Discipline (Non-Negotiable)

1. **No Number, No Theory**: Measure BEFORE and AFTER every build, test, runtime, or tooling change. Never guess bottlenecks; profile first (`gprof`, wall timers, `tok/s`, BPC, `max_bn2`).
2. **Adversarial Defender Before Deletion**: Never delete suspected LLM slop from a single audit pass. Always run a second adversarial defender pass that checks `Makefile`, headers, scripts, tests, and entry points before removing anything.
3. **History-to-Evals**: Every real recurring failure mode from session history becomes a fast, deterministic, zero-flake check in `scripts/wubu_regression_eval.sh` (`make eval-regress`).
4. **WuBu v0.01 Day-One Adaptability**: Everything stays `WuBu v0.01` (zero `v0.02`/`v0.03` labels). Zero hardcoded manifold constants — every hyperparameter is configurable in `WuBuV001Config` + CLI or learnable.
5. **Mother-Model Delegation**: Offload heavy coding, auditing, and swarm work to Agentastic (`/home/box/.agentastic/bin/agentastic exec --yolo`) on the free model and live web research to Keenable (`/home/box/.cargo/bin/keenable`), then review, compile (`-Werror`), sanitize (ASan+UBSan), and verify every line yourself.

---

## 1. 6-Month History Retention Audit

**Prompt**: Audit all local agent history, config, SQLite state, and daemon telemetry logs to ensure zero silent truncation or rotation loss over 6+ months.

**WuBu Box Audit (2026-12-24)**:
- `/home/box/.config/agentastic/config/auth.json`: Active subscription auth (do not commit or expose).
- `/home/box/.agentastic/settings.json`: Minimal provider config (`{"auth":{"providers":{"agentastic":"sub"}}}`) — no aggressive history-pruning TTL set.
- `/home/box/.agentastic/state_5.sqlite` (~913 KB) & `logs_2.sqlite` (~49 KB): Persistent SQLite stores for Agentastic sessions and logs; intact and growing cleanly.
- `checkpoints/training_log.md` & `checkpoints/sitrep.json`: Continuous daemon append-only training log + live atomic JSON snapshot. Keep `training_log.md` append-only (never truncate on daemon restart) and never commit `checkpoints/` artifacts or credentials.

---

## 2. COMPUTE WINS (Ranked by Win × Risk)

**Prompt**: Measure clean build, incremental build, test suite (5× for variance/flakes), ASan+UBSan, and CI wall times. Eliminate monolithic recompiles, add header dependency tracking (`-MMD -MP`), parallelize builds (`-j$(nproc)`), and verify before/after wall times.

**WuBu Implementation**:
- Separate object directories (`obj/std/`, `obj/fast/`, `obj/san/`) with `-MMD -MP` header dependency files so `make -j$(nproc) test`, `make -j$(nproc) san`, and `make -j$(nproc) v001-fast` compile all 10 C11 translation units in parallel AND recompile only changed files incrementally.
- GitHub Actions CI (`.github/workflows/ci.yml`) runs `test`, `san`, and `eval-regress` as parallel jobs.

---

## 3. TOOL CALL WINS (Ranked by Win × Risk)

**Prompt**: Inspect repeated agent/CLI tool calls and eliminate wasted round trips, noisy outputs, and flaky pipes.

**WuBu Implementation**:
- Single-command `scripts/sitrep.sh` reads `checkpoints/sitrep.json` for low-token status reports.
- `scripts/wubu_regression_eval.sh` (`make eval-regress`) bundles all 6 recurring regression gates into one deterministic pass/fail command.
- `scripts/stream_parquet.py` silences stdout `BrokenPipeError` on early pipe close (exits `0` with zero stderr noise instead of Python exit code `120`).

---

## 4. 10WH — 10× Win Hunt (Runtime Compute)

**Prompt**: Profile the C11 training hot path (`wubu_v001_fast`) with `gprof` / nanosecond timers. Rank every optimization by **Win × Risk**, implement low-risk/high-win C11 speedups, and verify `< 1e-5` numerical parity + 100% pass on `make test` and `make san`.

**WuBu Target Areas**:
1. `src/wubu_tiling.c`: AVX-512F 8×32 register-blocked GEMM microkernel (Xeon AVX-512F/AVX2+FMA), stack-allocated 64B-aligned tile scratch (eliminating 39,600+ `malloc`/`free` calls per 50 steps), direct strided `A`/`B`/`C` fast paths (eliminating redundant `memcpy`s), and cache-blocked SIMD transpose for `trans_a`/`trans_b`.
2. `src/wubu_v001.c`: Reusable per-worker/eval sequence activation scratch buffer (eliminating per-sequence ~5 MB `malloc`/`free`), AVX-512F/AVX2 vectorized `accum_f32_to_f64`, `rmsnorm_fwd`, `rmsnorm_bwd`, and `apply_adamw_update`.

---

## 5. History-to-Evals (`scripts/wubu_regression_eval.sh`)

**Prompt**: Turn every recurring failure mode from real sessions into an automated, zero-flake regression gate wired into `make eval-regress`.

**6 Automated Gates**:
1. Zero `v0.02`/`v0.03`/`v0.04`+ versioned labels in `src/`, `include/`, `tests/`, `scripts/`, `Makefile`.
2. Zero hardcoded manifold `#define` constants (all in `WuBuV001Config` + CLI).
3. `scripts/stream_parquet.py` piped to `head -c 4096` exits cleanly (`rc=0`, no `BrokenPipeError`).
4. Zero leaked secrets/tokens (`ghp_`, `hf_`, `keen_`, `sk-`, `xai-`, `AIza`) in tracked git files.
5. Fast smoke test verifying interior ball closure (`max_bn2 < 0.80`), distinct learned curvatures across shells, and self-describing `.wubu` warm-start partial loading.
6. Zero compiler warnings under `-std=c11 -O2 -Wall -Wextra -Werror` and 100% clean ASan + UBSan (`make san`).

---

## 6. Adversarial SLOP AUDIT (`research/WUBU_SLOP_AUDIT.md`)

**Prompt**:
- **Pass 1 (Auditor)**: Scan every C11 header/source/test and script for dead wrappers, duplicate logic, tautological tests, unused shims, noisy dead comments, unreachable branches, and hardcoded constants.
- **Pass 2 (Adversarial Defender)**: Try to *defend* every flagged item by checking `Makefile`, public API headers, scripts, tests, and entry points.
- **Action**: Remove ONLY verified zero-caller, low-risk dead slop; measure lines removed and test wall-time before/after.

---

## 7. Cost / Token Trimming

**Prompt**: Minimize lead-model token spend without sacrificing verification rigor.
- Offload bulk auditing, research, and multi-file edits to Agentastic (`agentastic exec --yolo`) on the free model and Keenable (`keenable search`/`fetch`).
- Keep stdout compact (tail summaries, exact metrics, no raw multi-thousand-line dumps in context).

---

## 8. Useless Test Purge

**Prompt**: Flag tests that can never fail (tautologies, assertions on constants, unchecked return values) during the Slop Audit and either tighten them into real invariants or remove pure bloat while preserving coverage.

---

## 9. Faster CI (`.github/workflows/ci.yml`)

**Prompt**: Split build, unit tests, ASan/UBSan sanitizers, and regression evals into parallel CI jobs with parallel `make -j$(nproc)`.

---

## 10. Continuous Recursive Loop

After every major feature merge:
1. Run `make -j$(nproc) eval-regress`.
2. Re-profile `wubu_v001_fast` (`tok/s`, val BPC, `max_bn2`).
3. If a new failure mode appears, add a gate to `scripts/wubu_regression_eval.sh` immediately.
