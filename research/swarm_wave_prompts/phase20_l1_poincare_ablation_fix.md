# Phase 20 Lane 1: Compute-Matched Poincaré vs. Euclidean BPC Diagnosis & Fix

You are working in an isolated git worktree on branch `feat/phase20-l1-poincare-ablation-fix` based on `main` (`76f736d`).

## Goal
Diagnose why `scripts/wubu_public_showcase.sh` currently does NOT show a compute-matched Poincaré win over the Euclidean baseline on live `wubu_fast` training, and implement real C11 math/optimizer/initialization fixes so Poincaré beats Euclidean honestly on real held-out BPC at matched wall-clock/compute — without faking, handicapping Euclidean, or loosening any gate.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh` (that belongs to the single merge train).
- Timeless C11 naming only (no `v001`/`v0.01` version numbers).
- Research before assuming: use `keenable search` if helpful on Riemannian Adam / Poincaré ball initialization, curvature scheduling, retraction stability, and tangent-space scaling.
- Measure first ("no number, no theory"): run the showcase's Euclidean vs. Poincaré comparison on `wubu_fast`, log exact BPC, grad norms, `max_bn2`, curvature `c`, and tokens/sec for both.
- Fix root causes in C11 (`src/` / `include/`) — e.g., Riemannian gradient rescaling `(1 - c||x||^2)^2 / 4`, curvature warmup / adaptive curvature, tangent-to-ball init scale, Mobius/exp-map numerical overhead, or AVX2/FMA hot-path overhead — while keeping the Euclidean baseline strong and unmodified/fair.
- Add or update a strict C11 unit + sanitizer test verifying finite gradients, FD gradient error `< 1e-6`, `max_bn2 < 0.99`, and matched-compute convergence.
- Update `README.md` and `docs/PUBLIC_BENCHMARKS.md` (or a new `docs/POINCARE_ABLATION.md`) with exact measured before/after numbers. Keep D10/D11/D12 and NIAH caveats strictly honest.
- Run targeted checks only: `make -j4 wubu_fast`, `./scripts/check_all_headers.sh`, your new/modified unit + sanitizer tests, and the matched-compute ablation command.
- Remove any untracked test binaries before committing. Commit cleanly to this branch only.
