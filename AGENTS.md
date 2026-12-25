# WuBu Agent Guidelines

## HARD ZERO-USAGE RULE (NON-NEGOTIABLE — AGENTASTIC + KEENABLE FIRST)
- **NEVER spawn built-in Grok Bot subagents/executors to do coding, refactoring, multi-file edits, or research waves.** Grok Bot usage is a weekly cap.
- **ALWAYS offload all coding, refactoring, auditing, research, vision, and swarm work to Agentastic's free model** via Shell:
  `/home/box/.agentastic/bin/agentastic exec --yolo` (and `--subagents` when parallelizing inside Agentastic for free).
- **ALWAYS offload live web research to Keenable** (`/home/box/.cargo/bin/keenable search` / `keenable fetch`) and X reads to `/home/box/.local/bin/fxread`.
- Grok Bot acts strictly as the thin mother model: dispatch to `agentastic exec`, run compile/test/sanitizer checks (`make test`, `make san`, `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`), review diffs, and push.

## Timeless Naming Rule (NON-NEGOTIABLE)
- **NEVER bake version numbers (numeric version suffixes or `vX.Y` tags) into filenames, binaries, C structs, functions, macros, or code.**
- Use timeless names (`wubu_model.h`, `wubu_model.c`, `wubu_main.c`, `wubu`, `wubu_fast`, `WuBuConfig`, `WuBuModel`, `WuBuState`).
- Never hardcode manifold constants or hyperparameters — everything must be configurable via config/CLI or learnable.

## Recursive Self-Improvement Rules (See `research/RECURSIVE_SELF_IMPROVEMENT_PLAYBOOK.md`)
- **No number, no theory**: Always measure BEFORE and AFTER every build, test, or runtime optimization (`gprof`, wall time, `tok/s`, BPC, `max_bn2`).
- **Adversarial defender before deletion**: Never delete suspected LLM slop from a single audit pass — run a second adversarial defender pass checking `Makefile`, headers, scripts, tests, and entry points first.
- **History-to-Evals**: Turn every recurring real failure mode into a fast, deterministic regression check in `scripts/wubu_regression_eval.sh` (`make eval-regress`).
- **Clean CPU & history**: Sweep zombie/orphan processes you spawn, keep `checkpoints/training_log.md` append-only, and never commit secrets or `checkpoints/` artifacts.
