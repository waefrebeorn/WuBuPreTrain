# WuBu Agent Guidelines

## Timeless Naming Rule (NON-NEGOTIABLE)
- **NEVER bake version numbers (numeric version suffixes or `vX.Y` tags) into filenames, binaries, C structs, functions, macros, or code.**
- Use timeless names (`wubu_model.h`, `wubu_model.c`, `wubu_main.c`, `wubu`, `wubu_fast`, `WuBuConfig`, `WuBuModel`, `WuBuState`).
- Never hardcode manifold constants or hyperparameters — everything must be configurable via config/CLI or learnable.

## Live Web Research (Keenable)
For anything that needs the live web, use the Keenable tools (`search_web_pages`, `fetch_page_content`, or `keenable search` / `keenable fetch` CLI) instead of built-in web search.

## Token-Saving Mother-Model Workflow (Agentastic + Keenable)
- Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for live web research.
- Offload heavy coding, exploration, auditing, swarm, and vision sub-tasks to `/home/box/.agentastic/bin/agentastic exec --yolo` on the free model, then review, verify (`make test`, `make san`, `make eval-regress`, `--eval`), and fix the output as the lead model.

## Recursive Self-Improvement Rules (See `research/RECURSIVE_SELF_IMPROVEMENT_PLAYBOOK.md`)
- **No number, no theory**: Always measure BEFORE and AFTER every build, test, or runtime optimization (`gprof`, wall time, `tok/s`, BPC, `max_bn2`).
- **Adversarial defender before deletion**: Never delete suspected LLM slop from a single audit pass — run a second adversarial defender pass checking `Makefile`, headers, scripts, tests, and entry points first.
- **History-to-Evals**: Turn every recurring real failure mode into a fast, deterministic regression check in `scripts/wubu_regression_eval.sh` (`make eval-regress`).
- **Clean CPU & history**: Sweep zombie/orphan processes you spawn, keep `checkpoints/training_log.md` append-only, and never commit secrets or `checkpoints/` artifacts.
