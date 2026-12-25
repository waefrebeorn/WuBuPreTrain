## Naming Rule (Strict)
- NO version numbers in filenames, binaries, or C symbols/code. Never bake version labels (v001, v0_01, v0.01, v002, v0.02, etc.) into file or directory names, Makefile targets, binaries, C structs, functions, macros, enums, or checkpoint/data names.
- Use timeless names: include/wubu_model.h, src/wubu_model.c, src/wubu_main.c, binaries `wubu` and `wubu_fast`, types WuBuConfig, WuBuModel, WuBuState, functions wubu_model_*, checkpoint checkpoints/wubu.wubu, data data/wubu_train.txt and data/wubu_val.txt.
- Never hardcode manifold constants or hyperparameters; keep them in config, CLI flags, and the self-describing .wubu key-value metadata.

## Live Web Research (Keenable)
For anything that needs the live web, use the Keenable tools (`search_web_pages`, `fetch_page_content`, or `keenable search` / `keenable fetch` CLI) instead of built-in web search.

## Token-Saving Mother-Model Workflow (Agentastic + Keenable)
- Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for live web research.
- Offload heavy coding, exploration, swarm, and vision sub-tasks to `/home/box/.agentastic/bin/agentastic exec` on the free model, then review, verify (`make test`, `make san`, `--eval`), and fix the output as the lead model.
