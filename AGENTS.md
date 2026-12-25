
## Live Web Research (Keenable)
For anything that needs the live web, use the Keenable tools (`search_web_pages`, `fetch_page_content`, or `keenable search` / `keenable fetch` CLI) instead of built-in web search.

## Token-Saving Mother-Model Workflow (Agentastic + Keenable)
- Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for live web research.
- Offload heavy coding, exploration, swarm, and vision sub-tasks to `/home/box/.agentastic/bin/agentastic exec` on the free model, then review, verify (`make test`, `make san`, `--eval`), and fix the output as the lead model.
