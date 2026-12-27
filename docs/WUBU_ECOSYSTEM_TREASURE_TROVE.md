# `~ WuBu ~` AGI Ecosystem & Teacher API Pool (`wubuos` is the AGI)

Catalog of the 7 sibling `waefrebeorn` repositories that form the full `wubuos` AGI stack around `WuBuPreTrain`, plus the runtime teacher/embedding API pool for RLHF, distillation, and synthetic data.

## The 7 Sibling `waefrebeorn` Repositories

| Repository | Language | Role in the `~ WuBu ~` / `wubuos` AGI Stack |
|---|---|---|
| [`waefrebeorn/WuBuOS`](https://github.com/waefrebeorn/WuBuOS) | C | Hybrid TempleOS/ZealOS C-Port with Win98/XP Classic GUI, `.wubu` universal container format, VSL Linux virtualization layer, and HolyC JIT compiler (`OS_BIBLE.md`, `GAP-1000.md`, `VISION.md`). Target OS host for `wubuos`. |
| [`waefrebeorn/slermes`](https://github.com/waefrebeorn/slermes) | C11 | Pure C11 ground-up SLERM of Hermes Agent — no Python, no C++, no interpreter, single native binary (`PARITY_LEDGER.md`, `ROADMAP.md`). Native C11 agent runtime counterpart for `wubuos`. |
| [`waefrebeorn/wubuwizard`](https://github.com/waefrebeorn/wubuwizard) | Python | Reference inference engine (`20_PILLARS.md`, `ATTENTION`, `AUDIO`, `DIFFUSION`, `DRAFT`). Blueprint source for `wubu_fast` inference/decoding/diffusion modes and teacher distillation. |
| [`waefrebeorn/WuBuOffice`](https://github.com/waefrebeorn/WuBuOffice) | C11 | Ground-up C11 SLERM of OOXML — open, dependency-free office document engine. Tool-use target and real-world C11 corpus for `wubuos` agents. |
| [`waefrebeorn/WuBuPad`](https://github.com/waefrebeorn/WuBuPad) | C11 | Fork-free C11 code editor targeting Notepad++ feature parity (piece-table buffer, C/JSON lexers, undo/redo, `AGI_PROTOCOL.md`). Editor/IDE tool surface for `wubuos`. |
| [`waefrebeorn/wubufw-tools`](https://github.com/waefrebeorn/wubufw-tools) | C | Low-level C firmware and systems tooling. |
| [`waefrebeorn/waefrebeorn-umbrella-license`](https://github.com/waefrebeorn/waefrebeorn-umbrella-license) | Docs | Canonical umbrella licensing across all `waefrebeorn` / `~ WuBu ~` repositories. |

## Teacher, Embedding & RLHF API Pool (Local-Only Secrets)
- Runtime pool supports **3 NVIDIA NIM keys** (`NVIDIA_API_KEY_1..3` for Nemotron/NIM embeddings, reward models, and teacher completions) and **6 OpenRouter free-tier keys** (`OPENROUTER_API_KEY_1..6` for multi-teacher RLHF preference pairs, synthetic verification, and D10–D12 anti-sycophancy/reasoning distillation).
- **Strict secret hygiene:** Keys are loaded exclusively at runtime from `/home/box/.wubu_secrets.env` (`chmod 600`, outside git) or environment variables. Keys are **never** printed, logged, or committed to any repository, and Gate `D` in `scripts/wubu_regression_eval.sh` enforces zero leaked key prefixes (including `nvapi-` and `sk-`).
