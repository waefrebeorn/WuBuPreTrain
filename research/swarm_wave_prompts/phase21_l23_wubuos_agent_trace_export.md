You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - targeted tests for the files you change
5. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 23: export verified WuBuOS agent turns as wizard-trainable traces

Work in `/workspace/WuBuPreTrain-phase21-l23` on branch
`feat/phase21-l23-wubuos-agent-trace-export`, starting from the running
merge-train tip `merge/train-p21-l2-l18` at `b1874d6`.

Do not touch main, push, or use another lane's worktree. Do not start another
merge train. Do not edit wizard seed losses (`phase21_l21`), the continual
locality canary (`phase21_l22`), loss-adaptive scaling (finished `phase21_l17`),
BLT compute-matched quality (finished `phase21_l19`), or the bare `--live`
write barrier (finished `phase21_l20`). Do not add another sandbox wrapper.
Do not run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `b1874d6`)

The verified wizard-trajectory pipeline is disconnected from the real
`wubuos` agent loop:

- `src/wubu_os_resume.c:932` — `wubu_os_resume_export_jsonl()` is the only
  producer of the `wubu_wizard_trace` JSONL schema. Its only caller is the
  synthetic `--resume-demo` path (`src/wubu_os_main.c:814` `run_resume_mode`,
  export at `:882`, dispatched from `:1740`).
- `src/wubu_os_agent.c:843` — `wubu_os_agent_turn()` writes only a 24-byte
  `WUBU_OS_AGENT_MUT_TURN` journal payload (`AGENT_TURN_RECORD_BYTES` at
  `:28`): `turn`, `accepted`, `rejected`, `value` (built `:906-912`, written
  `:913-914`). It stores no tool expression, no allow/deny outcome and no
  latency.
- `src/wubu_os_agent.c:410-416` — `agent_state_apply()` requires
  `payload_len == AGENT_TURN_RECORD_BYTES` (24) for `WUBU_OS_AGENT_MUT_TURN`.
  Extending the existing payload in place would break replay of journals that
  already exist on disk.
- `grep -n "wizard_trace" src/wubu_os_agent.c` returns **0** hits. A live
  agent session (`--agent-turn`, `run_agent_turn_mode` at
  `src/wubu_os_main.c:1395`, which also deletes its workspace on exit) can never
  become input to `wubu_wizard_train --trace` or `wubuos --wizard-trace-ingest`.

So `wubu_wizard_train --trace` and `wubuos --wizard-trace-ingest` can currently
only ingest synthetic resume-demo provenance, never real agent turns. This is
the missing bridge between "the agent runs" and "the wizard trains on verified
agent experience".

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` / `keenable fetch` for any additional
live research; do not fabricate citations. Already-verified starting points:

- **Roller: Reproducible Agent Trajectory Collection Across Models and
  Harnesses**, <https://arxiv.org/html/2611.40591v1> — provenance belongs to
  the record; training records must be grounded in the actual captured
  interaction, and task scores / execution status / training eligibility are
  separate measurements.
- **A Unified Training Lifecycle for Tool-Using LLM Agents (AgentTune)**,
  <https://arxiv.org/html/2610.13335v1> — one event-log interface projects the
  same runtime trajectory to SFT rows, evaluator inputs and audit records.
- **Verified agent trajectory exports** (task-disjoint split discussion and
  model-attested trace cards), e.g.
  <https://huggingface.co/datasets/tarsur385/swev-trm-trajectories-25models/blob/main/README.md>
  — a trajectory is only usable for training when its provenance and split
  identity are recorded with the record.

## Goal

1. **Persist per-turn provenance without breaking old journals.** Add a new
   journal record kind (for example `WUBU_OS_AGENT_MUT_TURN_TRACE`) or an
   equivalent backward-compatible record carrying the bounded turn detail:
   tool/expression, allow/deny outcome (from `res.tool_valid`), value,
   `latency_us` (monotonic clock), step and turn. Existing 24-byte
   `WUBU_OS_AGENT_MUT_TURN` records must keep replaying bit-identically, and
   `wubu_os_agent_recover()` / `wubu_os_agent_context_reset()` must remain
   deterministic. No struct may grow a hardcoded hyperparameter.
2. **Emit the exact `wubu_wizard_trace` schema.** Add an exporter (for example
   `wubu_os_agent_export_wizard_trace()` plus a buffer variant) that replays the
   agent journal and writes canonical JSONL lines accepted by
   `wubu_wizard_trace_ingest_file()` / `_buffer()` with zero rejections. Match
   the resume chain construction exactly:
   `hash = SHA-256("wubu.os.resume.record" || prev_hash || body)`,
   `body = LE u64 seq || LE u64 step || LE u32 kind || LE u32 outcome ||
   LE u64 value || LE u64 latency_us || tool[64] || detail[192]`
   (see `src/wubu_os_resume.c` and `docs/WIZARD_TRACE_INGEST.md`). Reuse the
   existing tool/detail bounds (`WUBU_OS_RESUME_TOOL_MAX`,
   `WUBU_OS_RESUME_DETAIL_MAX`) rather than inventing new literals, and escape
   bytes deterministically.
3. **Wire the live CLI.** Extend `wubuos` (for example
   `--agent-turn EXPR --agent-trace-out PATH`, optionally with
   `--agent-trace-owner` / `--agent-trace-task`) so a real agent turn can write
   the verified trace before the temporary workspace is destroyed. Validate
   paths and fail closed.
4. **Prove the round trip in tests.** Add coverage that:
   - an agent journal produced by `wubu_os_agent_turn()` exports a trace that
     `wubu_wizard_trace_ingest_buffer()` accepts (`accepted > 0,
     rejected == 0`) and whose corpus is byte-identical across repeated
     exports;
   - a tampered / truncated / absent-chain trace is rejected by the existing
     ingest (no corpus written);
   - an old-format 24-byte `WUBU_OS_AGENT_MUT_TURN` journal still replays and
     recovers identically (backward compatibility);
   - a rejected tool expression is exported with a `deny` outcome and still
     chains correctly;
   - empty turns and over-long expressions are bounded and escaped without
     producing invalid JSONL.
5. **Measure before and after** with exact commands/numbers: before (`0` trace
   files produced by an agent turn), after (confirmed record count, chain head,
   corpus SHA-256, `accepted/rejected` from `wubu_wizard_trace_ingest`).
6. **Add or extend a targeted gate** (for example `scripts/wubu_os_agent_gate.py`
   + a small `scripts/wubu_os_agent_trace_gate.py`, `make eval-wubuos-agent-trace`)
   that fails closed on a missing trace, rejected record, non-deterministic
   export, or broken old-journal replay.

## Documentation

Update `README.md`, `docs/WUBUOS_AGENT.md` and `docs/WIZARD_TRACE_INGEST.md`
with the new flow, CLI, measured before/after numbers, and the honest caveat
that the exported trace only covers the agent's symbolic tool turns (not
model reasoning text). Keep the existing `--resume-demo` and
`wubu_wizard_train --trace` documentation accurate.

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- Only your new/modified tests plus the targeted agent-trace gate
  (`./test_wubu_os_agent`, any new export test, and the new gate).
- Keep `./test_wizard_trace_ingest` green if you touch the shared schema
  helpers.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters; any new policy or
  threshold must come from config/CLI/tensor state.
- Do not edit D10/D11/D12 quality or NIAH fixtures. Keep D10/D11/D12 and
  long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`) as
  `CONFIRMED_WEAKNESS` unless separately measured.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l23-wubuos-agent-trace-export` only.
