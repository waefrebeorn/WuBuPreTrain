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
# Phase 21 Lane 26: make the WuBuOS agent episode persistent and recoverable across CLI turns

Work in `/workspace/WuBuPreTrain-phase21-l26` on branch
`feat/phase21-l26-wubuos-agent-session-persist`, starting from the finished
`phase21_l23_wubuos_agent_trace_export` commit `8c514ab`
(`feat/phase21-l23-wubuos-agent-trace-export`, which already adds verified
wizard-trace export to the agent turn path).

Do not touch main, push, or use another lane's worktree. Do not duplicate the
running `phase21_l21` wizard seed-loss lane (`src/wubu_wizard_distill.c`),
the running `phase21_l25` continual `locality_ok` fix
(`src/wubu_continual_train.*`, `src/wubu_main.c`), the running merge train, or
any sandbox wrapper. Do not relaunch finished/queued lanes (l17-l24). Do not
run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `8c514ab`)

The `WuBuOS` agent library is designed as an episode-persistent, crash-safe
multi-turn session, but the `wubuos` CLI can only run one throwaway turn per
process. The capability exists in the library and never reaches a live user:

- `src/wubu_os_main.c:1422` — `run_agent_turn_mode()` always builds
  `acfg.workspace_root` as `/tmp/wubuos_agent_turn_%ld` from `getpid()`.
- `src/wubu_os_main.c:1428` — it calls `wubu_os_agent_init()` and never calls
  `wubu_os_agent_recover()`. `src/wubu_os_agent_init()` (`wubu_os_agent.c:1018`)
  only loads the continuation file when the journal is absent, so an existing
  journal is not replayed on open.
- `wubu_os_agent_recover()` (`src/wubu_os_agent.c:544`) has **zero** callers in
  `src/wubu_os_main.c` (only `wubu_os_agent_context_reset()` at
  `src/wubu_os_agent.c:1119` and `tests/test_wubu_os_agent.c` call it).
- `WuBuOSAgentCfg.max_turns` (`include/wubu_os_agent.h:62`, default `64` at
  `src/wubu_os_agent.c:308`, enforced at `src/wubu_os_agent.c:885`) is never
  reachable across CLI invocations because every process starts at turn 0.
- There is no `--agent-workspace` or `--agent-max-turns` CLI flag
  (`rg -n "agent-workspace|agent-max-turns" src/wubu_os_main.c` → 0 hits).

Measured before (two independent invocations, same command):

```sh
cd /tmp
/workspace/WuBuPreTrain-phase21-l23/wubuos_fast --agent-turn "2+3"
/workspace/WuBuPreTrain-phase21-l23/wubuos_fast --agent-turn "2+3"
```

Both prints were identical: `"turns":1,"accepted":1,"rejected":0` and
`"state_digest":"17bf8bbfe3597df3220aec16f61429bbfbd760995238965f0d76b2322d25cfa9"`.
Every invocation starts over, and each one leaves a new
`/tmp/wubuos_agent_turn_<pid>` directory behind (12 such directories had
accumulated on the box). The agent's continuation memory, journal recovery,
and `max_turns` budget are dead weight from the CLI.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` / `keenable fetch` for any additional
live research; do not fabricate citations. Already-fetched starting points:

- **Keep an agent running through crashes**,
  <https://cua.ai/docs/spaces/guides/keep-an-agent-running> — tool calls are
  journaled before they run and a restarted driver resumes the same session
  from the session's journal state directory.
- **Crash recovery** (durable agent kernel), <https://zidane.si/docs/durability>
  — committed entries and effect records persist per run; a resume continues
  from the last checkpoint rather than replaying finished turns.
- **Step Persistence**, <https://pydantic.dev/docs/ai/harness/step-persistence> —
  an append-only step-event trail and side-effect ledger let a later process
  tell which tool calls completed and which may not have run.

The design lesson for WuBuOS: an "episode-persistent" agent is only real when
a *new process* can point at the same workspace, replay the committed journal,
and continue the same turn budget.

## Goal

1. **Add an explicit persistent agent workspace to the live CLI.** Extend
   `wubuos` / `run_agent_turn_mode()` with `--agent-workspace DIR` (path
   validated, fail closed on invalid paths). When it is set, use that directory
   for the `WuBuOSAgentCfg.workspace_root` instead of a PID-scoped temp path.
   When it is not set, keep the existing one-shot behavior (and clean up the
   temporary workspace on exit so runs no longer leak `/tmp` directories).
2. **Replay and continue the episode on open.** After `wubu_os_agent_init()`
   on an explicit workspace, call `wubu_os_agent_recover()` so committed
   journal records restore `turn`, `accepted`, `rejected`, `last_value` and the
   continuation bytes. Fail closed (`non-zero`) on `corruption_detected`; a torn
   tail may be rolled back and reported, but never silently repaired. Never
   replay / execute a turn twice.
3. **Expose the bounded turn budget.** Add `--agent-max-turns N` (validated
   through `WuBuOSAgentCfg`; no hardcoded limit) so a persisted episode stops
   fail-closed once the budget is exhausted across invocations.
4. **Report the session state honestly.** Extend the JSON line with the recovered
   journal facts (`recovered`, `journal_records`, `journal_replayed`,
   `journal_rollbacks`, `truncated_bytes`, `corruption_detected`, and the
   workspace path). Keep existing fields (`valid`, `value`, `turns`,
   `accepted`, `rejected`, `continuation_bytes`, `max_bn2`, `state_digest`)
   unchanged in name and semantics.
5. **Compose with the Lane 23 trace export.** Exporting a trace from a
   persistent workspace must include every recovered/committed turn in the
   chain (not just the current invocation), and the exported JSONL must still
   be accepted by `wubu_wizard_trace_ingest_file()` / `_buffer()` with zero
   rejections.
6. **Add targeted tests and a gate.**
   - In `tests/test_wubu_os_agent.c` (or a new `tests/test_wubu_os_agent_session.c`):
     two turns across two separate `wubu_os_agent_init()` + `_recover()`
     sessions on one workspace produce `turns 1 -> 2`, preserve the continuation
     bytes and continue the state digest deterministically;
     `max_turns` fails closed on the next call; a tampered journal is rejected;
     a torn tail rolls back exactly; a recovery fixture with zero records still
     yields turn 1.
   - Add a small gate (for example `scripts/wubu_os_agent_session_gate.py` and
     `make eval-wubuos-agent-session`) that drives the real `wubuos_fast`
     binary across two invocations with the same `--agent-workspace`, proves
     `turns:1` then `turns:2`, proves the continuation/journal persisted, proves
     `--agent-max-turns` is enforced, and fails closed on a corrupted journal.
     Do not weaken `make eval-wubuos-agent`.
7. **Measure before and after** with exact commands/numbers: the repeated-invocation
   reproduction above (before), and after: first call `turns:1`, second call
   `turns:2` with the same continuation and a changed digest, third call rejected
   at `--agent-max-turns 2`, plus the recovered journal record counts and the
   multi-turn trace record count.

## Documentation

Update `README.md` and `docs/WUBUOS_AGENT.md` with the new flags, the recovery
semantics, the exact measured before/after numbers, and the caveat that the
journal covers symbolic tool turns only (not model reasoning text). Keep
`docs/WIZARD_TRACE_INGEST.md` accurate for the multi-turn trace export.

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- Only your new/modified tests plus the targeted session gate (e.g.
  `./test_wubu_os_agent`, any new session test, and your new gate), plus
  `./test_wizard_trace_ingest` if you touch shared trace helpers.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — workspace, turn budget,
  continuation cap and all bounds come from config/CLI.
- Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided
  `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance
  at `p < 0.05`.
- Do not edit `src/wubu_wizard_distill.c`, `src/wubu_continual_train.*`,
  `src/wubu_main.c`, or any sandbox wrapper.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary workspaces before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l26-wubuos-agent-session-persist` only.
