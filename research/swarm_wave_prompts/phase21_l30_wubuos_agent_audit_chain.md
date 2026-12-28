You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - only the new/modified tests and the targeted gate for this lane
5. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 30: hash-chained audit trail at the live WuBuOS agent effect boundary

Work in `/workspace/WuBuPreTrain-phase21-l30` on branch
`feat/phase21-l30-wubuos-agent-audit-chain`, starting from the finished
`phase21_l26_wubuos_agent_session_persist` commit `aad213e`
(`feat/phase21-l26-wubuos-agent-session-persist`), so the audit trail composes
with persistent workspaces, recovery, and trace export.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running merge train and from the running lanes:
`phase21_l27_wizard_absorb_baseline` (`src/wubu_wizard_train.*`,
`src/wubu_wizard_main.c`), `phase21_l28_wizard_distill_rollback`
(`src/wubu_wizard_distill.*`, wizard-distill flags in `src/wubu_main.c`), and
`phase21_l29_tool_rl_oracle_leak` (`src/wubu_os_tool_rl.*`). Do not relaunch or
duplicate finished lanes l17-l26. Do not touch `src/wubu_wizard_*`,
`src/wubu_continual_train.*`, or `src/wubu_os_tool_rl.*`. Do not edit
`src/wubu_os_main.c`'s `--tool-rl` path. Do not run the full
`scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `aad213e`)

The live `wubuos` agent turn path does not invoke the independent
recorder-authored audit log, even though that module exists and was built for
exactly this effect boundary:

- `src/wubu_os_agent.c:886-1003` (on `aad213e`): `wubu_os_agent_turn()` submits
  one `WUBU_OS_SYSCALL_TOOL_EXEC`, cross-checks `wubu_os_tool_eval`, writes the
  CRC32C agent journal, and updates `state_sha256`. `rg -n "audit"
  src/wubu_os_agent.c` finds only the kernel's `wubu_os_tool_audit` malformed
  corpus probe — never `wubu_os_audit_log_*`.
- `include/wubu_os_audit_log.h:1-21` documents the module that is supposed to
  close this: a recorder outside the agent's write authority, a keyed
  SHA-256 hash chain, and a trusted count/head anchor that detects deletion,
  reordering, or truncation. None of it is on the agent turn path.
- `docs/FULL_DEVILS_ADVOCACY_AUDIT.md:188-220` records the measured finding:
  23 `wubuos` modules are reachable only as demo CLI hooks, and its top
  engineering item says permission, egress, taint, provenance, and shell
  confinement modules must "invoke ... at the actual tool/effect boundary."
- `wubu_os_agent_recover()` verifies only per-record CRC32C and commit
  trailers. A fully rewritten, internally consistent journal (same record
  count, recomputed CRCs) is accepted; there is no outside trusted anchor/head
  binding the recovered turn count to a recorder-authored audit chain.

So the "effect boundary" has a local journal, but no tamper-evident chain that
an external verifier can pin.

## Research hop (Keenable primary sources, fetched live)

- **Tamper-Evident Intent–Reasoning–Action Auditing for AI Agents** (Tracekit),
  <https://arxiv.org/html/2609.35659> — a signer outside the agent authorizes
  and signs each tool call, decision, and result in a per-run hash chain, so a
  third party can check the run offline against a verifier-pinned trust config.
- **Tamper-Evident, Replayable Evidence for Autonomous AI Agent Runs**
  (NovaFabric), <https://arxiv.org/html/2609.12582> — an append-only,
  Merkle-logged execution record with policy events, approval events, and a
  tamper-evidence seal at the granularity of an agent session.
- **Agent Flight Recorder: Tamper-Evident Audit Trails with On-Chain Anchoring
  for Long-Horizon Tool-Using Agents**, <https://arxiv.org/pdf/2609.01931v1> —
  canonical per-action events binding intent → policy → execution → effect,
  hash-chained and Merkle-batched so an external verifier can check them.

Design lesson for WuBu: the agent's own journal is necessary state, but the
tamper-evidence guarantee requires a separate recorder-owned, keyed chain whose
head/count is anchored outside the agent's writable workspace and checked on
recovery.

## Goal

1. **Compose the existing audit log into the agent.** Add an optional
   `WuBuOSAuditConfig` as part of `WuBuOSAgentCfg` (own storage and lifetime in
   `WuBuOSAgent`, configured by the caller; disabled by default). When audit is
   not enabled, behavior must stay bit-identical to `aad213e`.
2. **Fail-closed configuration validation at init.** When audit is enabled,
   validate in `wubu_os_agent_init()` that the log path and anchor path are
   outside `workspace_root` (reuse the module's existing validator — do not
   reimplement its path logic), that the authority key is present, and that the
   existing `max_records` bound is respected.
3. **Record every agent turn at the boundary.** After `wubu_os_agent_turn()`
   gets the kernel verdict, append one recorder-authored audit event through
   `wubu_os_audit_append()` (not `_append_agent()`): deterministic tick = turn,
   verdict = allow/deny matching the kernel accept/reject outcome, tool identity
   and a bounded detail derived from the turn, with the event's target/seq
   supplied from config (no hardcoded constant in the source). Do not copy the
   full expression into the audit detail when the module's bound is smaller.
4. **Anchor recovery.** On `wubu_os_agent_recover()`, verify the audit chain
   (`wubu_os_audit_verify()`) and require its record count/head to agree with
   the replayed committed turns. Tampered, deleted, reordered, or truncated
   audit records must fail closed with a distinct error rather than accepting
   the journal; a count mismatch must be a failure, not a warning. Add the
   audit count/head to `WuBuOSAgentRecoveryReport` (and stats) so callers can
   pin it.
5. **Regression tests** in `tests/test_wubu_os_agent.c`:
   - an accepted turn and a denied turn each append the matching audit verdict;
   - journal-only replay still works and the audit head is stable across two
     recoveries;
   - a truncated, reordered, or bit-flipped audit record makes recovery fail
     closed;
   - an audit anchor count that disagrees with the replayed turns fails closed;
   - the audit-disabled configuration reproduces the historical behavior;
   - the audit log/anchor placed inside `workspace_root` is rejected at init.
6. **Gate.** Extend `scripts/wubu_os_agent_gate.py` and the `--gate` JSON in
   `tests/test_wubu_os_agent.c` with the new audit fields and planted-failure
   self-tests (a tampered audit tail must be rejected).
7. **Measure before and after** with exact commands and numbers: show a
   multi-turn session and a recovery where (a) the audit chain is verified and
   pinned, and (b) a rewritten/truncated audit log is rejected. Record the
   audit record count, head hash, and the recovery verdict before/after.
8. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`)
   as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at `p < 0.05`.

## Documentation

Update `README.md`, `docs/WUBUOS_AGENT.md`, and `docs/WUBUOS_AUDIT_LOG.md` with
the new config fields, the recovery contract, exact before/after commands and
numbers, and the honest caveat that this makes agent turns tamper-evident only
when the recorder is configured and its authority key is kept outside the
agent's writable root; it is not yet wired into every `wubuos` CLI path.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wubu_os_agent` (and its sanitizer build if available),
  `make eval-wubuos-agent`, and the new gate `--self-test`.
- Reproduce the tampered-audit recovery rejection and show the clean recovery.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold comes
  from config/CLI.
- Do not edit `src/wubu_wizard_*`, `src/wubu_continual_train.*`,
  `src/wubu_os_tool_rl.*`, or `src/wubu_main.c`.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l30-wubuos-agent-audit-chain` only.
