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
# Phase 21 Lane 34: wire the audit chain and an external head pin into the one-shot `wubuos --agent-turn` CLI

Work in `/workspace/WuBuPreTrain-phase21-l34` on branch
`feat/phase21-l34-wubuos-agent-audit-cli`, starting from the finished Lane 30 commit
`13a78ee` (`feat/phase21-l30-wubuos-agent-audit-chain`, which already includes the
Lane 23 trace export, Lane 26 persistent sessions and Lane 30 audit library).

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running lanes:
- `phase21_l32_wubuos_shell_effect_gate` owns `src/wubu_os_shell.*`,
  `include/wubu_os_shell.h`, `tests/test_wubu_os_shell.c`,
  `scripts/wubu_os_shell_gate.py`, `docs/WUBUOS_SHELL_SESSION.md`.
- `phase21_l33_wizard_training_receipt` owns `include/wubu_wizard_train.h`,
  `src/wubu_wizard_train.c`, `src/wubu_wizard_main.c`,
  `tests/test_wizard_train.c`, `scripts/wubu_wizard_distill_gate.py`,
  `docs/WIZARD_TRAIN.md`.
- Do not edit `src/wubu_wizard_*`, `src/wubu_os_shell.*`, or the
  `--wizard-trace-ingest` block that Lane 31 owns in `src/wubu_os_main.c`.

This lane only adds the `--agent-audit-*` option block and the `--agent-turn`
JSON/exit behavior in `src/wubu_os_main.c`. Prefer CLI-only composition: the
library (`WuBuOSAgentCfg` / `WuBuOSAuditConfig`) already carries the audit
configuration, the out-of-workspace `agent_root` guard, and the
`pin_head` / `expected_head_hash` / `expected_count` fields. Only make an
additive library change if a real blocker is demonstrated.

## Measured weakness (verified on 13a78ee)

Lane 30 added a hash-chained, recorder-authored audit trail at
`wubu_os_agent_turn()` and recovery verification, but the live one-shot CLI
never constructs the audit config:

- `rg -n "agent-audit" src/wubu_os_main.c` returns **0 matches** on `13a78ee`.
- `wubu_os_agent_default_config()` sets `audit_enabled = false`
  (`src/wubu_os_agent.c:317`), and `run_agent_turn_mode()`
  (`src/wubu_os_main.c:1517-1660`) sets only `os`, `seed`, `workspace_root` and
  `max_turns`; it never sets `audit_enabled`, `audit_kind`, `audit_target` or
  any `WuBuOSAuditConfig` field.
- Running `./wubuos --agent-turn '2+3' --agent-workspace "$ws"` on `13a78ee`
  emits:
  `{"mode":"agent-turn", ..., "trace_records":0, "recovered":true, ...}`
  with **no `audit_*` field** and leaves `audit_enabled` at its default `false`.
- The library does verify the audit chain on recovery when enabled
  (`src/wubu_os_agent.c:570-585`, `:702-721`) and records
  `audit_records` / `audit_head` / `audit_verified` in the recovery report, but
  the CLI has no way to enable it, supply the recorder key, or pin the
  expected head/count.
- The documentation states this openly:
  `docs/WUBUOS_AGENT.md:258-263` ("The one-shot `wubuos --agent-turn` CLI path
  does not construct an audit config yet, so it remains audit-disabled") and
  `docs/WUBUOS_AUDIT_LOG.md:213-217` ("does not expose these audit config
  fields yet").

Consequence: the live one-shot `wubuos --agent-turn` path still produces no
tamper-evident audit records at all. Even callers that pass an external pin
cannot verify that the recovered audit head matches what they expect before
allowing a new turn.

## Research hop (Keenable primary sources, fetched live)

- **Tracekit: Tamper-Evident Intent–Reasoning–Action Auditing for AI Agents**,
  <https://arxiv.org/html/2609.35659> — the agent process holds no signing key;
  a signer outside the agent's reach signs and chains tool calls, and the
  verifier checks a self-contained bundle against a **trust configuration the
  verifier pins**. Integrity and an un-witnessed run must never be reported as
  stronger assurance than they have.
- **Agent Flight Recorder: Tamper-Evident Audit Trails with On-Chain Anchoring
  for Long-Horizon Tool-Using Agents**, <https://arxiv.org/pdf/2609.01931> —
  hash chaining gives ordering and tamper evidence, while periodic external
  anchoring of epoch roots lets a verifier detect deletion/truncation.
- **Transparency Proofs**, <https://docs.near-intents.org/integration/agent-api/transparency>
  — verification must use a trusted checkpoint that does **not** come from the
  proof itself, and the witness key/head is pinned by the verifier rather than
  read from the API response.

Design lesson for WuBu: a hash chain alone only detects rewrites that leave the
last record intact. The live effect boundary needs (a) the recorder-owned
config enabled from the real CLI and (b) an external count/head pin checked
**before** the next turn is appended.

## Goal

1. **Optional CLI audit flags.** Add flags to the `--agent-turn` CLI path
   (all optional; with none supplied, the behavior and JSON fields must remain
   backward compatible, audit stays disabled and writes no audit files):
   - `--agent-audit-log PATH` — recorder-owned append-only audit log.
   - `--agent-audit-anchor PATH` — recorder-owned count/head anchor.
   - `--agent-audit-key PATH` — recorder-only authority key file, raw 32
     bytes or 64 lowercase/uppercase hex characters; must not live in the
     agent workspace.
   - `--agent-audit-recorder ID`, `--agent-audit-agent ID`,
     `--agent-audit-principal ID`.
   - `--agent-audit-kind N` — non-zero event kind (required when audit is on).
   - `--agent-audit-target N` — event target id (default 0).
   - `--agent-audit-max-records N` — bound passed through to the audit config.
   - `--agent-audit-sync` — fsync each audit append.
   - `--agent-audit-pin HEAD_HEX` and `--agent-audit-pin-records N` — an
     external expected chain head (64 hex chars) and record count. Both must be
     supplied together to enable pinning; reject a half-supplied pin.
2. **Fail-closed config construction.** Build `WuBuOSAuditConfig` from the
   flags, set `audit_enabled = true`, `audit_kind`, `audit_target`, and call the
   existing validation path. Reject (non-zero exit, no turn executed):
   - missing or unreadable key file, wrong key length, invalid hex,
   - missing log or anchor path,
   - log/anchor/key inside the agent workspace (remember that the workspace may
     be created under `/tmp` when `--agent-workspace` is omitted),
   - zero/unknown event kind, out-of-range `max_records`,
   - malformed pin hex or a pin with only one of head/count.
   Do not construct any audit state if `--agent-audit-log` is not supplied.
3. **Check the pin before appending.** When a persistent workspace is used,
   run recovery as today, then verify the audit chain (recovery already does
   this when audit is enabled) and, if a pin was supplied, require
   `recovery.audit_records == expected_count` **and**
   `recovery.audit_head == expected_head_hash`. On mismatch: do not execute a
   new turn, leave the log/workspace unchanged, report `audit_verified:false`
   and `audit_pin_ok:false`, and exit non-zero. Do not print or emit the key.
4. **Report the result.** Extend the `--agent-turn` JSON with fields such as:
   `audit_enabled`, `audit_verified`, `audit_records`, `audit_head` (lowercase
   hex), `audit_appended`, `audit_pin_checked`, `audit_pin_ok`. Keep all
   existing fields and their meanings unchanged. After the turn, re-verify the
   audit chain/head and make the process exit non-zero if verification fails,
   the audit append failed, or the pin failed.
5. **No duplicate policy logic.** Reuse `wubu_os_audit_validate_config()` and
   the agent recovery/turn paths; do not weaken the existing in-workspace
   guard or the recorder-authored-only write path. The CLI must never hold the
   key in printed JSON or persist it into the workspace.
6. **Tests and targeted gate.**
   - Add CLI-level regression coverage in a focused gate
     (e.g. `scripts/wubu_os_agent_cli_audit_gate.py`, or extend
     `scripts/wubu_os_agent_gate.py` without weakening its existing bars) that
     drives the real `./wubuos --agent-turn` binary.
   - Cover: audit disabled parity; one persistent turn with audit enabled
     (`audit_records=1`, non-empty head, `audit_verified=true`); a second turn
     extends the chain (`audit_records=2`); approved pin passes; wrong head,
     wrong record count, half-supplied pin, and a tampered log all fail closed;
     an audit log/anchor inside the workspace is rejected; the key never
     appears in JSON.
   - Add a `--self-test` with planted pin/tamper failures.
   - Add unit coverage only where the CLI cannot be exercised directly (the
     existing `tests/test_wubu_os_agent.c` remains the main library suite).
7. **Measure before and after** with exact commands and numbers: show the
   audit-disabled JSON on `13a78ee` (no `audit_*` fields), then the audited run
   on the new branch with `audit_records`, `audit_head`, `audit_verified`, and
   a rejected mismatched pin. Do not claim a model-quality improvement.
8. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided
   `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance
   at `p < 0.05`.

## Documentation

Update `README.md`, `docs/WUBUOS_AGENT.md` and `docs/WUBUOS_AUDIT_LOG.md` with
the new flags, the pin contract, the JSON fields, exact before/after commands
and numbers, and the honest caveat: this is userspace tamper-evidence, the
authority key must stay outside the agent's write authority, the pin must come
from an independent channel, and a same-user process holding the key can still
forge records.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wubu_os_agent` (and its sanitizer build if available) plus the new
  CLI audit gate and its `--self-test`.
- Reproduce the audit-disabled baseline and the audited/pinned CLI turn.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every bound, kind,
  identity, timeout and path comes from config/CLI.
- Do not edit `src/wubu_os_shell.*`, `include/wubu_os_shell.h`,
  `src/wubu_wizard_*`, `tests/test_wubu_os_shell.c`,
  `tests/test_wizard_train.c`, or the `--wizard-trace-ingest` option block in
  `src/wubu_os_main.c`.
- Do not relaunch finished lanes 23/26/30 or add another sandbox wrapper.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary workspaces before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l34-wubuos-agent-audit-cli` only.
