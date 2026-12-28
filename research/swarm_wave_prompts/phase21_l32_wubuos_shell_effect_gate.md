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
# Phase 21 Lane 32: compose the taint gate and effect-bound approval into the live wubuos shell effect boundary

Work in `/workspace/WuBuPreTrain-phase21-l32` on branch
`feat/phase21-l32-wubuos-shell-effect-gate`, starting from `main` at commit
`aee0891`.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running merge train and from the two running lanes:
- `phase21_l30_wubuos_agent_audit_chain` owns `src/wubu_os_agent.*`,
  `tests/test_wubu_os_agent.c`, `scripts/wubu_os_agent_gate.py`,
  `docs/WUBUOS_AGENT.md`, `docs/WUBUOS_AUDIT_LOG.md`.
- `phase21_l31_wizard_trace_outcome_filter` owns
  `src/wubu_wizard_trace_ingest.*`, `tests/test_wizard_trace_ingest.c`,
  `docs/WIZARD_TRACE_INGEST.md`, and the `--wizard-trace-ingest` path inside
  `src/wubu_os_main.c`.

Therefore: do **not** edit `src/wubu_os_agent.*`, `src/wubu_os_main.c`,
`src/wubu_wizard_trace_ingest.*`, `src/wubu_wizard_*`, `src/wubu_continual_train.*`
or `src/wubu_os_tool_rl.*`. Do not relaunch or duplicate finished lanes. Do not
run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `aee0891`)

The persistent shell session is the only *real* command-execution boundary in
`wubuos`, and neither pre-effect policy module is called at it:

- `wubu_os_shell_session_run()` (`src/wubu_os_shell.c:1795`) checks its lexical
  policy and the optional exec-allow/seccomp attachments, then immediately
  calls `shell_exec_command()` (`src/wubu_os_shell.c:1958`). There is no policy
  call between those two points.
- `rg -n "taint|approval" src/wubu_os_shell.c` returns **zero matches** on
  `aee0891`, and `include/wubu_os_shell.h` only exposes
  `wubu_os_shell_session_attach_exec_allow` and
  `wubu_os_shell_session_attach_seccomp`. It has no hook for
  `wubu_os_taint_gate()` (`include/wubu_os_taint_log.h:163`) or
  `wubu_os_approval_commit()` (`include/wubu_os_approval_bind.h:222`).
- `README.md:229` records that the pre-effect taint log "is not yet in the live
  agent dispatch path", and `README.md:285` describes the approval binding as a
  "commit-boundary predicate a release adapter consults" — no live path
  consults it. The FULL_DEVILS audit (`docs/FULL_DEVILS_ADVOCACY_AUDIT.md:188-220`)
  records the same gap for the shell-confinement / taint / permission modules:
  they are reachable only as standalone contract CLI hooks.
- Consequence: with a payload registered as tainted via `wubu_os_taint_register`
  (e.g. bytes fetched from an untrusted page), or with no approval bound to the
  exact command digest, `wubu_os_shell_session_run()` still launches the
  interpreter and executes the command. Only the lexical deny-list and the
  optional seccomp/exec-allow layers can stop it.

Reproduce on `aee0891` (record the exact commands and output): build the shell
test binary, run a command in a shell session with a taint log that contains the
command bytes registered for the task, and show that the command executes and
the taint gate API is never consulted (`grep` shows no reference from the shell
module). Also show that with no approval issued, `wubu_os_approval_commit()`
has no caller on this path.

## Research hop (Keenable primary sources, fetched live)

- **Defeating Prompt Injections by Design (CaMeL)**,
  <https://arxiv.org/html/2503.18813> — every value carries capability
  metadata describing provenance, and security policies are enforced
  deterministically *when a tool is called*; untrusted data cannot reach a
  side-effecting tool without clearing the policy gate.
- **Treating the Model as an Untrusted Component: Deterministic Policy
  Enforcement, Human Approval and Taint Tracking Against Prompt Injection in
  Tool-Using Agents**,
  <https://arxiv.org/pdf/2611.11571> — deterministic reference monitors, human
  approval and taint tracking, enforced outside the model, outperform in-prompt
  defenses.
- **"Shall We Approve?" Consequence-Aware Approval for Autonomous Coding
  Agents**, <https://arxiv.org/html/2610.40753v1> — for shell commands
  specifically, approval must bind the concrete effect, not the text of the
  request.
- **Approve What, Exactly? Effect Binding and Trusted Rendering for Agent
  Step-Up Authorization**, <https://arxiv.org/html/2610.21063v1> — an approval
  is a second factor only when it binds the exact effect digest and is
  single-use and expiry-checked.

Design lesson for WuBu: the `wubuos` taint gate and approval binding already
exist and encode the policy. What is missing is calling them at the shell's
actual effect boundary, before the interpreter is launched, and recording a
denial in the same journal/telemetry path as the existing `deny_exec_allow`
outcome.

## Goal

1. **Optional attach API on the shell session.** Mirror the existing
   exec-allow/seccomp attachment pattern in `include/wubu_os_shell.h`:
   - `wubu_os_shell_session_attach_taint(session, WuBuOSTaintLog *log,
     const char *task_id)` — `NULL` clears; the taint log and task id are
     caller-owned.
   - `wubu_os_shell_session_attach_approval(session,
     WuBuOSApprovalEngine *engine, ...)` — `NULL` clears; any approver name,
     policy digest, effect classification and validity window stay in
     caller-supplied config.
   Both attachments must be opt-in: with neither attached, the existing
   behavior and every existing test number stay bit-identical.
2. **Pre-exec gate ordering.** In `wubu_os_shell_session_run()`, after the
   existing lexical policy and exec-allow checks and **before**
   `shell_exec_command()`:
   - Build the typed effect descriptor for the command (command bytes,
     resolved cwd, configured interpreter, task id; bounded by caller config)
     and call `wubu_os_taint_gate()`. A taint denial must fail closed.
   - For commands the caller classifies as irreversible (caller-supplied
     classification callback or config list — **no hardcoded command list** in
     the source), call `wubu_os_approval_commit()` against the exact effect
     digest. Missing, expired, mismatched or reused approvals must deny.
   - Any gate error (including IO/allocation) fails closed. Never invoke the
     interpreter or the release callback on denial.
3. **Denial accounting.** Record a denial in the existing shell journal and
   telemetry with distinct action names (e.g. `deny_taint`, `deny_approval`),
   add dedicated counters to `WuBuOSShellStats`, and return a distinct negative
   status. The shell must not bump `allowed` on a denial.
4. **Config-driven.** Every bound, taint window, effect-class predicate,
   approver identity and validity window comes from caller config/CLI. No
   hardcoded manifold constants or hyperparameters.
5. **Regression tests** in `tests/test_wubu_os_shell.c`:
   - a tainted command is denied (`deny_taint`), the interpreter never runs and
     no artifact is produced;
   - after `wubu_os_taint_review()` covers the exact effect, the same command
     is allowed;
   - a command classified as irreversible with no approval is denied
     (`deny_approval`), and a mismatched/expired/reused approval is denied;
   - an approval bound to the exact command digest allows the command;
   - with no attachments attached, the historical behavior is byte-identical
     (re-run an existing allow/deny case and compare);
   - invalid attach arguments are rejected fail-closed.
6. **Gate.** Extend `scripts/wubu_os_shell_gate.py` with the new stats fields
   and a `--self-test` planted-failure case (a tainted command that the gate
   must reject). Do not weaken any existing bar.
7. **Measure before and after** with exact commands and numbers: show the
   tainted command executing on `aee0891` and denied after the change; show the
   reviewed/sanctioned command still executing; record the exact counters and
   the shell session digest.
8. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`)
   as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at `p < 0.05`.

Note: this lane is intentionally library-level because the running lane 31
edits `src/wubu_os_main.c`. Do not add CLI flags to `src/wubu_os_main.c`; the
`wubuos --shell-cmd` path stays unchanged (no attachments = current behavior),
and the attach API is demonstrated by the unit suite and the gate.

## Documentation

Update `README.md`, `docs/WUBUOS_SHELL_SESSION.md`, and cross-reference
`docs/WUBUOS_TAINT_LOG.md` / `docs/WUBUOS_APPROVAL_BIND.md` with the new attach
API, the pre-exec ordering, the denial counters, exact before/after commands and
numbers, and the honest caveat that this composes two userspace policy modules
into the shell boundary — it is not kernel enforcement, and the session still
has no seccomp/landlock guarantee unless a seccomp policy is attached.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wubu_os_shell` (and its sanitizer build if available),
  `make eval-wubuos-shell`, and the gate's `--self-test`.
- Reproduce the tainted-command denial and the sanctioned command allow.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold and
  policy list comes from config/CLI.
- Do not edit `src/wubu_os_agent.*`, `src/wubu_os_main.c`,
  `src/wubu_wizard_*`, `src/wubu_continual_train.*`, or `src/wubu_os_tool_rl.*`.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary files before committing, inspect
  the staged diff for secrets and unrelated changes, and commit cleanly on
  `feat/phase21-l32-wubuos-shell-effect-gate` only.
