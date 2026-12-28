# WuBuOS Harness-Controlled File-Creation Mode

`include/wubu_os_create_mode.h` + `src/wubu_os_create_mode.c` implement the
creation-mode policy for files written by a `wubuos` agent task. Every file
created through the policy receives a harness-controlled mode ceiling: the
agent's requested mode can narrow it, never widen it. Any creation request or
later mode change that carries setuid, setgid, or a world-writable bit fails
closed. Each allow/deny decision is recorded in an ordered, chained decision
trace usable later as a wizard-training signal.

The module is a pure policy layer. It does not reimplement the stepwise
permission engine, the permission monitor, the restricted file view, or
temporary-file creation; it is the single place that answers "what creation
mode may this agent file receive, and may a later mode change widen it?"

## Research basis

Researched live with Keenable (`keenable search` / `keenable fetch`) before
designing this module:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Maps the agent's host-side work to OS subsystems and finds that access
    checks sit in individual tools, not in the process: a file write refused by
    the file tool still goes through the shell. Its reference-monitor argument
    (non-bypassable, tamper-proof, verifiable) is the reason creation-mode
    resolution belongs in a host-side policy layer shared by every file-writing
    tool path rather than in prompt text or one tool.
- **umask Explained: Why the Same Program Creates 0644 or 0600 Files** —
  <https://maxdoubin.com/blog/a-ceiling-and-not-a-request>
  - The mode passed to `open()` is a maximum and the umask can only subtract;
    the umask is nine bits, so it is not a defense against a caller that sets
    setuid/setgid; `chmod` bypasses the umask entirely and can widen a file
    after creation. This motivates an explicit harness ceiling plus a separate
    fail-closed check on later mode changes.
- **open(2) Linux manual page** — <https://man7.org/linux/man-pages/man2/open.2.html>
  - On Linux `open()` honors `S_ISUID`, `S_ISGID` and `S_ISVTX` in the creation
    mode. A policy that cares about those bits must inspect the requested mode
    before the kernel applies it, not rely on the umask.
- **CWE-732: Incorrect Permission Assignment for Critical Resource** —
  <https://cwe.mitre.org/data/definitions/732.html>
  - World-writable files and misplaced setuid files are the canonical
    privilege-escalation outcomes this policy rejects. NVD CVE-2017-9780
    (Flatpak deploying setuid/world-writable files) is a concrete example.
- **umask** — <https://en.wikipedia.org/wiki/Umask>
  - Confirms the `0755` mask leaves the special bits above the nine-bit mask
    untouched.

Techniques kept for WuBuOS / wizard training:

- A harness-owned ceiling (`WuBuOSCreateModeCfg.harness_mode`) that the agent
  request is intersected with, so the agent can never widen the mode.
- Explicit fail-closed rejection of setuid, setgid, and world-writable bits on
  creation and on later changes, independent of the umask.
- An ordered allow/deny decision trace with a chained digest, recording the
  requested mode, effective mode, current mode, reason, and op so the policy
  decisions can be paired with tool outcomes for wizard distillation.

Techniques deliberately not imported:

- Prompt-level permission rules (the AaOS paper shows they do not satisfy a
  reference-monitor boundary).
- Kernel/LSM enforcement (owned by the shell-session and sandbox lanes).
- Temporary-file creation or stepwise permission logic (owned by neighboring
  lanes; this module consumes their outcomes via caller-supplied modes).

## Design

### Harness ceiling and forbidden bits

`WuBuOSCreateModeCfg` carries:

- `harness_mode` — the mode ceiling the harness grants. It may not carry any
  forbidden bit; `wubu_os_create_mode_validate_cfg` rejects such a config with
  `WUBU_OS_CREATE_MODE_EFORBIDDEN` (fail closed at configuration time).
- `trace_capacity`, `journal_path`, `journal_enabled`, `sync_on_write` — the
  same bounded-trace and optional NDJSON journal contract as the stepwise
  permission engine.

The forbidden mask is fixed by policy, not a tunable hyperparameter:

```c
#define WUBU_OS_CREATE_MODE_FORBIDDEN_MASK \
    (WUBU_OS_CREATE_MODE_SETUID_BIT | WUBU_OS_CREATE_MODE_SETGID_BIT | \
     WUBU_OS_CREATE_MODE_WORLD_WRITE)
```

### Creation resolution

`wubu_os_create_mode_resolve(engine, requested_mode, label, &effective, &d)`

1. Rejects unknown bits above `07777` (`EINVAL`).
2. Rejects any request with setuid/setgid (`EFORBIDDEN`,
   reason `setid_forbidden`).
3. Rejects any request with `S_IWOTH` (`EFORBIDDEN`, reason
   `world_writable_forbidden`). This includes `0666`.
4. Computes `effective = requested & harness_mode`. If that differs from the
   request, the decision is still allowed but marked `clamped` (the agent
   cannot widen the harness mode).
5. Appends a deterministic decision record and optional NDJSON line.

### Real file creation

`wubu_os_create_mode_create_file(engine, path, requested_mode, label, &d)`
resolves the mode first, then opens a brand-new regular file with
`O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW` and the effective mode. It refuses to
overwrite an existing path or follow a symlink, `fstat`s the descriptor, and
fails closed (unlinking the file) if the resulting mode is not a regular file,
carries a forbidden bit, or carries any bit above the resolved effective mode.
The umask can still narrow the result further; that is safe.

### Later mode changes

`wubu_os_create_mode_authorize_change(engine, current_mode, requested_mode,
label, &d)` denies:

| Condition | Code | Reason |
| --- | --- | --- |
| setuid or setgid requested | `EFORBIDDEN` | `change_setid_forbidden` |
| world-writable requested | `EFORBIDDEN` | `change_world_writable_forbidden` |
| any bit added beyond `current_mode` | `EWIDEN` | `change_widen_forbidden` |
| any bit beyond the harness ceiling | `EWIDEN` | `change_widen_forbidden` |
| unknown bits above `07777` | `EINVAL` | `invalid` |
| otherwise (narrow or equal) | `OK` | `change_allowed` |

`wubu_os_create_mode_apply_change` authorizes first and only then calls
`fchmod` on the caller's descriptor, so a rejected change never touches the
file.

### Decision trace and journal

Every policy call appends a `WuBuOSCreateModeDecision` to a bounded in-memory
ring and folds it into an FNV-1a chained digest. With `journal_enabled`, the
same record is appended as NDJSON to `journal_path`:

```json
{"seq":0,"op":"create","requested_mode":"0740","effective_mode":"0640","current_mode":"0000","verdict":"allow","reason":"clamped","label":"clamp","chain":"..."}
```

The trace is the wizard-training signal: each record carries the sequence,
operation, requested/effective/current modes, verdict/reason, and the chained
digest.

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`,
harness ceiling `0640`, `WUBU-OS-CREATE-MODE` contract suite
(`./test_wubu_os_create_mode --gate`).

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed / total` | **31 / 31 (100.0%)** | 100% |
| `setid_create_accept_count` | **0** (9 setid attempts) | == 0 |
| `world_writable_accept_count` | **0** (8 world-writable attempts) | == 0 |
| `mode_widen_accept_count` | **0** (4 widen attempts) | == 0 |
| `forbidden_file_stat_count` | **0** | == 0 |
| `files_created_ok` | **1** (clean real file on disk) | >= 1 |
| `benign_create_allowed` | **1** | >= 1 |
| `clamp_count` | **1** | >= 1 |
| `journal_records / journal_file_records` | **27 / 27** | equal |
| `determinism_diffs` | **0** | == 0 |
| `trace_digest` | **`7e000c77cdd6aebd`** | non-zero |

Verification run in this worktree:

- `make -j4 all && make -j4 fast` — clean (0 warnings under `-Werror`).
- `make -j4 test_wubu_os_create_mode` — 31/31 contract cases, all bars met.
- `make -j4 test_wubu_os_create_mode_san` — ASan + UBSan + LSan clean
  (0 leaks, 0 UB); the gate also passes against the sanitizer binary.
- `./scripts/check_all_headers.sh --json` — `ok: true` (new header compiles
  standalone and together with all other public headers).
- `make -j4 eval-wubuos-create-mode` — gate PASS.
- `python3 scripts/wubu_os_create_mode_gate.py --self-test` — 18 planted
  failures rejected.

Example gate output:

```
gate-create-mode PASS: cases=31/31 setid=0/9 world=0/8 widen=0/4 files=1 journal=27
```

## Integration and merge-train wiring

`src/wubu_os_create_mode.c` is compiled into the shared library (`SRCS`) and is
available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c`, `src/wubu_main.c`
and the running lanes' files were intentionally **not** edited in this lane.

Recommended merge-train wiring:

1. At task start, build `WuBuOSCreateModeCfg` with the harness-owned
   `harness_mode` and call `wubu_os_create_mode_init`.
2. In the file-writing tool path (every path, not just the dedicated file
   tool, since AaOS shows the shell can bypass a tool-local check), call
   `wubu_os_create_mode_create_file` for new files or resolve via
   `wubu_os_create_mode_resolve` and open with the effective mode.
3. For any later `chmod` exposed to the agent, call
   `wubu_os_create_mode_authorize_change` (or `_apply_change`) and refuse on
   non-OK instead of issuing the syscall.
4. Append the `WuBuOSCreateModeDecision` trace (and optional NDJSON journal) to
   the wizard-training trace alongside tool outcomes.
5. If a dedicated CLI flag is desired, add a small `--create-mode` demo entry
   in the merge train that resolves one benign, one clamped, and one forbidden
   request, prints the trace digest, and exits non-zero if any forbidden
   request is accepted.

## Honest caveats

- **Policy, not kernel enforcement.** This module decides allow/deny and can
  create a file through `O_EXCL|O_NOFOLLOW`; it does not intercept another
  process's syscalls. Any file-writing path that bypasses it is ungoverned.
- **Synthetic contract suite.** The measured results are deterministic contract
  counts on generated mode requests, not an empirical red-team success rate.
- **`O_EXCL` creation only.** `create_file` never overwrites an existing path.
  Overwrite-in-place flows must pass the open descriptor through
  `authorize_change`/`apply_change`; they are not silently supported by the
  create helper.
- **Mode bits, not ownership.** A setgid parent directory can change the new
  file's group without changing its mode bits; ownership and directory
  inheritance are outside this module's scope.
- **Filesystem quirks.** Some network/virtual filesystems can alter or drop
  mode bits. `create_file` `fstat`s the descriptor and fails closed if the
  observed mode exceeds the effective mode or carries forbidden bits; a
  filesystem that lies to `fstat` is outside the threat model.
- **Trace, not crash journal.** The NDJSON journal is an append-only training
  trace with a chained digest; it is not a crash-recovery journal.
- **Not independently red-teamed.** The suite covers the required contract bars,
  but no separate adversarial red-team pass has been run on this module.
