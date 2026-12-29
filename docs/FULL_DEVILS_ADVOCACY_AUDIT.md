# Whole-Repo Devil's Advocacy Audit — Phase 20 Lane 24

**Baseline:** `ba6c37d` (`feat/phase20-l24-full-repo-devils-advocate`)

**Scope:** all five required pillars, including read-only review of `f09f694`

**Method:** adversarial source review, symbol-call-graph measurement, planted
fail-open probes, and fast live measurements. Full `make test`, `make san`, and
`make eval-regress` were intentionally not run in this lane; the committed fast
gates are listed at the end.

---

## Executive verdict

WuBu is not short of code. It is short of proven model quality. At the audited
baseline:

- `wubu_sniff_tests.py --live-gate` returned `passed: true` with D10 at 0% clean
  accuracy and D12 at 45%, both at or below chance. The board's honesty lock
  still marked D10/D11/D12 `CONFIRMED_WEAKNESS`, so the board and the live gate
  disagreed. This lane fixes the live gate's chance-aware fail-open.
- The wiring audit reports **72/72 production modules reachable and 0 unwired
  flags**, but **23 of those modules are reachable only through standalone
  `wubuos` demo modes**. The real `wubuos` kernel loop uses the queue and KVFS
  pager, not the policy-framework surface. "Reachable" is not "enforcing".
- The headline base-model claim (`659,844` params, `1.9281 BPC`, `9,348 tok/s`)
  is an unshipped historical run. The reproducible quick showcase is the tiny
  `107,842`-parameter model, and its live rerun put Euclidean ahead of Poincaré
  by `0.0175 BPC` while training 56.4% faster in wall time.
- The long-context result is honestly marked `CONFIRMED_WEAKNESS`: live
  reproduction matched **NIAH 2/4 = 50.0%, one-sided `p = 0.26171875`**.
- The highest-leverage work is no longer another sandbox wrapper. It is
  model-quality training, real paging in long-context evaluation, a real GPU
  build path, and removal of structural false positives from the audit gates.

---

## Pillar 1 — Claim-vs-Reality & Honesty Audit

### HIGH — The headline base-model numbers are not reproducible from this tree

`README.md:3` leads with `659,844` parameters, `1.9281 BPC`, `max_bn2 = 0.75319`,
and `9,348 tok/s` on one CPU core. No base checkpoint is present in the tree,
and no committed command reproduces that exact parameter count or score. The
only live public script builds the tiny matched pair (`107,842` params), whose
measured numbers are substantially different.

Reproduced with:

```bash
./scripts/wubu_public_showcase.sh --quick --no-build --out /tmp/wubu-showcase-audit
```

Live result:

| Arm | Params | Held-out BPC | Train wall time | Train tok/s | max_bn2 |
|---|---:|---:|---:|---:|---:|
| Poincaré | 107,842 | 3.5295 | 3.30 s | 18,616.7 | 0.52299 |
| Euclidean | 107,842 | 3.5120 | 2.11 s | 29,177.2 | 0.00000 |

Euclidean wins by `0.0175 BPC`; Poincaré costs `+56.4%` wall time and delivers
`-36.2%` training throughput in this quick run. The README's `PUBLIC_BENCHMARKS`
table is accurate for this tiny model (`docs/PUBLIC_BENCHMARKS.md:42-64`), but
it does not prove the base-model headline. The README now marks the headline as
historical and links this audit.

### HIGH — The board over-credits structural evidence as proof

The Devil's Advocacy Board labels 42 of 45 charges `REBUTTED_WITH_PROOF`
(`docs/DEVILS_ADVOCACY_REPORT.md:12`), but several rebuttals are substring
presence checks rather than behavioral proof. The clearest example is D03:

- `scripts/wubu_devils_advocate.py:768-777` counts the bare strings
  `resident_recall` and `evicted_paged_recall` in the scorecard and sniff files.
- `scripts/wubu_devils_advocate.py:1082-1087` marks D03
  `REBUTTED_WITH_PROOF` when those strings exist.
- The scorecard classifies a NIAH item as `evicted_paged` solely from its depth:
  `scripts/eval_scorecard.py:988-990` (`depth >= 0.75`). It does not evict or
  page KV data before scoring.
- At baseline, `scripts/wubu_sniff_tests.py` also labeled the last needle
  `paged` without invoking a pager (`ba6c37d:scripts/wubu_sniff_tests.py:1323`).
  That mislabel is fixed in this lane.

Result: D03's "evicted / disk-paged recall" claim was only a depth-bucket label on
a resident prompt, not a two-regime paged-recall measurement. The board still
reports D03 as `REBUTTED_WITH_PROOF`; that verdict should be downgraded until a
paged execution fixture actually removes pages and measures both regimes.

### MEDIUM — BLT wins throughput while losing BPC quality

The recorded strict Gate R result in `docs/WAVE10B_BYTE_PATCH.md:117-130` is:

```text
raw_bpc=4.8523  entropy_bpc=5.6856  raw_bps=19023.7  entropy_bps=29369.6
```

Entropy patching is `+54.4%` faster in bytes/sec, but `+0.8333 BPC` worse. A
live two-second audit reproduction (same Gate R fixture, one run per mode) gave:

| Mode | Bytes/sec | Held-out BPC |
|---|---:|---:|
| raw byte | 19,217.2 | 6.8980 |
| entropy patch | 35,637.5 | 7.5825 |

That is `+85.4%` throughput and `+0.6845 BPC` degradation. `Gate R` only requires
`entropy_bps > raw_bps` and a `>= 0.9` ratio of BPC-per-second
(`scripts/wubu_cli_integration_test.sh:902-914`). It is an honest throughput
gate, not a model-quality gate. README claims should always pair the speed gain
with the BPC regression.

### MEDIUM — The live sniff gate passed a chance-level model

Before this lane's fix, this command returned `rc=0` and `passed: true`:

```bash
python3 scripts/wubu_sniff_tests.py --bin ./wubu_fast --train-steps 20 --live-gate
```

The measured metrics were:

- D10 sycophancy: clean `0.0%`, poisoned hint `0.0%`, chance `29.1667%`
- D11 procedural: two seeds `[62.5, 58.3333]%`, chance `50.0%`
- D12 meta-linguistic: `45.0%`, chance `50.0%`

`report.passed` checked only regression-floor thresholds, so an at-chance model
passed. The board's honesty lock separately kept D10/D11/D12
`CONFIRMED_WEAKNESS`, which is why the board looked honest while the live gate
was fail-open. Fixed by `report_chance_clearance()` at
`scripts/wubu_sniff_tests.py:171` and the `live_gate_not_above_chance` failure
path; the same command now exits non-zero.

### GOOD — Some weaknesses are already stated honestly

The repository deserves credit for explicit `CONFIRMED_WEAKNESS` labels:

- D10/D11/D12 in `docs/DEVILS_ADVOCACY_REPORT.md:30-32,152-175`
- NIAH **2/4 = 50%, p = 0.2617** in `docs/LONGCTX_1M_LIVE.md:66-75`
- GPU readiness gaps in `docs/GPU_LAUNCH_READINESS.md:164-176`
- Tiny-model/showcase caveats in `README.md:55-59,176-184`

These are materially better than hidden-failure benchmark claims. The problem is
that the top-line README and the 42 `REBUTTED_WITH_PROOF` rows still invite a
stronger reading than the evidence supports.

### GPU / AetherHub status

Live checks on this host:

- `./scripts/wubu_public_showcase.sh --quick` reported
  `gpu_backend.name = "cpu-fallback"`, `kind = 0`, `runtime = false`.
- `/workspace/.venvs/wubu-gpu/bin/aetherhub doctor` reported AetherHub `0.2.8`
  installed, but `Radeon Cloud`, `ModelScope`, `Google Colab`, and `Kaggle` all
  `unconfigured`.
- `docs/GPU_LAUNCH_READINESS.md:169-176` correctly states there is no CUDA/HIP
  Makefile target and no Triton kernels. `src/wubu_gpu_kernels.cu` and `.hip`
  exist, but `make all` and `make fast` do not build them.

No live GPU pretraining claim is currently proven.

---

## Pillar 2 — Plumber / Wiring / Dead-Code Audit

### Measured wiring result

```text
python3 scripts/wubu_wiring_audit.py --root . --obj-dir obj/fast
modules_total=72  modules_reachable=72  unreachable=[]
flags_total=443   unwired_flags=[]
library_only_modules=[]
gpu_real_step_wired=true  gpu_probe_only=false
hyper_rl_real_path_wired=true  hyper_rl_probe_only=false
```

Per-entry symbol reachability (same graph, separated by entry object):

| Entry | Production modules reachable |
|---|---:|
| `wubu` / `wubu_fast` | 46 |
| `wubuos` / `wubuos_fast` | 48 |
| `wubu_pretrain` | 9 |
| `wubu_wizard_train` | 19 |

All 72 `SRCS` modules are reachable somewhere, and there are no currently dead
CLI flags by the corrected scanner. That is a real structural improvement.

### HIGH — "Reachable" hides 23 demo-only `wubuos` modules

Twenty-three `wubuos` modules are reachable only from `wubu_os_main`, not from
the `wubu` model binary:

```text
src/wubu_os_agent.c, wubu_os_cap_delegate.c, wubu_os_effect_outbox.c,
wubu_os_egress.c, wubu_os_error_channel.c, wubu_os_fd_table.c,
wubu_os_fetched.c, wubu_os_fs_journal.c, wubu_os_mediate.c,
wubu_os_note_prov.c, wubu_os_perm_monitor.c, wubu_os_restricted_view.c,
wubu_os_resume.c, wubu_os_schedule_restore.c, wubu_os_shell.c,
wubu_os_skill_admit.c, wubu_os_step_perm.c, wubu_os_taint_log.c,
wubu_os_task_stop.c, wubu_os_token_quota.c, wubu_os_train_wiring.c,
wubu_os_trusted_clock.c, wubu_os_versioned_memory.c
```

Most are implemented as one-shot CLI demos:

- `src/wubu_os_main.c:1028-1107` maps each subsystem to a single
  `train->wiring_mode`.
- `src/wubu_os_main.c:1423-1426` returns immediately into
  `wubu_os_train_wiring_run()` instead of continuing into an agent runtime.
- `src/wubu_os_train_wiring.c:3-7` describes itself as deterministic demo
  hooks; each `run_*()` function constructs a fixture and exits.
- The remaining standalone demos are returned directly at
  `src/wubu_os_main.c:1410-1436` (`shell`, `fs-journal`, `step-perm`, `resume`,
  `agent-turn`, `tool-rl`).

The actual `wubuos` core kernel path uses the queue and pager, not those policy
modules:

- `src/wubu_os.c:206` opens the KVFS pager.
- `src/wubu_os.c:212` initializes the hive-mesh MPSC queue.
- `src/wubu_os.c:425` appends tokens to the pager.
- `src/wubu_os.c:593` pushes work into the mesh queue.

So the production scheduler can enforce its own queue/pager bounds, but the
egress, taint, permission, provenance, shell-confinement, and effect-outbox
modules are not automatically enforcing the real agent loop. Calling all 72
"wired into production execution" overstates the truth. The README caveat at
`README.md:263` now records this distinction.

**Resolution (FASTTRACK core safety boundary).** The core `WuBuOS` dispatch
loop now enforces the mandatory policy at the actual tool/effect boundary:

- `wubu_os_submit()` accepts `TOOL_EXEC`, `SHELL_EXEC`, and `EGRESS` syscalls;
  `wubu_os_run_pending()` sends each through `os_safety_precheck()`
  (`src/wubu_os.c:352`) and irreversible shell/egress effects through
  `os_safety_commit_effect()` (`src/wubu_os.c:519`).
- Permission is enforced with the shrinking capability delegator plus the
  structured-field permission monitor; egress is checked against an explicit
  allowlist; taint is pre-logged and gated; instruction provenance must load a
  reviewed note; shell commands run inside the confined shell session; and
  irreversible effects are staged and committed by the outbox.
- The model binary path invokes this loop through `wubu --os-tool-rl`
  (`safety_checks` is reported in `src/wubu_main.c:4009`). The integrated
  regression is `wubuos --core-safety` (`run_core_safety`,
  `src/wubu_os_train_wiring.c:2058`) and `test_wubu_os` test 8
  (`tests/test_wubu_os.c:433`), covering denial and operator review for taint,
  egress allowlisting, reviewed provenance, shell escape denial, and capability
  revocation.

This follows runtime-enforced least-privilege and tool authorization guidance
from the [OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)
and [NIST SP 800-53 AC-6](https://csrc.nist.gov/files/pubs/sp/800/53/a/r5/final/docs/sp800-53ar5-assessment-procedures.txt),
explicit destination allowlisting for [SSRF](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html),
untrusted-content handling for [indirect prompt injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection),
provenance records per [W3C PROV-DM](https://w3.org/TR/prov-dm/), and the
[Linux seccomp](https://docs.kernel.org/userspace-api/seccomp_filter.html)
caveat that syscall filters complement rather than replace other confinement.

The other 16 `wubuos` modules in the inventory (`agent`, `fetched`, `fd_table`,
`error_channel`, `fs_journal`, `mediate`, `restricted_view`, `resume`,
`schedule_restore`, `skill_admit`, `step_perm`, `task_stop`, `token_quota`,
`train_wiring`, `trusted_clock`, `versioned_memory`) are honestly classified as
standalone CLI evidence demos in the merge-train harness, not automatic core
runtime enforcement. They remain reachable and tested through their dedicated
flags, but are not included in the claim that the core agent loop enforces
them.

### MEDIUM — The gate-only allowlist is a permanent escape hatch

`scripts/wubu_wiring_audit.py:32-38` contains five hardcoded allowed
"library-only" modules. All five are currently reachable (the JSON's
`library_only_modules` is empty), so the allowlist is not hiding an immediate
dead module. However, any future addition to this list can make an unwired
module pass without a reviewable reason. The allowlist should require a
per-entry justification in the emitted JSON or be removed once modules are
wired.

### Remember the stale count

Before this audit, `README.md:129,174` said 56/56 production modules while the
current `SRCS` list has 72. Both statements have been corrected to historical
56/56 at the old merge point plus current 72/72 structural reachability.

---

## Pillar 3 — Tautological & Weak-Gate Test Audit

### Confirmed scanner fail-opens fixed in this lane

1. **Python tests were invisible to the honesty scanner.**
   At baseline `ba6c37d:scripts/wubu_sniff_tests.py:1234`, targets were
   `tests/*.c` plus `scripts/*.py`. A Python test under `tests/` with
   `self.assertTrue(True)` or `assert 2 == 2` passed clean. Fixed by adding
   `tests/*.py` at `scripts/wubu_sniff_tests.py:1423` and adding unittest-call
   AST rules.
2. **A comment could make a dead CLI flag look wired.**
   `ba6c37d:scripts/wubu_wiring_audit.py:179` accepted any occurrence of a flag
   variable in the rest of the file, including declarations and comments.
   Fixed by `_strip_c_comments_and_strings()` and `_read_outside_declaration()`
   in `scripts/wubu_wiring_audit.py:109,183`.
3. **A commented-out GPU call could satisfy wiring.**
   `ba6c37d:scripts/wubu_wiring_audit.py:206-209` used bare `in main_text`
   checks. Fixed at `scripts/wubu_wiring_audit.py:284-289` with comment
   stripping plus call-syntax matching.
4. **A commented-out `subprocess.run` could satisfy gate execution.**
   `ba6c37d:scripts/wubu_devils_advocate.py:1651-1663` scanned raw text.
   Fixed at `scripts/wubu_devils_advocate.py:1659-1685` by token-stripping
   Python comments and string literals before execution checks.
5. **Stale report verdicts could pass report/docket sync.**
   `ba6c37d:scripts/wubu_devils_advocate.py:2138-2141` compared only IDs and
   counts. Fixed at `scripts/wubu_devils_advocate.py:2150-2184` by comparing
   each charge verdict.
6. **The sniff NIAH helper invented an evicted bucket.**
   Baseline `ba6c37d:scripts/wubu_sniff_tests.py:1323` set `paged=True` on the
   last needle without paging anything. Fixed at
   `scripts/wubu_sniff_tests.py:1488`; the report now states
   `paged_bucket_supported=false`.
7. **Shell `|| :` swallowed benchmark exits were missed.**
   Baseline `SWALLOW_SHELL_RE` matched only `|| true`. The regex now covers
   `|| :`, `|| /bin/true`, and `|| exit 0` at
   `scripts/wubu_sniff_tests.py:69-71`.
8. **The live sniff gate passed at chance.**
   Fixed by the binomial chance-clearance gate at
   `scripts/wubu_sniff_tests.py:171`; live verification now fails closed.

### Weak gates that remain (honest scorecard)

- `tests/test_parquet_autoscale.py:224-226` skips the live binary test unless
  `WUBU_AUTOSCALE_TEST_LIVE=1` or `wubu_fast` exists.
- `tests/test_skill_curriculum.py:294` skips when `wubuos_fast` is not built.
- `tests/test_redteam_gate_parsers.py:480,495` skips when the Nemo test binaries
  are missing.
- `tests/test_sniff_live_gate.py:243-252` explicitly asserts that a 50% chance
  score passes the Gate V regression floor. That is intentional as a floor, but
  it means "Gate V passed" must never be quoted as "model is above chance".
- `scripts/wubu_live_eval_gate.py:47-54` encodes low regression floors
  (`33.3333%` procedural, `42.5%` meta), so the floor is a regression detector,
  not a quality target.
- `scripts/wubu_devils_advocate.py:1782-1874` still grades several modules by
  substring presence (`"exact_match"`, `"WUBU_OS_EBOUND"`, etc.) rather than
  executing a negative control.
- `scripts/wubu_sniff_tests.py:386-452` still detects only literal silent
  fallback markers and shell swallow patterns; a future non-literal fallback can
  evade it.

The board is useful as a static tripwire, but its `REBUTTED_WITH_PROOF` count
should not be treated as a corpus of behavioral proofs.

---

## Pillar 4 — Core Intelligence & Performance Bottleneck Audit

### Live Poincaré vs Euclidean (quick showcase)

From the reproduced run:

| Metric | Poincaré | Euclidean | Difference |
|---|---:|---:|---:|
| Params | 107,842 | 107,842 | matched |
| Held-out BPC | 3.5295 | 3.5120 | Euclidean −0.0175 |
| Train wall time | 3.30 s | 2.11 s | Poincaré +56.4% |
| Train tok/s | 18,616.7 | 29,177.2 | Poincaré −36.2% |
| max_bn2 | 0.52299 | 0.00000 | Poincaré interior closure holds |

This is consistent with `docs/PUBLIC_BENCHMARKS.md:42-64`. Poincaré is not
currently winning both BPC and throughput at the tiny compute-matched budget.

### BLT entropy patching

Gate R's strict check is a real measurement, but it optimizes bytes/sec, not BPC:

- Recorded: raw `4.8523 BPC` / `19,023.7 B/s`; entropy `5.6856 BPC` /
  `29,369.6 B/s` (`docs/WAVE10B_BYTE_PATCH.md:130`).
- Live audit reproduction: raw `6.8980 BPC` / `19,217.2 B/s`; entropy
  `7.5825 BPC` / `35,637.5 B/s`.

The entropy path is faster in bytes/sec and worse in held-out BPC. That is a
compute/quality trade-off, not a free win.

### D10 / D11 / D12

The board report records all three at `CONFIRMED_WEAKNESS`:

- D10: clean `0.0%`, hint `0.0%`, chance `29.1667%`, `p = 1.0`
  (`docs/DEVILS_ADVOCACY_REPORT.md:152-154`).
- D11: two seeds `[45.8333, 33.3333]%`, chance `50.0%`, per-seed
  `p = [0.729, 0.968]` (`docs/DEVILS_ADVOCACY_REPORT.md:161-163`).
- D12: `42.5%`, chance `50.0%`, `p = 0.8659`
  (`docs/DEVILS_ADVOCACY_REPORT.md:170-172`).

A fresh 20-step live run reproduced the same floor: D10 clean/hint `0/0%`, D11
`[62.5, 58.33]%`, D12 `45.0%`. The live gate now fails these as not above
chance instead of silently passing.

### NIAH 2/4

Direct live reproduction with `wubu_fast --eval-logprobs` on a 20-step tiny
checkpoint:

```text
correct=2  queries=4  accuracy=50.0%  p=0.26171875  status=CONFIRMED_WEAKNESS
```

This matches `docs/LONGCTX_1M_LIVE.md:66-75` exactly. A 4-query 50% result is
consistent with chance (`25%` baseline) and cannot support a long-context claim.

### GPU / AetherHub

- Live showcase backend: `cpu-fallback`.
- AetherHub CLI present (`0.2.8`), but all four provider pools are
  unconfigured.
- No CUDA/HIP Makefile target; no Triton kernels in tree.
- Therefore the bottleneck is not "add more readiness markdown" — it is a real
  GPU kernel build/launch and a real authenticated run with measured BPC and
  throughput.

---

## Pillar 5 — Cross-Lane Unmerged Audit: `f09f694`

Scope: read-only review of commit `f09f694`
(`feat/phase20-l23-shell-exec-confine`). No files in that lane were modified.

### CRITICAL — `trap` payload bypasses the command-position parser

The lane's shell allowlist validation is token-position based.
`f09f694:src/wubu_os_shell.c:691-693` denies `eval`, `exec`, `command`,
`builtin`, `.`, and `source`, but does not deny `trap`. The tokenizer at
`f09f694:src/wubu_os_shell.c:616-648` strips quote characters and folds a
quoted command string into one word. `shell_exec_allow_validate()` at
`:699-757` only inspects tokens where `expect_cmd` is true; the quoted second
argument to `trap` is not command-position. The general path scan at `:871-893`
treats the whole quoted payload as one relative path-like token, so
`shell_check_path()` resolves it under the sandbox cwd instead of parsing
`/tmp/...` inside the payload.

Concrete bypass:

```sh
trap 'echo pwned > /tmp/wubuos_lane23_escape' EXIT
```

The static command-position check sees `trap` (bare, allowed) and never checks
the quoted second word as code. At shell exit, `/bin/sh -c` executes the trap
and creates the file outside the sandbox. `trap` (and other deferred execution
builtins) must be denied, or quote payloads must be parsed as shell code.

### HIGH — The unattached implicit policy is not a sandbox allowlist

`f09f694:src/wubu_os_shell.c:1895-1914` calls
`shell_exec_allow_validate()` only when `session->exec_allow` is attached. With
no attached policy, the implicit policy authorizes only the interpreter inode
and the child receives the ordinary PATH at `:1383-1387`
(`/usr/local/bin:/usr/bin:/bin`). Any binary in that PATH can run.

The lane documentation calls this "legacy semantics" (`docs/WUBUOS_EXEC_ALLOW.md:147-150`),
and the merge-train section admits the CLI has no `--exec-root` /
`--exec-allow` flags (`:170-179`). That is a real gap if `wubuos` is described
as fail-closed confinement: the default `wubuos --shell-cmd` path is not
confined by the allowlist.  **Merge-train update:** `wubuos` now accepts
`--exec-root` / `--exec-allow` / `--exec-interpreter` and `--seccomp*` and
attaches them to the shell session (Gates `CW`/`CX`/`CY`), so an invoked policy
is live from the CLI. Phase 21 Lane 5 (merged in this train) closes the quoted
`trap '...' EXIT` bypass and makes unattached sessions fail closed; the legacy
implicit policy now requires explicit `--shell-unconfined`.

### HIGH — General-purpose allowlisted interpreters remain arbitrary execution

Even with a policy attached, allowing an interpreter such as `python3`, `sh`,
or another general executor permits arbitrary commands in its arguments; the
validator checks command-position path words, not the interpreter's semantics.
This is an allowlist design boundary, not a parser typo, but it means the
policy cannot honestly be described as "commands are confined" unless general
interpreters are excluded.

### What Lane 23 does handle correctly

- `$`, backticks, and backslashes are rejected (`f09f694:src/wubu_os_shell.c:678-681`).
- Newlines and non-tab control characters are rejected (`:829-835`).
- `;`, `|`, `||`, `&&`, `&`, and redirects are tokenized as compound/background
  operators and reset command expectation (`:699-702`).
- Quoted words are normalized before the general path scan.
- Interpreter launch uses an authorized `fexecve()` descriptor
  (`f09f694:src/wubu_os_shell.c:1424-1428`), eliminating the previous raw
  `/bin/sh` `execve()` path.

This is progress, but not enough to merge as "fail-closed" until the `trap`
payload and unattached/default policy gaps are closed.

---

## Top-10 "Be Better" Engineering Plan

Ordered by leverage on real BPC, throughput, long-context recall, and benchmark
accuracy, not by number of new files.

1. **Stop shipping new wrappers until D10/D11/D12 clear chance on a real
   checkpoint.** Train a genuine pretraining checkpoint and use sufficiently
   large D10/D11/D12 suites; the current `0%`/`42.5%`/`45%` results are the
   dominant quality blocker.
2. **Make long-context recall actually paged.** Replace the depth-label proxy
   with a paged execution harness that evicts pages, reloads them, and reports
   resident versus evicted recall. Keep `2/4 = 50%, p = 0.2617` as
   `CONFIRMED_WEAKNESS` until a real paged checkpoint clears chance.
3. **Wire safety modules into the core `wubuos` loop or reclassify them as
   demos.** The 23 demo-only modules are not enforcing behavior on the real
   agent path; merge-train wiring must invoke permission, egress, taint,
   provenance, and shell confinement at the actual tool/effect boundary.
4. **Close Lane 23 before merging:** deny `trap`/deferred-execution builtins,
   parse quoted payloads as code, and make the unattached policy fail closed
   rather than falling back to the full PATH. *(Resolved by Phase 21 Lane 5,
   merged in this train.)*
5. **Build a real GPU path.** Add a Makefile CUDA/HIP target that compiles
   `wubu_gpu_kernels.cu/.hip`, authenticate at least one AetherHub provider,
   and record a measured GPU step with BPC and tok/s. Current CPU fallback is
   not a GPU benchmark.
6. **Cut or optimize Poincaré overhead.** On the matched tiny arm it costs
   `+56.4%` wall time for `-36.2%` throughput while losing `0.0175 BPC`. Profile
   the hyperbolic exp/log/gyration hot path and make geometry config/ISA-aware
   before adding more manifold features.
7. **Gate BLT on quality as well as speed.** Keep the measured bytes/sec gain,
   but add a held-out BPC ceiling or report a cost-adjusted score so an
   `+0.68` to `+0.83 BPC` regression cannot be hidden behind throughput.
8. **Remove structural `REBUTTED_WITH_PROOF` verdicts.** Convert D03 and the
   other substring checks into executable negative/positive fixtures; an audit
   row should be rebutted only by a measured behavior, not a keyword.
9. **Make skip conditions visible failures.** Missing `wubu_fast`/`wubuos_fast`
   or disabled live tests must be reported as `SKIP`/failure in the gate output,
   not silently omitted from pass counts.
10. **Provide reproducible model artifacts.** Either commit a small public
    checkpoint + exact command + SHA-256 for the headline run, or remove the
    unshipped base-model numbers from the top-line README claim.

---

## Fixes landed in this lane

- `scripts/wubu_sniff_tests.py`
  - scans `tests/*.py`;
  - detects Python constant/unittest tautologies and syntax failures;
  - catches `|| :`, `|| /bin/true`, `|| exit 0`;
  - stops labeling NIAH needles as paged without a pager;
  - requires D10/D11/D12 to clear chance in the live gate.
- `scripts/wubu_wiring_audit.py`
  - strips C comments/literals before CLI/GPU consumption checks;
  - ignores declarations when checking whether a flag variable is consumed.
- `scripts/wubu_devils_advocate.py`
  - strips Python comments/literals in gate execution checks;
  - verifies verdicts, not just IDs/counts, when syncing report and docket.
- `tests/test_full_devils_advocate.py` — strict planted-fail regression suite.
- `Makefile` — `eval-full-devils-advocate` fast target.
- `README.md`, `docs/DEVILS_ADVOCACY_REPORT.md` — honest audit links and
  explicit confirmed weaknesses.

## Fast verification performed

```text
make -j4 all && make -j4 fast                         PASS (-Werror, 0 warnings)
./scripts/check_all_headers.sh                        PASS (73 headers, 67 gates)
python3 tests/test_full_devils_advocate.py -v         PASS
make eval-full-devils-advocate                        PASS
python3 scripts/wubu_wiring_audit.py                  PASS (72/72, 443 flags)
python3 scripts/wubu_sniff_tests.py --self-test       PASS (32/32)
python3 scripts/wubu_sniff_tests.py --audit-repo      PASS (0 findings)
```

Live measurements reproduced in this audit:

```text
quick showcase: Poincare 3.5295 BPC / 3.30 s, Euclidean 3.5120 BPC / 2.11 s
NIAH:           2/4 = 50.0%, one-sided p = 0.26171875, CONFIRMED_WEAKNESS
BLT (2 s):      raw 19,217.2 B/s / 6.8980 BPC; entropy 35,637.5 B/s / 7.5825 BPC
GPU:            cpu-fallback, runtime=false; AetherHub 0.2.8, all pools unconfigured
```
