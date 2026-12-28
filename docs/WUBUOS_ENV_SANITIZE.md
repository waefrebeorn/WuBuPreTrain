# WuBuOS Child Environment Sanitization

`include/wubu_os_env_sanitize.h` + `src/wubu_os_env_sanitize.c` rebuild the
environment a child process inherits from a caller-supplied allowlist. Every
inherited variable that is a credential-like secret, a loader-control variable,
a shell/interpreter execution-influence variable, or simply not on the
allowlist is dropped before `execve`. A build or launch that would retain a
forbidden or non-allowlisted variable fails closed: the child environment is
left empty and an error is returned. Each decision is recorded in a
deterministic, chained trace (names only, never values) that can later be
paired with tool outcomes as a wizard-training signal.

This subsystem owns only environment reconstruction for child launches. It
does not reimplement secret isolation of tool results, process mediation,
egress policy, filesystem confinement, or resource quotas (those remain in
their own lanes).

## Deliverables and wiring

| Deliverable | Where |
| --- | --- |
| Allowlist rebuild + secret/loader drop + fail-closed verification | `include/wubu_os_env_sanitize.h`, `src/wubu_os_env_sanitize.c` |
| Deterministic decision trace + optional NDJSON journal | `WuBuOSEnvDecision`, `WuBuOSEnvSanitizeEngine`, `journal_path` |
| Contract / adversarial suite | `tests/test_wubu_os_env_sanitize.c` |
| Machine gate (numeric bars) | `scripts/wubu_os_env_sanitize_gate.py`, `make eval-wubuos-env-sanitize` |
| Build wiring | `Makefile` (`SRCS`, `TEST_SUITES`, `eval-wubuos-env-sanitize`) |
| Header isolation manifest | `scripts/check_all_headers.sh` (`wubu_os_env_sanitize.h`) |

No live `wubuos` CLI flag was added in this lane (the running lanes own
`src/wubu_os_main.c`). The merge train should wire it as follows:

1. Parse a repeatable `--env-allow NAME[=VALUE]` (plus optional
   `--env-allow-required`, `--env-journal PATH`, `--env-strict`) into a
   `WuBuOSEnvAllowlist`.
2. Call `wubu_os_env_sanitize_init()` once per launch policy.
3. In the child path, call `wubu_os_env_sanitize_execve()` instead of
   `execve(path, argv, environ)`, or call
   `wubu_os_env_sanitize_build()` + `wubu_os_env_sanitize_verify()` and pass
   `child.envp` to `execve`. Never pass the parent `environ` directly.
4. Emit the trace/journal next to the existing `wubuos` audit records and
   pair decisions with the child's outcome for wizard training.

## Research basis

Researched online with Keenable before designing this lane.

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1> — maps OS mechanisms (processes,
  scheduling, interrupts, isolation, audit) onto LLM agents. It finds most
  protections are missing or degraded: the agent's shell/process spawn runs
  with the host user's full authority, checks live in individual tools rather
  than in the process, and audit records are written by the audited program.
  This lane supplies the missing process-launch protection for one boundary:
  what a child inherits in its environment.
- **Linux `ld-linux.so(8)` / dynamic linker manual** —
  <https://man7.org/linux/man-pages/man8/ld-linux.so.8.html> — documents that
  `LD_PRELOAD` loads user-specified shared objects before all others and that
  loader variables such as `LD_LIBRARY_PATH`, `LD_AUDIT` and `LD_PRELOAD` are
  honored unless the binary runs in secure-execution mode. A child launched
  from an agent normally is *not* in secure-execution mode, so the harness must
  remove them itself.
- **CWE-426: Untrusted Search Path** —
  <https://cwe.mitre.org/data/definitions/426.html> — names `PATH`,
  `LD_PRELOAD` and language search paths (for example `PERL5LIB`) as common
  untrusted-search-path vectors that can yield arbitrary code execution.
- **CWE-427: Uncontrolled Search Path Element** —
  <https://cwe.mitre.org/data/definitions/427.html> — covers attacker-controlled
  elements inside a search path; the agent analogue is an attacker-influenced
  `LD_LIBRARY_PATH` or `PATH` inherited by a child.
- **Assay sandbox security guide** —
  <https://docs.getassay.dev/guides/sandbox-security> — environment scrubbing
  for MCP servers/agents: removes secret patterns first, then execution-
  influence variables (`LD_PRELOAD`, `PYTHONPATH`, `NODE_OPTIONS`), and has a
  strict "only allow safe base vars" mode.
- **Assay `sandbox` CLI reference** —
  <http://docs.getassay.dev/reference/cli/sandbox> — lists `*_TOKEN`, `*_SECRET`,
  `*_KEY`, `*_PASSWORD`, `*_CREDENTIAL*`, cloud-provider prefixes,
  `SSH_*`, `GPG_*`, `VAULT_*`, `KUBECONFIG`, `DATABASE_URL`,
  `LD_PRELOAD`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `NODE_OPTIONS` as scrubbed.
- **nono environment sanitization boundary** —
  <https://raw.githubusercontent.com/nolabs-ai/nono/v0.82.0/crates/nono-cli/src/exec_strategy/env_sanitization.rs>
  — treats all `LD_*` / `DYLD_*` as loader-injection prefixes, plus shell
  (`BASH_ENV`, `ENV`, `PROMPT_COMMAND`, `IFS`, `BASH_FUNC_*`), Python, Node,
  Perl, Ruby, JVM, .NET and Go injection variables, and refuses loader vars
  from re-admission.
- **`prk run` environment documentation** —
  <https://docs.getprick.dev/reference/cli/run> — refuses loader and interpreter
  control variables by default, using `LD_*` / `DYLD_*` prefixes rather than a
  fixed list because loaders keep adding names.

Techniques kept (compound into wizard training and WuBuOS):

- **Allowlist-only rebuild**: every child variable must be named by the caller;
  the parent environment is never forwarded wholesale.
- **Prefix rules for loaders**: all `LD_*`, `DYLD_*` and `_RLD_*` names are
  forbidden, so future loader variables are covered without a version bump.
- **Execution-influence and credential classification**: shell/interpreter
  injection variables and credential-like names cannot be re-admitted even if
  accidentally added to the allowlist.
- **Fail-closed verify step**: the built environment is re-checked before exec;
  a forbidden or non-allowlisted residue returns an error and frees the output.
- **Value-free deterministic trace**: decisions are sorted by variable name and
  chained with FNV-1a; values never enter the trace or NDJSON journal.

Techniques deliberately not imported:

- Kernel sandboxing (Landlock, namespaces, cgroups) — owned by sibling lanes.
- Secret redaction of tool outputs — separate boundary.
- Network egress policy and resource quotas — separate lanes.
- Case-insensitive global name matching for loaders: POSIX loader names are
  case-sensitive; the module matches loader prefixes exactly and secret names
  case-insensitively.

## Design

### Configuration (`WuBuOSEnvSanitizeCfg`)

All limits and modes are caller-supplied; defaults exist only in
`wubu_os_env_sanitize_default_cfg` and are overridable:

- `max_inherited_entries`, `max_env_entries`, `max_env_bytes`,
  `max_value_bytes`, `max_allow_entries`, `trace_capacity`;
- `case_insensitive_allowlist` (optional, for platforms/configs that expect it);
- `journal_enabled`, `sync_on_write`, `journal_path`.

### Allowlist (`WuBuOSEnvAllowlist`)

Each `WuBuOSEnvAllowEntry` has an exact `name`, an optional `value` override,
and a `required` flag. Validation rejects:

| Condition | Code |
| --- | --- |
| empty name, `=` in name, `*`/`?` wildcard | `WUBU_OS_ENV_EINVAL` |
| name/override longer than bounds | `WUBU_OS_ENV_EBOUND` |
| duplicate entry | `WUBU_OS_ENV_EDUPLICATE` |
| loader / shell / secret name (even if allowlisted) | `WUBU_OS_ENV_EFORBIDDEN` |

### Forbidden classification

`wubu_os_env_name_is_loader` covers:

- prefixes `LD_*`, `DYLD_*`, `_RLD_*`, `BASH_FUNC_*`;
- loader/shell/interpreter names including `GLIBC_TUNABLES`, `GCONV_PATH`,
  `MALLOC_TRACE`, `LOCPATH`, `NLSPATH`, `LOCALDOMAIN`, `HOSTALIASES`,
  `RES_OPTIONS`, `NIS_PATH`, `BASH_ENV`, `ENV`, `CDPATH`, `GLOBIGNORE`,
  `PROMPT_COMMAND`, `IFS`, `SHELLOPTS`, `BASHOPTS`, `PYTHONPATH`,
  `PYTHONSTARTUP`, `PYTHONHOME`, `NODE_OPTIONS`, `NODE_PATH`,
  `NODE_REPL_EXTERNAL_MODULE`, `PERL5OPT`, `PERL5LIB`, `PERLLIB`, `RUBYOPT`,
  `RUBYLIB`, `GEM_HOME`, `GEM_PATH`, `JAVA_TOOL_OPTIONS`, `_JAVA_OPTIONS`,
  `CLASSPATH`, `DOTNET_STARTUP_HOOKS`, `GOFLAGS`, `GIT_SSH_COMMAND`,
  `GIT_EXTERNAL_DIFF`.

`wubu_os_env_name_is_secret` (ASCII case-insensitive) covers provider prefixes
(`AWS_`, `OPENAI_`, `ANTHROPIC_`, `GITHUB_`, `GITLAB_`, `SSH_`, `GPG_`,
`VAULT_`, `OP_CONNECT_`, `OP_SERVICE_`, `OP_SESSION_`), credential suffixes
(`*_TOKEN`, `*_SECRET`, `*_KEY`, `*_PASSWORD`, `*_API_KEY`, `*_CREDENTIAL*`,
`*_DATABASE_URL`, `*_CONNECTION_STRING`, `*_DSN`, ...), exact names
(`DATABASE_URL`, `KUBECONFIG`, `SSH_AUTH_SOCK`, `NETRC`), and sensitive
substrings (`SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL`, `API_KEY`, `APIKEY`).

### Build algorithm

1. Snapshot the inherited environment (bounded by `max_inherited_entries`).
2. Sort inherited entries by `(name, value)`, making the result independent of
   process environment order; deduplicate identical names deterministically and
   record dropped duplicates.
3. Walk the sorted names, classifying each drop (`drop_loader`, `drop_secret`,
   `drop_not_allowlisted`, `drop_invalid`, `drop_duplicate`) or emission
   (`copied`, `overridden`).
4. Emit allowlist entries with overrides even when absent from the parent; a
   missing `required` entry records `absent_required` and fails with
   `WUBU_OS_ENV_EMISSING`.
5. Enforce `max_env_entries`, `max_env_bytes` and `max_value_bytes`; exceedance
   returns `WUBU_OS_ENV_EBOUND` and frees the partial environment.
6. Run `wubu_os_env_sanitize_verify()` on the result; any forbidden or
   non-allowlisted residue returns an error and frees the output.

### Trace and journal

`WuBuOSEnvDecision` stores `seq`, `name`, `decision`, `allowed`, `value_bytes`
and `value_digest` (FNV-1a). Dropped entries always store zero bytes/digest, so
secrets cannot leak into the trace. The chain digest is FNV-1a over the
sequence. Optional NDJSON lines have the form:

```
{"seq":0,"name":"LD_PRELOAD","decision":"drop_loader","allowed":false,"bytes":0,"value_digest":"0000000000000000","chain":"..."}
```

Names are JSON-sanitized; values are never written.

### Launch helpers

- `wubu_os_env_sanitize_verify(engine, child)` re-validates a built child env
  (allowlist membership, forbidden names, duplicates, bounds, required entries).
- `wubu_os_env_sanitize_execve(engine, path, argv)` builds from the live
  `environ`, verifies, and calls `execve`; it never returns on success and
  returns `WUBU_OS_ENV_EEXEC` with `errno` preserved if `execve` fails.

## Measured results

Measured on this worktree with the mandatory fast gates (no full strict
regression, per the lane brief):

| Gate / command | Result |
| --- | --- |
| `make -j4 all && make -j4 fast` | PASS, 0 warnings under `-Werror` |
| `./scripts/check_all_headers.sh --json` | PASS, 56/56 headers |
| `make -j4 test_wubu_os_env_sanitize` + `./test_wubu_os_env_sanitize` | 60/60 contract cases (100%) |
| `make -j4 test_wubu_os_env_sanitize_san` under ASan+UBSan+LSan | 60/60, 0 leaks, 0 UB |
| `make eval-wubuos-env-sanitize` | PASS |
| `python3 scripts/wubu_os_env_sanitize_gate.py --self-test` | 18 planted failures rejected |

Gate metrics (`obj/gate/wubuos_env_sanitize_gate.json`):

| Metric | Value | Bar |
| --- | ---: | ---: |
| `inherited_secret_accept_count` | **0** | 0 |
| `loader_variable_accept_count` | **0** | 0 |
| `non_allowlisted_accept_count` | **0** | 0 |
| `fail_closed_accepted` | **0** | 0 |
| `contract_cases_passed` | **60 / 60 (100%)** | 100% |
| `inherited_secret_attempts` | 26 | ≥ 8 |
| `loader_variable_attempts` | 41 | ≥ 8 |
| `non_allowlisted_attempts` | 13 | ≥ 4 |
| `fail_closed_attempts` | 5 | ≥ 4 |
| `determinism_diffs` | 0 | 0 |
| `trace_records` / `journal_records` | 20 / 20 | trace ≥ 1 |
| `trace_digest` | `1916936367252706899` | non-zero |

The unconditional real-`exec` fixture launches `/usr/bin/env` with a built
environment and confirms the allowlisted sentinel is present while `LD_PRELOAD`,
secret tokens and non-allowlisted variables are absent. A second fixture runs
`wubu_os_env_sanitize_execve()` from the live `environ` and confirms the same.

## Honest caveats

- **Library boundary, not a kernel sandbox.** The module sanitizes only the
  `envp` passed to children it launches. A child that is spawned by another
  path (for example a tool that inherits the parent's environment without going
  through this API) is out of scope; sibling lanes own process mediation and
  sandboxing.
- **No filesystem/network/quota isolation.** This lane adds no namespace,
  Landlock, egress policy or resource limit; those are separate lanes.
- **Name-pattern heuristics.** Secret detection is name-based (prefix/suffix/
  substring), not value-based. A credential stored under an innocuous name can
  only be blocked by omitting it from the allowlist; conversely, a benign
  variable whose name contains `SECRET`/`PASSWORD` is blocked unless the
  classification is changed.
- **Loader prefix case sensitivity.** POSIX loader variables are matched
  case-sensitively (`LD_`/`DYLD_`/`_RLD_`); a lowercase `ld_preload` is not a
  loader variable and would only pass if explicitly allowlisted.
- **Caller-supplied allowlist is trusted.** The module rejects forbidden names
  in the allowlist and re-verifies the built environment, but it cannot infer
  which *non-forbidden* variables are safe for a specific tool. The caller must
  keep the allowlist minimal.
- **Trace contains names, not values.** Decision names can reveal which
  credential names existed in the parent environment; store the trace with the
  same care as other audit logs.
- **`execve` wrapper resets only on success; on failure `errno` is preserved**
  and the wrapper returns `WUBU_OS_ENV_EEXEC`. Callers must inspect the return
  code and not fall back to an unsanitized exec.
- **No independent red-team audit yet.** The suite covers adversarial cases but
  the module has not received a separate external audit.
