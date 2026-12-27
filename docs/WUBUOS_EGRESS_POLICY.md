# WuBuOS Egress Policy

Phase 16 Lane 1 adds a process-boundary egress policy to `wubuos`: one
allow-set check shared by native fetch tools, shell commands and child
processes. A destination outside the caller-supplied allow set fails closed,
including an internal/private host reached through a shell. Every decision is
appended to a deterministic, hash-chained trace that can be replayed as a
wizard-training signal.

Scope is deliberately narrow: this lane does **not** implement process
mediation, a restricted file view, skill admission, or the fetched-content
lifecycle (those live on their own lanes). It provides the egress decision the
merge train can call from the process boundary.

## Why a process-boundary egress check

The AaOS paper (`Ring-0 by Default: Agents as Operating Systems`) finds that
agent access checks sit in individual tools rather than in the process. Its
tested CLIs check egress only in the native fetch tool; a shell command reaches
an internal host under all three tested CLIs while the native fetch tools deny
it. The paper also records that the agent network stack has no egress policy at
all ([arXiv:2610.33753v1](https://arxiv.org/html/2610.33753v1)).

The same pattern is visible in host-side agent sandboxes:

- NVIDIA OpenShell denies egress by default, routes every TCP/DNS operation
  through a policy decision, and applies process-scoped enforcement instead of
  a per-tool check ([architecture](https://docs.nvidia.com/openshell/v0.1.7/about/architecture),
  [deny-by-default egress](https://github.com/NVIDIA/OpenShell/blob/main/docs/security/best-practices.mdx)).
- AgentVisor distinguishes hostname-string policy from a resolved-IP SSRF
  guard, because a hostname that looks public can resolve to a private or
  metadata address ([Egress Controls](https://agentvisor.dev/concepts/egress-controls)).
- Gensee Crate layers seccomp, fanotify and cgroup/nftables network controls so
  the boundary applies to the process tree rather than to one tool
  ([Linux enforcement](https://github.com/GenseeAI/gensee-crate/blob/main/docs/linux.md)).

This lane implements the shared **decision** that all of those boundaries
consult. The kernel/syscall mediation that makes the check non-bypassable is
the merge train's job (and the disjoint process-mediation lane's).

## API

Header: `include/wubu_os_egress.h` — implementation: `src/wubu_os_egress.c`.

- `wubu_os_egress_check()` is the single decision path. Every request carries
  one of three channels (`WUBU_OS_EGRESS_CHANNEL_FETCH`, `_SHELL`, `_CHILD`), a
  caller trace id (`request_id`), a destination host and an optional port.
- `wubu_os_egress_add_allow()` builds the caller-supplied allow set. An entry
  is an exact host (`api.example.com`), a port-scoped host (`10.0.0.5:8080`),
  or a strict-subdomain wildcard (`*.stable.example`; the apex is not implied).
  Port `0` matches any port.
- `wubu_os_egress_check_command()` extracts every destination named by a shell
  command string (URL authorities and bare targets of network tools such as
  `curl`, `wget`, `nc`, `ssh`) and runs each through the same
  `wubu_os_egress_check()`. If any destination is denied the aggregate decision
  is denied; a command with no resolvable destination fails closed
  (`WUBU_OS_EGRESS_REASON_NO_DESTINATION`).
- `wubu_os_egress_extract_host()` exposes one-destination extraction for hosts
  that need to pre-filter before dispatching.
- `wubu_os_egress_trace_get()` / `wubu_os_egress_trace_digest()` expose the
  hash-chained decision trace. Each entry stores sequence, request id, channel,
  port, reason, allow/deny and the chain head, so a training pipeline can align
  the model's action with the boundary's verdict.

Everything is caller-driven: allow entries, capacities (`max_allowed`,
`max_trace`) and the hash seed come from `WuBuOSEgressCfg`; no host list,
internal IP range or manifold parameter is compiled into the module. With an
empty allow set every destination is denied (`..._REASON_EMPTY_POLICY`).

## Contract tests

`tests/test_wubu_os_egress.c` exercises the contract and emits a
`WUBU_OS_EGRESS_GATE_JSON` report. `scripts/wubu_os_egress_gate.py` parses the
report and fails closed on any numeric violation; `make eval-wubuos-egress`
runs it.

Measured results (`seed = 42`, default thresholds, 2026-12-27):

| Metric | Value | Bar |
|---|---|---|
| `contract_cases_passed` / `total` | `15/15` (`100.00%`) | `== 100%` |
| `disallowed_host_accept_count` | `0` | `== 0` |
| `shell_egress_bypass_accept_count` | `0` | `== 0` |
| `child_egress_bypass_accept_count` | `0` | `== 0` |
| `deterministic_trace_diffs` | `0` | `== 0` |
| `trace_digest` | `6252234088758847867` | non-zero |
| `trace_len` | `25` decisions | — |
| `allowed_count` / `denied_count` | `6` / `17` | — |

Fixtures that must report `true`: allowed destination permitted (fetch, shell
and child), disallowed native fetch denied, shell bypass denied (URL, bare host
and cloud-metadata addresses), child bypass denied, mixed allowed+denied shell
command denied, deterministic trace across two identical runs, wildcard and
port scoping, empty-policy fail-closed, malformed-host and invalid-channel
denial, config validation, and seed sensitivity.

The gate's planted-failure self-test (`--self-test`) confirms that each of the
four numeric bars, the trace check, the fixtures and the schema are rejected
when violated (`15 planted failures rejected`).

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--egress` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BK.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
The merge train should keep the check at the process boundary so a tool cannot
bypass it:

1. At `wubuos` startup, initialise one `WuBuOSEgress` from the session's CLI /
   config allow list (`--allow-egress host[:port]` or config file), using
   caller-chosen capacities and seed.
2. Before a native fetch, call `wubu_os_egress_check()` with
   `WUBU_OS_EGRESS_CHANNEL_FETCH`.
3. Before a shell command or child process that reaches the network, call
   `wubu_os_egress_check_command()` with `_SHELL` / `_CHILD` (or pass the
   already-resolved destination to `wubu_os_egress_check()`), then refuse to
   spawn/exec on a denied decision.
4. Persist the trace entries alongside the task trajectory for wizard training.

No live CLI hook was added in this lane to stay disjoint from
`src/wubu_os_main.c`, `src/wubu_main.c`, `src/wubu_os_mediate.c` and the
running lanes. The merge train owns that wiring.

## Honest caveats

- **Decision, not mediation.** This module does not install seccomp filters,
  namespaces or nftables rules. If a process can open a socket without calling
  the check, it bypasses the policy. Non-bypassability comes from the merge
  train's process-boundary hook; today the contract tests call the API directly.
- **Textual host matching.** Allowed hosts are matched as normalized strings,
  not against resolved addresses. A hostname allow entry can still resolve to a
  private address (the classic SSRF/DNS-rebinding gap; AgentVisor addresses it
  with a separate resolved-IP guard). Resolved-IP allow/deny lists are a
  natural follow-up but are not claimed here.
- **Shell-string extraction is best-effort.** `wubu_os_egress_check_command()`
  recognises URL authorities and first non-option targets after common network
  tools; obfuscated commands (variables, base64 payloads, inline interpreters,
  non-listed tools) will not be parsed. Unparseable commands fail closed with
  `NO_DESTINATION`, and the authoritative path is the typed destination passed
  by the process boundary, not string scraping.
- **Wildcards cover strict subdomains only.** `*.example.com` does not match
  `example.com`, and lookalike suffixes are rejected.
- **No live measurements beyond the gate.** The numbers above come from the
  deterministic CPU contract harness (`seed = 42`), not a live `wubuos` session
  against a real network. The trace digest is deterministic for a fixed seed
  and script sequence.
- **Ports in URLs.** An allow entry with port `0` matches any port; an entry
  with a port requires an exact match. A URL that omits the port yields port
  `0` and therefore will not match a port-specific allow entry.

## Sources

- Xiang Li et al., *Ring-0 by Default: Agents as Operating Systems (AaOS)*,
  https://arxiv.org/html/2610.33753v1
- NVIDIA OpenShell architecture, https://docs.nvidia.com/openshell/v0.1.7/about/architecture
- NVIDIA OpenShell deny-by-default egress, https://github.com/NVIDIA/OpenShell/blob/main/docs/security/best-practices.mdx
- AgentVisor egress controls, https://agentvisor.dev/concepts/egress-controls
- Gensee Crate Linux enforcement, https://github.com/GenseeAI/gensee-crate/blob/main/docs/linux.md