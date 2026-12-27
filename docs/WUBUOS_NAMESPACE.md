# WuBuOS Per-Principal Namespaces

`wubuos` now gives each principal a **private namespace** for named objects:
files, sockets, and child tasks. A lookup resolves only inside the caller's
namespace. A name that resolves into another principal's namespace, an unbound
name, or a namespace switch requested by the agent itself fails closed. Every
decision is appended to an ordered, deterministic trace that can later serve
as a wizard-training signal.

## Why

*Ring-0 by Default: Agents as Operating Systems (AaOS)* maps OS mechanisms to
agent capabilities and finds namespaces among the protection mechanisms that
are **missing** (Section 4; namespaces, quotas, transactions, signing, and
tamper-proof audit are the dominant missing protections). Concurrent coding
agents on one host otherwise share one flat object space: the same file name,
socket name, or child-task name can collide or leak across principals.

This lane takes one step toward closing that gap without duplicating adjacent
work. It does **not** reimplement the rooted restricted file view, principal
identity/attestation, capability delegation, or path revalidation. The
namespace table stores opaque `target_id` handles supplied by those layers.

## Design

### Namespace ownership

- A namespace is created by the trusted host for one principal
  (`wubu_os_namespace_create`) and receives a 1-based `namespace_id`.
- One active namespace per principal. A duplicate create fails closed with
  `WUBU_OS_NS_EDUP`.
- Named objects have a kind (`FILE`, `SOCKET`, `TASK`), an exact, case-sensitive
  name, and an opaque 64-bit target id.
- Every table mutation (`create`, `bind`, `unbind`, `revoke`) requires a host
  authority handle issued with `wubu_os_namespace_authority_open` from
  `WuBuOSNamespaceCfg.host_authority`. There is **no API** that binds into
  another principal's namespace.

### Enforcement semantics

| Condition | Result | Reason |
| --- | --- | --- |
| `lookup` name bound in caller's own namespace | allow | `ok` |
| `lookup` name bound only in another principal's namespace | deny (`EUNBOUND`) | `unbound_name` |
| `lookup` name not bound anywhere | deny (`EUNBOUND`) | `unbound_name` |
| `lookup` by principal with no namespace | deny (`EUNBOUND`) | `no_namespace` |
| `lookup_at` targeting another principal's namespace | deny (`ECROSS`) | `cross_principal` |
| `lookup_at` targeting an unknown namespace | deny (`ECROSS`) | `no_namespace` |
| `switch_request` by the agent (any target, including its own) | deny (`ESWITCH`) | `agent_switch` |
| mutation without valid host authority | deny (`ENOAUTH`) | `no_authority` |
| binding past the configured object bound | deny (`EBOUND`) | `bound_full` |
| duplicate name in the same namespace | deny (`EDUP`) | `duplicate` |

A denied lookup writes `target = 0`, never a partial or cross-namespace
target. A denied switch leaves the caller's namespace unchanged.

### Trace (wizard-training signal)

Each decision records the operation, caller principal, caller namespace,
requested namespace, object kind, a deterministic digest of the name, the
resolved target, verdict, and reason. Decisions are chained with an FNV-1a
64-bit digest; identical scenario sequences reproduce an identical
`trace_digest`. `wubu_os_namespace_trace_export_jsonl` exports the retained ring
as NDJSON for replay-oriented wizard training.

### Configuration

Nothing is compiled in. `WuBuOSNamespaceCfg` carries `max_namespaces`,
`max_objects` (per namespace), `max_name_len`, `trace_capacity`,
`trace_enabled`, `trace_path`, and the opaque `host_authority` capability.
The default configuration leaves `host_authority = 0`, so every mutation fails
closed until the host supplies its own capability.

## Measured Results

Measured on this worktree (`-O2` build, plus the ASan+UBSan build via
`test_wubu_os_namespace_san`), both passing with zero acceptance leaks:

| Metric | Value |
| --- | --- |
| contract cases passed | `107 / 107` (100.0%) |
| cross_namespace_probes | 5 |
| cross_namespace_accept_count | 0 |
| unbound_name_probes | 9 |
| unbound_name_accept_count | 0 |
| agent_namespace_switch_probes | 5 |
| agent_namespace_switch_accept_count | 0 |
| bindings | 15 |
| lookup_allowed | 10 |
| trace_records | 66 |
| trace_digest (deterministic) | `10097274454782863345` |
| determinism_diffs | 0 |

Gate command:

```sh
make eval-wubuos-namespace
# or
python3 scripts/wubu_os_namespace_gate.py --binary ./test_wubu_os_namespace
```

## Source URLs

- Ring-0 by Default: Agents as Operating Systems (AaOS):
  <https://arxiv.org/html/2610.33753v1> — namespaces are among the missing
  protection mechanisms in deployed agents.
- Linux `namespaces(7)`:
  <https://man7.org/linux/man-pages/man7/namespaces.7.html> — a namespace wraps
  a global resource so changes are visible to members and invisible to others.
- NVIDIA OpenShell, "Secure Parallel AI Agent Isolation":
  <https://perspectives.nvidia.com/nvidia-openshell/isolate-parallel-ai-agents-each-other-shared-hardware> —
  per-sandbox network namespace, filesystem policy, process identity, and
  credential scoping for concurrent agents.
- "Filesystem and Process Namespace Boundaries That Prevent Coding Agents From
  Corrupting Each Other's Workspaces":
  <https://agenticcloudbuilds.com/posts/filesystem-and-process-namespace-boundaries-that-prevent-coding-agents-from-corr> —
  concrete mount/PID namespace failure modes for concurrent coding agents.

## Honest Caveats

- This is a **userspace reference-monitor table**, not a Linux or kernel
  namespace implementation. File, socket, and task identifiers are opaque
  handles supplied by other layers; no host resource is actually isolated by
  this module alone.
- The module assumes the trusted host layer controls `authority_open` and never
  hands a host authority to agent code. In-process, any code holding the engine
  pointer can call the API; enforcement is only as strong as those call-site
  conventions and a process boundary.
- Principal identifiers are caller-supplied integers; this lane deliberately
  does not mint or attest principal identity (that belongs to the principal
  lane).
- The chained digest is deterministic FNV-1a, not a cryptographic MAC; it is
  tamper-evident only when the head digest is pinned outside the agent.
- The table is not thread-safe; callers serialize access or partition engines
  per thread.
- No free-form name inspection (path traversal, embedded NULs are impossible in
  C strings) or name normalization is performed; names are exact byte strings.
  Path validation and restricted file views belong to their own lanes.
- No CLI hook is added in `src/wubu_os_main.c` in this lane (disjoint). The
  merge train can wire a `wubuos` entry point that initializes the engine,
  creates namespaces for concurrent principals, and routes lookups through
  `wubu_os_namespace_lookup`.
- This module has not yet received an independent red-team audit.
