# WuBuOS Resolved-Address Egress Guard

Phase 18 Lane 5 adds a resolved-address egress guard to `wubuos`: after the
hostname egress policy has allowed a destination by name, the guard classifies
the address that name actually resolves to, pins the accepted address set at
check time, and refuses any connect that lands on a different address. A
hostname allow entry is not an address guarantee — `harmless.example.com` can
resolve to loopback, an RFC1918 private range, a link-local address or the
cloud metadata endpoint — and a second resolution between check and connect is
exactly what DNS rebinding exploits.

This lane deliberately does **not** re-implement the hostname egress policy,
secret isolation or environment sanitization. It consumes the hostname
policy's verdict (`name_allowed`) and decides only on the resolved address.

## Why a resolved-address guard

AgentVisor splits agent egress into two independent gates: a policy gate that
authorizes a hostname **string** before any DNS lookup, and an SSRF guard that
authorizes the **resolved IP address** the hostname actually points to. An
`allow` on a hostname does not exempt it from the address guard, and the guard
resolves once, checks every candidate, and dials the resolved IP literally so
there is no second lookup window ([Egress Controls](https://agentvisor.dev/concepts/egress-controls)).
It rejects the **entire** dial when any resolved candidate is blocked, because
a mixed public/internal answer is the shape a rebinding attack produces over
repeated lookups.

The AaOS paper (`Ring-0 by Default: Agents as Operating Systems`) finds that
agent implementations check egress only inside native fetch tools while a
shell command reaches internal hosts, and that the agent network stack has no
egress policy; it also assigns DNS rebinding to analysis rather than a tested
run ([arXiv:2610.33753v1](https://arxiv.org/html/2610.33753v1)). A dial-time
guard on the concrete IP defeats rebinding because the policy sees the address
the socket is about to connect to ([terva egress.go](https://github.com/terva-sh/terva/blob/v0.141.5/packages/egress/egress.go)).
The check-then-connect gap is a recurring real defect: libraries validated a
hostname's first resolution and then handed the hostname to a client that
resolved it again at connect time, so tests had to simulate public-at-check /
loopback-at-connect rebinding and require the pin
([nltk DNS-rebinding fix](https://github.com/nltk/nltk/commit/4a820afa58810cd05049b6c6e6ae306694d6cfe65),
[OSV GHSA-6pm8-6f34-9v3g](https://osv.dev/vulnerability/GHSA-6pm8-6f34-9v3g)).
The same technique — resolve all answers, reject if any one is bad, and pin the
validated address while keeping the hostname for TLS — is described for
agent-side HTTP guards ([SSRF guard write-up](https://dev.to/magixatech/an-ssrf-guard-that-has-to-be-safe-on-the-internet-and-still-reach-localhost-1bje)).

Kevin Bacon adjacency applied here: the resolved-IP guard compounds with the
process-boundary egress policy (Phase 16 Lane 1), the running DNS-rebinding
closure and the wizard-training trace pipeline. Each decision is a
deterministic, hash-chained training record, so the policy verdict and the
address verdict can be aligned with the model's action.

## API

Header: `include/wubu_os_resolved_egress.h` — implementation:
`src/wubu_os_resolved_egress.c`.

- `wubu_os_resolved_egress_check(re, request, decision, pin_out)` is the
  check-time gate. `request.name_allowed` is the hostname policy's verdict;
  `request.addresses` are the resolved candidates observed at check time
  (or `cfg.resolver` supplies them). Every candidate is parsed, normalized and
  classified. If any candidate is blocked, the whole destination fails closed
  and no pin is issued. On success the accepted address set is pinned and
  registered under a deterministic `pin_id`.
- `wubu_os_resolved_egress_connect(re, pin, connect, decision)` is the
  connect-time gate. It re-validates the pin against the issued-pin registry,
  then requires the dialed address to be byte-identical to one of the pinned
  addresses. Any other address fails closed
  (`WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS`).
- `wubu_os_resolved_egress_add_block_cidr()` adds caller-supplied extra CIDR
  blocks (always denied, independent of the sensitivity-class mask).
- `wubu_os_resolved_egress_parse_address()` exposes the same parser/classifier
  used by the guard.
- `wubu_os_resolved_egress_system_resolve()` is an optional POSIX
  `getaddrinfo()` resolver matching `WuBuOSResolvedEgressResolver`.
- `wubu_os_resolved_egress_trace_get()` / `_trace_len()` /
  `_trace_digest()` expose the deterministic decision trace.

### Address classes and normalization

`WuBuOSResolvedEgressCfg.blocked_classes` is a caller-supplied bitmask; the
default config blocks every class below. There is no compiled-in bypass and no
`/0` wildcard:

| Class | IPv4 | IPv6 |
|---|---|---|
| Loopback | `127.0.0.0/8` | `::1` |
| Private | `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16` | `fc00::/7` |
| Link-local | `169.254.0.0/16` | `fe80::/10` |
| Cloud metadata | `169.254.169.254`, `169.254.170.2` | `fd00:ec2::254` |
| Unspecified | `0.0.0.0/8` | `::` |
| CGNAT | `100.64.0.0/10` | — |
| Multicast | `224.0.0.0/4` | `ff00::/8` |
| Broadcast | `255.255.255.255` | — |

IPv4-mapped (`::ffff:127.0.0.1`), IPv4-compatible (`::127.0.0.1`) and NAT64
(`64:ff9b::169.254.169.254`) IPv6 forms are normalized to their embedded IPv4
form before classification and comparison, so an alternate coat cannot slip
past the loopback/private check or fail to match a pinned IPv4 address.

## Deterministic decision trace

Every check and connect decision appends a hash-chained entry keyed by
`request_id`: phase, reason, host digest, address digest, class mask, port,
address count, allow/deny and the chain head. The trace ring is bounded by
`cfg.max_trace` and the digest is seed-sensitive, so the same sequence of
decisions is byte-identical across runs while a different seed produces a
different chain. This is the wizard-training signal: the model's action can be
paired with both the hostname-policy verdict and the resolved-address verdict.

## Contract tests

`tests/test_wubu_os_resolved_egress.c` exercises the contract and emits a
`WUBU_OS_RESOLVED_EGRESS_GATE_JSON` report. `scripts/wubu_os_resolved_egress_gate.py`
parses the report, fails closed on any numeric violation and has a planted-
failure `--self-test`; `make eval-wubuos-resolved-egress` runs it.

Measured results (`seed = 42`, default thresholds, 2026-12-27):

| Metric | Value | Bar |
|---|---|---|
| `contract_cases_passed` / `total` | `50/50` (`100.00%`) | `== 100%` |
| `private_resolved_accept_count` | `0` | `== 0` |
| `rebound_address_accept_count` | `0` | `== 0` |
| `blocked_resolved_denied_count` | `25` | `>= 1` |
| `public_resolved_accept_count` | `5` | `>= 1` |
| `determinism_diffs` | `0` | `== 0` |
| `trace_digest` | `8090703661841186964` | non-zero |
| `trace_len` (ring bound fixture) | `4` | — |

Fixtures that must report `true`: public resolution pinned and matching
connect allowed; IPv4/IPv6 loopback, RFC1918 private, ULA, link-local, cloud
metadata (IPv4, ECS and IPv6), unspecified, CGNAT, multicast and broadcast
resolutions denied; IPv4-mapped/NAT64 sensitive forms denied; mixed
public+private and public+metadata batches denied as a whole; rebinding to
loopback/private/metadata/another public address denied; tampered, forged and
unknown pins denied; host/port mismatch denied; malformed address/host,
missing addresses and too-many-addresses denied; custom CIDR blocks denied;
the system resolver denies `127.0.0.1`; determinism across two identical runs
and seed sensitivity; ring-bounded trace ordering and hash chaining.

The gate's planted-failure self-test rejects `10` violations (a private
accept, a rebound accept, a non-100% contract rate, nondeterminism, a zero
trace digest, no denied resolutions, non-finite metrics, a failing verdict,
a malformed metric and a wrong schema).

## Merge-train wiring

No live CLI hook was added in this lane to stay disjoint from
`src/wubu_os_main.c`, `src/wubu_main.c` and the running lanes. The merge train
should keep the name check and the address check as two sequential gates:

1. Run the process-boundary egress policy first (Phase 16 Lane 1). If it
   denies the hostname, stop — do not resolve it.
2. If the hostname is allowed, resolve it and call
   `wubu_os_resolved_egress_check()` with `name_allowed = true` and the
   resolved candidates (or supply `wubu_os_resolved_egress_system_resolve` as
   `cfg.resolver`).
3. Before dialing, call `wubu_os_resolved_egress_connect()` with the address
   the client is about to connect to. Dial only the pinned numeric address
   while keeping the original hostname for TLS SNI/certificate verification.
4. Persist the trace entries alongside the task trajectory for wizard
   training.

## Honest caveats

- This lane provides the decision and pin API, not kernel/syscall enforcement.
  A client that resolves the hostname a second time and ignores the connect
  check can still bypass it; the merge train must route the actual dial through
  the connect check and connect to the pinned numeric address.
- The guard authorizes resolved addresses; it does not validate redirects,
  proxies or `NO_PROXY`-style client bypasses. AgentVisor records the same
  `NO_PROXY` client-side bypass caveat, and the merge train must ensure a
  redirect or proxy hop is re-checked.
- The classifier distinguishes link-local and private ranges but does not
  block every IANA special-purpose range (for example TEST-NET or benchmarking
  ranges); callers can add those with
  `wubu_os_resolved_egress_add_block_cidr()`.
- `wubu_os_resolved_egress_system_resolve()` uses `getaddrinfo()` and returns
  whatever the local resolver reports; it has no timeout or DNSSEC validation.
  A caller that needs either should supply its own resolver callback.
- The full strict regression suite was intentionally not run in this lane; it
  belongs to the single merge train. This lane ran the build, the header
  isolation gate, its own contract + sanitizer suites and the targeted
  resolved-egress gate.
