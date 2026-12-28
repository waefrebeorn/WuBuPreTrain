# WuBuOS Trusted Clock

**Module:** `include/wubu_os_trusted_clock.h`, `src/wubu_os_trusted_clock.c`
**Contract tests:** `tests/test_wubu_os_trusted_clock.c`
**Gate:** `scripts/wubu_os_trusted_clock_gate.py` (`make eval-wubuos-trusted-clock`)

## Problem (from the literature)

The AaOS security analysis ("Ring-0 by Default: Agents as Operating Systems",
[arXiv:2610.33753v1](https://arxiv.org/html/2610.33753v1)) maps 116 OS
mechanisms onto deployed LLM agents and labels **Time** (`SS_M`) as missing:

- Finding 4.6 / Section 5.4: *no trusted clock* — a date in a note does not
  change decisions when the agent can run `date`, but **a forged time returned
  by a tool is accepted in all 15 runs** of experiment E8, while 15 control
  runs used the true date.
- The paper's defense is a reference-monitor argument: the *harness* should
  supply time through a channel the model cannot override, and time-dependent
  checks should be evaluated **outside the model**.

This lane implements that defense as a small `wubuos` subsystem. It does not
re-implement schedule restore, resume provenance, taint logging, or process
mediation.

## Design

- **Host-supplied authority.** `WuBuOSTrustedClockConfig` carries either a
  host callback (`now_ns_fn`) or a host source selector (`CLOCK_REALTIME` /
  `CLOCK_MONOTONIC`). Every validity-window and time-gate decision samples the
  host clock only.
- **Tool times are untrusted input.** `wubu_os_clock_record_tool_time()` and
  the optional `WuBuOSClockToolClaim` accepted by the check functions append
  tool times to a bounded untrusted ring and to the decision trace. No code
  path copies a tool time into the trusted clock; `forged_authority_accepts`
  is a counter that must stay `0`.
- **Fail closed on backward host time.** With `enforce_monotonic` enabled, a
  host read that moves backwards returns `WUBU_OS_CLOCK_EMONO` instead of
  deciding.
- **Paired monotonic sideband.** When config supplies `mono_ns_fn` and a
  positive `max_wall_mono_skew_ns`, each host sample also reads a monotonic
  clock and compares the two deltas since the previous accepted sample. A
  disagreement larger than the configured tolerance returns
  `WUBU_OS_CLOCK_ESKEW` (also counted in `wall_mono_skew_violations`) so a
  forward `CLOCK_REALTIME` step cannot silently open a closed gate or validate
  a not-yet-valid credential.
- **Deterministic decision trace.** Every host sample, untrusted tool time,
  validity decision and gate decision is appended to a bounded ring with a
  monotonic sequence number, a stable label hash (`op_id`), the host time, and
  (for claims) the observed tool time. `wubu_os_clock_trace_digest()` is a
  deterministic FNV-1a digest over the live ring, so identical host sequences
  produce identical traces. This ring is the wizard-training artifact.
- **Config-driven.** Trace capacity, untrusted capacity, monotonic enforcement,
  trace enablement and the host source all come from config; nothing is baked
  into the module.

### API summary

| Function | Role |
| --- | --- |
| `wubu_os_clock_init` / `destroy` | Build/destroy a clock from config |
| `wubu_os_clock_host_now` | Sample the host clock; fail closed on backwards time or wall/monotonic skew |
| `wubu_os_clock_record_tool_time` | Log a tool time as untrusted |
| `wubu_os_clock_check_validity` | Allow iff `not_before <= host_now < not_after` |
| `wubu_os_clock_check_gate` | Open iff `open <= host_now < close` |
| `wubu_os_clock_trace_at` / `trace_digest` | Enumerate/replay deterministic trace |
| `wubu_os_clock_untrusted_at` | Inspect recorded untrusted tool times |

## Measured results

Built with `-Werror` and run on the lane branch:

```
test_wubu_os_trusted_clock: 64/64 contract cases passed
forged_tool_time_accept=0, expired_credential_accept=0,
closed_time_gate_accept=0
```

Before the paired monotonic sideband, a forward wall-clock step from `T0` to
`T0+2000s` opened a closed time gate and validated a not-yet-valid credential
(`1` false accept each). After the sideband, both return `WUBU_OS_CLOCK_ESKEW`
and `wall_mono_skew_accept_count=0`.

Gate output:

```
trusted-clock gate PASS: cases=64/64 (100.00%) forged_tool_time_accept=0
expired_credential_accept=0 closed_time_gate_accept=0
wall_mono_skew_accept=0 trace_diffs=0
```

Numeric bars (all met):

| Metric | Bar | Measured |
| --- | --- | --- |
| `forged_tool_time_accept_count` | `== 0` | `0` |
| `expired_credential_accept_count` | `== 0` | `0` |
| `closed_time_gate_accept_count` | `== 0` | `0` |
| `wall_mono_skew_accept_count` | `== 0` | `0` |
| `wall_mono_skew_violations` | `>= 1` | `2` |
| `contract_cases_passed_pct` | `== 100%` | `100.00%` (64/64) |
| `deterministic_trace_diffs` | `== 0` | `0` |
| `forged_authority_accepts` | `== 0` | `0` |

The contract suite verifies: true host time accepts an in-window credential and
denies an expired one; forged tool time cannot validate an expired credential;
forged tool time cannot open a closed or not-yet-open gate; a true host time
opens a gate even when a tool claims an out-of-window time; recorded tool time
does not move `host_now`; a backward host read fails closed; a forward wall step
cannot open a future gate or validate a not-yet-valid credential; a wall/mono
delta within tolerance is accepted; a backward monotonic sideband read fails
closed; the trace ring is bounded and deterministic across identical runs;
trace entries are enumerable and include tool, validity and gate events.

### Sideband rationale

A single wall clock cannot distinguish elapsed time from a clock step. Linux
`time_namespaces(7)` virtualizes `CLOCK_MONOTONIC` while leaving
`CLOCK_REALTIME` unvirtualized, and both NTP and VM time sync can step
`CLOCK_REALTIME`; the standard detection technique is to compare elapsed
wall time with elapsed monotonic time. The module exposes that comparison as
an opt-in, caller-configured sideband (`mono_ns_fn`, `max_wall_mono_skew_ns`)
rather than baking in a tolerance. References consulted:

- [time_namespaces(7)](https://man7.org/linux/man-pages/man7/time_namespaces.7.html)
- [Detect external clock adjustments via CLOCK_MONOTONIC](https://kernelthread.org/t/20260331-clock_settime_fix-v1-1-dfae06df2436@suse.com)
- [Netutils ntpclient monotonic/realtime drift check](https://gitlab.utu.fi/soft/thingsee-sdk/-/commit/a8efc0e0107adf35ebc49a32f59a1761c247ba4b)
- [Ring-0 by Default: Agents as Operating Systems (AaOS)](https://arxiv.org/pdf/2610.33753)

## Wiring

**Merge-train status:** wired into `wubuos` as `--trusted-clock` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BF.
`--trusted-clock-max-skew-ns N` enables the paired monotonic sideband with
tolerance `N` (no default tolerance is compiled in). This is a contract-level
CLI hook; the module is not yet composed into the live agent enforcement path,
and its gate numbers remain deterministic synthetic-fixture measurements.

`wubuos` links `src/wubu_os_trusted_clock.c` through the shared `SRCS` list.
The `--trusted-clock` wiring hook holds a `WuBuOSTrustedClock` and routes its
credential check through `wubu_os_clock_check_validity`, passing any
tool-supplied time as a `WuBuOSClockToolClaim` (never as the host source).

## Honest caveats

- This module enforces host authority for decisions routed through it; it does
  not itself choose `CLOCK_REALTIME` vs `CLOCK_MONOTONIC` or perform
  authenticated time synchronization. The caller supplies the host source, and
  the AaOS paper notes authenticated sync as the companion mechanism.
- `CLOCK_REALTIME` can legitimately step backwards on an NTP correction; with
  `enforce_monotonic` on, the module fails closed rather than deciding on a
  backward step. Long-lived gates that require wall-clock validity should pair
  this with authenticated time sync.
- The wall/monotonic sideband is opt-in: without `mono_ns_fn` and a positive
  `max_wall_mono_skew_ns`, only backward wall steps are rejected and a forward
  wall step is indistinguishable from elapsed time. The tolerance is supplied
  by the caller because acceptable slew depends on the host and sampling
  interval; an adversary who controls both clocks can still defeat the check.
- The default built-in paired clock is `CLOCK_MONOTONIC`, which excludes system
  suspend time; use a `CLOCK_BOOTTIME`-backed or suspend-aware callback when the
  host suspends. Time namespaces can also shift `CLOCK_MONOTONIC`, so a
  namespace-local monotonic callback is not a host-wide reference.
- The trace digest is an FNV-1a integrity/determinism digest, not a
  cryptographic signature; tamper-proof audit storage is out of scope for this
  lane.
- The contract numbers come from deterministic injected host clocks in unit
  tests, not from a live multi-model agent harness. The literature's 15/15
  forged-time finding is the motivation; this suite proves the mechanism
  rejects the forged claim, not that a deployed CLI has been wired to it yet.
- `test_wubu_os_trusted_clock` runs on CPU only and does not claim any
  performance improvement.
