# GPU Resilience Plan — live-synced dual-node WuBu training

Status: implemented as `tools/gpu_resilience/` with deterministic fault-injection
tests in `tests/test_gpu_resilience.py` (37 tests, all passing), and wired into
`tools/gpu_cluster` (supervisor + `tick`, `node_runtime.py`) with a 13-test
chaos suite in `tests/test_gpu_cluster_tick_chaos.py` (Gate `DC`). No live GPU
run has been performed: all timing behavior is exercised with `FakeClock` and
fake provider APIs only; the dry-run `tick` path was verified against the
installed CLIs without allocating any session.

Target topology: two free GPU nodes — Kaggle (`kaggle_dual_t4`) and Colab
(`colab_t4`) — with this CPU host as fallback. Every knob lives in
`ResilienceConfig` (`tools/gpu_resilience/config.py`) and can be overridden via
JSON (`load_config`) or `WUBU_RESILIENCE_*` environment variables.

Research basis (gathered via Keenable):
- Young/Daly optimal checkpoint interval, including Daly's second-order
  correction: <https://netlib.org/lapack/lawnspdf/lawn289.pdf> and
  <https://xportl.io/guides/checkpoint-interval>.
- Fencing tokens: a monotonic generation must be enforced by the resource
  (`request.token < highest_seen` → reject): <https://systemdesignacademy.com/blog/distributed-locks-leader-election>,
  <https://primitives.pub/distributed-systems/monographs/fencing-tokens>.
- Hugging Face Hub commit API, which the durable state backend uses with the
  token read from `HF_TOKEN`:
  <https://huggingface.co/docs/huggingface_hub/v0.8.1/package_reference/hf_api>,
  <https://huggingface.co/docs/huggingface_hub/v0.13.2/en/guides/upload>.

## Public interfaces (for the wiring lane)

All names are re-exported from `tools.gpu_resilience`:

| Interface | Purpose |
|---|---|
| `ResilienceConfig`, `load_config` | Node, provider, quorum, lease, cadence, handoff, backoff, breaker, store policy |
| `FakeClock`, `SystemClock`, `Clock` | Injectable time |
| `AsyncQuorum`, `NodeReport`, `RoundCommit` | Live-node quorum and conservative progress consensus |
| `LeaseManager`, `Lease`, `LeaseDenied`, `LeaseError` | Fenced leadership leases with monotonic epochs; `fenced_write`/`read_fenced` stamp every record with the writer epoch |
| `CheckpointManager`, `CheckpointManifest` | Two-phase atomic checkpoints, SHA-256, N good generations |
| `CheckpointCadence`, `CadencePolicy` | Young/Daly interval from measured cost and failure interval |
| `HandoffController`, `HandoffDecision` | Planned pre-deadline save and release |
| `QuotaLedger`, `StaggeredScheduler` | Per-provider quota ledger and staggered launch windows |
| `RelaunchManager`, `BackoffPolicy`, `CircuitBreaker`, `LaunchDecision` | Backoff+jitter, breaker, CPU fallback, handback |
| `ShardAssigner`, `AssignmentPlan` | Dead-node shard and data-offset reassignment |
| `StateStore`, `LocalDirStore`, `HuggingFaceRepoStore`, `MemoryStore` | Durable coordinator state with CAS |
| `ResilienceCoordinator` | Small facade wiring everything; `acquire_leadership`, `commit_round`, `maybe_checkpoint`, `plan_handoff`, `plan_relaunch`, `plan_handback`, `reassign_dead_node` |

## Failure modes, detection, response, and maximum lost work

| # | Failure mode | Detection | Response | Max lost work |
|---|---|---|---|---|
| 1 | A node dies or stops reporting (Kaggle/Colab session ended) | Missing heartbeat for `node_ttl_sec` (default 90 s); a round simply has no report from it | Asynchronous quorum commits with the live reporters (configurable `quorum_fraction`, default 0.5 of live nodes) and marks the round degraded; dead node excluded, never awaited. Progress uses `min(step, token_offset)` over contributors. | No additional loss beyond the last committed round; the round commits immediately |
| 2 | Zombie/wedged node writes after a newer coordinator took over | Its lease epoch is below the durable `highest_epoch` (or expired) → `fenced_write`/`persist` returns/raises `StaleEpochError` | Every state mutation goes through `LeaseManager.fenced_write`; acquiring leadership always bumps the epoch, and each written record is stamped with the writer's epoch so a stale writer's CAS is rejected even if it raced a takeover between the lease check and the target write. The store remembers `highest_epoch` monotonically. | Zero overwritten newer state (split brain prevented); zombie work is discarded only |
| 3 | Single node crashes mid-training | Checkpoint periodically and on handoff | Checkpoint interval recomputed at runtime from measured checkpoint cost `C` and observed failure interval `M`: `T = sqrt(2CM)·(1 + sqrt(C/2M)/3 + (C/2M)/9) − C`, clamped to `[checkpoint_min_interval_sec, checkpoint_max_interval_sec]`. | Up to one checkpoint interval of steps (`T / step_time_sec`); bounded by `checkpoint_max_interval_sec` in config |
| 4 | Crash during checkpoint write | Phase-1 staging directories are ignored until published; checksums verified before `CURRENT.json` flips | Two-phase commit: stage+fsync+manifest, then atomic rename → verify → atomic `CURRENT.json`. On corruption `latest_manifest()` falls back to the previous good generation and repairs `CURRENT.json`. | Last committed good generation survives; only the in-progress checkpoint is lost. Any uncommitted work since the previous good checkpoint (≤ one cadence interval) |
| 5 | Session hits its wall-clock deadline (Kaggle 9 h / Colab 12 h) | `HandoffController.decide()` compares remaining time with `checkpoint_cost + handoff_safety_margin_sec` | `save_and_continue` at `deadline − cost − margin`, then `save_and_release` and release the session early; if too late to finish a checkpoint, `release_only` (previous atomic generation stays valid) | Zero if the handoff window is honored; ≤ one checkpoint cost of session time if the deadline is missed |
| 6 | Both providers near quota exhaustion simultaneously | `QuotaLedger.remaining()` per provider; rolling window anchored at first launch | `ResilienceCoordinator.plan_relaunch` consults the ledger and the `StaggeredScheduler` before choosing a launch target: exhausted providers are skipped, providers still inside their stagger window yield a `stagger_wait` decision with the remaining delay, and only open-slot providers are launched. `StaggeredScheduler` offsets provider launch windows by `stagger_sec` (config example: Colab 6 h after Kaggle). At exhaustion the ledger refuses new sessions (`QuotaExceeded`) and reports `next_allowed_at`. Single `account_id` per provider; switching accounts raises `MultiAccountError` — **no quota evasion, no multi-account**. | No lost work while a live lease/valid checkpoint exists; scheduling waits until the window resets |
| 7 | A provider refuses sessions / fails repeatedly | Per-provider `CircuitBreaker` after `breaker_failure_threshold` consecutive failures; open for `breaker_open_sec`, then half-open probe | Relaunch with exponential backoff capped at `backoff_max_sec` (jitter is clamped to the same cap); the breaker opens, half-open admits exactly one reserved probe, and the other GPU is tried. If both are unavailable, `plan_relaunch` selects CPU (`cpu_fallback`). When a GPU recovers, `plan_handback` requests a checkpoint-then-handback; `confirm_handback` clears fallback. | Lost steps ≤ one checkpoint cadence on the failed node; CPU fallback resumes from the latest committed generation/token offset |
| 8 | Coordinator host sleeps for days or a different coordinator takes over | New process finds state in the external store; `restored=True`; lease expired → re-acquire | Durable state (`coordinator.json`, leases, quota, assignments, cadence, breakers) lives in `LocalDirStore` (directory from `WUBU_RESILIENCE_STATE_DIR` → `state_dir`) or `HuggingFaceRepoStore` (token from `HF_TOKEN`; fails closed without a token and requires a head revision for `parent_commit` CAS). A restarted coordinator loads the same generation/step/offsets and bumps the epoch on acquire. | Zero committed state lost; only work since the last checkpoint (bounded by cadence) |
| 9 | A node dies owning shards / data offsets | Dead node in the quorum view or lease loss | `ShardAssigner.reassign()` deterministically moves the dead node's shards to the least-loaded live nodes and resets each reassigned shard's data offset to the last committed token offset; the plan is validated to cover every shard exactly once. | ≤ one cadence interval on the dead node's shards; reassigned nodes resume exactly at the committed offset (no gaps, no duplicates) |

## Wired into the live path: cluster supervisor + idempotent `tick`

`tools/gpu_cluster/supervisor.py` connects the sync cluster to the real remote
executor in `tools/gpu_full_send` (`KaggleBackend` / `ColabBackend` from
`us_gpu_executor.py`) and drives every resilience decision through
`ResilienceCoordinator` (`tools/gpu_resilience`).

- **Desired state is exactly two free GPU nodes** — `kaggle_dual_t4` and
  `colab_t4` — running concurrently on separate shards (`shard-0`, `shard-1`)
  with one account per provider, a hard `$0.00` cap, and the local CPU trainer
  as fallback. Every other provider is rejected at admission
  (`ProviderPolicyError`).
- **One idempotent command**:
  `python3 tools/gpu_cluster/coordinator.py tick --state-dir DIR [--live]`.
  It takes an exclusive `flock`, acquires the fenced coordinator lease, reads
  the durable node records, probes the provider sessions, and returns in well
  under a second in dry-run. A live matching session is never relaunched;
  tick invocations cannot start duplicate sessions because the lease epoch,
  the `flock`, the per-provider reservation record and the unique attempt
  token all guard the launch. Dry-run is the default (matching
  `orchestrator.py launch`); `--live` is required to allocate/stop sessions so
  a stray CLI invocation cannot burn free GPU quota.
- **Resume knobs**: `--seed-ckpt PATH` seeds an empty store and is adopted
  later only when its `wubu_fast` val BPC beats the cluster latest on the
  same validation bytes/token count and its geometry matches a known preset
  and the latest checkpoint; `--export-ckpt PATH` atomically
  temp+fsync+rename exports the latest accepted checkpoint; `--session-minutes
  N` bounds each session by wall time (`--max-seconds` never exceeds the
  session window and the step count is sized from the measured step rate, so
  the trainer saves before the deadline). The LR horizon is persisted in
  `cluster/training.json` and passed as `--lr-horizon` on every resume so the
  schedule never re-warms; `--scale` is derived from the full checkpoint
  geometry and unreadable, partial, or unknown geometry fails closed instead
  of launching. Remote bootstrap forces `--gpu-backend "$BACKEND"` and fails
  closed unless `[WuBu GPU TRAIN] backend=... on_device=yes` is logged;
  provider CLIs get `/workspace/.venvs/wubu-gpu/bin` (or
  `$WUBU_GPU_VENV/bin`) on `PATH`, and Kaggle dataset metadata now includes
  the required `licenses` entry.
- **Stop file**: `STOP` under the state dir (or `--stop-file`) blocks every
  launch and asks live sessions to stop. Colab receives a `STOP` marker at the
  same path handed to the bootstrap as `WUBU_STOP_FILE`; Kaggle has no shared
  filesystem, so `request_stop` deletes the live kernel (the real stop channel)
  and reports `stop_requested` only when the delete succeeds.
- **Remote autonomy**: every launch gets `WUBU_CLUSTER_TRANSPORT`,
  `WUBU_CLUSTER_NODE_ID`, `WUBU_CLUSTER_SHARD`, `WUBU_SHARED_CHECKPOINT_DIR`,
  `WUBU_STOP_FILE` and `WUBU_PROVIDER_KEY` (Kaggle kernel env + Colab start
  script). `node_runtime.py run --train-pid-file` runs the pre-deadline
  `HandoffController` save, which sends SIGTERM to the trainer so `wubu_fast`
  drains and writes an atomic checkpoint before exiting.
- **Proper saves**: `CheckpointManager` two-phase commit — weights, optimizer
  state (`--save-opt`), RNG state (`sampler_rng`, read from the saved
  checkpoint by `write_sitrep.py`, never the launch seed), step
  (`schedule_steps_done`) and per-shard `data_offsets` are staged to a temp
  file, fsynced, SHA-256 verified against the manifest, and only then is
  `CURRENT.json` advanced. An empty manifest SHA fails closed. Corrupt uploads
  are quarantined (`cluster/quarantine/`) and the last good generation stays
  current. Colab collects `run/sitrep.json` where the bootstrap writes it.
- **Shard provenance and merge**: each commit is tagged with its shard; a
  shard resumes only its own checkpoint or a `shard=merged` artifact, so
  shard-0 never resumes shard-1's unmerged weights. When both shards have
  committed, `merge_round` runs the real `wubu_aether_outer` merge and commits
  a new `shard=merged` generation (with the source shard SHAs). Missing outer
  binary or merge failure reports `merged: false`; a ledger write alone is
  never reported as a merge.
- **Usage accounting**: `remote_bootstrap.sh` samples `nvidia-smi` utilization
  off the critical path, records `tokens/s` from the training log, mirrors the
  atomically renamed checkpoint to `WUBU_SHARED_CHECKPOINT_DIR` in the
  background while training continues, and writes `sitrep.json` (step, tokens,
  utilization, tokens/s, RNG, data offsets, checkpoint SHA). Quota is paced
  from those measured `gpu_seconds`; before a launch the session deadline is
  capped by the remaining quota, and a live session that reaches the cap is
  asked to stop and save.
- **Host disappearance**: remote nodes run `tools/gpu_cluster/node_runtime.py`
  (heartbeat → lowest live node id elects the coordinator through the fenced
  lease → only the current epoch may merge a round via `fenced_write` → each
  node saves before its own deadline and on SIGTERM). The launching host can
  sleep for days; on rejoin `tick` observes the live sessions and does not
  duplicate work.
- **SIGTERM**: `remote_bootstrap.sh` traps TERM/INT, forwards TERM to the
  training pipeline so `wubu_fast` drains and atomically saves, and stops a
  retry when the stop file is present.

Research basis (fetched via Keenable):
- Fencing tokens: every checkpoint write carries a monotonic epoch and older
  epochs are rejected ("Monotonic checkpoint fence") —
  <https://m7kni.io/genai-otel-bridge/high-availability>.
- SIGTERM should stop claiming work and finish or checkpoint the current step
  within the grace period —
  <https://dev.to/noahcontrolplane/how-to-run-long-running-ai-agents-in-production-2026-runtime-limits-durable-state-and-surviving-restarts-and-outages>.
- Crash-consistent checkpoint installation: write temp, `fsync`, verify, rename
  (and directory sync) —
  <https://arxiv.org/pdf/2511.18323>.
- Free-tier session budgets: Kaggle publishes 30 GPU-hours/week with two T4s
  and up to 12 h sessions; Colab's free T4 allowance is unpublished and
  sessions can be cut off —
  <https://fastero.com/blog/kaggle-vs-colab>,
  <https://d2l.ai/chapter_appendix-tools-for-deep-learning/hosted-notebooks.html>.

### Chaos verification (Gate DC)

`tests/test_gpu_cluster_tick_chaos.py` fake only the provider APIs
(`FakeKaggle` / `FakeColab`) and exercise the real supervisor, fenced lease,
quota ledger, checkpoint store, handoff and merge ledger. 13 tests cover:
two-node launch on separate shards exactly once, stop file, dry-run never
launching, kill each provider mid-round (lost steps ≤ one checkpoint interval,
measured 15–20 steps at a 60-step simulated cadence), quota exhaustion without
overrun, corrupt upload quarantined with resume from the previous generation,
coordinator restart with no duplicate session/merge, host disappearance with
node-side coordinator failover at a higher fenced epoch and rejoin without
duplicate launches, deadline handoff, SIGTERM save, and resumed-state parity
(≤ 1e-12 weight/optimizer delta, exact step/RNG/data-offset recovery).
Reported chaos metrics on the deterministic fixture: utilization 0.85 (fake
GPU telemetry), 2048 tok/s, wasted GPU time 10 s (5 s poll delay × 2 kills) of
165 s measured.

**Caveat (no live GPU run):** the state-boundary resume parity above is exact
for weights, optimizer state, RNG state, step and data offsets. On the real
`wubu_fast --train` path, a resumed run does not yet reproduce an uninterrupted
run when `--steps` sets a different LR-schedule horizon per session (measured
on the tiny fixture: 8-step 5.2933 BPC vs 4+4-step 5.9826 BPC; 12-step 4.4364
vs 4+8-step 5.2461). Cross-session resume parity therefore still needs a fixed
schedule horizon or an explicit schedule-step override in `wubu_fast`; the
wiring does not claim it yet.

## Invariants

- **No split brain**: state mutations require the current lease epoch; epochs are monotonically increasing and persisted; old epochs are rejected even after release/expiry.
- **Bounded lost steps**: checkpoint cadence is clamped by config; fault-injection asserts every injected failure loses at most `ceil(T)` steps.
- **Quota honesty**: quotas are enforced (`QuotaExceeded`), never bypassed; one account per provider.
- **Atomicity**: no `CURRENT.json` pointer is advanced until the new generation and all checksums verify; the last `keep_generations` good generations are retained.
- **Timeless naming**: no version suffixes in files, functions, or identifiers; all constants are config-driven.

## Live cluster failure recovery

The first live run lost both sessions with no logs and an empty checkpoint store.
`ClusterSupervisor` now downloads and persists remote bootstrap/trainer logs and the
failure reason to `<state>/cluster/logs/` **before** releasing a failed session, and
records `failure_reason`, `log_path`, `log_tail` and `consecutive_failures` in
`outcomes.jsonl`. Host-sleep provider probe exceptions are treated as transient
`probe_error` no-ops so the durable session handle is re-adopted on wake-up instead
of aborted as `missing`. A new seed checkpoint is committed into an empty store
(generation 1) so relaunches and merges always resume from it. Three consecutive
session/launch failures write `<state>/cluster/HOLD` and stop all relaunches.
Kaggle kernels, Colab bootstrap and `remote_bootstrap.sh` now always write
`bootstrap_result.json` (including `failure_reason`) and a `bootstrap.log`.
`KaggleBackend.status` normalizes Kaggle CLI 2.2's `KernelWorkerStatus.*` enum
so a queued/running kernel is not misread as `failed` and deleted, and relaunch
backoff now uses a per-provider retry deadline so it actually elapses instead
of blocking every future tick.
Regression coverage: `python3 -m unittest tests.test_gpu_cluster_remote_recovery -v`
(9 tests).

Audit follow-ups: relaunch backoff is now evaluated per provider so a
backed-off Kaggle slot no longer suppresses a ready Colab provider;
`remote_bootstrap.sh` writes `bootstrap_result.json` atomically and its EXIT
trap overwrites stale/empty result files on any nonzero exit; a completed
session with no checkpoint counts toward the three-failure `HOLD`; and Kaggle
`collect` tolerates malformed `sitrep.json`/`bootstrap_result.json` without
dropping already-downloaded `bootstrap.log`.

## Transient capacity is a wait, not a failure

The live cluster hit Kaggle `Maximum batch GPU session count of 2 reached` and
Colab `TooManyAssignmentsError`. Both are admission-control refusals from a
temporarily full GPU pool, so `ClusterSupervisor` now classifies them (via
`is_capacity_error`) and parks the provider in a `capacity_wait` for the
configurable `capacity_retry_sec` (default 300 s, env
`WUBU_RESILIENCE_CAPACITY_RETRY`) instead of charging `consecutive_failures`,
opening the breaker, starting a quota cooldown, or writing `HOLD`.

The quota slot reserved before the launch call is refunded with
`QuotaLedger.cancel_session_start` (no GPU-second or cooldown charge), and
`RelaunchManager.plan_relaunch` returns `capacity_wait` with the remaining
delay rather than `cpu_fallback`. When the delay expires the GPU relaunches
normally and a successful GPU launch clears any stale `on_cpu_fallback` flag.
Genuine launch errors (auth, archive, unsupported accelerator) still count and
still produce `HOLD` after three failures.

Regression coverage: `python3 -m unittest tests.test_gpu_resilience -v`
(42 tests), `python3 -m unittest tests.test_gpu_cluster_remote_recovery -v`
(11 tests; the real supervisor flow keeps a stale CPU fallback flag through the
capacity wait and clears it only on a successful GPU launch), and
`python3 -m unittest tests.test_repo_conflict_markers -v` (1 test; no committed
merge-conflict markers in Markdown).

## Per-provider HOLD, bounded auto-release, and Kaggle dataset ingest wait

The held cluster state at `cluster/state/cluster/HOLD` blocked both free
providers after one provider failed three times and never released after a fix
landed. `ClusterSupervisor` now:

- stores holds per provider (JSON `holds` map, legacy text parsed on read) and
  only blocks the failing provider — the other healthy provider still launches;
- records the checkout tip at hold time; when a newer tip lands (a fix) the
  provider is retried automatically, bounded to `HOLD_AUTO_RELEASE_MAX` (3)
  releases per 6 hours, and resets that provider's failure counter;
- still treats busy-pool admission refusals (`Maximum batch GPU session count`,
  `TooManyAssignmentsError`) as a temporary `capacity_wait` without charging
  failures.

`KaggleBackend.upload` now polls `kaggle datasets status --format json` until
the private dataset reports `ready` (bounded), and the Kaggle kernel waits up
to `KAGGLE_INPUT_WAIT_SEC` for the bundle to appear under `/kaggle/input` —
both eliminate the `wubu bundle missing from /kaggle/input` session loss.

The cluster's default quota ledger now models Kaggle/Colab's 2-session limit as
concurrency (enforced live via `capacity_wait`), not as a 2-sessions-per-week
cap; the weekly ceiling remains the published 30 GPU-hour budget
(`max_gpu_hours`).

A checkpoint saved with `--save-opt` now resumes: an optimizer digest gap
(unpersisted optimizer spans) resets the moments with a warning instead of
failing the load, so remote sessions (`--save-opt`) can resume on the next
round. Provenance: regression tests in
`tests/test_gpu_cluster_hold_recovery.py`,
`tests/test_wubu_gpu_us_executor.py`, and
`tests/test_gpu_cluster_tick_chaos.py` (`ResumeParityTests`).

## Verification

```bash
python3 -m unittest tests.test_gpu_resilience -v          # 37 tests, deterministic FakeClock
python3 -m unittest tests.test_gpu_cluster_tick_chaos -v  # 13 chaos/tick tests (Gate DC)
python3 -m unittest tests.test_gpu_cluster_tick_flags -v  # 18 seed/export/session/LR-horizon/scale/fail-closed tests
python3 -m unittest tests.test_gpu_cluster_remote_recovery -v  # live-run recovery regressions
python3 -m unittest tests.test_gpu_cluster_hold_recovery -v    # per-provider hold + bounded auto-release
python3 tools/gpu_cluster/coordinator.py tick --state-dir DIR   # dry-run reconcile
make -j2 wubu-fast                                        # required build check
./scripts/check_all_headers.sh                            # header isolation gate
```

Full regression suite is intentionally not run from this lane.
