# GPU Resilience Plan — live-synced dual-node WuBu training

Status: implemented as `tools/gpu_resilience/` with deterministic fault-injection
tests in `tests/test_gpu_resilience.py` (31 tests, all passing). No live GPU run
has been performed (this host has no GPU and free-provider auth is unconfigured);
all timing behavior is exercised with `FakeClock`. Nothing in
`tools/gpu_full_send/` or `tools/gpu_cluster/` was modified.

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

## Invariants

- **No split brain**: state mutations require the current lease epoch; epochs are monotonically increasing and persisted; old epochs are rejected even after release/expiry.
- **Bounded lost steps**: checkpoint cadence is clamped by config; fault-injection asserts every injected failure loses at most `ceil(T)` steps.
- **Quota honesty**: quotas are enforced (`QuotaExceeded`), never bypassed; one account per provider.
- **Atomicity**: no `CURRENT.json` pointer is advanced until the new generation and all checksums verify; the last `keep_generations` good generations are retained.
- **Timeless naming**: no version suffixes in files, functions, or identifiers; all constants are config-driven.

## Verification

```bash
python3 -m unittest tests.test_gpu_resilience -v   # 31 tests, deterministic FakeClock
make -j2 wubu-fast                                  # required build check
./scripts/check_all_headers.sh                      # header isolation gate
```

Full regression suite is intentionally not run from this lane.
