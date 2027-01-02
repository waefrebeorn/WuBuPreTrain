# WuBu Synchronized Low-Communication Training Cluster

This package (`tools/gpu_cluster/`) builds a real synchronized training cluster
for WuBu across free/preemptible GPU nodes (Kaggle, Colab, later providers) and
this CPU host. Workers run real `wubu_fast` training on disjoint data shards;
the coordinator merges their actual `.wubu` checkpoints with a DiLoCo-style
outer optimizer, validates every delta, evaluates a held-out BPC gate and rolls
back any merged round that regresses.

No version suffixes are used in filenames, binaries, symbols or schemas.
All optimizer and manifold parameters are CLI/config values.

## Audit: existing Aether sync files vs real `wubu_fast` checkpoints

Before building this package we audited the existing sync lane:

- `src/wubu_aether_sync.c` — the core state (`WuBuAetherSyncState`) runs on
  in-memory `double` vectors with a caller-supplied local-gradient callback
  (`wubu_aether_sync_run_local`) and a synthetic Euclidean/Hyperbolic outer
  step (`wubu_aether_sync_outer_step`). It does **not** load or write `.wubu`
  files. Only `wubu_aether_sync_runtime_absorb` delegates to
  `wubu_absorb_runtime_hook(student_ckpt, teacher_ckpt, out_ckpt, ...)`, which
  calls `wubu_load`/`wubu_save` on real `.wubu` checkpoints.
- `scripts/wubu_aether_sync_gate.py` (Gate AE) — runs the `test_aether_sync`
  C harness over synthetic quadratic targets (`heldout_bpc` is a scaled MSE)
  plus the Omni curator pipeline. It never invokes
  `wubu_aether_sync_runtime_absorb`, never runs `wubu_fast`, and never touches
  a real `wubu_fast` checkpoint. The gate's `bpc_parity` and `absorb_bpc`
  numbers are synthetic-vector metrics.
- `docs/AETHER_SYNC_OMNI.md` — accurately describes the C module as a
  multi-pool DiLoCo reference plus curator pipeline, but its Gate AE numbers
  are not evidence of real-checkpoint training convergence.

Conclusion: the Aether sync lane is reusable at the **outer-optimizer layer**
(staleness-weighted aggregation, Nesterov momentum, communication accounting),
but it does not by itself touch real `wubu_fast` checkpoints. This package
reuses `wubu_aether_sync_outer_step` inside a C helper that loads/merges/saves
real `.wubu` files via `wubu_load`/`wubu_save`.

## Components

| Path | Role |
| --- | --- |
| `tools/gpu_cluster/aether_outer.c` | C helper: loads base + worker `.wubu` checkpoints, computes `delta = local - base` over real parameters, runs `wubu_aether_sync_outer_step` (Nesterov + staleness decay + optional consensus), applies the merged update and saves a checksum-valid `.wubu`; validates shape/finiteness/poison. |
| `tools/gpu_cluster/protocol.py` | Wire schemas, state layout, atomic IO, checksums, training/outer specs, one-account-per-provider check. |
| `tools/gpu_cluster/transport.py` | Pluggable `Transport` with `LocalDirTransport` and `HuggingFaceRepoTransport` (token from env only); HF `list_keys` uses the recursive tree endpoint with `path=` prefix and Link-header pagination so `peers/` directories are discoverable. |
| `tools/gpu_cluster/ckpt.py` | `.wubu` inspection/validation via `scripts/wubu_ckpt_tool.py` (checksum, NaN/Inf, geometry/shape, per-tensor and global norm poison checks). |
| `tools/gpu_cluster/outer.py` | Wrapper invoking `wubu_aether_outer`. |
| `tools/gpu_cluster/coordinator.py` | `init`, `run`, `status`: sharding, leases/heartbeats, round manifests, delta validation, outer merge, held-out BPC gate + rollback, final report. |
| `tools/gpu_cluster/worker.py` | Worker: joins, heartbeats, renews leases, runs `wubu_fast` on its assigned shard, writes optional intra-round partial checkpoints (`--checkpoint-every-steps`), resumes after preemption, uploads the delta. |
| `tools/gpu_cluster/tests/test_sync_cluster.py` | Two real local worker processes, killed worker + resume, merged vs single-node BPC, negative delta cases, rollback gate, HF transport unit test. |

`tools/gpu_full_send` is untouched; `checkpoint_bridge` is not required by
this package's state format (the same atomic JSON/byte patterns are used).

## How a round works

1. **Join / leave**: workers write `membership/nodes/<node>.json` and a
   heartbeat at `heartbeats/<node>.json`. The coordinator only assigns nodes
   whose heartbeat is fresher than `lease_ttl` and whose provider/account
   matches the cluster's configured one account per provider
   (`provider_accounts`). Left or unknown accounts are rejected.
2. **Assign**: the coordinator splits the corpus into contiguous, disjoint
   byte shards at `init` (`shards/shard_NNN.txt` with SHA-256) and assigns
   distinct shards to active nodes per round (rotated by round). A round
   manifest (`rounds/RRRR/manifest.json`) records the base checkpoint SHA,
   assignment, training spec and deadline. `expected_nodes` (default: number
   of shards) lets the membership window return early when all expected nodes
   are present; if some are missing it waits the full `join_window` so a
   preempted node can re-register before the round is handed out.
3. **Lease**: each assigned node gets a lease at `rounds/RRRR/leases/`. Workers
   renew the lease with their heartbeat. When a worker is killed, its lease
   expires; the coordinator marks it expired and finishes the round with the
   remaining valid deltas once `min_workers` is satisfied (no permanent stall).
4. **Train**: each worker downloads the base `.wubu` and its shard (both
   SHA-256-verified), runs real `wubu_fast --resume base --train shard` for the
   configured inner steps, and uploads `rounds/RRRR/deltas/<node>.wubu` plus
   metadata. When `checkpoint_every_steps > 0`, the worker runs the inner steps
   in chunks, saving `partial_rRRRR.wubu` and its base/shard-bound
   `partial_rRRRR.json` sidecar after every chunk. A preempted worker restarts
   from that partial for only the remaining steps; the delta metadata records
   `resumed_from`, `steps_this_run`, and total `steps_done`. The sidecar's
   `steps_done` is authoritative for how many requested steps ran; the
   checkpoint's own `step` counter advances by extra inner steps, so it is only
   used as a "partial is ahead of base" sanity check. `0` (default) runs
   the round in one invocation to preserve the full-round LR schedule.
5. **Validate**: the coordinator verifies the delta metadata, file SHA-256,
   base SHA, `.wubu` checksum, finiteness (NaN/Inf), tensor geometry and shape,
   and poison guards (global `||delta||/||base||` via `max_delta_ratio`, plus
   per-tensor norm growth `max_tensor_growth` with a configurable absolute
   `max_tensor_floor`). Stale deltas beyond `max_staleness` are rejected;
   unconsumed late deltas from earlier rounds within the limit are accepted
   only when their `base_sha256` matches their source round's base on the
   committed lineage chain, and are folded in with their staleness value and
   trained-token count.
6. **Outer sync**: valid deltas are merged with `wubu_aether_outer`, which runs
   the shared C `wubu_aether_sync` outer step on the real parameter delta
   vector. Outer velocity is written to a round-local temp file and promoted to
   `state/velocity.bin` only when the round passes candidate validation and the
   held-out BPC gate; rolled-back candidates cannot contaminate later rounds.
7. **Held-out gate**: the candidate is evaluated with `wubu_fast --eval` on the
   held-out validation text (per-domain BPC recorded). If
   `candidate_bpc > current_bpc + gate_tolerance`, the round is rolled back:
   the current model stays authoritative, and the gate record shows why. The
   gate tolerance defaults to `0.0` (strict: any regression rolls back).
8. **Idempotency**: rounds are keyed by round number and base SHA. Every exit
   path (outer failure, invalid candidate, no valid deltas, BPC rollback, or
   success) writes both `gate.json` and `committed.json` atomically, so a
   failed round is never re-executed on replay. Final efficiency metrics use
   the accepted-token denominator consistently for latency, energy and disk.

## Transports and credentials

- Local directory: `--transport local:/path/to/state`.
- Hugging Face repo: `--transport hf:<owner>/<repo>`. The token is read from
  the environment variable named by `token_env` (default `HF_TOKEN`) at call
  time; it is never stored in states, manifests or error messages. Uploads use
  the Hub commit endpoint (NDJSON, base64 file content) via stdlib HTTP.
- **One account per provider**: `provider_accounts` in `cluster.json` maps
  each provider to one account (e.g. `local=local`, or one Kaggle account, one
  Colab account). Nodes reporting a different account for that provider are
  rejected. Nothing in this package evades quotas or rotates accounts.

## Running

```bash
make -j2 wubu-fast wubu_aether_outer

# 1. prepare a seed checkpoint (example) and initialize cluster state
./wubu_fast --train train.txt --scale tiny --steps 2 --batch 4 --seed 7 \
  --save seed.wubu
python3 tools/gpu_cluster/coordinator.py init \
  --transport local:/tmp/wubu_cluster \
  --corpus train.txt --val val.txt --init-ckpt seed.wubu \
  --shards 2 --rounds 2 --min-workers 1 --steps 8 --batch 4 --seed 7 \
  --checkpoint-every-steps 4 \
  --binary ./wubu_fast --outer-bin ./wubu_aether_outer

# 2. coordinator
python3 tools/gpu_cluster/coordinator.py run --transport local:/tmp/wubu_cluster

# 3. one worker per node (use one account per provider)
python3 tools/gpu_cluster/worker.py run \
  --transport local:/tmp/wubu_cluster --node-id node-a \
  --provider local --account local --binary ./wubu_fast
```

On Kaggle/Colab, clone the repo in the notebook/session, mount a persistent
HF repo (or shared directory) as the transport, and run the same worker
command with `--provider kaggle --account <configured account>` or
`--provider colab --account <configured account>`. A preempted session simply
restarts the worker with the same `--node-id`; it rejoins and resumes.

Verification target:

```bash
make eval-sync-cluster
```

## Measured end-to-end result (tiny local cluster)

`make eval-sync-cluster` runs two real local worker processes for two rounds
with `d_model=32, n_layers=2, ctx_len=32, batch=4, steps=40, seed=7` on a
deterministic synthetic corpus:

- Round 0: worker B is SIGKILLed mid-training; its lease expires; the round
  commits with worker A's delta (`expired_nodes=["node-b"]`).
- Round 1: worker B restarts, resumes and joins with worker A; both deltas
  merge.
- Held-out BPC: initial `8.0534` -> `5.3143` (merged). Matched single-node
  baseline (same seed, 120 steps / 15,360 tokens, same hyperparameters):
  `5.2755` held-out BPC (`5.2737` for the `heldout` domain).
- Per-domain BPC on the held-out domain: merged `5.3120`, single-node `5.2737`.
- Efficiency (tiny model): `35,618` params; `142,472` weight bytes
  (`142,728` resident bytes incl. state); disk footprint `592,992` bytes for
  the cluster artifacts; training latency and energy are host-load dependent
  (observed `0.03–0.23 ms/token` and `0.9–1.0 mJ/token` estimated from child
  CPU seconds × configured `tdp_watts`; not a power-meter measurement).

Caveats: this is a tiny-model smoke gate that proves the real checkpoint path,
coordination, preemption/resume and rollback logic; it is **not** a claim of
large-scale convergence parity. The HF backend is unit-tested with a mocked
HTTP opener (no remote jobs or secrets were used). Energy is an estimate from
CPU time and a configured TDP, not a hardware measurement.

## Sources

- DiLoCo: Distributed Low-Communication Training of Language Models —
  <https://arxiv.org/html/2311.08105v1>
- OpenDiLoCo: open-source globally distributed low-communication training —
  <https://arxiv.org/html/2407.07852>
- HeLoCo: asynchronous low-communication training under heterogeneity —
  <https://arxiv.org/pdf/2606.00271>
- Cosine-Gated Adam-Decay: staleness-aware outer optimization for decoupled
  DiLoCo — <https://arxiv.org/html/2605.09126>
- Hugging Face Hub commit API implementation —
  <https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/_commit_api.py>
