# Wave 9B: Elastic WuBuHive P2P Mesh, Distributed Hyperbolic Sync & Speculative Decoding

`include/wubu_hive_mesh.h` + `src/wubu_hive_mesh.c` implement a self-contained
C11 engine for elastic P2P worker meshes, distributed hyperbolic parameter
synchronization, Byzantine-resilient aggregation, sparse error-feedback
compression, multi-token speculative draft-verify trees and lock-free batch
queues.

Every manifold value, tolerance, topology parameter, quantization level and
speculative tree geometry is supplied through `WuBuMeshConfig` or per-call
arguments. No manifold constants or hyperparameters are compiled into the
module, and no version numbers appear in filenames, structs, functions or
macros.

## The 35 W2500 Improvements

### Mesh configuration and topology

1. **Config-driven mesh contract** -- `WuBuMeshConfig` + `wubu_mesh_config_validate`
   reject unset curvature/ratio/epsilon, invalid tree fanout, non-positive
   decay/floor, non-power-of-two queue capacities and empty mesh dimensions.
2. **P2P peer topology table** -- `WuBuMeshTopology` tracks rank, epoch,
   heartbeat timestamp, latency and peer state with bounded capacity.
3. **Configurable ring neighbor computation** -- `wubu_mesh_ring_neighbors`
   returns wraparound previous/next peers for any world size and rank.
4. **Configurable fanout tree layout** -- `wubu_mesh_tree_layout` maps each rank
   to its parent and immediate children for any tree fanout.
5. **Topology FNV-1a membership hash** -- `wubu_mesh_topology_hash` hashes
   sorted rank/state/epoch triples for membership convergence detection.
6. **Membership epoch fencing** -- join advances a monotonic epoch; stale
   heartbeats and leaves are rejected, and heartbeat after leave is refused.

### Distributed hyperbolic synchronization

7. **Staleness weight rule** -- `wubu_mesh_staleness_weight` converts async
   worker version lag into a configurable decayed weight, zero past the
   configured maximum staleness.
8. **Tangent-space log map at arbitrary base** -- `wubu_mesh_log_map` maps
   Poincare-ball points into the tangent space at the worker's base point.
9. **Tangent-space exp map at arbitrary base** -- `wubu_mesh_exp_map` maps
   tangent updates back onto the interior Poincare ball via Mobius addition.
10. **Interior-ball clipping** -- `wubu_mesh_ball_clip` enforces
    `sqrt(c)*||x|| <= max_norm_ratio` after every exponential update.
11. **Asynchronous ring all-reduce in tangent space** --
    `wubu_mesh_ring_allreduce_tangent` performs rotated, chunked ring
    reduce-scatter + all-gather with per-worker staleness weights and round
    rotation.
12. **Asynchronous tree all-reduce in tangent space** --
    `wubu_mesh_tree_allreduce_tangent` performs bottom-up tree reduction with
    the configured fanout and staleness weighting.
13. **Hyperbolic tree aggregation via Einstein midpoints** --
    `wubu_mesh_tree_einstein_allreduce` combines Poincare-ball worker models
    bottom-up with weight-accumulating Einstein midpoints.
14. **Einstein midpoint on the Poincare ball** -- `wubu_mesh_einstein_midpoint`
    converts to the Klein model, takes the weighted Euclidean centroid and maps
    back to the Poincare ball in closed form (no iterative Frechet mean).
15. **All-reduce telemetry** -- `WuBuMeshAllReduceStats` reports rounds, chunks,
    bytes sent/received, stale worker count, max/mean staleness weight and
    residual.

### Byzantine-resilient worker filtering

16. **Coordinate-wise trimmed mean** -- `wubu_mesh_trimmed_mean` sorts each
    coordinate and discards the configured low/high tails.
17. **Krum pairwise-distance selection** -- `wubu_mesh_krum_select` computes
    pairwise squared distances and selects the `n - 2f` lowest-score workers
    (standard Krum score over `n - f - 2` nearest neighbours).
18. **Coordinate median fallback** -- `wubu_mesh_coordinate_median` produces
    odd/even medians when the Byzantine quorum is insufficient.
19. **Norm outlier prefilter** -- `wubu_mesh_norm_prefilter` rejects workers
    whose gradient norm exceeds `mean + outlier_sigma * std`.
20. **Combined Byzantine aggregate** -- `wubu_mesh_byzantine_aggregate` chains
    prefilter -> Krum -> trimmed mean, reports rejected outliers, rejected
    workers, trimmed coordinates, fallback flag, max/median norms.

### Elastic membership and stragglers

21. **Worker lifecycle table** -- `WuBuMeshWorkerTable` stores worker state
    (absent/active/straggler/joining/leaving), join round, heartbeat,
    staleness, contributions and effective weight.
22. **Heartbeat straggler detection** -- `wubu_mesh_workers_mark_stragglers`
    transitions workers that exceed the configured timeout.
23. **Straggler-aware dynamic weighting** -- `wubu_mesh_elastic_aggregate`
    scales stragglers by `straggler_weight_floor` and staleness decay, and
    restores full weight on a fresh heartbeat.
24. **Mid-step join/leave elasticity** -- joiners are skipped for their join
    round and active from the next round; leavers are excluded for the current
    round and their slots are reclaimed without touching survivors.
25. **Elasticity telemetry** -- `WuBuMeshElasticStats` reports active/used
    workers, skipped joiners, excluded leavers, straggler count, Kish effective
    sample size and mean weight.

### Quantized sparse compression with error feedback

26. **Top-k magnitude selection** -- `wubu_mesh_topk_select` selects the largest
    magnitudes with deterministic index-ascending tie-breaking.
27. **Configurable symmetric quantization** -- selected values are uniformly
    quantized to `quant_buckets` levels (zero disables quantization).
28. **Error-feedback residual accumulation** -- `WuBuMeshCompressor` keeps a
    per-coordinate residual buffer so dropped coordinates are retried and
    quantized error is corrected on later rounds.
29. **Sparse pack/decompress** -- `wubu_mesh_compress_topk` /
    `wubu_mesh_decompress_topk` emit and scatter compact `(index, value)` pairs.
30. **Compression telemetry** -- `WuBuMeshCompressStats` reports rounds, values,
    emitted non-zeros, raw/compressed bytes, sparsity, compression ratio and
    residual energy.

### Speculative decoding

31. **Multi-branch draft tree builder** -- `WuBuMeshSpecTree` stores parent,
    token, depth, draft probability and target probability per node.
32. **Exact coupled tree rejection sampling** -- `wubu_mesh_spec_verify_tree`
    computes the coupled acceptance mass `sum min(p, q)`, samples accepted
    branches proportional to `min(p, q)` and resamples from `max(0, p - q)`
    on rejection, preserving the target distribution.
33. **Residual-distribution fallback sampler** -- `wubu_mesh_spec_sample_distribution`
    samples from normalized residual/bonus distributions with deterministic RNG.
34. **Lossless acceptance telemetry** -- `WuBuMeshSpecStats` reports verified
    nodes, accepted nodes, rejected rounds, bonus tokens, emitted tokens,
    acceptance rate and expected tokens per round.
35. **Lock-free SPSC/MPSC/work-stealing batch queues** -- bounded Vyukov MPSC
    queue (`WuBuMeshMpscQueue`), SPSC ring (`WuBuMeshSpscRing`) and Chase-Lev
    work-stealing deque pool (`WuBuMeshWorkStealingPool`) of batch pointers.

## Public API Summary

| Area | Functions |
| --- | --- |
| Configuration | `wubu_mesh_config_validate` |
| Topology | `wubu_mesh_topology_init/join/leave/heartbeat/hash/destroy`, `wubu_mesh_ring_neighbors`, `wubu_mesh_tree_layout` |
| Geometry | `wubu_mesh_staleness_weight`, `wubu_mesh_log_map`, `wubu_mesh_exp_map`, `wubu_mesh_ball_clip`, `wubu_mesh_einstein_midpoint` |
| All-reduce | `wubu_mesh_ring_allreduce_tangent`, `wubu_mesh_tree_allreduce_tangent`, `wubu_mesh_tree_einstein_allreduce` |
| Byzantine | `wubu_mesh_coordinate_median`, `wubu_mesh_trimmed_mean`, `wubu_mesh_krum_select`, `wubu_mesh_norm_prefilter`, `wubu_mesh_byzantine_aggregate` |
| Elasticity | `wubu_mesh_workers_init/destroy`, `wubu_mesh_worker_join/leave/heartbeat`, `wubu_mesh_workers_mark_stragglers`, `wubu_mesh_elastic_aggregate` |
| Compression | `wubu_mesh_compressor_init/destroy`, `wubu_mesh_topk_select`, `wubu_mesh_compress_topk`, `wubu_mesh_decompress_topk` |
| Speculative | `wubu_mesh_rng_seed/uniform`, `wubu_mesh_spec_sample_distribution`, `wubu_mesh_spec_accept_prob`, `wubu_mesh_spec_tree_init/destroy/reset/add_node`, `wubu_mesh_spec_verify_tree` |
| Queues | `wubu_mesh_spsc_*`, `wubu_mesh_mpsc_*`, `wubu_mesh_ws_*`, `wubu_mesh_ws_pool_*` |

## Measured Performance (host: 4 vCPU x86_64, gcc 14.2, `-O2`)

Measured by `tests/test_hive_mesh.c` on the reference worktree. Numbers vary
with host load; the assertions are deterministic and do not depend on timing.

| Benchmark | Result |
| --- | --- |
| Ring all-reduce (32 workers x 1024 doubles x 100 rounds) | 1.90 ms -> **13.1 GB/s** aggregated payload, **50,790,400** reported mesh bytes |
| Tree all-reduce (32 workers x 1024 doubles x 100 rounds) | 3.39 ms -> **7.4 GB/s** (ring ~1.8x faster on this host) |
| Einstein midpoint (64 points x dim 64 x 2000 iterations) | 12.0 ms -> **~166,000 midpoints/s** (closed form, no iteration) |
| Top-k compression (dim 4096, top_k 410, 100 rounds) | **6.66x** byte reduction at **90.0%** sparsity |
| Speculative verification (depth 4, branch 2, 5000 rounds, matched draft) | **100.0%** acceptance, **5.00 tokens/round** (5x yield per verify round), ~20.4M tokens/s (child-indexed hot path; 11.9M before) |
| Lossless distribution test (30,000 rounds, target 0.5/0.3/0.2) | empirical 0.5/0.3/0.2 within 0.02 absolute error |
| SPSC ring (500,000 push+pop pairs) | ~74M push+pop/s |
| MPSC queue (500,000 push+pop pairs) | ~27M push+pop/s |
| MPSC multi-thread (4 producers x 4000 items) | every item delivered exactly once |
| Work-stealing pool (4 workers x 64 batches) | every batch popped exactly once, pool drained |

## Verification

- `tests/test_hive_mesh.c`: 4079 assertions, 0 failures at
  `-O2 -Wall -Wextra -Werror` and under
  `-fsanitize=address,undefined,leak` (0 leaks, 0 UB).
- `tests/test_hive_mesh_tree_verify.c`: 36 assertions, 0 failures. It compares
  `wubu_mesh_spec_verify_tree` against an in-test reference copy of the previous
  full-rescan verifier (token-for-token, statistics-for-statistics, multi-root
  and 511-node heap-scratch paths) and prints the measured before/after
  throughput.
- Full repository gates: `make clean && make -j4 all && make -j4 fast`,
  `make -j4 test`, `make -j4 san` and
  `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` all pass (15/15 gates).

## Speculative Verification Hot Path (child index)

`wubu_mesh_spec_verify_tree` previously rescanned all `tree->count` nodes at
every hop (up to four full passes per accepted token), which is O(nodes ×
emitted) per verify call. The validation pass now also accumulates per-parent
child counts and builds a compressed child adjacency (CSR) once per call;
the per-hop acceptance/residual loops touch only the current node's children.
Children remain in ascending node-index order, so the RNG draw order and the
emitted token stream are bit-identical for a fixed seed. Stack scratch covers
trees up to 256 nodes; larger trees fall back to the heap.

Measured on the same host with `tests/test_hive_mesh_tree_verify.c` (volatile
function pointer calls on both sides, best of 3 trials):

| Tree | Before (full rescan) | After (child index) | Speedup |
| --- | --- | --- | --- |
| branch 2, depth 4 (31 nodes) | 3.45M rounds/s | 4.71M rounds/s | 1.36x |
| branch 4, depth 3 (85 nodes) | 1.75M rounds/s | 2.36M rounds/s | 1.35x |
| branch 4, depth 4 (341 nodes) | 0.44M rounds/s | 0.69M rounds/s | 1.56x |

The matched-draft benchmark in `tests/test_hive_mesh.c` (100% acceptance, full
depth-4 traversal) improves from ~11.9M to ~20.4M tokens/s (~1.7x). The in-file
`wubu_mesh_self_test()` oracle is now declared in the public header and invoked
by `test_hive_mesh_tree_verify` so the deterministic boundary/fuzz suite runs.
