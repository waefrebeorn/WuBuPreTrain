# Poincaré-ball memory index (G6/G7)

Status: `WIRED (opt-in via --kv-recall --ball-memory-index <passages.txt>)`.
Module: `include/wubu_ball_memory.h`, `src/wubu_ball_memory.c`
(CPU C11 + optional CUDA distance kernel `wubu_ball_memory_dist_kernel` in
`src/wubu_gpu_kernels.cu`).

## What it implements

Reimplements the WuBuMath contracts that `docs/math/TESTS_INVENTORY.md` lists
as MISSING:

| Contract | Function | Property proven by `tests/test_ball_memory.c` |
|---|---|---|
| `test_wubu_tree_embed.c` | `wubu_ball_tree_build` | root at the origin, every node strictly on-ball, edge geodesic length = `tau` (error < 1e-9), depth = depth*`tau` |
| `test_wubu_hkmeans.c` | `wubu_ball_hkmeans` | every point assigned, every centroid on-ball, Mobius/Fréchet barycenter, blobs recovered deterministically |
| `test_wubu_hknn.c` | `wubu_ball_knn` | exact nearest is top-1, output is distance-ordered, `exclude_self` drops the query point |
| memory index | `wubu_ball_memory_build` / `_search` | tree nodes = root + leaf centroids + passages; beam over leaf centroids, exact ball-distance rerank; deterministic ranking |
| factual recall eval | `wubu_ball_memory_eval` | recall@k, exact-answer accuracy, paired bootstrap 95% CI on the delta, index bytes, latency/query, energy/query |

Design follows HypHC continuous Poincaré tree embedding (arXiv:2010.00402),
HHCH bottom-up hyperbolic k-means for retrieval (arXiv:2212.08904), and the
hyperbolic nearest-neighbour recipe (arXiv:2009.00836). All curvature, tau,
cluster, beam, quantisation and watt values are caller/config parameters; no
manifold constant is hardcoded.

The ball index stores uint8 quantised ball coordinates plus hierarchy metadata
(`index_bytes`); the Euclidean flat control stores float32 vectors
(`wubu_ball_memory_flat_bytes`). The evaluation run asserts
`index_bytes_ball <= index_bytes_flat`.

## Live wiring

* `--ball-memory-index <passages.txt>` (with `--kv-recall` and a loaded
  checkpoint) encodes each passage and query with the live model's token
  embedding table, maps the pooled tangent to the ball with `exp_0`, then runs
  `wubu_ball_memory_eval` against the Euclidean flat control.
* Line format: `query<TAB>answer<TAB>passage`; a single-field line is treated
  as a self-recall passage.
* `--ball-memory-clusters N` sets the number of leaf clusters (default 8).
* The CUDA code path is `wubu_cuda_ball_memory_dist` in
  `src/wubu_gpu_kernels.cu`, called through a weak symbol so CPU-only builds
  fall back to the host encoder.

## Honest status (no win claimed)

No matched-checkpoint held-out factual-recall A/B has been run by this lane:
the worker rule forbids training runs, and no GPU was available locally. The
deterministic contract tests pass (55 checks) and the evaluation harness is
wired, but the G7/G6 win threshold (recall@5 improves ≥ 5 absolute points with
95% CI > 0 vs the Euclidean flat index, index bytes not higher, per-domain BPC
unchanged within 0.005) is **UNMEASURED**. The exact command for Hermes is in
`docs/NOW.md` under `## needs-gpu`.

Default state: the index is a retrieval subsystem (like `--kv-recall`), so it
is enabled by the CLI flag rather than on the training model config; the KV
recall side path is unchanged when the flag is absent.
