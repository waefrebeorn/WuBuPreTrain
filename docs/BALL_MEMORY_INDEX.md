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
| `test_wubu_tree_embed.c` | `wubu_ball_tree_build` | root at the origin, every node strictly on-ball, edge geodesic length = `tau` (independent cosh-law check, error < 1e-9), depth = depth*`tau` |
| `test_wubu_hkmeans.c` | `wubu_ball_hkmeans` | every point assigned, every centroid on-ball, Fréchet/Karcher barycenter (geodesic midpoint + strictly lower objective than the tangent average), blobs recovered deterministically |
| `test_wubu_hknn.c` | `wubu_ball_knn` | exact nearest is top-1, output is distance-ordered, `exclude_self` drops the query point |
| memory index | `wubu_ball_memory_build` / `_search` | tree = root + k-means centroids + assigned passages (real positions); beam over leaf centroids read from the tree; exact (non-quantized) ball-distance rerank; exhaustive beam equals exact kNN; `beam < leaf_clusters` prunes leaves; deterministic ranking |
| factual recall eval | `wubu_ball_memory_eval` | recall@k, independent exact-answer (top-1 on `answer_passage`), paired bootstrap 95% CI on the delta, honest index bytes, latency/query, energy/query |

Design follows HypHC continuous Poincaré tree embedding (arXiv:2010.00402),
HHCH bottom-up hyperbolic k-means for retrieval (arXiv:2212.08904), and the
hyperbolic nearest-neighbour recipe (arXiv:2009.00836). All curvature, tau,
cluster, beam, quantisation and watt values are caller/config parameters; no
manifold constant is hardcoded.

The ball index retains double-precision passage embeddings, uint8 quantised
codes, k-means centroids, CSR leaf assignment, and the hierarchy buffers;
`index_bytes` counts every one of those owned buffers (equal to `total_bytes`).
The Euclidean flat control stores the same double-precision tangent embeddings
it is searched with (`wubu_ball_memory_flat_bytes` counts `n*dim*sizeof(double)`).
The index-byte comparison is therefore between real storage of both arms; the
ball index is expected to be larger than the flat point array because it carries
the hierarchy, so the `win` flag includes an honest bytes condition rather than
an undercount.

## Live wiring

* `--ball-memory-index <passages.txt>` (with `--kv-recall` and a loaded
  checkpoint) encodes each passage and query with the live model's token
  embedding table, maps the pooled tangent to the ball with `exp_0`, then runs
  `wubu_ball_memory_eval` against the Euclidean flat control.
* Line format: `query<TAB>answer<TAB>passage`; the answer field is used for the
  independent exact-answer ground truth (first passage containing the answer).
  A 2-field line is `query<TAB>passage` and a single-field line is a self-recall
  passage.
* `--ball-memory-clusters N` sets the number of leaf clusters (default 8).
* `--ball-memory-beam N` sets the leaf beam width (default 4, i.e. below the
  default 8 leaf clusters, so the hierarchy is actually exercised). With a beam
  equal to the leaf count the search is exact kNN.
* The CUDA code path is `wubu_cuda_ball_memory_dist` in
  `src/wubu_gpu_kernels.cu`, called through a weak symbol and only on the
  candidate passages selected by the tree beam, so the GPU does not bypass the
  index. CPU-only builds fall back to the host distance computation.

## Honest status (no win claimed)

No matched-checkpoint held-out factual-recall A/B has been run by this lane:
the worker rule forbids training runs, and no GPU was available locally. The
deterministic contract tests pass (79 checks) and the evaluation harness is
wired, but the G7/G6 win threshold (recall@5 improves ≥ 5 absolute points with
95% CI > 0 vs the Euclidean flat index, index bytes not higher, per-domain BPC
unchanged within 0.005) is **UNMEASURED**. The exact command for Hermes is in
`docs/NOW.md` under `## needs-gpu`.

Default state: the index is a retrieval subsystem (like `--kv-recall`), so it
is enabled by the CLI flag rather than on the training model config; the KV
recall side path is unchanged when the flag is absent.
