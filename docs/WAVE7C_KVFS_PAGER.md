# Wave 7C: WuBuKVFS Hierarchical Hyperbolic Pager (1M-Context / 512K-Output)

`include/wubu_kvfs_pager.h` + `src/wubu_kvfs_pager.c` implement a self-contained,
filesystem-backed hierarchical Poincare-ball KV pager that streams up to
`WUBU_KVFS_PAGER_MAX_CTX` (1,048,576) context tokens and up to
`WUBU_KVFS_PAGER_MAX_GEN` (524,288) generated output tokens with bounded RAM.

Every manifold constant, quantization choice, index branching factor, eviction
weight, span age and I/O alignment is configuration driven
(`WuBuKVFSPagerConfig`). No version numbers or hardcoded manifold constants are
embedded in filenames, symbols or the on-disk header.

## Architecture

- **Page files** (`page_L<layer>_P<page>.wkvp`) hold a fixed 84-byte
  little-endian header, a float32 landmark, quantized K/V payload and a
  Castagnoli CRC32C trailer.
- **RAM cache** (`ram_page_budget` slots) holds decoded K/V buffers and is
  managed by a 4-signal eviction policy.
- **Landmark index** is a fanout tree built bottom-up from per-page hyperbolic
  landmarks; retrieval descends with a beam instead of scanning all pages.
- **Journal** (`journal.log`) records pending -> payload fsync -> rename ->
  directory fsync -> commit transitions and is replayed on open.
- **Output ring** is a bounded circular buffer for generated tokens.

## The 35 WuBuKVFS Pager Upgrades

### Indexing and retrieval

1. **Hierarchical Poincare-ball landmark index** -- bottom-up fanout tree of
   hyperbolic centroids (`index_fanout`).
2. **O(log N) beam descent** -- top-down beam search over the tree instead of
   O(N) page scan (`search_beam`).
3. **Lazy index invalidation/rebuild** -- appends invalidate the index; the
   next query rebuilds automatically.
4. **Hyperbolic landmark centroids** -- conformal-weighted token centroid
   projected into the interior of the Poincare ball.
5. **Per-page conformal curvature scale** -- `2 / (1 - c||x||^2)` clamped to
   `[curvature_scale_min, curvature_scale_max]` and stored per page.
6. **Retrieval recency blend** -- geodesic distance optionally blended with
   page recency (`retrieval_recency_weight`, `recency_decay`).
7. **Index telemetry** -- `nodes_visited`, `leaf_evals`, `search_pages`,
   `index_levels`, `index_bytes` and aggregated index stats.
8. **Deterministic linear fallback** -- single-page / unbuilt indexes fall
   back cleanly and report `used_hierarchical_index = false`.

### Quantization and page layout

9. **Asymmetric INT4 quantization** -- nibble-packed two values per byte with
   per-page min/scale.
10. **Asymmetric INT8 quantization** -- one byte per value with per-page
    min/scale.
11. **FP16 storage** -- IEEE-754 binary16 storage for loss-sensitive pages.
12. **Per-tensor min/scale metadata** -- `kmin`, `kscale`, `vmin`, `vscale`
    stored in each page header.
13. **Curvature-aware scale factoring** -- stored scale is normalized by the
    page conformal factor and restored on decode.
14. **Self-contained IEEE-754 f16 codec** -- local pack/unpack helpers keep the
    pager independent of other modules.
15. **Exact token-capacity page layout** -- capacity validates against
    `page_tokens`, `d_model` and quant mode on every read.

### Integrity and crash safety

16. **Castagnoli CRC32C page checksum** -- header checksum over `data_bytes`.
17. **Payload CRC32C trailer** -- duplicate 4-byte trailer verified on read.
18. **Pending -> commit journal** -- page writes are journaled before rename
    and committed after the directory fsync.
19. **Payload + directory fsync** -- optional `sync_on_write` durability.
20. **Uncommitted rollback on recovery** -- pending records without a commit
    delete their page file.
21. **Temporary file cleanup** -- `*.tmp` crash leftovers are removed during
    recovery.
22. **Recovery telemetry** -- `records_scanned`, `committed`,
    `recovered_uncommitted`, `rolled_back`, `temp_removed`.
23. **CRC error accounting** -- corrupt pages are rejected and counted in
    `stats.crc_errors`.

### Memory residency and I/O

24. **Bounded RAM page budget** -- resident pages never exceed
    `ram_page_budget`; resident bytes are tracked.
25. **Zero-copy mmap read path** -- `use_mmap = true` maps page files directly.
26. **Aligned pread fallback** -- `use_mmap = false` uses page-aligned buffers
    sized from `io_align_bytes`.
27. **Prefetch ring** -- explicit and lookahead prefetch with configurable
    `prefetch_depth`.
28. **Prefetch hit accounting** -- `prefetch_issued` and `prefetch_hits`
    measure usefulness.
29. **Hugepage hint** -- `madvise(MADV_HUGEPAGE)` when `use_hugepage_hint` is
    enabled and the platform supports it.
30. **mincore warm-cache detection** -- detects OS-resident mmap pages during
    prefetch.

### Eviction, compaction and output

31. **Expired-slot eviction** -- slots older than `span_ticks` are evicted
    first.
32. **Weak-landmark eviction** -- slots below `norm_threshold` are evicted
    next.
33. **Weighted retention score** -- centrality, frequency, recency and
    position weights pick the remaining victim; eviction class counters are
    tracked (`evictions_expired`, `evictions_weak`, `evictions_score`).
34. **Compaction** -- flushes dirty pages, drops resident cache, removes temp
    files, truncates the journal and rebuilds indices.
35. **Bounded 512K output ring + 1M synthetic needle benchmark** -- circular
    generated-token ring plus `wubu_kvfs_pager_bench_needle` with top-1/top-k
    scoring, payload verification, timing, tok/s and RSS telemetry.

## Public API Summary

| Area | Functions |
| --- | --- |
| Config | `wubu_kvfs_pager_default_config` |
| Integrity/geometry | `wubu_kvfs_pager_crc32c`, `wubu_kvfs_pager_poincare_dist` |
| Lifecycle | `wubu_kvfs_pager_open`, `wubu_kvfs_pager_close`, `wubu_kvfs_pager_flush`, `wubu_kvfs_pager_scan`, `wubu_kvfs_pager_recover` |
| Paged KV | `wubu_kvfs_pager_append_tokens`, `wubu_kvfs_pager_append_token`, `wubu_kvfs_pager_read_page`, `wubu_kvfs_pager_page_info` |
| Retrieval | `wubu_kvfs_pager_index_build`, `wubu_kvfs_pager_retrieve`, `wubu_kvfs_pager_index_bytes` |
| Residency | `wubu_kvfs_pager_prefetch`, `wubu_kvfs_pager_compact`, `wubu_kvfs_pager_cache_contains`, `wubu_kvfs_pager_page_resident` |
| Output/bench | `wubu_kvfs_pager_output_push`, `wubu_kvfs_pager_output_ring_count`, `wubu_kvfs_pager_output_generated`, `wubu_kvfs_pager_bench_needle`, `wubu_kvfs_pager_stats` |

## Verification

```sh
# Optimized unit test
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L \
    src/wubu_kvfs_pager.c tests/test_kvfs_pager.c -lm -o test_kvfs_pager
./test_kvfs_pager

# ASan + UBSan + LSan
gcc -std=c11 -O1 -g -fsanitize=address,undefined,leak -Wall -Wextra -Werror \
    -Iinclude -D_POSIX_C_SOURCE=200809L \
    src/wubu_kvfs_pager.c tests/test_kvfs_pager.c -lm -o test_kvfs_pager_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_kvfs_pager_san
```

`make test` and `make san` run both the existing model suite and
`tests/test_kvfs_pager.c`. A 1M-token synthetic needle run with an 8-dimensional
model, 1024-token pages, INT8 quantization, 8 resident slots and fanout-8 index
verifies top-1 retrieval and needle payload integrity while keeping resident RAM
proportional to `ram_page_budget`.
