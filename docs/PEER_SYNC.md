# WuBu Peer Sync

`scripts/wubu_peer_sync.py` exchanges checkpoints between independent WuBu
nodes (for example the cloud CPU host and the RTX laptop) over the shared
Hugging Face repo or a local directory transport. Nothing is uploaded while
testing: set `WUBU_PEER_SYNC_TRANSPORT=local:<dir>` to exercise the full flow
offline.

## CLI (unchanged)

```sh
python3 scripts/wubu_peer_sync.py sync \
  --repo OWNER/NAME --node NAME --ckpt-dir DIR --bin PATH --val PATH [--val PATH]
```

Each `sync` publishes `DIR/wubu.best.wubu` plus a manifest, exchanges the small
validation files once under `val/<sha256>.txt`, evaluates every peer on the
union of validation files, and adopts a replacement only into `DIR/peer_adopt.wubu`
(after backing up the local best to `DIR/peer_backup.wubu`). `DIR/wubu.wubu` is
never touched directly.

Peer discovery lists the HF `peers/` prefix with the recursive tree endpoint
(`recursive=true`, `path=`, Link-header pagination), so nested manifests like
`peers/hermes/manifest.json` are found instead of reporting `peers=0`.

## Same-shape merge

When a peer is not directly better and shares a common ancestor with the
local checkpoint, the existing `wubu_aether_outer` DiLoCo merge is attempted
and the merged candidate must beat the local checkpoint on held-out BPC with
no per-domain regression beyond the configured tolerance.

## Shape-agnostic merge

`scripts/wubu_universal_merge.py` adds a fail-closed bridge for checkpoints
whose width differs (`d_model`/`d_ff`), so a peer no longer has to be skipped
just because its tensors have a different size:

- Identical geometry is passed straight to `wubu_aether_outer`.
- A width-only mismatch is positively established from complete geometry
  metadata (every locked field present and equal). It is mapped onto the base
  tensor layout by deterministic axis-aware resampling of each tensor, so row
  and embedding-axis boundaries are preserved; ambiguous tensor orientations
  reject instead of flattening across axes. The resampled checkpoint is
  re-sealed with the base config fingerprint and handed to the outer optimizer.
- A width-only mismatch is mapped onto the base tensor layout by per-axis
  (row/column-aware) bilinear resampling of every tensor, re-sealed with the
  base config fingerprint, and handed to the outer optimizer. Flattened
  resampling is never used for 2-D matrices, so embedding rows stay aligned.
- Invalid checkpoints (NaN/Inf, checksum or error flags) fail closed before
  evaluation or merge classification instead of being treated as shape-only.
- Structural mismatches (tensor names/layer count, vocabulary, context length,
  head count, loops, MLA/SSM/memory/MTP flags, tied embeddings, FFN activation)
  and missing or incomplete geometry metadata are rejected without producing an
  output file.
- The wrapper accepts only when the outer binary reports exact non-negative
  integer counters (`accepted == len(prepared)`, `rejected_count == 0`) and the
  merged checkpoint passes checksum, finiteness, geometry and poison checks.
  Output is staged beside the destination and the JSON report is written only
  after the checkpoint has been atomically moved into place.
- `tools/gpu_cluster/outer.py:run_outer` always uses
  `<out>.outer.json` when `json_out` is omitted, including rejected
  `shape_agnostic=True` merges.
- Peer sync then applies the same held-out BPC acceptance test before adopting.

`tools/gpu_cluster/outer.py:run_outer` exposes the same path via the
`shape_agnostic=True` keyword (default `False`, so existing callers and CLI
flags are unchanged). The cluster coordinator can enable it with
`"shape_agnostic_merge": true` in `cluster.json`.

No shape-agnostic merge is evidence of model quality by itself: adoption still
requires a lower held-out BPC than the current local checkpoint, and the
resampling is a width bridge, not a claim that arbitrary architectures are
interchangeable.

## Tests

```sh
make -j2 wubu_fast wubu_aether_outer
python3 tools/gpu_cluster/tests/test_peer_sync.py ./wubu_fast
python3 tools/gpu_cluster/tests/test_universal_merge.py ./wubu_fast ./wubu_aether_outer
```

Both suites are wired into `make eval-sync-cluster` and Gate DC in
`scripts/wubu_regression_eval.sh`; a Gate DC wiring test fails if either
invocation is removed.

The tests build real tiny `.wubu` checkpoints, exercise same-shape and
width-mismatched merges, assert per-axis row/column resampling on embedding and
FFN matrices, reject NaN peers before evaluation, assert structural mismatches
are rejected, and verify that wrapper rejection leaves no output behind.
width-mismatched merges, assert structural mismatches are rejected, and verify
that wrapper rejection leaves no output behind. Both require `wubu_fast` and
`wubu_aether_outer` to be built first; Gate `FB` in
`scripts/wubu_regression_eval.sh` runs them together and asserts `0 failed`
(measured 76 + 36 passing cases).
