# Shell merge order: average-linkage tree + Dasgupta cost

Status: WIRED (merge path, CPU and CUDA-trained checkpoints share it), default
`--shell-merge-order greedy`; the `dasgupta` arm is selectable and its
matched-token GPU A/B is queued under `## needs-gpu` in `docs/NOW.md`.

## What changed

- `include/wubu_shell_merge.h` + `src/wubu_shell_merge.c` (C11) implement:
  - distances `d_ij = 1 - clamp(sim_ij, 0, 1)` over shell activation
    similarities (geodesic CKA between shell anchor representations);
  - deterministic average-linkage (UPGMA) agglomeration with tie-break
    `(min distance, min leaf pair)` producing exactly `n - 1` internal nodes;
  - the Dasgupta cost `C(T) = sum_{i<j} sim_ij * |leaves(LCA(i,j))|`, which is
    non-negative and cheaper for a good (tight pairs merged first) tree than
    for a bad tree;
  - structure invariants (`wubu_shell_merge_invariants`): `n - 1` internal
    nodes, each leaf used once, monotone merge heights, cost >= 0;
  - tree-weighted root prototype clamped on-ball (`c * ||root||^2 < 1`);
  - a deterministic order hash of the applied novel+fused merge sequence.
- `WuBuNestCfg.merge_order` (`WUBU_SHELL_MERGE_GREEDY` default,
  `WUBU_SHELL_MERGE_DASGUPTA` selectable) is consumed by
  `src/wubu_nest_merge.c`: in the dasgupta arm, pairwise shell CKA is built
  from the candidate donor shell reps and the average-linkage tree's leaf
  ranks reorder the novel shells and fused groups before insertion.  The
  greedy arm keeps the legacy CKA sort byte-for-byte.
- `--shell-merge-order greedy|dasgupta` is parsed in `src/wubu_main.c` next to
  `--nest-wake`; the merge report prints `order: mode=... hash=... internal=...
  dasgupta_cost=...` so an A/B can verify the two arms actually differ.
- Merge is an offline host-side operation on loaded checkpoints, so the same
  code path orders shells for CPU- and CUDA-trained checkpoints; no CUDA
  kernel is involved and no model FLOPs/token or params are added.

## Deterministic gate (Gate FM)

`tests/test_wubu_shell_merge.c` (run with `make test_wubu_shell_merge`):

- two tight pairs `{0,1}` and `{2,3}` merge within pairs before across;
- exactly `n - 1` internal nodes for n=4 (3) and n=6 (5);
- Dasgupta cost `>= 0`, good tree (4.60) cheaper than the crossed bad tree
  (8.20);
- root prototype on-ball (`root_bn2 = 0.0014 < 1`);
- merge order and order hash reproducible across rebuilds;
- the invariant check rejects a corrupted tree.

## Matched-token GPU A/B (queued)

Win threshold (from the task card): merged per-domain held-out BPC improves
`>= 0.005` on at least one domain with 95% bootstrap CI > 0, no domain worse
than `+0.005`, and merge wall time `<= 1.5x` the greedy control. The
efficiency report must include per-domain BPC on `data/wubu_val.txt` and the
fixed FineWeb slice, merge time, params, resident bytes, disk footprint,
energy/token and latency/token via `scripts/wubu_efficiency_pareto.py`.
This bot does not train; the exact command is in `docs/NOW.md` under
`## needs-gpu`.
