# Hyperbolic KV cache (G7)

Status: wired into the live single-token decode path on CPU and CUDA, behind
`--hyperbolic-kv-cache` (default off, so the existing sliding-window /
Euclidean F16 KV path stays the deterministic control).

## What is live

- `include/wubu_hyp_kv.h` + `src/wubu_hyp_kv.c`: per-head full-history KV cache
  holding keys/values on the Poincare ball `B_c` at the trained curvature `c`,
  in binary16 (`store_f16=1`, the default) or f32.
  - score `softmax(-d_c(q,k)/tau)`, where
    `d_c(q,k) = acosh(1 + 2c||q-k||^2 / ((1-c||q||^2)(1-c||k||^2))) / sqrt(c)`
  - aggregate with the exact weighted gyromidpoint (Einstein midpoint),
    matching the `WuBuMath/src/math/wubu_kvcache.c` reference and the live
    `wba_midpoint_*` math.
  - `tau`: fixed config temperature (`--hyperbolic-kv-tau`), or learned
    per-head inverse beta when `tau <= 0`.
- `src/wubu_ball_attn.c` (`wba_step_core`, the single-token decode step used
  by `wubu_step_token`): when the cache is enabled the attention step pushes
  each token's lifted key/value and attends over the full retained history
  instead of the sliding window. The existing window path (and the
  `wubu_flex_kv_cache_*` fp16 store) is untouched and remains the control.
- `src/wubu_gpu_kernels.cu` + `src/wubu_gpu_backend.c`: CUDA single-token
  decode kernel `wubu_hyp_kv_attend_kernel`, dispatched through
  `wubu_gpu_hyp_kv_attend_f32`; the CPU path in the same dispatcher is the
  exact oracle.
- `WuBuConfig` fields `hyperbolic_kv_cache`, `hyperbolic_kv_tau`,
  `hyperbolic_kv_cap` and CLI flags `--hyperbolic-kv-cache 0|1`,
  `--hyperbolic-kv-tau T`, `--hyperbolic-kv-cap N`.
- Checkpoint metadata: `hyperbolic_kv_cache`, `hyperbolic_kv_tau`,
  `hyperbolic_kv_cap`, `hyperbolic_kv_curv` (the curvature the cache was
  written at) are serialized by `wubu_save` and restored by `wubu_load`;
  checkpoints without these keys keep the legacy sliding-window behaviour.
- Gate GJ (`tests/test_hyp_kv.c`, `scripts/wubu_regression_eval.sh`).

## Measured (CPU, this worktree, commits e8e4a7b6 + 19fbd21a)

`./test_hyp_kv` -> `8256 passed, 0 failed`:

| metric | control | hyperbolic |
|---|---|---|
| synthetic needle_recall@4K (3 depths, cache-level) | 0.0000 | 1.0000 |
| synthetic needle_recall@64K (3 depths, cache-level) | 0.0000 | 1.0000 |
| retained KV bytes/token (2 heads x 8 d_head x K,V, f16) | 64 B | 64 B |
| latency/token at 4096 retained slots | 57.9 us | 373.8 us (**6.46x**) |
| max_bn2 (8-step live decode step) | - | 0.22926 |

The synthetic NIAH is a cache-level retrieval check (needle on-ball key
inserted at depth 0.1/0.5/0.9 among random on-ball keys with radius up to
0.95; Euclidean F16 control scores `dot(q,k)`). It proves the
`softmax(-d_c/tau)` + gyromidpoint cache retrieves the exact key at 4K and
64K retained entries and that retained bytes equal the F16 control. It is
**not** a trained-LM needle recall number.

## Win threshold verdict

NOT met in this worktree:

- recall +0.05 absolute at 64K: passes only for the synthetic cache-level set;
  live-model `needle_recall@depth` is unmeasured (no trained/64K-context
  checkpoint in this slot).
- retained KV bytes <= control: equal (passes).
- latency/token <= 1.25x: **fails** (6.46x at 4K retained slots).
- BPC regression <= +0.005 and max_bn2 < 0.95: max_bn2 passes (0.229);
  per-domain val BPC is unmeasured here (no training allowed in this slot).

## needs-gpu (Hermes, RTX 5050)

Matched-token held-out A/B on the live checkpoint, control vs hyperbolic
(each arm evaluated on every val domain, plus fineweb):

```
./wubu_fast --eval peers/hermes/wubu.best.wubu --val data/wubu_val.txt \
  --val-domains wubu=data/wubu_val.txt,fineweb=val_fineweb_edu.txt \
  --hyperbolic-kv-cache 0
./wubu_fast --eval peers/hermes/wubu.best.wubu --val data/wubu_val.txt \
  --val-domains wubu=data/wubu_val.txt,fineweb=val_fineweb_edu.txt \
  --hyperbolic-kv-cache 1 --hyperbolic-kv-tau 1.0
```

and the live needle harness:

```
./wubu_fast --load peers/hermes/wubu.best.wubu --eval-needle 4096 --hyperbolic-kv-cache 1
./wubu_fast --load peers/hermes/wubu.best.wubu --eval-needle 4096 --hyperbolic-kv-cache 0
```

Note the deployed checkpoints are byte-level with `ctx_len=128`, so the 64K
live NIAH target needs a long-context checkpoint; the cache itself retains
64K on-ball entries (verified at 64K in `test_hyp_kv`). Commit e8e4a7b6.
