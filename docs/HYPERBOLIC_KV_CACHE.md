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
  instead of the sliding window, advancing the slot count one per token. The
  existing window path (and the `wubu_flex_kv_cache_*` fp16 store) is
  untouched and remains the control.
- `src/wubu_gpu_kernels.cu` + `src/wubu_gpu_backend.c`: CUDA single-token
  decode kernel `wubu_hyp_kv_attend_kernel`, dispatched through
  `wubu_gpu_hyp_kv_attend_f32`. The live cache attend `wubu_hyp_kv_attend`
  gathers one head's retained entries in chronological order
  (`wubu_hyp_kv_gather`) and calls that dispatcher: the CUDA kernel runs when a
  GPU backend is active, the exact f64 dense oracle otherwise
  (`WUBU_HYP_KV_GPU_DISPATCH=1` forces the dispatch branch on a CPU-only host
  for Gate GJ). `wubu_gpu_hyp_kv_attend_calls()` counts dispatched decodes.
  - The per-slot distance is evaluated in float and the softmax normaliser
    with `expf`; the node weights and the gyromidpoint stay f64.
- `WuBuConfig` fields `hyperbolic_kv_cache`, `hyperbolic_kv_tau`,
  `hyperbolic_kv_cap` and CLI flags `--hyperbolic-kv-cache 0|1`,
  `--hyperbolic-kv-tau T`, `--hyperbolic-kv-cap N`, each accepted in both the
  space and `=N` forms.
- Checkpoint metadata: `hyperbolic_kv_cache`, `hyperbolic_kv_tau`,
  `hyperbolic_kv_cap`, `hyperbolic_kv_curv` (the curvature the cache was
  written at) are serialized by `wubu_save` and restored by `wubu_load`;
  checkpoints without these keys keep the legacy sliding-window behaviour.
- Gate GJ (`tests/test_hyp_kv.c`, `scripts/wubu_regression_eval.sh`).

## Measured (CPU, this worktree)

`./test_hyp_kv` -> `8275 passed, 0 failed`:

| metric | control | hyperbolic |
|---|---|---|
| synthetic needle_recall@4K (3 depths, fp16 cache) | 0.0000 | 1.0000 |
| synthetic needle_recall@64K (3 depths, fp16 cache) | 0.0000 | 1.0000 |
| retained KV bytes/token (2 heads x 8 d_head x K,V, f16) | 64 B | 64 B |
| latency/token at 4096 retained slots (min of 5x32) | 52.2 us | 190.1 us (**3.64x**) |
| live decode slot count after 8 tokens | - | 8 (was 1) |
| live decode dispatcher parity max abs | - | 0.000000 |
| dispatcher vs exact f64 dense oracle max abs | - | 0.00000000 |
| max_bn2 (8-step live decode step) | - | 0.17555 |

The synthetic NIAH is a cache-level retrieval check on the real fp16 cache:
needle key/value on the ball inserted at depth 0.1/0.5/0.9 among random
on-ball keys and values (radius 0.05..0.95), query is the needle key, and
recall is the retrieved value within 0.05 of the needle value. The control is
the Euclidean F16 cache over the same fp16-rounded keys and values:
`softmax(dot(q,k)/sqrt(dh))` with the weighted value average. It proves the
`softmax(-d_c/tau)` + gyromidpoint cache retrieves the exact value at 4K and
64K retained entries and that retained bytes equal the F16 control. It is
**not** a trained-LM needle recall number.

## Win threshold verdict

NOT met in this worktree:

- recall +0.05 absolute at 64K: passes only for the synthetic cache-level set;
  live-model `needle_recall@depth` is unmeasured (no trained/64K-context
  checkpoint in this slot).
- retained KV bytes <= control: equal (passes).
- latency/token <= 1.25x: **fails** (3.64x at 4K retained slots; Gate GJ
  asserts a regression ceiling of 5.0x, measured 3.64x after the float
  distance/softmax pass).
- BPC regression <= +0.005 and max_bn2 < 0.95: max_bn2 passes (0.176);
  per-domain val BPC is unmeasured here (no training allowed in this slot).

## Gate GJ checks (tests/test_hyp_kv.c)

- exact cache math, fp16 retained-byte parity with the Euclidean F16 control;
- fixed NIAH at 4K and 64K on the real fp16 cache: hyp recall asserted 1.0,
  control recall asserted 0.0, both deltas asserted >= +0.05;
- live decode: slot count advances one per token (was stuck at 1), the decode
  reaches the shared hyperbolic-KV dispatcher (`wubu_gpu_hyp_kv_attend_f32`,
  CUDA kernel when a device backend is active) once per head per token, and
  the dispatched output matches the direct cache decode;
- dispatcher vs exact f64 dense oracle parity (the CUDA kernel oracle);
- latency/token ratio vs the Euclidean F16 control asserted <= 5.0x;
- `--hyperbolic-kv-cache=1 --hyperbolic-kv-cap=17 --hyperbolic-kv-tau=0.5`
  equals-form CLI flags reach the saved checkpoint metadata.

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
