# Causal ELU+1 linear attention (WuBuMath `wubu_hyp_linear_attn`)

Status: `WIRED (ALL-ON default)` — CPU + CUDA trainer + single-token decode.
Source: `WuBuMath/src/nn/wubu_hyp_linear_attn.c` (ELU+1 kernel feature map).

## What it is

A drop-in replacement for the causal windowed ball-attention core on selected
layers. Per head `h` and causal position `t` (`s <= t`):

```
phi(x) = elu(x) + 1 = (x > 0) ? x + 1 : exp(x)
KV_t   = sum_{s<=t} phi(k_s) outer v_s        (d_head x d_head)
Z_t    = sum_{s<=t} phi(k_s)                  (d_head)
y_t    = (KV_t^T phi(q_t)) / (phi(q_t) . Z_t + eps)
```

It is `O(T * D * d_head)` (no `T x T` matrix) and keeps the full causal
history, so it is a fixed-state linear-attention path rather than a sliding
window. The feature map is the ELU+1 kernel from Hypformer.

## Wiring

- Config: `WuBuConfig.linear_attn_mask` (bit `l` selects layer `l`), CLI
  `--linear-attn-mask <spec>` uses the same parser as `--ssm-layers`
  (`0` = off, `1` = layer 0, `0x..`/`0b..` = bitmask, `a:b` = periodic block).
  Default in `wubu_preset()` is `0xFFFFFFFF` (ALL-ON owner order).
- CPU: `wuba_forward_core` / `wba_backward_core` in `src/wubu_ball_attn.c` branch
  to `src/wubu_linear_attn.c` when `cfg->linear_attn` is set (the same
  projections, RMSNorm, residual and `w_o` contract as ball attention).
- Analytic backward: a forward state pass accumulates `dq`; a reverse state
  pass accumulates `dk`/`dv` through `phi'(x) = 1` for `x > 0` and `exp(x)`
  otherwise (`O(T d^2)` time, `O(d^2)` state, no `T x T` materialization).
- Decode: `WuBuBallAttnSlotState` carries the `[H*DH*DH]` KV and `[H*DH]`
  normalizer state; `wubu_ball_attn_step` advances the same recurrence
  (`wubu_linear_attn_step`) so the live single-token path matches the
  sequence forward.
- CUDA: `wubu_t_linattn_fwd_kernel` / `wubu_t_linattn_bwd_kernel` in
  `src/wubu_gpu_kernels.cu`, dispatched from the all-on CUDA trainer when
  `linear_attn_mask` has bit `l` set (head dimension <= 64).
- Checkpoint: `linear_attn_mask` is written as a config KV and restored on
  load; the config fingerprint is unchanged so pre-existing checkpoints keep
  loading.

## Verification

`tests/test_linear_attn.c` (Gate FQ, `make test_linear_attn`) checks:
forward parity against a naive `O(T^2)` ELU+1 reference, strict causality,
analytic backward vs finite differences for `q/k/v`, full attention-layer
forward/backward FD (`x, ln, w_q/k/v/o`), recurrent single-token step parity,
and both kernels at a matched `W <= 16` attention shape contract.
Measured: `test_linear_attn: 130 passed, 0 failed`.

CPU smoke (2 steps, linear layer active):
`./wubu_fast --train /tmp/la-tiny.txt --steps 2 --batch 2 --workers 1 --d-model 16 --n-layers 1 --n-heads 2 --ff 32 --ctx-len 64 --vocab-size 256 --seed 1 --lr 0.0008 --ssm-layers 0 --attn-window 16 --linear-attn-mask 1 --save /tmp/la-test.wubu`
→ trains, checkpoint KV shows `linear_attn_mask=1`, `ssm_mask=0`,
`attn_window=16`.

## Matched-token GPU A/B (queued — needs-gpu)

Both arms: `--ssm-layers 0 --attn-window 16` (dense ball attention vs linear
attention behind `--linear-attn-mask`), matched tokens, seeds 42/43/44, at
context lengths 128 and 512, per-domain held-out BPC on `data/wubu_val.txt`
and FineWeb plus `scripts/wubu_efficiency_pareto.py`. Exact command is in
`docs/NOW.md` under `## needs-gpu`.

Win threshold: BPC delta <= +0.005 at matched context while latency/token <
0.80x, or usable context at least 2x at equal latency; otherwise reject.
BPC/A-B results are reported, not a keep/drop gate — the design stays on.
