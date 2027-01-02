# Ball-SSM / Ball-attention layer schedule sweep

Card: `ssm-attn-layer-schedule` (`research/math_cards_nn.json`), goal G1.
No new math: this uses the existing `--ssm-layers` mask (`WuBuConfig.ssm_mask`),
`--ssm-curvature` (`WuBuConfig.ssm_curvature`) and `--delta-mem`
(`WuBuConfig.delta_mem`) in the live trainer.

## Live wiring (already in place, verified)

- `cfg.ssm_mask` bit `l` selects layer `l` as a linear-time Ball-SSM layer;
  otherwise the layer runs Ball-attention when `attn_window > 0`
  (`src/wubu_model.c` `wubu_layer_is_ssm`, CPU forward/backward; the CUDA
  trainer reads the same mask at `src/wubu_gpu_kernels.cu`
  `wubu_cuda_ssm_layer_forward/backward` and `layer_ssm` branches).
- CLI parser `wubu_parse_ssm_layers` (`src/wubu_main.c`) accepts:
  - ratio form `S:A` -> contiguous blocks of `S` SSM layers then `A` attention layers, e.g. `3:1`, `2:2`;
  - explicit list `0,2` -> those layer indices are SSM (any interleaving);
  - bitmask `0b1010` / `0x5` / decimal.
- Default config: `ssm_mask = 0xFFFFFFFF` (Ball-SSM on every layer, all-designs-on default) and `ssm_curvature = 0` (per-layer Poincare curvature). `--ssm-layers 0` is the all-attention control.
- Important: `attn_window` defaults to 0, so the all-attention control needs
  `--attn-window W`. Passing the same `--attn-window W` to every arm holds the
  per-layer parameter layout identical across all SSM masks. The all-attention
  arm is still slightly smaller because the per-layer SSM block
  (`8*d_model + nested_balls` params per layer) is not allocated when
  `ssm_mask == 0`; at `--scale base` (4L, d=128, ff=256) that is 1,086,339
  versus 1,090,451 params (0.38%). Exact width matching is impossible with
  the 8-wide FF granularity, so the matched-parameter rule is: every schedule
  arm shares one parameter count (0.05% tolerance) and is no larger than the
  control. Use `--control-ff 264` (control 1,123,203 params, 3.0% larger) and
  width-match the DeltaNet arm with `--delta-rank 7 --delta-ff 96`
  (1,090,579 params, 0.012% vs the schedule arms).

## Measured local gate (CPU, deterministic)

`make test_ssm_schedule_mask` builds `tests/test_ssm_schedule_mask.c`
(`./test_ssm_schedule_mask`): **16 checks, 0 failed**.

- default `WuBuConfig.ssm_mask == 0xFFFFFFFF`;
- masks `0x1`, `0x3`, `0x5`, `0xFFFFFFFF` share one parameter count; mask 0 is smaller;
- contiguous (`0x3`) vs interleaved (`0x5`) and all-SSM vs single-SSM produce distinct finite losses, so the per-layer schedule is live;
- `ssm_curvature = 0.7` changes the live loss on mask `0x5` and adds no params;
- every schedule stays at `max_bn2 < 0.95` and receives non-zero gradients.

One-step live CLI smoke (scale tiny, 4 layers, seed 42, `--attn-window 64`):
all non-zero masks allocate 287,347 params and train distinct step-1 losses
(default 7.4224, `0,2` 7.4160, `0,1` 7.4402, `1,3` 7.4778); the mask-0 arm with
attention off is 219,455 params, so the A/B always passes `--attn-window`.

## GPU A/B sweep (pending on the RTX 5050)

Harness: `scripts/wubu_ssm_attn_schedule_ab.py` (fail-closed win rule,
`--self-test` 9/9). Arms, all at matched layer count, tokens and parameter
layout (`--attn-window 64`, `--control-ff 264` for the control only):

| arm | flags |
|---|---|
| `all_attention` (control) | `--ssm-layers 0 --attn-window 64 --ff 264` |
| `default_mask` | `--attn-window 64` (all-SSM) |
| `contiguous_3_1` | `--ssm-layers 3:1 --attn-window 64` |
| `contiguous_2_2` | `--ssm-layers 2:2 --attn-window 64` |
| `interleaved_1_1` | `--ssm-layers 1:1 --attn-window 64` |
| `interleaved_1_3` | `--ssm-layers 1,3 --attn-window 64` |
| `delta_memory` | `--delta-mem --delta-rank 7 --ff 96 --attn-window 64` |

Protocol: `--scale base --steps 977 --batch 64 --workers 2` (4,001,792 matched
tokens per seed), seeds 42/43/44, held-out per-domain BPC on
`data/wubu_val.txt` and FineWeb, `max_bn2`, and the
`scripts/wubu_efficiency_pareto.py` ledger (params, resident bytes, disk,
energy per token, latency per token).

Win threshold versus the all-attention control: mean paired BPC <= -0.008,
95% CI upper < 0, no domain worse than +0.008, `max_bn2 < 0.95`, identical
tokens, all schedule arms within 0.05% of one parameter count with none larger
than the control, and no Pareto regression on params, resident bytes,
latency/token or energy/token. Fail-closed; the default schedule changes only
after a clearing result. Queued with exact commands under `docs/NOW.md`
`## needs-gpu` (no RTX 5050 in this worker).
