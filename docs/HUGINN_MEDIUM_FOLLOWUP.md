# WuBu Huginn medium same-seed follow-up: mixed axes, not adopted

Commit 0314a05 recorded the tiny n=3 pilot as strict_pareto_win with `--huginn` default off,
pending larger same-seed confirmation before default adoption. This follow-up ran the ordered
larger confirmation at n_layers=12 and closes the adoption question as NOT ADOPTED.

Important measurement correction: the first n_layers=12 run used a stale `./wubu_fast` built
before 0314a05, so `--huginn` was a silent no-op and both arms were identical. After
`make wubu_fast`, the Huginn arm is active and results below are from the fresh binary.

## Same-seed medium pilot

- scale tiny, n_layers 12, seed 42, 400 steps, batch 4, workers 2, 481,612 params,
  102,400 tokens, fixed train R=4; baseline fixed training versus `--huginn` default-off arm.
- Pinned physical cores 0,2,4,6,8,10,12,14; performance governor; CPU-only; no hardware power
  counter, energy per token estimate `cpu_seconds * 15.0 W` labeled estimate.

## Held-out BPC, never pooled

| domain | baseline_fixed BPC | huginn BPC | delta |
|---|---|---|---|
| general | 4.7323 | 4.2617 | -0.4706 |
| structured | 3.5436 | 3.0022 | -0.5414 |
| code | 3.9769 | 3.2828 | -0.6941 |
| reasoning | 3.3870 | 2.6413 | -0.7457 |
| agent | 3.7153 | 3.3898 | -0.3255 |

Overall final val BPC baseline 3.9167 -> huginn 3.3453, all domains better.

## Efficiency at matched tokens/params/seed

- latency/token baseline 2.08362e-04 s -> huginn 1.76989e-04 s, x0.849.
- energy/token estimate baseline 4.875669e-03 J -> huginn 3.923792e-03 J, x0.805.
- peak RSS 65,839,104 bytes both; VRAM 0 CPU-only; disk equal preset.

## Downstream greedy-byte continuation, sample-hardened n=256

- baseline_fixed 84/256 = 32.8125%.
- huginn 2/256 = 0.78125%.
- The Huginn arm catastrophically regresses downstream greedy continuation despite better
  held-out BPC and better measured training efficiency. This is a mixed-axes result:
  base BPC improves in every domain, verifier-style downstream accuracy collapses.
- Under the efficiency law and the mixed-axes rule, an arm wins only on improved Pareto at
  matched tokens/params/seed, and never adopt on verifier alone when base capability trades.
  Report verifier accuracy, held-out BPC/PPL per domain together. This arm is therefore NOT
  ADOPTED; `--huginn` stays default off.

## Test-time loop sweep

- baseline worst BPC increase vs train R=4 over R=1..8: +0.0699 BPC, blowup false at 0.25
  threshold.
- huginn BPC flat 3.3718-3.3719 across R=1..8, worst increase 0.0000 BPC, blowup false.
- Flat fixed-point stability alone does not outweigh the downstream regression.

## Verdict

- same-seed Pareto on BPC/latency/energy alone would read strict win, but downstream
  accuracy regression makes adoption dishonest.
- Negative/mixed result kept negative; per-domain rows never pooled; thresholds unchanged.
- Tiny n=3 pilot numbers in docs/HUGINN_PILOT.md remain as recorded; this larger confirmation
  supersedes default-adoption reasoning.
