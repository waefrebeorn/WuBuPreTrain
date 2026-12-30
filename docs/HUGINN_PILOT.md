# WuBu Huginn fixed-point loop-training same-seed pilot

Source: Spin Transformer paper section 7.3 Eq. (7.7) and protocol. Draft notice:
conceptual LLM-generated working paper; every paper number is an unreproduced claim
until this local same-seed gate agrees.

## Mapping to WuBuPreTrain's looped model

- WuBu looped schedule for n_layers >= 3: layer 0 = prelude, layers 1..L-2 = shared
  core applied R times, layer L-1 = untied coda.
- Opt-in `--huginn` (default off) replaces fixed-depth training with the four-part
  protocol: time-homogeneous gamma_m/gamma_a/lambda_anc injection at every core
  cycle, optional stationary SO(d_head) bridge (off in this pilot -> identity),
  immutable post-prelude anchor with live anchor gradients routed through the
  prelude/front-end, and r_pre ~ Unif{0..5} forward-only stop-gradient pre-loops
  followed by r_bptt = 2 full-BPTT core cycles (effective depth 2..7, fixed
  2-cycle backward graph).
- Baseline arm uses the existing WuBu loop schedule unchanged (default off).

## Config

- scale `tiny`, n_layers `3`, seed `42`, steps `200`, batch `4`, workers `2`
- fixed training loop depth R=`4`; huginn pre_max=`5`, bptt=`2`, gamma_m=`1.0`, gamma_a=`1.0`, lambda_anc=`0.25`, bridge=0 (identity)
- energy estimate: `15.0 W` assumed package power (no hardware power counter on this box)

## Unit / FD gate

- ran: `True`, passed: `True`, summary: `test_huginn: pass=1997 fail=0`

## Per-domain held-out BPC table (at trained depth R=4)

| arm | domain | BPC | PPL | delta BPC vs baseline |
| --- | --- | --- | --- | --- |
| baseline_fixed | general | 4.4830 | 22.36 | +0.0000 |
| baseline_fixed | structured | 3.3146 | 9.95 | +0.0000 |
| baseline_fixed | code | 3.6998 | 12.99 | +0.0000 |
| baseline_fixed | reasoning | 3.1752 | 9.03 | +0.0000 |
| baseline_fixed | agent | 3.6272 | 12.36 | +0.0000 |
| huginn | general | 4.4250 | 21.48 | -0.0580 |
| huginn | structured | 3.3015 | 9.86 | -0.0131 |
| huginn | code | 3.6698 | 12.73 | -0.0300 |
| huginn | reasoning | 3.1255 | 8.73 | -0.0497 |
| huginn | agent | 3.6014 | 12.14 | -0.0258 |

## Test-time loop-depth sweep R=1..8

| R | baseline BPC | baseline delta vs R=4 | huginn BPC | huginn delta vs R=4 |
| --- | --- | --- | --- | --- |
| 1 | 4.0768 | +0.3599 | 3.6959 | +0.0180 |
| 2 | 3.7359 | +0.0190 | 3.6803 | +0.0024 |
| 3 | 3.7169 | +0.0000 | 3.6772 | -0.0007 |
| 4 | 3.7169 | +0.0000 | 3.6779 | +0.0000 |
| 5 | 3.7206 | +0.0037 | 3.6781 | +0.0002 |
| 6 | 3.7208 | +0.0039 | 3.6783 | +0.0004 |
| 7 | 3.7224 | +0.0055 | 3.6784 | +0.0005 |
| 8 | 3.7221 | +0.0052 | 3.6784 | +0.0005 |

## Fixed-R blow-up and Huginn stability

- baseline blow-up present: `False` (worst increase `+0.0052` BPC)
- huginn blow-up present: `False` (worst increase `+0.0005` BPC)
- blow-up threshold: `0.25` BPC; a baseline blow-up is reported as a finding, not hidden.

## Efficiency and Pareto position at matched tokens/params/seed

| arm | params | peak RSS bytes | VRAM | disk bytes | wall s | CPU s | latency/token s | energy/token J (est) | final BPC | on frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_fixed | 145219 | 64905216 | 0 | 2196663 | 2.417 | 3.095 | 4.7204e-05 | 0.000906604 | 3.7236 | no |
| huginn | 145219 | 64905216 | 0 | 2196663 | 2.256 | 2.782 | 4.4066e-05 | 0.000815155 | 3.6732 | yes |

## Verdict

- same-seed Pareto improvement: `True`
- verdict tag: `strict_pareto_win`
- overall BPC delta vs baseline: `-0.05039999999999978` (latency x`0.9335225828319634`, energy x`0.8991301604669735`)
- gate invariants passed: `True`
- failures: `none`
- Negative same-seed results are kept as negative; per-domain rows are never pooled.
- Accuracy-only or efficiency-only headlines are not accepted under the efficiency law.
