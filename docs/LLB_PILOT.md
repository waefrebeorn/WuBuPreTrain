# WuBu Spin Transformer Section 4 True LLB same-seed pilot

Source: Spin Transformer paper Section 4 Eqs. (4.1)-(4.4), Proposition 1
(draft notice: conceptual LLM-generated working paper; every paper number is
an unreproduced claim until this local same-seed gate agrees).

## Config

- scale `tiny`, seed `42`, steps `200`, batch `4`, workers `2`
- schedule `1-sqrt (5% warmup / 75% plateau / 20% quench to 0.05 eta_max)`
- LLB: dt `1.0`, omega `1.0`, vtilde_max `0.4`, gamma_h `1.0`, lambda_anc `0.25`, lambda_par `0.15`, m_e2_raw `0.0`, e_cap `4.0`, q_max `0.9`, stem_r0 `0.75`
- downstream greedy-byte samples: `256` (per-domain `256`)
- energy estimate: `15.0 W` assumed package power (no hardware power counter on this box)

## Per-domain held-out BPC/PPL and verifier accuracy (never pooled)

| arm | domain | BPC | PPL | verifier acc | 95% CI | samples | delta BPC vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_llb_off | general | 4.4389 | 21.69 | 0.2305 | [0.1831, 0.2858] | 256 | +0.0000 |
| baseline_llb_off | structured | 3.2923 | 9.80 | 0.4297 | [0.3705, 0.4909] | 256 | +0.0000 |
| baseline_llb_off | code | 3.6289 | 12.37 | 0.3672 | [0.3105, 0.4278] | 256 | +0.0000 |
| baseline_llb_off | reasoning | 3.1161 | 8.67 | 0.4531 | [0.3933, 0.5143] | 256 | +0.0000 |
| baseline_llb_off | agent | 3.6003 | 12.13 | 0.3789 | [0.3217, 0.4397] | 256 | +0.0000 |
| llb | general | 4.5240 | 23.01 | 0.2188 | [0.1725, 0.2733] | 256 | +0.0851 |
| llb | structured | 3.3672 | 10.32 | 0.4102 | [0.3517, 0.4713] | 256 | +0.0749 |
| llb | code | 3.7331 | 13.30 | 0.2930 | [0.2406, 0.3515] | 256 | +0.1042 |
| llb | reasoning | 3.2451 | 9.48 | 0.4609 | [0.4009, 0.5221] | 256 | +0.1290 |
| llb | agent | 3.6708 | 12.74 | 0.3359 | [0.2809, 0.3958] | 256 | +0.0705 |

## Downstream greedy-byte accuracy (n=256)

| arm | accuracy | hits/samples | 95% Wilson CI |
| --- | --- | --- | --- |
| baseline_llb_off | 0.3555 | 91/256 | [0.2994, 0.4158] |
| llb | 0.3359 | 86/256 | [0.2809, 0.3958] |

## Efficiency and Pareto position at matched tokens/params/seed

| arm | params | peak RSS bytes | VRAM | disk bytes | wall s | CPU s | latency/token s | energy/token J (est) | final BPC | downstream acc | on frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_llb_off | 107842 | 65196032 | 0 | 1598913 | 1.270 | 1.435 | 2.4812e-05 | 0.000420302 | 3.6694 | 0.3555 | yes |
| llb | 107842 | 65196032 | 0 | 1598913 | 1.655 | 2.024 | 3.232e-05 | 0.000592968 | 3.7723 | 0.3359 | no |

## Verdict

- same-seed Pareto improvement: `False`
- adopted: `False`
- downstream regressed: `True`
- verdict tag: `downstream_regression_mixed_axes_not_adopted`
- overall BPC delta vs baseline: `0.10289999999999999` (latency x`1.3025955182975981`, energy x`1.4108141288882756`)
- gate invariants passed: `True`
- failures: `none`
- The LLB arm is opt-in and default off; baseline behavior is unchanged.
- A downstream regression is mixed axes and never adopted.
- Negative same-seed results are kept as negative; per-domain rows are never pooled.
- Test-time loop sweep: not applicable (default model is single-pass (n_loops=1); no looped model was used).
