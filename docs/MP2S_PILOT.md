# WuBu MP-2S(p=1/2) same-seed optimizer pilot

> **Update 2026-12-31 (owner order: all designs ON):** `cfg.mp2s` defaults to
> ON and now composes with the shared AdamW path: MP-2S owns the six hidden
> 2D matrices (`w_in/w_decay/w_out/w_gate/w_up/w_down`) while AdamW continues
> to update embeddings, readouts and the remaining parameters. Previously the
> flag was silently cleared unless `opt_type == MP2S`. The negative same-seed
> A/B below is kept as reported evidence, not a keep/drop gate.

Source: Spin Transformer paper section 8 (draft notice: every paper number is an
unreproduced claim until this local same-seed gate agrees).

## Config

- scale `tiny`, seed `42`, steps `200`, batch `4`, workers `2`
- schedule `1-sqrt (5% warmup / 75% plateau / 20% quench to 0.05 eta_max)`
- energy estimate: `15.0 W` assumed package power (no hardware power counter on this box)

## Per-domain held-out BPC table

| arm | domain | BPC | PPL | delta BPC vs baseline |
| --- | --- | --- | --- | --- |
| baseline_muon | general | 4.4568 | 21.96 | +0.0000 |
| baseline_muon | structured | 3.2899 | 9.78 | +0.0000 |
| baseline_muon | code | 3.6292 | 12.37 | +0.0000 |
| baseline_muon | reasoning | 3.1112 | 8.64 | +0.0000 |
| baseline_muon | agent | 3.7203 | 13.18 | +0.0000 |
| mp2s | general | 4.5485 | 23.40 | +0.0917 |
| mp2s | structured | 3.3022 | 9.86 | +0.0123 |
| mp2s | code | 3.6771 | 12.79 | +0.0479 |
| mp2s | reasoning | 3.1543 | 8.90 | +0.0431 |
| mp2s | agent | 3.7641 | 13.59 | +0.0438 |

## Efficiency and Pareto position at matched tokens/params/seed

| arm | params | peak RSS bytes | VRAM | disk bytes | wall s | CPU s | latency/token s | energy/token J (est) | final BPC | on frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_muon | 107842 | 64552960 | 0 | 1598226 | 1.229 | 1.381 | 2.4012e-05 | 0.000404553 | 3.6916 | yes |
| mp2s | 107842 | 64552960 | 0 | 1302674 | 12.050 | 12.433 | 0.000235356 | 0.0036424 | 3.7658 | no |

## Verdict

- same-seed Pareto improvement: `False`
- gate invariants passed: `True`
- failures: `none`
- Negative same-seed results are kept as negative; per-domain rows are never pooled.
