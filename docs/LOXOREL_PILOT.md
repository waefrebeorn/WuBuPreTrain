# WuBu epsilon-Loxo-Rel same-seed causal-transport pilot

Source: Spin Transformer paper section 5.1 (draft notice: every paper number is an
unreproduced claim until this local same-seed gate agrees).

## Config

- scale `tiny`, seed `42`, steps `200`, batch `4`, workers `2`
- schedule `1-sqrt (5% warmup / 75% plateau / 20% quench to 0.05 eta_max)`
- loxorel: eps `0.001`, gamma `0.1`, eta `0.0`, omega `1.0`, beta `1.0`
- energy estimate: `15.0 W` assumed package power (no hardware power counter on this box)

## Per-domain held-out BPC table

| arm | domain | BPC | PPL | delta BPC vs baseline |
| --- | --- | --- | --- | --- |
| baseline_rope | general | 4.4568 | 21.96 | +0.0000 |
| baseline_rope | structured | 3.2899 | 9.78 | +0.0000 |
| baseline_rope | code | 3.6292 | 12.37 | +0.0000 |
| baseline_rope | reasoning | 3.1112 | 8.64 | +0.0000 |
| baseline_rope | agent | 3.7203 | 13.18 | +0.0000 |
| loxorel | general | 4.3757 | 20.76 | -0.0811 |
| loxorel | structured | 3.1951 | 9.16 | -0.0948 |
| loxorel | code | 3.5539 | 11.74 | -0.0753 |
| loxorel | reasoning | 3.0036 | 8.02 | -0.1076 |
| loxorel | agent | 3.5975 | 12.11 | -0.1228 |

## Efficiency and Pareto position at matched tokens/params/seed

| arm | params | peak RSS bytes | VRAM | disk bytes | wall s | CPU s | latency/token s | energy/token J (est) | final BPC | on frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_rope | 107842 | 64630784 | 0 | 1598389 | 1.271 | 1.370 | 2.4826e-05 | 0.000401355 | 3.6916 | yes |
| loxorel | 107842 | 64630784 | 0 | 1598389 | 2.623 | 3.523 | 5.1236e-05 | 0.0010321 | 3.5954 | yes |

## Verdict

- same-seed Pareto improvement: `False`
- verdict tag: `accuracy_gain_efficiency_loss_non_dominated`
- overall BPC delta vs baseline: `-0.09620000000000006` (latency x`2.063804076371546`, energy x`2.571548878175182`)
- gate invariants passed: `True`
- failures: `none`
## Negative same-seed results are kept as negative; per-domain rows are never pooled.
Long-context recall harness was not run in this pilot (no cheap plain-eval path).

## Streaming parity

The token-by-token path keeps a per-slot Loxo-Rel ring that starts at
`ctx_len` and grows on demand (bounded at 4096 entries) so sequences longer
than `ctx_len` match `wubu_loxorel_sequence_forward`. Its per-token step uses
`wubu_loxorel_attention_last_row_forward`, computing only the last causal row
so streaming remains O(T^2) rather than O(T^3).

