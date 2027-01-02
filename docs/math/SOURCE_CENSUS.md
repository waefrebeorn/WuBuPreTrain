# Owner source census (provenance for the math gap map)

Tracked provenance for the counts quoted in [`../MATH_GAP_MAP.md`](../MATH_GAP_MAP.md).
The audit read the six owner repositories under `/workspace/wubu-sources` at the
commits below. Recompute with:

```
python3 scripts/wubu_sources_census.py --root /workspace/wubu-sources
```

## Repository snapshot

| Repo | Files | HEAD |
|---|---|---|
| `WuBu` | 45 | `3a0767805720` |
| `WuBuCore` | 138 | `631787b9c25b` |
| `WuBuHIVE` | 92 | `b97506c666e5` |
| `WuBuMath` | 925 | `31a35454bab8` |
| `wubu-nesting-gift` | 50 | `174b624b8c1f` |
| `wubu-register-stacking` | 68 | `51579e43f1e1` |

## Key counts

| Count | Value |
|---|---|
| `WuBuMath/include/*.h` public headers | 279 |
| files under `WuBuMath/src/math` | 148 |
| files under `WuBuMath/src/tests` | 191 |
| `WuBuMath/lean` `.lean` files | 14 |
| files in `WuBuMath/lean/WubuProofs` | 8 |
| files under `WuBuMath/docs` (all read) | 74 |
| top-level design/theory files in `WuBuMath/docs/theory` | 12 |
| `wubu-nesting-gift` `.lean` files | 6 |

The 12 top-level theory documents read are the files directly in
`WuBuMath/docs/theory`:
`01-foundational-philosophy.md`, `02-axiomatic-emergent-theory.md`,
`03-wubu-nesting-paper.md`, `04-spatio-temporal-findings.md`,
`AUDIT_POWERTOWER.md`, `README.md`, `WuBu Spatio-Temporal Nesting.md`,
`WuBuHypCD.tex`, `WuBu_Nesting.md`, `WuBu_Nesting.pdf`,
`power_tower_geometry.md`, `power_tower_status.md` (plus the `math_viz/` and
`papers/` subtrees counted in the 74 `WuBuMath/docs` files).

`tests/test_math_gap_map.py` checks these numbers against the census script
when the source tree is present, and fails if the tracked document invents a
count that the script cannot reproduce.
