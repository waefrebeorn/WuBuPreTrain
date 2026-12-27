# NeMo SLERM Lane 3 — Hyperbolic Curator, DataDesigner, PGM-SDG, Anonymizer & UserSim (Gate AO)

Pure C11 reimplementation of the NVIDIA-NeMo data stack — `Curator`,
`DataDesigner`, `DataDesignerPlugins`, `SDG-PGMs`, `Safe-Synthesizer`,
`Anonymizer`, and `UserSim` — on the Poincaré ball `B_c^d`.

Owned files:

| File | Role |
|---|---|
| `include/wubu_nemo_data.h` | Public API: config, Poincaré geometry, text embeddings, curator, anonymizer, planner, DP synthesizer, UserSim, stream filter |
| `src/wubu_nemo_data.c` | Implementation (C11, every knob comes from `WuBuNemoConfig`) |
| `tests/test_nemo_data.c` | Gate AO anti-LARP suite with planted-failing fixtures |
| `docs/NEMO_HYPERBOLIC_DATA.md` | This document |

Wired anchors: `Makefile` (`nemo_data` suite, `src/wubu_nemo_data.c` in
`wubu` / `wubu_fast`), `src/wubu_main.c` (`--nemo-curate` streaming hook),
`scripts/wubu_regression_eval.sh` (Gate `AO`, `gate_ao_*` config keys),
`scripts/check_all_headers.sh` (header + gate manifest).

## 1. Geometry on `B_c^d`

Everything uses the same curvature-`c` Poincaré ball primitives:

- `wubu_nemo_bn2(x, d, c) = c · ‖x‖²` — interior bound check (`< max_bn2 < 1`).
- `wubu_nemo_poincare_dist(a, b, d, c, eps)` —
  `(1/√c) · arcosh(1 + 2c‖a−b‖² / ((1−c‖a‖²)(1−c‖b‖²)))`, with the denominator
  floored by `eps` for numerical stability.
- `wubu_nemo_exp0(v)` — `tanh(√c‖v‖) · v / (√c‖v‖)`.
- `wubu_nemo_log0(x)` — `atanh(√c‖x‖) · x / (√c‖x‖)`.
- `wubu_nemo_clamp(x)` — projects a point inside the configured interior bound.

No manifold constant or threshold is compiled into the module: `dim`,
`curvature`, `max_bn2`, `eps`, `embed_fill`, and every scoring/sampling knob
live in `WuBuNemoConfig` (see `wubu_nemo_config_init`).

`wubu_nemo_embed_text` hashes normalized whole tokens and character n-grams
(`feature_ngram`) into a signed `dim`-dimensional feature vector, normalizes it,
and places it on the shell `c‖x‖² = embed_fill² · max_bn2`. Case, whitespace
and punctuation edits do not change the embedding; one-word edits stay close on
the ball.

## 2. Streaming Hyperbolic Curator (`wubu_nemo_curator_*`)

`wubu_nemo_curator_push` streams one row at a time:

1. `wubu_nemo_quality_score` rejects low-quality rows below `quality_min`
   (length saturation × `(w_length + w_diversity·diversity + w_alpha·alpha)`
   minus `w_repeat·(1 − diversity)`).
2. The row is embedded and its Poincaré distance to every existing cluster
   centroid is computed.
3. `distance < dedup_threshold` → duplicate; the cluster centroid receives a
   clamped running-mean update.
4. Otherwise the row opens a new cluster (bounded by `max_clusters`) and the
   pairwise-distance statistic is updated.

`wubu_nemo_curator_finish` reports `seen`, `accepted`, `duplicates`,
`low_quality`, `clusters`, `duplicate_rate`, and `mean_pairwise_distance`.
Gate AO requires planted-fixture recall `>= 0.98` and FPR `<= 0.02`.

## 3. Context-aware PII anonymizer (`wubu_nemo_pii_scan` / `wubu_nemo_anonymize`)

Detected categories and structure-preserving tags:

| Category | Tag | Detection |
|---|---|---|
| Email | `[EMAIL]` | `local@domain.tld` with boundary validation |
| Phone | `[PHONE]` | `phone_min_digits` digits with separators, leading `+`, or phone context word |
| API key | `[KEY]` | known prefixes (`sk-`, `AKIA`, `ghp_`, `xoxb-`, …) or `api_key=` / `password:` / `token=` assignments |
| High-entropy token | `[TOKEN]` | `token_min_len` run with ≥3 character classes and entropy ≥ 3 bits/char, or ≥32-char hex |
| SSN | `[SSN]` | `ddd-dd-dddd` with digit boundaries |

Detection is mask-based (non-overlapping, priority ordered), so a single span is
never double-counted. `wubu_nemo_anonymize` rewrites spans, then **rescans its
own output** and records residual matches in `stats->leaks`; a short output
buffer returns an error instead of truncating a secret. Gate AO demands 100%
redaction and zero leaks on its planted suite.

## 4. Pluggable DataDesigner + hyperbolic PGM SDG

`wubu_nemo_designer_init(d, cfg, pgm_depth, pgm_branching)` builds a tree factor
graph with `Σ branching^level` nodes. Each node gets a deterministic anchor on
`B_c^d` (from `cfg->seed`) whose radius shrinks with depth; node weights are
`1/(1+depth)` normalized.

- `wubu_nemo_pgm_sample` draws a weighted node (tracking visits) and can emit a
  node prompt.
- `wubu_nemo_designer_step` samples a node, cycles plugins
  (`WuBuNemoDesignerPlugin.generate` / `validate`), rejects empty or invalid
  rows (incrementing `rows_rejected`), and returns the first accepted row.
- `wubu_nemo_sdg_diversity` embeds all rows, clusters them by Poincaré
  distance, and reports `rows`, `distinct`, `diversity = distinct/rows`, and
  `mean_distance`. Collapsed generators fall below `min_diversity`.

## 5. Differentially private Safe-Synthesizer

`wubu_nemo_dp_synthesize(seeds, n_seeds, cfg, out, n_out, stats)`:

1. Clamps each seed into the interior and maps it to tangent space with `log0`.
2. Adds isotropic Gaussian noise with `sigma = dp_sensitivity / dp_epsilon`.
3. Clips the tangent noise vector to L2 norm `dp_sensitivity`, so the release
   carries a bounded Riemannian sensitivity.
4. Retracts with `exp0`, clamps to the interior bound, and records the geodesic
   shift (`max_geodesic_shift`, `mean_geodesic_shift`), `clipped` count,
   `epsilon_spent = dp_epsilon · n_out`, and `sensitivity_bound`.

Because `exp0` is an isometry at the origin and the hyperbolic metric is
conformally bounded on the interior, the geodesic shift is bounded by the
hyperbolic law of cosines with tangent norms `r_seed` and
`r_seed + dp_sensitivity` (checked in Gate AO).

## 6. Population-grounded UserSim

`wubu_nemo_usersim_init(sim, cfg, n_personas, weights)` places personas on
well-separated regions of `B_c^d` (orthogonal axes while `dim` has room, seeded
random directions beyond that), normalizes the supplied weights (uniform when
`NULL`), and **fails loudly** when `usersim_min_separation` cannot be met.

`wubu_nemo_usersim_sample` draws a weighted persona, perturbs its tangent
anchor inside `usersim_region_radius`, returns a labelled text prompt plus the
sampled embedding, and stays inside `max_bn2`. `wubu_nemo_usersim_stats`
reports the minimum pairwise persona separation and the L1 distance of the
weight vector from uniform.

## 7. `wubu_fast --nemo-curate` streaming hook

`wubu_nemo_stream_filter(in, out, cfg, stats)` reads lines with `getline`,
anonymizes each line, pushes it through the curator, and writes accepted clean
lines. `wubu_fast --stream-stdin --nemo-curate` applies this filter to stdin,
prints the filter statistics, and feeds the filtered stream into
`wubu_train_stream`. Configurable flags:

```
--nemo-curate
--nemo-curate-curvature C
--nemo-curate-threshold F
--nemo-curate-quality-min F
--nemo-curate-dim D
```

## 8. Gate AO

`tests/test_nemo_data.c` prints `NEMO_DATA_GATE_JSON {...}` and fails non-zero on
any violated invariant. Planted-failing fixtures that must trip:

1. **Leaked PII** — raw planted text reports leaks and a truncated output buffer
   fails instead of leaking.
2. **Duplicate flood** — 20 identical lines collapse to 1 kept row with 19
   duplicates counted.
3. **Collapsed synthetic diversity** — constant generator output falls below
   `min_diversity`.
4. **Unsatisfiable UserSim separation** — impossible `usersim_min_separation`
   makes `wubu_nemo_usersim_init` return an error.

`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` runs Gate `AO` with
thresholds read from `CONFIG_SPEC` (`gate_ao_*`).

## Caveats

- Gate AO is wired into `src/wubu_main.c` via `--nemo-curate` on the
  `wubu_fast --stream-stdin` path; curation spills the filtered stream to a
  temporary file for `wubu_train_stream`.
- Dedup, quality, PII redaction, PGM-SDG diversity, DP synthesizer, and UserSim
  separation metrics come from deterministic internal CPU fixtures; real-corpus
  curation quality is still pending.
- Gate AO has not yet received an independent red-team audit.
