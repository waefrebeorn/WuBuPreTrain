# Shared Poincare geodesic vocabulary decoding

Experiment card: `research/math_cards.json` -> `geodesic-shared-decoding` (goal G1).
Source idea: RiLM, *Parameter-Efficient Language Modeling via Geodesic Decoding*
(arXiv:2609.10305): decode by negative squared geodesic distance between the
state and the shared vocabulary points, removing the separate output matrix.

## Implementation

`--geodesic-decode` replaces the separate `lm_head` matrix with a shared table
of Poincare vocabulary points. With curvature `c > 0` (config `--geodesic-curv`,
default `0` = learned layer-0 curvature):

```
h_t   = exp_0^c(xf_t / sqrt(D))        (RMS-scaled hidden state after ln_f)
e_w   = exp_0^c(emb_w)                 (shared token-embedding row)
z_t,w = -d_c(h_t, e_w)^2 / tau + lm_b[w]
tau   = exp(clamp(log_tau, log(tau_min), log(tau_max)))   (learned, positive)
```

Numerical guards: `A = 1 - c|h|^2` and `B = 1 - c|e|^2` are clamped at 1e-12,
`squared distance` is clamped at `--geodesic-max-dist2` (default 4096), the
softmax temperature is clamped to `[--geodesic-tau-min, --geodesic-tau-max]`
(default 0.05, 50) and `delta <= 0` pairs get zero distance gradient.

Config / CLI (all serialised in the checkpoint KV block):

| flag | default | meaning |
|---|---|---|
| `--geodesic-decode` | off | enable the shared geodesic readout |
| `--geodesic-curv C` | 0 | readout curvature; 0 uses the learned layer-0 curvature |
| `--geodesic-tau F` | 1.0 | initial tau for the learned log-temperature |
| `--geodesic-tau-min F` | 0.05 | lower clamp for tau |
| `--geodesic-tau-max F` | 50.0 | upper clamp for tau |
| `--geodesic-max-dist2 F` | 4096 | squared geodesic distance clamp |

When enabled the `lm_head` matrix is not allocated (the shared embedding rows
are the vocabulary points); a single scalar `geo_tau` is added instead. The
matched control is `--tie-embeddings` (tied Euclidean readout), so the two arms
differ by the single log-tau parameter.

### Analytic gradients

For `z = -d^2/tau`:

* `dL/dd = dz * (-2d/tau)` and `dL/dlog_tau = dz * d^2 / tau`.
* Through the distance: `cr = 4c*inv/(AB)`, `cx = 2c*delta*inv/A`,
  `cy = 2c*delta*inv/B`, `inv = dL_dd/(sqrt(c)*sinh_b)` with
  `sinh_b = sqrt(delta*(delta+2))`, matching `wubu_poincare_dist_bwd`.
* Through the exponential map: `fast_exp_map_zero_bwd_sc` for both the hidden
  state and every vocabulary row (the map is linear in the upstream gradient,
  so the `1/sqrt(D)` hidden scaling is folded into the backward).
* Clamped logits (`d^2 > max_dist2`) contribute zero gradient.

## Wiring

* CPU trainer and eval: `seq_forward_backward_impl` in `src/wubu_model.c`
  (forward logits, softmax-CE buffer, backward LM head).
* Live decode: `wubu_step_token` (main and contrastive mid logits).
* CUDA trainer: `wubu_t_geo_logits_kernel` / `wubu_t_geo_logits_bwd_kernel`
  in `src/wubu_gpu_kernels.cu`, selected when `tr->geo_on`.
* Layout / save / load: `compute_layout`, `wubu_tensor_dir`, checkpoint KVs
  (`geodesic_decode`, `geodesic_curv`, `geodesic_tau_*`, `geodesic_max_dist2`),
  grow-width/grow-depth and physics-scale copies.
* Registry: gate `geodesic_decode` in `Makefile` `TEST_SUITES`
  (`tests/test_geodesic_decode.c`).

## Verification

```bash
make -j2 wubu-fast
./scripts/check_all_headers.sh
# unit tests (layout, bounded logits, finite-difference gradients, clamp):
#   tests/test_geodesic_decode.c -> 18 checks, 0 failures
```

The unit test verifies the layout (+1 scalar vs the tied control), the bounded
logit range, finite-difference agreement for `geo_tau`, shared embedding rows
and `ln_f`, and zero tau gradient in the clamped regime.

## Matched-token A/B

Protocol (scripts/wubu_geodesic_decode_ab.py): identical seed, corpus, step
count, batch, ctx, lr and initialisation for both arms; 1000 steps x 16 batch
x 128 ctx = 2,048,000 tokens per seed; seeds 42/43/44; `--scale base`
(4L, d=128, H=16, ff=256, ctx=128). Control: `--tie-embeddings`. Evaluation on
`data/wubu_val.txt` and the fixed FineWeb slice `data/val_fineweb_edu.txt`
plus the other per-domain val files, with the efficiency ledger from
`scripts/wubu_efficiency_pareto.py`. CPU run (no CUDA device in this slot);
the CUDA kernels are implemented and selected by `tr->geo_on` but were not
compiled/run here (`nvcc` absent).

Overall held-out BPC (concatenated val):

| seed | control (tied Euclid) | geodesic | delta (geo - ctrl) |
|---|---:|---:|---:|
| 42 | 2.2015 | 2.2118 | +0.0103 |
| 43 | 2.2020 | 2.2094 | +0.0074 |
| 44 | 2.2012 | 2.2084 | +0.0072 |

Mean paired delta **+0.0083 BPC** (worse), 95% CI [0.0040, 0.0126]; CI upper
bound > 0 -> does **not** clear the win threshold (mean <= -0.015, CI upper < 0).

Per-domain BPC (mean over 3 seeds, delta = geodesic - control):

| domain | control | geodesic | mean delta | worst seed delta |
|---|---:|---:|---:|---:|
| wubu | 2.2127 | 2.2209 | +0.0082 | +0.0162 |
| fineweb | 3.0155 | 3.0350 | +0.0195 | +0.0421 |
| code | 1.9692 | 1.9808 | +0.0115 | +0.0225 |
| literature | 2.2358 | 2.2457 | +0.0099 | +0.0151 |
| plato | 2.0936 | 2.1009 | +0.0073 | +0.0108 |
| shakespeare | 2.5167 | 2.5261 | +0.0094 | +0.0119 |

No domain improves on average; FineWeb is the worst (+0.0421 at seed 43).
`max_bn2` = 0.748 / 0.742 / 0.747 (control) vs 0.745 / 0.755 / 0.752
(geodesic): all < 0.95.

Efficiency ledger (`scripts/wubu_efficiency_pareto.py measure`, seed 42):

| metric | control | geodesic |
|---|---:|---:|
| params | 627,076 | 627,077 |
| held-out val_bpc | 2.2015 | 2.2118 |
| resident bytes | 22.97 MB | 23.29 MB |
| energy per token (est.) | 6.59e-3 J | 7.58e-3 J |
| latency per token (median) | 0.56 s | 0.91 s |

Matched-parameter status holds (delta = 1 scalar), but geodesic is dominated
on accuracy and energy, and latency is not better: **not a Pareto win**.

## Verdict

Landed **disabled** (`geodesic_decode` default 0). The opt-in path, analytic
gradients, config/CLI wiring and CUDA kernels stay in the tree; the honest
result is a consistent small regression (+0.0083 BPC at matched tokens and
params on CPU, 3 seeds), so the separate readout is retained by default.

Checkpoint compatibility: saves persist `geodesic_decode` and its scalar
settings, while legacy checkpoints without the marker infer the layout from
`geo_tau` and the absence of `lm_head`; strict load reports `122/122`.
