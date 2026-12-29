# Phase 11 Lane 1 — Live Streaming Dory2.0 Mother-Seed Geodesic Grafting & Teacher Pool Integration

This lane turns the offline "mother-seed" probe into a live, streaming pipeline:
blocks of `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (OpenMDW 1.1) are pulled
out of the safetensors shards with HTTP `Range` requests, projected into WuBu's
interior Poincaré ball with **Plato's Key**, and grafted into a live `.wubu`
checkpoint — block by block, with atomic saves. Teacher embeddings from the
rotating NVIDIA NIM / OpenRouter pool (**Gate AR**) are geodesically blended
into the same embedding ball through the same interior-closure guard.

The whole flow is verified end to end: matched-budget held-out **BPC drop**,
interior closure **`max_bn2 < 0.85`**, exact `.wubu` reload, and **zero secret
leaks**.

## Architecture

```
Dory2.0 safetensors shards (HTTP Range)        Gate AR teacher/embedding pool
nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16    (3 NVIDIA + 6 OpenRouter keys)
        │                                                   │
        ▼                                                   ▼
SafetensorsStreamer (scripts/wubu_dory_live_graft.py)   poincare_exp0 ball rows
  bounded row blocks (<= block_rows rows in RAM)             │
        │                                                    │
        ▼                                                    ▼
wubu_fast --absorb-mother-seed  (atomic per block)   wubu_fast --graft-teacher-balls
        │                                                    │
        └──────────────► live .wubu checkpoint ◄──────────────┘
                                │
                                ▼
wubu_fast --graft-mother-seed  (C: WuBuShardStream + Plato's Key)
  • stream-graft blocks, max_bn2 guard
  • geodesic blend exp_s(a log_s(t)) = s ⊕ (a ⊗ ((-s) ⊕ t))
  • matched-budget control vs grafted training
  • verify BPC drop + max_bn2 < 0.85 + exact reload
                                │
                                ▼
                 docs / JSON report / Gate AU
```

## Deliverables

### 1. Bounded-memory streaming shard loader (C)

`include/wubu_wizard_shard.h`, `src/wubu_wizard_shard.c`

- `WuBuShardStream` + `wubu_shard_stream_open/next/rewind/close`.
- Streams a 2-D tensor out of a safetensors shard one row block at a time via
  the existing `wubu_shard_read_tensor_slice` (bounded `<= 16 MiB` buffer).
- `block_rows == 0` derives the largest block that fits the buffer; explicit
  values are clamped, so a multi-GB embedding table never lands in RAM.
- Returns `0` (block), `1` (end of tensor), `-1` (error); an undersized output
  buffer fails closed.

### 2. Live grafting driver (C)

`include/wubu_mother_seed_live.h`, `src/wubu_mother_seed_live.c`

| function | role |
| --- | --- |
| `wubu_mother_seed_graft_stream` | stream blocks → Plato's Key projection → `max_bn2` guard |
| `wubu_mother_seed_graft_ball_rows` | true hyperbolic geodesic blend of teacher-pool ball rows: `exp_s(α log_s(t)) = s ⊕_c (α ⊗_c ((-s) ⊕_c t))` (Möbius addition + gyrovector scaling; equidistant midpoint), clamped inside `max_norm_ratio` |
| `wubu_mother_seed_live_run` | control + student, matched-budget training, BPC drop, closure, exact reload, save |

Every knob (curvature, `max_norm_ratio`, `eps`, `bn2_max`, block size, rows,
graft alpha, LR, steps, seed, thresholds) is supplied by `WuBuMotherSeedLiveCfg`
or CLI — nothing about the manifold is baked in.

### 3. CLI wiring

```bash
# Stream-graft a safetensors embedding shard into a live .wubu checkpoint.
./wubu_fast --graft-mother-seed <shard.safetensors> \
  --graft-block-rows 64 --graft-teacher-balls <balls.safetensors> \
  --val val.txt --graft-steps 40 --graft-bn2-max 0.85 \
  --graft-min-bpc-drop 0.05 --save out.wubu

# Incremental block-by-block absorption at an explicit target row offset.
./wubu_fast --absorb-mother-seed block.safetensors \
  --load live.wubu --absorb-row-offset 64 --save live.wubu
```

### 4. End-to-end streaming driver (Python)

`scripts/wubu_dory_live_graft.py`

- `SafetensorsStreamer` — HTTP `Range` (or local) row-block streaming over the
  Dory2.0 safetensors shards; never holds more than one block in memory.
- `graft_blocks_into_checkpoint` — feeds each block to
  `wubu_fast --absorb-mother-seed --load --save --absorb-row-offset`, so the
  checkpoint evolves atomically per block.
- `run_live_graft` — invokes `wubu_fast --graft-mother-seed` (C streaming driver)
  and parses the measured `control_bpc` / `grafted_bpc` / `bpc_drop` /
  `max_bn2` / `pool_rows` metrics.
- Teacher-pool bridge — calls `wubu_teacher_pool.run_embedding_workflow`
  (Gate AR rotation + redaction), projects to the ball via `exp_0`, writes a
  `teacher.ball_rows` safetensors file, and passes it to
  `--graft-teacher-balls`. Keys are read strictly from
  `/home/box/.wubu_secrets.env` (or `WUBU_SECRETS_ENV`); every emitted string
  is redacted and leak-scanned.

```bash
# Offline, deterministic end-to-end self-test (used by Gate AU).
python3 scripts/wubu_dory_live_graft.py --self-test \
  --block-rows 64 --steps 40 --batch 4 --bn2-max 0.85 \
  --min-bpc-drop 0.05 --seed 42 --out obj/gate/dory_mother_seed_live.json

# Live: stream real Dory2.0 rows with HTTP Range, optionally query the pool.
python3 scripts/wubu_dory_live_graft.py --live --rows 64 --block-rows 32 \
  --out obj/gate/dory_mother_seed_live_real.json
```

### 5. Regression test + Gate AU

- `tests/test_mother_seed_live.c` (46 checks) — streaming iterator exactness and
  auto block sizing, stream graft closure, geodesic ball-row blend, matched-
  budget BPC drop, planted failures rejected (tight `bn2_max`, impossible drop).
- `tests/test_mother_seed_live_geodesic.c` (34 checks) — true Poincaré geodesic
  interpolation (`exp_s(α log_s(t))`): endpoint exactness, equidistant midpoint,
  triangle equality, intermediate-α parameterisation, isometric dimension lift,
  old origin-tangent regression guard, and matched warm-start control equality.
- `scripts/wubu_regression_eval.sh` Gate `AS` — runs `test_mother_seed_live`
  (parsing `MOTHER_SEED_LIVE_GATE_JSON`) and then the Python self-test,
  asserting `bpc_drop >= gate_au_min_bpc_drop`, `max_bn2 < gate_au_bn2_max`,
  `pool_rows > 0`, `secret_leaks == 0`.
- `make eval-dory-live` — standalone runner for the same checks.

## Verified results

### C streaming driver (`./test_mother_seed_live`, 46/46 checks)

```
MOTHER_SEED_LIVE_GATE_JSON {"schema":"wubu.mother_seed_live_gate/1",
  "blocks_streamed":4,"rows_grafted":256,"dim_in":64,"dim_out":64,
  "spectral_energy":1.000000,"cosine_corr_min":1.000000,
  "absorb_max_bn2":0.722500,"max_bn2":0.722500,
  "control_bpc":0.970622,"absorbed_bpc":8.192560,
  "grafted_bpc":0.824648,"bpc_drop":0.145975,
  "interior_ok":true,"bpc_drop_ok":true,"reload_exact":true,
  "finite":true,"checks_passed":46,"checks_failed":0}
```

| metric | value |
| --- | --- |
| blocks streamed | 4 (`--block-rows 64`, 256 rows) |
| rows grafted | 256 |
| spectral energy / cosine corr | 1.0000 / 1.0000 |
| interior closure `max_bn2` | 0.7225 (< 0.85) |
| control BPC → grafted BPC | 0.9706 → 0.8246 |
| held-out BPC drop | 0.1460 (≥ 0.05 gate) |
| reload | exact (`reload_exact=true`) |

### Python end-to-end self-test

```
[self-test] PASS blocks=4 rows=256 bpc_drop=0.3496 max_bn2=0.7225 passed=True
```

| metric | value |
| --- | --- |
| streaming blocks / rows | 4 / 256 |
| incremental checkpoint graft | 4 atomic blocks, 256 rows, max_bn2 0.7225 |
| teacher-pool ball rows grafted | 6 (dim 24, pool max_bn2 0.81) |
| control BPC → grafted BPC | 1.4964 → 1.1468 |
| held-out BPC drop | 0.3496 (≥ 0.05 gate) |
| interior closure `max_bn2` | 0.7225 (< 0.85) |
| secret leaks | 0 |

### Live Dory2.0 HTTP-Range probe (2026-12-27)

```
python3 scripts/wubu_dory_live_graft.py --live --rows 64 --block-rows 32
```

```
[live] PASS rows=64 blocks=2 bpc_drop=0.018 max_bn2=0.7225
```

| metric | value |
| --- | --- |
| repo / tensor | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` / `model.embed_tokens.weight` |
| streamed shape | `[64, 3072]` BF16 (393216 bytes) |
| HTTP requests / bytes | 5 / 503589 |
| blocks / rows | 2 / 64 |
| spectral energy / cosine corr | 1.0000 / 1.0000 |
| interior closure `max_bn2` | 0.7225 (< 0.85) |
| reload | exact |

The live teacher-pool path (`--live --use-pool`) reads keys strictly from
`/home/box/.wubu_secrets.env`, rotates across the NVIDIA/OpenRouter ring, and
redacts every emitted string. When the configured embedding model is not
served by the account (e.g. HTTP 410 end-of-life), the driver records a
redacted `pool_error` and continues without leaking credentials.

### Geodesic ball-row blend correctness (`exp_s ∘ log_s`)

The teacher-pool ball-row graft now interpolates along the true curvature-c
Poincaré geodesic `exp_s(α log_s(t)) = s ⊕_c (α ⊗_c ((-s) ⊕_c t))` using Möbius
addition and gyrovector scaling. The previous origin-tangent blend
`exp_0((1-α)log_0(s) + α log_0(t))` only equals the geodesic when `s`, `t`, and
`0` are collinear. The matched-budget control now also starts from
`warm_start_path` when supplied, so `control_bpc - grafted_bpc` measures the
graft rather than a warm-start mismatch.

`tests/test_mother_seed_live_geodesic.c` fixture `s=(0.45,0.10,-0.05)`,
`t=(-0.12,0.52,0.15)`, `c=1`, `α=0.5`:

```
MOTHER_SEED_GEODESIC_JSON {"schema":"wubu.mother_seed_live_geodesic/1",
  "d_st":1.759530404,"geodesic_midpoint_dist":0.879765196,
  "origin_tangent_midpoint_dist":0.893126579,
  "checks_passed":34,"checks_failed":0}
```

| metric | value |
| --- | --- |
| `d(s, t)` | 1.759530 |
| geodesic midpoint `d(s, mid)` | 0.879765 (exactly `0.5·d(s,t)`) |
| old origin-tangent midpoint `d(s, mid)` | 0.893127 (fails equidistance) |

## Honest caveats

- The C gate and Python self-test use a deterministic synthetic corpus and a
  tiny 2-layer `d=64` student. The BPC drop is a real held-out measurement for
  that fixture, not a quality claim about a full-size Dory2.0 student.
- The live HTTP-Range probe streams a small `[64, 3072]` slice and reports a
  much smaller drop (`0.018`) than the 40-step self-test (`0.1460` C /
  `0.3496` Python). It proves the `Range` streaming path and closure, not the
  full-scale training benefit.
- The live teacher-pool branch depends on the account's current embedding-model
  availability; a pool error is reported redacted and does not abort the C
  streaming path.
- The `--live` command requires network access to Hugging Face; the
  `--self-test` and Gate AU paths are fully offline.

## Gates

```bash
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
make -j4 test
make -j4 san
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```
