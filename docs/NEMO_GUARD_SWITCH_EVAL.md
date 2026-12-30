# NeMo SLERM Lane 4 — Geodesic Guardrails, Switchyard Router, Lens, Trace Compass & Evaluator (Gate AP)

Pure C11 non-Euclidean SLERM counterparts for NVIDIA-NeMo's `Guardrails`, `Switchyard`,
`Evaluator`, `eval-author`, `nemo-compass`, and `Lens`, implemented in
[`include/wubu_nemo_guard_eval.h`](../include/wubu_nemo_guard_eval.h) and
[`src/wubu_nemo_guard_eval.c`](../src/wubu_nemo_guard_eval.c).

Every curvature, threshold, angular cone, pressure capacity, latency budget, cluster
radius, tolerance, and coverage target is caller-supplied configuration — there are no
baked-in manifold constants, no eligibility literals, and no versioned symbols.

## Components

| NeMo component | WuBu C11 counterpart | Entry points |
|---|---|---|
| `Guardrails` | **Geodesic Guardrails**: programmable hyperbolic radial / angular / lexical safety rails with deterministic `allow` / `block` / `rewrite` | `wubu_guard_policy_*`, `wubu_guard_subject_from_text`, `wubu_guard_evaluate`, `wubu_guard_apply_text`, `wubu_guard_check_expectation`, `wubu_nemo_generate_guarded` |
| `Switchyard` | **Multi-Shell Router**: routes each request across WuBu shell depths, loop counts, and backends by curvature-pressure fit and latency budget | `wubu_switchyard_reset`, `wubu_switchyard_add_shell`, `wubu_switchyard_route`, `wubu_switchyard_check_decision` |
| `Lens` | **Manifold Telemetry**: live JSON snapshot of `max_bn2`, per-shell curvature, effective rank, entropy, latency, step/token counters, guard counters | `wubu_lens_capture`, `wubu_lens_validate`, `wubu_lens_to_json`, `wubu_lens_write_json` |
| `nemo-compass` | **Trace Compass**: hyperbolic distance metric, feature embedding inside the ball, and deterministic medoid clustering of rollout failures | `wubu_trace_hyp_distance`, `wubu_trace_embed_features`, `wubu_trace_cluster` |
| `Evaluator` | External JSONL benchmark adapter with exact / case-insensitive / trimmed / numeric-tolerance scoring plus held-out tracking | `wubu_eval_parse_jsonl_line`, `wubu_eval_load_jsonl`, `wubu_eval_score_records` |
| `eval-author` | Coverage-gap generator (per-family, per-difficulty-bin, held-out) that emits JSONL gap manifests with suggested counts and prompts | `wubu_eval_author_scan`, `wubu_eval_author_write_jsonl` |

## Geodesic Guardrails

A `WuBuGuardPolicy` owns up to `WUBU_GUARD_MAX_RAILS` rails. Each rail has a kind, an
action, and its own configurable geometry:

- **RADIAL** — compares the subject's Poincaré geodesic radius
  `rho = (2/sqrt(ball_curvature)) * atanh(sqrt(ball_curvature) * ||x||)` against
  `max_radius`; a subject at or beyond the ball boundary (`c * ||x||² >= 1`) has
  no finite geodesic radius and always trips.
- **BN2 ceiling** — `WuBuGuardPolicy.max_bn2_ceiling` (wired from
  `--guard-max-bn2`) is an independent hard `BLOCK` evaluated whenever a subject
  supplies `max_bn2 >= max_bn2_ceiling`; it is reported with
  `rail_kind = WUBU_GUARD_RAIL_BN2_CEILING` and `rail_index = -1`, and never
  borrows a radial rail's `max_radius` as its threshold.
- **ANGULAR** — computes the angle between the subject and a caller-supplied reference
  vector; trips outside `[min_angle, max_angle]`.
- **LEXICAL** — trips on literal substring matches; `REWRITE` rails replace the pattern
  with the configured `rewrite` text, `BLOCK` rails clear the output.

Worst action wins (`BLOCK > REWRITE > ALLOW`). Identical inputs always give identical
decisions. `wubu_guard_check_expectation()` returns a non-zero code and a
`GUARD_FIXTURE_FAIL` message when a plant (for example a bypassed `enforce=false` policy)
does not match the expected action.

`wubu_nemo_generate_guarded()` runs `wubu_generate()` on a model, probes the prompt's
geometric boundary pressure, evaluates the policy against the generated continuation, and
returns the guarded text plus `WuBuGuardDecision` / `WuBuGuardReport`.

## Switchyard Multi-Shell Router

Shells are registered with depth, loops, backend, latency coefficients (base, per-loop,
per-depth, per-pressure), pressure capacity, and max context. `wubu_switchyard_route()`
filters by enabled flag, backend mask, and context capacity, then scores eligible shells
on pressure fit/overload and latency budget. When `require_within_budget` is set an
over-budget request returns `-4` with `reason="budget-exceeded"`; otherwise it returns
the lowest-latency over-budget fallback. `wubu_switchyard_check_decision()` rejects
miscalibrated decisions with a `SWITCH_FIXTURE_FAIL` message.

## Lens Manifold Telemetry

`wubu_lens_capture()` reads `max_bn2` from `wubu_probe_geometric_bn2`, per-shell
curvatures from `wubu_layer_curvature`, and computes entropy / effective rank from the
final-position softmax distribution. `wubu_lens_validate()` rejects any non-finite or
negative field before serialization, and `wubu_lens_to_json()` emits a strict JSON
document:

```json
{"schema":"wubu.lens.snapshot","max_bn2":0.246394,"shell_count":2,
 "curvature":[0.100147,0.162037],"effective_rank":227.631295,"entropy":5.427727,
 "token_latency_ms":0.051216,"step":1,"tokens_seen":128,
 "guard_blocks":0,"guard_rewrites":0,"finite":true}
```

`wubu_lens_write_json()` writes atomically to a file or stdout (`-`).

## Trace Compass

Failure points carry coordinates inside a Poincaré ball and an error code.
`wubu_trace_cluster()` embeds features via `tanh` scaling, validates that every point is
inside the configured ball (`c * ||x||^2 < 1`), assigns points to clusters under the
hyperbolic distance metric, and refines centers to medoids deterministically (sorted by
point id). Each cluster reports its centroid, count, dominant error code, and mean/max
radius.

## Evaluator + Eval-Author

The Evaluator reads external JSONL benchmarks (one object per line, `#` comments and
blank lines ignored). Required keys are `id` and `expected` (alias `answer`). Optional
keys: `family`, `prompt`, `prediction` (alias `output`), `tags`, `difficulty`, and
`held_out`. Strings are JSON-unescaped, malformed lines fail loudly, and over-capacity
loads return an error rather than silently truncating.

`wubu_eval_score_records()` supports trimmed comparison, case-insensitive matching, and
configurable numeric tolerance while tracking held-out subsets and mean score.

`wubu_eval_author_scan()` compares a dataset against configured minimums per family, per
difficulty bin, and held-out split, producing `WuBuEvalGap` records with rationales,
observed/target counts, suggested additions, and severity. `wubu_eval_author_write_jsonl()`
emits one JSON object per gap with a suggested authoring prompt.

## Live `wubu_fast` wiring

The non-interactive inference path supports:

```bash
./wubu_fast --load checkpoints/wubu.wubu --prompt "ROMEO:" --tokens 64 \
  --guardrails --guard-curvature 1.0 --guard-max-radius 0.9 --guard-max-bn2 0.9 \
  --guard-block-pattern "unsafe" --guard-rewrite-from "bad" --guard-rewrite-to "safe" \
  --lens-json obj/lens.json
```

- `--guardrails` enables the geodesic policy (exit code `2` if a `BLOCK` rail trips).
- `--lens-json PATH` captures and writes the live Lens snapshot for the same inference
  request (`-` writes to stdout).
- All policy knobs are optional; unset knobs use the documented defaults from
  `wubu_guard_policy_default()`.

## Gate AP

`scripts/wubu_regression_eval.sh` runs Gate `AP` (deps: `E`):

1. Builds and runs `test_nemo_guard_eval`, validating the
   `wubu.nemo_guard_eval_gate/1` JSON summary.
2. Trains a tiny checkpoint, then exercises `wubu_fast` with `--guardrails`,
   `--guard-rewrite-from`, `--guard-max-radius`, and `--lens-json`.
3. Requires the block probe to exit `2` and both Lens snapshots to be strict finite JSON.

All Gate AP thresholds live in `CONFIG_SPEC` (`gate_ap_*`) and are overridable from a
JSON config file, environment variables, or CLI flags. The self-test config probe covers
every key.

## Planted-failing fixtures

The unit suite asserts that the following fixtures fail loudly:

- a bypassed unsafe policy (`enforce=false` with a radial rail) → `GUARD_FIXTURE_FAIL`;
- a miscalibrated routing decision that claims to be within a 0.5 ms budget → `SWITCH_FIXTURE_FAIL`;
- a Lens snapshot with `max_bn2 = NaN` → `wubu_lens_validate` / `wubu_lens_to_json` reject it;
- an out-of-ball Trace Compass point and an invalid author config → non-zero return;
- a `max_bn2` above `WuBuGuardPolicy.max_bn2_ceiling` with zero rails → hard
  `BLOCK` (`rail_kind = WUBU_GUARD_RAIL_BN2_CEILING`), and a `max_bn2` below a
  radial rail's `max_radius` is not misread as a radius (`tests/test_nemo_guard_bn2_ceiling.c`).

## Verification

```bash
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
./scripts/check_all_headers.sh --json
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

## Caveats

- Gate AP is wired into `wubu_fast` via `--guardrails` / `--lens-json` only on
  the single-prompt inference path (not the REPL, streaming, or speculative MTP
  path).
- Guardrails / Switchyard / Evaluator / Trace Compass checks are deterministic
  unit fixtures; the live probe uses a 1-step tiny checkpoint, not the full base
  model.
- Gate AP has not yet received an independent red-team audit.
