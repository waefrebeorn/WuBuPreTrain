# Checkpoint growth and all-designs resume migration

The live trainer can grow a checkpoint from weight-only tensors to
`weights + optimizer.m + optimizer.v` when saving with `--save-opt`. Two
per-layer parameter blocks (`lo_curv_router` and the nested-SSM curvature/gate
vectors) were previously counted in `n_params` and optimizer state but never
exported as named tensors. That made a grown checkpoint load its weights and
then fail the optimizer digest, and it silently re-initialized those blocks.

## What is guaranteed

- `collect_model_tensors` now exports every per-layer block that
  `compute_layout` allocates: `L<layer>.curv_router`,
  `L<layer>.ssm.nested_curv` and `L<layer>.ssm.nested_gate`, plus the allocated
  ball-flow block (`flow_w`, `flow_b`, `flow_wt`). Every saved weight has a
  matching `opt.m.*` / `opt.v.*` tensor, so the flat optimizer digest covers
  the whole `n_params` vector.
- `curv_router` and its hyperparameters are written to and restored from the
  checkpoint KV, so config round-trips without relying on preset defaults.
- A legacy checkpoint missing those named blocks still loads:
  missing tensors are newly initialized, weight tensors are all loaded, and
  the optimizer digest mismatch is reported as a warm-start warning instead
  of failing the load. Grown checkpoints written at the fixed tip round-trip
  with zero newly initialized tensors and matching optimizer digests.
- The optimizer length/digest check runs on warm-start and migration loads too.
  A changed element count resets the optimizer state with a warning; a
  right-sized optimizer whose digest does not match fails the load unless
  weight blocks were genuinely newly initialized.
- A checkpoint that predates the ball-flow block (`flow_w`, `flow_b`, `flow_wt`)
  or the per-level `L<n>.tangent_flow` blocks loads fully: those parameters are
  deterministically zero-initialized (the same forward map `wubu_init` gives —
  the flow block starts at zero and the tangent-flow MLP starts with a zero
  output projection so its map is the identity), so the strict FF/FH load
  predicate still reports `loaded=n/n, 0 newly initialized`, and the archived
  checkpoints remain loadable through `--eval`. A checkpoint that predates the
  `mobius_proj` tensor gets the zero default too (identity Möbius readout
  translation), so all-on strict loads report `0 newly initialized` for it as
  well. `collect_model_tensors` exports
  each block under one unique name; the ball-flow block is `flow_w/flow_b/
  flow_wt` only. A legacy optimizer digest that cannot match the
  zero-defaulted moments resets the optimizer instead of failing the load.
- Training resume migrates the restored config with
  `wubu_load_with_all_designs` and reloads warm-start when anything was
  disabled in the saved checkpoint. The learned nest transition and every
  other all-on design are enabled and executed on CPU and CUDA from the live
  training path.
- CLI attention overrides still apply on top of the migrated config.
- Daemon rollback preservation reserves archive paths through
  `scripts/wubu_daemon_archive.py`, which uses `tempfile.mkstemp` so two
  rollbacks in the same second cannot overwrite an earlier archive.

## Recovery of the preserved grown checkpoint

The preserved `replaced_1798743269.wubu` (step 538) can be verified on a copy
with `python3 scripts/wubu_ckpt_tool.py verify <copy>`, then loaded through
the fixed binary with `--resume <copy>`. Restoring it to the live path must
not overwrite newer live progress; if the live checkpoint step is greater
than 538, keep live and record the recovery steps in `docs/NOW.md` instead.

## Regression

`tests/test_ckpt_grow_migrate.py` (Gate FK) covers grow -> save -> reload ->
train -> save -> reload with finite loss, legacy-config -> all-on resume
migration including `nest_transition = 1`, direct tensor-name export
assertions, a stripped legacy fixture lacking the per-layer blocks
(`9` tensors absent, `3` newly initialized on restore with the optimizer digest
warning), rejection of a right-sized corrupt optimizer during migration, and
collision-safe rollback archive names.

## Pre-hops config fingerprint fallback
## Pre-hops config fingerprint fallback and live eval diagnostics

`549bebd` added `ball_hops`, `ball_hop_window`, `ball_hop_tau` and
`ball_hop_geo` to `wubu_config_fingerprint`.  Checkpoints saved before that
carry the old `cfg_hash`, so an eval-only load (no CLI override) failed closed
with `config fingerprint mismatch` (exit code 1) even though the weights were
fine.  `wubu_load_from_buffer` now also accepts the pre-hops fingerprint
(the same field list minus those four fields), mirroring the existing legacy /
pre-MLA / pre-SSM fallbacks.  `tests/test_ckpt_grow_migrate.py` pins that an
eval of a checkpoint rewritten to the pre-hops hash loads and scores.

## Pre-entail-cap config fingerprint fallback

`9e024e2` added `entail_cone_grad_cap` to the fingerprint's entail branch.
Pre-cap checkpoints with non-default `entail_cone_weight`/`aperture` now hashed
a different value and failed closed with rc `-6`.  `wubu_load_from_buffer`
now also accepts `wubu_config_fingerprint_pre_entail_cap()` (the entail branch
hashing only weight/aperture); `tests/test_entail_cone.c` rewrites a saved
checkpoint to that hash and asserts it loads.

The live deployment script `live.sh` no longer discards evaluation output: the
full eval output and exit code are kept beside each score (m_a / m_a.rc ...),
timeouts (`rc=124`) are logged as timeouts and do not mark a tip incompatible,
and a timed-out tip is skipped for 30 minutes instead of restarting training
every tick.
fine.  `wubu_load_from_buffer` now also accepts the pre-hops fingerprint (the
same field list minus those four fields), mirroring the existing legacy /
pre-MLA / pre-SSM fallbacks (`120fbea`).

The live deployment script `live.sh` no longer discards evaluation output: the
full eval output and exit code are kept beside each score (`m_a`, `m_a.rc`,
...), timeouts (`rc=124`) are logged as timeouts and do not mark a tip
incompatible, and a timed-out tip is skipped for 30 minutes instead of
restarting training every tick.  Incompatible checkpoints continue to log the
first error line and exit code.

The live checkpoint was at step 594 (grown, 378 tensors, healthy) when the fix
was deployed; it was restored from `live/archive/replaced_1798766132.wubu`
into `wubu.wubu` and `wubu.best.wubu` after backing up the step-524 files to
`wubu_step524_<ts>.wubu` / `best_step524_<ts>.wubu`.

## Pre-aux-losses config fingerprint fallback

`7fcb0f3f`, `60c08d62` and `b58ed41b` added the ball-flow, entailment-cone and
ball-infonce fields to `wubu_config_fingerprint`.  Archive checkpoints written
between the ball-hop fields joining and those auxiliary fields joining (e.g.
`live/archive/replaced_1798766611.wubu`) carry the ball-hop layout without the
auxiliary fields, so `--eval` failed closed with `config fingerprint mismatch`
even though the weights loaded fine.  `wubu_load_from_buffer` now also accepts
`wubu_config_fingerprint_pre_aux_losses` (the same field list with the
ball-hop fields but without the entailment-cone / ball-infonce / ball-flow
fields), mirroring the legacy / pre-ball-hops / pre-SSM / pre-MLA / pre-hops
fallbacks.  `tests/test_ckpt_grow_migrate.py` pins that an eval of a
checkpoint rewritten to the pre-aux-losses hash loads and scores.  No
threshold was moved: a genuinely mismatched config still returns `-6`.

## Save creates missing parent directories (Gate EG)

`wubu_save` now creates missing parent directories for its target path.  In a
clean checkout the default save path `checkpoints/wubu.wubu` has no directory
(`checkpoints/` is gitignored and only the daemon ran `mkdir -p`), so the
atomic save silently failed and the durable Hebbian ledger commit added in
`90dea431` then failed the resume run with `rc=1`.  Gate EG's
`test_migration_rejects_corrupt_right_sized_optimizer` resumes a migrated
checkpoint without `--save` and hit exactly that.  The fix is in the writer, so
every caller (default path, `--save`, dual-slot, physics-scale) gets the same
behaviour; `tests/test_ckpt_grow_migrate.py` adds
`test_save_creates_missing_parent_directories` to pin it.  Gate GK, which the
merge port added to `scripts/wubu_regression_eval.sh`, is also registered in
the `GATE_ORDER`/`SCHEDULE_ORDER` lists and the `scripts/check_all_headers.sh`
manifest so the header gate no longer reports gate drift.
