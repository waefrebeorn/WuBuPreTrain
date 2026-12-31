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
  `L<layer>.ssm.nested_curv` and `L<layer>.ssm.nested_gate`.
- `curv_router` and its hyperparameters are written to and restored from the
  checkpoint KV, so config round-trips without relying on preset defaults.
- A legacy checkpoint missing those named blocks still loads:
  missing tensors are newly initialized, weight tensors are all loaded, and
  the optimizer digest mismatch is reported as a warm-start warning instead
  of failing the load. Grown checkpoints written at the fixed tip round-trip
  with zero newly initialized tensors and matching optimizer digests.
- Training resume migrates the restored config with
  `wubu_config_enable_all_designs` and reloads warm-start when anything was
  disabled in the saved checkpoint. The learned nest transition and every
  other all-on design are enabled and executed on CPU and CUDA from the live
  training path.
- CLI attention overrides still apply on top of the migrated config.

## Recovery of the preserved grown checkpoint

The preserved `replaced_1798743269.wubu` (step 538) can be verified on a copy
with `python3 scripts/wubu_ckpt_tool.py verify <copy>`, then loaded through
the fixed binary with `--resume <copy>`. Restoring it to the live path must
not overwrite newer live progress; if the live checkpoint step is greater
than 538, keep live and record the recovery steps in `docs/NOW.md` instead.

## Regression

`tests/test_ckpt_grow_migrate.py` (Gate FK) covers grow -> save -> reload ->
train -> save -> reload with finite loss, and legacy-config -> all-on resume
migration including `nest_transition = 1`.
