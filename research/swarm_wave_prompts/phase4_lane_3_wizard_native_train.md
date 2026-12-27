# Phase 4 Lane 3: Wizard-Native Training Loop (Teacher Shard Projection -> Plato Absorption -> Student BPC)
Owned files (disjoint): `include/wubu_wizard_train.h` (new), `src/wubu_wizard_train.c` (new), `src/wubu_wizard_main.c` (new), `tests/test_wizard_train.c` (new), `docs/WIZARD_TRAIN.md` (new), `scripts/wubu_wizard_distill_gate.py` (new).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-wizard-train` (and new `SRCS`/`TEST_SUITES` entries for the wizard train module only); `scripts/wubu_regression_eval.sh` Gate `X` (`gate_X`, `[X]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER` entry) and `CONFIG_SPEC` keys `gate_x_*`.
Goal:
1. Add a wizard-native training loop that calls the existing `wubu_wizard_shard` loader, projects teacher tensors into the interior Poincare ball through `wubu_plato_absorb`, and runs a distillation step against a tiny synthetic teacher into a student checkpoint.
2. Provide a `wubu_wizard_train` executable (from `src/wubu_wizard_main.c`) with config/CLI-driven teacher path, student config, steps, curvature, and seed; no hardcoded geometry constants.
3. Prove the loop compounds: on a deterministic synthetic teacher, the absorbed student must improve held-out BPC versus a random-init control; `tests/test_wizard_train.c` enforces the numeric gate and leak-free san behavior.
Strict numeric failing gates (fail loudly, never warn):
- Fail if held-out `student_bpc` does not drop by at least `gate_x_min_bpc_gain` (default `0.05`) versus the random-init control after `gate_x_steps` (default `200`).
- Fail if `max_bn2 >= gate_x_bn2_max` (default `0.80`) at any step, or on any NaN/Inf.
- Fail if mean teacher-student alignment KL exceeds `gate_x_max_kl` (default `0.10`) when starting from an aligned shard.
- Fail if the safetensors BF16/F16/F32 tensor round-trip error exceeds `gate_x_roundtrip_max_err` (default `1e-6` for F32 and exact for BF16/F16).
- Fail if the distilled checkpoint fails to reload byte-exactly through the existing `.wubu` loader.
Sources / graph-hop (real URLs found via `keenable`):
- One Model to Loop Them All: Elastic Latent Recurrence — https://arxiv.org/abs/2610.12582
- Hyperbolic cross-geometry distillation reference (SmolLM2 teacher -> Poincare student) — https://huggingface.co/DuoNeural/Sub-Lattice-17M-Poincare-Instruct
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch. Do not implement anything outside the owned files.
