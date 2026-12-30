# Phase 12 Lane 4: geodesic teacher-logit blending for wizard distillation (catalog P0 WUBU-0601..0603)

Goal: Leap from the finished Dory2.0 mother-seed graft (4f2adc0) to the next compounding wizard-training subsystem: geodesic teacher-logit blending in the wizard distillation path. Blend teacher logits on the Poincaré ball / tangent space instead of a flat average, fail closed on missing tensors, invalid modalities, or non-finite logits, and wire the blend into the live wizard distillation CLI rather than leaving it library-only.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on geodesic / hyperbolic logit distillation and multi-teacher blending. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase12-l4 on branch feat/phase12-l4-wizard-geodesic-blend, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (do not touch the merge worktree or main)
- phase11_l3_longctx_1m (kvfs pager and wubu_main.c long-context path)
- phase12_l2_wubuos_shell_session (include/wubu_os_shell.h, src/wubu_os_shell.c)
- phase12_l3_wubuos_fs_journal (include/wubu_os_fs_journal.h)
- finished unmerged commits 3c256af, 6e42573, 0e6e6e9, and 4f2adc0; do not merge them
- do not rewrite src/wubu_wizard_shard.c or the mother-seed live graft

Prefer include/wubu_wizard_distill.h, src/wubu_wizard_distill.c, and the wizard CLI entry in src/wubu_wizard_main.c. Avoid src/wubu_main.c unless a narrow flag is required.

Deliverables:
- Config-selected geodesic teacher-logit blend, wired into live wizard distillation.
- Targeted tests: reference parity, non-finite teacher rejection, rollback restored, deterministic replay.
- docs/WIZARD_GEODESIC_BLEND.md with measured numbers, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the launch preamble's full-regression requirement. Do not run the full 43+ gate regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted wizard-distill gate

Numeric bars: teacher_agreement_gain >= 0.02; heldout_bpc_gap <= 0.03; rollback_restored == true; reference_max_rel_err <= 1e-5; determinism_diff == 0. If a bar is missed, fix it or report the measured miss honestly; do not report a loose pass.

Commit cleanly on feat/phase12-l4-wizard-geodesic-blend. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
