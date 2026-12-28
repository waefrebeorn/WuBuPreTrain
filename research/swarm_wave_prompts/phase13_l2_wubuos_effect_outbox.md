# Phase 13 Lane 2: irreversible-effect outbox for wubuos semantic transactions

Goal: Leap from the finished filesystem journal (42b15c7) and the running stepwise-permission and verified-resume lanes to the next compounding wubuos subsystem: an irreversible-effect outbox. Reversible local mutations may proceed in shadow state, but outward-facing irreversible effects (send, publish, external command) stay staged in an outbox until an explicit commit, and abort discards them without releasing them. The staged/committed effect records are later usable as wizard-training traces. Do not reimplement the filesystem journal, the stepwise permission engine, or checkpoint-resume.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on transactional agent runtimes that stage irreversible effects. Adjacent sources already found: AaOS, https://arxiv.org/abs/2612.14107 (transactions classify effects by whether the world can undo them and hold irreversible ones in an outbox until commit), and Cordon, https://arxiv.org/abs/2606.17573v1 (semantic transactions stage outward-facing actions in an effect outbox). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase13-l2 on branch feat/phase13-l2-wubuos-effect-outbox, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (do not touch the merge worktree or main)
- phase12_l3_wubuos_fs_journal (include/wubu_os_fs_journal.h, src/wubu_os_fs_journal.c, src/wubu_os_main.c)
- phase12_l4_wizard_geodesic_blend (include/wubu_wizard_distill.h, src/wubu_wizard_distill.c, src/wubu_model.c, src/wubu_wizard_main.c)
- phase12_l5_wubuos_step_permission (include/wubu_os_step_perm.h, src/wubu_os_step_perm.c)
- phase13_l1_wubuos_resume_provenance (include/wubu_os_resume.h, src/wubu_os_resume.c)
- finished unmerged commits 42b15c7, 22d60b2, 3c256af, 6e42573, 0e6e6e9, 4f2adc0, and e047b85; do not merge them

Prefer new files: include/wubu_os_effect_outbox.h, src/wubu_os_effect_outbox.c, tests/test_wubu_os_effect_outbox.c, scripts/wubu_os_effect_outbox_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, src/wubu_os_fs_journal.c, src/wubu_os_step_perm.c, src/wubu_os_resume.c, src/wubu_os_shell.c, or wizard distill/model files. If a live CLI hook is required, add a small dedicated entry rather than rewriting those files, and document how the merge train should wire it.

Deliverables:
- Effect outbox: classify reversible vs irreversible effects, stage irreversible ones, release them only on commit, discard them on abort, and fail closed on a torn or tampered outbox record.
- Contract tests: irreversible effect is not released before commit; abort releases nothing; commit releases exactly the staged effects once; tampered record rejected; replay of the outbox log is deterministic.
- docs/WUBUOS_EFFECT_OUTBOX.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the launch preamble's full-regression requirement. Do not run the full 43+ gate regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted effect-outbox gate

Numeric bars: premature_release_count == 0; abort_release_count == 0; duplicate_release_count == 0; tamper_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase13-l2-wubuos-effect-outbox. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
