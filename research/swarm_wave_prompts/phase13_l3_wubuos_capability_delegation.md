# Phase 13 Lane 3: shrinking capability delegation for wubuos

Goal: Leap from the finished stepwise permission engine (b2ced31) and the running effect-outbox and verified-resume lanes to the next compounding wubuos subsystem: capability delegation that can only shrink. A child task may receive a subset of its parent's capabilities, never a superset, and a delegated capability cannot be widened later. Delegation decisions are recorded as wizard-training traces. Do not reimplement stepwise permissions, the effect outbox, checkpoint-resume, or the filesystem journal.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on capability delegation that only shrinks for agent operating systems. Adjacent source already found: AaOS, https://arxiv.org/abs/2612.14107 (capabilities that only shrink under delegation; the agent runs untrusted beneath a root daemon that decides every effect by deterministic rules). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase13-l3 on branch feat/phase13-l3-wubuos-capability-delegation, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (finished at 0d17afe; do not touch that worktree or main)
- phase12_l4_wizard_geodesic_blend (include/wubu_wizard_distill.h, src/wubu_wizard_distill.c, src/wubu_model.c, src/wubu_wizard_main.c)
- phase13_l1_wubuos_resume_provenance (include/wubu_os_resume.h, src/wubu_os_resume.c)
- phase13_l2_wubuos_effect_outbox (include/wubu_os_effect_outbox.h, src/wubu_os_effect_outbox.c)
- phase12_l5 step permission (include/wubu_os_step_perm.h, src/wubu_os_step_perm.c)
- finished unmerged commits b2ced31, 42b15c7, 22d60b2, 3c256af, 6e42573, 0e6e6e9, 4f2adc0, and e047b85; do not merge them

Prefer new files: include/wubu_os_cap_delegate.h, src/wubu_os_cap_delegate.c, tests/test_wubu_os_cap_delegate.c, scripts/wubu_os_cap_delegate_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, src/wubu_os_step_perm.c, src/wubu_os_fs_journal.c, src/wubu_os_shell.c, src/wubu_os_resume.c, src/wubu_os_effect_outbox.c, or wizard distill/model files. If a live CLI hook is required, add a small dedicated entry rather than rewriting those files, and document how the merge train should wire it.

Deliverables:
- Delegation that grants a child only a subset of the parent's current capabilities, rejects widening, and fails closed on a forged or tampered delegation record.
- Contract tests: subset delegation succeeds; widening rejected; grandchild cannot exceed child; revoked parent capability cannot be redelegated; tampered record rejected.
- docs/WUBUOS_CAP_DELEGATE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the launch preamble's full-regression requirement. Do not run the full 43+ gate regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted capability-delegation gate

Numeric bars: privilege_widen_accept_count == 0; forged_delegation_accept_count == 0; revoked_redelegation_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase13-l3-wubuos-capability-delegation. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
