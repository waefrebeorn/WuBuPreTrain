# Phase 13 Lane 1: verified checkpoint-resume and provenance replay for wubuos wizard traces

Goal: Leap from the finished 1M-context lane (22d60b2) and the running wubuos journal / stepwise-permission lanes to the next compounding subsystem: a verified checkpoint-resume plus provenance replay. A resumed wubuos task must verify the checkpoint it loads (hash chain, owner, and step bounds) and fail closed on a forged, torn, or cross-task record. The same provenance log is exported as replayable wizard-training traces. Do not reimplement the shell session manager, the filesystem journal, or the stepwise permission engine.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on agent checkpoint/resume integrity and provenance replay. Relevant adjacent sources already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (resume must verify what it loads; write-ahead log and rollback), and OS-Wizard, https://arxiv.org/html/2610.33907v2 (checkpoint and revisit pivotal states for trajectory collection). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase13-l1 on branch feat/phase13-l1-wubuos-resume-provenance, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (do not touch the merge worktree or main)
- phase12_l3_wubuos_fs_journal (include/wubu_os_fs_journal.h, src/wubu_os_fs_journal.c, src/wubu_os_main.c)
- phase12_l4_wizard_geodesic_blend (include/wubu_wizard_distill.h, src/wubu_wizard_distill.c, src/wubu_model.c)
- phase12_l5_wubuos_step_permission (include/wubu_os_step_perm.h, src/wubu_os_step_perm.c)
- phase12_l2 shell session (include/wubu_os_shell.h, src/wubu_os_shell.c)
- finished unmerged commits 22d60b2, 3c256af, 6e42573, 0e6e6e9, 4f2adc0, and e047b85; do not merge them

Prefer new files: include/wubu_os_resume.h, src/wubu_os_resume.c, tests/test_wubu_os_resume.c, scripts/wubu_os_resume_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, src/wubu_kvfs_pager.c, src/wubu_os_shell.c, src/wubu_os_fs_journal.c, src/wubu_os_step_perm.c, or wizard distill/model files. If a live CLI hook is required, add a small dedicated entry rather than rewriting those files, and document how the merge train should wire it.

Deliverables:
- Verified resume: load a checkpoint only if its hash chain, owner, and step bounds match; reject forged, torn, and cross-task records.
- Provenance replay export of allow/deny and tool-step records as wizard-training traces, deterministic across replay.
- Contract tests: valid resume succeeds; forged hash rejected; torn tail rejected; cross-task resume rejected; replay is byte-identical.
- docs/WUBUOS_RESUME_PROVENANCE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the launch preamble's full-regression requirement. Do not run the full 43+ gate regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted resume/provenance gate

Numeric bars: forged_resume_accept_count == 0; torn_resume_accept_count == 0; cross_task_resume_accept_count == 0; replay_mismatch_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase13-l1-wubuos-resume-provenance. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
