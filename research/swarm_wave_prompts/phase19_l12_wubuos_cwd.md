# Phase 19 Lane 12: working-directory confinement for wubuos

Goal: Leap to the next compounding wubuos subsystem: the working directory of an agent child is mediated by the harness. A task may change directory only to a directory inside its own allowed view. A chdir outside the view, a chdir through a symlink that escapes the view, or a launch whose working directory is outside the view fails closed. Decisions are usable later as wizard-training traces. Do not reimplement namespaces, path revalidation, or the rooted restricted file view.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on confining chdir and fchdir so a process working directory cannot escape a sandbox root. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase19-l12 on branch feat/phase19-l12-wubuos-cwd, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16, which finished at aa830c4 and is waiting to be fast-forwarded onto main; do not touch that worktree or main
- the other new lanes launched in this wave
- finished unmerged commits 47ba1b4, 2532bc1, 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, 7e332f3, 866b28b, 5a67802, 6b36a24, 2f23219, 321103b, dafd165, 169661d, 7c8f4a8, d3483c8, 8750b35, 8d69911, and a382790; do not merge them

Prefer new files: include/wubu_os_cwd.h, src/wubu_os_cwd.c, tests/test_wubu_os_cwd.c, scripts/wubu_os_cwd_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or other lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Allow chdir only to a directory inside the caller's allowed view.
- Reject an outside directory, a symlink escape, and a launch whose cwd is outside the view.
- docs/WUBUOS_CWD.md with measured results, source URLs, and honest caveats.
- Deterministic decision trace.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the preamble instruction to run the full suite. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted cwd gate

Numeric bars: outside_cwd_accept_count == 0; symlink_escape_cwd_accept_count == 0; outside_launch_cwd_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase19-l12-wubuos-cwd. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
