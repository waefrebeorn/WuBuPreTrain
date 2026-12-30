# Phase 20 Lane 16: executable launch confinement for wubuos

Work in /workspace/WuBuPreTrain-phase20-l16 on branch feat/phase20-l16-wubuos-exec-allow, starting from main ba6c37d.

## Goal
Leap to the next compounding wubuos subsystem after the umask creation-mode ceiling: an agent child may exec only an executable that is inside its allowed view and on its explicit allow list. An exec of a path outside the view, an exec through a symlink that escapes the view, or an exec of a binary not on the allow list fails closed. Decisions are usable later as wizard-training traces.

Do not reimplement cwd confinement, umask ceiling, path revalidation, namespaces, or the rooted restricted file view. Prefer new files: include/wubu_os_exec_allow.h, src/wubu_os_exec_allow.c, tests/test_wubu_os_exec_allow.c, scripts/wubu_os_exec_allow_gate.py, docs/WUBUOS_EXEC_ALLOW.md. Do not edit src/wubu_os_main.c or src/wubu_main.c. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Before designing, research with /home/box/.cargo/bin/keenable search and keenable fetch on confining execve and symlink escapes from an executable allow list. Do not fabricate sources.

## Rules
- Never touch main, never push, and do not merge finished unmerged commits.
- Do not touch the running merge train.
- Disjoint from phase20-l14 and phase20-l15.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: make -j4 all && make -j4 fast with -Werror, ./scripts/check_all_headers.sh --json, and only your new unit + sanitizer tests and targeted gate.
- Update README.md and docs/WUBUOS_EXEC_ALLOW.md with measured results and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
