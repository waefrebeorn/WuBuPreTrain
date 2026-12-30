# Phase 20 Lane 21: process-group signal confinement for wubuos

Work in /workspace/WuBuPreTrain-phase20-l21 on branch feat/phase20-l21-wubuos-proc-group, starting from main ba6c37d.

## Goal
Leap to the next compounding wubuos subsystem after executable launch confinement: an agent child may signal only processes in its own task process group. A signal to a process outside that group, a setpgid that joins another task's group, or a kill of pid -1 fails closed. Decisions are usable later as wizard-training traces.

Do not reimplement executable allow lists, umask ceilings, cwd confinement, or process mediation already delivered by earlier lanes. Prefer new files: include/wubu_os_proc_group.h, src/wubu_os_proc_group.c, tests/test_wubu_os_proc_group.c, scripts/wubu_os_proc_group_gate.py, docs/WUBUOS_PROC_GROUP.md. Do not edit src/wubu_os_main.c or src/wubu_main.c. If a live CLI hook is required, add a small dedicated entry and document merge-train wiring.

Before designing, research with /home/box/.cargo/bin/keenable search and keenable fetch on confining kill, killpg, and setpgid so a child cannot signal processes outside its sandbox. Do not fabricate sources.

## Rules
- Never touch main, never push, and do not merge finished unmerged commits.
- Do not touch the running merge train.
- Disjoint from lanes 18, 19, and 20.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: make -j4 all && make -j4 fast with -Werror, ./scripts/check_all_headers.sh --json, and only your new unit + sanitizer tests and targeted gate.
- Update README.md and docs/WUBUOS_PROC_GROUP.md with measured results and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
