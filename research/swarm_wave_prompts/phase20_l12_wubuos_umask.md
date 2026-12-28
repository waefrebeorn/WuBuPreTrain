# Phase 20 Lane 12: umask and creation-mode ceiling for wubuos

You are working in an isolated git worktree on branch feat/phase20-l12-wubuos-umask based on main (76f736d).

## Goal
Leap to the next compounding wubuos subsystem after working-directory confinement: the creation-mode ceiling of an agent child is mediated by the harness. A task may create a file or directory only with mode bits that are a subset of its allowed ceiling after the task umask is applied. A create that would leave group/other write, setuid, setgid, or sticky bits outside the ceiling fails closed. Decisions are usable later as wizard-training traces.

Do not reimplement create-mode checks already delivered by finished unmerged feat/phase19-l2-wubuos-create-mode, chmod (feat/phase19-l10-wubuos-chmod), temp create, cwd confinement, namespaces, or the rooted restricted file view. This lane is the umask / ceiling policy that those creates must consult, in new files.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on POSIX umask, open/mkdir mode masking, and sandbox policies that reject setuid creation. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Prefer new files: include/wubu_os_umask.h, src/wubu_os_umask.c, tests/test_wubu_os_umask.c, scripts/wubu_os_umask_gate.py, docs/WUBUOS_UMASK.md. Do not edit src/wubu_os_main.c, src/wubu_main.c, or other lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

## Deliverables
- Apply the task umask and reject a creation mode that exceeds the allowed ceiling, including setuid/setgid/sticky when those bits are not granted.
- Fail closed on an out-of-range mode.
- Deterministic decision trace suitable for later wizard-trace ingestion.
- docs/WUBUOS_UMASK.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

## Rules
- Never touch main, never push, and do not merge finished unmerged commits.
- Do not touch /workspace/WuBuPreTrain-merge-train-p13-p16.
- Disjoint from running lanes phase20_l1, phase20_l8, phase20_l10, and from phase20_l11.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only. Do not run the full strict regression.
  - make -j4 all && make -j4 fast with -Werror
  - ./scripts/check_all_headers.sh --json
  - only your new/modified unit + sanitizer tests and targeted gate
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
