# Phase 20 Lane 23: Close the raw shell execve bypass

Work in /workspace/WuBuPreTrain-phase20-l23 on branch feat/phase20-l23-shell-exec-confine, starting from finished commit c3bc2c8 on feat/phase20-l19-redteam-exec-allow.

## Goal
Lane 19 fixed a shebang interpreter escape in executable launch confinement, but left a residual CONFIRMED_WEAKNESS: src/wubu_os_shell.c still calls raw execve("/bin/sh"), and the exec-allow module remains library-only until the merge train wires --exec-root/--exec-allow.

Close the raw shell exec path so a shell launch cannot bypass the executable allow list, without dropping existing shell behavior that is already authorized. If wiring into src/wubu_os_main.c would collide with the running merge train, keep the fix in the shell and exec-allow modules and document the merge-train hook. Do not claim the path is live if it is still library-only.

Measure first: show whether the shell path currently execs /bin/sh outside the allow list.

Use /home/box/.cargo/bin/keenable search and keenable fetch only if needed. Do not fabricate sources.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train merge/train-p16-p20 or the phase20-l19 worktree.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified unit + sanitizer tests and targeted gate.
- Update README.md and docs/WUBUOS_EXEC_ALLOW.md with exact findings and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
