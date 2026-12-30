# Phase 21 Lane 5: close the Lane 23 trap bypass and fail closed without an attached policy

Work in /workspace/WuBuPreTrain-phase21-l5 on branch feat/phase21-l5-lane23-trap-failclosed.
Start from finished Lane 23 commit f09f694 on feat/phase20-l23-shell-exec-confine. Do not start from main.

## Confirmed defect
An independent parent rerun on f09f694 attached an exec-allow policy that allowed only bin/sh, then ran the shell session API directly.

- `eval echo hi` was denied: rc=-1, denied=1, exit=126.
- `trap 'echo pwned > /tmp/wubuos_lane23_escape' EXIT` was allowed: rc=0, denied=0, exit=0.
- After the session closed, `/tmp/wubuos_lane23_escape` existed and contained `pwned`.

The denied exec builtins in `shell_exec_allow_validate()` are only `eval`, `exec`, `command`, `builtin`, `.`, and `source`. `trap` is absent, and the quoted trap payload is not parsed as shell code.

The Lane 24 audit also says an unattached implicit policy falls back to the ordinary PATH. Confirm that yourself before changing it. Do not treat the audit text as proof.

## Required fix
1. Reproduce the trap escape first and record the before result.
2. Deny `trap` and other deferred-execution builtins, or parse quoted deferred payloads as shell code. The quoted payload must not write outside the sandbox.
3. If the unattached/default policy is not fail-closed, make it fail closed rather than falling back to the full PATH. Do not break documented legacy behavior silently; if a compatibility path remains, document it as not confined.
4. Add a regression test that fails on the current trap payload and passes after the fix. Wire it into the Makefile. Do not run the full strict regression suite; run targeted build `-Werror`, the shell/exec-allow tests, and sanitizers for those tests.
5. Update README.md and the relevant exec-allow/shell docs in the same commit. Keep D10/D11/D12 and NIAH 2/4 = 50%, p = 0.2617 marked CONFIRMED_WEAKNESS.
6. Do not add seccomp, Landlock, or another sandbox wrapper.
7. Do not push. Do not commit secrets. Use timeless names.
8. Commit on the lane branch and write the final report with the before/after trap reproduction, exact test counts, and honest caveats, including whether the CLI still cannot attach `--exec-allow`.
