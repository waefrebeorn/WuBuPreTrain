# Phase 20 Lane 19: Independent red-team of wubuos executable launch confinement

Work in /workspace/WuBuPreTrain-phase20-l19 on branch feat/phase20-l19-redteam-exec-allow, starting from finished commit 7c0011a on feat/phase20-l16-wubuos-exec-allow.

## Goal
Independently red-team 7c0011a. Do not trust its self-report.

Lane 16 reported executable launch confinement: anchored directory-fd view, O_NOFOLLOW component walk, explicit allow list, fail-closed denials for dot-dot, outside view, prefix-confusable siblings, symlinks, non-regular or non-executable files, and unlisted binaries, plus fexecve spawn and hash-chained traces.

Hunt for symlink or rename races between authorization and exec, allow-list prefix confusion, unwired CLI paths, and toy tests that never spawn. Inspect 7c0011a with git show. Do not edit the phase20-l16 worktree.

Use /home/box/.cargo/bin/keenable search and keenable fetch on execve symlink races and fexecve. Do not fabricate sources.

For every confirmed weakness, add a strict permanent regression test. Do not weaken any existing gate.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train.
- Do not edit src/wubu_os_main.c unless a confirmed bug is inside this lane's own files.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified unit + sanitizer tests and targeted gate.
- Update README.md and docs/DEVILS_ADVOCACY_REPORT.md with exact findings.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
