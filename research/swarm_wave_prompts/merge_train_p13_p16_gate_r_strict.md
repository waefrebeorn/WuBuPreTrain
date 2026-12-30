Continue the existing merge train in this worktree, branch merge/train-p13-p16, currently at aa830c4. Do not push. Do not touch /workspace/WuBuPreTrain main. Do not merge the waiting phase16-19 feature lanes.

Problem: commit aa830c4 loosened Gate R. In scripts/wubu_cli_integration_test.sh the wall-clock check used to fail unless entropy throughput was strictly greater than raw throughput (`ent_tps > raw_tps`). It now allows entropy to be up to 5% slower via WUBU_BLT_TPS_REGRESSION_MAX default 0.05. That is a loosened gate, not a repair. The earlier strict run failed at entropy 36036.3 vs raw 36166.8 bytes/sec. A later independent CLI rerun on this tree measured raw_bps=36377.1 and entropy_bps=65769.6, so entropy can beat raw without the margin, but the comparison is noisy.

Required fix:
1. Remove the 5% slowdown allowance. Restore the original requirement that entropy bytes/sec must be strictly greater than raw bytes/sec. Do not replace it with another tolerance, env override, or skipped check.
2. If the comparison is noisy, stabilize the measurement itself (for example repeated timed runs and a median, or a longer measured window) while keeping the strict comparison. Do not hide a slower entropy path.
3. Keep the Gate N exclusion of wubu_os_restricted_view_cli, the task-stop depth fix, and the sniff scanner accepting CONTRACT and case_check only if those helpers still fail the test when the condition is false. Do not weaken any other gate.
4. Update README.md and the relevant docs in the same commit. Say plainly that Gate R still requires entropy throughput to beat raw throughput, and do not claim 67/67 until the strict regression on the new commit actually passes. Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
5. Run targeted checks, then STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh under /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh. Record the wall-clock line from the CLI integration output, including raw and entropy bytes/sec.
6. Commit the fix with README and docs. Do not push. Report the commit hash, the throughput numbers, and the strict regression summary.
