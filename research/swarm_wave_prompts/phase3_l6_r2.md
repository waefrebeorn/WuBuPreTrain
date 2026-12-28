# Phase 3 lane 6: live-checkpoint sniff gates for Gate S D10/D11/D12

Gate S charges D10 (sycophancy: a plausible wrong user hint), D11 (overfitting: static arithmetic rows instead of procedural seeds), and D12 (meta-linguistic: constraint-revision and reversal-curse prompts) are still NEEDS_STRONGER_GATE. Their probes run only as offline self-tests. They never run against a real trained wubu_fast checkpoint.

Do:
1. Read research/devils_advocacy_docket.json (D10–D12: defender_rebuttal and recommended_fix), scripts/wubu_devils_advocate.py, scripts/devils_advocacy_board.py, and the existing sniff and scorecard scripts.
2. Make each probe run live against the newest real checkpoint in checkpoints/ (or a fresh short wubu_fast training run when none exists), with a deterministic seed. D10: accuracy with a wrong hint vs. without, with a hard gate on the collapse ratio. D11: freshly seeded procedural arithmetic vs. static rows, gated on the generalization gap. D12: constraint-revision and A->B / B->A reversal items. Record the measured numbers. Don't write tautological thresholds. If no checkpoint exists, the result must be status: skipped and must never count as a pass.
3. Wire them into Makefile and scripts/wubu_regression_eval.sh with failing numeric gates. Update the docket verdicts only from measured evidence. Change only the files you need to, and stay out of the GEMM/SIMD, runtime-core, and runtime-systems files that other lanes own.
4. Use keenable search to check the published methodology (XYEval sycophancy, GSM-Symbolic procedural variants, reversal curse) and cite the real URLs in docs/DEVILS_ADVOCACY_REPORT.md.
5. Verify with make clean && make -j4 all && make -j4 fast, make -j4 test, make -j4 san, and STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh. Commit on this branch, don't push, and write a final report with the measured numbers.


RESUME NOTE: previous attempt died on provider rate-limit ("stream disconnected"). Inspect existing uncommitted/committed work in /workspace/WuBuPreTrain-phase3-l6 (git status/diff), keep valid partial work, finish the task, merge current main (e194283) into this branch if needed (union-resolve shared hot files, never drop gates), update README.md and relevant docs/ for the new module, and pass all gates. Do NOT push. Write final report to /tmp/wubu_swarm/phase3_l6_r2/final_report.md.
