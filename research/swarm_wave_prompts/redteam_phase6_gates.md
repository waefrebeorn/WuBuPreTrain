# Red-team lane: adversarial audit of Phase 6 gates AA / AB / AC

You are in a fresh git worktree of ~ WuBu ~ (C11) on branch `audit/redteam-phase6` from main (8a51424, which has Gate AA). Also inspect these finished, not-yet-merged branches: `feat/phase6-l2-fastgemm-hyperbolic` (27d61f7, Gate AB) and `feat/phase6-l3-parquet-autoscale` (a83b663, Gate AC). Read them with `git show` / `git diff main..<branch>`; do not merge them.

Principle: "loud is not music". Never trust self-reported numbers. Workers claimed:
- AA: held-out pass gain 38.8 pp, worst-mode gain 4.1 pp, max_bn2 0.7744
- AB: 3-6x scalar GFLOPS on avx512_vnni, parity 0, attn score err 0
- AC: grows=1, shrinks=1, BPC delta -0.349, runtime ratio 1.18

Task (Critic -> Defender -> Judge):
1. Critic: hunt for tautological or toy tests, thresholds tuned to pass, fixtures that test themselves, unwired code (functions not called from wubu_fast/runtime), parity checks comparing a kernel to itself, a timing gate dominated by noise, a "BPC delta" measured on a seeded toy corpus, and gates that pass when the binary is missing. Rebuild and re-run each gate independently (build the branches in /tmp copies when needed) and record your own measured numbers.
2. Defender: for every finding, argue the strongest rebuttal from the code.
3. Judge: rule as CONFIRMED or REJECTED with evidence (file:line, command, output).

Write ONLY these files: `research/REDTEAM_PHASE6.md` (findings table with measured vs claimed numbers) and `research/redteam_phase6_findings.json` (confirmed weaknesses, each with a proposed strict regression gate and threshold). Do not edit C sources, Makefile, gate scripts, or the docket, since those belong to other lanes. Commit with "Red-team audit of Phase 6 gates AA/AB/AC". Do NOT push. Final report: confirmed findings, with claimed vs measured numbers.
