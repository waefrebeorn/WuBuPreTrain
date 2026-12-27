# Phase 6 Gate AA/AB/AC Red-Team Audit

Audit branch: `audit/redteam-phase6` from `8a51424`.

Audited implementations:

- Gate AA: `main` / `8a51424`, `feat/phase6-l1-hyperbolic-rlvr-distill` (`a2cef76`)
- Gate AB: `feat/phase6-l2-fastgemm-hyperbolic` (`27d61f7`)
- Gate AC: `feat/phase6-l3-parquet-autoscale` (`a83b663`)

No production source, Makefile, gate script, or docket file was modified for this
audit. Branch builds and measurements were performed in isolated `/tmp`
worktrees. For the two deliberately broken-kernel probes, only the disposable
`/tmp` build copy was edited; the committed branches were left untouched.

## Claimed vs. independently measured

| Gate | Metric | Worker claim | Independent measurement | Verdict |
| --- | --- | ---: | ---: | --- |
| AA | held-out pass gain | 38.8 pp | 38.7827 pp | Reproduces, but evaluation is in-sample |
| AA | worst-mode gain | 4.1 pp | 4.1402 pp | Reproduces, same-task comparison |
| AA | max_bn2 | 0.7744 | 0.7744 | Reproduces |
| AA | shaping overhead | not stated | 5.94% (three runs: 5.91%-6.12%) | Stable, but not a held-out validation |
| AA | reported `tasks_scored` | not stated | 160 = 5 seeds x 32 tasks | Same tasks used for train and eval |
| AB | VNNI GFLOPS / scalar speedup | 3-6x | 26.37 / 4.38 = 6.02x | Reproduces only against the artificially deoptimized scalar kernel |
| AB | fair scalar speedup | not stated | 26.48 / 19.77 = 1.34x | Fails the gate's own 1.5x threshold |
| AB | ISA parity | 0 | 0 | Reproduces |
| AB | attention score error | 0 | 0 | Reproduces, but reference calls the same score helper |
| AB | attention output error / max_bn2 | not stated | 5.96e-8 / 0.99013 | Reproduces |
| AB | weight traffic ratio | <= 0.25 | 0.09375 reported; >= 0.59375 lower bound after decode | Counter omits the int8 expansion |
| AC | grows / shrinks | 1 / 1 | 1 / 1 | Reproduces |
| AC | BPC delta | -0.349 | -0.3487 | Reproduces, but compares different corpora |
| AC | runtime ratio | 1.18 | 1.824 (run 1), 1.047 (run 2) | Very noisy and threshold is 3.0 |
| AC | max_bn2 / first grow step | not stated / not stated | 0.4987 / 15 | Reproduces |
| AC | Parquet used for training | implied | offline seeded corpus; separate probe skipped | Not wired to autoscaling |

## Critic -> Defender -> Judge

| ID | Critic finding | Strongest defender argument | Judge |
| --- | --- | --- | --- |
| AA-1 | The "held-out" pass gain is measured on exactly the 32 tasks used for training. `hyper_train_run` samples `t = step % n_tasks` (`src/wubu_hyper_rl.c:614`), then evaluates the same `n_tasks` and `answers` (`src/wubu_hyper_rl.c:709`). | The 24-32 item arithmetic suite is an offline deterministic harness rather than a benchmark corpus; the metric name merely means post-training evaluation. | **CONFIRMED.** The gate and docs call it held-out, but there is no split and no unseen task. |
| AA-2 | Gate AA is not called from `wubu_fast` or the training runtime. `git grep` finds only unit tests, docs, Makefile, and the gate script. | The module exposes a public API for future integration; the lane was scoped to a module plus gate. | **CONFIRMED.** The claimed pass gain is from a standalone toy latent optimizer, not production RLVR training. |
| AA-3 | The on-policy distillation branch is absent from the measured gate run: defaults are `distill_weight = 0.0` and `teacher_probs = NULL` (`src/wubu_hyper_rl.c:453-456`). Only a standalone reward unit test runs. | Distillation is explicitly optional and its tensor helper is unit-tested, so the gate should not require a teacher. | **CONFIRMED.** Gate AA cannot support a distillation claim without a non-zero-weight teacher fixture. |
| AB-1 | `wubu_fast_hyper_scores_ref` calls the same `fastgemm_hyper_score` helper as the fast path (`src/wubu_fastgemm.c:766-795` vs `725-764`). Injecting `+1.0f` into that helper still produced `attn_score_max_err = 0` and a passing gate. | The dense output reference uses a separate softmax path, so block-online softmax regressions can still be detected. | **CONFIRMED.** The score-parity metric is tautological and cannot detect score-kernel regressions. |
| AB-2 | The scalar baseline is compiled with `optimize("O2", "no-tree-vectorize")` (`src/wubu_fastgemm.c:386-390`). Removing only that suppression raises scalar throughput to 19.77 GFLOPS and lowers speedup to 1.34x, below the 1.5x gate. | The attribute intentionally isolates explicit SIMD dispatch from compiler auto-vectorization. | **CONFIRMED.** The reported 3-6x "scalar speedup" is not a fair scalar-baseline measurement. |
| AB-3 | The traffic counter reports packed bytes plus scales only (`src/wubu_fastgemm.c:306-308`, `639`), but the same call allocates, clears, writes, and then reads an `N*Kpad` int8 decode buffer (`src/wubu_fastgemm.c:626`, `635`, `644-650`). On the gate shape that adds at least 262,144 bytes. | The counter is documented as packed-weight traffic, not total cache traffic. | **CONFIRMED.** Total weight-path traffic is at least 311,296 / 524,288 = 0.59375x fp32, contradicting the advertised 0.09375x bound. |
| AB-4 | The `wubu_fastgemm_*` and `wubu_fast_hyper_attn` APIs have no runtime caller; only `tests/test_fastgemm.c` uses them. | Public API and dedicated tests are sufficient to land a kernel before a hot-path integration. | **CONFIRMED.** Gate AB does not demonstrate a production performance effect. |
| AB-5 | `require_all_isas` checks for `scalar`, `avx2`, and `avx512` only (`scripts/wubu_fastgemm_gate.py:248-251`). The claimed `avx512_vnni` path is not required. | On a VNNI host the reported `isa_active` is `avx512_vnni`, and the observed run used it. | **CONFIRMED.** A host with AVX-512 but no VNNI can pass without executing the claimed path. |
| AC-1 | The event BPC delta is taken from training telemetry, not held-out evaluation (`scripts/wubu_parquet_autoscale.py:673-692`, `714-733`). The shrink event compares 5.5636 BPC on the random degradation corpus with 5.2149 on the original corpus, producing -0.3487 by construction. | The purpose is to show recovery after shrinking when resuming on the original distribution. | **CONFIRMED.** This is a domain-switch delta, not a held-out BPC delta for the shrink morphism. |
| AC-2 | `--mode fixture` builds synthetic events and `runtime.ratio = 1.0` without the binary; the standalone gate accepts that report (`scripts/wubu_parquet_autoscale.py:769-790`). Independently verified: the gate printed `passed=True` with no binary. | The regression runner calls live mode and requires a build, so the shipped wrapper cannot use this shortcut. | **CONFIRMED.** The gate parser itself can pass a binary-free synthetic fixture. |
| AC-3 | Every autoscaling training and validation input is generated by `write_seeded_corpus` / `write_degrade_corpus` (`scripts/wubu_parquet_autoscale.py:608-614`). The Parquet probe runs separately and its result is not fed to the policy or BPC calculation (`553-605`). | The probe honestly records offline provenance, and the offline seeded run is intentional for deterministic CI. | **CONFIRMED.** Gate AC is seeded-corpus autoscaling, not live Parquet autoscaling; an offline run passes. |
| AC-4 | Runtime ratio is dominated by startup and scheduling noise: two identical offline runs measured 1.824 and 1.047 against the claimed 1.18. The gate threshold is 3.0 (`scripts/wubu_autoscale_gate.py:238-240`). | A generous bound avoids flaky CI while still catching gross regressions. | **CONFIRMED.** The metric is too noisy for a 3.0 ceiling to be a meaningful performance gate. |
| AC-5 | Event validation only trusts `event.type` and numeric fields; it does not require `params_after > params_before` for grow or `<` for shrink (`scripts/wubu_autoscale_gate.py:89-132`). | The controller derives event types from the C binary's telemetry line, not arbitrary user input. | **CONFIRMED.** A no-op event can satisfy the grow/shrink count gate. |

## Reproduction notes

- AA built `test_hyper_rl` in the audit worktree and ran
  `python3 scripts/wubu_hyper_rl_gate.py --binary ./test_hyper_rl`.
  It passed with 38.7827 pp, 4.1402 pp, max_bn2 0.7744, and tasks_scored 160.
- AB built `test_fastgemm` in `/tmp/wubu-phase6-ab-audit` and ran
  `python3 scripts/wubu_fastgemm_gate.py --binary ./test_fastgemm`.
  It passed with 26.37 GFLOPS, 6.02x speedup, 7/7 shapes, and score error 0.
  The fair-scalar and `+1.0f` score-offset probes were run only in the
  disposable `/tmp` worktree.
- AC built `wubu_fast` in `/tmp/wubu-phase6-ac-audit`, ran the offline live
  controller twice, then ran `scripts/wubu_autoscale_gate.py`.
  Both runs passed; the runtime ratios were 1.824 and 1.047, and both produced
  grows=1, shrinks=1, max_bn2=0.4987, and BPC delta -0.3487.
  A separate `--mode fixture` run also passed the gate without the binary.

## Required repository gates

All required gates were run on the audit worktree after the audit and before
commit:

- `make clean && make -j4 all && make -j4 fast`: passed with `-Werror`, 0 warnings.
- `make -j4 test`: passed, 29/29 suites, 1450 core checks, 0 failures.
- `make -j4 san`: passed, 29/29 suites, 0 sanitizer findings and 0 failures.
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`: PASS, 30/30 gates,
  0 failed, including Gate AA.
