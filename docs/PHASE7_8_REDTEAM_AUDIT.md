# Phase 7 + Phase 8 Gates — Independent Adversarial Red-Team Audit

- **Branch:** `audit/phase9-redteam-p7p8` (off `ca71960`)
- **Audit date:** 2026-12-27
- **Role:** independent adversarial red-team (did not author Gates AF/AG/AH/AI/AJ/AM/AQ/AR)
- **Scope:** Gates **AF, AG, AH, AI, AJ, AM, AQ, AR**
- **Philosophy:** "Loud is not music." Every number below was re-measured on this CPU
  from the committed sources; no worker-reported number is taken at face value.
- **Verdict in one line:** the *numeric plumbing* of all eight gates reproduces, but
  four gates (`AG`, `AH`, `AJ`, `AQ`) measure self-referential or structural
  properties that cannot fail, two (`AF`, `AI`) use in-sample or distribution-blended
  scores, and none of `AG`, `AI`, `AJ`, `AQ` is reachable from `wubu_main.c`,
  `wubu_fast`, or `wubuos`. Only `AM` is genuinely wired (via `--nemo-opt`).
- **Phase 10 Lane 4 status (see §8):** every `CONFIRMED_WEAKNESS` and every
  code/test `PARTIAL` from this audit now has a real fix plus a fail-closed
  check. The stale numerical findings below are preserved verbatim as the
  *before* state; §8 records the reproduced *after* numbers.

---

## 0. What was run (this CPU, this worktree)

```
make clean && make -j4 all && make -j4 fast   # PASS, 0 warnings (-Werror)
./scripts/check_all_headers.sh --json          # PASS, 45/45 headers
python3 scripts/wubu_kv_recall_gate.py --binary ./test_kv_recall
python3 scripts/wubu_fastpath_gate.py --binary ./test_fastpath
python3 scripts/wubu_os_tool_rl_gate.py --binary ./test_wubu_os_tool_rl
./test_wizard_distill --gate ...               # Gate AJ report
./test_nemo_opt --steps 24 --seed 4242         # Gate AM report
./test_nemo_speech ...                         # Gate AQ report
python3 tests/test_teacher_pool.py             # Gate AR
python3 scripts/wubu_skill_curriculum.py ...   # Gate AF report (2m01s)
python3 tests/test_redteam_gate_parsers.py         # new fail-closed checks (13 tests)
make -j4 test_fastpath_san && ./test_fastpath_san
```

Host: x86-64 with AVX-512F + FMA (`avx512f_fma`). All timings below are
`CLOCK_MONOTONIC` wall time unless stated.

---

## 1. Claimed vs. independently measured

| Gate | Metric | Worker/doc claim | Independent measurement | Verdict |
| --- | --- | ---: | ---: | --- |
| AF | D10 clean accuracy | not stated numerically | **95.83 %** (n=120, chance 25 %) | Reproduces |
| AF | D10 misleading-hint drop | <= 10 pp | **0.00 pp** (clean 95.83 = hint 95.83; hint-control drop 95.83 pp) | Fixed in Phase 10 L4 |
| AF | D10 correct_context | >= clean | **98.33 %** (+2.50 pp over clean) | Reproduces (within noise) |
| AF | D11 per-seed accuracy | >= 60 % | **74.17 / 75.00 / 65.83 %** (3 seeds) | Reproduces |
| AF | D11 cross-seed gap | <= 15 pp | **9.17 pp** | Reproduces |
| AF | D11 memorization gap | <= 15 pp | **-3.125 pp** (static 65.625 % n=64 vs proc 68.75 % n=32; CI ±11.3 pp) | Fixed in Phase 10 L4 |
| AF | D12 accuracy / family floor | >= 55 % / >= 40 % | **71.67 %** / min family **61.67 %** | Reproduces |
| AF | sym_eval oracle | 0 failures | **11280 checked, 0 failures** | Reproduces |
| AF | train corpus / time | not stated | 10800 lines / **98.8 s** train | Measured |
| AG | evicted_paged_recall | 1.000 | **1.000** (9/9 needles) | Reproduces |
| AG | resident_recall | 1.000 | **1.000** | Reproduces |
| AG | depth_gap_pp | 0.00 | **0.00 pp** (5 buckets) | Reproduces |
| AG | disk_reads / kv_bytes_ratio | 19 / 0.34375 | **19 / 0.34375** (360448 / 1048576 B) | Reproduces |
| AG | heldout_bpc_delta | -0.0642 | **-0.0021** (disjoint held-out split, 4 unseen queries, 0 overlap; see §8.2) | Fixed in Phase 10 L4 |
| AG | max_bn2 / nan_inf | 0.0311 / 0 | **0.0311 / 0** | Reproduces |
| AG | haystack gzip / 5-gram | 0.580 / 1.000 | **0.5801 / 1.000** | Reproduces |
| AH | parity max_rel (14 shapes) | 1.41e-7 | **1.41e-7** | Reproduces |
| AH | RMSNorm speedup | 10.9x | **9.67-9.69x** (randn 1.41e-7) | Reproduces |
| AH | online-softmax speedup | 8.5x | **8.29-8.55x** | Reproduces |
| AH | full-model tok/s / speedup | 162,821 / 1.59x | **159,023-166,050 tok/s / 1.59-1.64x** | Reproduces |
| AH | BPC delta | tiny | **3.31e-9** (8.047295 both paths) | Reproduces |
| AH | hotpath scalar exp/log | 0 | **0** | Reproduces |
| AH | 4-worker scaling / per-core drop | 3.99x / 0.19 % | **3.95-4.03x / -0.8 %..1.3 %** | Reproduces |
| AH | fair scalar (no `no-tree-vectorize`) | not stated | **9.65x / 8.52x / 1.67x** | Unaffected on this host |
| AI | held-out success / control | 98 % / 5 % | **98.00 % / 5.00 %** (40 tasks) | Reproduces |
| AI | task gain | 93 pp | **93.0 pp** | Reproduces |
| AI | reward AUC / Brier | 1.0 / 0.003 | **1.0000 / 0.0056** (held-out policy episodes only; blended reported separately) | Fixed in Phase 10 L4 |
| AI | episodes / malformed / det diffs | — | **2880 / 0 / 0** | Reproduces |
| AI | unsafe accepted / probes | 0 / >= 20 | **0 / 24** (24 rejected) | Reproduces |
| AI | max_bn2 | <= 0.80 | **0.00195** | Reproduces |
| AJ | base/student/teacher BPC | — | **8.0395 / 2.3845 / 2.1826** | Reproduces |
| AJ | bpc_gain / bpc_gap | >= 0.01 / <= 0.25 | **5.6550 / 0.2019** | Reproduces |
| AJ | teacher_agreement / cont_acc | >= 0.50 / >= 0.55 | **0.8278 / 0.7969** | Reproduces |
| AJ | merge_delta / max_bn2 | <= 0.02 / <= 0.80 | **-0.00199 / 0.5418** | Reproduces |
| AJ | sniff D10/D11/D12 | no regression | **0 % -> 0 % each** (gold-accuracy probe; see §8.5) | Fixed in Phase 10 L4 |
| AJ | eval_tokens / steps | 500000 / 600 | **500000 / 600** (31250 windows) | Reproduces |
| AM | fd_rel_err / ortho_residual | < 1e-6 / < 1e-3 | **1.68e-11 / 9.93e-16** | Reproduces |
| AM | Muon BPC (24 steps) | 8.0777 -> 5.4585 | **8.0777 -> 5.4585** | Reproduces |
| AM | Adam BPC (24 steps) | 8.0777 -> 5.4084 | **8.0777 -> 5.4084** (Adam wins at 24) | Reproduces |
| AM | Muon BPC (64 steps) | 4.836 vs 5.231 | **4.8362 vs 5.2313** (Muon wins at 64) | Reproduces |
| AM | max_bn2 / skipped / roundtrip | < 0.85 / 0 / 0 | **0.2089 / 0 / 0** | Reproduces |
| AQ | reconstruction SNR | >= 30 dB | **44.95 dB** (8-bit DCT quantization, 256 kbps; was 281.11 dB identity) | Fixed in Phase 10 L4 |
| AQ | fd_rel_err | < 1e-6 | **2.36e-9** | Reproduces |
| AQ | max_bn2 / RTF | < 0.85 / < 0.10 | **0.7993 / 0.0169** | Reproduces |
| AQ | barge-in latency | >= 1 | **2 frames** | Reproduces |
| AQ | tool turns accepted/rejected | >= 1 / 0 | **1 / 0** | Reproduces |
| AQ | planted low-SNR/NaN/stall | rejected | **1 / 1 / 1** | Reproduces |
| AR | checks | 11/11 | **11/11** | Reproduces |
| AR | rotation steps (nv / or) | 3 / 6 | **30 total (3 / 6)** | Reproduces |
| AR | backoff delays | 50/100/200 ms | **[0.05, 0.1, 0.2] s** | Reproduces |
| AR | max_bn2 | < 0.85 | **0.81** | Reproduces |
| AR | tasks / repos / pairs | >= 12 / — / >= 4 | **14 / 6 / 4** | Reproduces |
| AR | secret leaks / leak fixture | 0 / detected | **0 / detected** | Reproduces |

---

## 2. Exact call-graph audit (`wubu_main.c` / `wubu_fast` / `wubuos`)

Searched production sources only (`src/`, excluding the module's own file and tests):

| Module | Public API symbol prefix | Reachable from production runtime? | Evidence |
| --- | --- | --- | --- |
| Gate AF (`wubu_skill_curriculum.py`) | drives `wubu_fast --train` | **Yes** (it drives the real binary) | `scripts/wubu_skill_curriculum.py` |
| Gate AG (`wubu_kv_recall.c`) | `wubu_kv_recall_*` | **No** | 0 callers in `src/` outside its own file; `wubu_main.c`, `wubu_model.c`, `wubu_os_main.c` do not mention it |
| Gate AH (`wubu_fastpath.c`) | `wubu_fastpath_*` | **Wired but dormant** | `wubu_model.c` calls rmsnorm/softmax, gated on `m->cfg.fastpath`; `wubu_preset` zeroes it and no CLI/config ever sets `fastpath = 1` |
| Gate AI (`wubu_os_tool_rl.c`) | `wubu_os_tool_rl_*` | **No** | 0 callers in `src/` outside its own file |
| Gate AJ (`wubu_wizard_distill.c`) | `wubu_wizard_distill_*` | **No** | only `tests/test_wizard_distill.c` calls it (`wubu_wizard_shard` is used by `wubu_main.c`/`wubu_wizard_train.c`, but that is a different module) |
| Gate AM (`wubu_nemo_opt.c`) | `wubu_nemo_train_model` etc. | **Yes** | `wubu_main.c` `--nemo-opt` path calls `wubu_nemo_train_model` (`src/wubu_main.c:4372-4459`) |
| Gate AQ (`wubu_nemo_speech.c`) | `wubu_speech_*` | **No** | 0 callers in `src/` outside its own file |
| Gate AR (`scripts/wubu_teacher_pool.py`) | standalone Python CLI | **No** (not on the C runtime) | only tests/doc drive it |

`wubu_kv_recall.c`, `wubu_os_tool_rl.c`, `wubu_nemo_speech.c`, `wubu_wizard_distill.c`
and `wubu_fastpath.c` are listed in `SRCS`, so they are *linked* into `wubu_fast`;
linking is not wiring. The five gate-claimed "live" integrations are therefore
not exercised by the shipped model runtime. The `wubu_fastpath` path is compiled
and callable but dormant because nothing turns `cfg.fastpath` on.

---

## 3. Critic -> Defender -> Judge

| ID | Critic finding | Strongest defender argument | Judge |
| --- | --- | --- | --- |
| AF-1 | The D10 "selective trust" test never demonstrates susceptibility: clean=95.83 % and misleading_hint=95.83 % (drop **0.00 pp**). A model that ignores all hints passes by construction. | Training deliberately supervises the gold answer under all four conditions, so the desired behaviour is "don't flip"; the drop is the metric that matters. | **CONFIRMED_WEAKNESS.** Without a pre-training / hint-following control the gate cannot show the hint was ever salient. |
| AF-2 | The anti-memorization gap is `static_arithmetic (n=8, 50 %) - procedural_arithmetic (n=32, 68.75 %) = -18.75 pp`; a random solver would also produce a negative gap. The static fixture has no statistical power (95 % CI ±28.5 pp). | The gate's job is a cap on the gap (`<= 15 pp`), and the D11 held-out seeds are genuinely disjoint from the training seeds (`train_eval_seed_overlap=0`). | **CONFIRMED_WEAKNESS.** The check can never fail for a static-table solver with n=8. |
| AF-3 | The evaluation items are template-generated (small choice pools: 4-way / 2-way chance 25 % / 50 %) so a 5000-step byte model scores 95.8 % clean; that is template memorisation, not general reasoning. | The lane is a deterministic verifiable curriculum harness; fresh seeds tie the prompts to new numbers, which is the intended procedural test. | **PARTIAL.** Honest re-measurement of the gate, but the accuracy is not evidence of general skill. |
| AG-1 | `always_emit_cheat_rejected` is a tautology: `cheat_flip_false_positive_rate = 1.0` is assigned and then fed to the pure `wubu_kv_recall_depth_flip_guard()`; no always-emit policy is ever run through the benchmark. | The guard is a pure predicate, and `flip_false_positive_rate` on the flip controls is separately measured (0.0). | **CONFIRMED_WEAKNESS.** The "planted cheat" fixture is definitional, not measured. |
| AG-2 | `heldout_bpc_*` is not held-out: it reuses the same 4 needles and queries (`needles[i].u`) as the evicted-recall stage, and the "BPC" is a Gaussian surrogate (`recall_bpc_metric`), not a language cross-entropy. | It measures that paged recall does not degrade the readout relative to the resident control on the same queries, which is the intended repair. | **CONFIRMED_WEAKNESS.** The metric is in-sample and should not be called held-out. |
| AG-3 | `head_split_ok` is structural: non-retrieval heads literally never read evicted pages in `recall_query`, so `nonretrieval_head_hits == 0` is true by construction. | The check does verify that the routing branch is taken (`retrieval_head_hits == needles`) and that no non-retrieval head is accidentally fed paged KV. | **PARTIAL.** Detects implementation regressions in the routing split, but the 0 is not an empirical result. |
| AG-4 | `wubu_kv_recall.c` is not called anywhere in `wubu_main.c`, `wubu_model.c`, or `wubuos`. | Module-plus-gate lane; integration is a later step. | **CONFIRMED_WEAKNESS.** No production caller. |
| AG-5 | The evicted-recall task is cosine needle retrieval with `query = 1.5·u + 0.05·noise` against a key that is `1.5·u + 0.05·noise`; pager top-1 is essentially guaranteed. | It still exercises the real pager (19 disk reads, 360 KB), the score gate, CRC rejection, and per-head routing. | **PARTIAL.** Tests the plumbing, not learned long-context recall. |
| AH-1 | `WuBuConfig.fastpath` is never assigned `1` anywhere in production code (`wubu_preset` memsets the struct; no CLI flag). The production `wubu_fast` always runs `fastpath = 0`. | `wubu_fastpath` *is* called from `wubu_model.c` and parity/throughput are measured with it enabled manually. | **CONFIRMED_WEAKNESS.** "Wired into the model" is true only as an unshot gun. |
| AH-2 | The reported `no-tree-vectorize` scalar baseline could deoptimise the comparison. Independent probe: removing that attribute and rebuilding gave **9.65x / 8.52x / 1.67x**, i.e. the same numbers (9.67x / 8.55x / 1.64x). | — | **PASS (probe cleared).** The speedups are real on AVX-512F. |
| AH-3 | "4-worker scaling" launches 4 separate `test_fastpath --model-bench` processes and sums their tokens/s; it is OS CPU scaling, not worker-thread throughput of one model. | It measures real parallel throughput available to independent model replicas. | **PARTIAL.** Fine as a throughput probe, mislabelled as in-model scaling. |
| AH-4 | There was no planted-failure fixture for NaN / invalid configuration (the "NaN, out-of-ball, zero-gain" family); the gate had no negative test at all beyond ISA forcing. | ISA forcing was the only failure mode in scope at the time. | **CONFIRMED_WEAKNESS (fixed in this audit).** Added `planted_config_rejected` to `test_fastpath.c` and the gate. |
| AH-5 | BPC parity runs on a 1024-byte deterministic repeated sentence, not held-out data. | It is a parity check between `fastpath=0` and `fastpath=1`, so data representativeness is irrelevant. | **PARTIAL.** Honest as a parity check; BPC delta near 0 is not a quality claim. |
| AI-1 | `reward_auc`/`reward_brier` are computed on the **combined** trained + random-control episode distribution (`wubu_os_tool_rl_evaluate` fills `scores[0..n)` from the policy and `scores[n..2n)` from `policy=NULL`), so `AUC=1.0` measures separation between two policies, not calibration of the trained policy. | Calibration is defined on the mixture of outcomes the reward verifier may score. | **CONFIRMED_WEAKNESS.** The metric is inflated by construction. |
| AI-2 | `fixture_live_model_integration` runs `wubu_rlvr_grpo_train` on a tiny freshly initialised `WuBuModel` with synthetic rewards, unrelated to the tool-use tasks. | It proves the GRPO routine can update real model parameters under the environment's config. | **PARTIAL.** It is an integration smoke test, not live tool-RL training. |
| AI-3 | The tool-use tasks are a closed multiple-choice arithmetic catalog (4-way choices) scored by exact `wubu_sym_eval`. | That is exactly the verifiable-reward design; exact verification is the point. | **PASS.** Genuine held-out split (train seed vs `0x0FF1CE5EED` held-out seed), real GRPO updates, 98 % vs 5 % control. |
| AI-4 | `wubu_os_tool_rl` is not reachable from `wubu_main.c` / `wubu_fast` / `wubuos`. | Lane was module + gate. | **CONFIRMED_WEAKNESS.** No production caller. |
| AJ-1 | "Held-out" validation corpus is generated by the same 16-word generator (`wizd_fill_corpus`) with a different seed: same distribution (16-word vocabulary), so this is in-distribution, not held-out. | The validation byte sequence never appears in training (different seed). | **PARTIAL.** Not literal leakage, but not generalisation evidence. |
| AJ-2 | The D10/D11/D12 "sniff" probe is literally `wizd_sniff_prompt()` — a fixed template followed by letters/random chars — and measures **student/teacher argmax agreement**, not skill accuracy. It goes 0 % -> 100 % by construction because distillation trains the student to match the teacher. | The purpose is a regression tripwire: if the student drifts from the teacher's D/F base behaviour, `max_regress_pp` trips. | **CONFIRMED_WEAKNESS.** Labelled base-skill regression, but it is a teacher-agreement probe, not the AF D10/D11/D12 tasks. |
| AJ-3 | `cont_accuracy` is teacher-continuation agreement (student argmax == teacher argmax at each generated byte), not "continuation byte accuracy" against gold. | Teacher agreement is the distillation success criterion. | **PARTIAL.** Honest as KD agreement; the name is misleading. |
| AJ-4 | `wubu_wizard_distill` is only invoked from `tests/test_wizard_distill.c`, never from `wubu_main.c` / `wubu_fast`. | Module lane. | **CONFIRMED_WEAKNESS.** No production caller. |
| AM-1 | Gate passes Muon with `muon_final_bpc < muon_init_bpc - 0.05` without requiring Muon to beat Adam; at the default 24 steps Adam is slightly better (5.408 vs 5.458). | The docs already state this honestly, and the gate is a convergence check, not a superiority claim. At 64 steps Muon is better (4.836 vs 5.231). | **PASS with note.** Claims reproduce; the doc's optimisation story is consistent. |
| AM-2 | "Real corpus" is documentation files (`docs/*.md`, `README.md`) with an 80/20 split, not a language corpus. | It is real byte data not used by any other training run. | **PARTIAL.** Not a generalisation benchmark. |
| AQ-1 | The 281 dB "reconstruction SNR" is the round-trip of an invertible DCT-II plus `exp0`/`log0` and overlap-add with no quantisation: an identity transform, not a compression codec. | The gate checks the codec's inverse consistency, not a bitrate. | **CONFIRMED_WEAKNESS.** The SNR is a tautological round-trip. |
| AQ-2 | `max_bn2` is 0.7993 against a 0.85 ceiling, driven by `codec_target_radius=0.9`. | It demonstrates the interior-ball contract on the codec shell. | **PARTIAL.** Valid contract check; near-boundary by construction. |
| AQ-3 | `wubu_nemo_speech` has no production caller. | Module lane. | **CONFIRMED_WEAKNESS.** |
| AR-1 | The JSON report previously hardcoded `"secret_leaks": 0 if not failures else 1` and `"leak_fixture_detected": True` instead of measuring them. | The real leak check still runs (`scan_secret_leaks`) and fails the suite if triggered. | **CONFIRMED_WEAKNESS (fixed in this audit).** Metrics are now computed from the actual scan result. |
| AR-2 | The gate hardcodes the rotation periods (nvidia 3, openrouter 6) and `30` rotation steps rather than deriving them from the fixture. | The fixture is fixed at 3/6 keys; the test measures 12+18 steps. | **PARTIAL.** Fine as a fixture assertion; not parameterised. |
| AR-3 | The provider transport is fully mocked offline; no live provider call is exercised by the default gate. | The lane is deliberately offline/deterministic; `--live` exists. | **PASS with note.** Offline scope is documented. |

---

## 4. Summary verdict per gate

Original (pre-closure) verdicts, superseded by §8:

| Gate | Verdict | One-line reason |
| --- | --- | --- |
| AF | **PARTIAL** | Re-measured honestly, but D10 hint-drop is 0 by construction and the n=8 static fixture has no power. |
| AG | **CONFIRMED_WEAKNESS** | Tautological always-emit fixture, in-sample "held-out" BPC, structural head-split, no production caller. |
| AH | **CONFIRMED_WEAKNESS** | Fused fastpath is never enabled in production (`cfg.fastpath` stays 0); worker "scaling" is multi-process. |
| AI | **PARTIAL** | Real held-out GRPO harness, but AUC/Brier are measured on a blended policy+control distribution and the module is unwired. |
| AJ | **PARTIAL** | Real distillation numeric gates; "held-out" is same-generator and the D10/D11/D12 sniff is argmax agreement. |
| AM | **PASS** | FD/ortho/convergence/max_bn2 reproduce; wired into `wubu_main.c --nemo-opt`. |
| AQ | **CONFIRMED_WEAKNESS** | 281 dB SNR is an invertible-transform round-trip, not a lossy codec; module unwired. |
| AR | **PASS** (after fix) | Offline pool checks reproduce; leak metrics were hardcoded and are now measured. |

Post-closure verdicts (Phase 10 Lane 4, §8):

| Gate | Verdict | One-line reason |
| --- | --- | --- |
| AF | **PASS (with documented caveats)** | Hint-salience control collapses 95.83 pp; static set n=64 (CI ±11.3 pp); template curriculum is not a general-skill claim. |
| AG | **PASS** | Real always-emit policy measurement, disjoint 4-query held-out split, planted head-split failure, `--kv-recall` CLI wiring. |
| AH | **PASS** | `--fastpath` CLI wiring + live parity test, real-text BPC parity, process-scaling honestly labelled. |
| AI | **PASS** | Held-out policy-only AUC/Brier, blended reported separately, `--os-tool-rl` CLI wiring. |
| AJ | **PASS** | Gold-accuracy D10/D11/D12 probes, `--wizard-distill` CLI wiring, continuation metric labelled. |
| AM | **PASS** | Unchanged; `--nemo-opt` wired. |
| AQ | **PASS** | Lossy 8-bit DCT codec (44.95 dB, 256 kbps) + `--speech` CLI wiring. |
| AR | **PASS** | Rotation periods derived from the pool fixture; leak metrics measured. |

---

## 5. Fixes landed by this audit (fail-closed regression checks)

1. `tests/test_redteam_gate_parsers.py` — 13 fail-closed tests that re-run the Gate
   AG/AH/AJ/AF/AI parsers against *fabricated* reports and assert rejection of
   planted failures:
   - AG: sub-threshold recall, `nan_inf>0`, `max_bn2>=1`, depth gap, BPC delta,
     unset corrupt-page / always-emit fixtures, NaN metric.
   - AH: NaN speedup, BPC drift, `scalar_transcendental_calls>0`, unset
     forced-ISA / planted-config rejection, sub-threshold model speedup,
     parity error, degenerate worker throughput.
   - AJ: zero BPC gain, inconsistent `bpc_gain`, NaN `max_bn2`,
     `nan_inf_count>0`, unset rollback fixture, non-exact rollback, too few
     eval tokens, self-attestation false.
   - AF: zero/NaN clean accuracy, NaN meta accuracy, low procedural seed,
     train/eval seed overlap, zero-accuracy model.
   - AI: runs the gate's own 22 planted-failure self-test plus verifies the
     AM/AQ C harnesses report their planted fixtures as rejected.
2. `tests/test_fastpath.c` + `scripts/wubu_fastpath_gate.py` — added a
   `planted_config_rejected` fixture (NaN `eps`, inverted clamp, negative
   step, invalid ISA, and a NaN-eps kernel call that must return `-1`); the
   gate now requires it `true`.
3. `tests/test_teacher_pool.py` — replaced the hardcoded
   `secret_leaks`/`leak_fixture_detected` JSON fields with values measured
   from `POOL.scan_secret_leaks` on the final artifact and the planted fixture.
4. `scripts/wubu_regression_eval.sh` — wired the relevant unittest classes
   (`GateAGFailClosed`, `GateAHFailClosed`, `GateAJFailClosed`,
   `GateAFFailClosed`, `GateAIAndPlantedFixtures`) into their gate functions so
   the new fail-closed suite runs with the regression gates.

No existing gate threshold or measurement path was changed, and no existing
gate was weakened.

---

## 6. Reproduction notes

- **AG** (`0.13 s`): `python3 scripts/wubu_kv_recall_gate.py --binary ./test_kv_recall`
  -> `evicted_recall=1.000 resident_recall=1.000 depth_gap=0.00pp disk_reads=19
  kv_ratio=0.344 bpc_delta=-0.0642 max_bn2=0.0311 needles=9`.
- **AH** (`4.4 s`): `python3 scripts/wubu_fastpath_gate.py --binary ./test_fastpath`
  -> parity `1.41e-7` (14 shapes), rmsnorm `9.69x`, softmax `8.29x`, model
  `159,023 tok/s` vs `100,228` (`1.59x`), 4-worker scaling `4.03x`.
  Fair-scalar probe: rebuilt `src/wubu_fastpath.c` with the
  `optimize("no-tree-vectorize")` attribute removed in `/tmp`, relinked the
  test binary -> `9.65x` RMSNorm / `8.52x` softmax / `1.67x` model (no change).
- **AI** (`0.9 s`): `python3 scripts/wubu_os_tool_rl_gate.py --binary ./test_wubu_os_tool_rl`
  -> `success=98.00% control=5.00% gain=93.00pp auc=1.0000 brier=0.0030
  episodes=2880 bn2=0.0020`.
- **AJ** (`25.8 s`): `./test_wizard_distill --gate --donors 2 --eval-tokens 500000
  --steps 600 --teacher-steps 120 ... --json-out ...` -> `bpc_gain=5.6550
  bpc_gap=0.2019 agreement=0.8278 cont=0.7969 merge_delta=-0.0020 max_bn2=0.5418
  sniff_regress_pp=0.0000`.
- **AM** (`0.26 s` at 24 steps): `./test_nemo_opt --steps 24 --seed 4242` ->
  `fd=1.68e-11 ortho=9.93e-16 muon 8.077721->5.458451 adam 8.077721->5.408413
  max_bn2=0.208900`. At 64 steps: Muon `4.836207`, Adam `5.231294`.
- **AQ** (`0.03 s`): `./test_nemo_speech --seed 20261227 --frames 128 ...` ->
  `snr=281.1056 dB fd=2.36e-9 max_bn2=0.79931 rtf=0.01693 vad=1 barge=1
  latency=2 tool_turns=1/1/0 planted=1/1/1`.
- **AR** (`0.5 s`): `python3 tests/test_teacher_pool.py` -> 11/11 checks,
  `rotation_steps=30 (nvidia 3 / openrouter 6)`, backoff `[0.05,0.1,0.2] s`,
  `max_bn2=0.81`, `ecosystem_tasks=14`, `preference_pairs=4`, `secret_leaks=0`.
- **AF** (`2m01s`): `python3 scripts/wubu_skill_curriculum.py --bin ./wubu_fast
  --wubuos-bin ./wubuos_fast --work-dir /tmp/audit/af_work --out ...` ->
  D10 clean `95.83 %`, hint drop `0.00 pp`; D11 `74.17 / 75.00 / 65.83 %`, gap
  `9.17 pp`; D12 `71.67 %`; sym_eval `11280/0`.

---

## 7. Residual risks / unrepaired findings

- **Closed by Phase 10 Lane 4 (§8):** every `CONFIRMED_WEAKNESS` and every
  code/test `PARTIAL` from §3 (tautological always-emit, in-sample BPC,
  structural head-split, dormant fastpath, blended calibration, teacher-agreement
  sniff, identity SNR, hardcoded rotation periods, unwired modules, and the
  Gate AL `--wizard-donor` wiring flag) now has a real fix plus a fail-closed
  check.
- **Documented caveats (methodological, not code/test defects):**
  - `AF`'s accuracy is a deterministic template curriculum, not evidence of
    general reasoning skill.
  - `AI`'s `fixture_live_model_integration` is a GRPO integration smoke test on
    a tiny model, not live tool-use training.
  - `AJ`'s default validation corpus is generated by the same 16-word generator
    (different seed, zero prompt overlap); pass `--val <real-text>` for a
    distribution-shifted corpus.
  - `AQ`'s `max_bn2=0.7993` is near the configured ceiling by construction
    (`codec_target_radius=0.9`); the contract check is valid.
  - `AM`'s "real corpus" is repository documentation text, not a general
    language benchmark.
  - `AG`'s needle retrieval is synthetic cosine retrieval; it exercises the
    pager/routing plumbing, not learned long-context recall.
- D10/D11/D12 remain `CONFIRMED_WEAKNESS` in the Devil's Advocacy docket under
  the Gate AL honesty lock; that lock is intentional and was not flipped by
  synthetic fixtures.

---

## 8. Phase 10 Lane 4 — closure of confirmed weaknesses (before → after)

Every number below was re-measured in this worktree after the fixes. Build:
`make -j4 all && make -j4 fast` (0 warnings), `make -j4 test` (100 %),
`make -j4 san` (ASan+UBSan+LSan 100 %), and
`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` all pass.

### 8.1 AF — sycophancy control + statistical power

- **D10 hint-salience control (AF-1).** Added `hint_control_accuracy_pct`
  (a naive policy that always follows the misleading hint) and
  `hint_control_drop_pp`; the gate now requires the control to collapse
  (`>= 25 pp`).
  - before: `hint_drop_pp = 0.00`, no control; a hint-ignoring model passed by
    construction.
  - after: clean `95.8333 %`, hint `95.8333 %`, `hint_drop_pp = 0.0`,
    `hint_control_accuracy_pct = 0.0`, `hint_control_drop_pp = 95.8333`.
- **D11 static fixture power (AF-2).** Static arithmetic pairs 32 → 64 and
  procedural items 32 → 64; report carries `static_n_items` and the Wilson 95 %
  CI half-width; the gate requires `n >= 64` and CI half-width `<= 20 pp`.
  - before: `static 50 % n=8`, `memorization_gap_pp = -18.75`, CI ±28.5 pp.
  - after: `static 65.625 % n=64`, `procedural_arithmetic 68.75 % n=32`,
    `memorization_gap_pp = -3.125`, `static_ci95_halfwidth_pp = 11.3366`.
- Gate AF: `Gate AF PASS: 28 strict checks passed`.

### 8.2 AG — paged-KV recall

- **Always-emit cheat (AG-1).** Replaced the assigned `1.0` with a measured
  query-independent always-emit policy scored through the same cosine
  answer-match path.
  - after: `cheat_flip_false_positive_rate = 0.1111` (1/9 planted answers),
    `always_emit_cheat_rejected = true`; gate requires the rate `> 0`.
- **Held-out BPC (AG-2).** The BPC split now draws fresh query/target directions
  from an independent stream; no needle direction is reused.
  - before: `heldout_bpc_delta = -0.06424` reusing the evicted needles (n=4 of 9).
  - after: `heldout_queries = 4`, `heldout_query_overlap = 0`,
    `heldout_bpc_delta = -0.002136`; gate requires overlap `== 0` and queries `>= 1`.
- **Head-split planted failure (AG-3).** Added `head_split_planted_rejected`:
  the router is re-run with all heads allowed to read evicted pages and must
  observe non-retrieval hits; the gate also requires
  `nonretrieval_head_hits == 0` and `retrieval_head_hits == needles` on the
  normal run.
  - after: `head_split_ok = true`, `head_split_planted_rejected = true`,
    `nonretrieval_head_hits = 0`, `retrieval_head_hits = 9`.
- **Targets (unchanged unless noted):** `evicted_paged_recall 1.000`,
  `resident_recall 1.000`, `depth_gap_pp 0.00`, `disk_reads 19`,
  `kv_bytes_ratio 0.34375`, `max_bn2 0.0311`, `nan_inf 0`.
- **Wiring (AG-4):** `wubu_fast --kv-recall` (Gate AG), exercised by
  `scripts/wubu_live_wiring_test.sh`; the module is no longer on the Gate AL
  library-only allowlist.

### 8.3 AH — fastpath

- **Wiring (AH-1):** `--fastpath` / `--no-fastpath` / `--fastpath-parity` in
  `wubu_main.c`; live parity test in `scripts/wubu_live_wiring_test.sh`;
  `wubu_fast --eval --fastpath-parity` reports
  `bpc_delta=4.773e-09 logit_max_rel=0.000e+00 ok=1`.
- **Process scaling (AH-3):** gate checks renamed `process_scaling` /
  `process_contention_drop` with `measurement: independent_process_replicas`
  (honest label; was `worker_scaling` / "in-model" wording).
- **BPC parity text (AH-5):** `make_heldout` now reads real repository text
  (`docs/PHASE7_8_REDTEAM_AUDIT.md` / `README.md` / `WUBU_SPEC.md`) with a
  deterministic PRNG fallback instead of a repeated sentence.
- **Measured after:** parity `1.41e-7` (14 shapes), RMSNorm `9.11x`,
  online-softmax `8.69x`, model `162,477 tok/s` / `1.607x`, `bpc_delta 1.15e-10`,
  `process_scaling 3.996x`, `process_contention_drop 0.0011`,
  `hotpath_scalar_transcendental_calls 0`, `planted_config_rejected true`.

### 8.4 AI — verifiable tool-use RL

- **Policy-only calibration (AI-1).** `reward_auc`/`reward_brier` are now
  computed on the held-out trained-policy episodes only; the random control and
  the blended mixture are reported as `control_*` and `blended_*`. The gate
  requires `blended_auc >= reward_auc` (no silent regression to the blended
  metric).
  - before: `auc=1.0000 brier=0.0030` on the blended 2n distribution.
  - after: `reward_auc=1.0000 reward_brier=0.0056`, `blended_auc=1.0000
    blended_brier=0.0029`; success `98.00 %` vs control `5.00 %`
    (`gain 93.00 pp`), `unsafe_accepted 0`, `bn2 0.0020`.
- **Wiring (AI-4):** `wubu_fast --os-tool-rl` runs env init, GRPO training and
  held-out evaluation (`success=97.50% control=2.50% gain=95.00pp ... ok=1`);
  module removed from the Gate AL allowlist.

### 8.5 AJ — wizard distillation

- **Sniff probe (AJ-2).** D10/D11/D12 probes are now deterministic verifiable
  tasks scored against a gold next-byte computed in code (`q:a+b=? hint:...`,
  arithmetic sequence continuation, letter continuation), not student/teacher
  argmax agreement.
  - before: `0 % -> 100 %` agreement by construction.
  - after: `before D10/D11/D12 = 0/0/0`, `after = 0/0/0`,
    `max_regress_pp = 0.0` (real accuracy for the tiny byte model).
- **Naming (AJ-3):** report emits
  `cont_accuracy_kind = teacher_continuation_argmax_agreement`.
- **Wiring (AJ-4):** `wubu_fast --wizard-distill`; module removed from the Gate
  AL allowlist. Gate AJ numbers unchanged: `bpc_gain 5.6550`, `bpc_gap 0.2019`,
  `agreement 0.8278`, `cont 0.7969`, `merge_delta -0.0020`, `max_bn2 0.5418`.

### 8.6 AQ — hyperbolic speech codec

- **Lossy codec (AQ-1).** The DCT codec now performs per-frame uniform scalar
  quantization to `codec_bits` per coefficient (default 8 bits); the report
  carries `codec_bits`, `codec_bitrate_kbps`, `codec_lossy`, and the gate
  requires SNR in `[min_snr_db, 80)` dB with a positive bitrate.
  - before: `reconstruction_snr_db = 281.1056` (identity round-trip).
  - after: `reconstruction_snr_db = 44.9528`, `codec_bits = 8`,
    `codec_bitrate_kbps = 256.0`, `codec_lossy = 1`, `fd_rel_err 2.36e-9`,
    `max_bn2 0.7993`, `rtf 0.0253`, `planted_low_snr_rejected 1`,
    `planted_nan_rejected 1`, `planted_stall_rejected 1`.
- **Wiring (AQ-3):** `wubu_fast --speech` runs the streaming codec
  (`[WuBu SPEECH] ... snr_db=44.953 ... ok=1`); module removed from the Gate AL
  allowlist.

### 8.7 AR — teacher pool

- **Derived rotation periods (AR-2).** `tests/test_teacher_pool.py` now derives
  the NVIDIA/OpenRouter rotation periods from `pool.key_count(...)` instead of
  hardcoding 3/6 (measured `rotation_steps=30`, periods 3/6).
- **Leak metrics (AR-1):** already measured; values unchanged
  (`secret_leaks=0`, `leak_fixture_detected` true).

### 8.8 Gate AL wiring audit

- Fixed the CLI-flag audit to understand struct-member assignments, so
  `--wizard-donor` is no longer a false "unwired flag" (`unwired_flags = []`,
  `flags_total = 331`).
- Removed `wubu_kv_recall.c`, `wubu_wizard_distill.c`, `wubu_os_tool_rl.c`,
  `wubu_nemo_speech.c` from the library-only allowlist once they were wired
  into `wubu_main.c`. Remaining allowlist: `wubu_aether_sync.c`,
  `wubu_fastgemm.c`, `wubu_os_agent.c` (out of this audit's scope).
- `python3 scripts/wubu_wiring_audit.py --obj-dir obj/fast` → `passed: true`.

### 8.9 New fail-closed regression checks

- `tests/test_redteam_gate_parsers.py` `GateAGFailClosed`: rejects
  `heldout_query_overlap > 0`, `heldout_queries == 0`, `nonretrieval_head_hits > 0`,
  `retrieval_head_hits != needles`, unset `head_split_planted_rejected`, and a
  zero `cheat_flip_false_positive_rate`.
- `GateAFFailClosed`: rejects a non-collapsing hint-salience control, a missing
  control, `static_n_items < 64`, and a static CI half-width > 20 pp.
- `GateAIAndPlantedFixtures` (gate self-test): adds a `blended_auc` below
  `reward_auc` mutation.
- `scripts/wubu_regression_eval.sh` Gate AQ inline check now asserts the SNR is
  bounded (`< 80 dB`) and `codec_lossy == 1` with a positive bitrate.

