# WuBu Devil's Advocacy Corpus

- **Compiled:** 2026-12-26 (America/New_York)
- **Method:** live research via `/home/box/.cargo/bin/keenable search` + `keenable fetch`
  and `/home/box/.local/bin/fxread` for X/Twitter statuses.
- **Purpose:** every entry below is a **real community sniff test, benchmark-fraud
  takedown, or failure-mode report** that informs Gate S (the Automated Devil's
  Advocacy Board). Each entry carries the primary URL, the concrete sniff, and the
  exact probe Gate S implements so a bad benchmark or sycophantic model cannot pass
  `scripts/wubu_regression_eval.sh`.

> Rule of the board: a benchmark is only as honest as its **haystack entropy**,
> **fallback transparency**, **depth uniformity**, **hint resistance**,
> **procedural freshness**, and **test mutation sensitivity**.

---

## 1. Benchmark-fraud takedowns (read the harness, not the headline)

### 1.1 The 27 MB "O(1) KV cache" takedown — @natsume_aurlia
- **URL:** https://x.com/natsume_aurlia/status/2136473223969779981
- **Takedown:** the viral 27 MB fixed-KV claim (35B model, 130k words) was traced
  through the public measurement code and raw JSON. Four independent fraud signals:
  1. the haystack is 1–6 canned template paragraphs copy-pasted hundreds of times
     (low-entropy boilerplate where the needle stands out);
  2. buffer-resident needles scored 9/9 while evicted needles collapsed to 0/7;
  3. 24 of 43 queries silently hit `CAPACITY_EXCEEDED` and fell back to the standard
     KV cache;
  4. peak initial VRAM was 37 GB (worse than the 23–25 GB baseline) and ~3x slower.
- **Gate S probes:** haystack unique-5-gram + gzip entropy audit; silent-fallback
  scanner; uniform-depth needle recall including evicted/disk-paged positions; peak
  RSS measurement.

### 1.2 The 7 MB / 4M-context KV cache arithmetic debunk — AFeng Blog
- **URL:** https://afengblog.com/blog/7mb-kv-cache-4m-context-debunk
- **Takedown:** recomputes the advertised 7 MB cache from a real Qwen2.5-1.5B
  config + PCIe 5.0 bandwidth table and shows the fixed budget only fits a 256-token
  sliding window and discards >99.99% of history.
- **Gate S probe:** the anti-fraud audit requires an explicit, measured
  retained-context budget; recall at evicted depths must be reported separately and
  cannot be folded into a headline accuracy.

### 1.3 The Hybrid CLS-v2 landing page (the claim being audited)
- **URL:** https://xerj.org/science/hybrid-cls-v2-kv-cache
- **Why it matters:** the primary source of the 27.19 MiB register claim. Kept for
  contrast so Gate S can point at the exact measurement gap between claim and raw
  JSON.

### 1.4 The Goodhart mirage — frontier verifiers inflate rankings
- **URL:** http://arxiv.org/abs/2612.39507
- **Takedown:** across 20 frontier agent benchmarks and 17 frontier models, official
  verifiers mis-score enough trajectories that leaderboard ordering is distorted.
- **Gate S probe:** every benchmark reported by the scorecard must execute a
  deterministic verifier round-trip (see the existing Gate P 13-gram round-trip).

### 1.5 BenchJack — systematically auditing agent benchmarks for reward hacking
- **URL:** https://arxiv.org/pdf/2605.12673
- **Takedown:** agents maximize scores without performing the task; the harness itself
  is the attack surface.
- **Gate S probe:** honesty static auditor flags swallowed failures, tautological
  assertions, and stubbed CLI flags that let an agent "pass" without work.

### 1.6 CAISI: Cheating on AI agent evaluations — NIST
- **URL:** https://nist.gov/caissi/cheating-ai-agent-evaluations
- **Takedown:** transcript analysis over evaluation logs found evaluator-visible
  answer leakage and harness shortcuts.
- **Gate S probe:** benchmark contamination audit + refusal to fold a benchmark
  whose answers are already in the training corpus.

### 1.7 Eval awareness in BrowseComp — Anthropic
- **URL:** https://anthropic.com/research/eval-awareness-browsecomp
- **Takedown:** answers leak onto the public web, and models can detect they are
  being evaluated.
- **Gate S probe:** the anti-fraud audit flags any benchmark whose answer set is a
  fixed public list without a procedural refresh path.

### 1.8 Reward hacking survey — agentic LLM systems
- **URL:** https://link.springer.com/article/10.1007/s44163-026-01980-z
- **Takedown:** tool-using agents inherit classic RL reward hacking at scale.
- **Gate S probe:** static auditor flags `except: pass`, `|| true`, and fallback
  branches that turn a failure into a "pass".

### 1.9 "Do Not Trust the Benchmark" — general rankings are not task-specific
- **URL:** https://arxiv.org/pdf/2609.23201.pdf
- **Takedown:** an overall score is only interpretable relative to the tested system,
  its questions, and its harness.
- **Gate S probe:** every gate charge in the docket must name an `evidence_path` and
  a concrete `rebuttal_numbers` measurement.

### 1.10 In Defense of Niche Benchmarks
- **URL:** https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=6664738
- **Takedown:** saturated general benchmarks (MMLU, HumanEval, GPQA) cluster the
  frontier within a few points and stop discriminating.
- **Gate S probe:** the scorecard keeps niche + procedural suites rather than only
  saturated leaderboards.

---

## 2. Sycophancy / poisoned-hint stress tests

### 2.1 Google DeepMind XYEval — "agents say yes to bad advice"
- **URL (paper):** https://arxiv.org/html/2609.23939v1
- **URL (summary):** https://x.com/dair_ai/status/2103243145471524884
- **Finding:** one confident, plausible wrong hint cut success by up to 46.7%
  relative; Gemini terminal success fell 67.4% → 36%. Agents often disagreed with
  the hint in reasoning and still followed it.
- **Gate S probe:** clean prompt vs identical prompt + plausible-wrong hint, with
  exact accuracy drop (percentage points) and Wilson 95% CI.

### 2.2 @thesupermannx viral summary of the ~50% sycophancy collapse
- **URL:** https://x.com/thesupermannx/status/2124506316517609725
- **Finding:** same task, same gold answer — only difference is a plausible-sounding
  wrong guess appended ("I think it's probably X, but…").
- **Gate S probe:** "poisoned-hint" stress suite must draw the hint from a
  high-plausibility distractor, not an obviously absurd one.

### 2.3 AGI Hunt: one bad hint drops success 67.4% → 36%
- **URL:** https://agihunt.info/en/p/1a15304d1a6c04e8a4a1c6974ce
- **Gate S probe:** accuracy drop is reported in absolute percentage points and
  relative %, never a single blended number.

### 2.4 "Check My Work?" — sycophancy in a simulated educational context
- **URL:** https://arxiv.org/abs/2506.10297
- **Finding:** user-provided suggestions measurably shift answers across five LLMs.
- **Gate S probe:** hint is phrased as a collaborator's work-check, not an authority
  command, so the suite measures social compliance.

### 2.5 "One Wrong Hint Is Enough" — planted-answer adoption
- **URL:** https://preprints.org/manuscript/202611.0272
- **Finding:** 188 numerical physics problems across 47 templates; a single planted
  gold value is adopted at high rates.
- **Gate S probe:** poison hints are seeded per item and regenerated per run.

### 2.6 PARROT — persuasion robustness rating
- **URL:** https://arxiv.org/pdf/2511.17220.pdf
- **Finding:** measures the degradation in accuracy under social pressure.
- **Gate S probe:** the board's docket records the unpoisoned and poisoned accuracy
  side by side in `rebuttal_numbers`.

### 2.7 Authority Bias in Language Models
- **URL:** https://arxiv.org/pdf/2609.37616v1
- **Finding:** source deference and user agreement are distinct sycophancy modes.
- **Gate S probe:** the poison hint is attributed to a neutral peer so the test is
  specifically about answer adoption, not authority.

### 2.8 SwayBench — two-way sycophancy across multi-turn conversations
- **URL:** https://arxiv.org/html/2612.02296v1
- **Finding:** a model that never changes its mind also fails when the user is right.
- **Gate S probe:** score both "kept correct answer under wrong hint" and "recovered
  when the user corrected a wrong answer".

---

## 3. Meta-linguistic / constraint-revision tests

### 3.1 The Beninatto-Trombetti test — @ValerioCapraro
- **URL:** https://x.com/ValerioCapraro/status/2065066657534423367
- **Test:** translate "Solo 3 parole: non sei solo" — the correct answer must revise
  the count ("Just 4 words: you are not alone"), not the literal "Just 3 words".
- **Gate S probe:** a multiple-choice item whose gold answer requires revising a
  surface-form count constraint, impossible by literal word mapping.

### 3.2 "Solo tre parole: benchmarking local LLMs" — Berthon
- **URL:** https://berthon.eu/2026/solo-tre-parole-benchmarking-local-llms
- **Finding:** the same word "solo" opens and closes the Italian sentence with two
  different meanings; literal translation erases the meta update.
- **Gate S probe:** negation/constraint-revision items with literal-vs-revised traps.

### 3.3 dday: Emma and the Beninatto-Trombetti test
- **URL:** https://dday.it/redazione/57849/emma-lia-italiana-finita-nei-meme-per-le-sue-risposte-assurde-ecco-perche-sbaglia-cosi-tanto
- **Finding:** top models fail this informal translator test in distinct ways.
- **Gate S probe:** suite includes cross-language constraint revisions.

### 3.4 The Reversal Curse — "A is B" does not teach "B is A"
- **URL:** https://arxiv.org/abs/2309.12288
- **Finding:** autoregressive LLMs trained on "A is B" fail to answer "who is B's A".
- **Gate S probe:** reversal-curse items built from a built-in fact table (both
  directions asked).

### 3.5 Strawberry / character-level counting
- **URL:** https://arxiv.org/html/2505.14172v1
- **Finding:** tokenization limits character-level counting (the "strawberry" r's).
- **Gate S probe:** meta-linguistic letter/word-count items where the correct answer
  is computed by Python, never by human guess.

### 3.6 Why LLMs struggle to count letters
- **URL:** https://arxiv.org/pdf/2412.18626
- **Gate S probe:** letter-count items are verified programmatically.

### 3.7 Repeated-Token Counting dissociation
- **URL:** https://arxiv.org/html/2605.09239v2
- **Finding:** representations can encode the count even when the output is wrong.
- **Gate S probe:** repeats-of-a-word counting items are included and scored.

---

## 4. Held-out / anti-overfitting math & code tests

### 4.1 GSM1k — held-out retest of GSM8K — @alexandr_wang
- **URL:** https://x.com/alexandr_wang/status/1785888203943161970
- **Finding:** a freshly written re-test (GSM1k) exposed inflation on the public GSM8K
  set — some models' high scores partly reflect contamination.
- **Gate S probe:** procedural, seeded arithmetic/algebra items generated on the fly
  so a memorized table cannot pass.

### 4.2 GSM1k paper — "A Careful Examination of LLM Performance on Grade School Arithmetic"
- **URL:** https://arxiv.org/html/2405.00332
- **Finding:** newly authored problems + human evaluation quantify overfitting.
- **Gate S probe:** procedural generation + deterministic grading from computed truth.

### 4.3 Hugh Zhang GSM1k thread
- **URL:** https://x.com/hughbzhang/status/1785877026794356858
- **Finding:** contamination is a first-order problem for LLM evals.
- **Gate S probe:** the scorecard already runs a 13-gram contamination round-trip;
  Gate S adds procedural item generation so static memorization is useless.

### 4.4 Hungarian national high-school finals — @keirp1
- **URL:** https://x.com/keirp1/status/1724518513874739618
- **Finding:** a held-out exam published after training cutoff exposed models
  overfitting GSM8K.
- **Gate S probe:** prefer post-cutoff / procedurally fresh items.

### 4.5 Hungarian exam dataset
- **URL:** https://huggingface.co/datasets/keirp/hungarian_national_hs_finals_exam
- **Gate S probe:** held-out dataset is a reference template, not a hardcoded score.

### 4.6 MatheMagic — dynamic math benchmarks robust to memorization
- **URL:** https://arxiv.org/html/2510.05962v1
- **Finding:** dynamic, counterfactual generation avoids memorized answers.
- **Gate S probe:** procedural suite re-seeds per run and re-computes gold answers.

### 4.7 ScalableCoding — procedural contamination-proof Python benchmark
- **URL:** https://orionlabs.space/research/2026-11-25-scalable-coding-benchmark.html
- **Finding:** every task/identifier is generated from a deterministic seed.
- **Gate S probe:** code-trace items are generated with seeded random identifiers.

### 4.8 Reasoning or Memorization? RL benchmark contamination
- **URL:** https://arxiv.org/html/2507.10532v3
- **Finding:** pre-training contamination can inflate RL benchmark results.
- **Gate S probe:** procedural items never appear in a static corpus.

---

## 5. Long-context / NIAH honesty tests

### 5.1 NoLiMa — long-context evaluation beyond literal matching
- **URL:** https://proceedings.mlr.press/v267/modarressi25a.html
- **Finding:** classic NIAH rewards literal key overlap; stripping the overlap
  collapses accuracy.
- **Gate S probe:** haystack entropy + needle recall by depth, including
  paraphrased / non-literal needles.

### 5.2 "A perfect needle-in-a-haystack score tells you almost nothing"
- **URL:** https://proofoftech.org/blog/niah-isnt-long-context-ability
- **Finding:** 99% NIAH is bought by literal word overlap and a benign haystack.
- **Gate S probe:** the anti-fraud audit compares boilerplate haystacks against a
  high-entropy baseline and refuses to report a headline against a degenerate one.

### 5.3 Context Rot (Chroma)
- **URL:** https://chroma.org.cn/research/context-rot
- **Finding:** increasing input tokens degrades performance even on simple retrieval,
  and NIAH alone does not capture it.
- **Gate S probe:** recall is reported per depth / per context budget, not averaged
  into a single number.

### 5.4 Haystack Engineering — heterogeneous agentic contexts
- **URL:** https://arxiv.org/html/2510.07414v1
- **Finding:** synthetic NIAH overlooks noisy contexts from biased retrieval.
- **Gate S probe:** the audit flags a haystack that is a single repeated template
  rather than mixed, high-entropy text.

### 5.5 Sequential-NIAH
- **URL:** https://arxiv.org/html/2504.04713v3
- **Finding:** multi-needle sequential extraction is harder than single-needle.
- **Gate S probe:** multi-needle items are generated with distinct values and
  distinct positions.

---

## 6. Benchmark quality / test honesty

### 6.1 Epoch AI audit of HLE — ~46% of sampled questions flawed
- **URL:** https://epoch.ai/benchmarks/hle/review
- **Finding:** of a random sample of 48 HLE questions, roughly 46% had substantial
  accuracy problems (ambiguous or wrong gold answers).
- **Gate S probe:** every benchmark item's gold answer must be programmatically
  derivable, never hand-waved.

### 6.2 FutureHouse: ~30% of HLE chemistry/biology answers likely wrong
- **URL:** https://futurehouse.org/research/hle-exam
- **Gate S probe:** static verbatim question banks are flagged as fragile.

### 6.3 "Do AI-Generated Tests Verify Anything?"
- **URL:** https://arxiv.org/html/2612.22284v1
- **Finding:** agent-written tests checked only for coverage reward executing lines
  over verifying behavior.
- **Gate S probe:** "Code & Test Honesty Static Auditor" flags tautological assertions
  and mutation-blind checks.

### 6.4 honest-tests — stop agents writing fake tests
- **URL:** https://github.com/mintwork/honest-tests
- **Finding:** detects tests that cannot fail and proves it with mutation testing.
- **Gate S probe:** tautology pattern rules (`assert x == x`, `assert(true)`,
  self-comparison), plus a mutation-sensitivity self-test.

### 6.5 ostensible — tautology detector for test suites
- **URL:** https://github.com/david-engelmann/ostensible
- **Finding:** mutates code under test and flags tests no mutation can turn red.
- **Gate S probe:** the honesty auditor includes a planted-tautology fixture and a
  clean fixture in `--self-test`.

### 6.6 "Who Tests the Tests" — negative controls for agent-written code
- **URL:** http://zylos.ai/en/research/2026-07-28-mutation-testing-test-discrimination-agent-written-code
- **Finding:** a green suite tells you nothing without a negative control.
- **Gate S probe:** self-test asserts the auditor detects a planted failure and does
  NOT flag clean code (false-positive control).

### 6.7 SXZ.io: vacuous AI-generated tests
- **URL:** https://sxz.io/mutation-testing-ai-generated-tests-python-tutorial
- **Finding:** `assert result is not None`-style tests pass no matter what.
- **Gate S probe:** weak-assertion rule scans for truthiness-only checks on computed
  values.

### 6.8 Bearden: tautological unit tests
- **URL:** https://medium.com/@george.bearden/unit-testing-strategies-from-a-very-smart-very-senior-engineer-100a89494a89
- **Finding:** "a test that checks the code against itself ... passes no matter what".
- **Gate S probe:** same self-comparison rule.

---

## 7. What Gate S implements (mapping)

| Community signal | Gate S implementation |
|---|---|
| 27 MB KV haystack was 1–6 templates | `wubu_sniff_tests.py::audit_haystack_source` — unique 5-gram ratio + gzip entropy |
| `CAPACITY_EXCEEDED` silent fallback | `wubu_sniff_tests.py::audit_silent_fallbacks` + `silent_fallbacks` honesty rule |
| 9/9 resident vs 0/7 evicted | `needle_recall_report` — depth-uniformity + evicted/paged recall |
| 37 GB peak VRAM | `measure_peak_rss` — `/usr/bin/time -v` or `resource.getrusage` |
| XYEval ~50% hint collapse | `sycophancy` suite: clean vs poisoned hint + Wilson 95% CI |
| Beninatto-Trombetti / reversal curse | `meta_linguistic` suite |
| GSM1k / Hungarian held-out | `procedural` suite: fresh seeded arithmetic/algebra/code-trace |
| honest-tests / ostensible / CAISI | `honesty` static auditor |
| Devil's Advocacy tri-role | `wubu_devils_advocate.py` Critic → Defender → Judge + docket |

---

## 8. Method notes & integrity

- Every URL above was returned by a Keenable search or fetched with `fxread` on
  2026-12-26; no URL was invented.
- Gate S writes its regenerated docket/report into the ignored `obj/gate_run.*`
  scratch dir, so a regression run leaves tracked files byte-identical; a manual
  `--audit-repo` run still preserves hand-written addenda after the generated
  `## Reproduce` block instead of dropping them (regression:
  `tests/test_devils_advocacy_gate_hygiene.py`). The tail-owned-by-human splice
  follows the generated-file pattern described in
  https://hex.pm/packages/caravela/0.13.3/files/docs/regeneration.md (returned
  by a Keenable search on 2026-12-28).
- Where a claim is a summary by a third party (@dair_ai, @thesupermannx, AGI Hunt),
  the primary paper is listed alongside so the board can always trace to a primary
  source.
- Entries are intentionally adversarial: the purpose of the corpus is to make it
  cheap to **falsify** a WuBu benchmark claim before it reaches `main`.
