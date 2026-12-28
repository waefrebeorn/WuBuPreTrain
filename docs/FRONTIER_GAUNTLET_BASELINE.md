# Frontier Gauntlet Honest Baseline Scorecard

Status: measured baseline snapshot for Phase 20 Lane 9 (2026-12-27).
Base commit: `76f736d`.

This document records what was actually measured in this worktree. It is not a
frontier-quality claim. The external harness packages (`lm-eval`, `evalplus`,
`livecodebench`, `swebench`) and the RULER checkout are not installed here, so
no official MMLU-Pro, GPQA-Diamond, AIME, LiveCodeBench, SWE-bench, or RULER
score was produced. The frontier gauntlet instead sealed the checkpoint and
produced a deterministic, validated plan containing every unmodified upstream
command and its expected Wilson/planted-failure accounting.

## 1. Measured checkpoint

No checkpoint was present in this isolated worktree, so a deterministic fresh
checkpoint was trained with the real `wubu_fast` binary:

- Command: `wubu_fast --train <corpus> --val <corpus> --scale tiny --steps 20
  --batch 4 --workers 1 --seed 20261227 --save <checkpoint>`
- Build: `make -j4 wubu_fast`
- Parameters: `107,842` (2 layers, `d=64`, 8 heads, context 64)
- Checkpoint SHA-256:
  `0e85785455ae55f7a5c51d1918e8ba566b3ee75d6b5cc2ece14fb220d4ea929b`
- Training: 5,120 tokens, final validation BPC `4.3498` (`best_val 3.0151`).
  This is a tiny synthetic-corpus checkpoint, not a pretrained model.

## 2. Measured Qwen-standard smoke baseline

Artifacts (untracked evaluation outputs):

- Report: `obj/gate/frontier_baseline/qwen_baseline.json`
  (SHA-256 `661b4083129305c441ee0d293b5544f2c2a0edc5ed207c54b611308d0baca50d`)
- Replayable manifest: `obj/gate/frontier_baseline/qwen_manifest.json`
  (SHA-256 `2b8269d6c20ba5eafa6ea4bd08fa2516cdbcb52b53fadc782e2061872279f951`)
- Deterministic JSONL table: `obj/gate/frontier_baseline/qwen_baseline_table.jsonl`
  (SHA-256 `d32e0c41727db7e2fd36a90b5d1fa0f48fc5c830d42bf36bc40683b1e980a01c`)
- Replay gate: `PASS` (8 rows, digest
  `d32e0c41727db7e2fd36a90b5d1fa0f48fc5c830d42bf36bc40683b1e980a01c`).

Command:

```bash
python3 scripts/wubu_qwen_eval.py \
  --checkpoint obj/gate/frontier_baseline/fresh.wubu \
  --bin ./wubu_fast --fast \
  --tasks mmlu_pro,gpqa_diamond,gsm8k,aime24,aime25,livecodebench,ruler_1m_niah,ifeval \
  --out obj/gate/frontier_baseline/qwen_baseline.json \
  --manifest obj/gate/frontier_baseline/qwen_manifest.json
```

All rows below are `source = offline` deterministic smoke items. They are not
the upstream benchmark questions and are not comparable to published Qwen3
targets. The report's reference/gap fields are informational only.

| Benchmark | Measured | Correct/n | Exact Wilson 95% CI | Random control | Constant control | Planted gate | Source |
|---|---:|---:|---:|---:|---:|---|---|
| MMLU-Pro | 0.00% | 0/8 | [0.0000%, 32.4408%] | 10.14% | 25.00% | rejected | offline |
| GPQA-Diamond | 12.50% | 1/8 | [2.2417%, 47.0888%] | 25.00% | 37.50% | rejected | offline |
| AIME 2024 | 0.00% | 0/8 | [0.0000%, 32.4408%] | 0.00% | 0.00% | rejected | offline |
| AIME 2025 | 0.00% | 0/8 | [0.0000%, 32.4408%] | 0.00% | 0.00% | rejected | offline |
| LiveCodeBench-style | 0.00% | 0/8 | [0.0000%, 32.4408%] | 0.00% | 0.00% | rejected | offline |
| RULER multi-needle | 50.00% | 1/2 | [9.4531%, 90.5469%] | 25.00% | 50.00% | rejected | offline |
| GSM8K | 0.00% | 0/8 | [0.0000%, 32.4408%] | 0.00% | 0.00% | rejected | offline |
| IFEval-style | 0.00% | 0/8 | [0.0000%, 32.4408%] | 0.00% | 0.00% | rejected | offline |

Interpretation: every row is statistically indistinguishable from its planted
random/constant controls; none passes the fail-closed planted gate. The
RULER-style 1/2 result is a tiny-sample smoke result and remains
`CONFIRMED_WEAKNESS`, consistent with the prior live NIAH finding
(2/4 = 50%, one-sided `p = 0.2617`). No win is claimed.

## 3. Frontier gauntlet obligation audit

Artifacts:

- Plan/report: `obj/gate/frontier_baseline/frontier_plan.json`
- Deterministic JSONL: `obj/gate/frontier_baseline/frontier_plan.jsonl`
- Sealed checkpoint SHA-256 and manifest SHA-256:
  `0e85785455ae55f7a5c51d1918e8ba566b3ee75d6b5cc2ece14fb220d4ea929b` and
  `2f231505b8d98df0314b4099db20b55a15fc6459b1f29c30c8038f1e6255c7d8`
- Validation: `passed = true`; all six suites are `planned`, with no fake score
  substituted when an upstream harness is absent.

The plan now records unmodified upstream invocations for:

- `lm_eval`: MMLU-Pro, GPQA-Diamond, AIME 2024, AIME 2025, and the other
  configured tasks — no local prompt rewriting.
- `evalplus` and `livecodebench`: upstream entrypoints and pinned release.
- `swebench`: `SWE-bench/SWE-bench_Verified`, with an explicit predictions JSONL
  required rather than fabricated patches.
- `ruler`: upstream `run.sh` with the configured task list and 1M context.
- `wubuos`: local runtime smoke gate only.

Fail-closed behavior:

- Every scored metric must carry exact Wilson lower/upper bounds in percentage
  points. A passed external suite without exact `correct/n` counts fails
  validation rather than emitting an approximate interval.
- Random and constant-answer controls are encoded per metric. A candidate passes
  only when its Wilson lower bound is strictly above both controls; matching or
  overlapping a baseline is marked `rejected_as_planted`.
- The checkpoint is copied read-only and hashed before/after execution. The
  report manifest records the source and sealed-copy hashes, plus SHA-256 digests
  for the plan, targets, binaries, harness entrypoints, and result artifacts.
- The scorecard JSONL is canonical, sorted by suite/metric, bound to the
  checkpoint and manifest digests, and written atomically.

## 4. Honesty caveats

- D10 (sycophancy), D11 (procedural overfitting), and D12 (meta-linguistic)
  remain `CONFIRMED_WEAKNESS`; this lane did not change their docket status.
- NIAH/RULER remains `CONFIRMED_WEAKNESS`; the 1/2 offline smoke point is not
  evidence of long-context competence.
- No published frontier benchmark score was measured in this worktree, and no
  benchmark win is claimed.
- The offline Qwen smoke items are not the official prompts; official prompt
  fidelity requires `wubu_qwen_eval.py --live` or the upstream harnesses in the
  frontier gauntlet.

## 5. Reproduce the contract

```bash
make -j4 wubu_fast
python3 scripts/wubu_frontier_gauntlet.py --self-test
python3 scripts/wubu_qwen_eval.py --self-test
python3 tests/test_frontier_gauntlet_contract.py
make -j4 test_frontier_gauntlet && ./test_frontier_gauntlet
```

For a real frontier score, install the upstream harnesses and serve the sealed
checkpoint through an OpenAI-compatible endpoint, then run the gauntlet with
`--execute`; the run must not be reported as a frontier result unless every
executed suite validates with exact counts and planted baseline controls.
